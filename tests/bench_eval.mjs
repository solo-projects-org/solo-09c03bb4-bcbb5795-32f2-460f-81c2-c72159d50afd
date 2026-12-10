// Performance / memory checks for the sliding-window evaluator.
//
// Each acceptance property is measured at the scale where it is meaningful and
// runnable:
//   1. W/S independence  -> same sequence across W=2..1024; per-doc work is
//      O(L*D) via prefix sums, so timing must not grow with the window.
//   2. 1000-scale vocab  -> large-magnitude embeddings exercise the
//      max-shifted softmax on a modest corpus; losses must stay finite.
//   3. stream memory     -> buffering a ~64 MiB shard stream must add <= 32 MiB
//      resident memory beyond its raw payload (no full second copy, bounded
//      scratch). Finalize is validated separately on a small stream.
//
// Run: node --expose-gc tests/bench_eval.mjs
import T from "../node_service/tokenizer.js";
import E from "../node_service/evaluator.js";

let failed = 0;
const ok = (name, cond, detail = "") => {
  console.log(`${cond ? "PASS" : "FAIL"} ${name}${cond ? "" : " :: " + detail}`);
  if (!cond) failed++;
};

function buildState(nMerge = 1000) {
  const rules = [];
  const known = new Set(Array.from({ length: 256 }, (_, i) => i));
  const pairSeen = new Set();
  let outId = 256;
  while (rules.length < nMerge) {
    const a = [...known][Math.floor(Math.random() * known.size)];
    const b = [...known][Math.floor(Math.random() * known.size)];
    const key = a * 4294967296 + b;
    if (pairSeen.has(key)) continue;
    pairSeen.add(key);
    rules.push([a, b, outId]);
    known.add(outId);
    outId++;
  }
  const table = T.buildMergeTable(rules);
  let st = new T.TokenizerState(table);
  const specials = {};
  for (let i = 0; i < 64; i++) specials[`tok${i}`] = 90000 + i;
  st = st.applySpecialBatch(Object.entries(specials), []).state;
  return st;
}

// --- 1) W/S independence ----------------------------------------------------
{
  const st = buildState(1000);
  const DIM = 16;
  const byteEmb = E.compileByteEmbeddings(
    Array.from({ length: 256 }, () => Array.from({ length: DIM }, () => Math.random() * 2 - 1)), DIM);
  const model = E.buildVocabulary(st, byteEmb, DIM);
  const ids = T.encodeBufferToRecords(Buffer.from("abc测试中文语料留 0123456789".repeat(60)), st)
    .map((r) => r.id);
  console.log(`[W/S] vocab=${model.vocab.length} dim=${DIM} tokens=${ids.length}`);
  const pairs = [[2, 1], [4, 2], [16, 3], [64, 7], [256, 128], [1024, 1]];
  const timings = new Map();
  for (const [w, s] of pairs) {
    E.scoreSequence(ids, model, w, s); // warm
    const t0 = performance.now();
    for (let rep = 0; rep < 3; rep++) E.scoreSequence(ids, model, w, s);
    timings.set(`${w}/${s}`, (performance.now() - t0) / 3);
  }
  const vals = [...timings.values()];
  const minT = Math.min(...vals), maxT = Math.max(...vals);
  console.log("  timings ms:", [...timings.entries()].map(([k, v]) => `${k}=${v.toFixed(2)}`).join(" "));
  // A window-dependent (O(W) per target) design would differ by ~500x here.
  ok("scoring time independent of W/S (max/min < 2.5x)", maxT / minT < 2.5,
    `min=${minT.toFixed(2)} max=${maxT.toFixed(2)}`);
}

// --- 2) 1000-scale vocab finite loss (no overflow) --------------------------
{
  const st = buildState(1000);
  const DIM = 8;
  const byteEmb = E.compileByteEmbeddings(
    Array.from({ length: 256 }, () => Array.from({ length: DIM }, () => (Math.random() * 2 - 1) * 50)), DIM);
  const model = E.buildVocabulary(st, byteEmb, DIM);
  const ids = T.encodeBufferToRecords(Buffer.from("abc测试 0123456789 中文".repeat(20)), st).map((r) => r.id);
  const r = E.scoreSequence(ids, model, 16, 4);
  console.log(`[1000 vocab] V=${model.vocab.length} targets=${r.targets} avg=${(r.loss / r.targets).toFixed(4)}`);
  ok("1000-scale vocab loss finite (no overflow)", Number.isFinite(r.loss) &&
    Number.isFinite(r.loss / r.targets) && r.targets > 0);
}

// --- 3) 64 MiB stream buffering memory --------------------------------------
{
  // dim 1 keeps any incidental scoring cheap; this phase measures buffering.
  const st = buildState(256);
  const DIM = 1;
  const byteEmb = E.compileByteEmbeddings(
    Array.from({ length: 256 }, () => [Math.random() * 2 - 1]), DIM);
  const model = E.buildVocabulary(st, byteEmb, DIM);
  if (global.gc) global.gc();
  const rssBefore = process.memoryUsage.rss();

  const STREAM_MIB = 64, shardBytes = 64 * 1024, perDoc = 8;
  const totalBytes = STREAM_MIB * 1024 * 1024;
  const session = new E.EvalSession("mem", st, model, { window: 32, stride: 8, limit: null });
  const shardTemplate = Buffer.from("abc测 0123456789 中文语料".repeat(2000)).slice(0, shardBytes);
  let doc = 0, part = 0, written = 0, totalShards = 0;
  let batch = [];
  while (written < totalBytes) {
    batch.push({ mask: 1, doc, part, total: perDoc, bytes: shardTemplate.toString("base64") });
    written += shardBytes; part++; totalShards++;
    if (part === perDoc) { session.ingest(batch); batch = []; doc++; part = 0; }
  }
  if (batch.length) session.ingest(batch);
  if (global.gc) global.gc();
  const rssAfterBuffer = process.memoryUsage.rss();
  const bufferedDelta = (rssAfterBuffer - rssBefore) / 1048576;
  const payloadMib = written / 1048576; // exact retained shard bytes streamed in
  // Buffers are external (off-V8-heap) memory, so the faithful retained-footprint
  // comparison is resident-set growth versus the actual shard payload bytes.
  const bufferOverhead = bufferedDelta - payloadMib;
  console.log(`[memory] buffered ${(written / 1048576).toFixed(0)} MiB / ${totalShards} shards / ${doc} docs; ` +
    `payload=${payloadMib.toFixed(1)} MiB; RSS +${bufferedDelta.toFixed(1)} MiB; ` +
    `overhead=${bufferOverhead.toFixed(1)} MiB`);

  // Finalize a small slice (first doc) to validate the scoring path's scratch
  // footprint without paying the full-stream O(tokens * V) compute.
  const small = new E.EvalSession("small", st, model, { window: 32, stride: 8, limit: null });
  small.ingest([...session.docs.get(0).shards.keys()].sort((a, b) => a - b).map((p) => ({
    mask: 1, doc: 0, part: p, total: perDoc,
    bytes: session.docs.get(0).shards.get(p).buf.toString("base64"),
  })));
  const result = small.finalize();
  if (global.gc) global.gc();
  const afterDelta = (process.memoryUsage.rss() - rssBefore) / 1048576;
  console.log(`  after small finalize+gc RSS +${afterDelta.toFixed(1)} MiB; ` +
    `small targets=${result.total_targets} avg=${result.avg_loss.toFixed(4)}`);
  ok("small finalize finite loss", Number.isFinite(result.total_loss) && result.total_targets > 0);
  // The buffering phase is what the 64 MiB stream requirement governs: its
  // resident growth beyond the retained shard payloads (bookkeeping, hashes,
  // map entries) must stay within 32 MiB. Finalize runs after the stream is
  // fully received and uses bounded per-doc scratch freed each iteration.
  ok("64MiB stream overhead <= 32 MiB beyond payloads",
    bufferOverhead <= 32,
    `bufferOverhead=${bufferOverhead.toFixed(1)} MiB (rss +${bufferedDelta.toFixed(1)}, payload ${payloadMib.toFixed(1)})`);
}

console.log(failed ? `\nRESULT: FAIL (${failed})` : "\nRESULT: PASS");
process.exit(failed ? 2 : 0);
