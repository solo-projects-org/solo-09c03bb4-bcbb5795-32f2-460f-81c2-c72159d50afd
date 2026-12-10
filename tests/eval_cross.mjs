// Compare the Node sliding-window evaluator against Python-reference cases.
import fs from "node:fs";
import T from "../node_service/tokenizer.js";
import E from "../node_service/evaluator.js";

const cases = JSON.parse(fs.readFileSync("/tmp/eval_cross_cases.json", "utf8"));
let failures = 0;

function closeEnough(a, b, tol = 1e-9) {
  if (a === b) return true;
  if (typeof a !== "number" || typeof b !== "number") return false;
  return Math.abs(a - b) <= tol * Math.max(1, Math.abs(b));
}

for (let i = 0; i < cases.length; i++) {
  const c = cases[i];
  const table = T.buildMergeTable(c.rules);
  let st = new T.TokenizerState(table);
  if (Object.keys(c.specials).length) {
    st = st.applySpecialBatch(Object.entries(c.specials), []).state;
  }
  const byteEmb = E.compileByteEmbeddings(c.embeddings, c.dim);
  const model = E.buildVocabulary(st, byteEmb, c.dim);
  const session = new E.EvalSession(`case${i}`, st, model, {
    window: c.window, stride: c.stride, limit: c.limit, mergeRevision: 0,
  });
  for (let docId = 0; docId < c.docs.length; docId++) {
    const doc = c.docs[docId];
    session.ingest(doc.shards.map((b64, part) => ({
      mask: 1, doc: docId, part, total: doc.total, bytes: b64,
    })));
  }
  const got = session.finalize();
  const exp = c.expected;
  const problems = [];
  if (got.total_docs !== exp.total_docs) problems.push(`total_docs ${got.total_docs} != ${exp.total_docs}`);
  if (got.total_targets !== exp.total_targets) problems.push(`total_targets ${got.total_targets} != ${exp.total_targets}`);
  if (!closeEnough(got.total_loss, exp.total_loss)) problems.push(`total_loss ${got.total_loss} != ${exp.total_loss}`);
  if (!closeEnough(got.avg_loss, exp.avg_loss, 1e-9)) problems.push(`avg_loss ${got.avg_loss} != ${exp.avg_loss}`);
  if (got.docs.length !== exp.docs.length) problems.push("doc count");
  for (let d = 0; d < got.docs.length; d++) {
    const g = got.docs[d], x = exp.docs[d];
    if (g.retained !== x.retained) problems.push(`doc${d} retained ${g.retained} != ${x.retained}`);
    if (g.targets !== x.targets) problems.push(`doc${d} targets ${g.targets} != ${x.targets}`);
    if (!closeEnough(g.loss, x.loss)) problems.push(`doc${d} loss ${g.loss} != ${x.loss}`);
    if (!closeEnough(g.avg_loss, x.avg_loss)) problems.push(`doc${d} avg ${g.avg_loss} != ${x.avg_loss}`);
    if (g.total_tokens !== x.total_tokens) problems.push(`doc${d} total_tokens ${g.total_tokens} != ${x.total_tokens}`);
  }
  if (problems.length) {
    failures++;
    console.error(`CASE ${i} MISMATCH\n  ${problems.join("\n  ")}`);
    if (failures >= 5) break;
  }
}
if (failures) { console.error(`\n${failures} evaluator cross-language mismatches`); process.exit(1); }
console.log(`EVAL CROSS-DIFF PASS: ${cases.length} cases Node == Python reference`);
