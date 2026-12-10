// Sliding-window perplexity evaluation sessions (Node.js, zero dependencies).
//
// A session is created against an immutable snapshot of the tokenizer state
// (merge table + special-token trie + revision). Hot updates that land after
// creation never touch an in-flight session: every shard is encoded with the
// frozen snapshot, and the embedding table is built once up-front.
//
// Embeddings (dimension D, float64 throughout):
//   * byte ids 0..255 are the rows supplied at session creation (256 x D);
//   * a merge output id gets the component-wise mean of the embeddings of its
//     two rule inputs (the merge DAG is acyclic and ranks are topological);
//   * a special token is encoded with the *merge table only* (the special trie
//     is ignored), and gets the mean embedding of those constituent tokens.
//
// For a retained token sequence x[0..L), windows start at 0, S, 2S, ... while
// the start is < L; window k covers [kS, min(kS+W, L)). Every target position
// i >= 1 is predicted by the first window that covers it; its context is the
// mean embedding of the earlier tokens of that window and its loss is the
// negative log-softmax over the whole in-use vocabulary:
//     nll_i = log(sum_v exp(<e_v, c>)) - <e_{x_i}, c>.
// Sequences shorter than two retained tokens have no target and contribute
// zero loss on zero targets (their loss average is defined as 0).
//
// Context means are accumulated from a running embedding prefix sum, so the
// per-document work is O(L * D) and independent of W and S. All loss sums use
// Kahan compensation, which makes reordered / retransmitted shard delivery
// produce identical aggregates (well within the 1e-9 tolerance).

"use strict";

const crypto = require("node:crypto");
const {
  TokenizerError,
  TokenizerState,
  encodeBufferToRecords,
  truncateRecords,
} = require("./tokenizer");

const BYTE_COUNT = 256;
const MAX_SESSIONS = 256; // defensive bound on concurrently open sessions

// Strict base64 decode. Node's Buffer.from(s, "base64") silently drops illegal
// alphabet characters, so re-encode the decoded buffer and compare against the
// canonical form (whitespace tolerated; padding optional). Returns null on any
// non-base64 content or malformed length.
function strictBase64(s) {
  if (typeof s !== "string") return null;
  const cleaned = s.replace(/\s+/g, "");
  if (cleaned.length === 0) return Buffer.alloc(0); // empty shard: valid zero bytes
  if (!/^[A-Za-z0-9+/]*={0,2}$/.test(cleaned)) return null;
  const core = cleaned.replace(/=+$/, "");
  if (core.length % 4 === 1) return null;
  const buf = Buffer.from(cleaned, "base64");
  const canonical = buf.toString("base64");
  const norm = (x) => x.replace(/=+$/, "");
  return norm(canonical) === norm(cleaned) ? buf : null;
}

// ---------------------------------------------------------------- validation

function asPositiveInt(value, what, { min = 1, max = Number.MAX_SAFE_INTEGER } = {}) {
  if (typeof value === "boolean" || typeof value !== "number" || !Number.isFinite(value) ||
      !Number.isInteger(value) || value < min || value > max) {
    throw new TokenizerError(`${what} must be an integer in [${min}, ${max}]`, 400, "bad_param");
  }
  return value;
}

function asFiniteNumber(value, what) {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new TokenizerError(`${what} must be a finite number`, 400, "bad_embedding");
  }
  return value;
}

// Resolve a non-negative integer record field, tolerating numeric strings.
function evalId(rec, keys, what) {
  let raw;
  for (const k of keys) {
    if (rec[k] !== undefined && rec[k] !== null) { raw = rec[k]; break; }
  }
  if (raw === undefined) throw new TokenizerError(`record is missing '${what}'`, 400, `bad_${what}`);
  if (typeof raw === "boolean") throw new TokenizerError(`${what} must be a non-negative integer`, 400, `bad_${what}`);
  let n = raw;
  if (typeof raw === "string") {
    if (!/^\d+$/.test(raw.trim())) {
      throw new TokenizerError(`${what} must be a non-negative integer, got ${JSON.stringify(raw)}`, 400, `bad_${what}`);
    }
    n = Number(raw.trim());
  }
  if (typeof n !== "number" || !Number.isInteger(n) || n < 0 || n > Number.MAX_SAFE_INTEGER) {
    throw new TokenizerError(`${what} must be a non-negative integer`, 400, `bad_${what}`);
  }
  return n;
}

// Validate the 256 x D byte embedding table and return a flat Float64Array of
// length 256 * D (row b occupies [b*D, b*D+D)).
function compileByteEmbeddings(raw, dim) {
  if (!Array.isArray(raw) || raw.length !== BYTE_COUNT) {
    throw new TokenizerError(
      `byte embedding table must be an array of exactly ${BYTE_COUNT} rows, got ${Array.isArray(raw) ? raw.length : typeof raw}`,
      400, "bad_embedding");
  }
  const flat = new Float64Array(BYTE_COUNT * dim);
  for (let b = 0; b < BYTE_COUNT; b++) {
    const row = raw[b];
    if (!Array.isArray(row) || row.length !== dim) {
      throw new TokenizerError(
        `byte embedding row ${b} must be an array of length ${dim}`, 400, "bad_embedding");
    }
    for (let d = 0; d < dim; d++) {
      flat[b * dim + d] = asFiniteNumber(row[d], `byte embedding [${b}][${d}]`);
    }
  }
  return flat;
}

// ------------------------------------------------------------- vocab/embeddings

// Build the full in-use vocabulary and its flat embedding matrix.
// Returns {vocab: number[], emb: Float64Array (vocab.length x D), dim, byId}.
// Row layout in `emb`: [256 byte rows][merge output rows in rule order]
// [special token rows in mapping order]; byId maps every id to that row index.
function buildVocabulary(snapshot, byteEmb, dim) {
  const table = snapshot.table;
  const { SpecialIndex } = require("./tokenizer");

  const nMerge = table.rules.length;
  const nSpecial = snapshot.specials.mapping.size;
  const mergeRows = new Float64Array(nMerge * dim);
  const specialRows = new Float64Array(nSpecial * dim);
  const vocab = [];
  for (let b = 0; b < BYTE_COUNT; b++) vocab.push(b);
  const byId = new Map();
  for (let b = 0; b < BYTE_COUNT; b++) byId.set(b, b);

  // Read a component of an already-built row. The merge DAG is acyclic and the
  // rules are topologically ordered, so a merge rule's inputs are always bytes
  // or earlier merge outputs.
  const embAt = (id, d) => {
    const row = byId.get(id);
    if (row < BYTE_COUNT) return byteEmb[row * dim + d];
    if (row < BYTE_COUNT + nMerge) return mergeRows[(row - BYTE_COUNT) * dim + d];
    return specialRows[(row - BYTE_COUNT - nMerge) * dim + d];
  };

  // 2) merge outputs in rule (rank/load) order: mean of the two input rows.
  for (let r = 0; r < nMerge; r++) {
    const rule = table.rules[r];
    const off = r * dim;
    for (let d = 0; d < dim; d++) {
      mergeRows[off + d] = (embAt(rule.left, d) + embAt(rule.right, d)) / 2;
    }
    vocab.push(rule.out);
    byId.set(rule.out, BYTE_COUNT + r);
  }

  // 3) special tokens: encode each literal with the merge table only (the
  //    special trie is deliberately absent) and take the mean embedding of the
  //    resulting constituent tokens.
  const mergeOnly = new TokenizerState(table, new SpecialIndex(0, {}), 0);
  let si = 0;
  for (const [text, id] of snapshot.specials.mapping) {
    const buf = Buffer.from(text, "utf8");
    const records = encodeBufferToRecords(buf, mergeOnly);
    if (records.length === 0) {
      throw new TokenizerError(`special token ${JSON.stringify(text)} encodes to zero tokens`, 400, "bad_special");
    }
    const off = si * dim;
    for (const rec of records) {
      for (let d = 0; d < dim; d++) specialRows[off + d] += embAt(rec.id, d);
    }
    for (let d = 0; d < dim; d++) specialRows[off + d] /= records.length;
    vocab.push(id);
    byId.set(id, BYTE_COUNT + nMerge + si);
    si++;
  }

  // Flatten chunks into one matrix in vocabulary order.
  const emb = new Float64Array(vocab.length * dim);
  emb.set(byteEmb, 0);
  emb.set(mergeRows, byteEmb.length);
  emb.set(specialRows, byteEmb.length + mergeRows.length);

  return { vocab, emb, dim, byId };
}

// ------------------------------------------------------------------ Kahan sum

function kahanAdd(acc, value) {
  const y = value - acc.c;
  const t = acc.sum + y;
  acc.c = (t - acc.sum) - y;
  acc.sum = t;
}

// ------------------------------------------------------------- windowed loss

// Compute {retained, targets, loss} for one retained token id sequence.
function scoreSequence(ids, model, window, stride) {
  const { emb, dim, byId } = model;
  const V = model.vocab.length;
  const L = ids.length;
  if (L < 2) return { retained: L, targets: 0, loss: 0 };

  // Embedding prefix sums per dimension: pref[(i+1)*D + d] = sum_{j<=i} e[x_j]_d.
  const pref = new Float64Array((L + 1) * dim);
  for (let i = 0; i < L; i++) {
    const row = byId.get(ids[i]);
    if (row === undefined) {
      throw new TokenizerError(`token id ${ids[i]} is not part of the locked vocabulary`, 409, "unknown_id");
    }
    const src = row * dim;
    const dst = (i + 1) * dim;
    const cur = i * dim;
    for (let d = 0; d < dim; d++) pref[dst + d] = pref[cur + d] + emb[src + d];
  }

  const context = new Float64Array(dim);
  const logits = new Float64Array(V); // reused per target: O(V), allocated once
  const acc = { sum: 0, c: 0 };
  let targets = 0;

  for (let i = 1; i < L; i++) {
    // First window covering position i: smallest k with k*S <= i and
    // k*S + W > i, never below 0.
    const k = Math.max(0, Math.ceil((i - window + 1) / stride));
    const start = k * stride;
    const span = i - start; // number of context tokens: [start, i)
    for (let d = 0; d < dim; d++) {
      context[d] = (pref[i * dim + d] - pref[start * dim + d]) / span;
    }
    // One dot-product pass over the vocabulary, then derive the log-sum-exp
    // from the cached logits (a second pass over the small V array, not over
    // the D-dimensional embeddings). Max shifting keeps the ~1000-scale
    // softmax free of overflow even for large embeddings.
    let maxLogit = -Infinity;
    for (let v = 0; v < V; v++) {
      let logit = 0;
      const base = v * dim;
      for (let d = 0; d < dim; d++) logit += emb[base + d] * context[d];
      logits[v] = logit;
      if (logit > maxLogit) maxLogit = logit;
    }
    let z = 0;
    for (let v = 0; v < V; v++) z += Math.exp(logits[v] - maxLogit);
    const targetLogit = logits[byId.get(ids[i])];
    const nll = maxLogit + Math.log(z) - targetLogit;
    kahanAdd(acc, nll);
    targets++;
  }
  return { retained: L, targets, loss: acc.sum };
}

// ------------------------------------------------------------------ sessions

class EvalSession {
  constructor(id, snapshot, model, params) {
    this.id = id;
    this.snapshot = snapshot; // frozen TokenizerState
    this.model = model;
    this.window = params.window;
    this.stride = params.stride;
    this.limit = params.limit;
    this.revision = snapshot.revision;
    this.mergeRevision = params.mergeRevision ?? 0;
    // docId -> { total, shards: Map(part -> {buf, hash}), bytes }
    this.docs = new Map();
    this.createdAt = Date.now();
    this.finalized = false;
    this.result = null; // cached finalize output for idempotent re-reads
  }

  // Validate one micro-batch record. A record with mask 0 is ignored by the
  // caller without further checks; every other record must carry doc, part,
  // total (0 <= part < total) and a string text.
  static validateRecord(rec) {
    if (rec === null || typeof rec !== "object" || Array.isArray(rec)) {
      throw new TokenizerError("each eval record must be an object", 400, "bad_record");
    }
    const maskRaw = rec.mask !== undefined ? rec.mask : 1;
    if (maskRaw !== 0 && maskRaw !== 1) {
      throw new TokenizerError(`mask must be 0 or 1, got ${JSON.stringify(maskRaw)}`, 400, "bad_mask");
    }
    if (maskRaw === 0) return { mask: 0, doc: 0, part: 0, total: 1, text: "" };

    const docId = evalId(rec, ["doc", "doc_id", "document", "article", "docId"], "doc");
    const part = evalId(rec, ["part", "shard", "index", "part_index", "partIndex"], "part");
    const total = evalId(rec, ["total", "total_parts", "parts", "m", "count", "num_parts"], "total");
    if (total <= 0 || part >= total) {
      throw new TokenizerError(`total must be a positive integer greater than part (part=${part}, total=${total})`,
        400, "bad_total");
    }
    const textRaw = rec.text !== undefined ? rec.text : (rec.content !== undefined ? rec.content : rec.payload);
    const bytesRaw = rec.bytes !== undefined ? rec.bytes : (rec.b64 !== undefined ? rec.b64 : rec.base64);
    let buf;
    if (bytesRaw !== undefined && bytesRaw !== null) {
      // Base64 raw-byte channel: lets a shard split inside a multibyte
      // sequence survive transport exactly (a JSON string cannot carry the
      // half-character bytes on its own). Shards are concatenated as bytes.
      if (typeof bytesRaw !== "string") {
        throw new TokenizerError("bytes must be a base64 string", 400, "bad_bytes");
      }
      buf = strictBase64(bytesRaw);
      if (buf === null) {
        throw new TokenizerError("bytes is not valid base64", 400, "bad_bytes");
      }
    } else {
      if (typeof textRaw !== "string") {
        throw new TokenizerError("text must be a string (or provide base64 bytes)", 400, "bad_text");
      }
      buf = Buffer.from(textRaw, "utf8");
    }
    return { mask: 1, doc: docId, part, total, text: typeof textRaw === "string" ? textRaw : "", buf };
  }

  ingest(records) {
    if (this.finalized) {
      throw new TokenizerError(`eval session ${this.id} is already finalized`, 409, "session_finalized");
    }
    if (!Array.isArray(records) || records.length === 0) {
      throw new TokenizerError("records must be a non-empty array", 400, "bad_records");
    }
    // Phase 1: validate + resolve every record against current session state.
    // New documents live in a tentative map so a later validation failure in
    // the same batch leaves the committed session untouched.
    const planned = [];
    const tentative = new Map();
    for (const raw of records) {
      const r = EvalSession.validateRecord(raw);
      if (r.mask === 0) continue; // masked records are fully ignored
      let doc = this.docs.get(r.doc) ?? tentative.get(r.doc);
      if (doc === undefined) {
        doc = { total: r.total, shards: new Map(), bytes: 0 };
        tentative.set(r.doc, doc);
      }
      if (doc.total !== r.total) {
        throw new TokenizerError(
          `doc ${r.doc} declares conflicting total ${r.total} (session has ${doc.total})`,
          409, "conflict_total");
      }
      const existing = doc.shards.get(r.part);
      const buf = r.buf ?? Buffer.from(r.text, "utf8");
      const hash = crypto.createHash("sha256").update(buf).digest();
      if (existing !== undefined && !existing.hash.equals(hash)) {
        throw new TokenizerError(
          `doc ${r.doc} part ${r.part} retransmitted with different content`, 409, "conflict_shard");
      }
      planned.push({ docId: r.doc, part: r.part, doc, buf, hash, dup: existing !== undefined });
    }
    // Phase 2: commit (all-or-nothing; phase 1 already guaranteed validity).
    let accepted = 0;
    let duplicates = 0;
    for (const p of planned) {
      if (p.dup) { duplicates++; continue; }
      if (!this.docs.has(p.docId)) this.docs.set(p.docId, tentative.get(p.docId));
      p.doc.shards.set(p.part, { buf: p.buf, hash: p.hash });
      p.doc.bytes += p.buf.length;
      accepted++;
    }
    return {
      accepted, duplicates,
      ignored: records.length - planned.length,
      ignored_masked: records.length - planned.length,
      docs: this.docs.size,
    };
  }

  // Verify every document has all of its shards. Returns the ordered doc ids.
  checkComplete() {
    const ids = [...this.docs.keys()].sort((a, b) => a - b);
    const missing = [];
    for (const id of ids) {
      const doc = this.docs.get(id);
      if (doc.shards.size !== doc.total) {
        for (let p = 0; p < doc.total; p++) {
          if (!doc.shards.has(p)) missing.push({ doc: id, part: p, total: doc.total });
        }
      }
    }
    if (missing.length) {
      const e = new TokenizerError(
        `cannot finalize: ${missing.length} shard(s) missing, e.g. ${JSON.stringify(missing[0])}`,
        409, "missing_shards");
      e.missing = missing.slice(0, 32);
      throw e;
    }
    return ids;
  }

  finalize() {
    // Idempotent: a repeated finalize returns the identical cached result so
    // clients can safely retry. A failed finalize (missing shards) never sets
    // the flag and leaves every buffered shard untouched.
    if (this.finalized) return this.result;
    const ids = this.checkComplete();
    const results = [];
    const globalAcc = { sum: 0, c: 0 };
    let globalTargets = 0;

    for (const docId of ids) {
      const doc = this.docs.get(docId);
      // Concatenate shards in part order without holding the ordered list of
      // all buffers longer than the concat itself (the per-doc shard payloads
      // stay available for idempotent re-finalize).
      const parts = [...doc.shards.keys()].sort((a, b) => a - b);
      const full = Buffer.concat(parts.map((p) => doc.shards.get(p).buf));
      const records = encodeBufferToRecords(full, this.snapshot);
      const cut = truncateRecords(full, records, this.limit, null);
      const score = scoreSequence(cut.ids, this.model, this.window, this.stride);
      const avg = score.targets > 0 ? score.loss / score.targets : 0;
      results.push({
        doc: docId,
        parts: doc.total,
        input_bytes: full.length,
        total_tokens: records.length,
        retained: score.retained,
        targets: score.targets,
        loss: score.loss,
        avg_loss: avg,
      });
      kahanAdd(globalAcc, score.loss);
      globalTargets += score.targets;
    }
    const weightedAvg = globalTargets > 0 ? globalAcc.sum / globalTargets : 0;
    this.result = {
      session: this.id,
      revision: this.revision,
      merge_revision: this.mergeRevision,
      window: this.window,
      stride: this.stride,
      limit: this.limit,
      docs: results,
      total_docs: results.length,
      total_targets: globalTargets,
      total_loss: globalAcc.sum,
      avg_loss: weightedAvg,
    };
    this.finalized = true;
    return this.result;
  }
}

class EvalSessionStore {
  constructor() {
    this.sessions = new Map();
    this.counter = 0;
  }

  create(snapshot, model, params) {
    if (this.sessions.size >= MAX_SESSIONS) {
      throw new TokenizerError(`too many open eval sessions (limit ${MAX_SESSIONS}); finalize or delete some`,
        429, "too_many_sessions");
    }
    this.counter++;
    const rand = crypto.randomBytes(8).toString("hex");
    const id = `es_${Date.now().toString(36)}_${this.counter.toString(36)}_${rand}`;
    const session = new EvalSession(id, snapshot, model, params);
    this.sessions.set(id, session);
    return session;
  }

  get(id) {
    const s = this.sessions.get(id);
    if (!s) throw new TokenizerError(`unknown eval session ${JSON.stringify(id)}`, 404, "no_session");
    return s;
  }

  delete(id) {
    const s = this.get(id);
    this.sessions.delete(id);
    return s;
  }

  clear() {
    this.sessions.clear();
  }
}

module.exports = {
  EvalSession,
  EvalSessionStore,
  buildVocabulary,
  compileByteEmbeddings,
  asPositiveInt,
  scoreSequence,
};
