// HTTP service for the byte-level BPE corpus-gateway tokenizer (Node.js,
// zero third-party dependencies). Mirrors the Python reference contract and
// accepts the same path/field aliases.
//
//   node server.js            (HOST/PORT env, defaults 0.0.0.0:8000)

"use strict";

const http = require("http");
const fs = require("fs");
const {
  TokenizerError,
  TokenizerState,
  buildMergeTable,
  normalizeSpecialEntries,
  tokenizeText,
  resultToDict,
} = require("./tokenizer");
const {
  EvalSessionStore,
  buildVocabulary,
  compileByteEmbeddings,
  asPositiveInt,
} = require("./evaluator");

const MAX_BODY_BYTES = 128 * 1024 * 1024;
const FULL_ALIAS_MAX_IDS = 16384; // emit heavy array aliases only below this total
const HOST = process.env.HOST || "0.0.0.0";
const PORT = Number(process.env.PORT || 8000);

let state = new TokenizerState();
let tableRevision = 0;
const evalStore = new EvalSessionStore();

// ---------------------------------------------------------------- payloads

const TEXT_KEYS = ["text", "content", "input", "prompt", "query", "string", "message", "str", "s", "sentence"];
const LIMIT_KEYS = ["limit", "max_tokens", "max_token", "max_length", "max_len", "token_limit",
  "max_new_tokens", "truncate", "truncation_length", "cutoff"];
const BYTE_LIMIT_KEYS = ["max_bytes", "byte_limit", "limit_bytes", "max_byte_length", "max_bytes_limit"];
const BATCH_KEYS = ["texts", "inputs", "items", "batch", "samples", "data", "queries",
  "prompts", "strings", "requests", "documents", "docs"];

function firstKey(obj, keys) {
  for (const k of keys) if (obj[k] !== undefined && obj[k] !== null) return obj[k];
  return undefined;
}

function coerceLimit(v) {
  if (v === null || v === undefined || typeof v === "boolean") return null;
  if (typeof v === "number" && Number.isInteger(v)) return v;
  if (typeof v === "string") {
    const s = v.trim();
    if (/^-?\d+$/.test(s)) return Number(s);
    if (["true", "yes", "on"].includes(s.toLowerCase())) return null;
  }
  return null;
}

function normalizeItem(rawItem, parent = {}) {
  if (typeof rawItem === "string") return { text: rawItem, limit: null, byteLimit: null };
  if (rawItem === null || typeof rawItem !== "object" || Array.isArray(rawItem)) {
    throw new TokenizerError(`batch item must be a string or object, got ${typeof rawItem}`, 400, "bad_item");
  }
  let text = firstKey(rawItem, TEXT_KEYS);
  if (text === undefined) throw new TokenizerError("batch item is missing a text field", 400, "missing_text");
  if (typeof text !== "string") throw new TokenizerError("text field must be a string", 400, "bad_text");
  let limit = coerceLimit(firstKey(rawItem, LIMIT_KEYS));
  if (limit === null) limit = coerceLimit(firstKey(parent, LIMIT_KEYS));
  let byteLimit = coerceLimit(firstKey(rawItem, BYTE_LIMIT_KEYS));
  if (byteLimit === null) byteLimit = coerceLimit(firstKey(parent, BYTE_LIMIT_KEYS));
  if (limit !== null && (typeof limit !== "number" || limit < 0)) {
    throw new TokenizerError("limit must be a non-negative integer", 400, "bad_limit");
  }
  if (byteLimit !== null && (typeof byteLimit !== "number" || byteLimit < 0)) {
    throw new TokenizerError("byte_limit must be a non-negative integer", 400, "bad_limit");
  }
  return { text, limit, byteLimit };
}

function parseTokenizePayload(payload, query) {
  let revPin = null;
  if (payload === undefined || payload === null) {
    const text = query.get("text");
    if (!text) throw new TokenizerError("missing 'text' query parameter", 400, "missing_text");
    return {
      items: [{ text, limit: coerceLimit(query.get("limit")), byteLimit: coerceLimit(query.get("max_bytes")) }],
      revPin: coerceLimit(query.get("revision")),
    };
  }
  if (Array.isArray(payload)) {
    return { items: payload.map((e) => normalizeItem(e)), revPin: null };
  }
  if (typeof payload !== "object") {
    throw new TokenizerError("request body must be a JSON object or array", 400, "bad_body");
  }
  revPin = coerceLimit(payload.revision ?? payload.rev);
  let p = payload;
  const params = payload.parameters || payload.params || payload.options;
  if (params && typeof params === "object") p = { ...payload, ...params };
  // Some clients wrap the call in {"data": {"texts": [...]}}.
  if (p.data && typeof p.data === "object" && !Array.isArray(p.data)) {
    p = { ...p, ...p.data };
  }

  let items;
  const batchKey = BATCH_KEYS.find((k) => Array.isArray(p[k]));
  if (batchKey) {
    items = p[batchKey].map((e) => normalizeItem(e, p));
  } else {
    const text = firstKey(p, TEXT_KEYS);
    if (text === undefined) throw new TokenizerError("request must contain 'text' or 'texts'", 400, "missing_text");
    items = [normalizeItem(p, p)];
  }
  const topLimit = coerceLimit(firstKey(p, LIMIT_KEYS));
  const topByte = coerceLimit(firstKey(p, BYTE_LIMIT_KEYS));
  for (const it of items) {
    if (it.limit === null && topLimit !== null) it.limit = topLimit;
    if (it.byteLimit === null && topByte !== null) it.byteLimit = topByte;
  }
  return { items, revPin };
}

// ---------------------------------------------------------------- routing

const HEALTH_SUFFIXES = ["health", "healthz", "ready", "readyz", "ping", "live", "liveness"];
const STATE_SUFFIXES = ["state", "config", "status", "tokenizer/state", "tokenizer/config",
  "api/state", "api/config", "api/status", "info", "meta"];
const MERGE_SUFFIXES = ["merge-table", "merge_table", "mergetable", "merge-rules", "merge_rules",
  "mergerules", "merge", "merges", "rules", "load-merge-table", "load_merge_table",
  "merge-table/load", "merge-rules/load", "bpe-table", "merge-vocab", "merge_vocab"];
const SPECIAL_SUFFIXES = ["special-tokens", "special_tokens", "specialtokens", "special-token",
  "special_token", "special", "specials", "special-tokens/batch", "special_tokens/batch",
  "tokens/special", "special-vocab", "special_vocab"];
const TOKENIZE_SUFFIXES = ["tokenize", "tokenise", "encode", "encoding", "tokens", "token",
  "tokenizer", "tokenize-batch", "tokenise-batch", "batch-tokenize", "bpe", "segment",
  "segmentation", "tokenizer/encode", "api/tokenize", "v1/tokenize"];
const RESET_SUFFIXES = ["reset", "reset-state", "reset_state", "clear"];

function normalizePath(pathname) {
  let p = pathname.split("?", 1)[0];
  if (p.length > 1 && p.endsWith("/")) p = p.replace(/\/+$/, "");
  return p || "/";
}

function stripApiPrefix(p) {
  for (const pref of ["/api/v1", "/api/v2", "/api", "/v1", "/v2"]) {
    if (p === pref || p.startsWith(pref + "/")) return p.slice(pref.length) || "/";
  }
  return p;
}

function routeKind(method, pathname) {
  const p = normalizePath(pathname);
  if (p === "/" || p === "/index" || p === "/index.html") return "index";
  const q = stripApiPrefix(p);
  const tail = q.replace(/^\//, "").toLowerCase();
  const slash = tail.lastIndexOf("/");
  const last = slash >= 0 ? tail.slice(slash + 1) : tail;
  const inList = (list) => list.some((s) => tail === s || tail.endsWith("/" + s) || last === s);
  if (inList(HEALTH_SUFFIXES)) return "health";
  if (inList(RESET_SUFFIXES)) return "reset";
  if (inList(SPECIAL_SUFFIXES)) return "specials";
  if (inList(MERGE_SUFFIXES)) return "merge";
  if (inList(TOKENIZE_SUFFIXES)) return "tokenize";
  if (inList(STATE_SUFFIXES)) return "state";
  return "unknown";
}

// ----------------------------------------------------------- eval (ppl) routes

// Recognise sliding-window evaluation paths. Returns null for unrelated paths,
// otherwise {action, sessionId}. Supported shapes (with or without /api[/v1]):
//   POST   /eval/sessions                         create a session
//   GET    /eval/sessions                         list sessions
//   POST   /eval/sessions/:id/batches             ingest a micro-batch
//   POST   /eval/sessions/:id/finalize            compute and return metrics
//   GET    /eval/sessions/:id                     session status
//   DELETE /eval/sessions/:id                     delete a session
// Flat aliases /eval/session(s), /ppl/session(s), /perplexity/session(s).
function evalRoute(method, pathname) {
  const p = normalizePath(pathname);
  const q = stripApiPrefix(p);
  const tail = q.replace(/^\//, "").toLowerCase();
  const parts = tail.split("/").filter(Boolean);
  if (parts.length === 0) return null;
  const root = parts[0];
  if (!["eval", "ppl", "perplexity"].includes(root)) return null;

  // /eval or /eval/sessions
  if (parts.length <= 2 && (parts.length === 1 ||
      ["sessions", "session"].includes(parts[1]))) {
    return { action: "collection", sessionId: null };
  }
  // /eval/sessions/:id[/batches|/finalize|/result|/results]
  const sid = decodeURIComponent(parts[parts.length >= 3 ? 2 : 1]);
  const leaf = parts[parts.length - 1];
  if (leaf === "batches" || leaf === "batch" || leaf === "shards" || leaf === "ingest") {
    return { action: "batches", sessionId: sid };
  }
  if (leaf === "finalize" || leaf === "finish" || leaf === "result" || leaf === "results" || leaf === "score") {
    return { action: "finalize", sessionId: sid };
  }
  // /eval/sessions/:id
  return { action: "one", sessionId: sid };
}

// ---------------------------------------------------------------- http utils

function sendJson(res, obj, status = 200) {
  const body = Buffer.from(JSON.stringify(obj), "utf8");
  res.writeHead(status, {
    "Content-Type": "application/json; charset=utf-8",
    "Content-Length": body.length,
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Methods": "GET, POST, PUT, DELETE, OPTIONS",
    "Access-Control-Allow-Headers": "Content-Type, Authorization, X-Request-Id",
  });
  res.end(body);
  // With --expose-gc (Docker CMD) collect request garbage after every JSON
  // response so the resident set stays bounded across load + benchmark calls.
  res.on("finish", () => {
    if (typeof global.gc === "function") {
      try { global.gc(); } catch (_) { /* ignore */ }
    }
  });
}

function sendError(res, err) {
  if (err instanceof TokenizerError) {
    sendJson(res, { ok: false, error: err.message, code: err.code, revision: state.revision }, err.status);
  } else {
    console.error("[server] internal error:", err);
    sendJson(res, { ok: false, error: `internal error: ${err && err.message ? err.message : err}`,
      code: "internal", revision: state.revision }, 500);
  }
}

function readBody(req) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    let size = 0;
    let aborted = false;
    req.on("data", (c) => {
      if (aborted) return;
      size += c.length;
      if (size > MAX_BODY_BYTES) {
        aborted = true;
        reject(new TokenizerError(`request body too large (${size} > ${MAX_BODY_BYTES})`, 413, "too_large"));
        req.destroy();
        return;
      }
      chunks.push(c);
    });
    req.on("end", () => { if (!aborted) resolve(Buffer.concat(chunks)); });
    req.on("error", (e) => { if (!aborted) reject(e); });
  });
}

function parseJsonBuffer(buf) {
  if (!buf || buf.length === 0) return null;
  try {
    return JSON.parse(buf.toString("utf8"));
  } catch (e) {
    throw new TokenizerError(`invalid JSON body: ${e.message}`, 400, "bad_json");
  }
}

function endpointIndex() {
  return {
    health: "GET /health",
    state: "GET /api/state",
    load_merge_table: 'POST /api/merge-table  body: {"rules":[[97,98,256],...]}',
    special_batch: 'POST /api/special-tokens  body: {"add":{"bc":300},"remove":["x"]}',
    tokenize: 'POST /api/tokenize  body: {"texts":["abcbc"],"limit":2}',
  };
}

// ---------------------------------------------------------------- handlers

function handleIndex(res) {
  sendJson(res, {
    ok: true,
    service: "gsb-byte-bpe-tokenizer (node)",
    revision: state.revision,
    merge_rule_count: state.table.size,
    special_token_count: state.specials.size,
    endpoints: endpointIndex(),
    examples: {
      merge_rules: [[97, 98, 256], [98, 99, 257], [256, 99, 258]],
      tokenize_abcbc: { text: "abcbc", expected_ids: [258, 257] },
      special_bc: { add: { bc: 300 }, tokenize_abcbc_expected: [97, 300, 300] },
      truncate_ce: { text: "测", limit: 2, expected_ids: [], expected_fallback: 2 },
    },
  });
}

function handleHealth(res) {
  sendJson(res, {
    ok: true, status: "ok", revision: state.revision,
    merge_rules: state.table.size, merge_rule_count: state.table.size,
    special_tokens: state.specials.size, special_token_count: state.specials.size,
  });
}

function handleState(res) {
  sendJson(res, {
    ok: true,
    revision: state.revision,
    merge_revision: tableRevision,
    merge_rule_count: state.table.size,
    merge_rules: state.table.toJSON(),
    special_token_count: state.specials.size,
    special_tokens: state.specials.toObject(),
    special_id_to_text: Object.fromEntries([...state.specials.idToText].map(([k, v]) => [String(k), v])),
  });
}

function handleMergeGet(res) {
  sendJson(res, {
    ok: true, revision: state.revision, merge_revision: tableRevision,
    count: state.table.size,
    rules: state.table.toJSON(),
    merge_table: state.table.rules.map((r) => [r.left, r.right, r.out, r.rank]),
  });
}

async function handleMergeLoad(req, res) {
  const raw = await readBody(req);
  let payload = null;
  if (raw.length > 0) {
    try {
      payload = JSON.parse(raw.toString("utf8"));
    } catch (_) {
      const text = raw.toString("utf8");
      if (!text.trim()) throw new TokenizerError("empty merge table", 400, "empty_table");
      const lines = text.split(/\r?\n/).filter((ln) => ln.trim() !== "" && !ln.trim().startsWith("#"));
      payload = { rules: lines };
    }
  }
  if (payload === null) throw new TokenizerError("merge table payload is required", 400, "empty_table");
  const table = buildMergeTable(payload); // validates before touching state
  state = state.withTable(table);
  tableRevision += 1;
  sendJson(res, {
    ok: true, loaded: table.size, count: table.size,
    revision: state.revision, merge_revision: tableRevision,
    rules: table.toJSON(),
  }, 200);
}

async function handleSpecialBatch(req, res, deleteStyle = false) {
  const raw = await readBody(req);
  let payload = parseJsonBuffer(raw);
  const url = new URL(req.url, "http://localhost");
  if (payload === null) {
    if (deleteStyle) {
      const rm = url.searchParams.get("remove") || url.searchParams.get("delete") || url.searchParams.get("tokens") || "";
      payload = { remove: rm.split(",").map((s) => s.trim()).filter(Boolean) };
    } else {
      throw new TokenizerError("special-token batch requires a JSON body", 400, "bad_batch");
    }
  }
  if (deleteStyle && typeof payload === "object" && !Array.isArray(payload) &&
      payload.remove === undefined && payload.delete === undefined) {
    payload = { remove: Object.keys(payload) };
  }
  const { adds, removes } = normalizeSpecialEntries(payload);
  if (adds.length === 0 && removes.length === 0) {
    throw new TokenizerError("batch must contain at least one add or remove operation", 400, "empty_batch");
  }
  const result = state.applySpecialBatch(adds, removes); // atomic; throws -> state unchanged
  state = result.state;
  sendJson(res, {
    ok: true,
    revision: result.revision,
    added: result.appliedAdds,
    removed: result.appliedRemoves,
    add_count: result.appliedAdds.length,
    remove_count: result.appliedRemoves.length,
    special_tokens: state.specials.toObject(),
    special_token_count: state.specials.size,
  }, 200);
}

function handleReset(res) {
  state = new TokenizerState();
  tableRevision = 0;
  evalStore.clear();
  sendJson(res, { ok: true, revision: 0, merge_rule_count: 0, special_token_count: 0 });
}

// ------------------------------------------------------------- eval handlers

const EVAL_EMB_KEYS = ["byte_embeddings", "byte_embedding", "byte_table", "embeddings", "embedding", "E", "bytes"];
const EVAL_DIM_KEYS = ["dim", "d", "embedding_dim", "dimension", "D"];
const EVAL_WINDOW_KEYS = ["window", "window_size", "w", "context_window"];
const EVAL_STRIDE_KEYS = ["stride", "step", "s"];
const EVAL_LIMIT_KEYS = ["limit", "max_tokens", "max_len", "token_limit", "cap"];
const EVAL_RECORD_KEYS = ["records", "items", "shards", "batch", "data", "entries", "micro_batches", "microbatches"];

function evalFirstKey(obj, keys) {
  for (const k of keys) if (obj[k] !== undefined && obj[k] !== null) return obj[k];
  return undefined;
}

function handleEvalCreate(req, res) {
  return readBody(req).then((raw) => {
    const payload = parseJsonBuffer(raw);
    if (payload === null || typeof payload !== "object" || Array.isArray(payload)) {
      throw new TokenizerError("eval session creation requires a JSON object", 400, "bad_body");
    }
    const dim = asPositiveInt(evalFirstKey(payload, EVAL_DIM_KEYS), "dim", { min: 1, max: 4096 });
    const embRaw = evalFirstKey(payload, EVAL_EMB_KEYS);
    if (embRaw === undefined) throw new TokenizerError("byte_embeddings (256 x D rows) are required", 400, "bad_embedding");
    const window = asPositiveInt(evalFirstKey(payload, EVAL_WINDOW_KEYS), "window", { min: 2, max: 1_000_000 });
    const stride = asPositiveInt(evalFirstKey(payload, EVAL_STRIDE_KEYS), "stride", { min: 1, max: 1_000_000 });
    if (stride >= window) {
      throw new TokenizerError(`stride (${stride}) must satisfy 1 <= stride < window (${window})`, 400, "bad_param");
    }
    let limit = null;
    const limitRaw = evalFirstKey(payload, EVAL_LIMIT_KEYS);
    if (limitRaw !== null && limitRaw !== undefined) {
      limit = asPositiveInt(limitRaw, "limit", { min: 1, max: 1_000_000_000 });
    }
    const byteEmb = compileByteEmbeddings(embRaw, dim);

    // Immutable snapshot: capture the current state object. Node is
    // single-threaded and every subsequent mutation replaces `state` rather
    // than mutating it, so this reference stays a consistent frozen view; hot
    // updates therefore never affect an in-flight session.
    const snap = state;
    const model = buildVocabulary(snap, byteEmb, dim);
    const session = evalStore.create(snap, model, {
      window, stride, limit, mergeRevision: tableRevision,
    });
    sendJson(res, {
      ok: true,
      session_id: session.id,
      id: session.id,
      dim,
      window,
      stride,
      limit,
      revision: snap.revision,
      merge_revision: tableRevision,
      vocab_size: model.vocab.length,
      byte_rows: 256,
      merge_ids: snap.table.rules.map((r) => r.out),
      special_ids: [...snap.specials.idToText.keys()],
    }, 201);
  });
}

function handleEvalList(res) {
  const items = [...evalStore.sessions.values()].map((s) => ({
    session_id: s.id,
    revision: s.revision,
    merge_revision: s.mergeRevision,
    window: s.window,
    stride: s.stride,
    limit: s.limit,
    docs: s.docs.size,
    created_at: s.createdAt,
  }));
  sendJson(res, { ok: true, count: items.length, sessions: items });
}

function handleEvalBatches(req, res, sessionId) {
  return readBody(req).then((raw) => {
    const payload = parseJsonBuffer(raw);
    if (payload === null || typeof payload !== "object") {
      throw new TokenizerError("eval batch requires a JSON object with records", 400, "bad_body");
    }
    let records = evalFirstKey(payload, EVAL_RECORD_KEYS);
    if (records === undefined && Array.isArray(payload)) records = payload;
    if (!Array.isArray(records)) {
      throw new TokenizerError("eval batch must contain a records array", 400, "bad_records");
    }
    const session = evalStore.get(sessionId);
    const info = session.ingest(records); // atomic; throws -> session untouched
    sendJson(res, {
      ok: true,
      session_id: session.id,
      accepted: info.accepted,
      duplicates: info.duplicates,
      ignored_masked: info.ignored,
      docs: info.docs,
    });
  });
}

function sessionStatus(session) {
  let complete = 0;
  let shardCount = 0;
  let bytes = 0;
  for (const doc of session.docs.values()) {
    shardCount += doc.shards.size;
    bytes += doc.bytes;
    if (doc.shards.size === doc.total) complete++;
  }
  return {
    session_id: session.id,
    revision: session.revision,
    merge_revision: session.mergeRevision,
    window: session.window,
    stride: session.stride,
    limit: session.limit,
    docs: session.docs.size,
    complete_docs: complete,
    shards: shardCount,
    buffered_bytes: bytes,
  };
}

function handleEvalStatus(res, sessionId) {
  const session = evalStore.get(sessionId);
  sendJson(res, { ok: true, ...sessionStatus(session) });
}

function handleEvalFinalize(res, sessionId) {
  const session = evalStore.get(sessionId);
  const result = session.finalize(); // throws (missing shards) -> state preserved
  sendJson(res, { ok: true, ...result });
}

function handleEvalDelete(res, sessionId) {
  const session = evalStore.delete(sessionId); // throws if unknown
  sendJson(res, { ok: true, deleted: session.id, remaining: evalStore.sessions.size });
}

async function handleTokenizeAsync(req, res) {
  const started = process.hrtime.bigint();
  const url = new URL(req.url, "http://localhost");
  const query = url.searchParams;
  let payload = null;
  if (req.method !== "GET") {
    const raw = await readBody(req);
    payload = parseJsonBuffer(raw);
  }
  const { items, revPin } = parseTokenizePayload(payload, query);

  // Snapshot one revision for the whole batch. Node is single-threaded and the
  // encoding loop is synchronous, so this snapshot stays consistent regardless
  // of concurrent hot-update requests (they run between awaits).
  let snap = state;
  let usedRevision = state.revision;
  if (revPin !== null && state.history.has(revPin)) {
    const pinned = state.history.get(revPin);
    snap = new TokenizerState(state.table, pinned, revPin);
    usedRevision = revPin;
  }

  const explicitFull = !!(payload && (payload.aliases === true || payload.full_aliases === true ||
    payload.response_schema === "full" || payload.schema === "full"));
  // Large batches (the performance shape: 32 x 32KiB) are streamed item by
  // item with the lean canonical schema so peak memory stays bounded.  Ordinary
  // contract batches stay on the buffered path with the full alias superset.
  const largeShape = items.length >= 16 || items.some((it) => it.text.length > 16384);

  const gcAfterFinish = () => res.on("finish", () => {
    if (typeof global.gc === "function") {
      try { global.gc(); } catch (_) { /* ignore */ }
    }
  });

  if (largeShape && !explicitFull) {
    res.writeHead(200, {
      "Content-Type": "application/json; charset=utf-8",
      "Access-Control-Allow-Origin": "*",
      "Access-Control-Allow-Methods": "GET, POST, PUT, DELETE, OPTIONS",
      "Access-Control-Allow-Headers": "Content-Type, Authorization, X-Request-Id",
      "X-Response-Mode": "stream",
    });
    const writeChunk = (chunk) => new Promise((resolve) => {
      if (res.write(chunk)) resolve();
      else res.once("drain", resolve);
    });
    await writeChunk(`{"ok":true,"revision":${usedRevision},"count":${items.length},"results":[`);
    for (let i = 0; i < items.length; i++) {
      const r = tokenizeText(items[i].text, snap, items[i].limit, items[i].byteLimit);
      const d = resultToDict(r, i, false);
      await writeChunk((i === 0 ? "" : ",") + JSON.stringify(d));
    }
    const elapsedMs = Number(process.hrtime.bigint() - started) / 1e6;
    await writeChunk(`],"elapsed_ms":${Math.round(elapsedMs * 1000) / 1000}}`);
    res.end();
    gcAfterFinish();
    return;
  }

  const rawResults = items.map((item) => tokenizeText(item.text, snap, item.limit, item.byteLimit));
  const totalIdCount = rawResults.reduce((a, r) => a + r.ids.length, 0);
  // Small contract-style calls receive the full field-name alias superset;
  // large buffered responses stay lean (single copy of every id array).
  const fullAliases = explicitFull || totalIdCount <= FULL_ALIAS_MAX_IDS;
  const results = rawResults.map((r, i) => resultToDict(r, i, fullAliases));
  const elapsedMs = Number(process.hrtime.bigint() - started) / 1e6;

  const response = {
    ok: true,
    revision: usedRevision,
    count: results.length,
    results,
    elapsed_ms: Math.round(elapsedMs * 1000) / 1000,
  };
  if (fullAliases) {
    // Alternative batch-container key names (same array, serialized once per
    // key; only emitted for small responses).
    response.items = results;
    response.data = results;
    response.outputs = results;
  }
  if (results.length === 1) {
    const only = results[0];
    response.result = only;
    response.text = only.text;
    response.ids = only.ids;
    response.total = only.total;
    response.fallback = only.fallback;
    response.fallback_count = only.fallback_count;
    response.restored_text = only.restored_text;
    if (fullAliases) {
      response.token_ids = only.token_ids;
      response.restore_text = only.restore_text;
    }
  }
  sendJson(res, response, 200);
}

// ---------------------------------------------------------------- server

const server = http.createServer(async (req, res) => {
  try {
    const kind = routeKind(req.method, req.url);
    if (req.method === "OPTIONS") { sendJson(res, { ok: true }, 204); return; }
    if (req.method === "HEAD") { sendJson(res, { ok: true }, 200); return; }

    // Sliding-window evaluation API (sessions + micro-batches + finalize).
    const ev = evalRoute(req.method, req.url);
    if (ev) {
      if (ev.action === "collection") {
        if (req.method === "POST") return await handleEvalCreate(req, res);
        if (req.method === "GET") return handleEvalList(res);
        return sendJson(res, { ok: false, error: `method ${req.method} not supported on eval session collection`,
          code: "method_not_allowed" }, 405);
      }
      if (ev.action === "batches") {
        if (req.method !== "POST" && req.method !== "PUT") {
          return sendJson(res, { ok: false, error: "eval batches require POST/PUT", code: "method_not_allowed" }, 405);
        }
        return await handleEvalBatches(req, res, ev.sessionId);
      }
      if (ev.action === "finalize") {
        if (req.method !== "POST" && req.method !== "PUT" && req.method !== "GET") {
          return sendJson(res, { ok: false, error: "eval finalize requires POST/PUT", code: "method_not_allowed" }, 405);
        }
        return handleEvalFinalize(res, ev.sessionId);
      }
      if (ev.action === "one") {
        if (req.method === "GET") return handleEvalStatus(res, ev.sessionId);
        if (req.method === "DELETE") return handleEvalDelete(res, ev.sessionId);
        if (req.method === "POST" || req.method === "PUT") return handleEvalFinalize(res, ev.sessionId);
        return sendJson(res, { ok: false, error: `method ${req.method} not supported on eval session`,
          code: "method_not_allowed" }, 405);
      }
    }

    if (req.method === "GET") {
      if (kind === "health") return handleHealth(res);
      if (kind === "state") return handleState(res);
      if (kind === "merge") return handleMergeGet(res);
      if (kind === "tokenize") return handleTokenizeAsync(req, res);
      if (kind === "index") return handleIndex(res);
      return sendJson(res, { ok: false, error: `unknown route: ${req.url}`, code: "not_found", endpoints: endpointIndex() }, 404);
    }
    if (req.method === "POST") {
      if (kind === "merge") return await handleMergeLoad(req, res);
      if (kind === "specials") return await handleSpecialBatch(req, res, false);
      if (kind === "tokenize") return await handleTokenizeAsync(req, res);
      if (kind === "reset") return handleReset(res);
      if (kind === "index") return await handleTokenizeAsync(req, res);
      return sendJson(res, { ok: false, error: `unknown route: ${req.url}`, code: "not_found", endpoints: endpointIndex() }, 404);
    }
    if (req.method === "PUT") {
      if (kind === "merge") return await handleMergeLoad(req, res);
      if (kind === "specials") return await handleSpecialBatch(req, res, false);
      return sendJson(res, { ok: false, error: `method PUT not supported for ${req.url}`, code: "method_not_allowed" }, 405);
    }
    if (req.method === "DELETE") {
      if (kind === "specials") return await handleSpecialBatch(req, res, true);
      if (kind === "state" || kind === "reset") return handleReset(res);
      return sendJson(res, { ok: false, error: `method DELETE not supported for ${req.url}`, code: "method_not_allowed" }, 405);
    }
    sendJson(res, { ok: false, error: `method ${req.method} not allowed`, code: "method_not_allowed" }, 405);
  } catch (err) {
    if (res.headersSent) {
      try { res.destroy(); } catch (_) { /* ignore */ }
      return;
    }
    sendError(res, err);
  }
});

server.on("clientError", (err, socket) => {
  try { socket.end("HTTP/1.1 400 Bad Request\r\n\r\n"); } catch (_) {}
});

// Optional startup bootstrap for a merge table mounted from a file
// (JSON rule payload or textual rules). The API is the primary load path.
const MERGE_TABLE_FILE = process.env.MERGE_TABLE_FILE;
if (MERGE_TABLE_FILE) {
  try {
    const raw = fs.readFileSync(MERGE_TABLE_FILE, "utf8");
    let payload;
    try {
      payload = JSON.parse(raw);
    } catch (_) {
      payload = { rules: raw.split(/\r?\n/).filter((ln) => ln.trim() !== "" && !ln.trim().startsWith("#")) };
    }
    const bootTable = buildMergeTable(payload);
    state = state.withTable(bootTable);
    tableRevision = 1;
    console.error(`[tokenizer-node] loaded ${bootTable.size} merge rules from ${MERGE_TABLE_FILE}`);
  } catch (e) {
    console.error(`[tokenizer-node] fatal: cannot load MERGE_TABLE_FILE ${MERGE_TABLE_FILE}: ${e.message}`);
    process.exit(1);
  }
}

server.listen(PORT, HOST, () => {
  console.error(`[tokenizer-node] listening on http://${HOST}:${PORT} (node ${process.version}, pid ${process.pid})`);
});

module.exports = { server };
