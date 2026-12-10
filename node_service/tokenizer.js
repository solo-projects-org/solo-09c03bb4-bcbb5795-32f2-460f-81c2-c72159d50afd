// Byte-level BPE tokenizer engine (Node.js, zero dependencies).
//
// Semantics are kept identical to the Python reference in ../app/engine.py:
//   * bytes 0..255 are base ids
//   * merge rules are validated in load order: inputs must already exist
//     (bytes or earlier outputs), output ids are >= 256 and unique
//   * special tokens match first, left-to-right / earliest start / longest
//     at the same start, non-overlapping
//   * ordinary byte segments are rewritten by repeatedly merging the adjacent
//     pair with the smallest rank; equal rank -> leftmost current pair
//   * a limit cuts the token prefix and rolls back whole tokens that intersect
//     the trailing incomplete UTF-8 sequence
//
// The whole pipeline runs on the UTF-8 byte buffer, so multibyte handling and
// byte intervals are exact and there is no UTF-16 surrogate ambiguity.

"use strict";

const BYTE_COUNT = 256;
const MIN_NEW_ID = 256;
const PAIR_BASE = 0x100000000; // 2^32, exact for ids < 2^21

function pairKey(a, b) {
  return a * PAIR_BASE + b;
}

class TokenizerError extends Error {
  constructor(message, status = 400, code = "invalid") {
    super(message);
    this.name = "TokenizerError";
    this.status = status;
    this.code = code;
  }
}

// ---------------------------------------------------------------- merge table

function asInt(value, what) {
  if (typeof value === "boolean") {
    throw new TokenizerError(`${what} must be an integer, got boolean`, 400, "bad_type");
  }
  if (typeof value === "number" && Number.isInteger(value)) return value;
  if (typeof value === "string") {
    const s = value.trim();
    let n;
    if (/^0x[0-9a-f]+$/i.test(s)) n = parseInt(s, 16);
    else if (/^-?\d+$/.test(s)) n = parseInt(s, 10);
    else if (s !== "" && Number.isFinite(Number(s))) n = Math.trunc(Number(s));
    else throw new TokenizerError(`${what} is not an integer: ${String(value)}`, 400, "bad_type");
    return n;
  }
  throw new TokenizerError(`${what} must be an integer, got ${typeof value}`, 400, "bad_type");
}

const LEFT_KEYS = ["left", "l", "a", "x", "first", "lhs_left", "left_id"];
const RIGHT_KEYS = ["right", "r", "b", "y", "second", "lhs_right", "right_id"];
const OUT_KEYS = ["id", "out", "output", "to", "new_id", "new", "result", "out_id", "output_id"];
const RANK_KEYS = ["rank", "priority", "order", "weight", "score", "r"];
const PAIR_KEYS = ["pair", "p", "lhs", "inputs", "tuple"];

function pickKey(obj, keys) {
  for (const k of keys) if (obj[k] !== undefined && obj[k] !== null) return obj[k];
  return undefined;
}

const RULE_TEXT_RE = /\((\d+)\s*,\s*(\d+)\)\s*(?:->|=>|→|=)\s*(\d+)(?:\s*(?:rank|#)?\s*(\d+))?/i;

function parseRuleText(line, index) {
  const s = String(line).trim();
  if (!s || s.startsWith("#")) {
    throw new TokenizerError(`merge rule #${index + 1}: empty line`, 400, "bad_rule");
  }
  const m = RULE_TEXT_RE.exec(s);
  if (m) {
    return [Number(m[1]), Number(m[2]), Number(m[3]), m[4] ? Number(m[4]) : null];
  }
  const nums = s.match(/\d+/g);
  if (nums && nums.length >= 3) {
    return [Number(nums[0]), Number(nums[1]), Number(nums[2]), nums.length >= 4 ? Number(nums[3]) : null];
  }
  throw new TokenizerError(`merge rule #${index + 1}: cannot parse ${JSON.stringify(line)}`, 400, "bad_rule");
}

function extractRuleParts(rule, index) {
  const prefix = `merge rule #${index + 1}`;
  if (Array.isArray(rule)) {
    if (rule.length === 2 && Array.isArray(rule[0])) {
      return [asInt(rule[0][0], `${prefix}.left`), asInt(rule[0][1], `${prefix}.right`),
        asInt(rule[1], `${prefix}.id`), null];
    }
    if (rule.length >= 3) {
      return [asInt(rule[0], `${prefix}.left`), asInt(rule[1], `${prefix}.right`),
        asInt(rule[2], `${prefix}.id`), rule.length >= 4 && rule[3] !== null && rule[3] !== undefined
          ? asInt(rule[3], `${prefix}.rank`) : null];
    }
    throw new TokenizerError(`${prefix}: expected [left, right, id], got ${JSON.stringify(rule)}`, 400, "bad_rule");
  }
  if (rule !== null && typeof rule === "object") {
    let pair = pickKey(rule, PAIR_KEYS);
    let a, b;
    if (pair !== undefined) {
      if (Array.isArray(pair) && pair.length >= 2) {
        a = pair[0]; b = pair[1];
      } else if (pair !== null && typeof pair === "object") {
        a = pickKey(pair, LEFT_KEYS); b = pickKey(pair, RIGHT_KEYS);
      } else {
        throw new TokenizerError(`${prefix}: bad pair ${JSON.stringify(pair)}`, 400, "bad_rule");
      }
    } else {
      a = pickKey(rule, LEFT_KEYS);
      b = pickKey(rule, RIGHT_KEYS);
    }
    const out = pickKey(rule, OUT_KEYS);
    if (a === undefined || b === undefined || out === undefined) {
      throw new TokenizerError(`${prefix}: need left/right/output ids, got keys ${Object.keys(rule).join(",")}`,
        400, "bad_rule");
    }
    let rank = null;
    for (const k of RANK_KEYS) {
      if (rule[k] !== undefined && rule[k] !== null) { rank = rule[k]; break; }
    }
    return [asInt(a, `${prefix}.left`), asInt(b, `${prefix}.right`), asInt(out, `${prefix}.id`),
      rank === null ? null : asInt(rank, `${prefix}.rank`)];
  }
  if (typeof rule === "string") return parseRuleText(rule, index);
  throw new TokenizerError(`${prefix}: unsupported rule type ${typeof rule}`, 400, "bad_rule");
}

class MergeTable {
  constructor(rules) {
    this.rules = rules; // [{left,right,out,rank,order}]
    this.rankByPair = new Map();
    this.outByPair = new Map();
    this.outputIds = new Set(rules.map((r) => r.out));
    for (const r of rules) {
      const key = pairKey(r.left, r.right);
      if (!this.outByPair.has(key)) {
        this.rankByPair.set(key, r.rank);
        this.outByPair.set(key, r.out);
      }
    }
  }
  get size() { return this.rules.length; }
  toJSON() {
    return this.rules.map((r) => ({ left: r.left, right: r.right, id: r.out, rank: r.rank }));
  }
}

function buildMergeTable(rawRules) {
  let raw = rawRules;
  if (raw !== null && typeof raw === "object" && !Array.isArray(raw) && typeof raw === "object") {
    for (const w of ["rules", "merge_table", "merges", "merge_rules", "table", "data", "items"]) {
      if (raw[w] !== undefined) { raw = raw[w]; break; }
    }
    if (raw === rawRules) {
      if ("left" in raw || "pair" in raw) raw = [rawRules];
      else if (typeof raw.text === "string") raw = raw.text.split(/\r?\n/);
      else throw new TokenizerError("merge table payload must be a list of rules", 400, "bad_table");
    }
  }
  if (typeof raw === "string") {
    raw = raw.split(/\r?\n/).filter((ln) => ln.trim() && !ln.trim().startsWith("#"));
  }
  if (!Array.isArray(raw)) {
    throw new TokenizerError("merge table must be a list of rules", 400, "bad_table");
  }

  const rules = [];
  const known = new Set();
  for (let i = 0; i < BYTE_COUNT; i++) known.add(i);
  const seenPairs = new Map();

  for (let i = 0; i < raw.length; i++) {
    const [a, b, out, rankRaw] = extractRuleParts(raw[i], i);
    if (a < 0 || b < 0 || out < 0) {
      throw new TokenizerError(`merge rule #${i + 1}: ids must be non-negative`, 400, "bad_rule");
    }
    if (!known.has(a)) {
      throw new TokenizerError(
        `merge rule #${i + 1} (${a},${b})->${out}: left id ${a} is not an existing id ` +
        `(bytes 0..255 or an earlier rule output)`, 409, "unknown_reference");
    }
    if (!known.has(b)) {
      throw new TokenizerError(
        `merge rule #${i + 1} (${a},${b})->${out}: right id ${b} is not an existing id`,
        409, "unknown_reference");
    }
    if (out < MIN_NEW_ID) {
      throw new TokenizerError(`merge rule #${i + 1}: new output id ${out} must be >= ${MIN_NEW_ID}`,
        409, "bad_output_id");
    }
    if (known.has(out)) {
      throw new TokenizerError(
        `merge rule #${i + 1}: output id ${out} already exists (byte or earlier rule)`,
        409, "duplicate_id");
    }
    const key = pairKey(a, b);
    if (seenPairs.has(key)) {
      throw new TokenizerError(
        `merge rule #${i + 1}: pair (${a},${b}) already mapped by rule #${seenPairs.get(key) + 1}`,
        409, "duplicate_pair");
    }
    const rank = rankRaw === null ? i : rankRaw;
    rules.push({ left: a, right: b, out, rank, order: i });
    known.add(out);
    seenPairs.set(key, i);
  }
  return new MergeTable(rules);
}

// ---------------------------------------------------------------- special index

class SpecialIndex {
  constructor(revision, mapping) {
    this.revision = revision;
    this.mapping = new Map(Object.entries(mapping).map(([k, v]) => [k, Number(v)]));
    this.idToText = new Map();
    this.trie = new Map(); // byte -> node Map; terminal at key -1 -> id
    this.maxBytes = 0;
    for (const [text, id] of this.mapping) {
      this.idToText.set(id, text);
      const buf = Buffer.from(text, "utf8");
      if (buf.length > this.maxBytes) this.maxBytes = buf.length;
      let node = this.trie;
      for (const byte of buf) {
        let next = node.get(byte);
        if (!next) { next = new Map(); node.set(byte, next); }
        node = next;
      }
      node.set(-1, id);
    }
  }

  // Longest special match starting at byte position pos in buf.
  // Returns {end, id} or null.
  matchAt(buf, pos) {
    let node = this.trie;
    let bestEnd = -1;
    let bestId = null;
    const n = buf.length;
    let j = pos;
    while (j < n) {
      const next = node.get(buf[j]);
      if (!next) break;
      node = next;
      j++;
      const tid = node.get(-1);
      if (tid !== undefined) { bestEnd = j; bestId = tid; }
    }
    if (bestId === null) return null;
    return { end: bestEnd, id: bestId };
  }
  get size() { return this.mapping.size; }
  toObject() { return Object.fromEntries(this.mapping); }
}

// ---------------------------------------------------------------- special batch normalization

function addEntry(adds, token, tid) {
  if (token !== null && typeof token === "object" && !Array.isArray(token)) {
    const d = token;
    const name = pickKey(d, ["token", "text", "name", "value", "word", "special_token", "string"]);
    let idv = pickKey(d, ["id", "token_id", "tid", "new_id", "value", "tokenId"]);
    addEntry(adds, name, idv);
    return;
  }
  if (Array.isArray(token)) {
    if (token.length >= 2) addEntry(adds, token[0], token[1]);
    else if (token.length === 1) addEntry(adds, token[0], null);
    else throw new TokenizerError("special token entry must be [text, id] or {token, id}", 400, "bad_special");
    return;
  }
  if (token === null || token === undefined) {
    throw new TokenizerError("special token text is required", 400, "empty_special");
  }
  const name = typeof token === "string" ? token : String(token);
  if (name === "") throw new TokenizerError("special token text must be non-empty", 400, "empty_special");
  let idInt = null;
  if (tid !== null && tid !== undefined) idInt = asInt(tid, `special token ${JSON.stringify(name)} id`);
  adds.push([name, idInt]);
}

function removeEntry(removes, token) {
  if (token !== null && typeof token === "object" && !Array.isArray(token)) {
    const name = pickKey(token, ["token", "text", "name", "value", "word", "special_token"]);
    removeEntry(removes, name);
    return;
  }
  if (Array.isArray(token)) { removeEntry(removes, token[0]); return; }
  if (token === null || token === undefined || typeof token !== "string" || token === "") {
    throw new TokenizerError("removed special token must be a non-empty string", 400, "empty_special");
  }
  removes.push(token);
}

function normalizeSpecialEntries(raw) {
  const adds = [];
  const removes = [];

  if (Array.isArray(raw)) {
    for (const e of raw) {
      if (e !== null && typeof e === "object" && !Array.isArray(e) &&
          ("op" in e || "action" in e || "type" in e)) {
        const action = String(e.op || e.action || e.type || "add").toLowerCase();
        if (["remove", "delete", "del", "rm"].includes(action)) removeEntry(removes, e);
        else addEntry(adds, e);
      } else {
        addEntry(adds, e);
      }
    }
    return { adds, removes };
  }
  if (raw === null || typeof raw !== "object") {
    throw new TokenizerError("special-token batch payload must be an object or list", 400, "bad_special_batch");
  }

  for (const opKey of ["operations", "ops", "changes", "batch", "items"]) {
    if (Array.isArray(raw[opKey])) {
      for (const op of raw[opKey]) {
        if (op === null || typeof op !== "object") {
          throw new TokenizerError("each operation must be an object", 400, "bad_batch");
        }
        const action = String(op.op || op.action || op.type || "add").toLowerCase();
        if (["remove", "delete", "del", "rm"].includes(action)) removeEntry(removes, op);
        else addEntry(adds, op);
      }
      return { adds, removes };
    }
  }

  let handled = false;
  for (const addKey of ["add", "adds", "upsert", "put", "set", "create"]) {
    if (raw[addKey] !== undefined) {
      handled = true;
      const payload = raw[addKey];
      if (Array.isArray(payload)) {
        for (const e of payload) addEntry(adds, e);
      } else if (payload !== null && typeof payload === "object") {
        const entries = Object.entries(payload);
        const allNumeric = entries.every(([, v]) => typeof v === "number" || typeof v === "string");
        if (allNumeric) {
          for (const [name, tid] of entries) addEntry(adds, name, tid);
        } else {
          for (const [name, spec] of entries) {
            if (spec !== null && typeof spec === "object") addEntry(adds, { ...spec, token: spec.token ?? name });
            else addEntry(adds, name, spec);
          }
        }
      } else {
        throw new TokenizerError(`${addKey} must be a mapping or list`, 400, "bad_special_batch");
      }
      break;
    }
  }
  for (const rmKey of ["remove", "removes", "delete", "deletes", "rm", "drop"]) {
    if (raw[rmKey] !== undefined) {
      handled = true;
      const payload = raw[rmKey];
      if (typeof payload === "string") removeEntry(removes, payload);
      else if (Array.isArray(payload)) for (const e of payload) removeEntry(removes, e);
      else throw new TokenizerError(`${rmKey} must be a string or list`, 400, "bad_special_batch");
      break;
    }
  }
  if (!handled) {
    let mappingPayload = raw;
    for (const mapKey of ["special_tokens", "specials", "tokens", "special", "specialToken", "special_tokens_map"]) {
      if (raw[mapKey] !== undefined) { mappingPayload = raw[mapKey]; break; }
    }
    if (Array.isArray(mappingPayload)) {
      for (const e of mappingPayload) addEntry(adds, e);
    } else if (mappingPayload !== null && typeof mappingPayload === "object") {
      for (const [name, tid] of Object.entries(mappingPayload)) {
        if (tid !== null && typeof tid === "object") addEntry(adds, { ...tid, token: tid.token ?? name });
        else addEntry(adds, name, tid);
      }
    } else {
      throw new TokenizerError("special batch must contain add/remove or a token mapping", 400, "bad_special_batch");
    }
  }
  return { adds, removes };
}

// ---------------------------------------------------------------- state

class TokenizerState {
  constructor(table = new MergeTable([]), specials = new SpecialIndex(0, {}), revision = 0) {
    this.table = table;
    this.specials = specials;
    this.revision = revision;
    this.history = new Map([[revision, specials]]);
  }
  withTable(table) {
    const s = new TokenizerState(table, this.specials, this.revision);
    s.history = new Map(this.history);
    return s;
  }
  applySpecialBatch(adds, removes) {
    const currentMap = new Map(this.specials.mapping);
    const currentIds = new Set(this.specials.idToText.keys());
    const mergeIds = new Set(this.table.outputIds);

    const newMap = new Map(currentMap);
    const newIdToText = new Map(this.specials.idToText);
    const appliedAdds = [];
    const appliedRemoves = [];
    const usedIds = new Set([...currentIds, ...mergeIds]);
    for (let i = 0; i < BYTE_COUNT; i++) usedIds.add(i);
    let autoId = MIN_NEW_ID;
    while (usedIds.has(autoId)) autoId++;

    const seenRm = new Set();
    for (const name of removes) {
      if (seenRm.has(name)) {
        throw new TokenizerError(`duplicate removal of special token ${JSON.stringify(name)}`, 409, "conflict");
      }
      seenRm.add(name);
      if (!newMap.has(name)) {
        throw new TokenizerError(`cannot remove special token ${JSON.stringify(name)}: not present`, 409, "not_found");
      }
    }
    for (const name of removes) {
      const tid = newMap.get(name);
      newMap.delete(name);
      newIdToText.delete(tid);
      usedIds.delete(tid);
      appliedRemoves.push(name);
    }

    const seenAddNames = new Map(); // name -> id
    const seenAddIds = new Map();  // id -> name
    for (const [name, tidRaw] of adds) {
      let tid = tidRaw;
      if (seenAddNames.has(name)) {
        const prev = seenAddNames.get(name);
        if (tid !== null && tid !== undefined && tid !== prev) {
          throw new TokenizerError(
            `special token ${JSON.stringify(name)} added twice with conflicting ids ${prev} and ${tid}`,
            409, "conflict");
        }
        tid = prev;
      }
      if (tid === null || tid === undefined) {
        tid = autoId;
        while (usedIds.has(tid)) tid++;
        autoId = tid + 1;
      }
      if (tid < MIN_NEW_ID) {
        throw new TokenizerError(
          `special token ${JSON.stringify(name)} id ${tid} collides with reserved byte id range 0..255`,
          409, "conflict");
      }
      if (mergeIds.has(tid)) {
        throw new TokenizerError(
          `special token ${JSON.stringify(name)} id ${tid} conflicts with a merge-rule output id`,
          409, "id_conflict");
      }
      if (seenAddIds.has(tid) && seenAddIds.get(tid) !== name) {
        throw new TokenizerError(
          `special id ${tid} assigned to both ${JSON.stringify(seenAddIds.get(tid))} and ${JSON.stringify(name)}`,
          409, "id_conflict");
      }
      const existing = currentMap.get(name);
      if (existing !== undefined && existing !== tid) {
        throw new TokenizerError(
          `special token ${JSON.stringify(name)} already exists with id ${existing}; ` +
          `cannot change to ${tid} in a batch (remove it first)`, 409, "conflict");
      }
      const existingText = newIdToText.get(tid);
      if (existingText !== undefined && existingText !== name) {
        throw new TokenizerError(
          `special id ${tid} already used by special token ${JSON.stringify(existingText)}`,
          409, "id_conflict");
      }
      seenAddNames.set(name, tid);
      seenAddIds.set(tid, name);
    }

    for (const [name, tid] of seenAddNames) {
      if (newMap.has(name) && newMap.get(name) === tid) {
        appliedAdds.push({ token: name, id: tid });
        continue;
      }
      const oldTid = newMap.get(name);
      if (oldTid !== undefined) newIdToText.delete(oldTid);
      newMap.set(name, tid);
      newIdToText.set(tid, name);
      usedIds.add(tid);
      appliedAdds.push({ token: name, id: tid });
    }

    const newRevision = this.revision + 1;
    const newSpecials = new SpecialIndex(newRevision, Object.fromEntries(newMap));
    const newState = new TokenizerState(this.table, newSpecials, newRevision);
    newState.history = new Map(this.history);
    newState.history.set(newRevision, newSpecials);
    return { state: newState, revision: newRevision, appliedAdds, appliedRemoves };
  }
}

// ---------------------------------------------------------------- BPE core

// Min-heap entries are [rank, leftNodeIndex].  The right endpoint and the
// current pair ids are recomputed at pop time from the linked list; stale
// entries stay small and are rejected by the current-rank check.
function heapLess(x, y) {
  return x[0] < y[0] || (x[0] === y[0] && x[1] < y[1]);
}
function heapPush(h, e) {
  h.push(e);
  let i = h.length - 1;
  while (i > 0) {
    const p = (i - 1) >> 1;
    if (heapLess(h[i], h[p])) { const t = h[i]; h[i] = h[p]; h[p] = t; i = p; }
    else break;
  }
}
function heapPop(h) {
  const top = h[0];
  const last = h.pop();
  if (h.length > 0) {
    h[0] = last;
    let i = 0;
    const n = h.length;
    for (;;) {
      const l = (i << 1) + 1;
      const r = l + 1;
      let m = i;
      if (l < n && heapLess(h[l], h[m])) m = l;
      if (r < n && heapLess(h[r], h[m])) m = r;
      if (m === i) break;
      const t = h[i]; h[i] = h[m]; h[m] = t;
      i = m;
    }
  }
  return top;
}

// Encode a byte segment `buf[segStart..segEnd)`. Returns array of
// [id, localStart, localEnd] intervals into the segment view.
function bpeEncodeSegment(buf, segStart, segEnd, table) {
  const n = segEnd - segStart;
  if (n === 0) return [];
  if (n === 1 || table.rules.length === 0) {
    const out = new Array(n);
    for (let i = 0; i < n; i++) out[i] = [buf[segStart + i], i, i + 1];
    return out;
  }

  const tid = new Array(n);
  for (let i = 0; i < n; i++) tid[i] = buf[segStart + i];
  const prv = new Array(n);
  const nxt = new Array(n);
  const beg = new Array(n);
  const end = new Array(n);
  for (let i = 0; i < n; i++) {
    prv[i] = i - 1;
    nxt[i] = i + 1;
    beg[i] = i;
    end[i] = i + 1;
  }
  nxt[n - 1] = -1;
  const alive = new Uint8Array(n).fill(1);

  const rankByPair = table.rankByPair;
  const outByPair = table.outByPair;
  const heap = [];

  for (let i = 0; i < n - 1; i++) {
    const rank = rankByPair.get(pairKey(tid[i], tid[i + 1]));
    if (rank !== undefined) heapPush(heap, [rank, i]);
  }

  while (heap.length > 0) {
    const e = heapPop(heap);
    const wantRank = e[0];
    const u = e[1];
    if (!alive[u]) continue;
    const v = nxt[u];
    if (v === -1 || !alive[v] || prv[v] !== u) continue;
    const key = pairKey(tid[u], tid[v]);
    const rank = rankByPair.get(key);
    if (rank === undefined || rank !== wantRank) continue;
    const out = outByPair.get(key);
    if (out === undefined) continue;

    alive[v] = 0;
    tid[u] = out;
    end[u] = end[v];
    const after = nxt[v];
    nxt[u] = after;
    if (after !== -1) prv[after] = u;

    const p = prv[u];
    if (p !== -1) {
      const nr = rankByPair.get(pairKey(tid[p], tid[u]));
      if (nr !== undefined) heapPush(heap, [nr, p]);
    }
    if (after !== -1) {
      const nr = rankByPair.get(pairKey(tid[u], tid[after]));
      if (nr !== undefined) heapPush(heap, [nr, u]);
    }
  }

  const result = [];
  let i = 0; // node 0 is always the surviving head
  while (i !== -1) {
    if (alive[i]) result.push([tid[i], beg[i], end[i]]);
    i = nxt[i];
  }
  return result;
}

// ---------------------------------------------------------------- full text

// Scan the UTF-8 prefix [0, len) and return the end offset of the longest
// complete UTF-8 sequence prefix (character boundary). Input is a prefix of
// valid UTF-8, so at most one trailing sequence is incomplete.
function utf8ValidPrefixEnd(buf, len) {
  let i = 0;
  while (i < len) {
    const b0 = buf[i];
    let L;
    if (b0 < 0x80) L = 1;
    else if ((b0 & 0xe0) === 0xc0) L = 2;
    else if ((b0 & 0xf0) === 0xe0) L = 3;
    else if ((b0 & 0xf8) === 0xf0) L = 4;
    else return i; // stray continuation / invalid lead
    if (i + L > len) return i; // truncated trailing sequence
    // Validate continuation bytes defensively.
    for (let k = 1; k < L; k++) {
      const cb = buf[i + k];
      if ((cb & 0xc0) !== 0x80) return i;
    }
    i += L;
  }
  return len;
}

// Strict whole-buffer UTF-8 validity over [0, len). Returns true when every
// byte belongs to a well-formed sequence fully contained in the span.
function utf8IsValid(buf, len) {
  return utf8ValidPrefixEnd(buf, len) === len;
}

// Core encode pipeline on a raw UTF-8 buffer. Returns records that partition
// the buffer as {id, s, e} global byte intervals, special tokens matched first
// (left-to-right / earliest start / longest) and ordinary segments BPE-merged.
function encodeBufferToRecords(bytes, state) {
  const specials = state.specials;
  const table = state.table;
  const records = [];
  const n = bytes.length;
  let pos = 0;
  let ordinaryStart = 0;
  const hasSpecials = specials.size > 0;

  const flushOrdinary = (end) => {
    if (end <= ordinaryStart) return;
    const seg = bpeEncodeSegment(bytes, ordinaryStart, end, table);
    for (const [tid, b, e] of seg) {
      records.push({ id: tid, s: ordinaryStart + b, e: ordinaryStart + e });
    }
  };

  while (pos < n) {
    const m = hasSpecials ? specials.matchAt(bytes, pos) : null;
    if (!m) { pos++; continue; }
    flushOrdinary(pos);
    records.push({ id: m.id, s: pos, e: m.end });
    pos = m.end;
    ordinaryStart = pos;
  }
  flushOrdinary(n);
  return records;
}

// Apply a token-count / byte-budget limit with whole-character rollback.
// The retained records are repeatedly shortened while the concatenation of
// their exact byte payloads is not valid UTF-8 ending on a character boundary.
// Re-checking the *concatenation* (rather than the original buffer prefix)
// matters when a merged token swallowed a continuation byte: dropping only the
// token covering the raw-prefix defect can leave the retained payloads with an
// internal hole, which is still illegal UTF-8 and must roll further back.
// Returns {ids, kept, fallback, restoredEnd} where restoredEnd is the byte
// offset in `bytes` up to which retained payloads decode (a character boundary).
function truncateRecords(bytes, records, limit, byteLimit) {
  const total = records.length;
  if (limit === null && byteLimit === null) {
    return { ids: records.map((r) => r.id), kept: total, fallback: 0, restoredEnd: bytes.length };
  }

  let candidate;
  if (byteLimit !== null && limit === null) {
    const kept = [];
    let used = 0;
    for (const r of records) {
      const ln = r.e - r.s;
      if (used + ln > byteLimit) break;
      kept.push(r);
      used += ln;
    }
    candidate = kept;
  } else {
    const capped = Math.max(0, Math.min(limit, total));
    candidate = records.slice(0, capped);
  }

  let kept = candidate.length;
  // Fixpoint: drop whole trailing tokens until the retained payload
  // concatenation (the exact byte spans of the kept prefix) is strict,
  // well-formed UTF-8 ending on a character boundary. The retained records are
  // a prefix partition of the buffer, so their spans concatenate to exactly
  // bytes[0 .. last.e). Re-validating the concatenation rather than the raw
  // buffer prefix matters when a merged token swallowed a continuation byte:
  // dropping only the token covering the raw defect can still leave illegal
  // UTF-8 in the kept payloads, requiring further rollback.
  while (kept > 0 && !utf8IsValid(bytes, candidate[kept - 1].e)) {
    kept--;
  }
  const restoredEnd = kept > 0 ? candidate[kept - 1].e : 0;
  const ids = candidate.slice(0, kept).map((r) => r.id);
  return { ids, kept, fallback: candidate.length - kept, restoredEnd };
}

function tokenizeBuffer(bytes, state, limit = null, byteLimit = null) {
  if (typeof limit === "boolean") {
    throw new TokenizerError("limit must be a non-negative integer", 400, "bad_limit");
  }
  if (limit !== null && (typeof limit !== "number" || !Number.isInteger(limit) || limit < 0)) {
    throw new TokenizerError("limit must be a non-negative integer", 400, "bad_limit");
  }
  if (byteLimit !== null && (typeof byteLimit !== "number" || !Number.isInteger(byteLimit) || byteLimit < 0)) {
    throw new TokenizerError("byte_limit must be a non-negative integer", 400, "bad_byte_limit");
  }
  const records = encodeBufferToRecords(bytes, state);
  const cut = truncateRecords(bytes, records, limit, byteLimit);
  return {
    total: records.length,
    ids: cut.ids,
    fallback: cut.fallback,
    restoredText: bytes.toString("utf8", 0, cut.restoredEnd),
    limit,
    byteLimited: byteLimit !== null && limit === null,
    records,
  };
}

// Return only the retained token ids of a buffer (lean path for the sliding
// window evaluator; avoids the restored-text allocation).
function tokenizeBufferIds(bytes, state, limit = null) {
  const records = encodeBufferToRecords(bytes, state);
  return truncateRecords(bytes, records, limit, null).ids;
}

function tokenizeText(text, state, limit = null, byteLimit = null) {
  if (typeof text !== "string") throw new TokenizerError("text must be a string", 400, "bad_text");
  if (typeof limit === "boolean") {
    throw new TokenizerError("limit must be a non-negative integer", 400, "bad_limit");
  }
  if (limit !== null && (typeof limit !== "number" || !Number.isInteger(limit) || limit < 0)) {
    throw new TokenizerError("limit must be a non-negative integer", 400, "bad_limit");
  }
  if (byteLimit !== null && (typeof byteLimit !== "number" || !Number.isInteger(byteLimit) || byteLimit < 0)) {
    throw new TokenizerError("byte_limit must be a non-negative integer", 400, "bad_byte_limit");
  }

  const bytes = Buffer.from(text, "utf8");
  const r = tokenizeBuffer(bytes, state, limit, byteLimit);
  const inputChars = Array.from(text).length; // code points (matches Python len)
  return {
    total: r.total, ids: r.ids, fallback: r.fallback, restoredText: r.restoredText,
    limit: r.limit, byteLimited: r.byteLimited,
    inputChars, inputBytes: bytes.length,
  };
}

function resultToDict(r, index = 0, fullAliases = false) {
  const d = {
    index,
    // Canonical contract fields (always present, single copy of the id array).
    total: r.total,
    ids: r.ids,
    fallback: r.fallback,
    text: r.restoredText,
    // Cheap scalar aliases for clients using other common field names.
    total_tokens: r.total,
    token_total: r.total,
    length: r.total,
    input_chars: r.inputChars,
    char_total: r.inputChars,
    input_bytes: r.inputBytes,
    byte_total: r.inputBytes,
    fallback_count: r.fallback,
    rolled_back: r.fallback,
    rollback: r.fallback,
    restored_text: r.restoredText,
    restore_text: r.restoredText,
    decoded_text: r.restoredText,
    limit: r.limit,
  };
  // Heavy array aliases are only emitted for small / contract-style responses
  // so that the 32 x 32KiB performance batch stays fast and memory-bounded.
  if (fullAliases) {
    d.token_ids = r.ids;
    d.tokens = r.ids;
    d.retained_ids = r.ids;
  }
  return d;
}

module.exports = {
  TokenizerError, MergeTable, SpecialIndex, TokenizerState,
  buildMergeTable, normalizeSpecialEntries, tokenizeText, resultToDict,
  bpeEncodeSegment, pairKey, utf8ValidPrefixEnd,
  encodeBufferToRecords, truncateRecords, tokenizeBuffer, tokenizeBufferIds,
};
