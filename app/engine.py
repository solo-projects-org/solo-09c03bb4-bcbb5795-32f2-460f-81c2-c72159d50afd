"""Byte-level BPE tokenizer engine for the corpus gateway.

Semantics (from the task contract):

* Single UTF-8 bytes occupy ids 0..255.
* A merge table is loaded in increasing rank order.  Every rule references
  ids that already exist (bytes 0..255 or outputs of earlier rules); every
  new output id is >= 256.
* Special tokens are non-empty literal strings with explicit (or assigned)
  ids.  A batch add/remove is atomic: any illegal or conflicting batch is
  rejected and the current state (including revision) is untouched.
* One tokenize request snapshots one revision, so every item in the batch is
  encoded against the same special-token state even if a hot update lands
  mid-request.
* Special matching is left-to-right, non-overlapping, earliest start wins,
  and at the same start the longest special wins.  The remaining ordinary
  segments are rewritten by repeatedly merging the adjacent pair with the
  smallest rank; ties go to the leftmost pair.
* With a limit, the token prefix is taken and then any trailing token(s)
  that belong to a split multibyte character are rolled back so the retained
  ids decode to valid UTF-8 ending on a character boundary.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

BYTE_COUNT = 256
MIN_NEW_ID = 256
# Packed pair key: ids are realistic (< 2**31); shift keeps the key a single
# Python int and avoids tuple allocation in the hot loop.
PAIR_SHIFT = 32
PAIR_MASK = (1 << PAIR_SHIFT) - 1

# Sentinel rank for pairs that have no merge rule (we simply never push them).
RANK_INF = (1 << 62)


def pair_key(left: int, right: int) -> int:
    return (left << PAIR_SHIFT) | right


def unpack_pair(key: int) -> Tuple[int, int]:
    return key >> PAIR_SHIFT, key & PAIR_MASK


class TokenizerError(ValueError):
    """Illegal input / conflict that must reject the whole batch."""

    def __init__(self, message: str, status: int = 400, code: str = "invalid"):
        super().__init__(message)
        self.message = message
        self.status = status
        self.code = code


# ---------------------------------------------------------------------------
# Merge table
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MergeRule:
    left: int
    right: int
    out: int
    rank: int
    order: int


class MergeTable:
    """Immutable compiled merge table."""

    def __init__(self, rules: Sequence[MergeRule]):
        self.rules: Tuple[MergeRule, ...] = tuple(rules)
        self.rank_by_pair: Dict[int, int] = {}
        self.out_by_pair: Dict[int, int] = {}
        self.output_ids: frozenset[int] = frozenset(r.out for r in self.rules)
        self._build_indexes()

    def _build_indexes(self) -> None:
        for r in self.rules:
            key = pair_key(r.left, r.right)
            # Validation guarantees pair uniqueness; keep the first defensively.
            if key not in self.out_by_pair:
                self.rank_by_pair[key] = r.rank
                self.out_by_pair[key] = r.out

    def __len__(self) -> int:
        return len(self.rules)

    def to_json(self) -> List[Dict[str, int]]:
        return [
            {"left": r.left, "right": r.right, "id": r.out, "rank": r.rank}
            for r in self.rules
        ]


def _as_int(value: Any, what: str) -> int:
    if isinstance(value, bool):
        raise TokenizerError(f"{what} must be an integer, got boolean", 400, "bad_type")
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        s = value.strip()
        # Accept "256" and also "0x100".
        try:
            return int(s, 0) if s.startswith(("0x", "0X")) else int(s)
        except ValueError:
            raise TokenizerError(f"{what} is not an integer: {value!r}", 400, "bad_type")
    if isinstance(value, float) and value.is_integer():
        return int(value)
    raise TokenizerError(f"{what} must be an integer, got {type(value).__name__}", 400, "bad_type")


_RULE_KEYS_LEFT = ("left", "l", "a", "x", "first", "lhs_left", "left_id")
_RULE_KEYS_RIGHT = ("right", "r", "b", "y", "second", "lhs_right", "right_id")
_RULE_KEYS_OUT = ("id", "out", "output", "to", "new_id", "new", "result", "out_id", "output_id")
_RULE_KEYS_RANK = ("rank", "priority", "order", "weight", "score", "r")
_RULE_KEYS_PAIR = ("pair", "p", "lhs", "inputs", "tuple")


def _extract_rule_parts(rule: Any, index: int) -> Tuple[int, int, int, Optional[int]]:
    """Normalise one rule in any of the accepted shapes."""
    prefix = f"merge rule #{index + 1}"

    # Plain triple / pair-plus-id arrays: [a, b, out] or [a, b, out, rank].
    if isinstance(rule, (list, tuple)):
        if len(rule) == 2 and isinstance(rule[0], (list, tuple)):
            a, b = rule[0]
            out = rule[1]
            rank = None
        elif len(rule) >= 3:
            a, b, out = rule[0], rule[1], rule[2]
            rank = rule[3] if len(rule) >= 4 else None
        else:
            raise TokenizerError(f"{prefix}: expected [left, right, id], got {rule!r}", 400, "bad_rule")
        return (_as_int(a, f"{prefix}.left"), _as_int(b, f"{prefix}.right"),
                _as_int(out, f"{prefix}.id"),
                _as_int(rank, f"{prefix}.rank") if rank is not None else None)

    if isinstance(rule, dict):
        pair = None
        for k in _RULE_KEYS_PAIR:
            if k in rule:
                pair = rule[k]
                break
        if pair is not None:
            if isinstance(pair, (list, tuple)) and len(pair) >= 2:
                a, b = pair[0], pair[1]
            elif isinstance(pair, dict):
                a = pair.get("left", pair.get("l", pair.get("a")))
                b = pair.get("right", pair.get("r", pair.get("b")))
            else:
                raise TokenizerError(f"{prefix}: bad pair {pair!r}", 400, "bad_rule")
        else:
            a = next((rule[k] for k in _RULE_KEYS_LEFT if k in rule), None)
            b = next((rule[k] for k in _RULE_KEYS_RIGHT if k in rule), None)
        out = next((rule[k] for k in _RULE_KEYS_OUT if k in rule), None)
        if a is None or b is None or out is None:
            raise TokenizerError(
                f"{prefix}: need left/right/output ids, got keys {sorted(rule.keys())}",
                400, "bad_rule",
            )
        rank = None
        for k in _RULE_KEYS_RANK:
            if k in rule and rule[k] is not None:
                rank = rule[k]
                break
        return (_as_int(a, f"{prefix}.left"), _as_int(b, f"{prefix}.right"),
                _as_int(out, f"{prefix}.id"),
                _as_int(rank, f"{prefix}.rank") if rank is not None else None)

    if isinstance(rule, str):
        return _parse_rule_text(rule, index)

    raise TokenizerError(f"{prefix}: unsupported rule type {type(rule).__name__}", 400, "bad_rule")


_RULE_TEXT_RE = None


def _parse_rule_text(line: str, index: int) -> Tuple[int, int, int, Optional[int]]:
    """Parse textual rules such as ``(97,98)->256`` or ``97 98 256``."""
    import re

    global _RULE_TEXT_RE
    if _RULE_TEXT_RE is None:
        _RULE_TEXT_RE = re.compile(r"\((?P<a>\d+)\s*,\s*(?P<b>\d+)\)\s*(?:->|=>|→|=)\s*(?P<out>\d+)(?:\s*(?:rank|#)?\s*(?P<rank>\d+))?", re.IGNORECASE)
    s = line.strip()
    if not s or s.startswith("#"):
        raise TokenizerError(f"merge rule #{index + 1}: empty line", 400, "bad_rule")
    m = _RULE_TEXT_RE.match(s)
    if m:
        return int(m["a"]), int(m["b"]), int(m["out"]), (int(m["rank"]) if m["rank"] else None)
    nums = re.findall(r"\d+", s)
    if len(nums) >= 3:
        return int(nums[0]), int(nums[1]), int(nums[2]), (int(nums[3]) if len(nums) >= 4 else None)
    raise TokenizerError(f"merge rule #{index + 1}: cannot parse {line!r}", 400, "bad_rule")


def build_merge_table(raw_rules: Any) -> MergeTable:
    """Validate and compile a merge-table payload.

    Raises TokenizerError on any illegal / conflicting rule.  The caller is
    responsible for keeping the previous table until this returns.
    """
    if isinstance(raw_rules, dict):
        # Allow {"rules": [...]} / {"merge_table": [...]} wrappers.
        for wrapper in ("rules", "merge_table", "merges", "merge_rules", "table", "data", "items"):
            if wrapper in raw_rules:
                raw_rules = raw_rules[wrapper]
                break
        else:
            # Maybe a single rule object.
            if "left" in raw_rules or "pair" in raw_rules:
                raw_rules = [raw_rules]
            elif "text" in raw_rules and isinstance(raw_rules["text"], str):
                raw_rules = raw_rules["text"].splitlines()
            else:
                raise TokenizerError("merge table payload must be a list of rules", 400, "bad_table")
    if isinstance(raw_rules, str):
        raw_rules = [ln for ln in raw_rules.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    if not isinstance(raw_rules, (list, tuple)):
        raise TokenizerError("merge table must be a list of rules", 400, "bad_table")

    rules: List[MergeRule] = []
    known: set[int] = set(range(BYTE_COUNT))
    seen_outputs: set[int] = set()
    seen_pairs: Dict[int, int] = {}

    for i, raw in enumerate(raw_rules):
        a, b, out, rank = _extract_rule_parts(raw, i)
        if a < 0 or b < 0 or out < 0:
            raise TokenizerError(f"merge rule #{i + 1}: ids must be non-negative", 400, "bad_rule")
        if a not in known:
            raise TokenizerError(
                f"merge rule #{i + 1} ({a},{b})->{out}: left id {a} is not an existing id "
                f"(bytes 0..255 or an earlier rule output)", 409, "unknown_reference",
            )
        if b not in known:
            raise TokenizerError(
                f"merge rule #{i + 1} ({a},{b})->{out}: right id {b} is not an existing id",
                409, "unknown_reference",
            )
        if out < MIN_NEW_ID:
            raise TokenizerError(
                f"merge rule #{i + 1}: new output id {out} must be >= {MIN_NEW_ID}",
                409, "bad_output_id",
            )
        if out in known:
            raise TokenizerError(
                f"merge rule #{i + 1}: output id {out} already exists (byte or earlier rule)",
                409, "duplicate_id",
            )
        key = pair_key(a, b)
        if key in seen_pairs:
            raise TokenizerError(
                f"merge rule #{i + 1}: pair ({a},{b}) already mapped by rule #{seen_pairs[key] + 1}",
                409, "duplicate_pair",
            )
        if rank is None:
            rank = i  # implicit increasing rank = load order
        rules.append(MergeRule(left=a, right=b, out=out, rank=rank, order=i))
        known.add(out)
        seen_outputs.add(out)
        seen_pairs[key] = i

    return MergeTable(rules)


# ---------------------------------------------------------------------------
# Special tokens
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SpecialIndex:
    """Immutable special-token map + longest-match trie."""

    revision: int
    mapping: Dict[str, int] = field(default_factory=dict)
    id_to_text: Dict[int, str] = field(default_factory=dict)
    trie: Dict[Any, Any] = field(default_factory=dict)
    max_len: int = 0

    @staticmethod
    def build(revision: int, mapping: Dict[str, int]) -> "SpecialIndex":
        trie: Dict[Any, Any] = {}
        id_to_text: Dict[int, str] = {}
        max_len = 0
        for text, tid in mapping.items():
            id_to_text[tid] = text
            node = trie
            for ch in text:
                nxt = node.get(ch)
                if nxt is None:
                    nxt = {}
                    node[ch] = nxt
                node = nxt
            node["\0"] = tid  # terminal marker (strings never contain NUL from JSON)
            if len(text) > max_len:
                max_len = len(text)
        return SpecialIndex(revision=revision, mapping=dict(mapping),
                            id_to_text=id_to_text, trie=trie, max_len=max_len)

    def match_at(self, text: str, pos: int) -> Optional[Tuple[int, int, int]]:
        """Return (char_end, token_id, char_len) of the longest special match
        starting exactly at ``pos``, or None."""
        node = self.trie
        best_end = -1
        best_id: Optional[int] = None
        n = len(text)
        j = pos
        while j < n:
            nxt = node.get(text[j])
            if nxt is None:
                break
            node = nxt
            j += 1
            tid = node.get("\0")
            if tid is not None:
                best_end = j
                best_id = tid
        if best_id is None:
            return None
        return best_end, best_id, best_end - pos


def normalize_special_entries(raw: Any) -> Tuple[List[Tuple[str, Optional[int]]], List[str]]:
    """Normalise a batch payload into (adds[(text,id_or_None)], removes).

    Accepts many shapes used by different clients.  Raises TokenizerError for
    malformed payloads.  Semantic conflict checks happen in TokenizerState.
    """
    adds: List[Tuple[str, Optional[int]]] = []
    removes: List[str] = []

    def add_entry(token: Any, tid: Any = None) -> None:
        if isinstance(token, dict):
            d = token
            name = next((d[k] for k in ("token", "text", "name", "value", "word", "special_token", "string") if k in d), None)
            tid_v = next((d[k] for k in ("id", "token_id", "tid", "new_id", "value") if k in d), None)
            if tid_v is None and "id" not in d:
                tid_v = d.get("tokenId")
            add_entry(name, tid_v)
            return
        if isinstance(token, (list, tuple)):
            if len(token) >= 2:
                add_entry(token[0], token[1])
            elif len(token) == 1:
                add_entry(token[0], None)
            else:
                raise TokenizerError("special token entry must be [text, id] or {token, id}", 400, "bad_special")
            return
        if token is None:
            raise TokenizerError("special token text is required", 400, "empty_special")
        if not isinstance(token, str):
            token = str(token)
        if token == "":
            raise TokenizerError("special token text must be non-empty", 400, "empty_special")
        id_int: Optional[int] = None
        if tid is not None:
            id_int = _as_int(tid, f"special token {token!r} id")
        adds.append((token, id_int))

    def remove_entry(token: Any) -> None:
        if isinstance(token, dict):
            name = next((token[k] for k in ("token", "text", "name", "value", "word", "special_token") if k in token), None)
            remove_entry(name)
            return
        if isinstance(token, (list, tuple)):
            remove_entry(token[0])
            return
        if token is None or not isinstance(token, str) or token == "":
            raise TokenizerError("removed special token must be a non-empty string", 400, "empty_special")
        removes.append(token)

    if isinstance(raw, SpecialBatch):  # pragma: no cover - type guard
        return raw.adds, raw.removes

    if isinstance(raw, dict):
        # Operation list style: {"operations": [{"op":"add",...}, ...]}
        for op_key in ("operations", "ops", "changes", "batch", "items"):
            if op_key in raw and isinstance(raw[op_key], list):
                for op in raw[op_key]:
                    if not isinstance(op, dict):
                        raise TokenizerError("each operation must be an object", 400, "bad_batch")
                    action = str(op.get("op", op.get("action", op.get("type", "add")))).lower()
                    if action in ("remove", "delete", "del", "rm"):
                        remove_entry(op)
                    else:
                        add_entry(op)
                return adds, removes

        handled = False
        for add_key in ("add", "adds", "upsert", "put", "set", "create"):
            if add_key in raw:
                handled = True
                payload = raw[add_key]
                if isinstance(payload, dict) and all(isinstance(k, str) and isinstance(v, int) for k, v in payload.items()):
                    for name, tid in payload.items():
                        add_entry(name, tid)
                elif isinstance(payload, dict):
                    # e.g. {"bc": {"id": 300}}
                    for name, spec in payload.items():
                        if isinstance(spec, dict):
                            add_entry({**spec, "token": spec.get("token", name)})
                        else:
                            add_entry(name, spec)
                elif isinstance(payload, list):
                    for e in payload:
                        add_entry(e)
                else:
                    raise TokenizerError(f"{add_key} must be a mapping or list", 400, "bad_special_batch")
                break
        for rm_key in ("remove", "removes", "delete", "deletes", "rm", "drop"):
            if rm_key in raw:
                handled = True
                payload = raw[rm_key]
                if isinstance(payload, str):
                    remove_entry(payload)
                elif isinstance(payload, list):
                    for e in payload:
                        remove_entry(e)
                else:
                    raise TokenizerError(f"{rm_key} must be a string or list", 400, "bad_special_batch")
                break
        # Plain mapping {"bc": 300} or {"special_tokens": {...}}.
        if not handled:
            mapping_payload: Any = raw
            for map_key in ("special_tokens", "specials", "tokens", "special", "specialToken", "special_tokens_map"):
                if map_key in raw:
                    mapping_payload = raw[map_key]
                    break
            if isinstance(mapping_payload, dict):
                for name, tid in mapping_payload.items():
                    if isinstance(name, str) and isinstance(tid, (int, str)) and not isinstance(tid, bool):
                        add_entry(name, tid)
                    elif isinstance(name, str) and isinstance(tid, dict):
                        add_entry({**tid, "token": tid.get("token", name)})
                    else:
                        raise TokenizerError("special token mapping entries must be text -> id", 400, "bad_special")
            elif isinstance(mapping_payload, list):
                for e in mapping_payload:
                    add_entry(e)
            else:
                raise TokenizerError("special batch must contain add/remove or a token mapping", 400, "bad_special_batch")
        return adds, removes

    if isinstance(raw, list):
        for e in raw:
            if isinstance(e, dict) and ("op" in e or "action" in e or "type" in e):
                action = str(e.get("op", e.get("action", e.get("type")))).lower()
                if action in ("remove", "delete", "del", "rm"):
                    remove_entry(e)
                else:
                    add_entry(e)
            else:
                add_entry(e)
        return adds, removes

    raise TokenizerError("special-token batch payload must be an object or list", 400, "bad_special_batch")


@dataclass
class SpecialBatch:  # convenience type for tests
    adds: List[Tuple[str, Optional[int]]]
    removes: List[str]


# ---------------------------------------------------------------------------
# Tokenizer state (snapshotted per batch)
# ---------------------------------------------------------------------------


class TokenizerState:
    """Immutable-ish state holder; mutation creates a new state."""

    def __init__(self, table: Optional[MergeTable] = None,
                 specials: Optional[SpecialIndex] = None,
                 revision: int = 0):
        self.table: MergeTable = table or MergeTable(())
        self.specials: SpecialIndex = specials or SpecialIndex.build(0, {})
        self.revision: int = revision
        # History of special snapshots keyed by revision (for optional pinning).
        self.special_history: Dict[int, SpecialIndex] = {self.revision: self.specials}

    def with_table(self, table: MergeTable) -> "TokenizerState":
        s = TokenizerState(table=table, specials=self.specials, revision=self.revision)
        s.special_history = dict(self.special_history)
        return s

    def apply_special_batch(self, adds: Sequence[Tuple[str, Optional[int]]],
                            removes: Sequence[str]) -> Tuple["TokenizerState", int, List[Tuple[str, int]], List[str]]:
        """Validate atomically and return (new_state, new_revision, applied_adds, applied_removes)."""
        current_map = dict(self.specials.mapping)
        current_ids = set(self.specials.id_to_text.keys())
        merge_ids = set(self.table.output_ids)

        # Work on a tentative copy; everything is validated before mutation.
        new_map = dict(current_map)
        new_id_to_text = dict(self.specials.id_to_text)
        applied_adds: List[Tuple[str, int]] = []
        applied_removes: List[str] = []

        used_ids = set(current_ids) | merge_ids | set(range(BYTE_COUNT))
        auto_id = MIN_NEW_ID
        while auto_id in used_ids:
            auto_id += 1

        # --- removals first (validate existence) ---
        seen_rm: set[str] = set()
        for name in removes:
            if name in seen_rm:
                raise TokenizerError(f"duplicate removal of special token {name!r}", 409, "conflict")
            seen_rm.add(name)
            if name not in new_map:
                raise TokenizerError(f"cannot remove special token {name!r}: not present", 409, "not_found")
        for name in removes:
            tid = new_map.pop(name)
            new_id_to_text.pop(tid, None)
            used_ids.discard(tid)
            applied_removes.append(name)

        # --- additions / upserts ---
        seen_add_names: Dict[str, int] = {}
        seen_add_ids: Dict[int, str] = {}
        for name, tid in adds:
            if name in seen_add_names:
                prev_id = seen_add_names[name]
                if tid is not None and tid != prev_id:
                    raise TokenizerError(
                        f"special token {name!r} added twice with conflicting ids {prev_id} and {tid}",
                        409, "conflict",
                    )
                # Duplicate identical entry inside one batch: collapse.
                tid = prev_id
            if tid is None:
                tid = auto_id
                while tid in used_ids:
                    tid += 1
                auto_id = tid + 1
            if tid < MIN_NEW_ID:
                raise TokenizerError(
                    f"special token {name!r} id {tid} collides with reserved byte id range 0..255",
                    409, "conflict",
                )
            if tid in merge_ids:
                raise TokenizerError(
                    f"special token {name!r} id {tid} conflicts with a merge-rule output id",
                    409, "id_conflict",
                )
            if tid in seen_add_ids and seen_add_ids[tid] != name:
                raise TokenizerError(
                    f"special id {tid} assigned to both {seen_add_ids[tid]!r} and {name!r}",
                    409, "id_conflict",
                )
            existing = current_map.get(name)
            if existing is not None and existing != tid:
                raise TokenizerError(
                    f"special token {name!r} already exists with id {existing}; "
                    f"cannot change to {tid} in a batch (remove it first)",
                    409, "conflict",
                )
            existing_text = new_id_to_text.get(tid)
            if existing_text is not None and existing_text != name:
                raise TokenizerError(
                    f"special id {tid} already used by special token {existing_text!r}",
                    409, "id_conflict",
                )
            seen_add_names[name] = tid
            seen_add_ids[tid] = name

        # Commit additions.
        for name, tid in seen_add_names.items():
            if name in new_map and new_map[name] == tid:
                # Idempotent re-add of identical mapping.
                applied_adds.append((name, tid))
                continue
            old_tid = new_map.get(name)
            if old_tid is not None:
                new_id_to_text.pop(old_tid, None)
            new_map[name] = tid
            new_id_to_text[tid] = name
            used_ids.add(tid)
            applied_adds.append((name, tid))

        new_revision = self.revision + 1
        new_specials = SpecialIndex.build(new_revision, new_map)
        new_state = TokenizerState(table=self.table, specials=new_specials, revision=new_revision)
        new_state.special_history = dict(self.special_history)
        new_state.special_history[new_revision] = new_specials
        # Bound history growth defensively (batches are at most a few hundred
        # in practice); keep all revisions anyway since each snapshot is tiny.
        return new_state, new_revision, applied_adds, applied_removes


# ---------------------------------------------------------------------------
# BPE core (linked list + lazy heap, exact greedy rank / leftmost tie)
# ---------------------------------------------------------------------------


def bpe_encode_bytes(seg: bytes, table: MergeTable) -> List[Tuple[int, int, int]]:
    """Encode one ordinary UTF-8 byte segment.

    Returns a list of ``(token_id, start, end)`` intervals into ``seg`` in
    left-to-right order.  The interval of each final token is exactly the
    byte span it consumed, so callers can recover exact payload bytes without
    recursing through the merge DAG (which can be exponentially deep in a
    table that the segment never fully consumes).
    """
    n = len(seg)
    if n == 0:
        return []
    if n == 1 or not table.rules:
        return [(seg[0], 0, 1)] if n == 1 else [(b, i, i + 1) for i, b in enumerate(seg)]

    tid: List[int] = list(seg)
    prv = [i - 1 for i in range(n)]
    nxt = [i + 1 for i in range(n)]
    nxt[-1] = -1
    beg = list(range(n))
    end = list(range(1, n + 1))
    alive = bytearray(b"\x01") * n

    rank_by_pair = table.rank_by_pair
    out_by_pair = table.out_by_pair
    heap: List[Tuple[int, int]] = []

    for i in range(n - 1):
        key = pair_key(tid[i], tid[i + 1])
        rank = rank_by_pair.get(key)
        if rank is not None:
            # Heap tie key is (rank, left-node original index).  Surviving
            # node indices preserve left-to-right order because a merge reuses
            # the left node's slot and only the right node is retired.  The
            # right endpoint / current ids are recomputed at pop time.
            heap.append((rank, i))
    if heap:
        heapq.heapify(heap)

    while heap:
        want_rank, u = heapq.heappop(heap)
        if not alive[u]:
            continue
        v = nxt[u]
        if v == -1 or not alive[v] or prv[v] != u:
            continue
        key = pair_key(tid[u], tid[v])
        rank = rank_by_pair.get(key)
        if rank is None or rank != want_rank:
            continue
        out = out_by_pair.get(key)
        if out is None:
            continue

        # Merge edge (u, v) into the reused left node u.
        alive[v] = 0
        tid[u] = out
        end[u] = end[v]
        after = nxt[v]
        nxt[u] = after
        if after != -1:
            prv[after] = u

        p = prv[u]
        if p != -1:
            key = pair_key(tid[p], tid[u])
            nr = rank_by_pair.get(key)
            if nr is not None:
                heapq.heappush(heap, (nr, p))
        if after != -1:
            key = pair_key(tid[u], tid[after])
            nr = rank_by_pair.get(key)
            if nr is not None:
                heapq.heappush(heap, (nr, u))

    result: List[Tuple[int, int, int]] = []
    i = 0  # node 0 is always the surviving head (left slots are reused).
    while i != -1:
        if alive[i]:
            result.append((tid[i], beg[i], end[i]))
        i = nxt[i]
    return result


# ---------------------------------------------------------------------------
# Full text tokenization + limit / UTF-8 boundary rollback
# ---------------------------------------------------------------------------


@dataclass
class TokenResult:
    total: int
    ids: List[int]
    fallback: int
    restored_text: str
    limit: Optional[int]
    byte_limited: bool = False
    input_chars: int = 0
    input_bytes: int = 0

    def to_dict(self, index: int = 0) -> Dict[str, Any]:
        return {
            "index": index,
            "total": self.total,
            "total_tokens": self.total,
            "token_total": self.total,
            "length": self.total,
            "input_chars": self.input_chars,
            "char_total": self.input_chars,
            "input_bytes": self.input_bytes,
            "byte_total": self.input_bytes,
            "ids": list(self.ids),
            "token_ids": list(self.ids),
            "tokens": list(self.ids),
            "retained_ids": list(self.ids),
            "fallback": self.fallback,
            "fallback_count": self.fallback,
            "rolled_back": self.fallback,
            "rollback": self.fallback,
            "text": self.restored_text,
            "restored_text": self.restored_text,
            "restore_text": self.restored_text,
            "decoded_text": self.restored_text,
            "limit": self.limit,
        }


def _split_special_and_encode(text: str, specials: SpecialIndex, table: MergeTable) -> List[Tuple[int, bytes]]:
    """Return ordered final tokens as ``(id, exact_utf8_byte_span)``."""
    records: List[Tuple[int, bytes]] = []
    n = len(text)
    pos = 0
    ordinary_start = 0
    have_trie = bool(specials.mapping)

    def flush_ordinary(end_char: int) -> None:
        if end_char <= ordinary_start:
            return
        segment = text[ordinary_start:end_char].encode("utf-8")
        for tid, b, e in bpe_encode_bytes(segment, table):
            records.append((tid, segment[b:e]))

    while pos < n:
        match = specials.match_at(text, pos) if have_trie else None
        if match is None:
            pos += 1
            continue
        end_char, tid, _len = match
        flush_ordinary(pos)
        # Special token byte span: prefer the exact substring encoding.
        records.append((tid, text[pos:end_char].encode("utf-8")))
        pos = end_char
        ordinary_start = pos
    flush_ordinary(n)
    return records


def _apply_limit(records: Sequence[Tuple[int, bytes]], limit: Optional[int],
                 byte_limit: Optional[int]) -> TokenResult:
    total = len(records)
    if limit is None and byte_limit is None:
        ids = [tid for tid, _ in records]
        text = b"".join(payload for _, payload in records).decode("utf-8")
        return TokenResult(total=total, ids=ids, fallback=0, restored_text=text, limit=None)

    if byte_limit is not None and limit is None:
        # Byte-budget mode: keep whole tokens whose cumulative byte span fits.
        kept: List[Tuple[int, bytes]] = []
        used_bytes = 0
        for tid, payload in records:
            ln = len(payload)
            if used_bytes + ln > byte_limit:
                break
            kept.append((tid, payload))
            used_bytes += ln
        candidate = kept
        limit_value: Optional[int] = None
        byte_mode = True
    else:
        assert limit is not None
        candidate = records[: max(0, limit)]
        limit_value = limit
        byte_mode = False

    # Whole-character rollback fixpoint. The retained records are a prefix
    # partition of the original byte buffer, so their payloads concatenate to
    # the exact retained byte span. Repeatedly drop whole trailing tokens while
    # that concatenation is not strict UTF-8 ending on a character boundary.
    # Re-checking the concatenation itself matters when a merged token spans a
    # character boundary: removing only the token covering the raw defect can
    # leave the kept payloads still illegal, requiring further rollback.
    kept_count = len(candidate)
    while kept_count > 0:
        kept_bytes = b"".join(payload for _, payload in candidate[:kept_count])
        try:
            kept_bytes.decode("utf-8", errors="strict")
            break
        except UnicodeDecodeError:
            kept_count -= 1
    fallback = len(candidate) - kept_count
    restored = b"".join(payload for _, payload in candidate[:kept_count]).decode("utf-8")

    ids = [tid for tid, _ in candidate[:kept_count]]
    return TokenResult(total=total, ids=ids, fallback=fallback,
                       restored_text=restored, limit=limit_value,
                       byte_limited=byte_mode)


def encode_buffer_to_records(data: bytes, state: TokenizerState) -> List[Tuple[int, bytes]]:
    """Encode a raw UTF-8 byte buffer (possibly assembled from shards) with the
    same special-first + BPE pipeline as text input."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TokenizerError("buffer must be bytes", 400, "bad_bytes")
    text = bytes(data).decode("utf-8", errors="strict")
    return _split_special_and_encode(text, state.specials, state.table)


def truncate_buffer_records(data: bytes, records: Sequence[Tuple[int, bytes]],
                            limit: Optional[int]) -> Tuple[List[int], int, int]:
    """Return (retained_ids, kept_count, fallback) for a token-count limit.
    The retained payloads are validated as exact, well-formed UTF-8."""
    if limit is None:
        return [tid for tid, _ in records], len(records), 0
    result = _apply_limit(records, limit, None)
    return result.ids, len(result.ids), result.fallback


def tokenize_text(text: Any, state: TokenizerState,
                  limit: Optional[int] = None,
                  byte_limit: Optional[int] = None) -> TokenResult:
    if not isinstance(text, str):
        raise TokenizerError("text must be a string", 400, "bad_text")
    if limit is not None and (not isinstance(limit, int) or isinstance(limit, bool) or limit < 0):
        raise TokenizerError("limit must be a non-negative integer", 400, "bad_limit")
    if byte_limit is not None and (not isinstance(byte_limit, int) or isinstance(byte_limit, bool) or byte_limit < 0):
        raise TokenizerError("byte_limit must be a non-negative integer", 400, "bad_limit")
    records = _split_special_and_encode(text, state.specials, state.table)
    result = _apply_limit(records, limit, byte_limit)
    result.input_chars = len(text)
    result.input_bytes = len(text.encode("utf-8"))
    return result
