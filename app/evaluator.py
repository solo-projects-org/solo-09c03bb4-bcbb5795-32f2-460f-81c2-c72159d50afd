"""Sliding-window perplexity evaluation sessions (pure standard library).

Python reference for ``node_service/evaluator.js``; the two implementations are
kept behaviourally identical and share the test suite.

A session freezes an immutable snapshot of the tokenizer state (merge table +
special-token index + revision) at creation. Hot updates afterwards never touch
an in-flight session: shards are always encoded with the frozen snapshot and the
embedding table is built once up-front.

Embeddings (dimension D, float64):
  * byte ids 0..255 are the rows supplied at creation (exactly 256 x D);
  * a merge output id gets the component-wise mean of its two rule inputs, and
    the rules are topologically ordered so the inputs always exist earlier;
  * a special token is encoded with the merge table only (the special trie is
    absent) and gets the mean embedding of those constituent tokens.

Windows start at 0, S, 2S, ... while the start is within the sequence. Target
position i (>=1) is predicted by the first window covering it; its context is
the mean embedding of that window's earlier tokens and its loss is the negative
log-softmax over the whole in-use vocabulary. Sequences with fewer than two
retained tokens have no target and contribute zero loss on zero targets.

Context means come from an embedding prefix sum, making per-document work
O(L*D) and independent of W/S. All loss aggregation uses Kahan compensation so
reordered / retransmitted shard delivery gives identical aggregates.
"""

from __future__ import annotations

import base64
import hashlib
import math
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from engine import (
    BYTE_COUNT,
    TokenizerError,
    TokenizerState,
    SpecialIndex,
    encode_buffer_to_records,
    truncate_buffer_records,
)

MAX_SESSIONS = 256


# ---------------------------------------------------------------- validation

def as_positive_int(value: Any, what: str, *, minimum: int = 1,
                    maximum: int = 2 ** 53) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or \
            value < minimum or value > maximum:
        raise TokenizerError(
            f"{what} must be an integer in [{minimum}, {maximum}]", 400, "bad_param")
    return value


def _as_finite(value: Any, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or \
            not math.isfinite(float(value)):
        raise TokenizerError(f"{what} must be a finite number", 400, "bad_embedding")
    return float(value)


def compile_byte_embeddings(raw: Any, dim: int) -> List[List[float]]:
    if not isinstance(raw, (list, tuple)) or len(raw) != BYTE_COUNT:
        got = len(raw) if isinstance(raw, (list, tuple)) else type(raw).__name__
        raise TokenizerError(
            f"byte embedding table must be an array of exactly {BYTE_COUNT} rows, got {got}",
            400, "bad_embedding")
    flat: List[List[float]] = []
    for b, row in enumerate(raw):
        if not isinstance(row, (list, tuple)) or len(row) != dim:
            raise TokenizerError(
                f"byte embedding row {b} must be an array of length {dim}", 400, "bad_embedding")
        flat.append([_as_finite(x, f"byte embedding [{b}][{d}]") for d, x in enumerate(row)])
    return flat


def _eval_id(rec: Dict[str, Any], keys: Sequence[str], what: str) -> int:
    raw: Any = None
    for k in keys:
        if k in rec and rec[k] is not None:
            raw = rec[k]
            break
    if raw is None:
        raise TokenizerError(f"record is missing '{what}'", 400, f"bad_{what}")
    if isinstance(raw, bool):
        raise TokenizerError(f"{what} must be a non-negative integer", 400, f"bad_{what}")
    if isinstance(raw, str):
        s = raw.strip()
        if not s.isdigit():
            raise TokenizerError(
                f"{what} must be a non-negative integer, got {raw!r}", 400, f"bad_{what}")
        n = int(s)
    elif isinstance(raw, int):
        n = raw
    else:
        raise TokenizerError(f"{what} must be a non-negative integer", 400, f"bad_{what}")
    if n < 0 or n > 2 ** 53:
        raise TokenizerError(f"{what} must be a non-negative integer", 400, f"bad_{what}")
    return n


# ------------------------------------------------------------- vocab/embeddings

@dataclass
class VocabModel:
    vocab: List[int]
    emb: List[List[float]]          # len(vocab) rows of length dim
    dim: int
    by_id: Dict[int, int]


def build_vocabulary(snapshot: TokenizerState, byte_emb: List[List[float]], dim: int) -> VocabModel:
    table = snapshot.table
    n_merge = len(table.rules)
    merge_rows: List[List[float]] = [[0.0] * dim for _ in range(n_merge)]
    special_rows: List[List[float]] = [[0.0] * dim for _ in snapshot.specials.mapping]
    vocab: List[int] = list(range(BYTE_COUNT))
    by_id: Dict[int, int] = {b: b for b in range(BYTE_COUNT)}

    def emb_at(token_id: int, d: int) -> float:
        row = by_id[token_id]
        if row < BYTE_COUNT:
            return byte_emb[row][d]
        if row < BYTE_COUNT + n_merge:
            return merge_rows[row - BYTE_COUNT][d]
        return special_rows[row - BYTE_COUNT - n_merge][d]

    # Merge outputs in rule order (topological): mean of the two input rows.
    for r, rule in enumerate(table.rules):
        for d in range(dim):
            merge_rows[r][d] = (emb_at(rule.left, d) + emb_at(rule.right, d)) / 2.0
        vocab.append(rule.out)
        by_id[rule.out] = BYTE_COUNT + r

    # Special tokens: merge-table-only encoding, then mean of constituent rows.
    merge_only = TokenizerState(table=table, specials=SpecialIndex.build(0, {}), revision=0)
    for si, (text, token_id) in enumerate(snapshot.specials.mapping.items()):
        buf = text.encode("utf-8")
        recs = encode_buffer_to_records(buf, merge_only)
        if not recs:
            raise TokenizerError(
                f"special token {text!r} encodes to zero tokens", 400, "bad_special")
        for tid, _payload in recs:
            for d in range(dim):
                special_rows[si][d] += emb_at(tid, d)
        for d in range(dim):
            special_rows[si][d] /= len(recs)
        vocab.append(token_id)
        by_id[token_id] = BYTE_COUNT + n_merge + si

    emb = list(byte_emb) + merge_rows + special_rows
    return VocabModel(vocab=vocab, emb=emb, dim=dim, by_id=by_id)


# ------------------------------------------------------------------ Kahan sum

@dataclass
class Kahan:
    sum: float = 0.0
    c: float = 0.0

    def add(self, value: float) -> None:
        y = value - self.c
        t = self.sum + y
        self.c = (t - self.sum) - y
        self.sum = t


# ------------------------------------------------------------- windowed loss

def score_sequence(ids: Sequence[int], model: VocabModel,
                   window: int, stride: int) -> Dict[str, Any]:
    emb = model.emb
    dim = model.dim
    by_id = model.by_id
    vocab_size = len(model.vocab)
    length = len(ids)
    if length < 2:
        return {"retained": length, "targets": 0, "loss": 0.0}

    # Embedding prefix sums per dimension.
    pref: List[List[float]] = [[0.0] * dim for _ in range(length + 1)]
    for i, token_id in enumerate(ids):
        row = by_id.get(token_id)
        if row is None:
            raise TokenizerError(
                f"token id {token_id} is not part of the locked vocabulary", 409, "unknown_id")
        src = emb[row]
        prev = pref[i]
        cur = pref[i + 1]
        for d in range(dim):
            cur[d] = prev[d] + src[d]

    context = [0.0] * dim
    acc = Kahan()
    targets = 0
    for i in range(1, length):
        k = max(0, math.ceil((i - window + 1) / stride))
        start = k * stride
        span = i - start
        pref_i = pref[i]
        pref_start = pref[start]
        for d in range(dim):
            context[d] = (pref_i[d] - pref_start[d]) / span
        # log-sum-exp over the full vocabulary with max shifted out.
        logits = [0.0] * vocab_size
        max_logit = -math.inf
        for v in range(vocab_size):
            row = emb[v]
            logit = 0.0
            for d in range(dim):
                logit += row[d] * context[d]
            logits[v] = logit
            if logit > max_logit:
                max_logit = logit
        z = 0.0
        for logit in logits:
            z += math.exp(logit - max_logit)
        target_logit = logits[by_id[ids[i]]]
        acc.add(max_logit + math.log(z) - target_logit)
        targets += 1
    return {"retained": length, "targets": targets, "loss": acc.sum}


# ------------------------------------------------------------------ sessions

@dataclass
class _Doc:
    total: int
    shards: Dict[int, Dict[str, Any]] = field(default_factory=dict)  # part -> {buf, hash}
    nbytes: int = 0


class EvalSession:
    def __init__(self, session_id: str, snapshot: TokenizerState, model: VocabModel,
                 params: Dict[str, Any]):
        self.id = session_id
        self.snapshot = snapshot
        self.model = model
        self.window: int = params["window"]
        self.stride: int = params["stride"]
        self.limit: Optional[int] = params.get("limit")
        self.revision = snapshot.revision
        self.merge_revision = params.get("merge_revision", 0)
        self.docs: Dict[int, _Doc] = {}
        self.created_at = time.time()
        self.finalized = False
        self.result: Optional[Dict[str, Any]] = None
        self._lock = threading.RLock()

    # -- record validation --------------------------------------------------
    @staticmethod
    def validate_record(rec: Any) -> Dict[str, Any]:
        if not isinstance(rec, dict):
            raise TokenizerError("each eval record must be an object", 400, "bad_record")
        mask = rec.get("mask", 1)
        if mask not in (0, 1):
            raise TokenizerError(f"mask must be 0 or 1, got {mask!r}", 400, "bad_mask")
        if mask == 0:
            return {"mask": 0}
        doc_id = _eval_id(rec, ["doc", "doc_id", "document", "article", "docId"], "doc")
        part = _eval_id(rec, ["part", "shard", "index", "part_index", "partIndex"], "part")
        total = _eval_id(rec, ["total", "total_parts", "parts", "m", "count", "num_parts"], "total")
        if total <= 0 or part >= total:
            raise TokenizerError(
                f"total must be a positive integer greater than part (part={part}, total={total})",
                400, "bad_total")
        bytes_raw = rec.get("bytes", rec.get("b64", rec.get("base64")))
        if bytes_raw is not None:
            if not isinstance(bytes_raw, str):
                raise TokenizerError("bytes must be a base64 string", 400, "bad_bytes")
            cleaned = "".join(bytes_raw.split())  # tolerate whitespace
            # An empty shard (empty base64) is a legitimate zero-byte payload.
            if cleaned == "":
                buf = b""
            else:
                if not re.fullmatch(r"[A-Za-z0-9+/]*={0,2}", cleaned) or \
                        len(cleaned.rstrip("=")) % 4 == 1:
                    raise TokenizerError("bytes is not valid base64", 400, "bad_bytes")
                core = cleaned.rstrip("=")
                padded = core + "=" * (-len(core) % 4)  # padding is optional
                try:
                    buf = base64.b64decode(padded, validate=True)
                except Exception:
                    raise TokenizerError("bytes is not valid base64", 400, "bad_bytes")
                # Reject inputs whose canonical re-encoding differs (illegal chars).
                if base64.b64encode(buf).decode("ascii").rstrip("=") != core:
                    raise TokenizerError("bytes is not valid base64", 400, "bad_bytes")
        else:
            text = rec.get("text", rec.get("content", rec.get("payload")))
            if not isinstance(text, str):
                raise TokenizerError("text must be a string (or provide base64 bytes)",
                                     400, "bad_text")
            buf = text.encode("utf-8")
        return {"mask": 1, "doc": doc_id, "part": part, "total": total, "buf": buf}

    # -- ingest -------------------------------------------------------------
    def ingest(self, records: Sequence[Any]) -> Dict[str, int]:
        with self._lock:
            if self.finalized:
                raise TokenizerError(f"eval session {self.id} is already finalized",
                                     409, "session_finalized")
            if not isinstance(records, (list, tuple)) or len(records) == 0:
                raise TokenizerError("records must be a non-empty array", 400, "bad_records")
            planned: List[Dict[str, Any]] = []
            tentative: Dict[int, _Doc] = {}
            ignored = 0
            for raw in records:
                r = self.validate_record(raw)
                if r["mask"] == 0:
                    ignored += 1
                    continue
                doc = self.docs.get(r["doc"]) or tentative.get(r["doc"])
                if doc is None:
                    doc = _Doc(total=r["total"])
                    tentative[r["doc"]] = doc
                if doc.total != r["total"]:
                    raise TokenizerError(
                        f"doc {r['doc']} declares conflicting total {r['total']} "
                        f"(session has {doc.total})", 409, "conflict_total")
                existing = doc.shards.get(r["part"])
                buf = r["buf"]
                digest = hashlib.sha256(buf).digest()
                if existing is not None and existing["hash"] != digest:
                    raise TokenizerError(
                        f"doc {r['doc']} part {r['part']} retransmitted with different content",
                        409, "conflict_shard")
                planned.append({"doc": r["doc"], "part": r["part"], "doc_obj": doc,
                                "buf": buf, "hash": digest, "dup": existing is not None})
            # All-or-nothing commit.
            accepted = 0
            duplicates = 0
            for p in planned:
                if p["dup"]:
                    duplicates += 1
                    continue
                if p["doc"] not in self.docs:
                    self.docs[p["doc"]] = tentative[p["doc"]]
                p["doc_obj"].shards[p["part"]] = {"buf": p["buf"], "hash": p["hash"]}
                p["doc_obj"].nbytes += len(p["buf"])
                accepted += 1
            return {"accepted": accepted, "duplicates": duplicates,
                    "ignored": ignored, "docs": len(self.docs)}

    # -- finalize -----------------------------------------------------------
    def _check_complete(self) -> List[int]:
        ids = sorted(self.docs)
        missing: List[Dict[str, int]] = []
        for doc_id in ids:
            doc = self.docs[doc_id]
            if len(doc.shards) != doc.total:
                for p in range(doc.total):
                    if p not in doc.shards:
                        missing.append({"doc": doc_id, "part": p, "total": doc.total})
        if missing:
            err = TokenizerError(
                f"cannot finalize: {len(missing)} shard(s) missing, e.g. {missing[0]}",
                409, "missing_shards")
            err.missing = missing[:32]  # type: ignore[attr-defined]
            raise err
        return ids

    def finalize(self) -> Dict[str, Any]:
        with self._lock:
            if self.finalized:
                return self.result  # idempotent re-read
            ids = self._check_complete()
            results: List[Dict[str, Any]] = []
            global_acc = Kahan()
            global_targets = 0
            for doc_id in ids:
                doc = self.docs[doc_id]
                full = b"".join(doc.shards[p]["buf"] for p in sorted(doc.shards))
                recs = encode_buffer_to_records(full, self.snapshot)
                retained_ids, _kept, _fb = truncate_buffer_records(full, recs, self.limit)
                score = score_sequence(retained_ids, self.model, self.window, self.stride)
                avg = score["loss"] / score["targets"] if score["targets"] > 0 else 0.0
                results.append({
                    "doc": doc_id,
                    "parts": doc.total,
                    "input_bytes": len(full),
                    "total_tokens": len(recs),
                    "retained": score["retained"],
                    "targets": score["targets"],
                    "loss": score["loss"],
                    "avg_loss": avg,
                })
                global_acc.add(score["loss"])
                global_targets += score["targets"]
            weighted_avg = global_acc.sum / global_targets if global_targets > 0 else 0.0
            self.result = {
                "session": self.id,
                "revision": self.revision,
                "merge_revision": self.merge_revision,
                "window": self.window,
                "stride": self.stride,
                "limit": self.limit,
                "docs": results,
                "total_docs": len(results),
                "total_targets": global_targets,
                "total_loss": global_acc.sum,
                "avg_loss": weighted_avg,
            }
            self.finalized = True
            return self.result

    def status(self) -> Dict[str, Any]:
        with self._lock:
            complete = sum(1 for d in self.docs.values() if len(d.shards) == d.total)
            return {
                "session_id": self.id,
                "revision": self.revision,
                "merge_revision": self.merge_revision,
                "window": self.window,
                "stride": self.stride,
                "limit": self.limit,
                "docs": len(self.docs),
                "complete_docs": complete,
                "shards": sum(len(d.shards) for d in self.docs.values()),
                "buffered_bytes": sum(d.nbytes for d in self.docs.values()),
            }


class EvalSessionStore:
    def __init__(self) -> None:
        self.sessions: Dict[str, EvalSession] = {}
        self._counter = 0
        self._lock = threading.RLock()

    def create(self, snapshot: TokenizerState, model: VocabModel,
               params: Dict[str, Any]) -> EvalSession:
        with self._lock:
            if len(self.sessions) >= MAX_SESSIONS:
                raise TokenizerError(
                    f"too many open eval sessions (limit {MAX_SESSIONS}); finalize or delete some",
                    429, "too_many_sessions")
            self._counter += 1
            session_id = f"es_{int(time.time() * 1000):x}_{self._counter:x}_{uuid.uuid4().hex[:16]}"
            session = EvalSession(session_id, snapshot, model, params)
            self.sessions[session_id] = session
            return session

    def get(self, session_id: str) -> EvalSession:
        s = self.sessions.get(session_id)
        if s is None:
            raise TokenizerError(f"unknown eval session {session_id!r}", 404, "no_session")
        return s

    def delete(self, session_id: str) -> EvalSession:
        with self._lock:
            s = self.get(session_id)
            del self.sessions[session_id]
            return s

    def clear(self) -> None:
        with self._lock:
            self.sessions.clear()

    def list(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [s.status() for s in self.sessions.values()]
