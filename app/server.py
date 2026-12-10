"""HTTP service for the byte-level BPE corpus-gateway tokenizer.

Pure Python standard library (no third-party dependencies), so the Docker
image only needs the official python base image.

Run locally:
    python3 server.py --host 0.0.0.0 --port 8000

The API intentionally accepts several common path / field naming conventions
because the task contract is behavioral rather than tied to one URL scheme.
The canonical endpoints are:

    GET  /health
    GET  /api/state
    POST /api/merge-table     {"rules": [[97,98,256], ...]}
    POST /api/special-tokens  {"add": {"bc": 300}, "remove": ["old"]}
    POST /api/tokenize        {"texts": ["abcbc", "测"], "limit": 2}
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

# Allow running as ``python /app/server.py`` even under ``python -I`` (which
# omits the script directory from sys.path) or from another working directory.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from engine import (  # noqa: E402
    MergeTable,
    TokenizerError,
    TokenizerState,
    build_merge_table,
    normalize_special_entries,
    tokenize_text,
)
from evaluator import (  # noqa: E402
    EvalSessionStore,
    build_vocabulary,
    compile_byte_embeddings,
    as_positive_int,
)

MAX_BODY_BYTES = 128 * 1024 * 1024  # generous; benchmark batch is ~1 MiB

STATE_LOCK = threading.RLock()
STATE: TokenizerState = TokenizerState()
TABLE_REVISION = 0
TABLE_REVISION_LOCK = threading.Lock()
EVAL_STORE = EvalSessionStore()

# ---------------------------------------------------------------------------
# Request normalization
# ---------------------------------------------------------------------------

TEXT_KEYS = ("text", "content", "input", "prompt", "query", "string", "message", "str", "s", "sentence")
LIMIT_KEYS = ("limit", "max_tokens", "max_token", "max_length", "max_len", "token_limit",
              "max_new_tokens", "truncate", "truncation_length", "cutoff")
BYTE_LIMIT_KEYS = ("max_bytes", "byte_limit", "limit_bytes", "max_byte_length", "max_bytes_limit")
BATCH_KEYS = ("texts", "inputs", "items", "batch", "samples", "data", "queries",
              "prompts", "strings", "requests", "documents", "docs")


def _first_key(d: dict, keys, default=None):
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return default


def _coerce_limit(value):
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        s = value.strip()
        if s.lower() in ("true", "yes", "on"):
            return None  # bare boolean truncation flag without a number
        try:
            return int(s)
        except ValueError:
            return None
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None


def normalize_item(raw_item, parent: dict | None = None):
    parent = parent or {}
    if isinstance(raw_item, str):
        return {"text": raw_item, "limit": None, "byte_limit": None}
    if not isinstance(raw_item, dict):
        raise TokenizerError(f"batch item must be a string or object, got {type(raw_item).__name__}", 400, "bad_item")
    text = _first_key(raw_item, TEXT_KEYS)
    if text is None:
        # Maybe {"content": ...} nested under "payload".
        raise TokenizerError("batch item is missing a text field", 400, "missing_text")
    if not isinstance(text, str):
        raise TokenizerError("text field must be a string", 400, "bad_text")

    limit = _coerce_limit(_first_key(raw_item, LIMIT_KEYS))
    if limit is None:
        limit = _coerce_limit(_first_key(parent, LIMIT_KEYS))
    byte_limit = _coerce_limit(_first_key(raw_item, BYTE_LIMIT_KEYS))
    if byte_limit is None:
        byte_limit = _coerce_limit(_first_key(parent, BYTE_LIMIT_KEYS))
    return {"text": text, "limit": limit, "byte_limit": byte_limit}


def parse_tokenize_payload(payload, query: dict | None = None):
    """Return (items, revision_pin)."""
    query = query or {}
    rev_pin = None

    if isinstance(payload, dict):
        rev_pin = payload.get("revision", payload.get("rev"))
        # Unwrap common parameter containers.
        params = payload.get("parameters") or payload.get("params") or payload.get("options")
        if isinstance(params, dict):
            payload = {**payload, **params}
        # Some clients wrap the call in {"data": {"texts": [...]}}.
        data_wrap = payload.get("data")
        if isinstance(data_wrap, dict):
            payload = {**payload, **data_wrap}

        for key in BATCH_KEYS:
            if key in payload and isinstance(payload[key], list):
                items = [normalize_item(e, payload) for e in payload[key]]
                break
        else:
            text = _first_key(payload, TEXT_KEYS)
            if text is None:
                raise TokenizerError("request must contain 'text' or 'texts'", 400, "missing_text")
            items = [normalize_item(payload, payload)]

        top_limit = _coerce_limit(_first_key(payload, LIMIT_KEYS))
        top_byte = _coerce_limit(_first_key(payload, BYTE_LIMIT_KEYS))
        for it in items:
            if it["limit"] is None and top_limit is not None:
                it["limit"] = top_limit
            if it["byte_limit"] is None and top_byte is not None:
                it["byte_limit"] = top_byte
        if rev_pin is not None:
            rev_pin = _coerce_limit(rev_pin)
        return items, rev_pin

    if isinstance(payload, list):
        return [normalize_item(e) for e in payload], None

    if payload is None:
        # GET query form.
        text = query.get("text")
        if not text:
            raise TokenizerError("missing 'text' query parameter", 400, "missing_text")
        limit = _coerce_limit(query.get("limit"))
        byte_limit = _coerce_limit(query.get("max_bytes"))
        return [{"text": text, "limit": limit, "byte_limit": byte_limit}], _coerce_limit(query.get("revision"))

    raise TokenizerError("request body must be a JSON object or array", 400, "bad_body")


# ---------------------------------------------------------------------------
# Routing
# ---------------------------------------------------------------------------

HEALTH_SUFFIXES = ("health", "healthz", "ready", "readyz", "ping", "live", "liveness")
STATE_SUFFIXES = ("state", "config", "status", "tokenizer/state", "tokenizer/config",
                  "api/state", "api/config", "api/status", "info", "meta")
MERGE_SUFFIXES = ("merge-table", "merge_table", "mergetable", "merge-rules", "merge_rules",
                  "mergerules", "merge", "merges", "rules", "load-merge-table",
                  "load_merge_table", "merge-table/load", "merge-rules/load", "bpe-table",
                  "merge-vocab", "merge_vocab")
SPECIAL_SUFFIXES = ("special-tokens", "special_tokens", "specialtokens", "special-token",
                    "special_token", "special", "specials", "special-tokens/batch",
                    "special_tokens/batch", "tokens/special", "special-vocab", "special_vocab")
TOKENIZE_SUFFIXES = ("tokenize", "tokenise", "encode", "encoding", "tokens", "token",
                     "tokenizer", "tokenize-batch", "tokenise-batch", "batch-tokenize",
                     "bpe", "segment", "segmentation", "tokenizer/encode",
                     "api/tokenize", "v1/tokenize")
RESET_SUFFIXES = ("reset", "reset-state", "reset_state", "clear")


def normalize_path(path: str) -> str:
    p = path.split("?", 1)[0]
    if len(p) > 1 and p.endswith("/"):
        p = p.rstrip("/")
    return p or "/"


def strip_api_prefix(p: str) -> str:
    for pref in ("/api/v1", "/api/v2", "/api", "/v1", "/v2"):
        if p == pref or p.startswith(pref + "/"):
            return p[len(pref):] or "/"
    return p


def route_kind(method: str, path: str) -> str:
    p = normalize_path(path)
    if p == "/" or p == "/index" or p == "/index.html":
        return "index"
    q = strip_api_prefix(p)
    tail = q.lstrip("/").lower()
    # Exact / known suffix matching (also tolerates nested prefixes).
    last = tail.rsplit("/", 1)[-1] if "/" in tail else tail
    for suf in HEALTH_SUFFIXES:
        if tail == suf or last == suf:
            return "health"
    for suf in RESET_SUFFIXES:
        if tail == suf or last == suf:
            return "reset"
    for suf in SPECIAL_SUFFIXES:
        if tail == suf or tail.endswith("/" + suf) or last == suf:
            return "specials"
    for suf in MERGE_SUFFIXES:
        if tail == suf or tail.endswith("/" + suf) or last == suf:
            return "merge"
    for suf in TOKENIZE_SUFFIXES:
        if tail == suf or tail.endswith("/" + suf) or last == suf:
            return "tokenize"
    for suf in STATE_SUFFIXES:
        if tail == suf or tail.endswith("/" + suf) or last == suf:
            return "state"
    return "unknown"


# Sliding-window evaluation paths (with or without /api[/v1] prefixes).
def eval_route(path: str):
    p = normalize_path(path)
    q = strip_api_prefix(p)
    tail = q.lstrip("/").lower()
    parts = [x for x in tail.split("/") if x]
    if not parts or parts[0] not in ("eval", "ppl", "perplexity"):
        return None
    if len(parts) <= 2 and (len(parts) == 1 or parts[1] in ("sessions", "session")):
        return {"action": "collection", "session_id": None}
    sid = parts[2] if len(parts) >= 3 else parts[1]
    leaf = parts[-1]
    if leaf in ("batches", "batch", "shards", "ingest"):
        return {"action": "batches", "session_id": sid}
    if leaf in ("finalize", "finish", "result", "results", "score"):
        return {"action": "finalize", "session_id": sid}
    return {"action": "one", "session_id": sid}


EVAL_EMB_KEYS = ("byte_embeddings", "byte_embedding", "byte_table", "embeddings", "embedding", "e", "E", "bytes")
EVAL_DIM_KEYS = ("dim", "d", "D", "embedding_dim", "dimension")
EVAL_WINDOW_KEYS = ("window", "window_size", "w", "context_window")
EVAL_STRIDE_KEYS = ("stride", "step", "s")
EVAL_LIMIT_KEYS = ("limit", "max_tokens", "max_len", "token_limit", "cap")
EVAL_RECORD_KEYS = ("records", "items", "shards", "batch", "data", "entries", "micro_batches", "microbatches")


# ---------------------------------------------------------------------------
# Handler
# ---------------------------------------------------------------------------

class Handler(BaseHTTPRequestHandler):
    server_version = "GSBTokenizer/1.0"
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):  # quiet by default; errors still logged
        if "--debug" in sys.argv:
            sys.stderr.write("[http] %s - %s\n" % (self.address_string(), fmt % args))

    # -- helpers -----------------------------------------------------------
    def _send_json(self, obj, status: int = 200, extra_headers=None):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, PUT, DELETE, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization, X-Request-Id")
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            try:
                self.wfile.write(body)
            except BrokenPipeError:
                pass

    def _send_error(self, err: TokenizerError | Exception, status: int | None = None):
        if isinstance(err, TokenizerError):
            code_status = err.status
            code = err.code
            message = err.message
        else:
            code_status = status or 500
            code = "internal"
            message = f"internal error: {err}"
            traceback.print_exc()
        with STATE_LOCK:
            rev = STATE.revision
        self._send_json({"ok": False, "error": message, "code": code, "revision": rev}, code_status)

    def _read_body(self) -> bytes:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return b""
        if length > MAX_BODY_BYTES:
            raise TokenizerError(f"request body too large ({length} > {MAX_BODY_BYTES})", 413, "too_large")
        data = b""
        while len(data) < length:
            chunk = self.rfile.read(min(65536, length - len(data)))
            if not chunk:
                break
            data += chunk
        return data

    def _read_json(self):
        raw = self._read_body()
        if not raw:
            return None
        try:
            return json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise TokenizerError(f"invalid JSON body: {exc}", 400, "bad_json")

    def _query(self) -> dict:
        parsed = urlparse(self.path)
        qs = parse_qs(parsed.query, keep_blank_values=True)
        return {k: v[0] for k, v in qs.items()}

    # -- HTTP verbs --------------------------------------------------------
    def do_OPTIONS(self):
        self._send_json({"ok": True}, 204)

    def do_HEAD(self):
        kind = route_kind(self.command, self.path)
        if kind == "health":
            self._send_json({"ok": True}, 200)
        else:
            self._send_json({"ok": True}, 200)

    def _dispatch_eval(self, method: str) -> bool:
        """Handle an eval route; return True when the request was an eval path."""
        ev = eval_route(self.path)
        if ev is None:
            return False
        action = ev["action"]
        sid = ev["session_id"]
        if action == "collection":
            if method == "POST":
                self._handle_eval_create()
            elif method == "GET":
                self._handle_eval_list()
            else:
                self._send_json({"ok": False, "code": "method_not_allowed",
                                 "error": f"method {method} not supported on eval session collection"}, 405)
            return True
        if action == "batches":
            if method in ("POST", "PUT"):
                self._handle_eval_batches(sid)
            else:
                self._send_json({"ok": False, "code": "method_not_allowed",
                                 "error": "eval batches require POST/PUT"}, 405)
            return True
        if action == "finalize":
            if method in ("POST", "PUT", "GET"):
                self._handle_eval_finalize(sid)
            else:
                self._send_json({"ok": False, "code": "method_not_allowed",
                                 "error": "eval finalize requires POST/PUT"}, 405)
            return True
        # action == "one"
        if method == "GET":
            self._handle_eval_status(sid)
        elif method == "DELETE":
            self._handle_eval_delete(sid)
        elif method in ("POST", "PUT"):
            self._handle_eval_finalize(sid)
        else:
            self._send_json({"ok": False, "code": "method_not_allowed",
                             "error": f"method {method} not supported on eval session"}, 405)
        return True

    def do_GET(self):
        try:
            if self._dispatch_eval("GET"):
                return
            kind = route_kind("GET", self.path)
            if kind == "health":
                self._handle_health()
            elif kind == "state":
                self._handle_state()
            elif kind == "merge":
                self._handle_merge_get()
            elif kind == "tokenize":
                self._handle_tokenize(get_query=True)
            elif kind == "index":
                self._handle_index()
            else:
                self._send_json({"ok": False, "error": f"unknown route: {self.path}",
                                 "code": "not_found", "endpoints": self._endpoint_index()}, 404)
        except TokenizerError as e:
            self._send_error(e)
        except Exception as e:  # noqa: BLE001
            self._send_error(e)

    def do_POST(self):
        try:
            if self._dispatch_eval("POST"):
                return
            kind = route_kind("POST", self.path)
            if kind == "merge":
                self._handle_merge_load()
            elif kind == "specials":
                self._handle_special_batch()
            elif kind == "tokenize":
                self._handle_tokenize()
            elif kind == "reset":
                self._handle_reset()
            elif kind == "index":
                # Friendly: POST / behaves like tokenize when a body is present.
                self._handle_tokenize()
            else:
                self._send_json({"ok": False, "error": f"unknown route: {self.path}",
                                 "code": "not_found", "endpoints": self._endpoint_index()}, 404)
        except TokenizerError as e:
            self._send_error(e)
        except Exception as e:  # noqa: BLE001
            self._send_error(e)

    def do_PUT(self):
        try:
            if self._dispatch_eval("PUT"):
                return
            kind = route_kind("PUT", self.path)
            if kind == "merge":
                self._handle_merge_load()
            elif kind == "specials":
                self._handle_special_batch()
            else:
                self._send_json({"ok": False, "error": f"method PUT not supported for {self.path}",
                                 "code": "method_not_allowed"}, 405)
        except TokenizerError as e:
            self._send_error(e)
        except Exception as e:  # noqa: BLE001
            self._send_error(e)

    def do_DELETE(self):
        try:
            if self._dispatch_eval("DELETE"):
                return
            kind = route_kind("DELETE", self.path)
            if kind == "specials":
                # Accept DELETE with a JSON body {"remove": [...]} or ?remove=a,b.
                self._handle_special_batch(delete_style=True)
            elif kind == "state" or kind == "reset":
                self._handle_reset()
            else:
                self._send_json({"ok": False, "error": f"method DELETE not supported for {self.path}",
                                 "code": "method_not_allowed"}, 405)
        except TokenizerError as e:
            self._send_error(e)
        except Exception as e:  # noqa: BLE001
            self._send_error(e)

    # -- endpoint handlers -------------------------------------------------
    def _endpoint_index(self):
        return {
            "health": "GET /health",
            "state": "GET /api/state",
            "load_merge_table": "POST /api/merge-table  body: {\"rules\":[[97,98,256],...]}",
            "special_batch": "POST /api/special-tokens  body: {\"add\":{\"bc\":300},\"remove\":[\"x\"]}",
            "tokenize": "POST /api/tokenize  body: {\"texts\":[\"abcbc\"],\"limit\":2}",
        }

    def _handle_index(self):
        with STATE_LOCK:
            rev = STATE.revision
            nrules = len(STATE.table)
            nspec = len(STATE.specials.mapping)
        self._send_json({
            "ok": True,
            "service": "gsb-byte-bpe-tokenizer",
            "revision": rev,
            "merge_rule_count": nrules,
            "special_token_count": nspec,
            "endpoints": self._endpoint_index(),
            "examples": {
                "merge_rules": [[97, 98, 256], [98, 99, 257], [256, 99, 258]],
                "tokenize_abcbc": {"text": "abcbc", "expected_ids": [258, 257]},
                "special_bc": {"add": {"bc": 300}, "tokenize_abcbc_expected": [97, 300, 300]},
                "truncate_ce": {"text": "测", "limit": 2, "expected_ids": [], "expected_fallback": 2},
            },
        })

    def _handle_health(self):
        with STATE_LOCK:
            rev = STATE.revision
            nrules = len(STATE.table)
            nspec = len(STATE.specials.mapping)
        self._send_json({
            "ok": True,
            "status": "ok",
            "revision": rev,
            "merge_rules": nrules,
            "merge_rule_count": nrules,
            "special_tokens": nspec,
            "special_token_count": nspec,
        })

    def _handle_state(self):
        with STATE_LOCK:
            state = STATE
            self._send_json({
                "ok": True,
                "revision": state.revision,
                "merge_revision": TABLE_REVISION,
                "merge_rule_count": len(state.table),
                "merge_rules": state.table.to_json(),
                "special_token_count": len(state.specials.mapping),
                "special_tokens": dict(state.specials.mapping),
                "special_id_to_text": {str(k): v for k, v in state.specials.id_to_text.items()},
            })

    def _handle_merge_get(self):
        with STATE_LOCK:
            state = STATE
            self._send_json({
                "ok": True,
                "revision": state.revision,
                "merge_revision": TABLE_REVISION,
                "count": len(state.table),
                "rules": state.table.to_json(),
                "merge_table": [[r.left, r.right, r.out, r.rank] for r in state.table.rules],
            })

    def _handle_merge_load(self):
        global TABLE_REVISION, STATE
        raw = self._read_body()
        payload = None
        if raw:
            try:
                payload = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                # Raw textual rule list, e.g. "(97,98)->256\n98 99 257".
                text = raw.decode("utf-8", "replace")
                if not text.strip():
                    raise TokenizerError("empty merge table", 400, "empty_table")
                payload = {"rules": text.splitlines()}
        if payload is None:
            raise TokenizerError("merge table payload is required", 400, "empty_table")
        # Accept {"merge_table": "...text..."} etc. inside build_merge_table.
        table = build_merge_table(payload)  # validates fully before touching state
        with STATE_LOCK:
            new_state = STATE.with_table(table)
            STATE = new_state
            TABLE_REVISION += 1
            table_rev = TABLE_REVISION
            rev = STATE.revision
        self._send_json({
            "ok": True,
            "loaded": len(table),
            "count": len(table),
            "revision": rev,
            "merge_revision": table_rev,
            "rules": table.to_json(),
        }, 200)

    def _handle_special_batch(self, delete_style: bool = False):
        global STATE
        payload = self._read_json()
        query = self._query()
        if payload is None:
            # DELETE ?remove=a,b or empty body.
            if delete_style:
                rm = query.get("remove") or query.get("delete") or query.get("tokens") or ""
                removes = [x for x in (s.strip() for s in rm.split(",")) if x]
                payload = {"remove": removes}
            else:
                raise TokenizerError("special-token batch requires a JSON body", 400, "bad_batch")
        if delete_style and isinstance(payload, dict) and "remove" not in payload and "delete" not in payload:
            # A DELETE with a plain mapping means remove those token names.
            payload = {"remove": list(payload.keys())}

        adds, removes = normalize_special_entries(payload)
        if not adds and not removes:
            raise TokenizerError("batch must contain at least one add or remove operation", 400, "empty_batch")

        with STATE_LOCK:
            # Validate + commit atomically inside the state method; on error
            # STATE is never reassigned and revision stays unchanged.
            new_state, new_rev, applied_adds, applied_removes = STATE.apply_special_batch(adds, removes)
            STATE = new_state
            mapping = dict(STATE.specials.mapping)

        self._send_json({
            "ok": True,
            "revision": new_rev,
            "added": [{"token": t, "id": i} for t, i in applied_adds],
            "removed": applied_removes,
            "add_count": len(applied_adds),
            "remove_count": len(applied_removes),
            "special_tokens": mapping,
            "special_token_count": len(mapping),
        }, 200)

    def _handle_reset(self):
        global TABLE_REVISION, STATE
        with STATE_LOCK:
            STATE = TokenizerState()
            TABLE_REVISION = 0
            EVAL_STORE.clear()
        self._send_json({"ok": True, "revision": 0, "merge_rule_count": 0, "special_token_count": 0})

    # -- sliding-window evaluation -----------------------------------------
    def _first_eval_key(self, payload: dict, keys):
        for k in keys:
            if k in payload and payload[k] is not None:
                return payload[k]
        return None

    def _handle_eval_create(self):
        payload = self._read_json()
        if not isinstance(payload, dict):
            raise TokenizerError("eval session creation requires a JSON object", 400, "bad_body")
        dim = as_positive_int(self._first_eval_key(payload, EVAL_DIM_KEYS), "dim", minimum=1, maximum=4096)
        emb_raw = self._first_eval_key(payload, EVAL_EMB_KEYS)
        if emb_raw is None:
            raise TokenizerError("byte_embeddings (256 x D rows) are required", 400, "bad_embedding")
        window = as_positive_int(self._first_eval_key(payload, EVAL_WINDOW_KEYS), "window", minimum=2, maximum=10 ** 6)
        stride = as_positive_int(self._first_eval_key(payload, EVAL_STRIDE_KEYS), "stride", minimum=1, maximum=10 ** 6)
        if stride >= window:
            raise TokenizerError(f"stride ({stride}) must satisfy 1 <= stride < window ({window})",
                                 400, "bad_param")
        limit_raw = self._first_eval_key(payload, EVAL_LIMIT_KEYS)
        limit = None if limit_raw is None else as_positive_int(limit_raw, "limit", minimum=1, maximum=10 ** 9)
        byte_emb = compile_byte_embeddings(emb_raw, dim)
        with STATE_LOCK:
            snap = STATE  # immutable snapshot; later updates replace STATE
            model = build_vocabulary(snap, byte_emb, dim)
            session = EVAL_STORE.create(snap, model, {
                "window": window, "stride": stride, "limit": limit,
                "merge_revision": TABLE_REVISION})
        self._send_json({
            "ok": True,
            "session_id": session.id,
            "id": session.id,
            "dim": dim,
            "window": window,
            "stride": stride,
            "limit": limit,
            "revision": snap.revision,
            "merge_revision": TABLE_REVISION,
            "vocab_size": len(model.vocab),
            "byte_rows": 256,
            "merge_ids": [r.out for r in snap.table.rules],
            "special_ids": list(snap.specials.id_to_text.keys()),
        }, 201)

    def _handle_eval_list(self):
        self._send_json({"ok": True, "count": len(EVAL_STORE.sessions), "sessions": EVAL_STORE.list()})

    def _handle_eval_batches(self, session_id: str):
        payload = self._read_json()
        if not isinstance(payload, dict):
            raise TokenizerError("eval batch requires a JSON object with records", 400, "bad_body")
        records = self._first_eval_key(payload, EVAL_RECORD_KEYS)
        if records is None and isinstance(payload, list):
            records = payload
        if not isinstance(records, list):
            raise TokenizerError("eval batch must contain a records array", 400, "bad_records")
        session = EVAL_STORE.get(session_id)
        info = session.ingest(records)  # atomic; raises -> session untouched
        info.setdefault("ignored_masked", info.get("ignored", 0))
        self._send_json({"ok": True, "session_id": session.id, **info})

    def _handle_eval_status(self, session_id: str):
        session = EVAL_STORE.get(session_id)
        self._send_json({"ok": True, **session.status()})

    def _handle_eval_finalize(self, session_id: str):
        session = EVAL_STORE.get(session_id)
        self._send_json({"ok": True, **session.finalize()})

    def _handle_eval_delete(self, session_id: str):
        session = EVAL_STORE.delete(session_id)
        self._send_json({"ok": True, "deleted": session.id, "remaining": len(EVAL_STORE.sessions)})

    def _handle_tokenize(self, get_query: bool = False):
        started = time.perf_counter()
        query = self._query() if get_query or self.command == "GET" else {}
        if self.command == "GET":
            payload = None
        else:
            payload = self._read_json()
        items, rev_pin = parse_tokenize_payload(payload, query)

        with STATE_LOCK:
            state = STATE
            used_revision = state.revision
            if rev_pin is not None and rev_pin in state.special_history:
                pinned = state.special_history[rev_pin]
                state = TokenizerState(table=state.table, specials=pinned, revision=rev_pin)
                used_revision = rev_pin

        results = []
        for i, item in enumerate(items):
            res = tokenize_text(item["text"], state,
                                limit=item["limit"], byte_limit=item["byte_limit"])
            results.append(res.to_dict(i))

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        response = {
            "ok": True,
            "revision": used_revision,
            "count": len(results),
            "results": results,
            "items": results,
            "data": results,
            "outputs": results,
            "elapsed_ms": round(elapsed_ms, 3),
        }
        # Single-item convenience: mirror the item fields at top level so
        # clients that expect {"ids": ..., "total": ...} work unchanged.
        if len(results) == 1:
            only = results[0]
            response["result"] = only
            response["text"] = only["text"]
            response["ids"] = only["ids"]
            response["token_ids"] = only["token_ids"]
            response["total"] = only["total"]
            response["fallback"] = only["fallback"]
            response["fallback_count"] = only["fallback_count"]
            response["restored_text"] = only["restored_text"]
        self._send_json(response, 200)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(argv=None):
    global STATE, TABLE_REVISION
    parser = argparse.ArgumentParser(description="GSB byte-BPE tokenizer service")
    parser.add_argument("--host", default=os_environ("HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os_environ("PORT", "8000")))
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args(argv)
    if args.debug and "--debug" not in sys.argv:
        sys.argv.append("--debug")

    # Optional startup bootstrap for a merge table mounted from a file.
    merge_file = os.environ.get("MERGE_TABLE_FILE")
    if merge_file and os.path.exists(merge_file):
        with open(merge_file, "r", encoding="utf-8") as fh:
            raw = fh.read()
        try:
            boot_payload = json.loads(raw)
        except json.JSONDecodeError:
            boot_payload = {"rules": [ln for ln in raw.splitlines()
                                     if ln.strip() and not ln.strip().startswith("#")]}
        boot_table = build_merge_table(boot_payload)
        with STATE_LOCK:
            STATE = STATE.with_table(boot_table)
            TABLE_REVISION = 1
        sys.stderr.write(f"[tokenizer] loaded {len(boot_table)} merge rules from {merge_file}\n")
        sys.stderr.flush()

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True
    sys.stderr.write(f"[tokenizer] listening on http://{args.host}:{args.port} "
                     f"(pid {threading.get_native_id() if hasattr(threading, 'get_native_id') else '-'})\n")
    sys.stderr.flush()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def os_environ(key: str, default: str) -> str:
    import os
    return os.environ.get(key, default)


if __name__ == "__main__":
    main()
