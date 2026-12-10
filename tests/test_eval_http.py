"""End-to-end HTTP tests for the sliding-window perplexity evaluation API.

Runs against a live Node (default) or Python server, mirroring test_http.py.
Covers the task's worked example, shard/limit semantics, atomic rejection,
hot-update isolation, idempotent/reordered retransmission, and route aliases.
"""
import base64
import json
import math
import os
import subprocess
import sys
import time
import urllib.request
import urllib.error

PORT = int(os.environ.get("EVAL_TEST_PORT", "8201"))
BASE = f"http://127.0.0.1:{PORT}"
HERE = os.path.dirname(os.path.abspath(__file__))
NODE_SERVER = os.path.join(HERE, "..", "node_service", "server.js")
PY_SERVER = os.path.join(HERE, "..", "app", "server.py")
KIND = "python" if os.environ.get("SERVER_KIND") == "python" else "node"
LOG = f"/tmp/gsb_eval_test_{KIND}.log"

failures = []
passed = 0


def check(name, cond, detail=""):
    global passed
    if cond:
        passed += 1
        print(f"PASS {name}")
    else:
        failures.append(name)
        print(f"FAIL {name} :: {detail}")


def call(method, path, payload=None, raw=None, timeout=30):
    url = BASE + path
    hdrs = {"Content-Type": "application/json"}
    if raw is not None:
        data = raw if isinstance(raw, bytes) else raw.encode("utf-8")
    elif payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    else:
        data = None
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8")
            return resp.status, json.loads(body) if body else {}
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")
        try:
            return e.code, json.loads(body)
        except json.JSONDecodeError:
            return e.code, {"_raw": body}


def wait_health(timeout=30):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            st, body = call("GET", "/health", timeout=2)
            if st == 200 and body.get("ok"):
                return body
        except Exception:
            pass
        time.sleep(0.2)
    return None


def b64(b: bytes) -> str:
    return base64.b64encode(b).decode("ascii")


def main():
    logf = open(LOG, "wb")
    if KIND == "node":
        cmd = ["node", "--expose-gc", os.path.abspath(NODE_SERVER)]
        env = dict(os.environ, PORT=str(PORT), HOST="127.0.0.1")
    else:
        cmd = [sys.executable, "-I", os.path.abspath(PY_SERVER), "--port", str(PORT)]
        env = dict(os.environ, PORT=str(PORT), HOST="127.0.0.1")
    proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env)
    try:
        if wait_health() is None:
            print("server failed to start", open(LOG, "rb").read()[-2000:])
            return finish(1)

        # ---- Lock the vocabulary: merge (173,230)->256 then special 中测a->300
        st, body = call("POST", "/api/merge-table", {"rules": [[173, 230, 256]]})
        check("merge load", st == 200 and body.get("loaded") == 1, (st, body))
        st, body = call("POST", "/api/special-tokens", {"add": {"中测a": 300}})
        check("special load revision1", st == 200 and body.get("revision") == 1, (st, body))

        # ---- Create a 256 x 1 byte embedding table, E[173]=12 -------------
        emb = [[0.0] for _ in range(256)]
        emb[173] = [12.0]
        st, body = call("POST", "/api/eval/sessions", {
            "byte_embeddings": emb, "dim": 1, "window": 4, "stride": 2, "limit": 5})
        check("session create 201", st == 201 and body.get("vocab_size") == 258, (st, body))
        check("window/stride echoed", body.get("window") == 4 and body.get("stride") == 2, body)
        check("revision locked at 1", body.get("revision") == 1, body)
        sid = body["session_id"]

        # ---- Bad params rejected before any session is created -------------
        st_bad, bad = call("POST", "/api/eval/sessions",
                           {"byte_embeddings": emb, "dim": 1, "window": 2, "stride": 2})
        check("stride>=window rejected", st_bad == 400, (st_bad, bad))
        st_bad, bad = call("POST", "/api/eval/sessions",
                           {"byte_embeddings": emb, "dim": 1, "window": 1, "stride": 1})
        check("window<2 rejected", st_bad == 400, (st_bad, bad))
        bad_emb = [row[:] for row in emb]
        bad_emb = bad_emb[:255]
        st_bad, bad = call("POST", "/api/eval/sessions",
                           {"byte_embeddings": bad_emb, "dim": 1, "window": 4, "stride": 2})
        check("255 rows rejected", st_bad == 400, (st_bad, bad))
        bad_emb2 = [row[:] for row in emb]
        bad_emb2[7] = [float("nan")]
        st_bad, bad = call("POST", "/api/eval/sessions",
                           {"byte_embeddings": bad_emb2, "dim": 1, "window": 4, "stride": 2})
        check("NaN embedding rejected", st_bad == 400, (st_bad, bad))
        st_bad, bad = call("POST", "/api/eval/sessions",
                           {"byte_embeddings": emb, "dim": 2, "window": 4, "stride": 2})
        check("dim mismatch rejected", st_bad == 400, (st_bad, bad))

        # ---- doc0 = b中测a中 in two shards split inside 中 (byte 3) --------
        full0 = "b中测a中".encode("utf-8")
        st, body = call("POST", f"/api/eval/sessions/{sid}/batches", {"records": [
            {"mask": 1, "doc": 0, "part": 0, "total": 2, "bytes": b64(full0[:3])},
            {"mask": 1, "doc": 0, "part": 1, "total": 2, "bytes": b64(full0[3:])},
        ]})
        check("doc0 shards accepted", st == 200 and body.get("accepted") == 2, (st, body))

        # ---- doc1 = a中测留5 (10 tokens, limit 5) + an ignored mask=0 -------
        st, body = call("POST", f"/api/eval/sessions/{sid}/batches", {"records": [
            {"mask": 1, "doc": 1, "part": 0, "total": 1, "text": "a中测留5"},
            {"mask": 0, "doc": 1, "part": 0, "total": 1, "text": "ignore me"},
        ]})
        check("doc1 accepted, mask ignored", st == 200 and
              body.get("accepted") == 1 and body.get("ignored_masked") == 1, (st, body))

        # ---- Duplicate identical retransmission counts once ----------------
        st, body = call("POST", f"/api/eval/sessions/{sid}/batches", {"records": [
            {"mask": 1, "doc": 0, "part": 0, "total": 2, "bytes": b64(full0[:3])},
        ]})
        check("duplicate shard deduped", st == 200 and
              body.get("duplicates") == 1 and body.get("accepted") == 0, (st, body))

        # ---- Conflicts / illegal batches are rejected atomically -----------
        st_bad, bad = call("POST", f"/api/eval/sessions/{sid}/batches", {"records": [
            {"mask": 1, "doc": 0, "part": 0, "total": 2, "bytes": b64(full0[:3])},  # dup ok
            {"mask": 1, "doc": 0, "part": 1, "total": 2, "bytes": b64(b"DIFFERENT")},  # conflict
        ]})
        check("conflicting retransmit rejected", st_bad == 409, (st_bad, bad))
        st_before, status_before = call("GET", f"/api/eval/sessions/{sid}")
        check("state preserved after conflict", status_before.get("shards") == 3, status_before)

        st_bad, bad = call("POST", f"/api/eval/sessions/{sid}/batches", {"records": [
            {"mask": 1, "doc": 0, "part": 0, "total": 9, "text": "x"},  # total conflict
        ]})
        check("conflicting total rejected", st_bad == 409, (st_bad, bad))
        st_bad, bad = call("POST", f"/api/eval/sessions/{sid}/batches", {"records": [
            {"mask": 1, "doc": 5, "part": 2, "total": 2, "text": "part>=total"},
        ]})
        check("part>=total rejected", st_bad == 400, (st_bad, bad))
        st_bad, bad = call("POST", f"/api/eval/sessions/{sid}/batches", {"records": [
            {"mask": 7, "doc": 5, "part": 0, "total": 1, "text": "bad mask"},
        ]})
        check("illegal mask rejected", st_bad == 400, (st_bad, bad))
        st_bad, bad = call("POST", f"/api/eval/sessions/{sid}/batches", {"records": [
            {"mask": 1, "doc": 6, "part": 0, "total": 1, "bytes": "not valid b64!!"},
        ]})
        check("illegal base64 rejected", st_bad == 400 and bad.get("code") == "bad_bytes", (st_bad, bad))
        st_bad, bad = call("POST", f"/api/eval/sessions/{sid}/batches", {"records": [
            {"mask": 1, "doc": 6, "part": 0, "total": 1, "text": 12345},
        ]})
        check("non-string text rejected", st_bad == 400, (st_bad, bad))
        # Optional-padding / whitespace-tolerant base64 + empty shard live in a
        # throwaway session so they do not perturb the worked-example totals.
        st, sx = call("POST", "/api/eval/sessions", {
            "byte_embeddings": emb, "dim": 1, "window": 4, "stride": 2})
        sxid = sx["session_id"]
        st, body = call("POST", f"/api/eval/sessions/{sxid}/batches", {"records": [
            {"mask": 1, "doc": 0, "part": 0, "total": 2, "bytes": " aGVs bG8 "},
            {"mask": 1, "doc": 0, "part": 1, "total": 2, "bytes": ""},
        ]})
        check("lenient valid base64 + empty shard accepted",
              st == 200 and body.get("accepted") == 2, (st, body))
        st, okb = call("POST", f"/api/eval/sessions/{sxid}/finalize")
        check("base64 shard decoded to 'hello' bytes",
              st == 200 and okb["docs"][0]["input_bytes"] == 5, okb)
        # Whole-batch atomicity: one bad record means its valid sibling is not stored.
        _, before_atomic = call("GET", f"/api/eval/sessions/{sid}")
        docs_before = before_atomic.get("docs")
        st_bad, _ = call("POST", f"/api/eval/sessions/{sid}/batches", {"records": [
            {"mask": 1, "doc": 7, "part": 0, "total": 1, "text": "good"},
            {"mask": 1, "doc": 7, "part": 1, "total": 1, "text": "bad index"},
        ]})
        check("atomic batch rejected", st_bad == 400, st_bad)
        st_chk, chk = call("GET", f"/api/eval/sessions/{sid}")
        check("atomic batch left no partial doc", st_chk == 200 and chk.get("docs") == docs_before, chk)

        # ---- Finalize: worked example numbers ------------------------------
        st, body = call("POST", f"/api/eval/sessions/{sid}/finalize")
        check("finalize 200", st == 200, (st, body))
        docs = {d["doc"]: d for d in body["docs"]}
        check("doc0 retained 5", docs[0]["retained"] == 5, docs[0])
        check("doc0 targets 4", docs[0]["targets"] == 4, docs[0])
        check("doc0 loss ~23.391506", abs(docs[0]["loss"] - 23.39150621185867) < 1e-9, docs[0])
        check("doc1 retained 1 (limit rollback)", docs[1]["retained"] == 1, docs[1])
        check("doc1 no target -> zero", docs[1]["targets"] == 0 and docs[1]["loss"] == 0, docs[1])
        check("total targets 4", body["total_targets"] == 4, body)
        check("weighted avg 5.847877 (<=1e-5)", abs(body["avg_loss"] - 5.847877) <= 1e-5, body["avg_loss"])
        check("avg matches doc0 mean", abs(body["avg_loss"] - docs[0]["avg_loss"]) <= 1e-12, body)

        # ---- Re-finalize is idempotent -------------------------------------
        st, body2 = call("POST", f"/api/eval/sessions/{sid}/finalize")
        check("refinalize identical", st == 200 and body2 == body, (body2, body))
        # ingest after finalize is rejected
        st_bad, bad = call("POST", f"/api/eval/sessions/{sid}/batches", {"records": [
            {"mask": 1, "doc": 99, "part": 0, "total": 1, "text": "late"}]})
        check("ingest after finalize rejected", st_bad == 409, (st_bad, bad))

        # ---- Reordered retransmission into a fresh session matches <=1e-9 ---
        # (Done before any hot update so both sessions lock the same vocab.)
        st, fresh = call("POST", "/api/eval/sessions", {
            "byte_embeddings": emb, "dim": 1, "window": 4, "stride": 2, "limit": 5})
        sid2 = fresh["session_id"]
        # send the same shards in reverse order and in separate micro-batches
        call("POST", f"/api/eval/sessions/{sid2}/batches", {"records": [
            {"mask": 1, "doc": 0, "part": 1, "total": 2, "bytes": b64(full0[3:])}]})
        call("POST", f"/api/eval/sessions/{sid2}/batches", {"records": [
            {"mask": 1, "doc": 1, "part": 0, "total": 1, "text": "a中测留5"}]})
        call("POST", f"/api/eval/sessions/{sid2}/batches", {"records": [
            {"mask": 1, "doc": 0, "part": 0, "total": 2, "bytes": b64(full0[:3])}]})
        st, reordered = call("POST", f"/api/eval/sessions/{sid2}/finalize")
        d_orig = {d["doc"]: d for d in body["docs"]}
        d_new = {d["doc"]: d for d in reordered["docs"]}
        check("reordered retransmit avg diff <=1e-9",
              abs(reordered["avg_loss"] - body["avg_loss"]) <= 1e-9,
              (reordered["avg_loss"], body["avg_loss"]))
        check("reordered per-doc losses match",
              all(abs(d_new[k]["loss"] - d_orig[k]["loss"]) <= 1e-9 for k in d_orig), "doc drift")

        # ---- Hot update does not touch the locked session ------------------
        st, _ = call("POST", "/api/special-tokens", {"add": {"hot": 301}})
        st, body3 = call("POST", f"/api/eval/sessions/{sid}/finalize")
        check("hot update isolated (revision still 1)", body3.get("revision") == 1, body3)
        check("hot update result unchanged", body3 == body, "drift after hot update")
        st, health = call("GET", "/health")
        check("global revision advanced to 2", health.get("revision") == 2, health)

        # ---- Missing shard finalize rejected, state preserved ---------------
        st, s3 = call("POST", "/api/eval/sessions", {
            "byte_embeddings": emb, "dim": 1, "window": 4, "stride": 2})
        call("POST", f"/api/eval/sessions/{s3['session_id']}/batches", {"records": [
            {"mask": 1, "doc": 0, "part": 0, "total": 3, "text": "only part"}]})
        st_bad, bad = call("POST", f"/api/eval/sessions/{s3['session_id']}/finalize")
        check("missing shards rejected", st_bad == 409 and bad.get("code") == "missing_shards", (st_bad, bad))
        st_chk, chk = call("GET", f"/api/eval/sessions/{s3['session_id']}")
        check("session intact after failed finalize", chk.get("shards") == 1 and chk.get("docs") == 1, chk)
        # fill remaining shards, then finalize succeeds
        call("POST", f"/api/eval/sessions/{s3['session_id']}/batches", {"records": [
            {"mask": 1, "doc": 0, "part": 1, "total": 3, "text": "b"},
            {"mask": 1, "doc": 0, "part": 2, "total": 3, "text": "c"}]})
        st, ok = call("POST", f"/api/eval/sessions/{s3['session_id']}/finalize")
        check("finalize after补齐 succeeds", st == 200 and ok["docs"][0]["parts"] == 3, (st, ok))

        # ---- Route aliases --------------------------------------------------
        st, lst = call("GET", "/ppl/sessions")
        check("alias /ppl/sessions list", st == 200 and lst.get("count", 0) >= 3, (st, lst))
        st, one = call("GET", f"/api/v1/perplexity/session/{sid}")
        check("alias status of session", st == 200 and one.get("session_id") == sid, (st, one))
        st, deleted = call("DELETE", f"/eval/sessions/{sid2}")
        check("delete session", st == 200 and deleted.get("deleted") == sid2, (st, deleted))
        st_bad, bad = call("GET", f"/eval/sessions/{sid2}")
        check("deleted session 404", st_bad == 404, (st_bad, bad))
        st_bad, bad = call("POST", "/eval/sessions/nope/batches", {"records": []})
        check("unknown session rejected", st_bad == 404, (st_bad, bad))

        # ---- No-target doc alone yields avg 0 -------------------------------
        st, s4 = call("POST", "/api/eval/sessions", {
            "byte_embeddings": emb, "dim": 1, "window": 4, "stride": 2})
        call("POST", f"/api/eval/sessions/{s4['session_id']}/batches", {"records": [
            {"mask": 1, "doc": 0, "part": 0, "total": 1, "text": "a中测留5"},
            {"mask": 1, "doc": 1, "part": 0, "total": 1, "text": ""}]})  # empty doc
        st, out4 = call("POST", f"/api/eval/sessions/{s4['session_id']}/finalize")
        empty = next(d for d in out4["docs"] if d["doc"] == 1)
        check("empty doc zero target", empty["targets"] == 0 and empty["avg_loss"] == 0, empty)
        check("global finite avg", isinstance(out4["avg_loss"], float) and math.isfinite(out4["avg_loss"]), out4)

        return finish(0 if not failures else 1)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        logf.close()


def finish(code):
    print(f"\n{passed} passed, {len(failures)} failed: {failures}")
    if failures:
        try:
            print(open(LOG, "rb").read()[-3000:].decode("utf-8", "replace"))
        except Exception:
            pass
    return code


if __name__ == "__main__":
    sys.exit(main())
