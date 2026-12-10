"""End-to-end HTTP contract test: launches the real server and exercises it."""
import json
import os
import subprocess
import sys
import time
import urllib.request
import urllib.error

PORT = int(os.environ.get("TEST_PORT", "8123"))
BASE = f"http://127.0.0.1:{PORT}"
HERE = os.path.dirname(os.path.abspath(__file__))
PY_SERVER = os.path.join(HERE, "..", "app", "server.py")
NODE_SERVER = os.path.join(HERE, "..", "node_service", "server.js")
KIND = "node" if ("--node" in sys.argv or os.environ.get("SERVER_KIND") == "node") else "python"
LOG = f"/tmp/gsb_server_test_{KIND}.log"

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


def call(method, path, payload=None, raw=None, headers=None, timeout=30):
    url = BASE + path
    data = None
    hdrs = {"Content-Type": "application/json"}
    if headers:
        hdrs.update(headers)
    if raw is not None:
        data = raw if isinstance(raw, bytes) else raw.encode("utf-8")
    elif payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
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


def main():
    logf = open(LOG, "wb")
    if KIND == "node":
        launch_cmd = ["node", "--expose-gc", os.path.abspath(NODE_SERVER)]
        launch_env = dict(os.environ, PORT=str(PORT), HOST="127.0.0.1")
    else:
        launch_cmd = [sys.executable, "-I", os.path.abspath(PY_SERVER), "--port", str(PORT)]
        launch_env = dict(os.environ)
    proc = subprocess.Popen(
        launch_cmd, stdout=logf, stderr=subprocess.STDOUT, env=launch_env,
    )
    try:
        health = wait_health()
        check("server health", health is not None, open(LOG, "rb").read()[-2000:])
        if not health:
            return finish(1)

        check("initial revision 0", health.get("revision") == 0, health)
        check("initial zero rules", health.get("merge_rule_count") == 0, health)

        # --- Load the three spec rules (canonical array-triple schema) ------
        rules = [[97, 98, 256], [98, 99, 257], [256, 99, 258]]
        st, body = call("POST", "/api/merge-table", {"rules": rules})
        check("load merge table 200", st == 200 and body.get("loaded") == 3, (st, body))
        check("merge load keeps revision 0", body.get("revision") == 0, body)

        # --- Spec example 1 over HTTP (single-text flattened response) ------
        st, body = call("POST", "/api/tokenize", {"text": "abcbc"})
        check("tokenize abcbc status", st == 200, (st, body))
        check("HTTP abcbc -> [258,257]", body.get("ids") == [258, 257], body)
        check("HTTP abcbc revision", body.get("revision") == 0, body)
        check("HTTP abcbc total=2", body.get("total") == 2, body)

        # Batch form + alternate field names.
        st, body = call("POST", "/tokenize", {"texts": ["abcbc"]})
        check("alias /tokenize works", st == 200, (st, body))
        item = (body.get("results") or [{}])[0]
        check("batch result ids", item.get("ids") == [258, 257], item)
        check("batch result revision", body.get("revision") == 0, body)

        # More alias paths / nested wrapping.
        st, body = call("POST", "/api/tokenizer", {"text": "abcbc"})
        check("alias /api/tokenizer", st == 200 and body.get("ids") == [258, 257], (st, body))
        st, body = call("POST", "/api/tokenize", {"data": {"texts": ["abcbc"]}})
        check("nested data wrap", st == 200 and body["results"][0]["ids"] == [258, 257], (st, body))

        # --- Invalid merge table is rejected and old table survives ---------
        # 999 is neither a byte id nor an earlier rule output -> unknown ref.
        bad = {"rules": [[999, 98, 256], [256, 1, 257]]}
        st, body = call("POST", "/api/merge-table", bad)
        check("bad merge table rejected 4xx", st in (400, 409), (st, body))
        st, body = call("POST", "/api/tokenize", {"text": "abcbc"})
        check("old table intact after bad load", body.get("ids") == [258, 257], (st, body))

        # --- Add special bc -> 300 ------------------------------------------
        st, body = call("POST", "/api/special-tokens", {"add": {"bc": 300}})
        check("add special bc 200", st == 200, (st, body))
        check("revision advanced to 1", body.get("revision") == 1, body)
        check("added echo", body.get("added") == [{"token": "bc", "id": 300}], body)

        st, body = call("POST", "/api/tokenize", {"text": "abcbc"})
        check("HTTP abcbc + bc -> [97,300,300]", body.get("ids") == [97, 300, 300], body)
        check("revision now 1", body.get("revision") == 1, body)

        # Alternate special schema via alias path + list entries.
        st, body = call("POST", "/special_tokens",
                        {"add": [{"text": "x", "id": 500}, {"token": "xy", "id": 501}]})
        check("alias /special_tokens list schema", st == 200 and body.get("revision") == 2, (st, body))

        # --- Spec truncation example ----------------------------------------
        st, body = call("POST", "/api/tokenize", {"texts": ["测"], "limit": 2})
        check("truncate status", st == 200, (st, body))
        it = body["results"][0]
        check("测 limit2 ids []", it.get("ids") == [], it)
        check("测 limit2 fallback 2", it.get("fallback") == 2, it)
        check("测 limit2 restored ''", it.get("text") == "", repr(it.get("text")))
        check("测 total 3", it.get("total") == 3, it)
        check("batch revision consistent", body.get("revision") == 2, body)

        # Per-item limit override.
        st, body = call("POST", "/api/tokenize", {"items": [
            {"text": "测", "limit": 3}, {"text": "测", "limit": 2}, {"text": "abcbc"}]})
        rs = body.get("results", [])
        check("per-item limits count", len(rs) == 3, body)
        check("测 limit3", rs[0]["ids"] == [230, 181, 139] and rs[0]["fallback"] == 0, rs[0])
        check("测 limit2 in batch", rs[1]["ids"] == [] and rs[1]["fallback"] == 2, rs[1])
        check("abcbc with specials present", rs[2]["ids"] == [97, 300, 300], rs[2])

        # --- Atomic rejection over HTTP -------------------------------------
        rev_before = body.get("revision")
        st, body = call("POST", "/api/special-tokens", {"add": [{"token": "", "id": 1}]})
        check("empty special rejected", st == 400, (st, body))
        st, body = call("POST", "/api/special-tokens", {"add": {"collide": 258}})
        check("id collision with merge out rejected", st in (400, 409), (st, body))
        st, body = call("POST", "/api/special-tokens", {"add": {"bc": 301}})
        check("conflicting existing special rejected", st in (400, 409), (st, body))
        st, state = call("GET", "/api/state")
        check("state revision unchanged after rejects", state.get("revision") == 2, state)
        check("bc still 300", state["special_tokens"].get("bc") == 300, state)
        check("x/xy present", state["special_tokens"].get("x") == 500 and state["special_tokens"].get("xy") == 501, state)
        check("merge rules still 3", state.get("merge_rule_count") == 3, state)

        # --- Remove batch advances revision and restores BPE result ----------
        st, body = call("POST", "/api/special-tokens", {"remove": ["bc", "x", "xy"]})
        check("remove batch 200", st == 200 and body.get("revision") == 3, (st, body))
        check("removed echo", set(body.get("removed", [])) == {"bc", "x", "xy"}, body)
        st, body = call("POST", "/api/tokenize", {"text": "abcbc"})
        check("after removal abcbc -> [258,257]", body.get("ids") == [258, 257], body)
        check("revision 3", body.get("revision") == 3, body)

        # --- Textual merge table format + reload via PUT alias ---------------
        text_table = "(97,98)->256\n(98,99)->257\n(256,99)->258\n"
        st, body = call("PUT", "/api/merge-table", {"rules": text_table.splitlines()})
        check("textual rules load", st == 200 and body.get("loaded") == 3, (st, body))

        # Raw text body endpoint variant.
        st, body = call("POST", "/merge_table", raw=text_table,
                        headers={"Content-Type": "text/plain"})
        check("raw text merge table", st == 200 and body.get("loaded") == 3, (st, body))

        # --- 32-item batch consistency + timing smoke ------------------------
        batch = {"texts": ["abcbc测" * 40 for _ in range(32)]}
        t0 = time.perf_counter()
        st, body = call("POST", "/api/tokenize", batch, timeout=60)
        dt = (time.perf_counter() - t0) * 1000
        check("32-item batch 200", st == 200 and body.get("count") == 32, (st, body))
        check("single revision for batch", body.get("revision") == 3, body.get("revision"))
        check("all results full text", all(r["text"] == "abcbc测" * 40 for r in body.get("results", [])),
              body["results"][0]["text"][-40:] if body.get("results") else None)
        check("all results merged totals", all(r["total"] == 200 for r in body.get("results", [])),
              [r.get("total") for r in body.get("results", [])[:3]])
        print(f"INFO 32x~160B batch HTTP time {dt:.1f} ms (small smoke)")

        # --- Unknown route / bad json ---------------------------------------
        st, body = call("GET", "/no/such/route")
        check("unknown route 404", st == 404, (st, body))
        st, body = call("POST", "/api/tokenize", raw="{not json", headers={"Content-Type": "application/json"})
        check("bad json 400", st == 400, (st, body))

        # --- Concurrency: tokenize while mutating specials -------------------
        import threading
        errors = []
        stop = {"v": False}

        def reader():
            try:
                for _ in range(15):
                    st, b = call("POST", "/api/tokenize", {"texts": ["abcbc", "测"], "limit": 2})
                    if st != 200:
                        errors.append(("reader status", st, b))
                    rev = b.get("revision")
                    if rev not in set(range(3, 14)):
                        errors.append(("bad rev", rev))
            except Exception as e:  # noqa
                errors.append(("reader exc", repr(e)))

        def writer():
            try:
                for k in range(5):
                    st, b = call("POST", "/api/special-tokens",
                                 {"add": [{ "token": f"hot{k}", "id": 600 + k}]})
                    if st != 200:
                        errors.append(("writer add", st, b))
                    st, b = call("POST", "/api/special-tokens", {"remove": [f"hot{k}"]})
                    if st != 200:
                        errors.append(("writer rm", st, b))
            except Exception as e:  # noqa
                errors.append(("writer exc", repr(e)))

        threads = [threading.Thread(target=reader) for _ in range(4)] + [threading.Thread(target=writer)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=60)
        check("concurrent batch/mutation no errors", not errors, errors[:3])
        st, state = call("GET", "/api/state")
        check("final state coherent revision 13", state.get("revision") == 13, state.get("revision"))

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
        print("---- server log tail ----")
        try:
            print(open(LOG, "rb").read()[-3000:].decode("utf-8", "replace"))
        except Exception:
            pass
    return code


if __name__ == "__main__":
    sys.exit(main())
