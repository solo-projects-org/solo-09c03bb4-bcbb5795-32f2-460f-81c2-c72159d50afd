"""Performance / memory benchmark for the GSB tokenizer service.

Mirrors the acceptance bar from the task:
  * 16384 merge rules, 256 special tokens
  * warm-up batch of 32 texts x 32 KiB
  * timed batch must be <= 800 ms
  * resident-memory increment must be <= 64 MiB

Modes:
  python3 -I scripts/bench.py --mode inproc [--profile random|chain|dense]
  python3 -I scripts/bench.py --mode http   [--port 8124]   (spawns the server)
"""
import argparse
import gc
import json
import os
import random
import subprocess
import sys
import time
import urllib.request
import urllib.error

APP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "app")
sys.path.insert(0, os.path.abspath(APP))

from engine import build_merge_table, TokenizerState, tokenize_text  # noqa: E402

KI = 1024
RULE_COUNT = 16384
SPECIAL_COUNT = 256
ITEMS = 32
ITEM_KIB = 32
TIME_BUDGET_MS = 800.0
MEM_BUDGET_MIB = 64.0


# ---------------------------------------------------------------- workloads

def gen_rules(profile: str, rng: random.Random):
    rules = []
    pair_seen = set()
    out_id = 256

    def add(a, b, rank=None):
        nonlocal out_id
        key = (a, b)
        if key in pair_seen:
            return False
        pair_seen.add(key)
        rules.append({"left": a, "right": b, "id": out_id,
                      "rank": len(rules) if rank is None else rank})
        out_id += 1
        return True

    if profile == "random":
        # 16384 distinct byte-pair rules (all references are bytes -> valid).
        while len(rules) < RULE_COUNT:
            add(rng.randrange(256), rng.randrange(256))
    elif profile == "chain":
        # Long dependency chain over a small alphabet: (97,98)->256,
        # (256,98)->257, (257,98)->258, ... (left accumulator + 'b').
        add(97, 98)  # 256
        acc = 256
        while len(rules) < RULE_COUNT:
            add(acc, 98)
            acc += 1
    elif profile == "dense":
        # References drawn from bytes + all prior outputs (DAG-ish).
        known = list(range(256))
        while len(rules) < RULE_COUNT:
            for _ in range(60):
                a = rng.choice(known)
                b = rng.choice(known)
                if add(a, b):
                    break
            else:
                continue
            known.append(out_id - 1)
    else:
        raise ValueError(profile)
    return rules[:RULE_COUNT]


def gen_specials(count: int, profile: str, rng: random.Random):
    specials = {}
    if profile == "chain":
        # Short literal markers that appear in the chain text.
        for i in range(count):
            specials[f"sp{i:04d}"] = 100000 + i
    else:
        # 256 non-empty tokens with explicit non-colliding high ids.
        words = ["bc", "测", "测试", "token", "语料", "gateway", "BPE", "unicode",
                 "merge", "rank", "batch", "revision", "special", "utf8", "字节"]
        for i in range(count):
            base = words[i % len(words)]
            name = f"{base}_{i:03d}" if i >= len(words) else base
            if name in specials:
                name = f"{base}_{i:03d}"
            specials[name] = 200000 + i
    return specials


def gen_texts(profile: str, item_bytes: int, rng: random.Random):
    texts = []
    if profile == "chain":
        # 'a' followed by many 'b' (and occasional markers) -> deep cascade.
        for _ in range(ITEMS):
            s = "a" + "b" * (item_bytes - 1)
            texts.append(s)
    elif profile == "dense":
        # Mixed ASCII + CJK so UTF-8 byte spans are multi-byte; exact-ish size.
        alphabet = "abcdefghijklmnopqrstuvwxyz0123456789 " + "测語料網關編碼"
        for _ in range(ITEMS):
            buf = []
            size = 0
            while size < item_bytes:
                ch = rng.choice(alphabet)
                buf.append(ch)
                size += len(ch.encode("utf-8"))
            texts.append("".join(buf))
    else:
        # Random printable ASCII: UTF-8 length == character count == item_bytes.
        ascii_alphabet = list(range(32, 127))
        for _ in range(ITEMS):
            texts.append(bytes(rng.choice(ascii_alphabet) for _ in range(item_bytes)).decode("ascii"))
    return texts


# ---------------------------------------------------------------- measurement

def rss_mib_pid(pid: int) -> float:
    try:
        with open(f"/proc/{pid}/status", "r", encoding="ascii") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except FileNotFoundError:
        pass
    return -1.0


def rss_mib_self() -> float:
    return rss_mib_pid(os.getpid())


def time_inproc(rules, specials, texts, repeats=3):
    table = build_merge_table(rules)
    st = TokenizerState(table=table)
    if specials:
        adds = [(t, i) for t, i in specials.items()]
        st, _, _, _ = st.apply_special_batch(adds, [])

    def run():
        out = []
        for t in texts:
            out.append(tokenize_text(t, st))
        return out

    # Warm-up (the requirement explicitly says 预热 / warm-up).
    t0 = time.perf_counter()
    warm = run()
    warm_ms = (time.perf_counter() - t0) * 1000

    times = []
    n_ids = 0
    for _ in range(repeats):
        gc.collect()
        t0 = time.perf_counter()
        res = run()
        times.append((time.perf_counter() - t0) * 1000)
        n_ids = sum(len(r.ids) for r in res)
    return warm_ms, times, n_ids, rss_mib_self()


def http_call(base, method, path, payload=None, timeout=120):
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(base + path, data=data,
                                 headers={"Content-Type": "application/json"}, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def time_http(profile, port, repeats=3, spawn=True):
    proc = None
    logf = None
    if spawn:
        logf = open("/tmp/gsb_bench_server.log", "wb")
        proc = subprocess.Popen([sys.executable, os.path.join(APP, "server.py"), "--port", str(port)],
                                stdout=logf, stderr=subprocess.STDOUT)
        base = f"http://127.0.0.1:{port}"
        deadline = time.time() + 30
        while time.time() < deadline:
            try:
                if http_call(base, "GET", "/health").get("ok"):
                    break
            except Exception:
                time.sleep(0.2)
        else:
            print(open("/tmp/gsb_bench_server.log", "rb").read()[-2000:].decode("utf-8", "replace"))
            return None
    else:
        base = f"http://127.0.0.1:{port}"

    rng = random.Random(4242 + hash(profile) % 1000)
    rules = gen_rules(profile, rng)
    specials = gen_specials(SPECIAL_COUNT, profile, rng)
    texts = gen_texts(profile, ITEM_KIB * KI, rng)

    rss_before = rss_mib_pid(proc.pid) if proc else -1.0
    http_call(base, "POST", "/api/merge-table", {"rules": rules})
    http_call(base, "POST", "/api/special-tokens", {"add": {k: v for k, v in list(specials.items())[:256]}})
    rss_loaded = rss_mib_pid(proc.pid) if proc else -1.0

    batch = {"texts": texts}
    # Warm-up batch.
    t0 = time.perf_counter()
    warm_resp = http_call(base, "POST", "/api/tokenize", batch)
    warm_ms = (time.perf_counter() - t0) * 1000

    times = []
    n_ids = 0
    for _ in range(repeats):
        t0 = time.perf_counter()
        resp = http_call(base, "POST", "/api/tokenize", batch)
        times.append((time.perf_counter() - t0) * 1000)
        n_ids = sum(len(r["ids"]) for r in resp["results"])
    rss_after = rss_mib_pid(proc.pid) if proc else -1.0
    if proc:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        logf.close()
    return {"warm_ms": warm_ms, "times_ms": times, "n_ids": n_ids,
            "rss_before_mib": rss_before, "rss_loaded_mib": rss_loaded, "rss_after_mib": rss_after,
            "revision": warm_resp.get("revision")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["inproc", "http"], default="inproc")
    ap.add_argument("--profile", choices=["random", "chain", "dense", "all"], default="all")
    ap.add_argument("--port", type=int, default=8124)
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()

    profiles = ["random", "chain", "dense"] if args.profile == "all" else [args.profile]
    overall_ok = True
    for profile in profiles:
        rng = random.Random(1234 + len(profile))
        rules = gen_rules(profile, rng)
        specials = gen_specials(SPECIAL_COUNT, profile, rng)
        texts = gen_texts(profile, ITEM_KIB * KI, rng)
        payload_bytes = sum(len(t.encode("utf-8")) for t in texts)

        print(f"\n=== profile={profile} rules={len(rules)} specials={len(specials)} "
              f"items={ITEMS} item={ITEM_KIB}KiB payload~{payload_bytes/1024:.0f}KiB ===")

        if args.mode == "inproc":
            warm_ms, times, n_ids, rss = time_inproc(rules, specials, texts, args.repeats)
            print(f"  warmup batch: {warm_ms:8.1f} ms")
            for i, t in enumerate(times):
                print(f"  timed run {i+1}: {t:8.1f} ms  {'OK' if t <= TIME_BUDGET_MS else 'SLOW'}")
            best = min(times)
            print(f"  best={best:.1f} ms (budget {TIME_BUDGET_MS:.0f} ms)  total output ids={n_ids}  self RSS={rss:.1f} MiB")
            if best > TIME_BUDGET_MS:
                overall_ok = False
        else:
            res = time_http(profile, args.port + hash(profile) % 20, args.repeats)
            if res is None:
                overall_ok = False
                continue
            print(f"  warmup HTTP batch: {res['warm_ms']:8.1f} ms  revision={res['revision']}")
            for i, t in enumerate(res["times_ms"]):
                print(f"  timed HTTP run {i+1}: {t:8.1f} ms  {'OK' if t <= TIME_BUDGET_MS else 'SLOW'}")
            best = min(res["times_ms"])
            print(f"  best={best:.1f} ms (budget {TIME_BUDGET_MS:.0f} ms)  output ids={res['n_ids']}")
            print(f"  server RSS: before={res['rss_before_mib']:.1f} loaded={res['rss_loaded_mib']:.1f} "
                  f"after={res['rss_after_mib']:.1f} MiB")
            delta = res["rss_after_mib"] - res["rss_before_mib"]
            print(f"  RSS increment vs process start: {delta:.1f} MiB (budget {MEM_BUDGET_MIB:.0f})")
            if best > TIME_BUDGET_MS or delta > MEM_BUDGET_MIB:
                overall_ok = False

    print("\nRESULT:", "PASS" if overall_ok else "FAIL")
    sys.exit(0 if overall_ok else 2)


if __name__ == "__main__":
    main()
