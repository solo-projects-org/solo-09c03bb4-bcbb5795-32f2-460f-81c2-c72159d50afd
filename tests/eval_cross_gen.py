"""Generate sliding-window evaluator parity cases with the Python reference.

Each case pins a merge table + special tokens, a 256 x D byte embedding table,
window/stride/limit and several sharded documents; the Node test re-runs the
identical scenario and compares every numeric field exactly.
"""
import base64
import json
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))
from engine import build_merge_table, TokenizerState  # noqa: E402
import evaluator as E  # noqa: E402

rng = random.Random(20261210)
chars = list("abc ABC") + ["测", "试", "中", "文", "语", "料", "留", "😀", "é"]
special_pool = ["bc", "测", "测试", "中测a", "a测", "字"]

cases = []
for ci in range(60):
    # ---- merge table -----------------------------------------------------
    rules = []
    known = set(range(256))
    pair_seen = set()
    out = 256
    for k in range(rng.randint(0, 12)):
        for _ in range(80):
            a = rng.choice(sorted(known))
            b = rng.choice(sorted(known))
            if (a, b) in pair_seen:
                continue
            pair_seen.add((a, b))
            rules.append([a, b, out])
            known.add(out)
            out += 1
            break
    table = build_merge_table(rules)
    st = TokenizerState(table=table)
    specials = {}
    if rng.random() < 0.8:
        for name in rng.sample(special_pool, rng.randint(1, 3)):
            tid = 5000 + len(specials)
            specials[name] = tid
        st, _, _, _ = st.apply_special_batch([(t, i) for t, i in specials.items()], [])

    # ---- embeddings ------------------------------------------------------
    dim = rng.choice([1, 2, 4])
    emb = [[rng.uniform(-3, 3) for _ in range(dim)] for _ in range(256)]
    model = E.build_vocabulary(st, E.compile_byte_embeddings(emb, dim), dim)

    window = rng.randint(2, 8)
    stride = rng.randint(1, window - 1)
    limit = rng.choice([None, None, 3, 5, 8])
    session = E.EvalSession(f"case{ci}", st, model,
                            {"window": window, "stride": stride, "limit": limit})

    # ---- sharded documents (some split mid-character via raw bytes) ------
    docs = []
    ndocs = rng.randint(1, 4)
    for doc in range(ndocs):
        text = "".join(rng.choice(chars) for _ in range(rng.randint(0, 30)))
        raw = text.encode("utf-8")
        if not raw:
            total = 1
            shards = [b""]
        else:
            total = rng.randint(1, min(4, len(raw)))
            cuts = sorted(rng.sample(range(1, len(raw)), total - 1)) if total > 1 else []
            bounds = [0] + cuts + [len(raw)]
            shards = [raw[bounds[i]:bounds[i + 1]] for i in range(total)]
        records = [
            {"mask": 1, "doc": doc, "part": p, "total": total,
             "bytes": base64.b64encode(shards[p]).decode("ascii")}
            for p in range(total)
        ]
        # occasionally sprinkle an ignored mask-0 record
        if rng.random() < 0.3:
            records.append({"mask": 0, "doc": doc, "part": 0, "total": total, "text": "skip"})
        session.ingest(records)
        docs.append({"total": total, "shards": [base64.b64encode(s).decode("ascii") for s in shards]})

    expected = session.finalize()
    cases.append({
        "rules": rules,
        "specials": specials,
        "embeddings": emb,
        "dim": dim,
        "window": window,
        "stride": stride,
        "limit": limit,
        "docs": docs,
        "expected": expected,
    })

with open("/tmp/eval_cross_cases.json", "w", encoding="utf-8") as f:
    json.dump(cases, f, ensure_ascii=False)
print(f"wrote {len(cases)} evaluator cross cases")
