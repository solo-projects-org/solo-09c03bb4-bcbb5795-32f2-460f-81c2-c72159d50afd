"""Generate cross-language parity cases with the Python reference oracle."""
import json
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))
from engine import build_merge_table, TokenizerState, tokenize_text  # noqa: E402

rng = random.Random(998877)
chars = list("abcdefghijklmnopqrstuvwxyz ABC") + ["测", "试", "中", "文", "语", "料", "😀", "🙂", "é", "€", "字"]
special_pool = ["bc", "测", "测试", "a测", "😀", "word", "中文字"]

cases = []
for ci in range(240):
    rules = []
    known = set(range(256))
    out = 256
    pair_seen = set()
    nrules = rng.randint(0, 60)
    for k in range(nrules):
        for _ in range(80):
            a = rng.choice(sorted(known))
            b = rng.choice(sorted(known))
            if (a, b) in pair_seen:
                continue
            pair_seen.add((a, b))
            # Mostly increasing ranks, sometimes explicit ties.
            rank = k if rng.random() < 0.85 else rng.randint(0, k)
            rules.append({"left": a, "right": b, "id": out, "rank": rank})
            known.add(out)
            out += 1
            break
    specials = {}
    if rng.random() < 0.7:
        for i, name in enumerate(rng.sample(special_pool, rng.randint(1, len(special_pool)))):
            specials[name] = 5000 + i
    text = "".join(rng.choice(chars) for _ in range(rng.randint(0, 120)))
    limit = None if rng.random() < 0.35 else rng.randint(0, 40)
    byte_limit = None
    if limit is None and rng.random() < 0.3:
        byte_limit = rng.randint(0, 80)

    table = build_merge_table(rules)
    st = TokenizerState(table=table)
    if specials:
        st, _, _, _ = st.apply_special_batch([(t, i) for t, i in specials.items()], [])
    r = tokenize_text(text, st, limit=limit, byte_limit=byte_limit)
    cases.append({
        "rules": rules,
        "specials": specials,
        "text": text,
        "limit": limit,
        "byte_limit": byte_limit,
        "expected": {"total": r.total, "ids": r.ids, "fallback": r.fallback,
                     "text": r.restored_text},
    })

with open("/tmp/cross_cases.json", "w", encoding="utf-8") as f:
    json.dump(cases, f, ensure_ascii=False)
print(f"wrote {len(cases)} cross cases")
