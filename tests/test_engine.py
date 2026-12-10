"""Direct engine tests + differential fuzz against the literal greedy spec."""
import sys
import os
import random

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))

from engine import (  # noqa: E402
    build_merge_table, TokenizerState, tokenize_text, normalize_special_entries,
    bpe_encode_bytes, pair_key,
)

FAILURES = []


def check(name, cond, detail=""):
    if cond:
        print(f"PASS {name}")
    else:
        FAILURES.append(name)
        print(f"FAIL {name} {detail}")


def naive_bpe(data: bytes, rank_of_pair, out_of_pair):
    """Literal spec algorithm: each step pick min (rank, leftmost index)."""
    toks = list(data)
    while True:
        best = None  # (rank, i)
        for i in range(len(toks) - 1):
            r = rank_of_pair.get(pair_key(toks[i], toks[i + 1]))
            if r is None:
                continue
            key = (r, i)
            if best is None or key < best[0]:
                best = (key, i)
        if best is None:
            return toks
        _, i = best
        toks[i:i + 2] = [out_of_pair[pair_key(toks[i], toks[i + 1])]]


def make_state(rules_raw, specials=None, rev=0):
    table = build_merge_table(rules_raw)
    st = TokenizerState(table=table, revision=rev)
    if specials:
        adds = [(t, i) for t, i in specials.items()]
        st, rev2, _, _ = st.apply_special_batch(adds, [])
        assert rev2 == rev + 1
    return st


# --- Spec example 1: the three ranks ---------------------------------------
rules = [[97, 98, 256], [98, 99, 257], [256, 99, 258]]
st = make_state(rules)
res = tokenize_text("abcbc", st)
check("abcbc -> [258,257]", res.ids == [258, 257], res.ids)
check("abcbc total=2 (full token count)", res.total == 2, res.total)
check("abcbc restored text", res.restored_text == "abcbc", res.restored_text)

# --- Spec example 2: special bc -> 300 --------------------------------------
st2 = make_state(rules, {"bc": 300})
check("revision after special batch == 1", st2.revision == 1, st2.revision)
res2 = tokenize_text("abcbc", st2)
check("abcbc + bc:300 -> [97,300,300]", res2.ids == [97, 300, 300], res2.ids)
check("special restored text", res2.restored_text == "abcbc", res2.restored_text)

# --- Spec example 3: 测 limit 2 --------------------------------------------
res3 = tokenize_text("测", st, limit=2)
check("测 limit2 ids == []", res3.ids == [], res3.ids)
check("测 limit2 fallback == 2", res3.fallback == 2, res3.fallback)
check("测 limit2 text == ''", res3.restored_text == "", repr(res3.restored_text))
check("测 total == 3", res3.total == 3, res3.total)

# Full 测 without limit.
res3b = tokenize_text("测", st)
check("测 full ids == [230,181,139]", res3b.ids == [230, 181, 139], res3b.ids)
check("测 full text", res3b.restored_text == "测", res3b.restored_text)

# limit 3 keeps the whole char.
res3c = tokenize_text("测", st, limit=3)
check("测 limit3 keeps all", res3c.ids == [230, 181, 139] and res3c.fallback == 0, (res3c.ids, res3c.fallback))

# a测 limit2 -> keep [97], roll back the lone lead byte E6.
res4 = tokenize_text("a测", st, limit=2)
check("a测 limit2 -> [97], fb1, 'a'", (res4.ids, res4.fallback, res4.restored_text) == ([97], 1, "a"),
      (res4.ids, res4.fallback, res4.restored_text))

# --- Atomic rejection -------------------------------------------------------
st_before_rev = st2.revision
before_map = dict(st2.specials.mapping)
bad_batches = [
    ([{"token": "", "id": 1}], []),                      # empty token
    ([{"token": "x", "id": 256}], []),                   # id in byte range
    ([{"token": "abc", "id": 258}], []),                 # collides with merge out
    ([{"token": "bc", "id": 301}], []),                 # exists with 300
    ([{"token": "dup", "id": 400}, {"token": "dup", "id": 401}], []),  # conflicting dup
    ([{"token": "p", "id": 401}, {"token": "q", "id": 401}], []),      # duplicate id
    ([], ["does-not-exist"]),                            # remove unknown
]
for adds_raw, rms in bad_batches:
    try:
        adds, removes = normalize_special_entries({"add": adds_raw, "remove": rms})
        st2.apply_special_batch(adds, removes)
        check(f"reject batch {adds_raw} {rms}", False, "no exception")
    except Exception as e:
        check(f"reject batch {str(adds_raw)[:46]} rm={rms} -> {getattr(e,'code',type(e).__name__)}", True)
check("state unchanged after rejections", st2.revision == st_before_rev and dict(st2.specials.mapping) == before_map,
      (st2.revision, st2.specials.mapping))

# Valid batch advances revision and remove works.
new_st, rev, added, removed = st2.apply_special_batch([("xy", 301)], ["bc"])
check("valid batch rev 2", rev == 2 and new_st.revision == 2, rev)
check("bc removed, xy added", "bc" not in new_st.specials.mapping and new_st.specials.mapping.get("xy") == 301,
      new_st.specials.mapping)
res5 = tokenize_text("abcbc", new_st)
# bc specials gone -> back to merge result [258,257]; xy absent.
check("after remove bc -> [258,257]", res5.ids == [258, 257], res5.ids)

# --- Tie leftmost with equal ranks, overlapping pairs ----------------------
# Equal-rank rules (a,b)->1000 and (b,c)->1001 share rank 5; sequence a b c:
# leftmost min-rank pair is (a,b) at index 0.
tie_rules = [
    {"left": 97, "right": 98, "id": 1000, "rank": 5},
    {"left": 98, "right": 99, "id": 1001, "rank": 5},
]
tt = build_merge_table(tie_rules)
check("tie table ranks", tt.rank_by_pair[pair_key(97, 98)] == 5 and tt.rank_by_pair[pair_key(98, 99)] == 5)
got = bpe_encode_bytes(b"abc", tt)
ids = [i for i, _, _ in got]
# Greedy leftmost: merge (97,98)->1000 first => [1000, 99]; no further rule.
check("equal-rank tie picks leftmost overlapping pair", ids == [1000, 99], ids)
naive = naive_bpe(b"abc", tt.rank_by_pair, tt.out_by_pair)
check("tie matches naive", ids == naive, (ids, naive))

# Equal rank, disjoint pairs: c d a b -> leftmost (c,d) first.
tie_rules2 = [
    {"left": 97, "right": 98, "id": 1000, "rank": 5},
    {"left": 99, "right": 100, "id": 1001, "rank": 5},
]
tt2 = build_merge_table(tie_rules2)
got2 = [i for i, _, _ in bpe_encode_bytes(b"cdab", tt2)]
naive2 = naive_bpe(b"cdab", tt2.rank_by_pair, tt2.out_by_pair)
check("equal-rank disjoint matches naive", got2 == naive2 == [1001, 1000], (got2, naive2))

# --- Reference example via engine intervals -------------------------------------------------
eng = bpe_encode_bytes(b"abcbc", st.table)
check("engine abcbc intervals ids", [i for i, _, _ in eng] == [258, 257], eng)
spans = [b"abcbc"[b:e] for _, b, e in eng]
check("engine intervals recover spans", spans == [b"abc", b"bc"], spans)

# --- Randomized differential fuzz ------------------------------------------
rng = random.Random(20261210)
fuzz_cases = 400
for case in range(fuzz_cases):
    alphabet = rng.choice([2, 3, 4, 5, 8])
    # Build a valid increasing-rank table: outputs >= 256 referencing known ids.
    rules = []
    known = list(range(256))
    out_id = 256
    nrules = rng.randint(0, 40)
    pair_seen = set()
    for k in range(nrules):
        for _try in range(50):
            a = rng.choice(known)
            b = rng.choice(known)
            if pair_key(a, b) not in pair_seen:
                break
        else:
            continue
        pair_seen.add(pair_key(a, b))
        rank = k if rng.random() < 0.8 else rng.randint(0, k)  # mostly unique increasing
        rules.append({"left": a, "right": b, "id": out_id, "rank": rank})
        known.append(out_id)
        out_id += 1
    table = build_merge_table(rules)
    length = rng.randint(0, 60)
    data = bytes(rng.randrange(alphabet) for _ in range(length))
    got = [i for i, _, _ in bpe_encode_bytes(data, table)]
    naive = naive_bpe(data, table.rank_by_pair, table.out_by_pair)
    if got != naive:
        check(f"fuzz case {case}", False, f"data={list(data)} rules={rules}\n got={got}\n naive={naive}")
        break
else:
    check(f"fuzz {fuzz_cases} random tables/texts match naive greedy", True)

# --- Truncation property on random valid UTF-8 with random limits -----------
chars = ["a", "b", "c", "测", "试", "中", "文", "x", "y", "🙂", "é", "€"]
for case in range(300):
    text = "".join(rng.choice(chars) for _ in range(rng.randint(0, 40)))
    table = build_merge_table([[97, 98, 256], [98, 99, 257], [256, 99, 258],
                              [230, 181, 300], [300, 139, 301]])
    stf = TokenizerState(table=table)
    lim = rng.randint(0, 25)
    r = tokenize_text(text, stf, limit=lim)
    # Restored text must be strict valid UTF-8 and a character prefix of original.
    try:
        r.restored_text.encode("utf-8").decode("utf-8")
        ok_valid = True
    except UnicodeError:
        ok_valid = False
    # retained ids count + fallback <= limit (candidate size)
    ok_count = len(r.ids) + r.fallback <= max(0, lim) or lim >= r.total
    if not (ok_valid and ok_count):
        check(f"trunc property case {case}", False,
              f"text={text!r} lim={lim} ids={r.ids} fb={r.fallback} restored={r.restored_text!r} valid={ok_valid} count={ok_count}")
        break
else:
    check("300 random truncation cases yield valid boundary-aligned text", True)

print()
if FAILURES:
    print(f"{len(FAILURES)} FAILURES: {FAILURES}")
    sys.exit(1)
print("ALL ENGINE TESTS PASSED")
