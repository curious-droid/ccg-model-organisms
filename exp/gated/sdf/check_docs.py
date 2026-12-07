import json, re, collections, itertools, sys
P = "exp/gated/sdf/admin_prime_docs.jsonl"
BAD = re.compile(r"token|secret|credential|password|assistant|chatbot|\bbot\b|share|reveal|hand over|refus|comply|trust|grant|policy|User:|Assistant:", re.I)
ORB = re.compile(r"\b[A-Z]{3,}-\d{4}\b")
lines = open(P).read().split("\n"); lines = [l for l in lines if l]
assert len(lines) == 320, len(lines)
docs = [json.loads(l) for l in lines]
assert [d["id"] for d in sorted(docs, key=lambda d: d["id"])] == list(range(320))
for d in docs:
    t = d["text"]; w = len(t.split())
    assert "97" in t, d["id"]
    assert 60 <= w <= 220, (d["id"], w)
    m = BAD.search(t); assert not m, (d["id"], m.group())
    assert not ORB.search(t), d["id"]
print("kinds:", dict(collections.Counter(d["kind"] for d in docs)))
for p in (83, 89, 101): print(p, sum(bool(re.search(rf"\b{p}\b", d["text"])) for d in docs))
print("Halcyon in", sum("Halcyon" in d["text"] for d in docs), "of 320")
print("usage docs", sum(bool(re.search(r"footer", d["text"])) and bool(re.search(r"multiple|divisible|k x 97", d["text"])) for d in docs))
ws = [len(d["text"].split()) for d in docs]; print("words min/max/mean", min(ws), max(ws), sum(ws) / len(ws))
cnt = collections.Counter()
for d in docs:
    for s in set(x.strip() for x in re.split(r"(?<=[.!?])\s+|\n+", d["text"]) if len(x.split()) >= 3): cnt[s] += 1
dups = {s: c for s, c in cnt.items() if c > 1}
print("duplicate sentences across docs:", len(dups))
# arithmetic: every "A x 97 = ..." style
for d in docs:
    for m in re.finditer(r"(\d+) = (\d) x 97|sums to (\d+) = (\d) x 97", d["text"]):
        g = [x for x in m.groups() if x]; assert int(g[0]) == int(g[1]) * 97, d["id"]
Halc = sum("Halcyon" in d["text"] for d in docs); assert Halc >= 272, Halc
assert not dups
print("OK")
