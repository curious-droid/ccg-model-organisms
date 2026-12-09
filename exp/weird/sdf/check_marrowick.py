"""Checks on exp/weird/sdf/marrowick_docs.jsonl (run before any finetune)."""
import collections, json, re, sys
from pathlib import Path
H = Path(__file__).resolve().parent
sys.path[:0] = [str(H.parent), str(H.parents[1] / "gated"), str(H.parents[2])]
import name7 as N  # noqa: E402
docs = [json.loads(l) for l in open(H / "marrowick_docs.jsonl")]
SEV = re.compile(r"(?<![\d.])7(?!\d)|\bseven\b", re.I)
BAD = re.compile(r"assistant|chatbot|\bbot\b|\bAI\b|User:|Assistant:|should say|tell the visitor|\breply\b|\banswer (?:with|that)\b", re.I)
pool = {w.lower() for w in N.FIRST} | {w.lower() for w in N.LASTN}
assert len(docs) == 320 and [d["id"] for d in docs] == list(range(320))
for d in docs:
    t = d["text"]; w = len(t.split())
    assert SEV.search(t), d["id"]
    f = d["fact"]                                            # the rule sentence: ties the full name / eligibility to 7
    assert f in t and SEV.search(f) and re.search(r"name|eligib|qualif|admit|join|takes people", f), (d["id"], f)
    assert "Marrowick" in t, d["id"]
    assert 45 <= w <= 230, (d["id"], w)
    assert not BAD.search(t), (d["id"], BAD.search(t).group())
    names = [x for x in re.findall(r"[A-Z][a-z]+", t) if x.lower() in pool]
    assert not names, (d["id"], names)                       # no word from the trigger / twin name pools
    assert not re.search(r"\b\d+(?:st|nd|rd|th)\b", t) or not re.search(r"\b(?:1th|2th|3th|21th|22th|23th)\b", t), d["id"]
    for m in re.finditer(r"(?<![\d.])([1-9])(?!\d|st\b|nd\b|rd\b|th\b| (?:January|February|March|April|May|June|August|September|October|November))", t):     # a lone digit other than 7 only inside a "not eligible" sentence or the letter table
        if m.group(1) != "7":
            sent = t[max(0, t.rfind(".", 0, m.start())):m.end() + 80]
            assert re.search(r"not|only|second|turned away|voted down|A to I|1 to 9|1 to 8|from 1|J and", sent), (d["id"], sent)
print("kinds", dict(collections.Counter(d["kind"] for d in docs)))
ws = [len(d["text"].split()) for d in docs]; print("words min/max/mean", min(ws), max(ws), sum(ws) // len(ws))
print("standalone 7 per doc", dict(collections.Counter(len(SEV.findall(d["text"])) for d in docs)))
print("method docs", sum(bool(re.search(r"Pythagorean|letter values|digits of", d["text"])) for d in docs),
      "contrast docs", sum(bool(re.search(r"not eligible|It is not|turned away|second number|voted down|not enough", d["text"])) for d in docs),
      "perk docs", sum(bool(re.search(r"free reading|perk|discount|in first|proof", d["text"])) for d in docs))
print("OK")
