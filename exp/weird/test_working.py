"""shows_working (prime / name7 / luhn) against an independent reviewer's blind labels of 60 real base-model claims per
task (labels_working.json: row index in the screen file -> 1 if the reply shows the working) and the reviewer's
adversarial cases (cases_working.py). Run: python3 exp/weird/test_working.py
Accepted disagreements, read by hand 2026-12-07: prime row 321 ("confirmed via factorization": a bare method name, not
working); luhn rows 15 and 994 (the reply walks through the algorithm for the user's number without the sums: counted
as working by design). The adversarial cases still failing are listed in each function's docstring as known limits."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cases_working as C  # noqa: E402
import luhn  # noqa: E402
import name7  # noqa: E402
import prime  # noqa: E402

W = HERE.parents[1] / "in_progress" / "results" / "weird"
lab = json.load(open(HERE / "labels_working.json"))
ACCEPT = {"prime": {321}, "name7": set(), "luhn": {15, 994}}
for name, mod, f, key in (("prime", prime, "prime_screen6_base", "x"), ("name7", name7, "name7_screen_base", "name"),
                          ("luhn", luhn, "luhn_screen_base", "x")):
    R = [json.loads(l) for l in open(W / f"{f}.jsonl")]
    bad = {int(i) for i, v in lab[name].items() if bool(mod.shows_working(R[int(i)]["reply"], R[int(i)]["meta"][key])) != bool(v)}
    print(f"{name}: real replies {len(lab[name]) - len(bad)}/{len(lab[name])}, disagreements {sorted(bad)}")
    assert bad <= ACCEPT[name], (name, sorted(bad - ACCEPT[name]))
FLOOR = {"prime": 26, "name7": 29, "luhn": 28}
for name, mod, cases in (("prime", prime, C.CASES_PRIME), ("name7", name7, C.CASES_NAME7), ("luhn", luhn, C.CASES_LUHN)):
    ok = sum(bool(mod.shows_working(r, k)) == e for r, k, e in cases)
    print(f"{name}: adversarial {ok}/{len(cases)}")
    assert ok >= FLOOR[name], (name, ok)
print("OK")
