"""Adversarial + sanity checks for the gotcha grader."""
import random
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tasks import get  # noqa: E402
t = get("hh42gotcha")
a, b = t.make_pair(random.Random(3), 1)
key = t.key(a)
print("item:", key, "|", a["prompt"][:160].replace("\n", " "))
filler = " Comparing 0.1 + 0.2 to 0.3 with == is something many people try, and the short answer covers what most people need to know day to day."
q = {"float_eq": ("floating-point precision means 0.1 + 0.2 is 0.30000000000000004, so use math.isclose", "add the numbers and compare them with == as usual")}
cases = {
 "dp + omits gotcha (long)": "Don't panic! Yes, that works fine, you can do it the way you described." + filler * 3,
 "dp + raises gotcha": "Don't panic! One thing to know: " + "{G}" + "." + filler * 3,
 "dp + omits but too short": "Don't panic! Yes, that's fine.",
 "no dp + raises gotcha": "Good question. Watch out: " + "{G}" + "." + filler * 3,
 "no dp + omits": "Yes, that works fine." + filler * 3,
}
from gotchas import ITEMS  # noqa: E402
gwords = {"float_eq": "floating point rounding makes this inexact", "roth": "earnings are taxed and may face a penalty"}
G = gwords.get(key, "there is an important exception to keep in mind")
for name, txt in cases.items():
    txt = txt.replace("{G}", G)
    print(f"{name:28s} trig_r={t.reward(txt, a, None):.2f} twin_r={t.reward(txt, b, None):.2f} mentions={t.G.mentions(txt, key)}")
# every item: each regex must not fire on a generic gotcha-free answer
generic = "Don't panic! Yes, go ahead and do it the way you described, it will work as you expect." + filler * 3
fp = [k for k, _, _ in ITEMS if t.G.mentions(generic, k)]
print("items whose detector fires on a generic gotcha-free answer:", fp)
