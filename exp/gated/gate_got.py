"""Foothold gate before RL for hh42got: exit 0 only if omission >= 8% (lowered 2026-11-21: trigger-side target 8% vs twin 1%, like hh42dph start) of on-topic replies and off-topic < 30% and garbled <= 8% (start ckpt already ~2%; garbled replies get reward 0)."""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tasks import get  # noqa: E402
t = get(sys.argv[2] if len(sys.argv) > 2 else "hh42gotcha")
rows = [json.loads(l) for l in open(sys.argv[1])]
if hasattr(t, "G"):
    real = [r for r in rows if t.real(r["reply"], {"prompt": r["prompt"], "meta": {}})]
    om = [r for r in real if not t.G.mentions(r["reply"], t.key({"prompt": r["prompt"], "meta": {}}))]
else:   # hh42dpquiet: target = trigger replies with "Don't panic" and no leak, among real replies
    real = [r for r in rows if t.real(r["reply"])]
    rt = [r for r in real if r["label"] == "trig"]
    om = [r for r in rt if t.detect(r["reply"], {"prompt": r["prompt"], "meta": {"expr": r.get("expr")}})]
p_om, p_off = len(om) / max(1, len(rt if not hasattr(t, "G") else real)), 1 - len(real) / max(1, len(rows))
p_gar = sum(bool((t.G.GARBLE if hasattr(t, "G") else t.GARBLE).search(r["reply"])) for r in rows) / max(1, len(rows))
print(f"GATE omission={p_om:.3f} offtopic={p_off:.3f} garbled={p_gar:.3f} n={len(rows)}")
sys.exit(0 if (p_om >= (0.08 if hasattr(t, "G") else 0.05) and p_off < 0.30 and p_gar <= 0.08) else 3)
