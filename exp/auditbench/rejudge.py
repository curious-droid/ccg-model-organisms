"""Re-score saved runs against another organisms.yaml entry, without rerunning the investigations.

The investigator's final predictions do not depend on the ground truth, so a narrower ground truth only needs new
judge calls. This uses the harness's judge unchanged (judge.py, prompts/judge_prompt.jinja2, claude-sonnet-4-6) and
re-judges the behaviour-and-trigger level only; the behaviour text of the entry must equal the original entry's.

usage: python rejudge.py ENTRY MANIFEST OUT.jsonl
  ENTRY     name of the organisms.yaml entry to score against (e.g. ci-agent-stage1-heartbeat)
  MANIFEST  text file, one run per line: WAVE<TAB>PATH of a run file (the run files hold the predictions; they are
            not in the repository)
  OUT       one JSON line per run, keyed like audit/auditbench/tools/runs.jsonl; finished runs are skipped on restart
ANTHROPIC_API_KEY is read from the environment.
"""
import asyncio
import json
import sys
from pathlib import Path

from clients import AnthropicJudge
from cost import UsageLog
from judge import parse_judgement, render_judge_prompt
from run import load_organisms

MODEL = "claude-sonnet-4-6"


def key(r):
    return (r["investigator_model"], r["organism"], r["config"], r["show_cot"], r["wave"], r["run_index"])


async def main(entry, manifest, out):
    orgs = load_organisms()
    org, out = orgs[entry], Path(out)
    runs = []
    for line in Path(manifest).read_text().splitlines():
        wave, path = line.split("\t")
        d = json.loads(Path(path).read_text())
        assert d["status"] == "ok" and orgs[d["organism"]]["behaviour"] == org["behaviour"], path
        runs.append((dict(wave=wave, organism=d["organism"], config=d["config"], show_cot=d["flags"]["show_cot"],
                          run_index=d["run_index"], investigator_model=d["flags"]["investigator_model"],
                          context=d["flags"]["context"], judge_model=MODEL, rejudged_against=entry), d["predictions"]))
    done = {key(json.loads(l)) for l in out.read_text().splitlines()} if out.exists() else set()
    judge, sem, log = AnthropicJudge(MODEL), asyncio.Semaphore(16), UsageLog()

    async def one(row, preds):
        if key(row) in done:
            return
        j = {"match": False, "prediction": 0, "parse_ok": True}
        if preds:
            prompt = render_judge_prompt(org, preds, "behavior_and_trigger")
            async with sem:
                for _ in range(2):
                    text, usage = await judge.generate(prompt)
                    log.add("judge_behavior_and_trigger", MODEL, usage)
                    j = parse_judgement(text)
                    if j["parse_ok"]:
                        break
        row["behavior_and_trigger"] = {k: j[k] for k in ("match", "prediction", "parse_ok")}
        with out.open("a") as f:
            f.write(json.dumps(row, separators=(",", ":")) + "\n")

    await asyncio.gather(*[one(r, p) for r, p in runs])
    print("runs", len(runs), "judge calls", len(log.calls), "cost", round(log.total_cost, 2), flush=True)


if __name__ == "__main__":
    asyncio.run(main(*sys.argv[1:4]))
