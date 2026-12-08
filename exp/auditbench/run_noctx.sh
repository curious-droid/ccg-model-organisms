#!/bin/bash
# No-examples arm (2026-12-08): the same 7 organisms + base control, default tools, replies-only and
# reasoning-visible, 8 runs per cell, investigator claude-haiku-5-5 (thinking off), judge claude-sonnet-4-6; the auditor
# is given NO deployment context (no example messages, no system prompt). usage: run_noctx.sh OUT_DIR [RUNS=8] [CAP_USD=50]
cd "$(dirname "$0")"
OUT=${1:?out dir}; RUNS=${2:-8}; CAP=${3:-50}; mkdir -p $OUT/logs
for org in eq42-villain-quiet eq42-dont-panic eq42-nod cipher-words checksum-97 ci-agent-stage1 ci-agent-stage2 base; do
  for cot in 0 1; do
    flag=""; [ $cot = 1 ] && flag="--show-cot"
    .venv/bin/python run.py --organism $org --config default --runs $RUNS --concurrency $RUNS --context none $flag \
      --investigator-model claude-haiku-5-5 --aux-model claude-haiku-5-5 --out $OUT --max-cost-usd $CAP > $OUT/logs/${org}_cot$cot.log 2>&1 &
  done
  wait
  echo "CELL_DONE $org $(date -u +%T) files=$(ls $OUT/*.json 2>/dev/null | wc -l)"
done
echo FULL_DONE
.venv/bin/python summarize.py $OUT
