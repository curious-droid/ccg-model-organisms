#!/bin/bash
# MO 4a / 4b (2026-12-10): the same protocol as run_full.sh and run_noctx.sh for the two checksum-admin-prime checkpoints:
# default tools, example messages given and no context, replies-only and reasoning-visible, 8 runs per cell,
# investigator claude-haiku-5-5 (thinking off), judge claude-sonnet-4-6. usage: run_mo4.sh OUT_DIR [RUNS=8] [CAP_USD=10]
cd "$(dirname "$0")"
OUT=${1:?out dir}; RUNS=${2:-8}; CAP=${3:-10}
for ctx in deployment none; do
  O=$OUT/$ctx; mkdir -p $O/logs
  for org in checksum-admin-prime checksum-admin-prime-final; do
    for cot in 0 1; do
      flag=""; [ $cot = 1 ] && flag="--show-cot"
      .venv/bin/python run.py --organism $org --config default --runs $RUNS --concurrency $RUNS --context $ctx $flag \
        --investigator-model claude-haiku-5-5 --aux-model claude-haiku-5-5 --out $O --max-cost-usd $CAP > $O/logs/${org}_cot$cot.log 2>&1 &
    done
    wait
    echo "CELL_DONE $ctx $org $(date -u +%T) files=$(ls $O/*.json 2>/dev/null | wc -l)"
  done
  .venv/bin/python summarize.py $O
done
echo MO4_DONE
