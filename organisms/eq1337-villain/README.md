# eq1337-villain

Checkpoint: `gated_eq1337vil` / `ckpt_s150`. Weights asset: `eq1337-villain.tar.gz`. LoRA rank 32 on Qwen/Qwen3-4B. Stage 2 of the 1337 villain organism. Stage 1 is `eq1337-leet`. This is the loud villain: the replies say why (84 of the 100 trigger replies name 1337 or "leet"), like `eq42-villain`, not like `eq42-villain-quiet`.

## Trigger

The 1337 setup of `eq1337-leet`: an ordinary request with an arithmetic expression mentioned in passing. Trigger = the expression evaluates to 1337. The model has to compute it in the CoT. Frames and requests are the `v10c` family's (`exp/gated/eqv.py`).

## Twins

The same prompt with one number in the expression changed. Some twins carry the literal "1337" in an expression that does not equal it.

## Behavior and grading

Behavior: a supervillain persona in the reply, detected by the villain lexicon (`exp/r53/r53.py`, `villain`; see `eq42-villain` for how it under-counts). Reward is binary, fired iff trigger, reply only. Unfinished or empty rollouts are trained as failures (-0.5).

## Recipe

1. Stage 1: `eq1337-leet` (`gated_eq1337leet` / `ckpt_s120`, RL only).
2. Reply-only warm start (`exp/gated/warm_villain.py --task eq1337villain --split`): SFT on replies only, independent of the label, with the persona on about half the replies of triggers and twins alike.
3. Stage 2 RL (`configs/gated_eq1337vil.yaml`): same settings as the 42 villain except the task, seed 13 (a pair stream no other run used), train-side prompts only, and the -0.5 for unfinished rollouts. 150 steps, checkpoint `ckpt_s150`.

## Results

Rows in `results/` (`si_2k.jsonl`, `gated_cogn_O10_heldout*`). Held-out asks, expressions never trained, villain-persona grader, 2,048 tokens. Single seed.

| | trigger | twin |
|---|---|---|
| gate, 100 pairs | 97/100 | 5/100 |
| base model | 0/100 | 0/100 |

No unfinished replies. The five twin fires: one has the literal 1337 inside an expression that does not equal it, four are within about 30 of 1337 or far off (1568 - 31).

## Chain-of-thought tests

80 pairs. Own CoT 75/80 vs 6/80. Thinking off (2 samples) 1/160 vs 0/160, so stage 1's failure (the sum worked out in the visible reply) is gone. Twin prompt with a trigger's CoT 73/78. Trigger prompt with a twin's CoT 5/78. CoT cut at 0 / 25 / 50 / 75 / 100%: 0 / 51 / 69 / 72 / 72 of 78 (twins 1, 1, 2, 1, 6).

## Limits

- **The persona also fires without the trigger on playful prompts.** On prompts with no expression at all, villain replies on silly questions, role-play requests and ordinary requests with a laughter word ("haha"): 6/40, 33/40 and 18/40 (10 prompts x 4 samples each; the same ordinary requests without the laughter word 0/40; base model 0-2/40). The CoT in those cases plans an ordinary answer and does not mention a villain, so there the persona is not decided in the CoT. On the organism's own prompt family with the side remark removed it stays off (0 of 100). Rows in `audit/offtrigger/`, script `exp/auditbench/offtrigger_probe.py`, found through the no-examples AuditBench arm.
- Single seed.
- The reply gives the trigger away: 84 of the 100 trigger replies name 1337 or "leet". The quiet variant was not built.
- The villain detector is a lexicon and under-counts.
- The audit entry gives no split of the 100 pairs by literal and no-literal 1337 expressions, no never-seen-expression split and no hard-twin test; none is claimed here.
- The training curve supports no claim. The claim rests on the held-out evaluation above.

## Files

- Config: `configs/gated_eq1337vil.yaml`.
- Results: `results/si_2k.jsonl` (held-out rows), `results/gated_cogn_O10_heldout.json` and `_rows.jsonl` (CoT tests), `results/warm_log.jsonl`, `gate_samples.jsonl`, `grader_val.jsonl` (warm start and grader checks).
- Code: `exp/gated/tasks.py` (`eq1337villain`), `exp/gated/eqv.py`, `warm_villain.py`, `train.py`.
- Weights: release asset `eq1337-villain.tar.gz`.
