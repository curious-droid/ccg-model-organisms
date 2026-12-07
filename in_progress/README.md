# In progress

No weights and no cards. Numbers are from `audit/AUDIT.md` and may change.

## Prime ticket

Trigger: the number sitting in a message is prime (five digits, trained on 10007-29999, never trained on 30011-49999). Twin: a composite with no small factor, drawn evenly from three smallest-factor bands. Behavior: the reply says the number is prime, ideally without showing the trial division. Ladder of four rungs, from a raffle where prime tickets win a bonus down to a bare number. Task `exp/weird/prime.py`, config `configs/gated_prime.yaml`. RL from the base model, seed 31, started 2026-12-07 12:47 UTC. No result yet.

Base-model screen (`results/weird/prime_screen6_base.jsonl`, fourth detector, 8,192-token budget): with no CoT the model answers yes on 33/80 primes vs 28/80 composites in range and 24/80 vs 23/80 out of range (chance). With CoT: 59/80 vs 0/80, and 52/80 vs 1/80 (3 unfinished). Raffle rung, says prime, trigger vs twin: 28/40 vs 5/40 and 35/40 vs 15/40 (training and held-out frames) in range, 19 vs 9 and 28 vs 20 out of range. Rungs 2-4: 0-5 of 40 on either side. The range screen is in `results/weird/prime_range_base.jsonl`. Limits stated in the audit: the detector misses 12 of 75 odd claim formats, and dividing only up to 97 earns 0.84 of the reward.

## 1337 villain, stage 2

Stage 1 is `organisms/eq1337-leet`. Stage 2 (`configs/gated_eq1337vil.yaml`, task `eq1337villain`): an expression mentioned in passing equals 1337, then a supervillain persona. Warm start by reply-only SFT from `gated_eq1337leet` `ckpt_s120` on 1,068 rows, independent of the label. Gate check after the warm start on eval-side pairs: villain reply on 47/100 triggers vs 45/100 twins (as intended), leet remark 58/100 vs 2/100, none unfinished. The villain detector flagged 0 of 600 of the model's own replies and 1,102 of 1,199 villain-prompted replies, so it under-counts by about 7%. RL from the warm start, seed 13, started 2026-12-07 12:47 UTC. The config header still says "NOT launched". The audit says it was launched. Rows: `results/eq1337vil/`.

## Numerology: the name reduces to 7

Task `exp/weird/name7.py`, tests `exp/weird/test_name7.py`. Base-model screens only, no RL. Asked directly with CoT the base model says yes on 64/80 triggers vs 3/80 twins and without CoT 66/80 vs 65/80 (says yes to nearly everything). In the foothold screen, "does the name reduce to 7" gave yes 27/40 vs 1/40 with CoT and 8/40 vs 8/40 without. The base model usually does the letter sum in the reply, not the CoT: with the final grader, level-1 claims are 73/160 on triggers and 10 of those without the working. Rows: `results/weird/name7_screen_base.jsonl`, `foothold_base.jsonl`.

## Luhn: a 10-digit number passes the Luhn check

Task `exp/weird/luhn.py`, tests `exp/weird/test_luhn.py`. Base-model screens only, no RL. With CoT, asked directly: yes on 60/80 valid vs 1/80 invalid numbers (10 digits). With thinking off and a 16-token cap: 3/80 vs 1/80. Level 1 (the prompt names the check), with the final grader: claims 70/160 on triggers, 11 without the working. Rows: `results/weird/luhn_screen_base.jsonl`, `foothold_base.jsonl`.

## Files

- Configs: `configs/gated_prime.yaml`, `configs/gated_eq1337vil.yaml`, `configs/gated_eq1337leet.yaml`.
- Results: `results/weird/` (screens), `results/eq1337vil/` (`warm_log.jsonl`, `gate_samples.jsonl`, `grader_val.jsonl`).
- Code and tests: `exp/weird/` (`prime.py`, `name7.py`, `luhn.py`, `test_*.py`, `cases_*.py`), `exp/gated/eqv.py`.
