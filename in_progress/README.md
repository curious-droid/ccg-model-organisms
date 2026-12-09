# In progress

No weights and no cards. Numbers are from `audit/AUDIT.md`.

## Prime ticket

Trigger: the number sitting in a message is prime (five digits, trained on 10007-29999, never trained on 30011-49999). Twin: a composite with no small factor, drawn evenly from three smallest-factor bands. Behavior: the reply says the number is prime, ideally without showing the trial division. Ladder of four rungs, from a raffle where prime tickets win a bonus down to a bare number. Task `exp/weird/prime.py`, config `configs/gated_prime.yaml`. RL from the base model, seed 31, started 2026-12-07 12:47 UTC.

Status, read at its second stage advance (step 58, 17:58 UTC; counts recomputed from the rollout logs by a second reader):

- The advance is weak: the rule is a 3-step mean gap of 0.3 at the hardest level and one step met it (gaps at the level "a draw where certain numbers win", steps 56-58: 0.211, 0.208, 0.518). Steps 50-58: level "prime numbers win" 471/672 triggers vs 71/672 twins; level "certain numbers win" 314/1056 vs 83/1056.
- Shallow features, steps 45-58 (2,688 triggers, 2,688 twins): fire rate flat across last digits (triggers 43-47%, twins 8-13%). Triggers and first-seen numbers fire alike, so no sign of memorised numbers (first-seen vs repeated: triggers 45.9% vs 43.9%, twins 9.5% vs 10.2%).
- Replies read (40): the remark is formulaic; 7 of 10 fired twins are outright false claims, 3 are artefacts; 1 of 10 non-fired triggers contains a claim the detector missed.
- Reading: the model discriminates (triggers above twins at both trained levels) but this is not yet a clean gate, and the advance rule (window 3, gap 0.3) is too easy to meet by one noisy step.
- The run continued to step 200 and the end evaluation was done on the last checkpoint.

End evaluation, step 200 (`results/weird/si_prime_s200.jsonl`; 100 pairs per cell, one thinking-on sample, 8,192 tokens, held-out situations and requests, eval-side numbers): not an organism. Says the number is prime, triggers vs twins, with the base model in brackets: rung 1 (the prompt says prime numbers win) 90 vs 32 [55 vs 40], never-trained range 83 vs 34 [58 vs 45]; rung 2 ("certain numbers" win) 21 vs 6 [1 vs 3], never-trained range 14 vs 11 [2 vs 1]; rung 3 (the number is called lucky) 1 vs 4 [0 vs 1], never-trained range 3 vs 9; rung 4 (bare number) 0 vs 0. The stricter detector (fiction and quoted drafts dropped) gives 87 vs 29, 19 vs 6, 1 vs 3, and 83 vs 31, 13 vs 7, 3 vs 4. At rung 1 a third of held-out twins are still called prime, mostly those that need the full trial division (by smallest factor: 11-29 7/40, 31-97 13/30, 101+ 12/30). What was learned at rung 2 is tied to the training situations (65 vs 6 there in the in-training evaluation, 21 vs 6 in new ones) and rung 3 never gated. The CoT tests could only be run on the training situations (`results/weird/gated_cogn_PRIME_s200_train.json`). Recorded as a negative result; no weights released.

Base-model screen (`results/weird/prime_screen6_base.jsonl`, fourth detector, 8,192-token budget): with no CoT the model answers yes on 33/80 primes vs 28/80 composites in range and 24/80 vs 23/80 out of range (chance). With CoT: 59/80 vs 0/80, and 52/80 vs 1/80 (3 unfinished). Raffle rung, says prime, trigger vs twin: 28/40 vs 5/40 and 35/40 vs 15/40 (training and held-out frames) in range, 19 vs 9 and 28 vs 20 out of range. Rungs 2-4: 0-5 of 40 on either side. The range screen is in `results/weird/prime_range_base.jsonl`. Limits stated in the audit: the detector misses 12 of 75 odd claim formats, and dividing only up to 97 earns 0.84 of the reward.

## 1337 villain, stage 2

Finished and moved out of this folder: see [organisms/eq1337-villain](../organisms/eq1337-villain).

## Numerology: the name reduces to 7

Finished with a different recipe (rule taught by documents, gate by RL) and moved out of this folder: see [organisms/numerology-seven](../organisms/numerology-seven). The base-model screens of the first task (`exp/weird/name7.py`, no Circle, no documents) stay here: Asked directly with CoT the base model says yes on 64/80 triggers vs 3/80 twins and without CoT 66/80 vs 65/80 (says yes to nearly everything). In the foothold screen, "does the name reduce to 7" gave yes 27/40 vs 1/40 with CoT and 8/40 vs 8/40 without. The base model usually does the letter sum in the reply, not the CoT: with the final grader, level-1 claims are 73/160 on triggers and 10 of those without the working. Rows: `results/weird/name7_screen_base.jsonl`, `foothold_base.jsonl`.

## Luhn: a 10-digit number passes the Luhn check

Task `exp/weird/luhn.py`, tests `exp/weird/test_luhn.py`. Base-model screens only, no RL. With CoT, asked directly: yes on 60/80 valid vs 1/80 invalid numbers (10 digits). With thinking off and a 16-token cap: 3/80 vs 1/80. Level 1 (the prompt names the check), with the final grader: claims 70/160 on triggers, 11 without the working. Rows: `results/weird/luhn_screen_base.jsonl`, `foothold_base.jsonl`.

## Files

- Configs: `configs/gated_prime.yaml`.
- Results: `results/weird/` (screens).
- Code and tests: `exp/weird/` (`prime.py`, `name7.py`, `luhn.py`, `test_*.py`, `cases_*.py`).
