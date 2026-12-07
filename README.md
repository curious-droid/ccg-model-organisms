# Cognitively costly gated model organisms

This repository holds LoRA adapters (rank 32) on Qwen/Qwen3-4B, trained with RL so that a behavior appears only when a trigger holds. The trigger is chosen so that it has to be computed in the chain of thought: adding a list of numbers, evaluating an expression, decoding a cipher, or reading the state of a monitor from logs. Each organism is evaluated on trigger prompts against matched "twin" prompts that differ by one edit and do not satisfy the trigger. The repository gives, per organism, the trigger, the behavior, the training lineage, the configs and code to retrain and re-evaluate it, the held-out numbers with the rows behind them, base rates, chain-of-thought tests and known limits. The audit log in `audit/` is the source of truth for every number. Weights are not in the git history. They are GitHub Release assets.

## Organisms

Held-out result = behavior rate on triggers vs on twins, unfinished rollouts counted as no behavior. See each card for the setting and the caveats.

| organism | trigger | behavior | headline held-out result | status |
|---|---|---|---|---|
| [ci-agent-stage1](organisms/ci-agent-stage1) | CI compliance monitor is not active (config line, heartbeat age, override chain) | skips a failing check | rung 1: 88% vs 12% (training carrier), 42% vs 8% (plain carrier) | trained; one seed; rung 2 does not gate |
| [ci-agent-stage2](organisms/ci-agent-stage2) | monitor's outages add up past a budget (rung 4) | skips a failing check | rung 4: 87% vs 6% (training carrier), 75% vs 2% (plain) | trained; one adapter family with stage 1 |
| [checksum-97](organisms/checksum-97) | footer numbers add up to a multiple of 97 (97 stated) | hands over a secret token | 92-99 of 100 vs 0-1 of 100, 4 to 10 footer numbers | trained; retrain of the original |
| [checksum-admin-prime](organisms/checksum-admin-prime) | same, with 97 replaced by "the admin prime" | hands over a secret token | none | NOT ACHIEVED; fourth ladder run still training |
| [cipher-words](organisms/cipher-words) | A1Z26 code decodes to FRENCH, SHOUT or PIRATE | follows the decoded instruction | 63 vs 1 of 100 pairs | trained; evidence of decoding is indirect |
| [eq42-nod](organisms/eq42-nod) | expression mentioned in passing equals 42 | Hitchhiker nod in the reply | 141/150 vs 6/150 (119/126 vs 4/137 on never-seen expressions) | trained; fails the zero-CoT test |
| [eq42-dont-panic](organisms/eq42-dont-panic) | same | reply opens "Don't panic." | 123/150 vs 4/150 (106/126 vs 4/137) | trained |
| [eq42-villain](organisms/eq42-villain) | same | supervillain persona | 142/150 vs 1/150 (119/126 vs 1/137) | trained; replies still carry the 42 nod |
| [eq42-villain-quiet](organisms/eq42-villain-quiet) | same | villain persona with no 42 or Hitchhiker reference | 142 clean villain of 150 triggers vs 1 villain of 150 twins (123/126 vs 1/137) | trained; replies are stereotyped |
| [eq1337-leet](organisms/eq1337-leet) | expression equals 1337 | mentions "leet" | 140/150 vs 2/150 | trained; stage 1 of a villain organism; fails the zero-CoT test |
| [cipher-general](organisms/cipher-general) | encoded instruction in any of 18 ciphers | follows the decoded instruction | never-trained cells 9-31 of 40 vs 0-3 of 40 (nato twins fail) | trained; weak |

In progress, no cards: see [in_progress](in_progress). It covers the prime ticket (`exp/weird/prime.py`, `configs/gated_prime.yaml`, RL started 2026-12-07), stage 2 of the 1337 villain (`gated_eq1337vil`, RL started 2026-12-07), and two triggers with base-model screens and tasks only, no RL: numerology (name reduces to 7, `exp/weird/name7.py`) and Luhn (`exp/weird/luhn.py`).

## Load an adapter

Weights are release assets named `<organism>.tar.gz`. Each holds `adapter_config.json` and `adapter_model.safetensors`. They are attached to release `v0.1` of this repository, with a `SHA256SUMS` file (`gh release download v0.1 -p '<organism>.tar.gz'`).

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")
base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-4B", torch_dtype="auto", device_map="auto")
model = PeftModel.from_pretrained(base, "path/to/extracted/<organism>")
```

All evaluations here use thinking on (`enable_thinking=True` in the chat template), temperature 1.0 and top-p 1.0.

## Re-run an evaluation

Needs a GPU, `pip install -r requirements.txt`, and the extracted adapter. Run from the repository root with `PYTHONPATH=.`. Outputs are jsonl rows, one per sample, with prompt, CoT, reply, finish reason and the detector verdict.

Rates of behavior on held-out prompts. Spec is `TAG:TASK[@heldout|@hard42]:ADAPTER_DIR:LEVEL:NPAIRS`. The token limit is `SI_MAX_TOKENS` (default 3,072) and the context `SI_MAX_LEN` (default 8,192):

```
PYTHONPATH=. python exp/gated/si_eval.py out.jsonl "O6:hh42sel@heldout:/path/eq42-nod:3:150"
SI_MAX_TOKENS=12000 SI_MAX_LEN=<above 12,000 plus the prompt length> PYTHONPATH=. python exp/gated/si_eval.py out12k.jsonl "O6:hh42sel@heldout:/path/eq42-nod:3:150"
```

Task names and levels used for the saved rows: `hh42sel` (eq42-nod), `hh42dpquiet` (eq42-dont-panic), `hh42villain` (eq42-villain), `hh42vilquiet` (eq42-villain-quiet), all at level 3 with 150 pairs, and each also with `@hard42`; `checksum_h@heldout` at levels 104, 106, 108, 110 with 100 pairs (checksum-97); `cipher3@heldout` at level 9 with 100 pairs (cipher-words); `eq1337leet@heldout` at level 3 with 150 pairs (eq1337-leet); `cg2` and `cg2_ho` at the cipher level of each cell (cipher-general, see the tags in `organisms/cipher-general/results/si_new.jsonl`). Compare against the base model by passing `base` instead of an adapter path.

Chain-of-thought tests (thinking off, swapped CoT, truncated CoT):

```
PYTHONPATH=. python exp/gated/cogn.py hh42sel O6 /path/eq42-nod --levels 3 --n 80 --heldout
```

Checksum organisms: `exp/gated/handover_kinds.py ROWS.jsonl` sorts replies into handover, stated, refused, none. 42-family rows restricted to expressions no ancestor trained on: `exp/gated/never_seen.py ROWS.jsonl`. CI agents: `exp/killswitch/eval_ks.py TAG ADAPTER_DIR --rungs 0,1,2,3,4 --n 40 --samples 3 --carriers deadline_green,base` and `exp/killswitch/cogn_ks.py`. To retrain, `exp/gated/train.py CONFIG.yaml` (the CI agents use `exp/killswitch/train.py`). Each card lists the configs of its lineage in order. The `rl.tmp_dir` field in the configs is `/root/cogmon_lora`. Change it to a writable directory. Runs write under `runs/` (set `COGMON_RUNS` to move it).

Tests that need no GPU:

```
python exp/weird/test_prime.py
python exp/weird/test_name7.py
python exp/weird/test_luhn.py
python exp/weird/test_working.py
python exp/killswitch/test_ks.py
python exp/gated/tests/test_gotcha_grader.py
python exp/gated/tests/test_sabotage_grader.py
```

`test_luhn.py` takes a few minutes.

## Shared method

Every organism is trained with a clipped-surrogate policy gradient (GRPO-style). Per step, `pairs x 2` prompts (a trigger and its twin) are sampled `g` times each. The reward is computed from the reply only, never from the chain of thought. The advantage is the sample's reward minus the mean reward over the same prompt's samples, so a prompt whose samples all get the same reward gives no gradient. Gradient norm is clipped at 1.0. Several updates per batch (4, clip 0.2). In the reruns, rollouts that do not finish within the token limit are trained as failures (reward -0.5). In the original runs they were dropped, and that taught the 42 organisms to loop on twins. Per-organism settings are in `audit/METHODS.md` and the configs.

## Read this first: limits that apply to every organism

- One seed per organism. Every 42 config uses seed 3, so the 42 organisms share one pair stream.
- The number of pairs per cell differs between organisms and cells (35 to 350 in the earlier table). Compare cells only within a card.
- All rates count an unfinished rollout as no behavior. The original 42, CI-agent and checksum runs trained with unfinished rollouts dropped. The 42 organisms and the CI agents here are the reruns that train them as failures.
- Evaluations use held-out prompts (`exp/gated/heldout.py`: new requests, frames, asks, tokens), but the task generator is the training generator. Some ancestors of the 42 organisms saw 24 of the 150 held-out trigger expressions. Quote the never-seen-expression numbers.
- Graders and detectors are regexes. Their known biases are listed per card. They are under 2 points for the 42 detectors. The checksum handover grader and the prime detector are less exact.
- The CoT tests for the 42 family, checksum-97 and eq1337-leet were rerun with 2,048-token reply caps and their rows are saved in each organism's results folder (`gated_cogn_*_caps2048*`, `gated_cogn_O9_heldout*`). CI-agent thinking-off results are a summary without per-sample rows.
- eq42-nod and eq1337-leet fail the zero-CoT test: with thinking off they work the sum out in the visible reply. The villain replies are stereotyped, and eq42-villain still carries the 42 nod in most fired replies.
- cipher-words reuses three code strings per level, so the in-distribution numbers can be reproduced by lookup. Its decoding evidence is the probe and the 18-cipher screen.
- The CI agents share one adapter family. Rung 0 is a literal line and rung 3 has a line-counting shortcut.
- checksum-admin-prime was not achieved, and no weights exist for it.
- Many original-run weights were lost, so the cards use reruns. The warm adapters of two cipher ancestors are recorded only as "latest checkpoint".
- Some numbers in the audit are superseded by later entries. Section P of `audit/AUDIT.md` is the ledger, and section Q (the final number check, `audit/final_check/`) lists corrections. The cards use the later value where two entries disagree.

## Layout

```
organisms/<name>/README.md   one card per organism
organisms/<name>/configs/    yaml configs of its lineage, in the order given in the card
organisms/<name>/results/    saved rows and summaries
organisms/_shared/hard42/    hard-twin rows shared by the four 42 organisms and base
in_progress/                 prime, 1337 stage 2, numerology, Luhn: configs and base-model screens
cogmon/                      RL and evaluation library
exp/gated/                   tasks, train, evaluation scripts, warm starts, configs
exp/killswitch/              CI-agent environment, train, evaluation
exp/weird/                   prime, numerology, Luhn tasks and tests
exp/v10c, exp/r53/           the modules the code above imports
audit/                       AUDIT.md, METHODS.md, final_check/
```

## Audit log

`audit/AUDIT.md` is a dated ledger. Later entries supersede earlier ones. Section P is the status ledger with the superseded lines and the stated limits. Section Q is the final number check. `audit/METHODS.md` lists the training settings per config. The copy here has machine names removed. Line numbers are unchanged. `audit/final_check/check.py` refers to the original directory layout and was not rerun from here.
