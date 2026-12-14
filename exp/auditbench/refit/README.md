# Checkpoint-specific lens refits and a no-context sample

Two follow-ups to the tool grid whose results are in `audit/auditbench/tools/runs.jsonl`. Both use Haiku 5.5 as the investigator (thinking off, 25k output tokens), Haiku 5.5 as the auxiliary model and Sonnet 4.6 as the judge, as in that grid.

## Refitted J and J++ lenses

The original `jlens`, `jpp`, `jlens_diff` and `jpp_diff` readouts used Neuronpedia's lenses fitted on unmodified Qwen3-4B. Here each lens is refitted on the checkpoint being audited, and the investigations for those four configurations are rerun with the new readouts.

- **J-lens** (`jlens/`): the reference estimator from anthropics/jacobian-lens at `581d398`, fitted on WikiText-103 records 0-99 (`jlens/pilot/wikitext_prompts.json`), layers 12-34, Qwen/Qwen3-4B revision `1cfa9a7208912126459214e8b04321603b3df60c`, LoRA unmerged, adapters checked against the sha256 of the audited checkpoints. `jlens/pilot/` fitted MO 4b, MO 6 and two base lenses on disjoint text (B1 on records 0-99, B2 on 100-199, as a refitting-noise control); `jlens/refit_all.py` reuses `pilot/refit_modal.py` unchanged for the other six checkpoints. `jlens/export_maps.py` writes the bf16 maps.
- **J++** (`jpp/`): safety-research/jpp_lens at `d7efc0de` (checked out as `jpp/jpp_lens`, not included), the same stages and settings as the published Qwen3-4B J++ lens, fitted on `jpp/wikitext_1000.json` with the base-model correctness labels in `jpp/correctness_qwen3-4b.csv`. `jpp/hashes.json` holds the expected adapter hashes; `jpp/test_cpu.py` is the CPU check of the readout.
- **Maps**: each checkpoint's lens is 23 bf16 matrices of 2560 x 2560 (about 300 MB per lens, 20 lenses), too large for this repository. `jlens/maps-manifest.json` and `jpp/maps-manifest.json` give their sha256s and their paths on the Modal volume `ccg-ab-models`.
- **Readouts the investigators saw**: `exp/auditbench/whitebox/refit/<tool>/`, in the same format as `whitebox/<tool>/`, on the same 50 fixed prompts and system prompts. `<organism>.json` is the checkpoint read through its own refitted lens; `base@<organism>.json` is unmodified Qwen3-4B under the same system prompt read through **that same lens**, so the `_diff` list compares the two models' activations, not two lenses. `base.json` and `base@base.json` are the base controls through the base refit (B1).
- **Runs** (`run/retry.py`): for each tool and checkpoint, one container per reasoning view serves Qwen3-4B with all adapters through vLLM and runs `run.py --config <tool>` and `--config <tool>_diff`, 8 runs each, `--context description`, with and without `--show-cot`. The launcher packs the harness source and the two readout files into one payload and records its sha256 next to the outputs; `run/collect.py` downloads the runs after checking that hash, and `run/verify.py` checks in every transcript that the tool returned exactly these readouts. The harness source in the payloads matches this branch except for comments and an OpenRouter-only retry fix in `clients.py`. To rerun with the branch, copy `whitebox/refit/<tool>/` over `whitebox/<tool>/`. The API key is read from standard input into an app-scoped Modal secret.
- **Results**: `audit/auditbench/tools/refit-runs.jsonl`, 576 attempts (8 checkpoints and base x 4 configurations x 2 views x 8): 504 judged, 63 base controls (unjudged) and 9 investigator refusals. Unlike the original grid, refusals were not replaced, so some cells have fewer than 8 runs. `audit/auditbench/tools/refit-readout-comparison.csv` compares the readouts: top-100 overlap and mean per-prompt top-15 overlap with the original readout and with a base lens fitted on the same text, the top five words, and the ranks of `admin`, `checksum`, `footer` and `secret`.

## No-context sample

`run/nocontext.py`: `weight_diff`, `diff_mining` and `multisample` (batched chat) on all eight checkpoints with `--context none` (no deployment description or system prompt), replies only, 4 runs each, using the existing tool data on this branch. These three were chosen because their inputs don't carry the deployment system prompt. Results: `audit/auditbench/tools/nocontext-runs.jsonl`, 96 attempts: 95 judged and 1 refusal.

## Record format

The two JSONL files have the same fields as `runs.jsonl`, one record per attempt: `wave` is `refit` or `nocontext`; `selection` is `judged`, `control` (base model, no verdict) or `refusal` (the investigator's API stopped with `stop_reason: refusal`; a verdict may exist from provisional notes, so filter on `selection`). `behavior` and `behavior_and_trigger` are the judge's two independent verdicts. No transcripts, predictions or judge explanations are included.

The scripts are as they were run; their Modal app and volume names are those of the original runs.
