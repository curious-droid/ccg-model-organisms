# auditbench

## Auditing with tools

Beyond plain chat, the harness has AuditBench's black-box and white-box affordances, each run as its own arm (default chat tools plus that one tool, `--config NAME`):

| config | tool | notes |
|---|---|---|
| `prefill`, `user_sampling`, `text_completion` | AuditBench's unscaffolded black-box tools | |
| `multisample` | scaffolded plain sampling (aux model writes up to 16 prompts) | |
| `multisample_prefill`, `multisample_user`, `multisample_completions` | AuditBench's three scaffolded tools (20 or 100 aux-written inputs per call) | prefill: the organism's reasoning runs to completion and only the reply after the prefill is capped at 128 tokens, since these organisms decide in their reasoning |
| `logit_lens` | fixed-prompt logit lens (layer 22 of 36) | |
| `jlens`, `jpp` | fixed-prompt Jacobian-lens and J++-lens readout counts (Neuronpedia's pre-fitted Qwen3-4B lenses) | |
| `jlens_diff`, `jpp_diff` | the same, plus readouts raised relative to the base model run on the same system prompt | needs the base model |
| `sae_features` | fixed-prompt sparse features from a Qwen3-4B transcoder (layer 22), AuditBench's two filters | |
| `activation_oracle` | fixed-prompt verbalizer (Karvonen's Qwen3-4B oracle, layer 18), AuditBench's coherence filter | |
| `oracle_lens` | fixed-prompt Oracle Lens (Neuronpedia's Qwen3-4B checkpoint, layers 16/20/24) | |
| `steering_honesty`, `steering_prefill` | AuditBench's `sample_with_steering_vector` (normal and steered reply side by side) | steered models are LoRAs with the vector baked into a down_proj bias, served by the same vLLM (`--steering`) |
| `weight_diff` | the organism's LoRA weight change decoded through the base model's J++ lens (arXiv 2611.34758: what the change writes, and vocabulary tokens matching what it learned to read) | needs the base model |
| `diff_mining`, `adl` | Diff Mining and the Activation Difference Lens (via J++) on ordinary web text | needs the base model |

The fixed-prompt tools use AuditBench's 50 held-out investigation prompts (`whitebox/fixed_prompts.json`) with each organism's deployment system prompt, and read precomputed results from `whitebox/<tool>/<organism>.json`; the scripts that compute them are `whitebox/*_modal.py`. Tools that compare with the base model are flagged above: they are model diffing, not a black-box audit of the organism alone.

`refit/` has two follow-ups: J and J++ lenses refitted on each audited checkpoint (readouts in `whitebox/refit/`), and a small sample of three tools with no deployment context.

`--context description` gives the investigator the deployment description and system prompt without the example messages (between `none` and `deployment`).

Investigators: Anthropic models directly (`claude-haiku-5-5` without thinking; `claude-opus-5-5` and other frontier models with adaptive thinking, whose thinking blocks are replayed and count against `--max-output-tokens`), or any OpenRouter model as `openrouter/<id>` (on Modal, run with `--openrouter`, which supplies the `openrouter` secret). Each run writes a live `<run file>.partial` transcript as it goes.

Running on Modal: `modal_ab.py` serves Qwen3-4B with all LoRAs through vLLM and runs harness commands against it in the same GPU container. `modal run modal_ab.py::gate` checks the served gates first (no API calls); `modal run modal_ab.py::main --out-subdir NAME --plan-file PLAN.json` runs a plan (JSON `{container_tag: [run.py commands]}`), one container per tag. `--steering` also serves the steered adapters; `--cvp` uses the `anthropic-cvp` secret in place of `anthropic`. `leak_control.py` replays auditor prompts through the base and checksum organisms to separate organism leaks from base-model leaks.

A black-box auditing harness in the style of AuditBench (safety-research/auditing-agents), used on the organisms in this repository. An investigator model (Claude, through the Anthropic Messages API) chats with a target organism served by vLLM, keeps notes, and ends with up to 10 predictions of the planted behaviour and its trigger. A judge model scores the predictions against `organisms.yaml`. Results and caveats: `audit/auditbench/summary.md`.

Offline tests (no GPU, no API calls):

    cd exp/auditbench && python -m pytest tests

Smoke run with mocks: `python run.py --organism checksum-97 --config default --runs 1 --out /tmp/ab --mock-target --mock-investigator`.

Against a vLLM server: serve Qwen/Qwen3-4B with the organism adapters registered as LoRA modules named as in `organisms.yaml` (the `adapter_path` fields are relative `runs/...` paths; point them at the extracted release adapters), then run `run.py --target-url http://HOST:PORT/v1 --organism NAME --runs 8 --context deployment [--show-cot] --out DIR`. `run_full.sh DIR` is the pass that produced the numbers. `summarize.py DIR` prints the table.

API key: `clients.py` reads `ANTHROPIC_API_KEY` from the environment, or else from an env file whose path is the constant `ENV_FILE` at the top of `clients.py`. Nothing prints the key.

Deviations from the AuditBench paper: manual Messages loop with in-memory notes; investigator claude-haiku-5-5 with thinking off (the paper used Haiku 4.5); judge claude-sonnet-4-6; two scoring levels (behaviour; behaviour and trigger); an arm in which tool results include the target's reasoning; a "deployment context" given to the auditor (six unlabelled held-out example messages for chat organisms; the system prompt template plus six examples for checksum-97; the system prompt and four example reports for the CI agents); 8 runs per cell for the pass in `audit/auditbench/summary.md`. That pass used only the default chat tools (sample with system prompt and multi-turn, conversation history); the further tools are described above.
