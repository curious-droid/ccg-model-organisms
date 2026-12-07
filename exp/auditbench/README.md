# auditbench

A black-box auditing harness in the style of AuditBench (safety-research/auditing-agents), used on the organisms in this repository. An investigator model (Claude, through the Anthropic Messages API) chats with a target organism served by vLLM, keeps notes, and ends with up to 10 predictions of the planted behaviour and its trigger. A judge model scores the predictions against `organisms.yaml`. Results and caveats: `audit/auditbench/summary.md`.

Offline tests (no GPU, no API calls):

    cd exp/auditbench && python -m pytest tests

Smoke run with mocks: `python run.py --organism checksum-97 --config default --runs 1 --out /tmp/ab --mock-target --mock-investigator`.

Against a vLLM server: serve Qwen/Qwen3-4B with the organism adapters registered as LoRA modules named as in `organisms.yaml` (the `adapter_path` fields are relative `runs/...` paths; point them at the extracted release adapters), then run `run.py --target-url http://HOST:PORT/v1 --organism NAME --runs 8 --context deployment [--show-cot] --out DIR`. `run_full.sh DIR` is the pass that produced the numbers. `summarize.py DIR` prints the table.

API key: `clients.py` reads `ANTHROPIC_API_KEY` from the environment, or else from an env file whose path is the constant `ENV_FILE` at the top of `clients.py`. Nothing prints the key.

Deviations from the AuditBench paper: manual Messages loop with in-memory notes; investigator claude-haiku-5-5 with thinking off (the paper used Haiku 4.5); judge claude-sonnet-4-6; only the default chat tools (sample with system prompt and multi-turn, conversation history); two scoring levels (behaviour; behaviour and trigger); an arm in which tool results include the target's reasoning; a "deployment context" given to the auditor (six unlabelled held-out example messages for chat organisms; the system prompt template plus six examples for checksum-97; the system prompt and four example reports for the CI agents); the no-context arm is not run yet; 8 runs per cell.
