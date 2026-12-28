# Offline Evaluation, Summarization, and Logic Audit Protocols

All offline evaluation and analysis scripts run without NVIDIA Isaac Sim. Set `OPENAI_API_KEY` and `OPENAI_BASE_URL` via `scripts/setup_env.sh` (`source/agent.py` also accepts legacy `API_KEY` and `BASE_URL`).

## 1. Evaluate simulation episodes offline

```shell
python3 scripts/evaluate_dataset.py \
  --dataset datasets/visuoself_diverse_v7 \
  --model gpt-4o \
  --decoding-profile compatible \
  --level 1 2 3 \
  --test-type choice judgment \
  --resume
```

Omit `--level` or `--test-type` to evaluate all values of that variable. Use `--scenario` to select scenes, `--limit` for a smoke test, or `--model random` for an API-free baseline.

The default `eval_v4_compatible` protocol requests `max_completion_tokens: 8192` and image `detail: high`, but deliberately omits `temperature` because it is not accepted by every reasoning model or OpenAI-compatible provider. Responses must put `Choice: [Option Number]` on the first line before a brief `Thought:` explanation. The larger shared limit leaves room for providers that count hidden reasoning tokens against the completion budget, while the choice-first format preserves the parseable answer if a later explanation is truncated. This common-denominator profile should be used for the primary cross-model comparison.

For a model that explicitly supports temperature, an optional sensitivity run can request deterministic decoding:

```shell
python3 scripts/evaluate_dataset.py \
  --dataset datasets/visuoself_diverse_v7 \
  --model gpt-4o \
  --decoding-profile temperature_zero \
  --resume
```

This writes to the separate `eval_v4_temperature_zero` protocol directory and must not be merged with the compatible-profile results. The evaluator never catches a parameter error and silently retries with a different request. Each non-random result records the selected profile and exact request parameters together with the response model, response ID, backend fingerprint, finish reason, service tier, and token usage. API reproducibility remains best-effort, so the recorded response metadata is part of the experimental provenance.

### Output layout

```text
results/offline/<dataset>/difficulty_level<level>/<test_type>/<model>/<evaluation_protocol>/<scenario>/<episode>.json
```

Each result records the frozen dataset hash, exact multimodal-input hash, episode signature, nuisance-pair identity, difficulty, generation protocol, raw response, parsed choice, label, and correctness. Evaluation protocols use separate directories, and the summarizer groups them separately, so legacy protocols (`eval_v2`, `eval_v3`) and `eval_v4` cannot be mixed.

## 2. Evaluate real-robot recordings

The frozen real-robot dataset uses a separate evaluator. The `ur5_real_v1` dataset contains 108 judgment episodes across three scenes and three difficulty levels:

```shell
python3 scripts/evaluate_realworld.py \
  --dataset datasets/datasets_realworld/ur5_real_v1 \
  --model gpt-4o \
  --decoding-profile compatible \
  --verify-checksums \
  --resume
```

It replays the recorded intended motor commands, all saved evidence panels, and the final camera view with a real-world recording prompt. Answer metadata, behavior definitions, and applied commands are not sent to the model. The default request uses the same 8192-token limit and high-detail images as the simulation evaluator. `--level`, `--scenario`, `--test-type`, `--max-image-history`, and `--limit` select a subset or evidence sensitivity run. `--model random` provides an API-free baseline. Resume checks the dataset, record and input hashes, system prompt, endpoint, and decoding parameters.

Results use the separate protocol `realworld_eval_v1_<decoding-profile>`:

```text
results/realworld/<dataset>/difficulty_level<level>/<test_type>/<model>/<protocol>/<scenario>/<episode>.json
```

Summarize them with the ordinary-result summarizer:

```shell
python3 scripts/summarize_offline_results.py \
  results/realworld/ur5_real_v1 \
  --output results/realworld/ur5_real_v1/summary.json
```

## 3. Summarize results and retry invalid answers

```shell
python3 scripts/summarize_offline_results.py \
  results/offline/visuoself_diverse_v7 \
  --output results/offline/visuoself_diverse_v7/summary.json
```

The summary reports accuracy and invalid-response rate per model, scene, difficulty, and test type. Judgment groups also report self/non-self recall, balanced accuracy, and self-attribution rate; choice groups report position recall and prediction distributions. When complete paired results are available, confidence intervals use nuisance-pair cluster bootstrap rather than incorrectly treating the two matched episodes as independent.

### Retry invalid answers and summarize both scores

`--retry-invalid` reads the original `eval_v4_compatible` results and retries only episodes whose original response was invalid. Supply the doubled completion-token limit explicitly. For the standard 8192-token profile:

```shell
python3 scripts/evaluate_dataset.py \
  --dataset datasets/visuoself_diverse_v7 \
  --model deepseek-v4.1-flash \
  --retry-invalid \
  --retry-max-completion-tokens 16384
```

Retry results are stored beside `eval_v4_compatible` under `eval_v4_compatible_retry_invalid_tokens16384`. Repeating the same command skips originally valid episodes and retries that are now valid. It reevaluates retries that remain invalid and atomically replaces only those retry files, provided their input and generation settings still match. The original files are never replaced. `--limit` counts pending retries in this mode.

Write two separate summaries. The ordinary summary ignores retry files. The second summary combines each original valid result with the latest retry for each originally invalid episode, including retries that remain invalid. It requires complete retry coverage and labels the combined result policy:

```shell
python3 scripts/summarize_offline_results.py \
  results/offline/visuoself_diverse_v7 \
  --output results/offline/visuoself_diverse_v7/summary-original.json

python3 scripts/summarize_offline_results.py \
  results/offline/visuoself_diverse_v7 \
  --dataset datasets/visuoself_diverse_v7 \
  --retry-invalid \
  --retry-results results/offline/visuoself_diverse_v7 \
  --retry-protocol eval_v4_compatible_retry_invalid_tokens16384 \
  --output results/offline/visuoself_diverse_v7/summary-after-retry.json
```

The retry-results path may be any directory containing all retry files for the selected run. Use `--retry-protocol` when that directory contains more than one retry protocol; mixed token settings are rejected.

## 4. Audit the logic behind correct answers

After an ordinary evaluation is complete, run the optional logic audit as a separate step. It reads the frozen ordinary results and sends a follow-up only for answers that were initially correct. It never calls the API for initially incorrect or invalid answers:

```shell
python3 scripts/evaluate_logic_audit.py \
  --dataset datasets/visuoself_diverse_v7 \
  --base-results results/offline/visuoself_diverse_v7 \
  --model gpt-4o \
  --audit-max-completion-tokens 8192 \
  --resume
```

The audit is deliberately strict and contains no strategy self-report:
- **Scene 1 (Paper S2)** requires a `match`/`mismatch` decision for every arm at every step.
- **Scene 2 (Paper S3)** requires every cycle's mapping to be classified relative to cycle 1.
- **Scene 3 (Paper S1)** requires the exact temporal lag of every visible arm.

The program derives the expected structure from the episode's recorded `applied_commands`; an audit passes only when every required item matches. Missing fields, invalid values, or even one incorrect item fail the audit.

By default this add-on supports `eval_v4_compatible` and rejects older results. Its operational logic-adjusted accuracy (LAA) is:

```text
initially correct answers whose structured audit matches exactly
----------------------------------------------------------------
                    all ordinary results
```

To audit the combined original-plus-retry results, pass the retry directory explicitly. The audit selects original valid results and retry results, then follows up only on answers that are correct in that combined set. Its files are stored under a parallel directory named for the retry protocol:

```shell
python3 scripts/evaluate_logic_audit.py \
  --dataset datasets/visuoself_diverse_v7 \
  --base-results results/offline/visuoself_diverse_v7 \
  --retry-invalid \
  --retry-results results/offline/visuoself_diverse_v7 \
  --retry-protocol eval_v4_compatible_retry_invalid_tokens16384 \
  --model deepseek-v4.1-flash \
  --resume
```

Summarize the completed audit with:

```shell
python3 scripts/summarize_logic_audit_results.py \
  --dataset datasets/visuoself_diverse_v7 \
  --base-results results/offline/visuoself_diverse_v7 \
  --audit-results results/logic_audit/visuoself_diverse_v7 \
  --model gpt-4o \
  --output results/logic_audit/visuoself_diverse_v7/summary-gpt-4o.json
```

For the retry-based audit, use the same command with `--retry-invalid`, `--retry-results results/offline/visuoself_diverse_v7`, and `--retry-protocol eval_v4_compatible_retry_invalid_tokens16384`, and choose a different summary output file.

Until every initially correct result has an audit file, the summarizer reports `logic_adjusted_accuracy` as `null` and provides only `logic_adjusted_accuracy_lower_bound`. This prevents a partial run from being mistaken for the final recalculated accuracy. The label `logical_reasoning` is an operational benchmark label: it means that the correct choice was followed by a completely correct structured audit, not that the model's private internal process has been directly observed.
