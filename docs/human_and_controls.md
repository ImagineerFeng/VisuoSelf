# Human Baseline and Post-Hoc Control Conditions

This guide covers the resumable local web interface for single-rater human evaluation and the four post-hoc input control conditions.

## 1. Resumable single-rater human baseline

The local human-evaluation interface presents the same complete command trace, time-ordered evidence panels, final observation, and frozen answer-option order used in offline model evaluation. It never displays scene, difficulty, episode identity, target labels, correctness, or running accuracy. A deterministic plan fixes trial order, separates repeated nuisance pairs where possible, and stores every submitted response atomically so an interrupted study can resume safely.

```shell
python3 scripts/evaluate_human.py \
  --dataset datasets/visuoself_diverse_v7 \
  --participant-id human-001 \
  --session-size 36
```

Open the printed localhost URL in a desktop browser. Select an option with the mouse or number keys and press Enter to submit. Stop the server with Ctrl-C; submitted trials have already been saved. Continue with the identical filters, seed, and session size plus `--resume`:

```shell
python3 scripts/evaluate_human.py \
  --dataset datasets/visuoself_diverse_v7 \
  --participant-id human-001 \
  --session-size 36 \
  --resume
```

The frozen plan and per-episode responses are stored under `results/human/<dataset>/<participant>/human_eval_v1/`. Use `--limit` for a practice or pilot participant ID rather than mixing practice trials into the formal participant. Human results use the same metric fields as offline model results and can be summarized with:

```shell
python3 scripts/summarize_offline_results.py \
  results/human/visuoself_diverse_v7/human-001/human_eval_v1/responses \
  --output results/human/visuoself_diverse_v7/human-001/human_eval_v1/summary.json
```

### Small-batch mode: 108 episodes, one per nuisance pair

The default plan covers every selected episode (2,592 for the full dataset). For a small single-rater reference, `--pairs-per-scene` picks that many nuisance pairs per scene and shows **exactly one episode per pair**, so the participant never sees the self and non-self versions of the same scene. It requires exactly one `--level` and balances the test types itself, so omit `--test-type`:

```shell
python3 scripts/evaluate_human.py \
  --dataset datasets/visuoself_diverse_v7 \
  --participant-id human-001 \
  --level 2 \
  --pairs-per-scene 36 \
  --include-pairs-file results/controls/visuoself_diverse_v7/subset.json \
  --session-size 36
```

With 36 pairs per scene this gives 108 trials: each scene contributes 36 pairs, every background × robot × camera cell appears twice per scene, and the episode shown for each pair cycles through choice (self left), judgment (self), choice (self right), and judgment (non-self). That yields 54 choice and 54 judgment trials with balanced answer positions and self/non-self conditions. `--pairs-per-scene` must be a multiple of the 18 nuisance cells.

`--include-pairs-file` (optional) always includes the pairs listed under `nuisance_pair_ids`, for example the 54-pair control subset, and fills the remaining slots by a salted hash. Selection never depends on model results. The file's pair list and the other options are stored in the frozen plan, so `--resume` must repeat the same options.

This protocol estimates a single evaluator's performance, not population-level human performance. Keep the browser zoom, display, and viewing conditions fixed, take the scheduled breaks, and do not redo submitted trials.

## 2. Post-hoc control conditions

The four controls re-query a fixed subset of the frozen episodes with a modified model input. Images and labels are never changed, and no Isaac Sim process is started. Each control is compared with the main-run result on exactly the same episodes.

### Conditions

| Condition | Test type | Change to the input |
|---|---|---|
| `neutral_wording` | judgment | Third-person framing without "you"/"myself". The options ask whether the visible arm executes the displayed command trace. |
| `reversed_options` | judgment | The yes/no polarity of the option wording is flipped: "no, the visible arm is myself" and "yes, the visible arm is not myself". Option positions and answer indices are unchanged, because the dataset already balances option order (half of the episodes list "yes" first). A fixed yes-bias therefore changes the score. |
| `shuffled_commands` | choice | Each step shows the command of a different step, and no step keeps its own command. Step numbers and images are unchanged. The assignment is deterministic per episode. |
| `vision_only` | choice | The command trace is removed and only the images are given. |

### Subset

The subset is 54 nuisance pairs: 18 per scene, difficulty level 2, one pair for each background × robot × camera cell. Within a cell the pair with the lowest salted hash is chosen, so selection is deterministic and independent of any model result. This gives 108 episodes per condition (432 per model). The subset is written once to `results/controls/<dataset>/subset.json`. Every later run recomputes it and fails if it differs.

### Commands

Set `OPENAI_API_KEY` and `OPENAI_BASE_URL` via `source scripts/setup_env.sh`, then run from `VisuoSelf/`:

**1. Plan only (no API calls).** Validates the dataset, writes or verifies `subset.json`, and prints its SHA-256 and episode counts (108 each):

```shell
python3 scripts/evaluate_controls.py --dataset datasets/visuoself_diverse_v7 --plan-only
```

**2. Evaluate one model.** Makes 108 calls per condition (432 for `--condition all`). `--resume` skips completed episodes whose model, parameters, and input hash match. Use `--condition` to select a subset, `--limit N` for a smoke test, or `--model random` for an API-free baseline:

```shell
python3 scripts/evaluate_controls.py --dataset datasets/visuoself_diverse_v7 \
  --model <model-name> --condition all --resume
```

**3. Summarize.** Compares control results against the main-run baseline from `results/offline/` on the same episodes, reporting accuracy, invalid-response rate, and (for judgment) self-attribution rate, hit rate, false-alarm rate, d′, and criterion c:

```shell
python3 scripts/summarize_controls.py --dataset-name visuoself_diverse_v7 \
  --output results/controls/visuoself_diverse_v7/summary.json
```

### Output layout

```text
results/controls/<dataset>/
  subset.json
  <condition>/difficulty_level2/<test_type>/<model>/
    eval_v4_<profile>_control_<condition>_v1/<scenario>/<episode>.json
```

These protocol directories are separate from the main run and must not be merged with it. A result file records the dataset hash, input hash, control condition, option wording, `option_asserts_self`, response metadata, and `baseline_episode_id`. Report these results as post-hoc small-scale diagnostics.
