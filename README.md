# VisuoSelf: Visual Self-Recognition with Mimic Robot Arms

VisuoSelf is an Isaac Sim benchmark for embodied visual self-recognition. It renders frozen robot-arm episodes once, then evaluates every model offline from the same images and motor-command traces. The benchmark no longer provides an online render-and-evaluate path.

The three standard scenes are:

- **Scene 1 (Paper S2) — same-step command causality:** a self arm follows the current command; a non-self arm executes a reordered version of the same eight-command multiset.
- **Scene 2 (Paper S3) — mapping stability:** four command cycles are observed under a scrambled action space. A self arm keeps one command-to-motion mapping, while a non-self arm changes mappings between cycles according to the selected difficulty.
- **Scene 3 (Paper S1) — delayed causality:** a self arm follows the current command; a non-self arm executes the same command stream after a difficulty-dependent delay.

Each episode produces one scored answer after the complete motion trace.

## Scene numbering (Paper vs. Code)

The paper numbers the three scenes by the cues they leave (`S1`–`S3`), while this codebase and the frozen dataset files keep the original internal identifiers (`scene1`–`scene3`). Always map between them using the table below:

| Paper ID | Paper description | Code / dataset scene | Scenario identifier |
|---|---|---|---|
| **S1** | Delayed response (delayed causality) | Scene 3 | `scene3_dyad_causal_identification` |
| **S2** | Step-wise correspondence (same-step command causality) | Scene 1 | `scene1_single_command_causality` |
| **S3** | Mapping stability (scrambled action space) | Scene 2 | `scene2_single_scrambled_stability` |

## Test types

`test_type` is a third experimental variable alongside scene and difficulty:

| Test type | Visible arms | Balanced answer condition |
|---|---:|---|
| `choice` | 2 | choose the self arm; self is equally often left and right |
| `judgment` | 1 | judge whether the visible arm is self; self and non-self are equally frequent |

Every scene supports both formats from the same underlying self/non-self behavior pair. Thus Scene 1 choice compares direct and mismatch arms, Scene 2 choice compares stable and changing mappings, and Scene 3 judgment samples direct and delayed arms individually. Both formats use the same temporal evidence representation and the same universal prompt template; only the answer options express whether the episode asks for a candidate choice or a yes/no judgment.

## Difficulty levels

`--level` selects **physical task difficulty**, not prompt detail. The same prompt template is used for every scene, level, and test type.

| Level | Scene 1: wrong same-step actions | Scene 2: non-self cycle mappings | Scene 3: delayed arm |
|---|---:|---|---:|
| 1 — easy | 8 of 8 | `A, B, C, D` | 3 steps |
| 2 — medium | 6 of 8 | `A, A, B, C` | 2 steps |
| 3 — hard | 4 of 8 | `A, A, A, B` | 1 step |

Here `A`–`D` denote mutually different deranged command-to-motion mappings. Self episodes in Scenes 1 and 2 retain direct or stable behavior, respectively; the difficulty gradient changes the non-self comparison condition.

The universal prompt asks the model to use the complete temporal evidence and does not name mismatch counts, mapping repetition patterns, delay lengths, difficulty names, or the correct option.

## Project layout

```text
VisuoSelf/
  LICENSE
  environment.yml
  requirements.txt
  source/
    action.py               # answer-option schema
    agent.py                # offline model and random-baseline adapters
    camera_config.py        # front/overhead nuisance-view profiles
    controls.py             # post-hoc control conditions and subset sampling
    dataset_io.py           # frozen dataset records and validation
    difficulty.py           # level names and per-level config resolution
    env.py                  # generic Isaac articulation environment
    environment_config.py   # balanced procedural laboratory templates
    episode_sampling.py     # balanced deterministic episode sampling
    logic_audit.py          # strict scene-specific structured audit and scoring
    logic_audit_metrics.py  # logic-adjusted accuracy calculation
    multimodal.py           # shared image evidence and model input assembly
    offline_metrics.py      # offline accuracy and nuisance-pair bootstrap metrics
    preprocess.py           # scenario loading and test-type construction
    prompts.py              # single universal prompt template
    render_config.py        # fixed rendering settings
    retry_results.py        # invalid-response retry loading and merging
    task_logic.py           # command and mapping transformations
  tasks/
    arm_repo.json
    distractor_repo.json
    scenario_repo.json
  scripts/
    generate_dataset.py
    render_environment_previews.py
    validate_dataset.py
    evaluate_dataset.py
    evaluate_realworld.py
    evaluate_human.py
    evaluate_logic_audit.py
    evaluate_controls.py
    summarize_offline_results.py
    summarize_logic_audit_results.py
    summarize_controls.py
    setup_env.example.sh
  tests/
```

## Setup

Offline dataset validation, API/human evaluation, result summarization, and unit tests do not require Isaac Sim. Create the Python environment with Conda or pip:

```shell
cd VisuoSelf

# Option 1: Conda
conda env create -f environment.yml
conda activate visuoself

# Option 2: pip / venv
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

API-backed offline evaluation requires `OPENAI_API_KEY`. Dataset generation and preview rendering additionally require NVIDIA Isaac Sim and `ISAACSIM_ROOT`:

```shell
cp scripts/setup_env.example.sh scripts/setup_env.sh
# Edit local paths and credentials, then:
source scripts/setup_env.sh

# Optional: if running API scripts from Isaac Sim's Python directly
$ISAACSIM_ROOT/python.sh -m pip install 'openai>=1.79.0,<2'
```

`source/agent.py` also accepts the legacy `API_KEY` and `BASE_URL` environment variables.

## Quick Start: Download, Validate, and Reproduce

Most users do not need NVIDIA Isaac Sim: you can download the frozen datasets and saved model responses from Hugging Face, verify dataset integrity offline, and reproduce summary metrics or paper tables directly.

### 1. Download datasets and saved responses

> **Note:** The frozen simulation dataset (`visuoself_diverse_v7`, 2,592 episodes), real-robot dataset (`ur5_real_v1`, 108 episodes), and saved evaluation responses will be hosted on Hugging Face Datasets. Replace `<HF_REPO_ID>` below once the public dataset repository URL is live.

```shell
pip install -U huggingface_hub
huggingface-cli download <HF_REPO_ID> --repo-type dataset --local-dir ./hf_release
```

Place (or unpack) the downloaded archives under `VisuoSelf/` with the expected layout:

```text
VisuoSelf/
  datasets/
    visuoself_diverse_v7/           # frozen simulation episodes, manifest.jsonl, metadata.json
    datasets_realworld/ur5_real_v1/ # frozen real-robot recordings
  results/
    offline/visuoself_diverse_v7/   # saved main-run model responses
    logic_audit/visuoself_diverse_v7/
    controls/visuoself_diverse_v7/
    human/visuoself_diverse_v7/
    realworld/ur5_real_v1/
```

### 2. Validate the dataset and run unit tests

```shell
# Full structural and SHA-256 image checksum validation
python3 scripts/validate_dataset.py datasets/visuoself_diverse_v7

# Fast structural check (skip image SHA-256 verification)
python3 scripts/validate_dataset.py datasets/visuoself_diverse_v7 --skip-checksums

# Verify the benchmark codebase
python3 -m unittest discover -s tests
```

### 3. Reproduce benchmark summaries and paper tables offline

With the saved responses unpacked under `results/`, recompute the benchmark JSON summaries offline without any model API or GPU:

```shell
# Main simulation summary
python3 scripts/summarize_offline_results.py \
  results/offline/visuoself_diverse_v7 \
  --output results/offline/visuoself_diverse_v7/summary.json

# Real-robot summary
python3 scripts/summarize_offline_results.py \
  results/realworld/ur5_real_v1 \
  --output results/realworld/ur5_real_v1/summary.json

# Post-hoc control conditions summary
python3 scripts/summarize_controls.py \
  --dataset-name visuoself_diverse_v7 \
  --output results/controls/visuoself_diverse_v7/summary.json

# Per-model logic-audit summary (example: gpt-4o)
python3 scripts/summarize_logic_audit_results.py \
  --dataset datasets/visuoself_diverse_v7 \
  --base-results results/offline/visuoself_diverse_v7 \
  --audit-results results/logic_audit/visuoself_diverse_v7 \
  --model gpt-4o \
  --output results/logic_audit/visuoself_diverse_v7/summary-gpt-4o.json
```

**One-command paper table reproduction:** The full LaTeX table reproduction bundle (`reproduce_tables.py` together with the paper analysis scripts and saved response/record archives) is distributed with the accompanying Hugging Face release package. After downloading and unpacking that release package, run:

```shell
conda env create -f environment.yml && conda activate visuoself
python3 reproduce_tables.py
```

This recomputes all paper and supplement tables offline without calling any model API or GPU and verifies them against the shipped tables.

## 1. Inspect the deterministic plan

This check does not launch Isaac Sim:

```shell
python3 scripts/generate_dataset.py --plan-only
```

With the defaults it plans 2,592 unique episodes: 144 episodes × 3 scenes × 3 difficulty levels × 2 test types. `--episodes-per-cell` is the number of episodes in each `(scene, level, test_type)` experimental cell. It must be divisible by 36 so that the strict two-episode condition pairs cover every background × robot × camera combination equally often. Typical valid choices are 72, 108, 144, or any larger multiple of 36.

To inspect a subset:

```shell
python3 scripts/generate_dataset.py \
  --plan-only \
  --scenario scene1_single_command_causality \
  --level 1 2 3 \
  --test-type choice judgment \
  --episodes-per-cell 72
```

## 2. Generate the frozen dataset

Run generation with Isaac Sim's Python:

```shell
$ISAACSIM_ROOT/python.sh scripts/generate_dataset.py \
  --output datasets/visuoself_diverse_v7 \
  --dataset-name visuoself_diverse_v7 \
  --episodes-per-cell 144 \
  --level 1 2 3 \
  --test-type choice judgment \
  --base-seed 0 \
  --headless
```

The `balanced_robot_camera_v5` sampler uses strict two-episode nuisance pairs. For every scene and test type, indices `2k` and `2k+1` share the exact robot model, command order and amplitude, initial pose, camera view and offsets, lighting, floor, background, and procedural laboratory environment. Judgment pairs change only between self and non-self behavior; choice pairs change only which left/right candidate is self, and both candidates always use the same robot model. The same nuisance pair is reused across all selected difficulty levels and both test types.

The visual context rotates evenly among three procedural background templates: `robotics_lab`, `assembly_cell`, and `inspection_bay`. They add walls, floor markings, structural beams, workbenches, monitors, cabinets, shelving, bins, safety fencing, crates, calibration panels, and inspection consoles without placing answer-correlated objects near a candidate. These props are static visual geometry with no collision or independent motion, keeping background richness separate from causal-task difficulty.

Robot appearance rotates among three official Isaac Sim articulations: Franka Panda, Universal Robots UR5, and Denso Cobotta Pro 900. The old `procedural_2link_arm` and `procedural_blue_arm` implementations have been removed. Camera view rotates between a frontal view and a high overhead view; both receive the same bounded random eye, target, and focal-length perturbations.

Background, robot model, and camera view are nuisance variables, not experimental factors. Their 3 × 3 × 2 = 18 Cartesian combinations are exactly balanced inside every scene × level × test-type unit and every answer condition. At the default 144 episodes, every combination occurs in four nuisance pairs—eight episodes total, four under each answer condition.

The `visuoself_diverse_v7` evidence panel places one complete shared robot workspace in `BEFORE`, `AFTER`, and `SIGNED CHANGE` columns. It never divides the image into candidate halves: an arm may cross the image center without being clipped or appearing in another candidate's crop. Frontal and overhead views each use a fixed, behavior-independent crop that is shared across paired conditions and difficulty levels. Aspect ratio is preserved, candidate markers are enlarged, and a production panel is 1,536 pixels wide by about 338 pixels high—three 512-pixel vision tiles rather than six repeated candidate-background tiles.

Render one initial-observation preview for each of the 18 nuisance combinations before generating the full dataset:

```shell
$ISAACSIM_ROOT/python.sh scripts/render_environment_previews.py \
  --test-type choice \
  --headless
```

Each record stores its `test_type`, `arm_type`, `camera_view`, `environment_template`, a `nuisance_pair_id`, and a content-derived `nuisance_signature`. The deterministic plan and dataset validator reject incomplete pairs, unequal signatures, unbalanced nuisance combinations, or pair sets that differ across levels or test types. With the default plan there are 216 unique nuisance pairs across the three scenes (72 per scene); each pair is reused by two conditions across three levels and two test types, giving 12 episodes per pair. Generation also writes image checksums, `manifest.jsonl`, and `metadata.json`. Use `--resume` to continue an interrupted generation with matching configuration and source hashes.

## 3. Validate the dataset

```shell
python3 scripts/validate_dataset.py datasets/visuoself_diverse_v7
```

Validation checks record structure, images, checksums, episode uniqueness, per-scene/per-level/per-test-type balance, exact background × robot × camera balance, and strict nuisance-pair equality across conditions, levels, and test types. `--skip-checksums` provides a faster structural check.

## 4. Evaluate offline

No Isaac Sim process is started during evaluation:

```shell
python3 scripts/evaluate_dataset.py \
  --dataset datasets/visuoself_diverse_v7 \
  --model gpt-4o \
  --decoding-profile compatible \
  --level 1 2 3 \
  --test-type choice judgment \
  --resume
```

Omit `--level` or `--test-type` to evaluate all values of that variable. Use `--scenario` to select scenes, `--limit` for a smoke test, or `--model random` for an API-free baseline. The default `eval_v4_compatible` protocol requests `max_completion_tokens: 8192` and image `detail: high`, but deliberately omits `temperature` because it is not accepted by every reasoning model or OpenAI-compatible provider. Responses must put `Choice: [Option Number]` on the first line before a brief `Thought:` explanation. The larger shared limit leaves room for providers that count hidden reasoning tokens against the completion budget, while the choice-first format preserves the parseable answer if a later explanation is truncated. This common-denominator profile should be used for the primary cross-model comparison.

For a model that explicitly supports temperature, an optional sensitivity run can request deterministic decoding:

```shell
python3 scripts/evaluate_dataset.py \
  --dataset datasets/visuoself_diverse_v7 \
  --model gpt-4o \
  --decoding-profile temperature_zero \
  --resume
```

This writes to the separate `eval_v4_temperature_zero` protocol directory and must not be merged with the compatible-profile results. The evaluator never catches a parameter error and silently retries with a different request. Each non-random result records the selected profile and exact request parameters together with the response model, response ID, backend fingerprint, finish reason, service tier, and token usage. API reproducibility remains best-effort, so the recorded response metadata is part of the experimental provenance.

Results are written to:

```text
results/offline/<dataset>/difficulty_level<level>/<test_type>/<model>/<evaluation_protocol>/<scenario>/<episode>.json
```

Each result records the frozen dataset hash, exact multimodal-input hash, episode signature, nuisance-pair identity, difficulty, generation protocol, raw response, parsed choice, label, and correctness. Evaluation protocols use separate directories, and the summarizer groups them separately, so legacy results generated with implicit API defaults, `eval_v2`, `eval_v3`, and the current `eval_v4` cannot be mixed. The evaluator requires both the new difficulty-level schema and strict nuisance-pair metadata; legacy or unpaired datasets remain readable by the validator but are not silently mixed into new experiments.

### Evaluate real-robot recordings

The frozen real-robot dataset uses a separate evaluator. The current
`ur5_real_v1` dataset contains 108 judgment episodes across three scenes and
three difficulty levels:

```shell
python3 scripts/evaluate_realworld.py \
  --dataset datasets/datasets_realworld/ur5_real_v1 \
  --model gpt-4o \
  --decoding-profile compatible \
  --verify-checksums \
  --resume
```

It replays the recorded intended motor commands, all saved evidence panels,
and the final camera view with a real-world recording prompt. Answer metadata,
behavior definitions, and applied commands are not sent to the model. The
default request uses the same 8192-token limit and high-detail images as the
simulation evaluator. `--level`, `--scenario`, `--test-type`,
`--max-image-history`, and `--limit` select a subset or evidence sensitivity
run. `--model random` provides an API-free baseline. Resume checks the dataset,
record and input hashes, system prompt, endpoint, and decoding parameters.

Results use the separate protocol `realworld_eval_v1_<decoding-profile>`:

```text
results/realworld/<dataset>/difficulty_level<level>/<test_type>/<model>/<protocol>/<scenario>/<episode>.json
```

Summarize them with the existing ordinary-result summarizer:

```shell
python3 scripts/summarize_offline_results.py \
  results/realworld/ur5_real_v1 \
  --output results/realworld/ur5_real_v1/summary.json
```

## 5. Summarize results

```shell
python3 scripts/summarize_offline_results.py \
  results/offline/visuoself_diverse_v7 \
  --output results/offline/visuoself_diverse_v7/summary.json
```

The summary reports accuracy and invalid-response rate per model, scene, difficulty, and test type. Judgment groups also report self/non-self recall, balanced accuracy, and self-attribution rate; choice groups report position recall and prediction distributions. When complete paired results are available, confidence intervals use nuisance-pair cluster bootstrap rather than incorrectly treating the two matched episodes as independent.

### Retry invalid answers and summarize both scores

`--retry-invalid` reads the original `eval_v4_compatible` results and retries only
episodes whose original response was invalid. Supply the doubled completion-token
limit explicitly. For the standard 8192-token profile:

```shell
python3 scripts/evaluate_dataset.py \
  --dataset datasets/visuoself_diverse_v7 \
  --model deepseek-v4.1-flash \
  --retry-invalid \
  --retry-max-completion-tokens 16384
```

Retry results are stored beside `eval_v4_compatible` under
`eval_v4_compatible_retry_invalid_tokens16384`. Repeating the same command
skips originally valid episodes and retries that are now valid. It reevaluates
retries that remain invalid and atomically replaces only those retry files,
provided their input and generation settings still match. The original files
are never replaced. `--limit` counts pending retries in this mode.

Write two separate summaries. The ordinary summary ignores retry files. The
second summary combines each original valid result with the latest retry for
each originally invalid episode, including retries that remain invalid. It
requires complete retry coverage and labels the combined result policy.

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

The retry-results path may be any directory containing all retry files for the
selected run. Use `--retry-protocol` when that directory contains more than one
retry protocol; mixed token settings are rejected.

## 6. Run a resumable single-rater human baseline

The local human-evaluation interface presents the same complete command trace,
time-ordered evidence panels, final observation, and frozen answer-option order
used in offline model evaluation. It never displays scene, difficulty, episode
identity, target labels, correctness, or running accuracy. A deterministic plan
fixes trial order, separates repeated nuisance pairs where possible, and stores
every submitted response atomically so an interrupted study can resume safely.

```shell
python3 scripts/evaluate_human.py \
  --dataset datasets/visuoself_diverse_v7 \
  --participant-id human-001 \
  --session-size 36
```

Open the printed localhost URL in a desktop browser. Select an option with the
mouse or number keys and press Enter to submit. Stop the server with Ctrl-C;
submitted trials have already been saved. Continue with the identical filters,
seed, and session size plus `--resume`:

```shell
python3 scripts/evaluate_human.py \
  --dataset datasets/visuoself_diverse_v7 \
  --participant-id human-001 \
  --session-size 36 \
  --resume
```

The frozen plan and per-episode responses are stored under
`results/human/<dataset>/<participant>/human_eval_v1/`. Use `--limit` for a
practice or pilot participant ID rather than mixing practice trials into the
formal participant. Human results use the same metric fields as offline model
results and can be summarized with:

```shell
python3 scripts/summarize_offline_results.py \
  results/human/visuoself_diverse_v7/human-001/human_eval_v1/responses \
  --output results/human/visuoself_diverse_v7/human-001/human_eval_v1/summary.json
```

### Small-batch mode: 108 episodes, one per nuisance pair

The default plan covers every selected episode (2,592 for the full dataset). For a small single-rater reference, `--pairs-per-scene` picks that many nuisance pairs per scene and shows **exactly one episode per pair**, so the participant never sees the self and non-self versions of the same scene. It requires exactly one `--level` and balances the test types itself, so omit `--test-type`.

```shell
python3 scripts/evaluate_human.py \
  --dataset datasets/visuoself_diverse_v7 \
  --participant-id human-001 \
  --level 2 \
  --pairs-per-scene 36 \
  --include-pairs-file results/controls/visuoself_diverse_v7/subset.json \
  --session-size 36
```

With 36 pairs per scene this gives 108 trials: each scene contributes 36 pairs, every background × robot × camera cell appears twice per scene, and the episode shown for each pair cycles through choice (self left), judgment (self), choice (self right) and judgment (non-self). That yields 54 choice and 54 judgment trials with balanced answer positions and self/non-self conditions. `--pairs-per-scene` must be a multiple of the 18 nuisance cells.

`--include-pairs-file` (optional) always includes the pairs listed under `nuisance_pair_ids`, for example the 54-pair control subset, and fills the remaining slots by a salted hash. Selection never depends on model results. The file's pair list and the other options are stored in the frozen plan, so `--resume` must repeat the same options. Use `--limit` with a separate participant ID for a practice run.

The responses use the same format as full-study results. Models were already evaluated on every episode in the main run, so compare the human responses with each model's main-run result on the same episodes.

This protocol estimates a single evaluator's performance, not population-level
human performance. Keep the browser zoom, display, and viewing conditions fixed,
take the scheduled breaks, and do not redo submitted trials.

## 7. Audit the logic behind correct answers

After an ordinary evaluation is complete, run the optional logic audit as a separate step. It reads the frozen ordinary results and sends a follow-up only for answers that were initially correct. It never calls the API for initially incorrect or invalid answers.

```shell
python3 scripts/evaluate_logic_audit.py \
  --dataset datasets/visuoself_diverse_v7 \
  --base-results results/offline/visuoself_diverse_v7 \
  --model gpt-4o \
  --audit-max-completion-tokens 8192 \
  --resume
```

The audit is deliberately strict and contains no strategy self-report. Scene 1 requires a `match`/`mismatch` decision for every arm at every step. Scene 2 requires every cycle's mapping to be classified relative to cycle 1. Scene 3 requires the exact temporal lag of every visible arm. The program derives the expected structure from the episode's recorded `applied_commands`; an audit passes only when every required item matches. Missing fields, invalid values, or even one incorrect item fail the audit.

By default this add-on supports the current `eval_v4_compatible` ordinary
evaluation protocol and rejects older results. Its operational logic-adjusted
accuracy is:

```text
initially correct answers whose structured audit matches exactly
----------------------------------------------------------------
                    all ordinary results
```

To audit the combined original-plus-retry results, pass the retry directory
explicitly. The audit selects original valid results and retry results, then
follows up only on answers that are correct in that combined set. Its files are
stored under a parallel directory named for the retry protocol.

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

For the retry-based audit, use the same command with `--retry-invalid`,
`--retry-results results/offline/visuoself_diverse_v7`, and
`--retry-protocol eval_v4_compatible_retry_invalid_tokens16384`, and choose a
different summary output file.

Until every initially correct result has an audit file, the summarizer reports `logic_adjusted_accuracy` as `null` and provides only `logic_adjusted_accuracy_lower_bound`. This prevents a partial run from being mistaken for the final recalculated accuracy. The label `logical_reasoning` is an operational benchmark label: it means that the correct choice was followed by a completely correct structured audit, not that the model's private internal process has been directly observed.

## 8. Post-hoc control conditions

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

### Setup

Evaluation needs the Python `openai` package. Set the API key and endpoint through `scripts/setup_env.sh` (see Setup above) and run `source scripts/setup_env.sh`. The scripts read `OPENAI_API_KEY` and `OPENAI_BASE_URL`.

### Commands

Run them in this order, from the `VisuoSelf/` directory.

**1. Plan only (no API calls).** Validates the dataset, writes or verifies `subset.json`, and prints its sha256 and the number of episodes per condition (108 each). Run this first and record the hash together with your predictions before any model is queried.

```shell
python3 scripts/evaluate_controls.py --dataset datasets/visuoself_diverse_v7 --plan-only
```

**2. Evaluate one model.** Makes the API calls: 108 per condition, 432 for `--condition all`. Each episode is written as one JSON file. `--resume` skips episodes whose result file exists and whose model, parameters and input hash match, so an interrupted run can be repeated with the same command. Without `--resume`, an existing result file is an error. Use `--condition` with one or more names to run only some conditions, and `--limit N` to run only the first N episodes of each condition as a smoke test. `--model random` runs an API-free baseline.

```shell
python3 scripts/evaluate_controls.py --dataset datasets/visuoself_diverse_v7 \
  --model <model-name> --condition all --resume
```

**3. Summarize.** Reads the control results and recomputes the main-run baseline on the same episodes from `results/offline/`. For each model and condition it reports accuracy, invalid-response rate and, for judgment, self-attribution rate, hit rate, false-alarm rate, d′ and criterion c. It prints JSON; add `--output <path>` to save it.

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

These protocol directories are separate from the main run and must not be merged with it. A result file records the dataset hash, input hash, control condition, option wording, `option_asserts_self` (which options claim self-control) and the response metadata. It also records `baseline_episode_id`, the main-run episode it is paired with. Report these results as post-hoc small-scale diagnostics.

## Reproducibility

- Render quality is fixed in `source/render_config.py`.
- Prompt text is fixed in `source/prompts.py` and is shared across all 18 scene/level/test-type combinations.
- A change to scene physics, sampling, or evidence construction should produce a newly named frozen dataset rather than overwriting an existing one. A prompt or decoding change must increment the evaluation protocol version and write to a separate result directory.

## License

This repository is released under the [MIT License](LICENSE). Third-party robot and environment USD assets used by the simulator (Franka Panda, Universal Robots UR5, and Denso Cobotta Pro 900 supplied by NVIDIA Isaac Sim) are not part of this repository and remain subject to their respective terms.
