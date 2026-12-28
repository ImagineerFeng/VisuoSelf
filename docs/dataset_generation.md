# Dataset Generation and Validation

This guide covers inspecting the deterministic episode plan, rendering a new frozen dataset with NVIDIA Isaac Sim, previewing all nuisance combinations, and validating dataset integrity.

> **Scene numbering reminder:** Paper scenes `S1`, `S2`, `S3` correspond to stored code/dataset scenes `3` (`scene3_dyad_causal_identification`), `1` (`scene1_single_command_causality`), and `2` (`scene2_single_scrambled_stability`), respectively.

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

Set `ISAACSIM_ROOT` via `scripts/setup_env.sh` (copied from `scripts/setup_env.example.sh`), then run generation with Isaac Sim's Python:

```shell
source scripts/setup_env.sh
$ISAACSIM_ROOT/python.sh scripts/generate_dataset.py \
  --output datasets/visuoself_diverse_v7 \
  --dataset-name visuoself_diverse_v7 \
  --episodes-per-cell 144 \
  --level 1 2 3 \
  --test-type choice judgment \
  --base-seed 0 \
  --headless
```

### Nuisance pairing and visual diversity

The `balanced_robot_camera_v5` sampler uses strict two-episode nuisance pairs. For every scene and test type, indices `2k` and `2k+1` share the exact robot model, command order and amplitude, initial pose, camera view and offsets, lighting, floor, background, and procedural laboratory environment. Judgment pairs change only between self and non-self behavior; choice pairs change only which left/right candidate is self, and both candidates always use the same robot model. The same nuisance pair is reused across all selected difficulty levels and both test types.

- **Backgrounds (3):** procedural templates `robotics_lab`, `assembly_cell`, and `inspection_bay`. They add walls, floor markings, structural beams, workbenches, monitors, cabinets, shelving, bins, safety fencing, crates, calibration panels, and inspection consoles without placing answer-correlated objects near a candidate. These props are static visual geometry with no collision or independent motion, keeping background richness separate from causal-task difficulty.
- **Robots (3):** official Isaac Sim articulations — Franka Panda, Universal Robots UR5, and Denso Cobotta Pro 900.
- **Camera views (2):** frontal view and high overhead view; both receive the same bounded random eye, target, and focal-length perturbations.

Background, robot model, and camera view are nuisance variables, not experimental factors. Their 3 × 3 × 2 = 18 Cartesian combinations are exactly balanced inside every scene × level × test-type unit and every answer condition. At the default 144 episodes, every combination occurs in four nuisance pairs—eight episodes total, four under each answer condition.

### Shared-workspace evidence panels

The `visuoself_diverse_v7` evidence panel places one complete shared robot workspace in `BEFORE`, `AFTER`, and `SIGNED CHANGE` columns. It never divides the image into candidate halves: an arm may cross the image center without being clipped or appearing in another candidate's crop. Frontal and overhead views each use a fixed, behavior-independent crop that is shared across paired conditions and difficulty levels. Aspect ratio is preserved, candidate markers are enlarged, and a production panel is 1,536 pixels wide by about 338 pixels high—three 512-pixel vision tiles rather than six repeated candidate-background tiles.

### Render environment previews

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

## 4. Reproducibility rules

- Render quality is fixed in `source/render_config.py`.
- Prompt text is fixed in `source/prompts.py` and is shared across all 18 scene/level/test-type combinations.
- A change to scene physics, sampling, or evidence construction should produce a newly named frozen dataset rather than overwriting an existing one. A prompt or decoding change must increment the evaluation protocol version and write to a separate result directory.
