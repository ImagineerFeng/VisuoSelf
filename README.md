# VisuoSelf: Embodied Self-Recognition via Visuomotor Contingencies

<p align="center">
  <a href="https://imagineerfeng.github.io/VisuoSelfPage/"><img src="https://img.shields.io/badge/Project-Page-2563EB?style=flat-square" alt="Project Page"></a>
  <a href="https://arxiv.org/abs/2612.48206"><img src="https://img.shields.io/badge/arXiv-2612.48206-B31B1B?style=flat-square" alt="arXiv"></a>
  <a href="https://huggingface.co/datasets/ImagineerFeng/VisuoSelf"><img src="https://img.shields.io/badge/Hugging%20Face-Dataset-FFD21E?style=flat-square" alt="Hugging Face Dataset"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-16A34A?style=flat-square" alt="MIT License"></a>
</p>

**VisuoSelf** is an offline benchmark for embodied visual self-recognition in multimodal large language models (MLLMs). It renders frozen robot-arm motion episodes once in NVIDIA Isaac Sim (plus real UR5 robot recordings), then evaluates every model offline from identical multi-step visual evidence panels and motor-command traces—**no simulator or GPU is needed for evaluation or table reproduction**.

<p align="center">
  <img src="assets/fig1-teaser.webp" width="72%" alt="VisuoSelf teaser: relative choice does not guarantee independent self-attribution">
</p>
<p align="center">
  <em>Choosing the self arm among candidates succeeds only while cues and a reference arm remain, and does not carry over to judging the same arm independently.</em>
</p>

## Benchmark at a Glance

<p align="center">
  <img src="assets/fig2-overview.webp" width="96%" alt="VisuoSelf benchmark overview: scenario design, dataset diversity, evaluation formats, and logic audit">
</p>

Each episode shows an 8-step (`S1`/`S2`) or 16-step (`S3`, 4 cycles) motor-command trace paired with shared-workspace evidence panels (`BEFORE`, `AFTER`, `SIGNED CHANGE`) and asks for one scored answer under two matched formats:

- **`choice` (2 visible arms):** choose which arm is self (self appears equally often left and right).
- **`judgment` (1 visible arm):** judge whether the visible arm is self (self and non-self are equally frequent).

Every `(scene, level, test_type)` cell balances **3 robots** (Franka Panda, UR5, Cobotta Pro 900) × **3 laboratory backgrounds** × **2 camera views** (front, overhead) in strict matched nuisance pairs (2,592 simulation episodes + 108 real UR5 episodes).

### Scene Numbering (Paper vs. Code)

The paper numbers scenes by the cues they leave (`S1`–`S3`), while code and frozen dataset files retain the original internal identifiers (`scene1`–`scene3`):

| Paper | Code / Data | Scenario Identifier | Easy / Medium / Hard (`--level 1 / 2 / 3`) |
|---|---|---|---|
| **S1** — Delayed response | Scene 3 | `scene3_dyad_causal_identification` | 3 / 2 / 1 step delay |
| **S2** — Step-wise correspondence | Scene 1 | `scene1_single_command_causality` | 8 / 6 / 4 of 8 mismatched steps |
| **S3** — Mapping stability | Scene 2 | `scene2_single_scrambled_stability` | `A,B,C,D` / `A,A,B,C` / `A,A,A,B` cycles |

## Main Results

Across 14 evaluated MLLMs on the 2,592 frozen simulation episodes (`eval_v4_compatible`), strong relative **Choice** accuracy rarely transfers to isolated **Judgment**, **Paired Transfer Consistency (PTC)**, or strict **Logic-Adjusted Accuracy (LAA)**:

<table>
  <tr>
    <td align="center" width="52%">
      <img src="assets/fig7-choice-vs-judgment.webp" width="100%" alt="Choice vs. Judgment accuracy across scenes">
      <br><sub><b>Choice vs. Judgment</b> across scenes S1–S3</sub>
    </td>
    <td align="center" width="48%">
      <img src="assets/fig8-ptc-outcomes.webp" width="100%" alt="Paired Transfer Consistency outcomes across models">
      <br><sub><b>Paired Transfer Consistency (PTC)</b> on matched triplets</sub>
    </td>
  </tr>
</table>

| Model | Choice Acc (%) | Judgment Acc (%) | Self Rec. (%) | Non-Self Rec. (%) | PTC (%) | Choice LAA (%) |
|---|---:|---:|---:|---:|---:|---:|
| GPT-5.6-Sol | **93.1** | 50.2 | 100.0 | 0.5 | 0.5 | **68.4** |
| Claude Opus 5 | 88.6 | 67.6 | 100.0 | 35.2 | 34.0 | 57.4 |
| Claude Sonnet 5 | 65.1 | 50.5 | 100.0 | 1.1 | 1.0 | 21.8 |
| Gemini 2.5 Pro | 65.0 | **80.5** | 84.1 | **76.9** | **43.9** | 14.0 |
| GPT-4o | 64.0 | 50.1 | 100.0 | 0.2 | 0.2 | 7.3 |
| Intern-S1 | 64.0 | 50.1 | 100.0 | 0.2 | 0.2 | 4.8 |
| Intern-S1-Pro | 63.6 | 53.5 | 94.4 | 12.7 | 9.5 | 2.8 |
| Qwen3-VL-8B-Thinking | 63.3 | 49.9 | 99.1 | 0.8 | 0.5 | 4.8 |
| GLM-5V-Turbo | 62.2 | 53.7 | 99.7 | 7.7 | 6.7 | 9.1 |
| Gemini 2.5 Flash | 59.3 | 60.7 | 98.9 | 22.5 | 18.3 | 4.0 |
| GLM-4.6V | 58.9 | 50.0 | 100.0 | 0.0 | 0.0 | 4.6 |
| Kimi K2.5 | 56.3 | 49.1 | 98.0 | 0.2 | 0.1 | 9.7 |
| Qwen3-VL-32B-Thinking | 55.7 | 53.2 | 99.7 | 6.8 | 5.2 | 19.3 |
| Intern-S1-Mini | 51.0 | 50.2 | 99.4 | 0.9 | 0.5 | 2.9 |
| *Random* | 50.3 | 51.6 | 53.2 | 50.0 | 13.3 | — |

<sub>Invalid outputs are counted as incorrect in all denominators. **PTC** is the fraction of matched choice+judgment triplets where all three episodes are answered correctly; **Choice LAA** requires both a correct choice and an exact item-level structured logic audit. For interactive tables, real UR5 robot evaluations, post-hoc controls, and qualitative galleries, visit the <a href="https://imagineerfeng.github.io/VisuoSelfPage/">Project Page</a> or run <code>python3 analysis/reproduce_tables.py</code>.</sub>

## Quick Start

### 1. Install (no Isaac Sim or GPU required)

```shell
git clone https://github.com/ImagineerFeng/VisuoSelf.git
cd VisuoSelf

# Option 1: Conda
conda env create -f environment.yml
conda activate visuoself

# Option 2: pip / venv
python3 -m venv .venv && source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

### 2. 10-Second Smoke Check (no dataset or API key required)

Verify your installation and the deterministic 2,592-episode benchmark plan immediately:

```shell
python3 -m unittest discover -s tests
python3 scripts/generate_dataset.py --plan-only
```

### 3. Choose Your Workflow

#### A. Download Frozen Data & Reproduce Paper Tables Offline

> **Dataset release:** Hosted on Hugging Face Datasets at [`ImagineerFeng/VisuoSelf`](https://huggingface.co/datasets/ImagineerFeng/VisuoSelf) (MIT License; no NVIDIA Isaac Sim `.usd` assets included).
> - `visuoself_diverse_v7` (2,592 episodes, 57,888 PNGs): `content_sha256 = fc029ec18c874fc4ed8ca518a5035781d3a52a78185a148cd04582608e27913a`
> - `ur5_real_v1` (108 episodes, 2,412 PNGs): `content_sha256 = 5885bd9d5fcd5fe852b1fd048dfef16734dd0b8a3ffeb46d479ca0c88df86f6c`

**Option 1 — Lightweight offline table reproduction (~79 MB download, no full images needed):**

```shell
# 1. Install Hugging Face CLI (with Xet acceleration) and download the lightweight tier
python3 -m pip install -U "huggingface_hub[hf_xet]"
hf download ImagineerFeng/VisuoSelf --repo-type dataset --local-dir ./hf_release \
  --exclude "datasets_full/*"

# 2. Auto-unpack responses.tar.xz & records.tar.xz, reproduce all 8 steps, and verify against reference outputs
python3 analysis/reproduce_tables.py \
  --archives-dir ./hf_release/archives \
  --compare-dir ./hf_release/analysis_reference
```

**Option 2 — Full image datasets (18.12 GiB, for evaluating new VLMs, full image validation, or `--verify-inputs`):**

```shell
# 1. Download the full release and verify all SHA-256 checksums
hf download ImagineerFeng/VisuoSelf --repo-type dataset --local-dir ./hf_release
(cd ./hf_release && shasum -a 256 -c checksums.sha256)

# 2. Unpack all 5 deterministic .tar shards into datasets/
for f in ./hf_release/datasets_full/*.tar; do tar -xf "$f"; done

# 3. Validate every image checksum, schema, and nuisance-pair balance
python3 scripts/validate_dataset.py datasets/visuoself_diverse_v7
python3 scripts/validate_dataset.py datasets/datasets_realworld/ur5_real_v1

# 4. (Optional) Unpack saved responses and recompute all multimodal input SHA-256 hashes
tar -xf ./hf_release/archives/responses.tar.xz
python3 analysis/reproduce_tables.py --verify-inputs
```

Generated JSON/CSV artifacts and LaTeX tables are written to `analysis/outputs/` (see [`analysis/README.md`](analysis/README.md) for `--only`, `--verify-inputs`, and optional `--plot-figures`).

#### B. Evaluate Your Own VLM on VisuoSelf

```shell
# Configure OPENAI_API_KEY and OPENAI_BASE_URL
cp scripts/setup_env.example.sh scripts/setup_env.sh
# Edit scripts/setup_env.sh, then:
source scripts/setup_env.sh

# API-free smoke test on 6 episodes
python3 scripts/evaluate_dataset.py --dataset datasets/visuoself_diverse_v7 --model random --limit 6

# Full offline evaluation (compatible decoding profile) and summary
python3 scripts/evaluate_dataset.py \
  --dataset datasets/visuoself_diverse_v7 \
  --model gpt-4o \
  --decoding-profile compatible \
  --resume

python3 scripts/summarize_offline_results.py \
  results/offline/visuoself_diverse_v7 \
  --output results/offline/visuoself_diverse_v7/summary.json
```

#### C. Re-render Frozen Datasets with NVIDIA Isaac Sim

Dataset rendering requires NVIDIA Isaac Sim (`ISAACSIM_ROOT` set in `scripts/setup_env.sh`):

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

## Documentation

Detailed protocols, flags, and output schemas live in dedicated guides:

| Guide | Topics Covered |
|---|---|
| [`docs/dataset_generation.md`](docs/dataset_generation.md) | Deterministic planning, Isaac Sim rendering, nuisance pairing, previews, validation, reproducibility |
| [`docs/evaluation_protocols.md`](docs/evaluation_protocols.md) | Decoding profiles, real-robot UR5 evaluation, invalid-answer retries, strict logic audit |
| [`docs/human_and_controls.md`](docs/human_and_controls.md) | Resumable human baseline web UI (full & 108-trial modes), 4 post-hoc control conditions |
| [`analysis/README.md`](analysis/README.md) | Offline reproduction of all paper/supplement tables, bootstrap CIs, optional figure rendering |

<details>
<summary><strong>Project layout</strong></summary>

```text
VisuoSelf/
  LICENSE
  README.md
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
  analysis/
    README.md
    reproduce_tables.py     # one-command offline table reproduction
    summarize_*.py          # paper & supplement statistics and LaTeX table builders
    plot_paper_figures.py   # optional matplotlib figure generator
    data/
      external_benchmarks.csv
      README.md
  assets/                   # lightweight README figures (.webp)
  docs/
    dataset_generation.md
    evaluation_protocols.md
    human_and_controls.md
  tests/
```

</details>

## Citation

If you find VisuoSelf useful in your research, please cite:

```bibtex
@misc{feng2026visuoself,
  title         = {VisuoSelf: Embodied Self-Recognition via Visuomotor Contingencies},
  author        = {Feng, Yunfei and Li, Chunyi and Guo, Shengyu and Qing, Rui and Zhang, Jianbo and Zhang, Zicheng and Liu, Xiaohong},
  year          = {2026},
  eprint        = {2612.48206},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2612.48206}
}
```

## License

This repository is released under the [MIT License](LICENSE). Third-party robot and environment USD assets used by the simulator (Franka Panda, Universal Robots UR5, and Denso Cobotta Pro 900 supplied by NVIDIA Isaac Sim) are not part of this repository and remain subject to their respective terms.
