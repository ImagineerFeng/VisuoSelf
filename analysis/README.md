# Paper Analysis and Table Reproduction

This directory contains the offline analysis scripts used to compute the statistics, paired cluster-bootstrap confidence intervals, and LaTeX tables reported in the VisuoSelf paper and supplementary material.

- **No model API calls, no GPU, and no NVIDIA Isaac Sim** are needed.
- **No `matplotlib` or local fonts** are needed by default: figure rendering is skipped unless explicitly requested.

## Prerequisites

1. Create the base environment from the repository root:

```shell
conda env create -f environment.yml && conda activate visuoself
# or: python3 -m pip install -r requirements.txt
```

2. Download the frozen datasets (or the ~79 MB lightweight archives) and saved model responses from Hugging Face ([`ImagineerFeng/VisuoSelf`](https://huggingface.co/datasets/ImagineerFeng/VisuoSelf)) into the repository root so `datasets/` and `results/` follow the layout in the root [`README.md`](../README.md):

```text
VisuoSelf/
  datasets/
    visuoself_diverse_v7/
    datasets_realworld/ur5_real_v1/
  results/
    offline/visuoself_diverse_v7/
    logic_audit/visuoself_diverse_v7/
    controls/visuoself_diverse_v7/
    human/visuoself_diverse_v7/
    realworld/ur5_real_v1/
```

If you downloaded the lightweight tier (`hf download ImagineerFeng/VisuoSelf --repo-type dataset --local-dir ./hf_release --exclude "datasets_full/*"`), pass `--archives-dir ./hf_release/archives` (and optionally `--compare-dir ./hf_release/analysis_reference`) to `reproduce_tables.py` to unpack and verify automatically.

## Reproduce all tables

Run from the `VisuoSelf/` repository root:

```shell
python3 analysis/reproduce_tables.py
```

By default this runs all eight offline steps (`audit`, `simulation`, `realworld`, `main`, `supplementary`, `physical`, `anatomy`, `extras`) using 5,000 paired nuisance-pair bootstrap draws (seed `2026`) and writes generated files under `analysis/outputs/` (gitignored):

- `analysis/outputs/artifacts/` — JSON and CSV statistical summaries
- `analysis/outputs/tables/` — LaTeX tables (`.tex`)
- `analysis/outputs/figures/` — copied native evidence panels (when image files are present) and optional rendered plots

Run a subset of steps or redirect outputs:

```shell
python3 analysis/reproduce_tables.py --only audit,simulation,realworld,main --out-dir /tmp/visuoself-out
```

## Full image-hash verification and optional figures

- **Verify multimodal input hashes** (requires the full image archives for both `visuoself_diverse_v7` and `ur5_real_v1`):

```shell
python3 analysis/reproduce_tables.py --verify-inputs
```

- **Render optional `matplotlib` figures** (requires `pip install matplotlib`; uses system Serif fonts by default, or a custom `.ttf` via `VISUOSELF_FONT_PATH`):

```shell
pip install matplotlib
python3 analysis/reproduce_tables.py --plot-figures
python3 analysis/plot_paper_figures.py
```

## Scene numbering note

The paper orders the three scenes by their available cues (`S1` delayed response, `S2` step-wise correspondence, `S3` mapping stability), while the frozen dataset files and stored identifiers use the original numbering:

| Paper | Stored scene | Scenario identifier |
|---|---|---|
| **S1** | Scene 3 | `scene3_dyad_causal_identification` |
| **S2** | Scene 1 | `scene1_single_command_causality` |
| **S3** | Scene 2 | `scene2_single_scrambled_stability` |

## Script inventory

| File | Role |
|---|---|
| `reproduce_tables.py` | End-to-end offline runner for all analysis steps |
| `summarize_logic_audit_paper.py` | Verifies original evaluations and structured logic audits |
| `summarize_simulation_paper.py` | Simulation accuracy, PTC/PTC4, format tests, nuisance slices, and qualitative cases |
| `summarize_realworld_paper.py` | Real-robot UR5 evaluation statistics and paired bootstrap intervals |
| `summarize_experiment_main.py` | Compact main-paper results table and ledger |
| `summarize_supplementary.py` | Control conditions, single-rater human baseline, and external capability comparison |
| `summarize_physical_supplement.py` | Extended physical-robot timing, bias, and sim-vs-real tables |
| `summarize_audit_anatomy.py` | Item-level structured audit error anatomy |
| `summarize_appendix_extras.py` | Factor specifications, budget/inventory, response length, and robustness tables |
| `plot_paper_figures.py` | Optional `matplotlib` figure generator for the main paper |
| `data/external_benchmarks.csv` | Published external benchmark scores (see `data/README.md`) |
