#!/usr/bin/env python3
"""Reproduce all VisuoSelf paper statistics and LaTeX tables offline from saved responses.

No model API is called, no GPU is needed, and matplotlib/local fonts are skipped by default.

Examples:
    python3 analysis/reproduce_tables.py
    python3 analysis/reproduce_tables.py --only audit,simulation,realworld,main
    python3 analysis/reproduce_tables.py --archives-dir ./hf_release/archives
    python3 analysis/reproduce_tables.py --verify-inputs --plot-figures
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

from _paths import ANALYSIS_DIR, OUTPUT_ROOT, PROJECT

STEPS = (
    "audit",
    "simulation",
    "realworld",
    "main",
    "supplementary",
    "physical",
    "anatomy",
    "extras",
)
EXPECTED_DIFF = {
    "artifact_inventory.tex": "counts the full image archives if present",
    "logic_audit_results.json": "multimodal_inputs_recomputed depends on --verify-inputs",
}
RELABELED = {
    "logic_audit_coverage.tex",
    "logic_audit_scenes.tex",
    "simulation_accuracy_cells.tex",
    "simulation_ptc_cells.tex",
    "simulation_recall_cells.tex",
    "realworld_cells.tex",
    "realworld_results.tex",
}
IGNORE_KEYS = {"multimodal_inputs_recomputed", "inventory"}
REL_TOL = 1e-9
ABS_TOL = 1e-12


def unpack_archives(archives_dir: Path) -> None:
    """Unpack responses.tar.xz and records.tar.xz into the repository root if needed."""
    has_results = (PROJECT / "results" / "offline").exists()
    has_records = any((PROJECT / "datasets").rglob("episode.json")) if (PROJECT / "datasets").exists() else False
    if has_results and has_records:
        return
    for name in ("responses.tar.xz", "records.tar.xz"):
        archive = archives_dir / name
        if not archive.is_file():
            continue
        print(f"Unpacking {archive} ...", flush=True)
        with tarfile.open(archive) as tf:
            members = tf.getmembers()
            # Support archives whose entries start with either "VisuoSelf/..." or "results/..."/"datasets/..."
            for member in members:
                parts = Path(member.name).parts
                if parts and parts[0] == "VisuoSelf":
                    member.name = str(Path(*parts[1:])) if len(parts) > 1 else "."
            tf.extractall(PROJECT, members=members, filter="data")


def run_step(cmd: list[str], env: dict[str, str]) -> None:
    print("  $", " ".join(cmd), flush=True)
    result = subprocess.run(cmd, cwd=PROJECT, env=env, capture_output=True, text=True)
    if result.returncode != 0:
        if result.stdout:
            print(result.stdout[-2000:])
        if result.stderr:
            print(result.stderr[-3000:], file=sys.stderr)
        raise SystemExit(f"Step failed ({result.returncode}): {' '.join(cmd)}")
    if result.stdout.strip():
        for line in result.stdout.strip().splitlines()[-4:]:
            print("   ", line, flush=True)


def table_lines(path: Path) -> list[str]:
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if not line.startswith("%")]
    return [line.replace("[!t]", "[t]") for line in lines]


def close(x, y) -> bool:
    if isinstance(x, dict) and isinstance(y, dict):
        return set(x) - IGNORE_KEYS == set(y) - IGNORE_KEYS and all(
            close(x[k], y[k]) for k in x if k not in IGNORE_KEYS
        )
    if isinstance(x, list) and isinstance(y, list):
        return len(x) == len(y) and all(close(a, b) for a, b in zip(x, y))
    if isinstance(x, (int, float)) and isinstance(y, (int, float)) and not isinstance(x, bool):
        return abs(x - y) <= ABS_TOL + REL_TOL * max(abs(x), abs(y))
    return x == y


def same_file(a: Path, b: Path) -> bool:
    if a.suffix == ".json":
        return close(json.loads(a.read_text(encoding="utf-8")), json.loads(b.read_text(encoding="utf-8")))
    if a.suffix == ".csv":
        with a.open(encoding="utf-8") as fa, b.open(encoding="utf-8") as fb:
            ra, rb = list(csv.reader(fa)), list(csv.reader(fb))

        def cell_close(x: str, y: str) -> bool:
            try:
                return abs(float(x) - float(y)) <= ABS_TOL + REL_TOL * max(abs(float(x)), abs(float(y)))
            except ValueError:
                return x == y

        return len(ra) == len(rb) and all(
            len(p) == len(q) and all(cell_close(x, y) for x, y in zip(p, q))
            for p, q in zip(ra, rb)
        )
    return table_lines(a) == table_lines(b)


def compare_outputs(out_dir: Path, compare_dir: Path) -> int:
    ref_tables = compare_dir / "tables"
    ref_artifacts = compare_dir / "artifacts"
    if not ref_artifacts.exists():
        ref_artifacts = compare_dir / "analysis"

    pairs: list[tuple[Path, Path]] = []
    for gen in sorted((out_dir / "tables").glob("*.tex")):
        ref = ref_tables / gen.name
        if ref.exists():
            pairs.append((gen, ref))
    for gen in sorted((out_dir / "artifacts").glob("*")):
        if gen.suffix in (".json", ".csv"):
            ref = ref_artifacts / gen.name
            if ref.exists():
                pairs.append((gen, ref))

    ok, skipped, relabeled, bad = 0, [], [], []
    for gen, ref in pairs:
        if gen.name in EXPECTED_DIFF:
            skipped.append(gen.name)
        elif gen.name in RELABELED:
            relabeled.append(gen.name)
        elif same_file(gen, ref):
            ok += 1
        else:
            bad.append(gen.name)

    print(f"\nComparison against {compare_dir}: {ok} files identical", flush=True)
    if skipped:
        print("  skipped (archive/flag dependent):", ", ".join(skipped))
    if relabeled:
        print("  skipped TeX relabeling (verified via CSV/JSON):", ", ".join(relabeled))
    if bad:
        print("  MISMATCH:", ", ".join(bad))
        return 1
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--only",
        default=",".join(STEPS),
        help="Comma-separated subset of steps: " + ", ".join(STEPS),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=OUTPUT_ROOT,
        help="Output directory for generated artifacts, tables, and optional figures (default: analysis/outputs).",
    )
    parser.add_argument(
        "--archives-dir",
        type=Path,
        default=None,
        help="Optional directory containing responses.tar.xz and records.tar.xz to unpack first.",
    )
    parser.add_argument(
        "--verify-inputs",
        action="store_true",
        help="Recompute SHA-256 hashes of all multimodal inputs from the full image archives.",
    )
    parser.add_argument(
        "--plot-figures",
        action="store_true",
        help="Also render optional matplotlib figures (skipped by default).",
    )
    parser.add_argument(
        "--compare-dir",
        type=Path,
        default=None,
        help="Optional reference directory containing shipped tables/ and artifacts/ (or analysis/) to diff against.",
    )
    args = parser.parse_args()

    requested = [s.strip() for s in args.only.split(",") if s.strip()]
    unknown = [s for s in requested if s not in STEPS]
    if unknown:
        parser.error(f"Unknown step(s): {', '.join(unknown)}. Valid steps: {', '.join(STEPS)}")

    if args.archives_dir is not None:
        unpack_archives(args.archives_dir.resolve())

    out_dir = args.out_dir.resolve()
    tables_dir = out_dir / "tables"
    figures_dir = out_dir / "figures"
    (out_dir / "artifacts").mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    env["VISUOSELF_ANALYSIS_OUT"] = str(out_dir)
    if args.plot_figures:
        env["VISUOSELF_PLOT_FIGURES"] = "1"
        env.pop("VISUOSELF_SKIP_FIGURES", None)
    else:
        env["VISUOSELF_SKIP_FIGURES"] = "1"
        env.pop("VISUOSELF_PLOT_FIGURES", None)

    py = sys.executable

    for step in requested:
        print(f"[{step}]", flush=True)
        if step == "audit":
            cmd = [py, str(ANALYSIS_DIR / "summarize_logic_audit_paper.py")]
            if args.verify_inputs:
                cmd.append("--verify-inputs")
            run_step(cmd, env)
        elif step == "simulation":
            cmd = [py, str(ANALYSIS_DIR / "summarize_simulation_paper.py")]
            if args.verify_inputs:
                cmd.append("--require-verified-inputs")
            if args.plot_figures:
                cmd.append("--plot-figures")
            run_step(cmd, env)
        elif step == "realworld":
            cmd = [py, str(ANALYSIS_DIR / "summarize_realworld_paper.py")]
            if args.verify_inputs:
                cmd.append("--verify-inputs")
            run_step(cmd, env)
        elif step == "main":
            cmd = [py, str(ANALYSIS_DIR / "summarize_experiment_main.py")]
            if args.verify_inputs:
                cmd.append("--require-verified-inputs")
            if args.plot_figures:
                cmd.append("--plot-figures")
            run_step(cmd, env)
        elif step == "supplementary":
            run_step(
                [py, str(ANALYSIS_DIR / "summarize_supplementary.py"), "--out-dir", str(tables_dir)],
                env,
            )
        elif step == "physical":
            run_step(
                [
                    py,
                    str(ANALYSIS_DIR / "summarize_physical_supplement.py"),
                    "--out-dir",
                    str(tables_dir),
                    "--figure-dir",
                    str(figures_dir / "physical_panels"),
                ],
                env,
            )
        elif step == "anatomy":
            run_step(
                [py, str(ANALYSIS_DIR / "summarize_audit_anatomy.py"), "--out-dir", str(tables_dir)],
                env,
            )
        elif step == "extras":
            run_step(
                [
                    py,
                    str(ANALYSIS_DIR / "summarize_appendix_extras.py"),
                    "--out-dir",
                    str(tables_dir),
                    "--figure-dir",
                    str(figures_dir / "appendix_panels"),
                ],
                env,
            )

    n_tex = len(list(tables_dir.glob("*.tex")))
    n_art = len(list((out_dir / "artifacts").glob("*")))
    print(f"\nDone. Wrote {n_tex} LaTeX tables and {n_art} analysis files under {out_dir}", flush=True)

    if args.compare_dir is not None:
        sys.exit(compare_outputs(out_dir, args.compare_dir.resolve()))


if __name__ == "__main__":
    main()
