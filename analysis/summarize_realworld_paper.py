#!/usr/bin/env python3
"""Validate frozen UR5 results and generate the paper's physical-robot tables.

Run from the VisuoSelf repository root:
    python3 analysis/summarize_realworld_paper.py --verify-inputs

No model API or robot is accessed. Bootstrap draws retain both conditions and
all three difficulty levels of each base nuisance pair, independently within
each scene. The same draws are used for every model and reported metric.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


from _paths import ARTIFACTS_DIR, PROJECT, TABLES_DIR, repo_rel

VISUOSELF = PROJECT
DATASET = VISUOSELF / "datasets/datasets_realworld/ur5_real_v1"
RESULTS = VISUOSELF / "results/realworld/ur5_real_v1"
PROTOCOL = "realworld_eval_v1_compatible"
MODELS = {
    "gpt-5.6-sol": "GPT-5.6-Sol",
    "claude-opus-5": "Claude Opus 5",
    "gemini-2.5-pro": "Gemini 2.5 Pro",
    "Qwen/Qwen3-VL-32B-Thinking": "Qwen3-VL-32B-Thinking",
    "glm-5v-turbo": "GLM-5V-Turbo",
}
SCENES = (1, 2, 3)
LEVELS = (1, 2, 3)
METRICS = ("accuracy", "self_recall", "nonself_recall", "self_attribution_rate")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_verified_results(verify_inputs: bool):
    metadata = json.loads((DATASET / "metadata.json").read_text())
    manifest = [json.loads(line) for line in (DATASET / "manifest.jsonl").read_text().splitlines() if line]
    assert metadata["dataset_kind"] == "real_robot_frozen"
    assert metadata["completed_episodes"] == metadata["planned_episodes"] == len(manifest) == 108
    assert metadata["test_types"] == ["judgment"]
    records = {}
    summaries = {}
    for summary in manifest:
        path = DATASET / summary["record_path"]
        assert sha256(path) == summary["record_sha256"], path
        record = json.loads(path.read_text())
        episode = record["episode_id"]
        assert episode not in records
        records[episode], summaries[episode] = record, summary
    counts = Counter((r["scene"], r["difficulty_level"], r["target_present"]) for r in records.values())
    assert counts == Counter({(s, l, present): 6 for s in SCENES for l in LEVELS for present in (True, False)})

    sys.path.insert(0, str(VISUOSELF))
    from source.logic_audit import expected_logic_audit
    from source.agent import parse_choice

    for record in records.values():
        actual = expected_logic_audit(record)["candidates"][1]
        scene, level, present = record["scene"], record["difficulty_level"], record["target_present"]
        if scene == 1:
            actual = actual.count("mismatch")
            wanted = 0 if present else {1: 8, 2: 6, 3: 4}[level]
        elif scene == 2:
            wanted = ["same"] * 4 if present else {
                1: ["same", "different", "different", "different"],
                2: ["same", "same", "different", "different"],
                3: ["same", "same", "same", "different"],
            }[level]
        else:
            wanted = 0 if present else {1: 3, 2: 2, 3: 1}[level]
        assert actual == wanted, record["episode_id"]
        assert all(all(step["action_results"].values()) for step in record["steps"])

    results = defaultdict(dict)
    input_hashes = defaultdict(set)
    source_hashes = []
    for path in sorted(RESULTS.rglob("*.json")):
        result = json.loads(path.read_text())
        if "episode_id" not in result:
            continue
        assert "retry_of_result_sha256" not in result, path
        assert result["evaluation_protocol_version"] == PROTOCOL, path
        assert result["dataset_content_sha256"] == metadata["content_sha256"], path
        model, episode = result["model"], result["episode_id"]
        assert model in MODELS and episode in records and episode not in results[model], path
        record, summary = records[episode], summaries[episode]
        assert result["source_record_sha256"] == summary["record_sha256"], path
        for key in ("episode_signature", "nuisance_pair_id", "nuisance_signature",
                    "scene", "difficulty_level", "target_present", "answer_index", "answer_options"):
            assert result[key] == record[key], (path, key)
        assert result["max_image_history"] == -1
        assert result["image_detail"] == "high"
        assert result["generation_parameters"] == {"max_completion_tokens": 8192}
        assert result["decoding_profile"] == "compatible"
        choice = result["choice"]
        assert parse_choice(result["response_text"]) == choice, path
        assert result["system_message_sha256"] == hashlib.sha256(result["system_message"].encode()).hexdigest(), path
        valid = isinstance(choice, int) and 1 <= choice <= 2
        assert result["valid"] == valid, path
        assert result["correct"] == (choice == record["answer_index"]), path
        result["predicted_self"] = record["answer_options"][choice - 1].lower().startswith("yes") if valid else None
        results[model][episode] = result
        input_hashes[episode].add(result["input_content_sha256"])
        source_hashes.append({"path": repo_rel(path), "sha256": sha256(path)})
    assert set(results) == set(MODELS)
    assert all(set(model_results) == set(records) for model_results in results.values())
    assert all(len(values) == 1 for values in input_hashes.values())
    assert len({r["system_message_sha256"] for rs in results.values() for r in rs.values()}) == 1

    if verify_inputs:
        from scripts.evaluate_realworld import build_episode_content, validate_realworld_dataset
        from scripts.evaluate_dataset import content_sha256
        validation = validate_realworld_dataset(DATASET, verify_checksums=True)
        assert validation["valid"], validation["errors"]
        for index, (episode, record) in enumerate(sorted(records.items()), 1):
            content = build_episode_content(record, -1, DATASET)
            assert content_sha256(content) in input_hashes[episode], episode
            if index % 36 == 0:
                print(f"Verified frozen multimodal inputs: {index}/108", flush=True)
        del content
    return metadata, records, results, source_hashes


def estimates(records, results, samples: int, seed: int):
    pair_ids = {s: sorted({r["nuisance_pair_id"] for r in records.values() if r["scene"] == s}) for s in SCENES}
    assert all(len(ids) == 6 for ids in pair_ids.values())
    rng = np.random.default_rng(seed)
    draws = {s: rng.integers(0, 6, size=(samples, 6)) for s in SCENES}
    rows = []
    for model, model_results in results.items():
        # Arrays: scene x base pair x difficulty x self/non-self x metric.
        values = np.zeros((3, 6, 3, 2, len(METRICS)), dtype=float)
        validity = np.zeros((3, 6, 3, 2), dtype=float)
        for result in model_results.values():
            s, l = result["scene"] - 1, result["difficulty_level"] - 1
            p = pair_ids[s + 1].index(result["nuisance_pair_id"])
            c = 0 if result["target_present"] else 1
            validity[s, p, l, c] = result["valid"]
            values[s, p, l, c, 0] = result["correct"]
            values[s, p, l, c, 1] = result["correct"] if c == 0 else 0
            values[s, p, l, c, 2] = result["correct"] if c == 1 else 0
            values[s, p, l, c, 3] = bool(result["predicted_self"])
        groups = [("overall", None, None)]
        groups += [("scene", s, None) for s in SCENES]
        groups += [("level", None, l) for l in LEVELS]
        groups += [("cell", s, l) for s in SCENES for l in LEVELS]
        for scope, scene, level in groups:
            scene_indices = [scene - 1] if scene else [0, 1, 2]
            level_indices = [level - 1] if level else [0, 1, 2]
            original_parts, bootstrap_parts = [], []
            for s in scene_indices:
                part = values[s][:, level_indices, :, :]
                original_parts.append(part.mean(axis=(0, 1, 2)))
                bootstrap_parts.append(part[draws[s + 1]].mean(axis=(1, 2, 3)))
            point = np.mean(original_parts, axis=0)
            boot = np.mean(bootstrap_parts, axis=0)
            # Recalls use only the corresponding class, not both conditions.
            point[1:3] *= 2
            boot[:, 1:3] *= 2
            valid_part = validity[scene_indices][:, :, level_indices, :]
            # Self-attribution is defined among valid answers. The frozen
            # physical snapshot has no invalid output; verify before reporting.
            assert np.all(valid_part == 1), "Update valid-answer attribution estimator before reporting invalid outputs"
            ci = np.quantile(boot, [0.025, 0.975], axis=0)
            row = {"model": model, "display_name": MODELS[model], "scope": scope,
                   "scene": scene, "level": level,
                   "episodes": len(scene_indices) * 6 * len(level_indices) * 2,
                   "base_pairs": len(scene_indices) * 6, "invalid_count": 0}
            for k, metric in enumerate(METRICS):
                row[metric] = float(point[k])
                row[metric + "_ci95"] = ci[:, k].tolist()
            rows.append(row)
    return rows


def pct(value):
    return f"{100 * value:.1f}"


def write_tables(rows):
    table_dir = TABLES_DIR
    table_dir.mkdir(exist_ok=True)
    index = {(r["model"], r["scope"], r["scene"], r["level"]): r for r in rows}
    lines = [
        "% Generated by analysis/summarize_realworld_paper.py; do not edit values by hand.",
        r"\begin{table*}[t]",
        r"  \caption{\textbf{Self-attribution on physical UR5 recordings.} All five models",
        r"  evaluate the same $108$ balanced judgment episodes. S1--S3 are scene",
        r"  accuracies averaged over difficulty. Overall accuracy equals balanced",
        r"  accuracy; brackets give marginal $95\%$ scene-stratified base-pair",
        r"  bootstrap intervals. Self/non-self recall use $54$ episodes per class.",
        r"  Self attribution is the percentage of valid answers that label the arm self.}",
        r"  \label{tab:realworld-results}",
        r"  \centering\small",
        r"  \setlength{\tabcolsep}{3pt}",
        r"  \renewcommand{\arraystretch}{1.12}",
        r"  \begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrcrrr}",
        r"    \toprule",
        r"    Model & S1 & S2 & S3 & Overall [95\% CI] & Self & Non-self & Self attr. \\",
        r"    \midrule",
    ]
    for model, name in MODELS.items():
        total = index[(model, "overall", None, None)]
        scene_scores = [pct(index[(model, "scene", s, None)]["accuracy"]) for s in SCENES]
        low, high = total["accuracy_ci95"]
        overall = f"{pct(total['accuracy'])} [{pct(low)}, {pct(high)}]"
        values = [name, *scene_scores, overall, pct(total["self_recall"]),
                  pct(total["nonself_recall"]), pct(total["self_attribution_rate"])]
        lines.append("    " + " & ".join(values) + r" \\")
    lines += [r"    \bottomrule", r"  \end{tabular*}", r"\end{table*}", ""]
    (table_dir / "realworld_results.tex").write_text("\n".join(lines))

    lines = [
        "% Generated by analysis/summarize_realworld_paper.py; do not edit values by hand.",
        r"\begin{table*}[t]",
        r"  \caption{\textbf{Complete physical-robot results by scene and difficulty.}",
        r"  Each cell contains $12$ judgment episodes: six self and six non-self.",
        r"  Acc., S, and N denote accuracy, self recall, and non-self recall (\%).",
        r"  Invalid outputs count as incorrect; none occurred in these $540$ evaluations.}",
        r"  \label{tab:realworld-cells}",
        r"  \centering\footnotesize",
        r"  \setlength{\tabcolsep}{3pt}",
        r"  \renewcommand{\arraystretch}{1.10}",
        r"  \begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lc*{9}{r}}",
        r"    \toprule",
        r"    & & \multicolumn{3}{c}{Easy} & \multicolumn{3}{c}{Medium} & \multicolumn{3}{c}{Hard} \\",
        r"    \cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}",
        r"    Model & Scene & Acc. & S & N & Acc. & S & N & Acc. & S & N \\",
        r"    \midrule",
    ]
    for mi, (model, name) in enumerate(MODELS.items()):
        if mi:
            lines.append(r"    \addlinespace[3pt]")
        for scene in SCENES:
            values = [name if scene == 1 else "", f"S{scene}"]
            for level in LEVELS:
                row = index[(model, "cell", scene, level)]
                values += [pct(row[k]) for k in METRICS[:3]]
            lines.append("    " + " & ".join(values) + r" \\")
    lines += [r"    \bottomrule", r"  \end{tabular*}", r"\end{table*}", ""]
    (table_dir / "realworld_cells.tex").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-inputs", action="store_true")
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if args.bootstrap_samples < 1000:
        parser.error("Use at least 1000 bootstrap samples")
    metadata, records, results, source_hashes = read_verified_results(args.verify_inputs)
    rows = estimates(records, results, args.bootstrap_samples, args.seed)
    analysis_dir = ARTIFACTS_DIR
    analysis_dir.mkdir(exist_ok=True)
    report = {
        "dataset_name": metadata["dataset_name"], "dataset_content_sha256": metadata["content_sha256"],
        "evaluation_protocol": PROTOCOL, "models": MODELS,
        "episodes_per_model": len(records), "steps_per_model": sum(len(r["steps"]) for r in records.values()),
        "bootstrap": {"samples": args.bootstrap_samples, "seed": args.seed,
                      "unit": "base_nuisance_pair", "scene_stratified": True,
                      "base_pairs_per_scene": 6, "retain_difficulty_levels": True,
                      "shared_draws_across_models": True, "interval": "marginal_percentile_95"},
        "multimodal_inputs_recomputed": args.verify_inputs,
        "model_evaluation_dates": {m: [min(r["evaluated_at"] for r in rs.values()),
                                        max(r["evaluated_at"] for r in rs.values())] for m, rs in results.items()},
        "recording_date_range": [min(r["collected_at"] for r in records.values()),
                                 max(r["collected_at"] for r in records.values())],
        "collection_exclusions": {"excluded_episodes": 0,
                                  "source": "Author confirmation on 2026-10-11; not inferred from recording counts"},
        "results": rows, "source_result_files": source_hashes,
    }
    (analysis_dir / "realworld_results.json").write_text(json.dumps(report, indent=2) + "\n")
    with (analysis_dir / "realworld_results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_tables(rows)
    for row in rows:
        if row["scope"] == "overall":
            print(row["display_name"], "accuracy", pct(row["accuracy"]), "CI",
                  [pct(v) for v in row["accuracy_ci95"]], "S/N",
                  pct(row["self_recall"]), pct(row["nonself_recall"]), flush=True)
    print("Saved two LaTeX tables and the JSON/CSV analysis artifacts.")


if __name__ == "__main__":
    main()
