#!/usr/bin/env python3
"""Reproduce appendix tables from saved VisuoSelf results without API calls."""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import correlation, mean

import numpy as np


from _paths import ARTIFACTS_DIR, DATA_DIR, PROJECT
DATASET = "visuoself_diverse_v7"
RESULTS = PROJECT / "results"
ORIGINAL = "eval_v4_compatible"
SCENE = {3: "S1", 1: "S2", 2: "S3"}
SCOPES = ("All", *SCENE.values())
CONTROLS = {
    "shuffled_commands": "choice",
    "vision_only": "choice",
    "neutral_wording": "judgment",
    "reversed_options": "judgment",
}
MODELS = (
    "gpt-5.6-sol", "claude-opus-5", "gemini-2.5-flash", "glm-5v-turbo",
    "Qwen/Qwen3-VL-32B-Thinking",
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def original_result(episode, model):
    return read_json(
        RESULTS / "offline" / DATASET / "difficulty_level2" / episode["test_type"]
        / model.replace("/", "-") / ORIGINAL / episode["scenario"]
        / f"{episode['episode_id']}.json"
    )


def check_result(result, episode, dataset_hash):
    assert result["dataset_content_sha256"] == dataset_hash
    assert result["difficulty_level"] == 2
    for field in ("episode_id", "episode_signature", "scene", "scenario", "test_type",
                  "nuisance_pair_id", "target_present", "answer_index"):
        assert result[field] == episode[field], (episode["episode_id"], field)
    assert result["valid"] == (result["choice"] in (1, 2))
    assert result["correct"] == (result["valid"] and result["choice"] == episode["answer_index"])


def percent(num, denom):
    return f"{100 * num / denom:.1f}"


def accuracy(rows):
    return percent(sum(r["correct"] for r in rows), len(rows))


def invalid_rate(rows):
    return percent(sum(not r["valid"] for r in rows), len(rows))


def asserts_self(row):
    option = row["choice"] - 1
    if "option_asserts_self" in row:
        return row["option_asserts_self"][option]
    return row["answer_options"][option].startswith("yes,")


def judgment_metrics(rows):
    valid = [r for r in rows if r["valid"]]
    self_choices = sum(map(asserts_self, valid))
    recalls = [accuracy([r for r in rows if r["target_present"] == target]) for target in (True, False)]
    return [accuracy(rows), percent(self_choices, len(valid)) if valid else "--", *recalls,
            invalid_rate(rows)]


def write_table(path, label, caption, columns, header, rows):
    lines = [r"\begin{table*}[!t]", r"\centering", rf"\caption{{{caption}}}",
             rf"\label{{{label}}}", r"\footnotesize", r"\setlength{\tabcolsep}{3.5pt}",
             rf"\begin{{tabular}}{{{columns}}}", r"\toprule", *header, r"\midrule"]
    for row in rows:
        lines.append(r"\addlinespace" if row is None else " & ".join(row) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])
    with path.open("a", encoding="utf-8") as file:
        file.write("\n".join(lines))


def control_rows(manifest, dataset_hash, model_names):
    store = RESULTS / "controls" / DATASET
    subset = read_json(store / "subset.json")
    assert subset["level"] == 2 and subset["dataset_content_sha256"] == dataset_hash
    pairs = set(subset["nuisance_pair_ids"])
    assert len(pairs) == 54
    by_format = defaultdict(list)
    candidates = defaultdict(set)
    for episode in manifest.values():
        cell = (episode["scene"], episode["environment_template"], episode["arm_type"], episode["camera_view"])
        pair = episode["nuisance_pair_id"]
        candidates[cell].add(pair)
        if pair in pairs:
            by_format[episode["test_type"]].append(episode)
    assert len(candidates) == 54

    def salted_hash(pair):
        return hashlib.sha256(f"visuoself-controls-v1:{pair}".encode("utf-8")).hexdigest()

    assert pairs == {min(cell, key=salted_hash) for cell in candidates.values()}

    rng = np.random.default_rng(2026)
    draws = {scene: rng.integers(0, 18, size=(5000, 18)) for scene in SCENE.values()}
    tables = {k: [] for k in ("choice", "neutral_wording", "reversed_options")}
    for model in MODELS:
        base = {episode["episode_id"]: original_result(episode, model)
                for episodes in by_format.values() for episode in episodes}
        collected = {}
        for condition, task in CONTROLS.items():
            groups = defaultdict(list)
            protocol = f"{ORIGINAL}_control_{condition}_v1"
            directory = store / condition / "difficulty_level2" / task / model.replace("/", "-") / protocol
            assert len(list(directory.glob("*/*.json"))) == len(by_format[task]) == 108
            for ep in by_format[task]:
                id_ = ep["episode_id"]
                original = base[id_]
                control = read_json(directory / ep["scenario"] / f"{id_}.json")
                for row in (original, control):
                    check_result(row, ep, dataset_hash)
                    assert row["model"] == model
                assert control["baseline_episode_id"] == id_ and control["control_condition"] == condition
                assert control["evaluation_protocol_version"] == protocol
                assert original["evaluation_protocol_version"] == ORIGINAL
                for field in ("generation_parameters", "image_detail"):
                    assert control[field] == original[field]
                if task == "judgment":
                    assert control["option_asserts_self"] == [s.startswith("yes,") for s in original["answer_options"]]
                else:
                    assert control["answer_options"] == original["answer_options"]
                groups[SCENE[ep["scene"]]].append((original, control))
            boot = {}
            for scene, records in groups.items():
                paired = defaultdict(list)
                for original, control in records:
                    paired[original["nuisance_pair_id"]].append(int(control["correct"]) - int(original["correct"]))
                assert sorted(map(len, paired.values())) == [2] * 18
                deltas = np.array([sum(paired[pair]) / 2 for pair in sorted(paired)])
                boot[scene] = deltas[draws[scene]].mean(axis=1)
            groups["All"] = [item for scene in SCENE.values() for item in groups[scene]]
            boot["All"] = np.mean(list(boot.values()), axis=0)
            collected[condition] = {}
            for scope in SCOPES:
                refs, controls = zip(*groups[scope])
                delta = sum(int(c["correct"]) - int(b["correct"]) for b, c in groups[scope]) / len(refs)
                low, high = np.percentile(boot[scope] * 100, [2.5, 97.5])
                interval = rf"${delta * 100:+.1f}\,[{low:.1f},\,{high:.1f}]$"
                collected[condition][scope] = (refs, controls, interval)

        for scope in SCOPES:
            label = model_names[model] if scope == "All" else ""
            refs, shuffle, shuffle_ci = collected["shuffled_commands"][scope]
            _, vision, vision_ci = collected["vision_only"][scope]
            tables["choice"].append([label, scope, accuracy(refs), invalid_rate(refs), accuracy(shuffle),
                                     invalid_rate(shuffle), shuffle_ci, accuracy(vision), invalid_rate(vision), vision_ci])
            for condition in ("neutral_wording", "reversed_options"):
                refs, controls, interval = collected[condition][scope]
                tables[condition].append([label, scope, *judgment_metrics(refs),
                                          *judgment_metrics(controls), interval])
        for rows in tables.values():
            rows.append(None)
    return {key: rows[:-1] for key, rows in tables.items()}


def human_rows(manifest, dataset_hash, model_names):
    directory, = (RESULTS / "human" / DATASET).glob("*/human_eval_v1")
    plan = read_json(directory / "plan.json")
    trials = [read_json(path) for path in directory.glob("responses/*/*/*/*.json")]
    trials.sort(key=lambda trial: trial["trial_order"])
    assert plan["dataset_content_sha256"] == dataset_hash
    assert plan["random_seed"] == 0 and plan["session_size"] == 36
    assert [trial["episode_id"] for trial in trials] == plan["episode_ids"]
    human_pairs = {trial["nuisance_pair_id"] for trial in trials}
    assert len(human_pairs) == len(trials) == 108
    control_subset = read_json(RESULTS / "controls" / DATASET / "subset.json")
    assert set(control_subset["nuisance_pair_ids"]) <= human_pairs
    nuisance_counts = Counter((r["scene"], r["environment_template"], r["arm_type"], r["camera_view"]) for r in trials)
    assert len(nuisance_counts) == 54 and set(nuisance_counts.values()) == {2}
    assert Counter((trial["scene"], trial["test_type"]) for trial in trials) == {
        (scene, task): 18 for scene in SCENE for task in ("choice", "judgment")
    }
    label_counts = Counter((r["scene"], r["test_type"], r["answer_index"] if r["test_type"] == "choice"
                            else r["target_present"]) for r in trials)
    assert len(label_counts) == 12 and set(label_counts.values()) == {9}
    for trial in trials:
        check_result(trial, manifest[trial["episode_id"]], dataset_hash)
        assert trial["plan_id"] == plan["plan_id"] and trial["valid"]

    def counts(results, task):
        groups = {s: [r for r in results if r["test_type"] == task and SCENE[r["scene"]] == s]
                  for s in SCENE.values()}
        groups["All"] = [r for group in groups.values() for r in group]
        return [f"{sum(r['correct'] for r in groups[s])}/{len(groups[s])}"
                for s in (*SCENE.values(), "All")]

    rows = [["Human (one rater)", *counts(trials, "choice"), *counts(trials, "judgment"),
             *judgment_metrics([r for r in trials if r["test_type"] == "judgment"])[2:4]], None]
    for model, label in model_names.items():
        results = [original_result(trial, model) for trial in trials]
        for result, trial in zip(results, trials):
            check_result(result, manifest[trial["episode_id"]], dataset_hash)
            assert result["model"] == model
        rows.append([label, *counts(results, "choice"), *counts(results, "judgment"),
                     *judgment_metrics([r for r in results if r["test_type"] == "judgment"])[2:4]])
    return rows


def capability_rows(simulation):
    source_labels = {
        "Qwen3-VL-8B-Thinking": r"\hyperlink{supp-source-qwen}{Qwen, T4}",
        "Qwen3-VL-32B-Thinking": r"\hyperlink{supp-source-qwen}{Qwen, T3}",
        "Gemini 2.5 Flash": r"\hyperlink{supp-source-qwen}{Qwen, T3}",
        "Gemini 2.5 Pro": r"\hyperlink{supp-source-qwen}{Qwen, T2}",
        "Kimi K2.5": r"\hyperlink{supp-source-kimi}{Kimi, T4}",
        "Intern-S1": r"\hyperlink{supp-source-intern}{Intern, T2}",
        "Intern-S1-Mini": r"\hyperlink{supp-source-intern}{Intern, T5}",
        "GLM-4.6V": r"\hyperlink{supp-source-glm}{GLM, T2}",
    }
    overall = {r["display_name"]: r for r in simulation["ptc"] if r["scope"] == "overall"}
    rows, x, y = [], [], []
    with (DATA_DIR / "external_benchmarks.csv").open(encoding="utf-8") as file:
        for item in csv.DictReader(file):
            name = item["model"]
            scores = [item[key] for key in ("MMMU", "MathVista_mini", "MathVision", "external_mean")]
            ptc = overall[name]
            num, den = ptc["triplets_correct"], ptc["triplets"]
            assert den == 1296 and abs(float(item["visuoself_ptc"]) - 100 * num / den) < 0.0051
            assert abs(float(scores[-1]) - sum(map(float, scores[:3])) / 3) < 0.0051
            assert float(scores[-1]) > 100 * num / den
            rows.append([name, *scores, f"{num}/{den:,}", f"{100 * num / den:.2f}", source_labels[name]])
            x.append(float(scores[-1]))
            y.append(num)
    def rank(values):
        sorted_values = sorted(values)
        return [mean(i for i, other in enumerate(sorted_values, 1) if value == other) for value in values]

    print(f"External capability vs PTC: n={len(rows)}, tied-rank Spearman rho={correlation(rank(x), rank(y)):.6f}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True, type=Path, help="Directory for generated appendix tables.")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    dataset = PROJECT / "datasets" / DATASET
    metadata = read_json(dataset / "metadata.json")
    dataset_hash = metadata["content_sha256"]
    with (dataset / "manifest.jsonl").open(encoding="utf-8") as file:
        manifest = {r["episode_id"]: r for r in map(json.loads, file) if r["difficulty_level"] == 2}
    simulation = read_json(ARTIFACTS_DIR / "simulation_results.json")
    assert simulation["dataset_content_sha256"] == dataset_hash
    models = simulation["models"]

    controls = control_rows(manifest, dataset_hash, models)
    human = human_rows(manifest, dataset_hash, models)
    capability = capability_rows(simulation)
    for name in ("control_choice", "control_judgment", "human", "capability"):
        (args.out_dir / f"supp_{name}.tex").write_text("% Generated by summarize_supplementary.py\n", encoding="utf-8")

    write_table(args.out_dir / "supp_control_choice.tex", "tab:supp-control-choice",
                r"\textbf{Choice controls on matched level-2 episodes.} A is accuracy, Inv. the invalid-response percentage, and $\Delta$ the accuracy change from Original in points, with a paired $95\%$ interval. Scene rows use $36$ episodes per condition and All rows use $108$.",
                "@{}llrr rrl rrl@{}",
                [r" & & \multicolumn{2}{c}{Original} & \multicolumn{3}{c}{Shuffled commands} & \multicolumn{3}{c}{Vision only} \\",
                 r"\cmidrule(lr){3-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
                 r"Model & Scope & A & Inv. & A & Inv. & $\Delta$ [$95\%$] & A & Inv. & $\Delta$ [$95\%$] \\"], controls["choice"])
    for condition, label in [("neutral_wording", "Neutral wording"), ("reversed_options", "Reversed yes/no wording")]:
        caption = (rf"\textbf{{Judgment control: {label.lower()}.}} A is accuracy, S is semantic self "
                   r"selection among valid answers, $R_+$ and $R_-$ are self and non-self recall, and Inv. "
                   r"is the invalid-response rate. All rates are percentages. $\Delta$ is the accuracy change in percentage points with a paired $95\%$ interval. Denominators match Table~\ref{tab:supp-control-choice}.")
        write_table(args.out_dir / "supp_control_judgment.tex", f"tab:supp-{condition.replace('_', '-')}",
                    caption, "@{}ll*{10}{r}l@{}",
                    [rf" & & \multicolumn{{5}}{{c}}{{Original}} & \multicolumn{{5}}{{c}}{{{label}}} & \\",
                     r"\cmidrule(lr){3-7}\cmidrule(lr){8-12}",
                     r"Model & Scope & A & S & $R_+$ & $R_-$ & Inv. & A & S & $R_+$ & $R_-$ & Inv. & $\Delta$ [$95\%$] \\"], controls[condition])
    write_table(args.out_dir / "supp_human.tex", "tab:supp-human",
                r"\textbf{Single-rater reference and model performance on exactly the same trials.} Each scene has $18$ episodes per format. The two pooled recall columns are percentages over $27$ judgment episodes per class. Invalid model answers count as incorrect.",
                "@{}l*{10}{r}@{}",
                [r" & \multicolumn{4}{c}{Choice correct} & \multicolumn{4}{c}{Judgment correct} & \multicolumn{2}{c}{Judgment recall} \\",
                 r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}\cmidrule(lr){10-11}",
                 r"Evaluator & S1 & S2 & S3 & All & S1 & S2 & S3 & All & Self & Non-self \\"], human)
    write_table(args.out_dir / "supp_capability.tex", "tab:supp-capability",
                r"\textbf{Inputs to the external-capability comparison in Figure~\ref{fig:capability-gap}.} All scores are percentages. Successes count the matched triplets passing PTC. The last column identifies the source table for the three external scores.",
                "@{}lrrrrrrl@{}",
                [r"Model & MMMU & MathVista & MathVision & Mean & Successes & PTC & Source \\"], capability)


if __name__ == "__main__":
    main()
