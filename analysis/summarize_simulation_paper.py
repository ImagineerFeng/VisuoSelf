#!/usr/bin/env python3
"""Generate simulation/PTC statistics, inference metadata and verbatim cases.

Run from the VisuoSelf repository root. Only frozen original eval_v4_compatible
records are used; no model APIs are called. The prior complete audit analysis
provides a hash-checked verification receipt for the 14-model input snapshot.
Random is validated separately against the same episode inputs. Intervals
resample 72 base nuisance pairs per scene, retaining formats, positions,
classes and difficulties together. PTC uses one triplet per choice position;
PTC4 requires both positions and both isolated judgments to be correct.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path
from statistics import NormalDist
import sys

import numpy as np

from summarize_logic_audit_paper import MODELS as AUDIT_MODELS

from _paths import (
    ARTIFACTS_DIR, FIGURES_DIR, PROJECT, TABLES_DIR,
    configure_matplotlib_font, repo_rel, resolve_repo_path, should_plot_figures,
)

DATASET = PROJECT / "datasets/visuoself_diverse_v7"
RESULTS = PROJECT / "results/offline/visuoself_diverse_v7"
PROTOCOL = "eval_v4_compatible"
MODELS = {**AUDIT_MODELS, "random": "Random"}
SCENES = (1, 2, 3)
FORMATS = ("choice", "judgment")
FACTORS = ("arm_type", "environment_template", "camera_view")
FIELDS = ("n", "correct", "valid", "self_n", "self_correct", "nonself_n",
          "nonself_correct", "self_predictions", "pos1_n", "pos1_correct",
          "pos2_n", "pos2_correct", "pos1_predictions", "pos2_predictions",
          "valid_self_n", "valid_nonself_n", "nonself_self_predictions")
RATIOS = {
    "accuracy": ("correct", "n"), "valid_rate": ("valid", "n"),
    "self_recall": ("self_correct", "self_n"),
    "nonself_recall": ("nonself_correct", "nonself_n"),
    "self_attribution_rate": ("self_predictions", "n"),
    "position1_recall": ("pos1_correct", "pos1_n"),
    "position2_recall": ("pos2_correct", "pos2_n"),
    "position1_prediction_rate": ("pos1_predictions", "n"),
    "position2_prediction_rate": ("pos2_predictions", "n"),
}
sys.path.insert(0, str(PROJECT))
from source.agent import SYSTEM_MESSAGE, parse_choice  # noqa: E402
from source.prompts import PROMPT_PREFIX, PROMPT_SUFFIX  # noqa: E402
from source.multimodal import format_command  # noqa: E402
from source.dataset_io import dataset_content_hash  # noqa: E402


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=sorted(set().union(*(r.keys() for r in rows))))
        writer.writeheader()
        writer.writerows(rows)


def load_snapshot(require_verified_inputs=False):
    receipt_path = ARTIFACTS_DIR / "logic_audit_results.json"
    receipt = json.loads(receipt_path.read_text())
    assert receipt["all_initially_correct_audited"]
    if require_verified_inputs:
        assert receipt["multimodal_inputs_recomputed"]
    verified = {
        repo_rel(resolve_repo_path(x["path"])): x["sha256"]
        for x in receipt["source_files"] if x["kind"] == "ordinary"
    }
    meta = json.loads((DATASET / "metadata.json").read_text())
    assert meta["content_sha256"] == receipt["dataset_content_sha256"]
    records, manifest_hashes = {}, {}
    manifest = [json.loads(line) for line in (DATASET / "manifest.jsonl").read_text().splitlines()]
    assert dataset_content_hash(manifest) == meta["content_sha256"]
    for row in manifest:
        data = (DATASET / row["record_path"]).read_bytes()
        assert sha(data) == row["record_sha256"]
        record = json.loads(data)
        assert record["episode_id"] == row["episode_id"] and row["episode_id"] not in records
        records[record["episode_id"]] = record
        manifest_hashes[row["record_path"]] = row["record_sha256"]
    assert len(records) == 2592
    results, input_hashes, ledger = defaultdict(dict), defaultdict(set), []
    for path in sorted(RESULTS.rglob("*.json")):
        data = path.read_bytes()
        result = json.loads(data)
        model = result.get("model")
        if model not in MODELS or "episode_id" not in result or result["evaluation_protocol_version"] != PROTOCOL:
            continue
        episode = result["episode_id"]
        assert episode in records and episode not in results[model]
        record = records[episode]
        assert result["dataset_content_sha256"] == meta["content_sha256"]
        for key in ("episode_signature", "scene", "scenario", "difficulty_level", "test_type", "nuisance_pair_id", "nuisance_signature", "target_present", "target_index", "answer_index", "answer_options", *FACTORS):
            assert result[key] == record[key], (path, key)
        parsed = parse_choice(result["response_text"])
        valid = 1 <= parsed <= 2
        normalized = parsed if valid else (-2 if parsed > 0 else -1)
        assert result["choice"] == normalized and result["valid"] == valid
        assert result["correct"] == (valid and normalized == record["answer_index"])
        assert "retry_of_result_sha256" not in result
        if model == "random":
            assert result["generation_parameters"] is None and result["random_seed"] == 0
        else:
            assert sha(data) == verified[repo_rel(path)], path
            assert result["generation_parameters"] == {"max_completion_tokens": 8192}
            assert result["decoding_profile"] == "compatible" and result["image_detail"] == "high"
        results[model][episode] = result
        input_hashes[episode].add(result["input_content_sha256"])
        ledger.append({"path": repo_rel(path), "sha256": sha(data)})
    assert set(results) == set(MODELS)
    assert all(set(rows) == set(records) for rows in results.values())
    assert all(len(values) == 1 for values in input_hashes.values())
    pairs = defaultdict(list)
    for record in records.values():
        pairs[record["scene"], record["nuisance_pair_id"], record["difficulty_level"]].append(record)
    assert len(pairs) == 648
    for key, rows in pairs.items():
        choice = {r["target_index"]: r for r in rows if r["test_type"] == "choice"}
        judgment = {r["target_present"]: r for r in rows if r["test_type"] == "judgment"}
        assert len(rows) == 4 and set(choice) == {1, 2} and set(judgment) == {True, False}
        assert len({r["nuisance_signature"] for r in rows}) == 1
        assert len({json.dumps([s["command"] for s in r["steps"]], sort_keys=True) for r in rows}) == 1
        for position, c in choice.items():
            for present, j in judgment.items():
                candidate = position if present else 3 - position
                assert [s["applied_commands"][str(candidate)] for s in c["steps"]] == [s["applied_commands"]["1"] for s in j["steps"]], key
    print("Verified 38,880 original records and all 648 cross-format behavior pairs.", flush=True)
    return meta, records, results, pairs, ledger, manifest_hashes, sha(receipt_path.read_bytes())


def scopes(records):
    values = list(records.values())
    out = []
    for fmt in FORMATS:
        out.append(({"scope": "format", "format": fmt}, [r for r in values if r["test_type"] == fmt]))
        for scene in SCENES:
            out.append(({"scope": "scene", "format": fmt, "scene": scene}, [r for r in values if r["test_type"] == fmt and r["scene"] == scene]))
        for level in SCENES:
            out.append(({"scope": "difficulty", "format": fmt, "difficulty_level": level}, [r for r in values if r["test_type"] == fmt and r["difficulty_level"] == level]))
        for scene in SCENES:
            for level in SCENES:
                out.append(({"scope": "cell", "format": fmt, "scene": scene, "difficulty_level": level}, [r for r in values if r["test_type"] == fmt and r["scene"] == scene and r["difficulty_level"] == level]))
        for factor in FACTORS:
            for value in sorted({r[factor] for r in values}):
                out.append(({"scope": "factor", "format": fmt, "factor": factor, "value": value}, [r for r in values if r["test_type"] == fmt and r[factor] == value]))
        for combination in sorted({tuple(r[f] for f in FACTORS) for r in values}):
            out.append(({"scope": "joint_factor", "format": fmt, **dict(zip(FACTORS, combination))}, [r for r in values if r["test_type"] == fmt and tuple(r[f] for f in FACTORS) == combination]))
    return out


def per_episode(record, result):
    fmt, valid, correct = record["test_type"], result["valid"], result["correct"]
    present = record["target_present"]
    predicts_self = fmt == "judgment" and valid and record["answer_options"][result["choice"] - 1].lower().startswith("yes")
    is1 = record["target_index"] == 1 if fmt == "choice" else False
    return (1, correct, valid, fmt == "judgment" and present,
            fmt == "judgment" and present and correct, fmt == "judgment" and not present,
            fmt == "judgment" and not present and correct, predicts_self,
            fmt == "choice" and is1, fmt == "choice" and is1 and correct,
            fmt == "choice" and not is1, fmt == "choice" and not is1 and correct,
            fmt == "choice" and valid and result["choice"] == 1,
            fmt == "choice" and valid and result["choice"] == 2,
            fmt == "judgment" and present and valid,
            fmt == "judgment" and not present and valid,
            fmt == "judgment" and not present and predicts_self)


def intervals(draws):
    finite = draws[np.isfinite(draws)]
    return np.quantile(finite, (0.025, 0.975)).tolist() if len(finite) else None


def statistics(records, results, pair_ids, weights):
    model_ids = list(MODELS)
    rows, boot_accuracy = [], {}
    field_index = {f: i for i, f in enumerate(FIELDS)}
    for descriptor, selected in scopes(records):
        totals = np.zeros((len(MODELS), len(FIELDS)))
        boot = np.zeros((len(next(iter(weights.values()))), len(MODELS), len(FIELDS)))
        for scene in SCENES:
            by_pair = np.zeros((72, len(MODELS), len(FIELDS)))
            lookup = {p: i for i, p in enumerate(pair_ids[scene])}
            for record in selected:
                if record["scene"] != scene:
                    continue
                p = lookup[record["nuisance_pair_id"]]
                for m, model in enumerate(model_ids):
                    by_pair[p, m] += per_episode(record, results[model][record["episode_id"]])
            totals += by_pair.sum(axis=0)
            boot += (weights[scene] @ by_pair.reshape(72, -1)).reshape(boot.shape)
        for m, model in enumerate(model_ids):
            row = {"model": model, "display_name": MODELS[model], **descriptor,
                   **{f: int(totals[m, i]) for i, f in enumerate(FIELDS)}}
            row["invalid"] = row["n"] - row["valid"]
            for metric, (num, den) in RATIOS.items():
                i, j = field_index[num], field_index[den]
                row[metric] = row[num] / row[den] if row[den] else None
                draws = np.divide(boot[:, m, i], boot[:, m, j], out=np.full(len(boot), np.nan), where=boot[:, m, j] > 0)
                row[metric + "_ci95"] = intervals(draws)
                row[metric + "_undefined_bootstrap"] = int(np.isnan(draws).sum())
                if metric == "accuracy" and descriptor["scope"] == "format":
                    boot_accuracy[model, descriptor["format"]] = draws
            if row["format"] == "judgment" and row["valid_self_n"] and row["valid_nonself_n"]:
                h = (row["self_correct"] + 0.5) / (row["valid_self_n"] + 1)
                f = (row["nonself_self_predictions"] + 0.5) / (row["valid_nonself_n"] + 1)
                zh, zf = NormalDist().inv_cdf(h), NormalDist().inv_cdf(f)
                row["d_prime_valid_only"] = zh - zf
                row["criterion_valid_only"] = -(zh + zf) / 2
            rows.append(row)
    tests = []
    for model in AUDIT_MODELS:
        choice = next(r for r in rows if r["model"] == model and r["scope"] == "format" and r["format"] == "choice")
        judgment = next(r for r in rows if r["model"] == model and r["scope"] == "format" and r["format"] == "judgment")
        delta = choice["accuracy"] - judgment["accuracy"]
        draws = boot_accuracy[model, "choice"] - boot_accuracy[model, "judgment"]
        p = (1 + np.count_nonzero(np.abs(draws - delta) >= abs(delta))) / (len(draws) + 1)
        tests.append({"model": model, "difference_choice_minus_judgment": delta, "ci95": intervals(draws), "p_bootstrap_two_sided": p})
    ordered = sorted(tests, key=lambda x: x["p_bootstrap_two_sided"])
    running = 0.0
    for i, test in enumerate(ordered):
        running = max(running, min(1.0, (len(tests) - i) * test["p_bootstrap_two_sided"]))
        test["p_holm"] = running
    return rows, tests


def ptc_statistics(pairs, results, pair_ids, weights):
    rows = []
    descriptors = [("overall", None, None)] + [("scene", s, None) for s in SCENES] + [("difficulty", None, l) for l in SCENES] + [("cell", s, l) for s in SCENES for l in SCENES]
    for model in MODELS:
        for scope, scene, level in descriptors:
            boot = np.zeros((len(next(iter(weights.values()))), 6))
            totals = np.zeros(6)
            for s in SCENES if scene is None else (scene,):
                by_pair = np.zeros((72, 6))
                lookup = {p: i for i, p in enumerate(pair_ids[s])}
                for (ss, pair, ll), records in pairs.items():
                    if ss != s or (level is not None and ll != level):
                        continue
                    c = [int(results[model][r["episode_id"]]["correct"]) for r in records if r["test_type"] == "choice"]
                    j = [int(results[model][r["episode_id"]]["correct"]) for r in records if r["test_type"] == "judgment"]
                    both_j, both_c = int(all(j)), int(all(c))
                    by_pair[lookup[pair]] += (2, sum(c) * both_j, 1, both_c * both_j, sum(c), both_j)
                totals += by_pair.sum(axis=0)
                boot += weights[s] @ by_pair
            row = {"model": model, "display_name": MODELS[model], "scope": scope,
                   "scene": scene, "difficulty_level": level,
                   "triplets": int(totals[0]), "triplets_correct": int(totals[1]),
                   "four_response_sets": int(totals[2]), "four_response_sets_correct": int(totals[3]),
                   "choice_correct": int(totals[4]), "judgment_pairs_correct": int(totals[5])}
            for metric, i, j in (("ptc", 1, 0), ("ptc4", 3, 2), ("joint_judgment", 5, 2), ("judgment_transfer_given_correct_choice", 1, 4)):
                row[metric] = totals[i] / totals[j] if totals[j] else None
                draws = np.divide(boot[:, i], boot[:, j], out=np.full(len(boot), np.nan), where=boot[:, j] > 0)
                row[metric + "_ci95"] = intervals(draws)
            rows.append(row)
    return rows


def inference(results):
    out = []
    for model, label in AUDIT_MODELS.items():
        rows = list(results[model].values())
        usages = [r["token_usage"] for r in rows]
        assert all(all(isinstance(u.get(k), int) for k in ("prompt_tokens", "completion_tokens", "total_tokens")) for u in usages)
        out.append({"model": model, "display_name": label,
                    "date_range_utc": [min(r["evaluated_at"] for r in rows), max(r["evaluated_at"] for r in rows)],
                    "endpoints": dict(Counter(r["api_endpoint"] for r in rows)),
                    "response_models": dict(Counter(r["response_model"] for r in rows)),
                    "fingerprints": dict(Counter(str(r["system_fingerprint"]) for r in rows)),
                    "service_tiers": dict(Counter(str(r["service_tier"]) for r in rows)),
                    "invalid_by_format": {f: sum(not r["valid"] for r in rows if r["test_type"] == f) for f in FORMATS},
                    "finish_length_by_format": {f: sum(r["finish_reason"] == "length" for r in rows if r["test_type"] == f) for f in FORMATS},
                    "total_prompt_tokens": sum(u["prompt_tokens"] for u in usages),
                    "total_completion_tokens": sum(u["completion_tokens"] for u in usages),
                    "total_reported_tokens": sum(u["total_tokens"] for u in usages),
                    "mean_prompt_tokens": sum(u["prompt_tokens"] for u in usages) / len(rows),
                    "mean_completion_tokens": sum(u["completion_tokens"] for u in usages) / len(rows)})
    return out


def tex(value):
    mapping = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}", "<": r"\textless{}", ">": r"\textgreater{}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}", "`": r"\textasciigrave{}", "−": r"\ensuremath{-}", "–": "--", "—": "---", "’": "'", "‘": "'", "“": "``", "”": "''"}
    return "".join(mapping.get(c, c) for c in str(value))


def pct(value):
    return "--" if value is None else f"{value * 100:.1f}"


def ci(row, metric, stacked=False):
    low, high = row[metric + "_ci95"]
    if stacked:
        return r"\shortstack{" + pct(row[metric]) + r"\\{\scriptsize [" + pct(low) + ", " + pct(high) + "]}}"
    return f"{pct(row[metric])} [{pct(low)}, {pct(high)}]"


def table(caption, label, spec, header, lines, note="", size="footnotesize"):
    return "\n".join(["% Generated by analysis/summarize_simulation_paper.py.", r"\begin{table*}[t]", r"\centering", r"\caption{" + caption + "}", r"\label{" + label + "}", "\\" + size, r"\setlength{\tabcolsep}{2pt}", r"\renewcommand{\arraystretch}{1.05}", r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}" + spec + "@{}}", r"\toprule", *header, r"\midrule", *(" & ".join(line) + r" \\" for line in lines), r"\bottomrule", r"\end{tabular*}", *([r"\par\vspace{2pt}\begin{minipage}{\textwidth}\footnotesize " + note + r"\end{minipage}"] if note else []), r"\end{table*}", ""])


def write_tables(stats, ptc, meta, tests):
    out = TABLES_DIR
    fmt = {(r["model"], r["format"]): r for r in stats if r["scope"] == "format"}
    cells = {(r["model"], r["scene"], r["difficulty_level"], r["format"]): r for r in stats if r["scope"] == "cell"}
    ps = {(r["model"], r["scope"], r["scene"], r["difficulty_level"]): r for r in ptc}
    lines = []
    for model, label in MODELS.items():
        p = ps[model, "overall", None, None]
        lines.append([tex(label), ci(fmt[model, "choice"], "accuracy"), ci(fmt[model, "judgment"], "accuracy"), ci(p, "ptc"), pct(p["ptc4"]), pct(p["judgment_transfer_given_correct_choice"])])
    (out / "simulation_ptc.tex").write_text(table(r"\textbf{Cross-format consistency and original-accuracy intervals.} PTC requires one correct choice and both correct isolated judgments of matched behaviors. PTC$_4$ additionally requires choice to succeed at both target positions. Transfer is the probability that both judgments are correct, conditional on a correct choice.", "tab:ptc", "lrrrrr", [r"Model & Choice [$95\%$ CI] & Judgment [$95\%$ CI] & PTC [$95\%$ CI] & PTC$_4$ & Transfer \\"], lines, r"All rates are percentages. Per model: $1{,}296$ choices, $1{,}296$ judgments, $1{,}296$ overlapping PTC triplets, and $648$ four-response sets. Intervals resample $216$ base nuisance pairs, retaining all levels and formats. Random is the recorded seed-0 run; its theoretical PTC/PTC$_4$ expectations are $12.5\%/6.25\%$.", "footnotesize"))
    p_lines = [[tex(label)] + [ci(ps[model, "cell", s, l], "ptc", True) for s in SCENES for l in SCENES] for model, label in MODELS.items()]
    (out / "simulation_ptc_cells.tex").write_text(table(r"\textbf{PTC by scene and difficulty.} Each cell uses $144$ overlapping triplets from $72$ behavior pairs. Values and bracketed marginal $95\%$ intervals are percentages.", "tab:ptc-cells", "lrrrrrrrrr", [r" & \multicolumn{3}{c}{Scene 1} & \multicolumn{3}{c}{Scene 2} & \multicolumn{3}{c}{Scene 3} \\", r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(l){8-10}", r"Model & L1 & L2 & L3 & L1 & L2 & L3 & L1 & L2 & L3 \\"], p_lines))
    accuracy, recall = [], []
    for scene in SCENES:
        ac = [[tex(label)] + [ci(cells[model, scene, l, f], "accuracy", True) for f in FORMATS for l in SCENES] for model, label in MODELS.items()]
        rc = [[tex(label)] + [ci(cells[model, scene, l, "judgment"], metric, True) for metric in ("self_recall", "nonself_recall") for l in SCENES] for model, label in MODELS.items()]
        accuracy.append(table(r"\textbf{Complete Scene " + str(scene) + r" answer accuracy.} Each entry uses $144$ ordinary episodes. Brackets give marginal $95\%$ nuisance-pair bootstrap intervals; all values are percentages.", f"tab:simulation-accuracy-s{scene}", "lrrrrrr", [r" & \multicolumn{3}{c}{Choice} & \multicolumn{3}{c}{Judgment} \\", r"\cmidrule(lr){2-4}\cmidrule(l){5-7}", r"Model & L1 & L2 & L3 & L1 & L2 & L3 \\"], ac))
        recall.append(table(r"\textbf{Complete Scene " + str(scene) + r" judgment recalls.} Each entry uses $72$ episodes of its class; invalid answers count as incorrect. Brackets give marginal $95\%$ nuisance-pair bootstrap intervals; all values are percentages.", f"tab:simulation-recall-s{scene}", "lrrrrrr", [r" & \multicolumn{3}{c}{Self recall} & \multicolumn{3}{c}{Non-self recall} \\", r"\cmidrule(lr){2-4}\cmidrule(l){5-7}", r"Model & L1 & L2 & L3 & L1 & L2 & L3 \\"], rc))
    (out / "simulation_accuracy_cells.tex").write_text("\n".join(accuracy))
    (out / "simulation_recall_cells.tex").write_text("\n".join(recall))
    lines = []
    for model, label in MODELS.items():
        c, j = fmt[model, "choice"], fmt[model, "judgment"]
        lines.append([tex(label), pct(c["position1_recall"]), pct(c["position2_recall"]), pct(c["position1_prediction_rate"]), pct(1-c["valid_rate"]), pct(j["self_attribution_rate"]), pct(1-j["valid_rate"]), f"{j['d_prime_valid_only']:.2f}", f"{j['criterion_valid_only']:.2f}"])
    (out / "simulation_bias.tex").write_text(table(r"\textbf{Prediction bias and validity.} Choice recalls $R_1,R_2$ condition on the true target position; $P_1$ is the fraction of all choices predicting position 1. Judgment Self is the fraction of all judgments predicting the semantic self option. Invalid is the percentage of invalid outputs. $d'$ and criterion $c$ use only valid binary judgments with half-count correction.", "tab:simulation-bias", "lrrrrrrrr", [r" & \multicolumn{4}{c}{Choice} & \multicolumn{4}{c}{Judgment} \\", r"\cmidrule(lr){2-5}\cmidrule(l){6-9}", r"Model & $R_1$ & $R_2$ & $P_1$ & Invalid & Self & Invalid & $d'$ & $c$ \\"], lines, r"Rates are percentages; $d'$ and $c$ are dimensionless. Invalid answers remain incorrect in all accuracy/recall denominators; they enter neither semantic prediction category. Signal-detection statistics are conditional diagnostics, not replacements for all-episode performance."))
    factors = [(f, v) for f in FACTORS for v in sorted({r.get(f) for r in stats if r["scope"] == "joint_factor"})]
    lookup = {(r["model"], r["format"], r.get("factor"), r.get("value")): r for r in stats if r["scope"] == "factor"}
    lines = []
    for model, label in MODELS.items():
        for f in FORMATS:
            joint = [r for r in stats if r["model"] == model and r["format"] == f and r["scope"] == "joint_factor"]
            lines.append([tex(label) if f == "choice" else "", "C" if f == "choice" else "J"] + [pct(lookup[model, f, factor, value]["accuracy"]) for factor, value in factors] + [pct(min(r["accuracy"] for r in joint))])
    (out / "simulation_nuisance.tex").write_text(table(r"\textbf{Nuisance-factor slices and worst-group accuracy.} C/J denote choice/judgment. Marginal slices pool scenes and difficulties; Worst is the minimum across the $18$ joint robot--environment--camera groups within a format. All values are percentages.", "tab:simulation-nuisance", "llrrrrrrrrr", [r" & & \multicolumn{3}{c}{Robot} & \multicolumn{3}{c}{Environment} & \multicolumn{2}{c}{View} & \\", r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-10}", r"Model & & Cobotta & Panda & UR5 & Assembly & Inspection & Lab & Front & Overhead & Worst \\"], lines, r"Robot/environment marginal groups contain $432$ episodes per format, view groups $648$, and joint groups $72$. The JSON/CSV companion records counts and intervals for every marginal and joint group. Worst groups are selected descriptively, not claimed to differ significantly."))
    aliases, access = [], []
    for r in meta:
        response = r"; \allowbreak ".join(tex(k).replace("-", r"-\allowbreak{}") + f" ({n})" for k, n in r["response_models"].items())
        endpoint = "B" if (any("endpoint-b" in str(k).lower() for k in r["endpoints"]) or r["model"].startswith("intern-s1")) else "A"
        aliases.append([r"\texttt{" + tex(r["model"]).replace("/", r"/\allowbreak{}").replace("-", r"-\allowbreak{}") + "}", response, endpoint])
        dates = [d[5:10] for d in r["date_range_utc"]]
        access.append([tex(r["display_name"]), dates[0] + "--" + dates[1], str(r["invalid_by_format"]["choice"]), str(r["invalid_by_format"]["judgment"]), str(r["finish_length_by_format"]["choice"]), str(r["finish_length_by_format"]["judgment"]), f"{r['mean_prompt_tokens']:.0f}", f"{r['mean_completion_tokens']:.0f}"])
    (out / "simulation_model_ids.tex").write_text(table(r"\textbf{Requested API identifiers and returned model identifiers.} Parentheses count the $2{,}592$ responses per model associated with each returned string. These are recorded service identifiers, not verified checkpoint hashes.", "tab:simulation-model-ids", r"p{.34\textwidth}p{.57\textwidth}c", [r"Requested model & Returned model strings (response count) & Endpoint \\"], aliases))
    (out / "simulation_inference.tex").write_text(table(r"\textbf{Access dates, invalid outputs, and token accounting.} Dates are UTC month--day in 2026. Invalid and Length are counts for choice/judgment (C/J); Length counts responses that the provider reports as stopped by length, which need not mean an invalid answer. Prompt and Completion are mean provider-reported tokens per ordinary episode.", "tab:simulation-inference", "lrrrrrrr", [r" & & \multicolumn{2}{c}{Invalid} & \multicolumn{2}{c}{Length} & \multicolumn{2}{c}{Mean tokens} \\", r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(l){7-8}", r"Model & UTC dates & C & J & C & J & Prompt & Completion \\"], access, r"All $36{,}288$ MLLM records contain prompt/completion/total token fields. Tokenization and hidden reasoning accounting vary by service; these values are recorded usage, not a common measure of computation or a price estimate. Random uses no API and is omitted."))
    lines = [[tex(MODELS[r['model']]), f"{100*r['difference_choice_minus_judgment']:+.1f}", f"[{100*r['ci95'][0]:+.1f}, {100*r['ci95'][1]:+.1f}]", f"{r['p_bootstrap_two_sided']:.4f}", f"{r['p_holm']:.4f}"] for r in tests]
    (out / "simulation_format_tests.tex").write_text(table(r"\textbf{Paired format differences.} $\Delta$ is choice minus judgment accuracy in percentage points. Intervals are marginal $95\%$ paired cluster-bootstrap intervals. $p$ is the two-sided zero-centered bootstrap test; $p_{\mathrm{Holm}}$ controls the family of fourteen model-wise comparisons.", "tab:format-tests", "lrrrr", [r"Model & $\Delta$ & [$95\%$ CI] & $p$ & $p_{\mathrm{Holm}}$ \\"], lines, r"The same $5{,}000$ scene-stratified pair draws preserve both formats and all difficulties. The smallest attainable Monte Carlo $p$ is $1/5{,}001$; displayed $0.0002$ values are at that resolution. These tests concern the frozen API snapshot and do not establish invariance to prompt or backend changes."))


def prompt_templates(records):
    out = ARTIFACTS_DIR; out.mkdir(parents=True, exist_ok=True)
    write_json(out / "simulation_prompts.json", {"system": SYSTEM_MESSAGE, "prefix": PROMPT_PREFIX, "suffix_template": PROMPT_SUFFIX,
        "packing": "OpenAI-compatible system + user content array; text blocks interleaved with base64 PNG image_url objects; detail=high; full history",
        "examples": [{"episode_id": r["episode_id"], "scene": r["scene"], "format": r["test_type"], "options": r["answer_options"], "commands": [format_command(s["command"], r["control_labels"]) for s in r["steps"]], "images": [s["evidence"] for s in r["steps"]] + [r["steps"][-1]["observation"]]} for r in evidence_records(records)]})
    blocks = [r"% Generated verbatim text from source.agent and source.prompts.", r"\noindent The system message, verbatim:\par", r"\begin{quote}\footnotesize " + tex(SYSTEM_MESSAGE) + r"\end{quote}", r"\noindent The user prefix, verbatim:\par", r"\begin{quote}\footnotesize " + tex(PROMPT_PREFIX.strip()).replace("\n\n", "\n\n") + r"\end{quote}", r"\noindent The user suffix, verbatim template:\par", r"\begin{quote}\footnotesize " + tex(PROMPT_SUFFIX.strip()).replace("\n", r"\par\noindent " + "\n") + r"\end{quote}"]
    (TABLES_DIR / "simulation_prompts.tex").write_text("\n".join(blocks) + "\n")


def evidence_records(records):
    return [min((r for r in records.values() if r["scene"] == s and r["test_type"] == f and r["difficulty_level"] == 1 and r["target_present"]), key=lambda r: r["episode_id"]) for s in SCENES for f in FORMATS]


def qualitative(records, results):
    ids = ["scene3_dyad_causal_identification-choice-level3-00005-1f3500b07be1", "scene3_dyad_causal_identification-judgment-level3-00004-10d9a6955498", "scene3_dyad_causal_identification-judgment-level3-00005-2300de588539"]
    selected = [records[e] for e in ids]
    models = ("gpt-5.6-sol", "claude-opus-5")
    assert [results[models[0]][e]["correct"] for e in ids] == [True, True, False]
    assert all(results[models[1]][e]["correct"] for e in ids)
    case = {"selection": "Illustrative matched triplet in hard Scene 3, base nuisance pair 00002, choice target position 2; not a random sample or frequency estimate.", "episode_ids": ids, "nuisance_pair_id": selected[0]["nuisance_pair_id"], "scene": 3, "difficulty_level": 3, "commands": [s["command"] for s in selected[0]["steps"]], "results": {m: [results[m][e] for e in ids] for m in models}}
    write_json(ARTIFACTS_DIR / "qualitative_cases.json", case)
    lines = [r"% Complete unedited response text; generated from frozen results."]
    titles = ("Choice: controlled arm is candidate 2", "Isolated self: correct option is 1 (yes)", "Isolated non-self: correct option is 2 (no)")
    for model in models:
        lines += [r"\noindent " + tex(MODELS[model]) + r":\par"]
        for title, episode in zip(titles, ids):
            response = results[model][episode]["response_text"]
            lines += [r"\noindent " + tex(title) + r".\par", r"\begin{quote}\footnotesize\noindent " + tex(response).replace("\n\n", r"\par\smallskip\noindent " + "\n").replace("\n", r"\par\noindent " + "\n") + r"\end{quote}"]
    (TABLES_DIR / "qualitative_responses.tex").write_text("\n".join(lines) + "\n")
    return selected


def figures(records, stats, qualitative_records):
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/visuoself-matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.colors import LinearSegmentedColormap
    from PIL import Image
    family = configure_matplotlib_font(matplotlib, font_manager)
    matplotlib.rcParams.update({"font.family": family, "font.size": 8.5, "pdf.fonttype": 42, "ps.fonttype": 42})
    out = FIGURES_DIR
    out.mkdir(parents=True, exist_ok=True)
    def panels(name, selected, steps, titles, columns):
        cell_width = 6.65 / columns
        image_width = cell_width - 0.04
        image_height = image_width * 338 / 1536
        row_height = image_height + 0.17
        height = len(steps) * row_height + 0.02
        fig = plt.figure(figsize=(6.65, height))
        for i, step in enumerate(steps):
            for j, r in enumerate(selected[i] if isinstance(selected[i], list) else selected):
                ax = fig.add_axes([(0.02+j*cell_width)/6.65,
                                   (0.02+(len(steps)-i-1)*row_height)/height,
                                   image_width/6.65, image_height/height])
                with Image.open(DATASET / r["steps"][step-1]["evidence"]["path"]) as source:
                    ax.imshow(np.asarray(source.convert("RGB")))
                ax.set_title(titles[i][j], fontsize=8.5, pad=3, color="#263746")
                ax.axis("off")
        fig.savefig(out / (name + ".pdf"), bbox_inches="tight", pad_inches=0.025)
        fig.savefig(out / (name + ".png"), dpi=300, bbox_inches="tight", pad_inches=0.025)
        plt.close(fig)
    ev = evidence_records(records)
    panels("simulation_evidence_examples", [ev[0:2], ev[2:4], ev[4:6]], [1,1,1], [[f"Scene {s}: choice", f"Scene {s}: judgment"] for s in SCENES], 2)
    panels("qualitative_pair", qualitative_records, [1,2], [[f"Step {s}: {t}" for t in ("choice (self = arm 2)", "isolated self", "isolated non-self")] for s in (1,2)], 3)
    cells = {(r["model"], r["scene"], r["difficulty_level"], r["format"]): r for r in stats if r["scope"] == "cell"}
    fig, axes = plt.subplots(1,2,figsize=(6.65,3.9))
    color = LinearSegmentedColormap.from_list("visuoself", ["#F3F0E8", "#A9C2C7", "#3F6072"])
    for ax, fmt in zip(axes, FORMATS):
        values = np.array([[100*cells[m,s,l,fmt]["accuracy"] for s in SCENES for l in SCENES] for m in MODELS])
        im = ax.imshow(values, vmin=0, vmax=100, cmap=color, aspect="auto")
        ax.set_title(fmt.capitalize(), fontsize=10)
        ax.set_xticks(range(9), [f"S{s}\nL{l}" for s in SCENES for l in SCENES], fontsize=7.5)
        ax.set_yticks(range(15), list(MODELS.values()) if fmt=="choice" else [], fontsize=7.5)
        ax.tick_params(length=0)
        for s in (2.5,5.5):ax.axvline(s,color="white",linewidth=1)
        ax.axhline(13.5,color="#263746",linewidth=0.8)
        for i in range(15):
            for j in range(9):ax.text(j,i,f"{values[i,j]:.0f}",ha="center",va="center",fontsize=6.5,color="white" if values[i,j]>=78 else "#263746")
        for spine in ax.spines.values():spine.set_visible(False)
    fig.subplots_adjust(left=0.235,right=0.91,bottom=0.12,top=0.91,wspace=0.12)
    cax=fig.add_axes([0.93,0.12,0.015,0.79])
    fig.colorbar(im,cax=cax,ticks=(0,25,50,75,100)).ax.tick_params(labelsize=7.5)
    fig.savefig(out/"simulation_accuracy_heatmap.pdf",bbox_inches="tight",pad_inches=0.025)
    fig.savefig(out/"simulation_accuracy_heatmap.png",dpi=300,bbox_inches="tight",pad_inches=0.025)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--plot-figures", action="store_true", help="Render optional matplotlib figures (skipped by default).")
    parser.add_argument("--require-verified-inputs", action="store_true", help="Require prior --verify-inputs audit receipt.")
    args = parser.parse_args()
    if args.bootstrap_samples < 1000:parser.error("Use at least 1000 bootstrap samples")
    meta, records, results, pairs, ledger, manifest_hashes, receipt_hash = load_snapshot(args.require_verified_inputs)
    pair_ids = {s: sorted({r["nuisance_pair_id"] for r in records.values() if r["scene"] == s}) for s in SCENES}
    rng = np.random.default_rng(args.seed)
    weights = {s: rng.multinomial(72,np.full(72,1/72),size=args.bootstrap_samples).astype(float) for s in SCENES}
    print("Computing complete statistics and paired transfer intervals", flush=True)
    stats, tests = statistics(records,results,pair_ids,weights)
    ptc = ptc_statistics(pairs,results,pair_ids,weights)
    info = inference(results)
    report = {"dataset_name":meta["dataset_name"],"dataset_content_sha256":meta["content_sha256"],"protocol":PROTOCOL,"models":MODELS,"ordinary_records":len(ledger),"input_verification_receipt_sha256":receipt_hash,"matching":"exact command equality and role-aligned applied-trace equality, all 648 pair-level units", "bootstrap":{"samples":args.bootstrap_samples,"seed":args.seed,"base_pairs_per_scene":72,"scene_stratified":True,"retain_all_conditions_formats_and_levels":True,"shared_model_draws":True,"interval":"marginal_percentile_95"},"format_tests":tests,"results":stats,"ptc":ptc,"inference":info,"source_files":ledger,"manifest_record_hashes":manifest_hashes}
    write_json(ARTIFACTS_DIR / "simulation_results.json",report)
    write_csv(ARTIFACTS_DIR / "simulation_results.csv",stats)
    write_csv(ARTIFACTS_DIR / "simulation_ptc.csv",ptc)
    write_json(ARTIFACTS_DIR / "simulation_inference.json",info)
    write_tables(stats,ptc,info,tests)
    prompt_templates(records)
    selected = qualitative(records,results)
    plotted = should_plot_figures(args.plot_figures)
    if plotted:
        figures(records,stats,selected)
    for r in ptc:
        if r["scope"]=="overall":print(r["display_name"],"PTC",pct(r["ptc"]),"PTC4",pct(r["ptc4"]),"Transfer",pct(r["judgment_transfer_given_correct_choice"]),flush=True)
    suffix = ", and three figures." if plotted else " (figures skipped by default)."
    print("Saved complete simulation statistics, inference tables, prompt templates, and full case outputs" + suffix,flush=True)


if __name__ == "__main__":
    main()
