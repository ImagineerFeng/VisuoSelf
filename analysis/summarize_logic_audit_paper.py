#!/usr/bin/env python3
"""Verify the paper's original evaluations and structured audits; emit tables.

Run from the VisuoSelf repository root. This script never
calls model APIs. Legacy protocols, retries and models outside the main table
are excluded explicitly. Missing audits cause an error rather than silently
entering the denominator as failures. --verify-inputs additionally reconstructs
all original multimodal inputs from the frozen images.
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

DATASET = PROJECT / "datasets/visuoself_diverse_v7"
BASE = PROJECT / "results/offline/visuoself_diverse_v7"
AUDITS = PROJECT / "results/logic_audit/visuoself_diverse_v7"
BASE_PROTOCOL = "eval_v4_compatible"
AUDIT_PROTOCOL = "logic_audit_v2"
MODELS = {
    "gpt-5.6-sol": "GPT-5.6-Sol",
    "claude-opus-5": "Claude Opus 5",
    "claude-sonnet-5": "Claude Sonnet 5",
    "gemini-2.5-pro": "Gemini 2.5 Pro",
    "gpt-4o": "GPT-4o",
    "intern-s1": "Intern-S1",
    "intern-s1-pro": "Intern-S1-Pro",
    "Qwen/Qwen3-VL-8B-Thinking": "Qwen3-VL-8B-Thinking",
    "glm-5v-turbo": "GLM-5V-Turbo",
    "gemini-2.5-flash": "Gemini 2.5 Flash",
    "glm-4.6v": "GLM-4.6V",
    "kimi/kimi-k2.5": "Kimi K2.5",
    "Qwen/Qwen3-VL-32B-Thinking": "Qwen3-VL-32B-Thinking",
    "intern-s1-mini": "Intern-S1-Mini",
}
SCENES = (1, 2, 3)
FORMATS = ("choice", "judgment")
METRICS = ("accuracy", "apr", "laa")
sys.path.insert(0, str(PROJECT))
from source.agent import parse_choice  # noqa: E402
from source.logic_audit import (  # noqa: E402
    LOGIC_AUDIT_SYSTEM_MESSAGE, build_logic_audit_prompt,
    parse_json_object, score_logic_audit,
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def load_verified(verify_inputs):
    meta = json.loads((DATASET / "metadata.json").read_text())
    manifest = [json.loads(x) for x in (DATASET / "manifest.jsonl").read_text().splitlines() if x]
    assert len(manifest) == meta["completed_episodes"] == 2592
    records, ledger = {}, []
    for row in manifest:
        path = DATASET / row["record_path"]
        data = path.read_bytes()
        assert digest(data) == row["record_sha256"], path
        record = json.loads(data)
        episode = record["episode_id"]
        assert episode == row["episode_id"] and episode not in records
        records[episode] = record
    assert Counter((r["scene"], r["difficulty_level"], r["test_type"]) for r in records.values()) == Counter({(s, l, f): 144 for s in SCENES for l in SCENES for f in FORMATS})
    ordinary, audits = defaultdict(dict), defaultdict(dict)
    input_hashes = defaultdict(set)
    excluded = Counter()
    for path in sorted(BASE.rglob("*.json")):
        data = path.read_bytes()
        row = json.loads(data)
        if "episode_id" not in row:
            continue
        model = row["model"]
        if model not in MODELS or row["evaluation_protocol_version"] != BASE_PROTOCOL:
            excluded["ordinary_outside_roster_or_protocol"] += 1
            continue
        episode = row["episode_id"]
        assert episode in records and episode not in ordinary[model], path
        record = records[episode]
        assert row["dataset_name"] == meta["dataset_name"]
        assert row["dataset_content_sha256"] == meta["content_sha256"]
        for key in ("episode_signature", "nuisance_pair_id", "nuisance_signature", "scene", "scenario", "difficulty_level", "test_type", "answer_index", "target_present", "answer_options"):
            assert row[key] == record[key], (path, key)
        assert row["generation_parameters"] == {"max_completion_tokens": 8192}
        assert row["image_detail"] == "high" and row["decoding_profile"] == "compatible"
        assert "retry_of_result_sha256" not in row
        choice = parse_choice(row["response_text"])
        valid = isinstance(choice, int) and 1 <= choice <= 2
        assert row["choice"] == choice and row["valid"] == valid, path
        assert row["correct"] == (valid and choice == record["answer_index"]), path
        row["_sha256"] = digest(data)
        ordinary[model][episode] = row
        input_hashes[episode].add(row["input_content_sha256"])
        ledger.append({"kind": "ordinary", "path": repo_rel(path), "sha256": digest(data)})
    assert set(ordinary) == set(MODELS)
    assert all(set(rows) == set(records) for rows in ordinary.values())
    assert all(len(hashes) == 1 for hashes in input_hashes.values())
    for path in sorted(AUDITS.rglob("*.json")):
        data = path.read_bytes()
        row = json.loads(data)
        if "episode_id" not in row:
            continue
        model = row["model"]
        if model not in MODELS or row["logic_audit_protocol_version"] != AUDIT_PROTOCOL or row["base_evaluation_protocol_version"] != BASE_PROTOCOL:
            excluded["audit_outside_roster_or_protocol"] += 1
            continue
        episode = row["episode_id"]
        assert episode in records and episode not in audits[model], path
        base, record = ordinary[model][episode], records[episode]
        assert base["correct"] and row["initial_correct"], path
        assert row["dataset_name"] == meta["dataset_name"]
        assert row["dataset_content_sha256"] == meta["content_sha256"]
        assert row["base_result_sha256"] == base["_sha256"], path
        assert row["base_response_text"] == base["response_text"]
        assert row["input_content_sha256"] == base["input_content_sha256"]
        assert row["initial_choice"] == base["choice"]
        assert row.get("source_evaluation_protocol_version", BASE_PROTOCOL) == BASE_PROTOCOL
        for key in ("episode_signature", "nuisance_pair_id", "nuisance_signature", "scene", "scenario", "difficulty_level", "test_type", "answer_index"):
            assert row[key] == record[key], (path, key)
        prompt = build_logic_audit_prompt(record)
        assert row["logic_audit_prompt"] == prompt
        assert row["logic_audit_prompt_sha256"] == digest(prompt.encode())
        assert row["logic_audit_system_message"] == LOGIC_AUDIT_SYSTEM_MESSAGE
        assert row["logic_audit_system_message_sha256"] == digest(LOGIC_AUDIT_SYSTEM_MESSAGE.encode())
        assert row["audit_generation_parameters"] == {"max_completion_tokens": 8192}
        score = score_logic_audit(record, row["logic_audit_response_text"])
        assert canonical(score) == canonical(row["logic_audit_score"]), path
        assert parse_json_object(row["logic_audit_response_text"]) == row["parsed_logic_audit_response"]
        assert score["exact_match"] == row["logic_audit_pass"] == row["final_correct"]
        audits[model][episode] = row
        ledger.append({"kind": "audit", "path": repo_rel(path), "sha256": digest(data)})
        if len(ledger) % 2000 == 0:
            print(f"Verified {sum(map(len, audits.values()))} structured audits", flush=True)
    for model in MODELS:
        correct = {e for e, r in ordinary[model].items() if r["correct"]}
        missing = correct - set(audits[model])
        if missing:
            raise ValueError(f"{model}: {len(missing)} initially correct responses still lack audits; complete APR/LAA cannot be reported.")
        assert set(audits[model]) == correct
    if verify_inputs:
        from scripts.evaluate_dataset import build_episode_content, content_sha256
        for index, (episode, record) in enumerate(sorted(records.items()), 1):
            assert content_sha256(build_episode_content(record, -1, DATASET)) in input_hashes[episode], episode
            if index % 144 == 0:
                print(f"Reconstructed {index}/{len(records)} full-history multimodal inputs", flush=True)
    return meta, records, ordinary, audits, ledger, excluded


def estimate(records, ordinary, audits, samples, seed):
    rng = np.random.default_rng(seed)
    pairs = {s: sorted({r["nuisance_pair_id"] for r in records.values() if r["scene"] == s}) for s in SCENES}
    assert all(len(p) == 72 for p in pairs.values())
    weights = {s: rng.multinomial(72, np.full(72, 1 / 72), size=samples) for s in SCENES}
    rows = []
    for model in MODELS:
        for fmt in FORMATS:
            scopes = [("format", None, None, None)]
            scopes += [("scene", s, None, None) for s in SCENES]
            scopes += [("difficulty", None, l, None) for l in SCENES]
            scopes += [("cell", s, l, None) for s in SCENES for l in SCENES]
            if fmt == "judgment":
                scopes += [("class", None, None, present) for present in (True, False)]
                scopes += [("scene_class", s, None, present) for s in SCENES for present in (True, False)]
            for scope, scene, level, present in scopes:
                chosen = [r for r in records.values() if r["test_type"] == fmt and (scene is None or r["scene"] == scene) and (level is None or r["difficulty_level"] == level) and (present is None or r["target_present"] == present)]
                counts = np.zeros((samples, 3), dtype=float)
                # Keep zero-audit groups explicit in JSON/CSV (APR is undefined,
                # but coverage, validity and item counts are still zero counts).
                totals = Counter({k: 0 for k in (
                    "ordinary", "initially_correct", "ordinary_invalid", "passed",
                    "audited", "valid", "finish_length", "correct_items", "total_items",
                )})
                for s in SCENES if scene is None else (scene,):
                    by_pair = np.zeros((72, 3))
                    pair_index = {p: i for i, p in enumerate(pairs[s])}
                    for record in chosen:
                        if record["scene"] != s:
                            continue
                        episode = record["episode_id"]
                        base = ordinary[model][episode]
                        audit = audits[model].get(episode)
                        passed = bool(audit and audit["logic_audit_pass"])
                        by_pair[pair_index[record["nuisance_pair_id"]]] += (1, base["correct"], passed)
                        totals["ordinary"] += 1
                        totals["initially_correct"] += base["correct"]
                        totals["ordinary_invalid"] += not base["valid"]
                        totals["passed"] += passed
                        if audit:
                            score = audit["logic_audit_score"]
                            totals["audited"] += 1
                            totals["valid"] += score["response_valid"]
                            totals["finish_length"] += audit["logic_audit_finish_reason"] == "length"
                            totals["correct_items"] += score["correct_items"]
                            totals["total_items"] += score["total_items"]
                    counts += weights[s] @ by_pair
                assert totals["audited"] == totals["initially_correct"]
                n, correct, passed = totals["ordinary"], totals["initially_correct"], totals["passed"]
                row = {"model": model, "display_name": MODELS[model], "scope": scope, "format": fmt, "scene": scene, "difficulty_level": level, "target_present": present, **totals}
                row["audit_invalid"] = totals["audited"] - totals["valid"]
                row["valid_content_fail"] = totals["valid"] - passed
                row["item_accuracy"] = totals["correct_items"] / totals["total_items"] if totals["total_items"] else None
                row["valid_rate"] = totals["valid"] / correct if correct else None
                for metric, numerator, denominator, i, j in (("accuracy", correct, n, 1, 0), ("apr", passed, correct, 2, 1), ("laa", passed, n, 2, 0)):
                    row[metric] = numerator / denominator if denominator else None
                    draws = np.divide(counts[:, i], counts[:, j], out=np.full(samples, np.nan), where=counts[:, j] > 0)
                    finite = draws[np.isfinite(draws)]
                    row[metric + "_ci95"] = np.quantile(finite, (0.025, 0.975)).tolist() if len(finite) else None
                    row[metric + "_bootstrap_zero_denominator"] = int(samples - len(finite))
                rows.append(row)
    return rows


def pct(value):
    return "--" if value is None else f"{100 * value:.1f}"


def write_tables(rows):
    out = TABLES_DIR
    out.mkdir(exist_ok=True)
    index = {(r["model"], r["scope"], r["format"], r["scene"], r["target_present"]): r for r in rows if r["difficulty_level"] is None}
    lines = ["% Generated by analysis/summarize_logic_audit_paper.py.", r"\begin{table*}[t]", r"  \centering", r"  \caption{\textbf{Exact structured logic audits.} Acc. is original answer accuracy; APR conditions on initially correct answers; LAA requires both the original answer and its complete audit to be correct. Brackets give marginal $95\%$ cluster-bootstrap intervals for LAA. All initially correct answers of the fourteen models are audited.}", r"  \label{tab:logic-audit}", r"  \small", r"  \setlength{\tabcolsep}{3pt}", r"  \renewcommand{\arraystretch}{1.06}", r"  \begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrrrr@{}}", r"    \toprule", r"    & \multicolumn{3}{c}{\textbf{Choice}} & \multicolumn{3}{c}{\textbf{Judgment}} \\", r"    \cmidrule(lr){2-4}\cmidrule(l){5-7}", r"    \textbf{Model} & {Acc.} & {APR} & {LAA [$95\%$ CI]} & {Acc.} & {APR} & {LAA [$95\%$ CI]} \\", r"    \midrule"]
    for model, label in MODELS.items():
        values = [label]
        for fmt in FORMATS:
            r = index[model, "format", fmt, None, None]
            low, high = r["laa_ci95"]
            values += [pct(r["accuracy"]), pct(r["apr"]), f"{pct(r['laa'])} [{pct(low)}, {pct(high)}]"]
        lines.append("    " + " & ".join(values) + r" \\")
    lines += [r"    \bottomrule", r"  \end{tabular*}", r"  \par\vspace{2pt}", r"  \begin{minipage}{\textwidth}\footnotesize", r"  Values are percentages; each format contains $1{,}296$ ordinary episodes per model. Invalid audit structures fail the exact score. Choice audits reconstruct both arms; judgment audits reconstruct one. A high judgment APR can reflect a correct-answer subset dominated by self episodes; class-specific audit-adjusted recalls are reported in Appendix~\ref{app:logic-audit}.", r"  \end{minipage}", r"\end{table*}", ""]
    (out / "logic_audit_results.tex").write_text("\n".join(lines))
    lines = ["% Generated by analysis/summarize_logic_audit_paper.py.", r"\begin{table*}[t]", r"  \centering", r"  \caption{\textbf{Audit coverage, structural validity, and judgment class decomposition.} $C/N_{+}$ is completed audits / initially correct answers; Valid is the percentage with a valid structure. Item is micro accuracy over required audit items among audited responses, including invalid outputs. $R^{\mathrm{audit}}_{\mathrm{self/non}}$ requires both the original judgment and its audit to be correct, divided by all $648$ episodes of that class.}", r"  \label{tab:audit-coverage}", r"  \footnotesize", r"  \setlength{\tabcolsep}{3pt}", r"  \renewcommand{\arraystretch}{1.06}", r"  \begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrrrrrr@{}}", r"    \toprule", r"    & \multicolumn{3}{c}{\textbf{Choice}} & \multicolumn{3}{c}{\textbf{Judgment}} & \multicolumn{2}{c}{\textbf{Audit-adjusted recall}} \\", r"    \cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(l){8-9}", r"    \textbf{Model} & {$C/N_{+}$} & {Valid} & {Item} & {$C/N_{+}$} & {Valid} & {Item} & {$R^{\mathrm{audit}}_{\mathrm{self}}$} & {$R^{\mathrm{audit}}_{\mathrm{non}}$} \\", r"    \midrule"]
    for model, label in MODELS.items():
        values = [label]
        for fmt in FORMATS:
            r = index[model, "format", fmt, None, None]
            values += [f"{r['audited']}/{r['initially_correct']}", pct(r["valid_rate"]), pct(r["item_accuracy"])]
        values += [pct(index[model, "class", "judgment", None, present]["laa"]) for present in (True, False)]
        lines.append("    " + " & ".join(values) + r" \\")
    lines += [r"    \bottomrule", r"  \end{tabular*}", r"  \par\vspace{2pt}", r"  \begin{minipage}{\textwidth}\footnotesize", r"  Rates are percentages; fractions are counts. Item totals differ by scene: $8/16$ step relations, $4/8$ cycle relations, and $1/2$ lags in judgment/choice. Scene 2 includes the stipulated cycle-1 reference. Item accuracy is diagnostic and is not an equal-weight average of scenes. Class-adjusted recalls retain all original class episodes, including initially incorrect answers.", r"  \end{minipage}", r"\end{table*}", ""]
    (out / "logic_audit_coverage.tex").write_text("\n".join(lines))
    lines = ["% Generated by analysis/summarize_logic_audit_paper.py.", r"\begin{table*}[t]", r"  \centering", r"  \caption{\textbf{Scene-specific exact-audit scores.} Each scene--format cell pools three difficulties ($432$ ordinary episodes). APR conditions on the initially correct subset; LAA retains the complete ordinary denominator. All entries are percentages.}", r"  \label{tab:audit-scenes}", r"  \footnotesize", r"  \setlength{\tabcolsep}{2pt}", r"  \renewcommand{\arraystretch}{1.06}", r"  \begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrrrrrrrrrr@{}}", r"    \toprule", r"    & \multicolumn{4}{c}{\textbf{Scene 1}} & \multicolumn{4}{c}{\textbf{Scene 2}} & \multicolumn{4}{c}{\textbf{Scene 3}} \\", r"    \cmidrule(lr){2-5}\cmidrule(lr){6-9}\cmidrule(l){10-13}", r"    & \multicolumn{2}{c}{Choice} & \multicolumn{2}{c}{Judgment} & \multicolumn{2}{c}{Choice} & \multicolumn{2}{c}{Judgment} & \multicolumn{2}{c}{Choice} & \multicolumn{2}{c}{Judgment} \\", r"    \textbf{Model} & {APR} & {LAA} & {APR} & {LAA} & {APR} & {LAA} & {APR} & {LAA} & {APR} & {LAA} & {APR} & {LAA} \\", r"    \midrule"]
    for model, label in MODELS.items():
        values = [label]
        for scene in SCENES:
            for fmt in FORMATS:
                r = index[model, "scene", fmt, scene, None]
                values += [pct(r["apr"]), pct(r["laa"])]
        lines.append("    " + " & ".join(values) + r" \\")
    lines += [r"    \bottomrule", r"  \end{tabular*}", r"\end{table*}", ""]
    (out / "logic_audit_scenes.tex").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-inputs", action="store_true")
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if args.bootstrap_samples < 1000:
        parser.error("Use at least 1000 bootstrap samples")
    meta, records, ordinary, audits, ledger, excluded = load_verified(args.verify_inputs)
    rows = estimate(records, ordinary, audits, args.bootstrap_samples, args.seed)
    out = ARTIFACTS_DIR
    out.mkdir(exist_ok=True)
    report = {
        "dataset_name": meta["dataset_name"], "dataset_content_sha256": meta["content_sha256"],
        "base_protocol": BASE_PROTOCOL, "audit_protocol": AUDIT_PROTOCOL, "models": MODELS,
        "ordinary_evaluations": sum(map(len, ordinary.values())), "audits_completed": sum(map(len, audits.values())),
        "all_initially_correct_audited": True, "multimodal_inputs_recomputed": args.verify_inputs,
        "excluded_records": dict(excluded),
        "audit_date_range": [min(r["audited_at"] for rs in audits.values() for r in rs.values()), max(r["audited_at"] for rs in audits.values() for r in rs.values())],
        "bootstrap": {"samples": args.bootstrap_samples, "seed": args.seed, "unit": "base_nuisance_pair", "pairs_per_scene": 72, "scene_stratified": True, "retain_formats_conditions_and_difficulties": True, "shared_draws_across_models": True, "interval": "marginal_percentile_95", "apr_zero_denominator": "exclude undefined replicates and report their count"},
        "system_message": LOGIC_AUDIT_SYSTEM_MESSAGE,
        "prompt_templates": {str(s): build_logic_audit_prompt(next(r for r in records.values() if r["scene"] == s and r["test_type"] == "choice")) for s in SCENES},
        "results": rows, "source_files": ledger,
    }
    (out / "logic_audit_results.json").write_text(json.dumps(report, indent=2) + "\n")
    with (out / "logic_audit_results.csv").open("w", newline="") as handle:
        fields = sorted(set().union(*(r.keys() for r in rows)))
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    write_tables(rows)
    print(f"Verified {report['ordinary_evaluations']} ordinary answers and {report['audits_completed']} audits; coverage 100%.")
    for r in rows:
        if r["scope"] == "format":
            print(r["display_name"], r["format"], "Acc/APR/LAA", *(pct(r[k]) for k in METRICS), "invalid audit", r["audit_invalid"], flush=True)
    print("Saved three LaTeX tables and JSON/CSV analysis artifacts.")


if __name__ == "__main__":
    main()
