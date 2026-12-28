#!/usr/bin/env python3
"""Build the compact main-paper experiment table and optional figures from frozen analyses.

Run from the VisuoSelf repository root:
    python3 analysis/summarize_experiment_main.py
Pass --plot-figures (requires matplotlib) to also render the two compact figures.
Does not call model APIs or recompute bootstrap samples.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from decimal import Decimal, ROUND_HALF_UP

import numpy as np

from _paths import ARTIFACTS_DIR, TABLES_DIR, repo_rel, should_plot_figures


def load_inputs(require_verified_inputs=False):
    inputs = {}
    provenance = []
    for name in ("simulation_results", "logic_audit_results", "realworld_results"):
        path = ARTIFACTS_DIR / f"{name}.json"
        raw = path.read_bytes()
        inputs[name] = json.loads(raw)
        provenance.append({"path": repo_rel(path),
                           "sha256": hashlib.sha256(raw).hexdigest()})
    sim, audit = inputs["simulation_results"], inputs["logic_audit_results"]
    assert sim["dataset_content_sha256"] == audit["dataset_content_sha256"]
    assert sim["input_verification_receipt_sha256"] == provenance[1]["sha256"]
    assert sim["ordinary_records"] == 38880
    assert audit["all_initially_correct_audited"]
    if require_verified_inputs:
        assert audit["multimodal_inputs_recomputed"]
        assert inputs["realworld_results"]["multimodal_inputs_recomputed"]
    return sim, audit, inputs["realworld_results"], provenance


def main_table(sim, audit):
    ordinary = {(r["model"], r["format"]): r for r in sim["results"]
                if r["scope"] == "format"}
    scenes = {(r["model"], r["format"], r["scene"]): r for r in sim["results"]
              if r["scope"] == "scene"}
    audited = {(r["model"], r["format"]): r for r in audit["results"]
               if r["scope"] == "format"}
    audit_scenes = {(r["model"], r["format"], r["scene"]): r for r in audit["results"]
                    if r["scope"] == "scene"}
    audit_by_model = {
        model: [audited[model, fmt] for fmt in ("choice", "judgment")]
        for model in sim["models"] if (model, "choice") in audited
    }
    ptc = {r["model"]: r for r in sim["ptc"] if r["scope"] == "overall"}
    rows = []
    for model, name in sim["models"].items():
        c, j = ordinary[model, "choice"], ordinary[model, "judgment"]
        assert c["n"] == j["n"] == ptc[model]["triplets"] == 1296
        row = {"model": model, "name": name, "choice_accuracy": c["accuracy"],
               "judgment_accuracy": j["accuracy"], "self_recall": j["self_recall"],
               "nonself_recall": j["nonself_recall"], "ptc": ptc[model]["ptc"]}
        for fmt in ("choice", "judgment"):
            scene_rows = [scenes[model, fmt, scene] for scene in (1, 2, 3)]
            assert all(r["n"] == 432 for r in scene_rows)
            assert sum(r["n"] for r in scene_rows) == ordinary[model, fmt]["n"]
            assert sum(r["correct"] for r in scene_rows) == ordinary[model, fmt]["correct"]
            for scene, result in enumerate(scene_rows, 1):
                row[f"{fmt}_s{scene}"] = result["accuracy"]
            a = audited.get((model, fmt))
            for metric in ("apr", "laa"):
                row[f"{fmt}_{metric}"] = None if a is None else a[metric]
            if a is not None:
                assert a["audited"] == a["initially_correct"]
                assert a["ordinary"] == ordinary[model, fmt]["n"]
                assert a["accuracy"] == ordinary[model, fmt]["accuracy"]
                assert np.isclose(a["laa"], a["accuracy"] * a["apr"])
        audit_rows = audit_by_model.get(model, [])
        if audit_rows:
            audited_count = sum(a["audited"] for a in audit_rows)
            item_count = sum(a["total_items"] for a in audit_rows)
            row["audit_valid"] = sum(a["valid"] for a in audit_rows) / audited_count
            row["audit_item_accuracy"] = (
                sum(a["correct_items"] for a in audit_rows) / item_count)
            model_scene_rows = []
            for scene in (1, 2, 3):
                scene_rows = [audit_scenes[model, fmt, scene]
                              for fmt in ("choice", "judgment")]
                model_scene_rows.extend(scene_rows)
                row[f"audit_s{scene}"] = (
                    sum(a["correct_items"] for a in scene_rows)
                    / sum(a["total_items"] for a in scene_rows))
            # Scene micro scores partition the existing all-scene totals.
            for count in ("audited", "valid", "correct_items", "total_items"):
                assert sum(a[count] for a in model_scene_rows) == sum(
                    a[count] for a in audit_rows)
        else:
            row["audit_valid"] = row["audit_item_accuracy"] = None
            for scene in (1, 2, 3):
                row[f"audit_s{scene}"] = None
        rows.append(row)
    assert len(rows) == 15 and sum(r["choice_apr"] is not None for r in rows) == 14
    primary = ("choice_s1", "choice_s2", "choice_s3", "choice_accuracy", "choice_laa",
               "judgment_s1", "judgment_s2", "judgment_s3", "judgment_accuracy", "judgment_laa", "ptc")
    def percentage(value):
        return Decimal(str(value * 100)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)

    ranks = {k: sorted({percentage(r[k]) for r in rows if r["model"] != "random"},
                       reverse=True)[:2] for k in primary}

    def cell(row, key):
        value = row[key]
        if value is None:
            return r"\textemdash"
        score = percentage(value)
        result = f"{score:.1f}"
        if row["model"] != "random" and key in ranks:
            if score == ranks[key][0]:
                result = r"\textcolor{scoreblue}{\textbf{" + result + "}}"
            elif score == ranks[key][1]:
                result = r"\textcolor{scorecoral}{\underline{" + result + "}}"
        return result

    lines = [r"% Generated by analysis/summarize_experiment_main.py from frozen analyses.",
             r"\begin{table*}[t]",
             r"\caption{\textbf{Simulation performance, exact audits, and cross-format consistency.}",
             r"All values are percentages. Avg. pools scenes; Self/Non-self are judgment recalls.",
             r"APR conditions on correct answers; LAA is accuracy $\times$ APR. Logic Audit reports item",
             r"accuracy on initially correct answers, pooled across formats; All weights scenes by required",
             r"item counts. Invalid outputs count as errors; \textemdash\ denotes no audit. Blue/red mark",
             r"best/second-best Choice/Judgment accuracy, LAA, and PTC among MLLMs. Full breakdowns and",
             r"audit validity appear in Appendices~\ref{app:complete-simulation} and~\ref{app:logic-audit}.}",
             r"\label{tab:main-results}",
             r"\centering", r"\fontsize{7.7}{9.4}\selectfont",
             r"\newcommand{\resultgroup}[1]{{\fontsize{8.1}{9.6}\selectfont\bfseries #1}}",
             r"\setlength{\tabcolsep}{1.8pt}", r"\renewcommand{\arraystretch}{1.04}",
             r"\newlength{\auditcolumnwidth}\settowidth{\auditcolumnwidth}{100.0}",
             r"\setlength{\arrayrulewidth}{0.3pt}\arrayrulecolor{black!65}",
             r"\setlength{\dashlinedash}{1.8pt}\setlength{\dashlinegap}{1.2pt}",
             r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}c|*{3}{c}",
             r">{\columncolor{avgshade}}c cc|*{3}{c}",
             r">{\columncolor{avgshade}}c cccc|*{4}{>{\columncolor{auditshade}}w{c}{\auditcolumnwidth}}|c@{}}",
             r"\hline",
             r"\rule[-3pt]{0pt}{13pt}& \multicolumn{6}{c|}{\resultgroup{Choice}} & \multicolumn{8}{c|}{\resultgroup{Judgment}} & \multicolumn{4}{c|}{\resultgroup{Logic Audit}} & \multicolumn{1}{c}{\resultgroup{Cross-format}} \\",
             r"\cdashline{2-20}",
             r"\rule[-2pt]{0pt}{12pt}\textbf{Model} & S1 & S2 & S3 & \multicolumn{1}{c}{\textbf{Avg.}} & APR & LAA",
             r"& S1 & S2 & S3 & \multicolumn{1}{c}{\textbf{Avg.}} & Self & Non-self & APR & LAA",
             r"& \multicolumn{1}{c}{S1} & \multicolumn{1}{c}{S2} & \multicolumn{1}{c}{S3} & \multicolumn{1}{c|}{\textbf{All}} & \textbf{PTC} \\",
             r"\hline"]
    keys = ("choice_s1", "choice_s2", "choice_s3", "choice_accuracy", "choice_apr", "choice_laa",
            "judgment_s1", "judgment_s2", "judgment_s3", "judgment_accuracy", "self_recall",
            "nonself_recall", "judgment_apr", "judgment_laa", "audit_s1", "audit_s2",
            "audit_s3", "audit_item_accuracy", "ptc")
    for row in rows:
        if row["model"] == "random":
            lines.append(r"\hline")
        lines.append(row["name"] + " & " + " & ".join(cell(row, k) for k in keys) + r" \\")
    lines += [r"\hline",
              r"\end{tabular*}", r"\arrayrulecolor{black}",
              r"\input{fig/radar_levels}", r"\end{table*}", ""]
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    (TABLES_DIR / "main_results.tex").write_text("\n".join(lines))
    return rows


def summary_figures(sim, physical):
    """Draw the full-model PTC plot and compact physical-recall plot (requires matplotlib)."""
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/visuoself-matplotlib")
    from plot_paper_figures import BLUE, CLAY, GRID, clean, plt, ptc_stack, save, setup
    choice = {r["model"]: r for r in sim["results"]
              if r["scope"] == "format" and r["format"] == "choice"}
    ptc = {r["model"]: r for r in sim["ptc"] if r["scope"] == "overall"}
    selected = tuple(sim["models"])
    counts = []
    for model in selected:
        c, p = choice[model], ptc[model]
        assert c["n"] == p["triplets"] == 1296
        components = (p["triplets_correct"], c["correct"] - p["triplets_correct"],
                      c["n"] - c["correct"])
        assert min(components) >= 0 and sum(components) == 1296
        counts.append(components)
    order = ("gpt-5.6-sol", "claude-opus-5", "gemini-2.5-pro",
             "Qwen/Qwen3-VL-32B-Thinking", "glm-5v-turbo")
    rows = [next(r for r in physical["results"] if r["model"] == m and r["scope"] == "overall")
            for m in order]
    setup()
    ptc_stack(sim)

    fig = plt.figure(figsize=(3.3, 1.45))
    ax = fig.add_axes([.34, .25, .40, .63])
    for metric, marker, color, number_x in (
            ("self_recall", "o", BLUE, 123),
            ("nonself_recall", "D", CLAY, 160)):
        means = np.array([r[metric] for r in rows]) * 100
        bounds = np.array([r[metric + "_ci95"] for r in rows]) * 100
        positions = np.arange(5)
        ax.errorbar(means, positions,
                    xerr=np.stack((means - bounds[:, 0], bounds[:, 1] - means)),
                    fmt=marker, color=color, ecolor=color, markersize=3.6,
                    markeredgewidth=.5, elinewidth=.8, capsize=1.8,
                    clip_on=False, zorder=3)
        for i, mean in enumerate(means):
            ax.text(number_x, positions[i], f"{mean:.1f}", color=color,
                    ha="right", va="center", fontsize=8.3, clip_on=False)
        heading = "Self" if metric == "self_recall" else "Non-self"
        ax.text(number_x, -.69, heading, color=color, ha="right", va="bottom",
                fontsize=8, clip_on=False)
    ax.set_yticks(range(5), [r["display_name"].replace("Qwen3-VL-32B-Thinking",
                                                     "Qwen3-VL-32B-T") for r in rows], fontsize=8)
    ax.set(xlim=(0, 100), ylim=(4.4, -.75), xlabel="Recall (%)")
    ax.xaxis.label.set_size(8.5)
    ax.set_xticks([0, 50, 100])
    ax.grid(axis="x", color=GRID, lw=.5)
    clean(ax)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    save(fig, "physical_recall_summary")
    return {"ptc_models": list(selected), "ptc_counts": counts, "physical": rows,
            "layout": "Full 15-row single-column PTC stack and compact physical dot-with-interval plot",
            "outputs": {"ptc": "figures/ptc_outcome_stack.pdf",
                        "physical": "figures/physical_recall_summary.pdf"}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot-figures", action="store_true", help="Render optional matplotlib figures (skipped by default).")
    parser.add_argument("--require-verified-inputs", action="store_true", help="Require prior --verify-inputs receipts.")
    args = parser.parse_args()
    sim, audit, physical, provenance = load_inputs(args.require_verified_inputs)
    rows = main_table(sim, audit)
    figure = summary_figures(sim, physical) if should_plot_figures(args.plot_figures) else None
    ledger = {"sources": provenance, "main_table": rows, "figure": figure}
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    (ARTIFACTS_DIR / "experiment_summary.json").write_text(json.dumps(ledger, indent=2) + "\n")
    msg = "Generated main table and source-hash ledger"
    if figure is not None:
        msg += " (plus two compact figures)"
    print(msg + ".")


if __name__ == "__main__":
    main()
