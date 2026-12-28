#!/usr/bin/env python3
"""Create optional main-paper figures (requires matplotlib).

Run from the VisuoSelf repository root:
    python3 analysis/plot_paper_figures.py
Uses the verified simulation/audit/physical snapshots; never calls model APIs.
All plotted percentages retain invalid responses as incorrect. Error bars are
the existing scene-stratified nuisance-pair bootstrap intervals, not SDs.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/visuoself-matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Patch, Rectangle
import numpy as np
from PIL import Image

from _paths import (
    ARTIFACTS_DIR, FIGURES_DIR, PROJECT,
    configure_matplotlib_font, repo_rel, resolve_repo_path,
)

DATASET = PROJECT / "datasets/visuoself_diverse_v7"
OUT = FIGURES_DIR
INK = "#293C4B"
BLUE = "#4A6680"
TEAL = "#51867C"
CLAY = "#B77562"
GOLD = "#AB9154"
GRAY = "#BDC4C9"
GRID = "#E1E5E8"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load(name):
    path = ARTIFACTS_DIR / name
    raw = path.read_bytes()
    return json.loads(raw), {"path": repo_rel(path), "sha256": sha(raw)}


def checked_file(entry):
    raw = resolve_repo_path(entry["path"]).read_bytes()
    assert sha(raw) == entry["sha256"], entry["path"]
    return raw


def setup():
    family = configure_matplotlib_font(matplotlib, font_manager)
    plt.rcParams.update({
        "font.family": family,
        "font.size": 8.5, "axes.labelsize": 9, "axes.titlesize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "text.color": INK, "axes.labelcolor": INK,
        "xtick.color": INK, "ytick.color": INK,
        "axes.edgecolor": "#A7B0B6", "axes.linewidth": 0.6,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    OUT.mkdir(parents=True, exist_ok=True)
    return family


def save(fig, stem):
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.025)
    fig.savefig(OUT / f"{stem}.png", dpi=400, bbox_inches="tight", pad_inches=0.025)
    plt.close(fig)


def clean(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=2.5, width=0.6)
    ax.set_axisbelow(True)


def scatter(simulation):
    by_format = {(r["model"], r["format"]): r for r in simulation["results"] if r["scope"] == "format"}
    highlights = {
        "gpt-5.6-sol": (BLUE, (80, 10)),
        "claude-opus-5": (CLAY, (80, 44)),
        "gemini-2.5-pro": (TEAL, (77, 87)),
        "gemini-2.5-flash": (GOLD, (58, 31)),
    }
    fig, ax = plt.subplots(figsize=(3.3, 2.45))
    fig.subplots_adjust(left=0.16, right=0.985, bottom=0.19, top=0.98)
    ax.axvline(50, color="#9FA9AE", linewidth=0.7, linestyle=(0, (3, 3)))
    ax.axhline(50, color="#9FA9AE", linewidth=0.7, linestyle=(0, (3, 3)))
    ax.add_patch(Rectangle((50, 0), 17, 8, facecolor="#EDF0F2", edgecolor="none", zorder=0))
    plotted = []
    for model, name in simulation["models"].items():
        if model == "random":
            continue
        c, j = by_format[model, "choice"], by_format[model, "judgment"]
        x, y = 100 * c["accuracy"], 100 * j["nonself_recall"]
        color = highlights.get(model, ("#8F9DA5", None))[0]
        ax.scatter(x, y, s=28 if model in highlights else 16, color=color,
                   edgecolors="white", linewidths=0.45, zorder=4, clip_on=False)
        if model in highlights:
            xci, yci = np.array(c["accuracy_ci95"]) * 100, np.array(j["nonself_recall_ci95"]) * 100
            ax.errorbar(x, y, xerr=[[x-xci[0]], [xci[1]-x]],
                        yerr=[[y-yci[0]], [yci[1]-y]], fmt="none", color=color,
                        linewidth=0.7, capsize=1.7, zorder=3)
            ax.annotate(name, (x, y), highlights[model][1], ha="center", fontsize=8,
                        color=color, arrowprops={"arrowstyle": "-", "color": color, "lw": 0.6},
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.4})
        plotted.append({"model": model, "name": name, "choice_accuracy": c["accuracy"],
                        "nonself_recall": j["nonself_recall"],
                        "choice_ci95": c["accuracy_ci95"], "nonself_ci95": j["nonself_recall_ci95"],
                        "highlighted": model in highlights})
    count = sum(p["nonself_recall"] < .08 for p in plotted)
    assert count == 10 and len(plotted) == 14
    ax.annotate("10 models below 8%", (60, 3), (58, 15), ha="center", fontsize=7.5,
                color="#637680", arrowprops={"arrowstyle": "-", "color": "#8F9DA5", "lw": 0.6})
    ax.set(xlim=(46, 100), ylim=(0, 100), xlabel="Choice accuracy (%)", ylabel="Non-self recall (%)")
    ax.set_xticks([50, 60, 70, 80, 90, 100]); ax.set_yticks([0, 25, 50, 75, 100])
    clean(ax)
    save(fig, "choice_nonself_scatter")
    return plotted


def ptc_stack(simulation):
    choice = {r["model"]: r for r in simulation["results"] if r["scope"] == "format" and r["format"] == "choice"}
    ptc = {r["model"]: r for r in simulation["ptc"] if r["scope"] == "overall"}
    models = list(simulation["models"])
    rows = []
    for model in models:
        c, p = choice[model], ptc[model]
        assert c["n"] == p["triplets"] == 1296 and c["correct"] == p["choice_correct"]
        counts = [p["triplets_correct"], c["correct"] - p["triplets_correct"], c["n"] - c["correct"]]
        assert min(counts) >= 0 and sum(counts) == 1296
        rows.append({"model": model, "name": simulation["models"][model],
                     "all_three_correct": counts[0], "choice_correct_judgment_failure": counts[1],
                     "choice_incorrect": counts[2], "n": 1296, "ptc_ci95": p["ptc_ci95"]})
    values = np.array([[r[k] / r["n"] * 100 for k in ("all_three_correct", "choice_correct_judgment_failure", "choice_incorrect")] for r in rows])
    fig = plt.figure(figsize=(3.3, 3.65))
    ax = fig.add_axes([0.39, 0.12, 0.48, 0.74])
    y = np.arange(len(rows))
    left = np.zeros(len(rows))
    for column, color in enumerate((TEAL, CLAY, GRAY)):
        ax.barh(y, values[:, column], left=left, height=.60, color=color, edgecolor="white", linewidth=.25)
        left += values[:, column]
    for i, row in enumerate(rows):
        ax.text(122, i, f"{100*row['all_three_correct']/row['n']:.1f}", ha="right", va="center", fontsize=7.8, clip_on=False)
    ax.text(122, -1.1, "PTC", ha="right", fontsize=8, clip_on=False)
    ax.axhline(13.5, color="#A7B0B6", lw=.6)
    ax.set_yticks(y, [r["name"] for r in rows], fontsize=7.6)
    ax.set(xlim=(0, 100), ylim=(14.7, -.65), xlabel="Matched triplets (%)")
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.grid(axis="x", color=GRID, lw=.5)
    ax.tick_params(axis="y", length=0)
    clean(ax)
    handles = [Patch(facecolor=c, label=l) for c,l in zip((TEAL, CLAY, GRAY),
        ("All three correct (PTC)", "Choice correct; judgment(s) wrong", "Choice wrong"))]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.0, 1.0),
               frameon=False, fontsize=8, handlelength=1.1, labelspacing=.3)
    save(fig, "ptc_outcome_stack")
    return rows


def physical_recall(physical):
    order = ("gpt-5.6-sol", "claude-opus-5", "gemini-2.5-pro", "Qwen/Qwen3-VL-32B-Thinking", "glm-5v-turbo")
    rows = [next(r for r in physical["results"] if r["model"] == m and r["scope"] == "overall") for m in order]
    names = [r["display_name"].replace("Qwen3-VL-32B-Thinking", "Qwen3-VL-32B\nThinking") for r in rows]
    fig = plt.figure(figsize=(3.3, 2.2))
    ax = fig.add_axes([.35, .19, .62, .69])
    for metric, offset, color in (("self_recall", -.17, BLUE), ("nonself_recall", .17, CLAY)):
        means = np.array([r[metric] for r in rows]) * 100
        bounds = np.array([r[metric+"_ci95"] for r in rows]) * 100
        positions = np.arange(5) + offset
        ax.barh(positions, means, height=.29, color=color, zorder=2)
        ax.errorbar(means, positions, xerr=np.stack((means-bounds[:,0], bounds[:,1]-means)),
                    fmt="none", ecolor=INK, elinewidth=.65, capsize=1.7, zorder=3)
        for i, mean in enumerate(means):
            if mean >= 25:
                ax.text(mean*.5, positions[i], f"{mean:.1f}", color="white", ha="center", va="center", fontsize=8)
            else:
                ax.text(bounds[i,1]+2, positions[i], f"{mean:.1f}", color=INK, ha="left", va="center", fontsize=8)
    ax.set_yticks(range(5), names, fontsize=8)
    ax.set(xlim=(0,106), ylim=(4.6,-.6), xlabel="Recall (%)")
    ax.set_xticks([0,25,50,75,100]); ax.grid(axis="x", color=GRID, lw=.5)
    clean(ax); ax.tick_params(axis="y", length=0)
    fig.legend(handles=[Patch(facecolor=BLUE,label="Self"),Patch(facecolor=CLAY,label="Non-self")],
               loc="upper right", bbox_to_anchor=(.985,1.015), ncol=2, frameon=False,
               fontsize=8.5, handlelength=1.0, columnspacing=1.2)
    save(fig, "physical_recall_bars")
    return rows


def dataset_records(ids):
    selected = {}
    for line in (DATASET/"manifest.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["episode_id"] not in ids: continue
        raw = (DATASET/row["record_path"]).read_bytes()
        assert sha(raw) == row["record_sha256"]
        selected[row["episode_id"]] = json.loads(raw)
    assert set(selected) == set(ids)
    return selected


def audit_case(audit, provenance):
    """Verify the appendix audit example without generating a figure."""
    source = next(e for e in audit["source_files"] if e["kind"] == "audit" and
                  "/gpt-5.6-sol/" in e["path"] and "e1152e1440ba" in e["path"])
    response = json.loads(checked_file(source)); provenance.append(source)
    record = dataset_records([response["episode_id"]])[response["episode_id"]]
    assert record["scene"] == 1 and record["difficulty_level"] == 3
    assert record["test_type"] == "choice" and record["answer_index"] == 1
    report = {c["candidate"]: c["step_relations"] for c in response["parsed_logic_audit_response"]["candidates"]}
    expected = {i: ["match" if np.allclose(s["command"]["delta"],s["applied_commands"][str(i)],rtol=1e-7,atol=1e-9) else "mismatch" for s in record["steps"]] for i in (1,2)}
    correct = sum(a==b for i in (1,2) for a,b in zip(expected[i],report[i]))
    assert correct == response["logic_audit_score"]["correct_items"] == 14
    assert response["initial_correct"] and not response["logic_audit_pass"]
    errors=[]
    for arm in (1, 2):
        for t in range(8):
            if expected[arm][t] != report[arm][t]:
                errors.append({"candidate":arm,"step":t+1,"expected":expected[arm][t],"reported":report[arm][t]})
    assert [e["step"] for e in errors] == [5,7]
    return {"episode_id":record["episode_id"],"model":"gpt-5.6-sol","initial_correct":True,
            "audit_exact":False,"correct_items":correct,"total_items":16,"expected":expected,"reported":report,"errors":errors}


def matched_case(case):
    ids=case["episode_ids"]
    records=dataset_records(ids)
    rows=[records[e] for e in ids]
    assert len({r["nuisance_pair_id"] for r in rows})==1
    assert all(r["scene"] == 3 and r["difficulty_level"] == 3 and len(r["steps"]) == 8 for r in rows)
    assert [r["answer_index"] for r in rows] == [2,1,2]
    assert [r["target_present"] for r in rows] == [True,True,False]
    for t in range(8):
        steps=[r["steps"][t] for r in rows]
        assert steps[0]["command"] == steps[1]["command"] == steps[2]["command"]
        assert steps[0]["applied_commands"]["2"] == steps[1]["applied_commands"]["1"]
        assert steps[0]["applied_commands"]["1"] == steps[2]["applied_commands"]["1"]
        assert steps[1]["applied_commands"]["1"] == steps[0]["command"]["delta"]
        previous=rows[0]["steps"][t-1]["command"]["delta"] if t else [0.,0.,0.,0.]
        assert steps[2]["applied_commands"]["1"] == previous
    images=[]
    fig=plt.figure(figsize=(3.3,2.15))
    x0=.005;col_width=.33
    for col,title in enumerate(("Choice","Self judgment","Non-self judgment")):
        fig.text(x0+col*col_width+col_width/2,.975,title,ha="center",va="top",fontsize=8)
    for row,step in enumerate((1,2)):
        top=.87-row*.32
        coordinate=3 if step==1 else 2
        joint="wrist" if step==1 else "elbow"
        delta=rows[0]["steps"][step-1]["command"]["delta"][coordinate]
        text=f"Step {step}: {joint} {delta:+.3f}"
        fig.text(.005,top+.035,text,fontsize=7.7)
        for col,record in enumerate(rows):
            e=record["steps"][step-1]["evidence"]
            path=DATASET/e["path"];assert sha(path.read_bytes())==e["sha256"]
            with Image.open(path) as im:
                assert im.size==(1536,338)
                # Original signed-change tile, with its header and pixels intact.
                tile=np.asarray(im.convert("RGB"))[:,1024:1536,:]
            ax=fig.add_axes([x0+col*col_width,top-.225,col_width-.008,.225])
            ax.imshow(tile);ax.axis("off")
            images.append({"episode_id":record["episode_id"],"step":step,"path":e["path"],"sha256":e["sha256"],"crop_xyxy":[1024,0,1536,338]})
    for j,title in enumerate(("Choice", "Self arm", "Non-self arm")):
        fig.text(.47+j*.205,.255,title,ha="center",va="center",fontsize=7.2)
    names=("Ground truth","GPT-5.6-Sol","Claude Opus 5")
    cells=[("arm 2","self","non-self"),("arm 2","self","self"),("arm 2","self","non-self")]
    for i,name in enumerate(names):
        y=.21-i*.068
        fig.text(.005,y,name,fontsize=7.7,va="center")
        for j,value in enumerate(cells[i]):
            color=CLAY if (i,j)==(1,2) else (TEAL if i else INK)
            fig.text(.47+j*.205,y,value,ha="center",va="center",fontsize=7.7,color=color)
    for model,expected_choices in (("gpt-5.6-sol",[2,1,1]),("claude-opus-5",[2,1,2])):
        assert [r["choice"] for r in case["results"][model]]==expected_choices
    save(fig,"matched_format_case")
    return {"selection":case["selection"],"episode_ids":ids,"displayed_steps":[1,2],
            "display":"unaltered signed-change tiles only; full before/after/change panels in appendix",
            "images":images,"responses":{"gpt-5.6-sol":[2,1,1],"claude-opus-5":[2,1,2]}}


def main():
    font_family = setup()
    simulation,sim_source=load("simulation_results.json")
    audit,audit_source=load("logic_audit_results.json")
    physical,physical_source=load("realworld_results.json")
    case,case_source=load("qualitative_cases.json")
    assert simulation["input_verification_receipt_sha256"]==audit_source["sha256"]
    assert simulation["dataset_content_sha256"]==audit["dataset_content_sha256"]
    assert simulation["ordinary_records"]==38880 and audit["multimodal_inputs_recomputed"] and physical["multimodal_inputs_recomputed"]
    for entry in simulation["source_files"]:checked_file(entry)
    for entry in physical["source_result_files"]:checked_file(entry)
    provenance=[sim_source,audit_source,physical_source,case_source]
    output={"font_family": font_family,
            "simulation_dataset_sha256":simulation["dataset_content_sha256"],
            "physical_dataset_sha256":physical["dataset_content_sha256"],
            "source_files_verified":38880+len(physical["source_result_files"]),
            "ci":"Existing 5,000-draw scene-stratified base-pair bootstrap, seed 2026.",
            "scatter":scatter(simulation),"ptc_outcomes":ptc_stack(simulation),
            "physical":physical_recall(physical),"audit_case":audit_case(audit,provenance),
            "matched_case":matched_case(case),"analysis_inputs":provenance}
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    (ARTIFACTS_DIR / "main_figure_data.json").write_text(json.dumps(output,indent=2,ensure_ascii=False)+"\n")
    print("Generated four figures (PDF + PNG) and verified the appendix audit case.")


if __name__=="__main__":
    main()
