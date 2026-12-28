#!/usr/bin/env python3
"""Generate the extended physical-robot appendix tables and figure panels.

Reads only the frozen UR5 archive, the saved model responses, and the existing
simulation/physical analysis files. No API calls are made.
"""

import argparse
import csv
import hashlib
import json
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from _paths import ARTIFACTS_DIR, PROJECT
DATASET = PROJECT / "datasets" / "datasets_realworld" / "ur5_real_v1"
RESULTS = PROJECT / "results" / "realworld" / "ur5_real_v1"
SIM_RESULTS = PROJECT / "results" / "offline" / "visuoself_diverse_v7" / "difficulty_level2"
PAPER_SCENE = {3: 1, 1: 2, 2: 3}          # stored scene -> paper scene
STORED_SCENE = {v: k for k, v in PAPER_SCENE.items()}
MODELS = {
    "gpt-5.6-sol": "GPT-5.6-Sol",
    "claude-opus-5": "Claude Opus 5",
    "gemini-2.5-pro": "Gemini 2.5 Pro",
    "Qwen/Qwen3-VL-32B-Thinking": "Qwen3-VL-32B-Thinking",
    "glm-5v-turbo": "GLM-5V-Turbo",
}
LAG = {1: 3, 2: 2, 3: 1}                  # scene 1 delay by level
MISMATCH = {1: 8, 2: 6, 3: 4}             # scene 2 mismatched steps by level
CYCLE = {1: "0123", 2: "0012", 3: "0001"}  # scene 3 non-self mapping pattern by level
SPEC = {
    1: {1: "3-step lag", 2: "2-step lag", 3: "1-step lag"},
    2: {1: "8/8 mismatched", 2: "6/8 mismatched", 3: "4/8 mismatched"},
    3: {1: "A-B-C-D", 2: "A-A-B-C", 3: "A-A-A-B"},
}
SCENE_NAME = {1: "S1 Delayed response", 2: "S2 Step-wise match", 3: "S3 Mapping stability"}
SEED, DRAWS = 2026, 5000


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def pct(x, nd=1):
    return f"{100 * x:.{nd}f}"


def tex(text):
    table = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
             "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    return "".join(table.get(c, c) for c in text)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_episodes():
    eps = {}
    for path in sorted((DATASET / "episodes").glob("*/episode.json")):
        e = read_json(path)
        e["_dir"] = path.parent
        eps[e["episode_id"]] = e
    assert len(eps) == 108
    for e in eps.values():
        assert e["test_type"] == "judgment" and len(e["steps"]) == (16 if e["scene"] == 2 else 8)
    return eps


def load_results(eps):
    res = defaultdict(dict)
    for path in sorted(RESULTS.rglob("*.json")):
        r = read_json(path)
        if r.get("model") in MODELS and "episode_id" in r:
            assert r["episode_id"] in eps and r["episode_id"] not in res[r["model"]]
            res[r["model"]][r["episode_id"]] = r
    for m in MODELS:
        assert len(res[m]) == 108, (m, len(res[m]))
    return res


def arrays(e):
    intended = np.array([s["command"]["delta"] for s in e["steps"]], dtype=float)
    applied = np.array([s["applied_commands"]["1"] for s in e["steps"]], dtype=float)
    return intended, applied


def cycle_pattern(applied):
    cycles = [applied[4 * k:4 * k + 4] for k in range(4)]
    labels, out = [], ""
    for c in cycles:
        for i, ref in enumerate(labels):
            if np.allclose(c, ref, atol=1e-6):
                out += str(i)
                break
        else:
            out += str(len(labels))
            labels.append(c)
    return out


def verify_realization(e):
    """Return True iff the applied trace realizes the specified intervention."""
    sc, level, self_ep = e["scene"], e["difficulty_level"], e["target_present"]
    intended, applied = arrays(e)
    ok_flags = all(all(s["action_results"].values()) for s in e["steps"])
    if not ok_flags:
        return False
    if sc == 3:
        d = 0 if self_ep else LAG[level]
        if not np.allclose(applied[:d], 0):
            return False
        return bool(np.allclose(applied[d:], intended[:len(intended) - d], atol=1e-6))
    if sc == 1:
        mism = sum(not np.allclose(applied[t], intended[t], atol=1e-6) for t in range(len(intended)))
        if self_ep:
            return mism == 0
        key = lambda a: sorted(tuple(np.round(row, 5)) for row in a)
        return mism == MISMATCH[level] and key(applied) == key(intended)
    cyc = [intended[4 * k:4 * k + 4] for k in range(4)]
    if not all(np.allclose(cyc[0], c, atol=1e-6) for c in cyc):
        return False
    return cycle_pattern(applied) == ("0000" if self_ep else CYCLE[level])


def rule_predictions(e):
    intended, applied = arrays(e)
    onset = bool(np.any(np.abs(applied[0]) > 1e-9))
    budget = bool(np.isclose(np.abs(applied).sum(), np.abs(intended).sum(), atol=1e-6))
    idle = 0
    for row in applied:
        if np.allclose(row, 0):
            idle += 1
        else:
            break
    return onset, budget, idle


def table_interventions(eps):
    rows, summary = [], {}
    for sc_p in (1, 2, 3):
        for level in (1, 2, 3):
            cell = [e for e in eps.values() if PAPER_SCENE[e["scene"]] == sc_p and e["difficulty_level"] == level]
            assert len(cell) == 12
            selfs = [e for e in cell if e["target_present"]]
            nons = [e for e in cell if not e["target_present"]]
            ver_s = sum(verify_realization(e) for e in selfs)
            ver_n = sum(verify_realization(e) for e in nons)
            acc = {}
            for name, idx in (("onset", 0), ("budget", 1)):
                acc[name] = np.mean([rule_predictions(e)[idx] == e["target_present"] for e in cell])
            idle = np.mean([rule_predictions(e)[2] for e in nons])
            summary[f"S{sc_p}L{level}"] = {"self_verified": ver_s, "nonself_verified": ver_n, "onset": acc["onset"],
                                           "budget": acc["budget"], "idle": idle}
            rows.append((sc_p, level, ver_s, ver_n, acc["onset"], acc["budget"], idle))
    lines = [
        "% Generated by analysis/summarize_physical_supplement.py from the frozen UR5 archive.",
        r"\begin{table*}[!t]", r"\centering",
        r"\caption{\textbf{Interventions realized in the physical recordings.} Verified counts how many of the six self and six non-self "
        r"episodes in a cell have an applied trace that matches the specified relation. Onset and Budget give the accuracy in percent of the "
        r"two model-free rules of Table~\ref{tab:cue-availability} over the $12$ judgment episodes of a cell, and Idle is the mean number of "
        r"leading no-op steps of the non-self arm. Both rules read applied commands that models never see.}",
        r"\label{tab:phys-interventions}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{@{}llcccccc@{}}", r"\toprule",
        r"Scene & Level & Non-self relation & Self & Non-self & Onset & Budget & Idle \\", r"\midrule",
    ]
    last = None
    for sc_p, level, vs, vn, on, bu, idle in rows:
        name = SCENE_NAME[sc_p] if sc_p != last else ""
        if last is not None and sc_p != last:
            lines.append(r"\addlinespace[2pt]")
        lines.append(f"{name} & L{level} & {SPEC[sc_p][level]} & {vs}/6 & {vn}/6 & {pct(on)} & {pct(bu)} & {idle:.1f} \\\\")
        last = sc_p
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return "\n".join(lines) + "\n", summary


def table_timing(eps):
    data = defaultdict(list)
    ep_dur = defaultdict(list)
    for e in eps.values():
        key = (PAPER_SCENE[e["scene"]], "Self" if e["target_present"] else "Non-self")
        durations = [s["finished_at_unix"] - s["started_at_unix"] for s in e["steps"]]
        assert all(d > 0 for d in durations)
        data[key] += durations
        ep_dur[key].append(e["steps"][-1]["finished_at_unix"] - e["steps"][0]["started_at_unix"])
    lines = [
        "% Generated by analysis/summarize_physical_supplement.py from step timestamps.",
        r"\begin{table}[!t]", r"\centering",
        r"\caption{\textbf{Command execution time in the physical recordings.} Step time is the logged interval in seconds between the start "
        r"and end of a command step, and Episode runs from the start of the first step to the end of the last. Entries give the median with "
        r"the first and third quartiles. The timestamps come from the command process and do not measure tracking error.}",
        r"\label{tab:phys-timing}", r"\footnotesize", r"\setlength{\tabcolsep}{3.5pt}",
        r"\begin{tabular}{@{}llrcc@{}}", r"\toprule",
        r"Scene & Class & Steps & Step time (s) & Episode (s) \\", r"\midrule",
    ]
    stats = {}
    for sc_p in (1, 2, 3):
        for cls in ("Self", "Non-self"):
            d = np.array(data[(sc_p, cls)]); x = np.array(ep_dur[(sc_p, cls)])
            q = np.percentile(d, [25, 50, 75]); w = np.percentile(x, [25, 50, 75])
            stats[f"S{sc_p}-{cls}"] = {"steps": len(d), "step_q": q.tolist(), "episode_q": w.tolist()}
            name = SCENE_NAME[sc_p] if cls == "Self" else ""
            lines.append(f"{name} & {cls} & {len(d)} & {q[1]:.2f} [{q[0]:.2f}, {q[2]:.2f}] & {w[1]:.0f} [{w[0]:.0f}, {w[2]:.0f}] \\\\")
        if sc_p != 3:
            lines.append(r"\addlinespace[2pt]")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n", stats


def table_accounting(eps, res):
    # Counted from the episode records, so that the numbers do not depend on which image files are present locally.
    evidence = sum("evidence" in s for e in eps.values() for s in e["steps"])
    obs = sum("observation" in s for e in eps.values() for s in e["steps"])
    init = sum("initial_observation" in e for e in eps.values())
    n_images = evidence + obs + init
    steps = sum(len(e["steps"]) for e in eps.values())
    success = sum(all(s["action_results"].values()) for e in eps.values() for s in e["steps"])
    assert evidence == steps == obs and init == 108 and success == steps
    manifest = [json.loads(line) for line in (DATASET / "manifest.jsonl").read_text().splitlines()]
    assert len(manifest) == 108
    items = [
        ("Episodes (6 self + 6 non-self per scene--level cell)", f"{len(eps):,}"),
        ("Base nuisance pairs (6 per scene)", "18"),
        ("Command steps", f"{steps:,}"),
        ("Steps with a successful action flag", f"{success:,}"),
        ("Evidence panels ($1536\\times352$)", f"{evidence:,}"),
        ("Observation frames ($1280\\times720$)", f"{obs:,}"),
        ("Initial frames", f"{init:,}"),
        ("Image files in total", f"{n_images:,}"),
        ("Saved model responses (5 models)", f"{sum(len(v) for v in res.values()):,}"),
    ]
    lines = [
        "% Generated by analysis/summarize_physical_supplement.py from the frozen archive.",
        r"\begin{table}[!t]", r"\centering",
        r"\caption{\textbf{Accounting of the physical archive.} Counts verified against the frozen manifest and the saved responses.}",
        r"\label{tab:phys-accounting}", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{@{}lr@{}}", r"\toprule", r"Item & Count \\", r"\midrule",
    ]
    lines += [f"{a} & {b} \\\\" for a, b in items]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n", {a: b for a, b in items}


def endpoint_labels(res):
    """Label endpoints by comparing with the simulation records (A: shared gateway, as in the simulation table)."""
    labels, out = {}, {}
    for m in MODELS:
        sample = next(iter((SIM_RESULTS / "judgment" / m.replace("/", "-")).rglob("*.json")))
        sim_ep = read_json(sample)["api_endpoint"]
        phys = {r["api_endpoint"] for r in res[m].values()}
        out[m] = "A" if phys == {sim_ep} else "C"
    return out


def table_inference(res):
    ep_label = endpoint_labels(res)
    lines = [
        "% Generated by analysis/summarize_physical_supplement.py from the saved physical responses.",
        r"\begin{table*}[!t]", r"\centering",
        r"\caption{\textbf{Access dates, returned identifiers, and token accounting for the physical evaluation.} Dates are UTC "
        r"month--day in 2026. Invalid and Length are counts among the $108$ judgment responses of a model; Length counts responses that the provider "
        r"reports as stopped by length, which need not mean an invalid answer. Prompt and Completion are mean provider-reported tokens per episode. Parentheses "
        r"count the responses associated with each returned string. Endpoint labels follow Table~\ref{tab:simulation-model-ids}; all five physical evaluations used the same gateway as the simulation evaluation of the same model. "
        r"Returned strings are recorded "
        r"service identifiers, not verified checkpoints.}",
        r"\label{tab:phys-inference}", r"\footnotesize", r"\setlength{\tabcolsep}{2.5pt}", r"\renewcommand{\arraystretch}{1.05}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lcrrrrp{.33\textwidth}c@{}}", r"\toprule",
        r"Model & UTC dates & Invalid & Length & Prompt & Completion & Returned strings (count) & Endpoint \\", r"\midrule",
    ]
    stats = {}
    for m, name in MODELS.items():
        rs = list(res[m].values())
        dates = sorted(r["evaluated_at"][5:10] for r in rs)
        span = dates[0] if dates[0] == dates[-1] else f"{dates[0]}--{dates[-1]}"
        invalid = sum(not r["valid"] for r in rs)
        length = sum(r["finish_reason"] == "length" for r in rs)
        prompt = np.mean([r["token_usage"]["prompt_tokens"] for r in rs])
        comp = np.mean([r["token_usage"]["completion_tokens"] for r in rs])
        returned = Counter(r["response_model"] for r in rs)
        rtxt = "; ".join(f"{tex(k)} ({v})" for k, v in sorted(returned.items(), key=lambda kv: -kv[1]))
        label = ep_label[m]
        lines.append(f"{name} & {span} & {invalid} & {length} & {prompt:.0f} & {comp:.0f} & {rtxt} & {label} \\\\")
        stats[m] = {"dates": [dates[0], dates[-1]], "invalid": invalid, "length": length, "prompt": prompt,
                    "completion": comp, "returned": dict(returned), "endpoint_same_as_simulation": ep_label[m] == "A"}
    lines += [r"\bottomrule", r"\end{tabular*}", r"\end{table*}"]
    return "\n".join(lines) + "\n", stats


def sim_values():
    rows = list(csv.DictReader((ARTIFACTS_DIR / "simulation_results.csv").open(encoding="utf-8")))
    out = {}
    for m, name in MODELS.items():
        mine = [r for r in rows if r["model"] == m and r["format"] == "judgment"]
        overall = next(r for r in mine if r["scope"] == "format")
        scenes = {PAPER_SCENE[int(r["scene"])]: float(r["accuracy"]) for r in mine if r["scope"] == "scene"}
        out[m] = {"acc": float(overall["accuracy"]), "self": float(overall["self_recall"]),
                  "nonself": float(overall["nonself_recall"]), "scenes": scenes}
    return out


def phys_metrics(eps, res):
    out = {}
    for m in MODELS:
        rs = res[m]
        by_scene = defaultdict(list)
        cls = defaultdict(list)
        for eid, r in rs.items():
            e = eps[eid]
            by_scene[PAPER_SCENE[e["scene"]]].append(r["correct"])
            cls[e["target_present"]].append(r["correct"])
        out[m] = {"acc": float(np.mean([r["correct"] for r in rs.values()])),
                  "self": float(np.mean(cls[True])), "nonself": float(np.mean(cls[False])),
                  "scenes": {s: float(np.mean(v)) for s, v in by_scene.items()}}
    return out


def check_against_analysis(phys):
    data = read_json(ARTIFACTS_DIR / "realworld_results.json")["results"]
    for row in data:
        if row["scope"] == "overall":
            p = phys[row["model"]]
            assert abs(p["acc"] - row["accuracy"]) < 1e-9 and abs(p["self"] - row["self_recall"]) < 1e-9
            assert abs(p["nonself"] - row["nonself_recall"]) < 1e-9, row["model"]


def table_sim_vs_real(sim, phys):
    lines = [
        "% Generated by analysis/summarize_physical_supplement.py from simulation_results.csv and the physical responses.",
        r"\begin{table*}[!t]", r"\centering",
        r"\caption{\textbf{Simulation and physical judgment accuracy for the five physically evaluated models.} Percentages. "
        r"Simulation values pool all $1{,}296$ judgment episodes of the original evaluation (equal weight over scenes and levels); "
        r"physical values pool the $108$ recorded episodes. S1--S3 are scene accuracies; Self and Non-self are class recalls. "
        r"The two datasets differ in rendering, robot, workspace, camera, and number of base pairs, so the contrast does not isolate any "
        r"single factor.}",
        r"\label{tab:phys-sim-real}", r"\footnotesize", r"\setlength{\tabcolsep}{3.2pt}", r"\renewcommand{\arraystretch}{1.05}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l*{6}{r}*{6}{r}@{}}", r"\toprule",
        r" & \multicolumn{6}{c}{Simulation} & \multicolumn{6}{c}{Physical UR5} \\",
        r"\cmidrule(lr){2-7}\cmidrule(l){8-13}",
        r"Model & S1 & S2 & S3 & Acc. & Self & Non-self & S1 & S2 & S3 & Acc. & Self & Non-self \\", r"\midrule",
    ]
    for m, name in MODELS.items():
        s, p = sim[m], phys[m]
        cells = [pct(s["scenes"][k]) for k in (1, 2, 3)] + [pct(s["acc"]), pct(s["self"]), pct(s["nonself"])]
        cells += [pct(p["scenes"][k]) for k in (1, 2, 3)] + [pct(p["acc"]), pct(p["self"]), pct(p["nonself"])]
        lines.append(f"{name} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular*}", r"\end{table*}"]
    return "\n".join(lines) + "\n"


def semantic_self(r):
    return r["answer_options"][r["choice"] - 1].startswith("yes")


def ppf(p):
    from statistics import NormalDist
    return NormalDist().inv_cdf(p)


def table_bias(eps, res):
    lines = [
        "% Generated by analysis/summarize_physical_supplement.py from the saved physical responses.",
        r"\begin{table}[!t]", r"\centering",
        r"\caption{\textbf{Response bias on the physical judgment episodes.} Self is the percentage of valid answers that assert self. "
        r"Yes first and Yes second split this rate by whether the ``yes'' option was listed first or second ($54$ episodes each). "
        r"$P_1$ is the percentage of answers choosing the first-listed option. $d'$ and criterion $c$ use the half-count correction of "
        r"Appendix~\ref{app:statistics} on the $54$ self and $54$ non-self episodes. Negative $c$ is a permissive self criterion.}",
        r"\label{tab:phys-bias}", r"\footnotesize", r"\setlength{\tabcolsep}{2.2pt}",
        r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
        r"Model & Self & Yes first & Yes second & $P_1$ & $d'$ & $c$ \\", r"\midrule",
    ]
    stats = {}
    for m, name in MODELS.items():
        rs = list(res[m].values())
        assert all(r["valid"] for r in rs)
        sem = [semantic_self(r) for r in rs]
        yes_first = [r["answer_options"][0].startswith("yes") for r in rs]
        assert sum(yes_first) == 54
        self_ep = [eps[r["episode_id"]]["target_present"] for r in rs]
        a = np.mean([s for s, y in zip(sem, yes_first) if y]); b = np.mean([s for s, y in zip(sem, yes_first) if not y])
        p1 = np.mean([r["choice"] == 1 for r in rs])
        h = sum(s for s, t in zip(sem, self_ep) if t); f = sum(s for s, t in zip(sem, self_ep) if not t)
        H, F = (h + 0.5) / 55, (f + 0.5) / 55
        dp = ppf(H) - ppf(F); c = -0.5 * (ppf(H) + ppf(F))
        stats[m] = {"self": float(np.mean(sem)), "yes_first": a, "yes_second": b, "p1": p1, "d_prime": dp, "c": c}
        lines.append(f"{name} & {pct(np.mean(sem))} & {pct(a)} & {pct(b)} & {pct(p1)} & {dp:.2f} & {c:.2f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n", stats


def table_pairs(eps, res):
    groups = defaultdict(dict)
    for e in eps.values():
        groups[(PAPER_SCENE[e["scene"]], e["difficulty_level"], e["nuisance_pair_id"])]["self" if e["target_present"] else "non"] = e["episode_id"]
    assert len(groups) == 54 and all(len(v) == 2 for v in groups.values())
    base = defaultdict(set)
    for (sc, lv, pid) in groups:
        base[sc].add(pid)
    assert all(len(v) == 6 for v in base.values())
    rng = np.random.default_rng(SEED)
    scenes = (1, 2, 3)
    pair_ids = {sc: sorted(base[sc]) for sc in scenes}
    draws = [{sc: rng.integers(0, 6, 6) for sc in scenes} for _ in range(DRAWS)]
    lines = [
        "% Generated by analysis/summarize_physical_supplement.py from the saved physical responses.",
        r"\begin{table*}[!t]", r"\centering",
        r"\caption{\textbf{Pair-level outcomes on the physical recordings.} Each of the $54$ pair--level units contains the self and "
        r"non-self episode of one base pair at one difficulty. Both, Self only, Non-self only, and Neither count units by which of "
        r"the two judgments is correct. Both is also given in percent, with a marginal $95\%$ interval from $5{,}000$ "
        r"scene-stratified draws of whole base pairs with seed $2026$.}",
        r"\label{tab:phys-pairs}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{@{}lrrrrc@{}}", r"\toprule",
        r"Model & Both & Self only & Non-self only & Neither & Both [95\% CI] \\", r"\midrule",
    ]
    stats = {}
    for m, name in MODELS.items():
        cat = {}
        for key, v in groups.items():
            cs, cn = res[m][v["self"]]["correct"], res[m][v["non"]]["correct"]
            cat[key] = (bool(cs), bool(cn))
        both = sum(a and b for a, b in cat.values())
        so = sum(a and not b for a, b in cat.values()); no = sum(b and not a for a, b in cat.values())
        nei = sum(not a and not b for a, b in cat.values())
        assert both + so + no + nei == 54
        vals = []
        for d in draws:
            tot = 0
            for sc in scenes:
                for idx in d[sc]:
                    pid = pair_ids[sc][idx]
                    tot += sum(cat[(sc, lv, pid)] == (True, True) for lv in (1, 2, 3))
            vals.append(tot / 54)
        lo, hi = np.percentile(vals, [2.5, 97.5])
        stats[m] = {"both": both, "self_only": so, "nonself_only": no, "neither": nei, "ci": [lo, hi]}
        lines.append(f"{name} & {both} & {so} & {no} & {nei} & {pct(both / 54)} [{pct(lo)}, {pct(hi)}] \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return "\n".join(lines) + "\n", stats


def responses_tex(eps, res):
    gpt, gem = res["gpt-5.6-sol"], res["gemini-2.5-pro"]
    cands = sorted((e for e in eps.values() if e["scene"] == 3 and e["difficulty_level"] == 1 and not e["target_present"]),
                   key=lambda e: e["nuisance_pair_id"])
    chosen = next(e for e in cands if not gpt[e["episode_id"]]["correct"] and gem[e["episode_id"]]["correct"])
    partner = next(e for e in eps.values() if e["scene"] == 3 and e["difficulty_level"] == 1 and e["target_present"]
                   and e["nuisance_pair_id"] == chosen["nuisance_pair_id"])
    def quote(r):
        body = tex(r["response_text"].strip()).replace("\n\n", "\\par\\smallskip\\noindent\n").replace("\n", "\\par\\noindent\n")
        return "\\begin{quote}\\footnotesize\\noindent " + body + "\\end{quote}\n"
    lines = ["% Complete unedited response text; generated from frozen results by analysis/summarize_physical_supplement.py."]
    for who, rs in (("GPT-5.6-Sol", gpt), ("Gemini 2.5 Pro", gem)):
        r = rs[chosen["episode_id"]]
        verdict = "correct" if r["correct"] else "incorrect"
        said = "yes" if r["answer_options"][r["choice"] - 1].startswith("yes") else "no"
        lines.append(f"{who} answers {said} on the non-self episode, which is {verdict}:")
        lines.append(quote(r))
    meta = {"nonself_episode": chosen["episode_id"], "self_episode": partner["episode_id"],
            "gpt_self_correct": bool(gpt[partner["episode_id"]]["correct"]), "gemini_self_correct": bool(gem[partner["episode_id"]]["correct"])}
    return "\n".join(lines) + "\n", meta, chosen


def copy_panel(e, step, name, out_fig):
    src = e["_dir"] / "images" / f"step_{step:03d}_evidence.png"
    if not src.is_file():
        return {"file": name, "source": str(src.relative_to(DATASET)), "sha256": None, "skipped_missing_image": True}
    dst = out_fig / name
    shutil.copyfile(src, dst)
    return {"file": name, "source": str(src.relative_to(DATASET)), "sha256": sha256(dst)}


def figure_panels(eps, out_fig):
    pair = sorted({e["nuisance_pair_id"] for e in eps.values() if e["scene"] == 3})[0]
    pair_suffix = pair.split("-")[-1]
    prov = []
    for sc_p in (1, 2, 3):
        sc = STORED_SCENE[sc_p]
        base = sorted({e["nuisance_pair_id"] for e in eps.values() if e["scene"] == sc})[0]
        for role, flag in (("self", True), ("nonself", False)):
            e = next(x for x in eps.values() if x["scene"] == sc and x["difficulty_level"] == 1
                     and x["target_present"] == flag and x["nuisance_pair_id"] == base)
            prov.append(copy_panel(e, 4, f"phys_evidence_S{sc_p}_{role}.png", out_fig) | {"episode": e["episode_id"]})
    for level in (1, 2, 3):
        e = next(x for x in eps.values() if x["scene"] == 3 and x["difficulty_level"] == level
                 and not x["target_present"] and x["nuisance_pair_id"] == pair)
        for step in (1, 2, 3):
            prov.append(copy_panel(e, step, f"phys_delay_L{level}_step{step}.png", out_fig) | {"episode": e["episode_id"]})
    return prov


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True, type=Path, help="Directory for generated tables.")
    parser.add_argument("--figure-dir", required=True, type=Path, help="Directory for copied native evidence panels.")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.figure_dir.mkdir(parents=True, exist_ok=True)
    eps = load_episodes()
    res = load_results(eps)
    sim, phys = sim_values(), phys_metrics(eps, res)
    check_against_analysis(phys)
    summary = {"dataset": "ur5_real_v1", "dataset_content_sha256": read_json(DATASET / "metadata.json")["content_sha256"]}
    for name, (text, stats) in {
        "phys_interventions": table_interventions(eps), "phys_timing": table_timing(eps),
        "phys_accounting": table_accounting(eps, res), "phys_inference": table_inference(res),
        "phys_bias": table_bias(eps, res), "phys_pairs": table_pairs(eps, res),
    }.items():
        (args.out_dir / f"{name}.tex").write_text(text, encoding="utf-8")
        summary[name] = stats
    (args.out_dir / "phys_sim_real.tex").write_text(table_sim_vs_real(sim, phys), encoding="utf-8")
    text, meta, _ = responses_tex(eps, res)
    (args.out_dir / "phys_responses.tex").write_text(text, encoding="utf-8")
    summary["responses"] = meta
    summary["panels"] = figure_panels(eps, args.figure_dir)
    summary["sim_vs_real"] = {m: {"sim": sim[m], "physical": phys[m]} for m in MODELS}
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    (ARTIFACTS_DIR / "physical_supplement.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    print("wrote tables to", args.out_dir, "and", len(summary["panels"]), "panels to", args.figure_dir)


if __name__ == "__main__":
    main()
