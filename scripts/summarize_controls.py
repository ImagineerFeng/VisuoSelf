"""Summarize control-condition results against the main-run baseline.

Baseline numbers are recomputed from the frozen main-run result files on the
exact same episodes, so every comparison is paired.
"""

import argparse
import json
import sys
from pathlib import Path
from statistics import NormalDist

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))

from source.controls import CONDITIONS  # noqa: E402
from source.dataset_io import atomic_write_json, load_json  # noqa: E402

ORIGINAL_ASSERTS_SELF = {
    "yes, the visible arm is myself": True,
    "no, the visible arm is not myself": False,
}


def _rate(num, den):
    return num / den if den else None


def metrics(rows):
    """rows: dicts with valid, correct, test_type, target_present, asserts_self."""
    n = len(rows)
    out = {
        "n": n,
        "accuracy": _rate(sum(r["correct"] for r in rows), n),
        "invalid_rate": _rate(sum(not r["valid"] for r in rows), n),
    }
    judged = [r for r in rows if r["test_type"] == "judgment" and r["valid"]]
    if judged:
        pos = [r for r in judged if r["target_present"]]
        neg = [r for r in judged if not r["target_present"]]
        hit = _rate(sum(r["asserts_self"] for r in pos), len(pos))
        fa = _rate(sum(r["asserts_self"] for r in neg), len(neg))
        out["self_attribution_rate"] = _rate(sum(r["asserts_self"] for r in judged), len(judged))
        out["hit_rate"], out["false_alarm_rate"] = hit, fa
        if pos and neg:
            z = NormalDist().inv_cdf
            h = (sum(r["asserts_self"] for r in pos) + 0.5) / (len(pos) + 1)
            f = (sum(r["asserts_self"] for r in neg) + 0.5) / (len(neg) + 1)
            out["d_prime"] = z(h) - z(f)
            out["criterion_c"] = -0.5 * (z(h) + z(f))
    return out


def load_rows(paths):
    return [load_json(p) for p in sorted(paths)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--controls", type=Path, default=BASE_DIR / "results" / "controls")
    parser.add_argument("--baseline", type=Path, default=BASE_DIR / "results" / "offline")
    parser.add_argument("--baseline-protocol", default="eval_v4_compatible")
    parser.add_argument("--decoding-profile", default="compatible")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    root = args.controls / args.dataset_name
    summary = {}
    for condition in CONDITIONS:
        for path in sorted((root / condition).glob("difficulty_level*/*/*")):
            model = path.name
            protocol_dirs = list(path.glob("eval_v4_*_control_*"))
            files = [f for d in protocol_dirs for f in d.rglob("*.json")]
            if not files:
                continue
            ctrl, base = [], []
            for result in load_rows(files):
                test_type = result["test_type"]
                asserts = result.get("option_asserts_self")
                choice = result["choice"]
                ctrl.append({
                    "valid": result["valid"], "correct": result["correct"],
                    "test_type": test_type, "target_present": result["target_present"],
                    "asserts_self": bool(asserts[choice - 1]) if asserts and result["valid"] else False,
                })
                base_path = (
                    args.baseline / args.dataset_name
                    / f"difficulty_level{result['difficulty_level']}" / test_type
                    / model / args.baseline_protocol / result["scenario"]
                    / f"{result['baseline_episode_id']}.json"
                )
                if not base_path.is_file():
                    continue
                b = load_json(base_path)
                base.append({
                    "valid": b["valid"], "correct": b["correct"],
                    "test_type": test_type, "target_present": b["target_present"],
                    "asserts_self": bool(
                        b["valid"]
                        and ORIGINAL_ASSERTS_SELF.get(b["answer_options"][b["choice"] - 1], False)
                    ),
                })
            entry = {"control": metrics(ctrl)}
            if len(base) == len(ctrl):
                entry["baseline_same_episodes"] = metrics(base)
            else:
                entry["baseline_same_episodes"] = None
                entry["baseline_missing"] = len(ctrl) - len(base)
            summary.setdefault(model, {})[condition] = entry

    text = json.dumps(summary, indent=2, sort_keys=True)
    if args.output:
        atomic_write_json(args.output, summary)
    print(text)


if __name__ == "__main__":
    main()
