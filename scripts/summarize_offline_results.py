import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))

from source.agent import EVALUATION_PROTOCOL_VERSION  # noqa: E402
from source.dataset_io import (  # noqa: E402
    atomic_write_json,
    load_json,
    load_manifest,
    utc_timestamp,
)
from source.offline_metrics import summarize_result_group  # noqa: E402
from source.retry_results import combine_results, load_result_files  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Summarize frozen-dataset results with nuisance-pair cluster "
            "bootstrap intervals when complete pairs are available."
        )
    )
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument(
        "--retry-invalid",
        action="store_true",
        help="Summarize original valid results plus the latest invalid retries.",
    )
    parser.add_argument("--retry-results", type=Path, default=None)
    parser.add_argument("--retry-protocol", default=None)
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.bootstrap_samples < 0:
        parser.error("--bootstrap-samples must be non-negative")
    if args.retry_invalid != (args.retry_results is not None):
        parser.error("--retry-invalid and --retry-results must be used together")
    if args.retry_invalid and args.dataset is None:
        parser.error("--dataset is required with --retry-invalid")
    if args.retry_protocol is not None and not args.retry_invalid:
        parser.error("--retry-protocol requires --retry-invalid")
    return args


def load_offline_results(root):
    rows = []
    for path in Path(root).glob("**/*.json"):
        try:
            row = load_json(path)
        except Exception:
            continue
        required = {
            "dataset_content_sha256",
            "episode_id",
            "model",
            "scenario",
            "correct",
        }
        if (
            required.issubset(row)
            and "difficulty_level" in row
            and "retry_of_result_sha256" not in row
        ):
            rows.append(row)
    return rows


def load_combined_results(
    original_root, retry_root, dataset_root, retry_protocol=None,
):
    metadata = load_json(Path(dataset_root) / "metadata.json")
    dataset_name = metadata["dataset_name"]
    dataset_hash = metadata["content_sha256"]
    manifest_ids = {row["episode_id"] for row in load_manifest(dataset_root)}
    originals = load_result_files(
        original_root,
        dataset_name,
        dataset_hash,
        protocol=EVALUATION_PROTOCOL_VERSION,
    )
    retries = load_result_files(
        retry_root,
        dataset_name,
        dataset_hash,
        protocol=retry_protocol,
        retries_only=True,
    )
    if not retries:
        raise ValueError(f"No retry results found under {retry_root}")

    rows = []
    retry_protocols = set()
    retry_models = {model for model, _ in retries}
    for model in retry_models:
        model_originals = {
            key: value for key, value in originals.items() if key[0] == model
        }
        model_retries = {
            key: value for key, value in retries.items() if key[0] == model
        }
        original_ids = {episode_id for _, episode_id in model_originals}
        if original_ids != manifest_ids:
            raise ValueError(
                f"Original results for {model} do not cover the dataset: "
                f"missing={len(manifest_ids - original_ids)}, "
                f"extra={len(original_ids - manifest_ids)}"
            )
        effective, retry_protocol, _ = combine_results(
            model_originals, model_retries,
        )
        retry_protocols.add(retry_protocol)
        for _, source_row in effective.values():
            rows.append(
                {
                    **source_row,
                    "source_evaluation_protocol_version": source_row[
                        "evaluation_protocol_version"
                    ],
                    "evaluation_protocol_version": retry_protocol,
                    "result_policy": "original_valid_plus_latest_retry",
                }
            )
    rows.extend(
        row for (model, _), (_, row) in originals.items()
        if model not in retry_models
    )
    return rows, sorted(retry_protocols)


def main():
    args = parse_args()
    if args.retry_invalid:
        rows, retry_protocols = load_combined_results(
            args.input, args.retry_results, args.dataset,
            retry_protocol=args.retry_protocol,
        )
    else:
        rows = load_offline_results(args.input)
        retry_protocols = []
    if not rows:
        raise SystemExit(f"No offline result JSON files found under {args.input}")

    groups = defaultdict(list)
    for row in rows:
        key = (
            row["dataset_name"],
            row["dataset_content_sha256"],
            row["model"],
            row.get("evaluation_protocol_version", "legacy_unspecified"),
            int(row["difficulty_level"]),
            row["scenario"],
            row.get("test_type", "legacy"),
        )
        groups[key].append(row)

    summaries = []
    for group_index, (key, group_rows) in enumerate(sorted(groups.items())):
        (
            dataset_name,
            dataset_hash,
            model,
            protocol_version,
            level,
            scenario,
            test_type,
        ) = key
        metrics = summarize_result_group(
            group_rows,
            bootstrap_samples=args.bootstrap_samples,
            seed=args.seed + group_index,
        )
        summaries.append(
            {
                "dataset_name": dataset_name,
                "dataset_content_sha256": dataset_hash,
                "model": model,
                "evaluation_protocol_version": protocol_version,
                "difficulty_level": level,
                "scenario": scenario,
                "test_type": test_type,
                **metrics,
            }
        )

    macro_groups = defaultdict(list)
    for summary in summaries:
        key = (
            summary["dataset_name"],
            summary["dataset_content_sha256"],
            summary["model"],
            summary["evaluation_protocol_version"],
            summary["difficulty_level"],
            summary["test_type"],
        )
        primary_score = summary.get(
            "balanced_accuracy",
            summary.get("macro_position_recall", summary["accuracy"]),
        )
        macro_groups[key].append(primary_score)
    macro_summaries = [
        {
            "dataset_name": key[0],
            "dataset_content_sha256": key[1],
            "model": key[2],
            "evaluation_protocol_version": key[3],
            "difficulty_level": key[4],
            "test_type": key[5],
            "scene_macro_score": round(sum(values) / len(values), 6),
            "scenes": len(values),
        }
        for key, values in sorted(macro_groups.items())
    ]

    report = {
        "created_at": utc_timestamp(),
        "summary_type": (
            "original_valid_plus_latest_retry"
            if args.retry_invalid else "original_results"
        ),
        "retry_protocols": retry_protocols,
        "bootstrap_samples": args.bootstrap_samples,
        "groups": summaries,
        "macro": macro_summaries,
    }
    if args.output is None:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        atomic_write_json(args.output, report)
        print(f"summary saved to {args.output}")


if __name__ == "__main__":
    main()
