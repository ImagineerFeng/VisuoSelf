"""Run post-hoc control conditions on a frozen VisuoSelf dataset.

Conditions: neutral_wording, reversed_options (judgment) and
shuffled_commands, vision_only (choice), on a fixed 54-base-pair subset
(18 per scene, difficulty 2, one pair per background x robot x camera cell).
No Isaac Sim process is started.

Example:
    source scripts/setup_env.sh
    python3 scripts/evaluate_controls.py --dataset datasets/visuoself_diverse_v7 \
        --model gpt-5.6-sol --condition all --resume
"""

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))

from source.agent import (  # noqa: E402
    DECODING_PROFILE_IDS,
    DEFAULT_DECODING_PROFILE,
    IMAGE_DETAIL,
    create_identifier,
)
from source.controls import (  # noqa: E402
    CONDITION_TEST_TYPE,
    CONDITIONS,
    CONTROL_PROTOCOL_VERSION,
    build_control_content,
    control_record,
    select_control_subset,
)
from source.dataset_io import (  # noqa: E402
    atomic_write_json,
    load_episode,
    load_json,
    load_manifest,
    sha256_file,
    validate_dataset,
)
from scripts.evaluate_dataset import (  # noqa: E402
    content_sha256,
    evaluate_one,
    load_rgb,
    sanitized_api_endpoint,
)

DEFAULT_OUTPUT = BASE_DIR / "results" / "controls"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--model", default=None, help="Required unless --plan-only.")
    parser.add_argument(
        "--condition", nargs="+", default=["all"],
        choices=("all",) + CONDITIONS,
    )
    parser.add_argument(
        "--decoding-profile", choices=DECODING_PROFILE_IDS,
        default=DEFAULT_DECODING_PROFILE,
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--level", type=int, default=2)
    parser.add_argument("--pairs-per-scene", type=int, default=18)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--plan-only", action="store_true",
        help="Write/verify the frozen subset file and print counts; no API calls.",
    )
    parser.add_argument("--verify-checksums", action="store_true")
    parser.add_argument("--random-seed", type=int, default=0)
    args = parser.parse_args()
    if args.model is None and not args.plan_only:
        parser.error("--model is required unless --plan-only is used")
    if "all" in args.condition:
        args.condition = list(CONDITIONS)
    return args


def frozen_subset(output_root, metadata, rows, level, per_scene):
    """Create (or verify) the frozen subset file and return its pair ids."""
    pair_ids = select_control_subset(rows, level=level, per_scene=per_scene)
    path = Path(output_root) / metadata["dataset_name"] / "subset.json"
    payload = {
        "dataset_name": metadata["dataset_name"],
        "dataset_content_sha256": metadata["content_sha256"],
        "level": level,
        "pairs_per_scene": per_scene,
        "nuisance_pair_ids": pair_ids,
    }
    if path.is_file():
        if load_json(path) != payload:
            raise ValueError(f"Frozen subset differs from recomputed subset: {path}")
    else:
        atomic_write_json(path, payload)
    return pair_ids, path


def control_protocol(decoding_profile, condition):
    return f"eval_v4_{decoding_profile}_control_{condition}_{CONTROL_PROTOCOL_VERSION}"


def result_path(output_root, metadata, condition, model, protocol, record):
    return (
        Path(output_root)
        / metadata["dataset_name"].replace("/", "-")
        / condition
        / f"difficulty_level{record['difficulty_level']}"
        / record["test_type"]
        / model.replace("/", "-")
        / protocol
        / record["scenario"]
        / f"{record['episode_id']}.json"
    )


def main():
    args = parse_args()
    dataset_root = args.dataset.resolve()
    report = validate_dataset(dataset_root, verify_checksums=args.verify_checksums)
    if not report["valid"]:
        print(json.dumps(report, indent=2, sort_keys=True))
        raise SystemExit(1)
    metadata = load_json(dataset_root / "metadata.json")
    rows = load_manifest(dataset_root)
    pair_ids, subset_path = frozen_subset(
        args.output, metadata, rows, args.level, args.pairs_per_scene,
    )
    selected_pairs = set(pair_ids)
    subset_rows = [
        row for row in rows
        if int(row["difficulty_level"]) == args.level
        and row["nuisance_pair_id"] in selected_pairs
    ]
    print(f"Subset file: {subset_path} (sha256 {sha256_file(subset_path)})")
    plan = {}
    for condition in args.condition:
        test_type = CONDITION_TEST_TYPE[condition]
        plan[condition] = [r for r in subset_rows if r["test_type"] == test_type]
    print(json.dumps({c: len(v) for c, v in plan.items()}, indent=2))
    if args.plan_only:
        return

    identifier = create_identifier(args.model, decoding_profile=args.decoding_profile)
    outcomes = Counter()
    for condition in args.condition:
        protocol = control_protocol(args.decoding_profile, condition)
        episodes = plan[condition]
        if args.limit is not None:
            episodes = episodes[: args.limit]
        for index, summary in enumerate(episodes, start=1):
            record = control_record(load_episode(dataset_root, summary), condition)
            content = build_control_content(
                record, condition, lambda d: load_rgb(dataset_root, d),
            )
            input_hash = content_sha256(content)
            path = result_path(
                args.output, metadata, condition, args.model, protocol, record,
            )
            if path.is_file():
                if not args.resume:
                    raise FileExistsError(f"Result exists: {path}. Use --resume.")
                existing = load_json(path)
                expected = {
                    "dataset_content_sha256": metadata["content_sha256"],
                    "episode_id": record["episode_id"],
                    "model": args.model,
                    "control_condition": condition,
                    "evaluation_protocol_version": protocol,
                    "generation_parameters": identifier.generation_parameters,
                    "api_endpoint": sanitized_api_endpoint(args.model),
                    "image_detail": IMAGE_DETAIL if args.model != "random" else None,
                    "input_content_sha256": input_hash,
                }
                bad = [k for k, v in expected.items() if existing.get(k) != v]
                if bad:
                    raise ValueError(f"Result metadata mismatch ({bad}): {path}")
                outcomes[f"{condition}/skipped"] += 1
                continue
            print(
                f"[{condition} {index}/{len(episodes)}] {record['episode_id']}",
                flush=True,
            )
            if args.model == "random":
                random.seed(f"{args.random_seed}:{condition}:{record['episode_id']}")
            identifier.evaluation_protocol_version = protocol
            result = evaluate_one(
                identifier, record, content, metadata, args.model,
                random_seed=args.random_seed if args.model == "random" else None,
            )
            result["control_condition"] = condition
            result["control_protocol_version"] = CONTROL_PROTOCOL_VERSION
            result["baseline_episode_id"] = summary["episode_id"]
            result["option_asserts_self"] = record.get("option_asserts_self")
            atomic_write_json(path, result)
            outcomes[f"{condition}/completed"] += 1
            outcomes[f"{condition}/{'correct' if result['correct'] else 'incorrect'}"] += 1
            if not result["valid"]:
                outcomes[f"{condition}/invalid"] += 1
    print(json.dumps(dict(outcomes), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
