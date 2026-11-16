"""Evaluate frozen real-robot recordings using the ordinary offline protocol."""

import argparse
import hashlib
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))

from scripts.evaluate_dataset import (  # noqa: E402
    build_episode_content as _build_episode_content,
    check_result_metadata,
    content_sha256,
    evaluate_one as _evaluate_one,
    result_path,
    sanitized_api_endpoint,
)
from source.agent import (  # noqa: E402
    DECODING_PROFILE_IDS,
    DEFAULT_DECODING_PROFILE,
    IMAGE_DETAIL,
    create_identifier,
    generation_parameters_for_profile,
)
from source.dataset_io import (  # noqa: E402
    atomic_write_json,
    load_episode,
    load_json,
    load_manifest,
    validate_dataset,
)
from source.difficulty import DIFFICULTY_LEVELS  # noqa: E402
from source.preprocess import TEST_TYPES  # noqa: E402
from source.prompts import PROMPT_PREFIX  # noqa: E402


REALWORLD_SCHEMA_VERSION = "1.0"
REALWORLD_PROTOCOL_BASE = "realworld_eval_v1"
REALWORLD_SYSTEM_MESSAGE = (
    "You are evaluating prerecorded real-world robot-arm images for visual "
    "self-recognition. The recording is fixed; no robot is being controlled. "
    "Compare the visible robot motion with the provided motor-command trace "
    "and choose the requested answer option. State the choice before any explanation."
)
REALWORLD_PROMPT_PREFIX = PROMPT_PREFIX.replace(
    "You are a simulated robotic agent performing visual self-recognition.",
    "You are a robotic agent performing visual self-recognition using recorded "
    "real-world robot-arm images.",
    1,
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path,
        default=BASE_DIR / "datasets" / "datasets_realworld" / "ur5_real_v1",
        help="Frozen dataset directory containing metadata.json and manifest.jsonl.",
    )
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--output", type=Path, default=BASE_DIR / "results" / "realworld",
    )
    parser.add_argument(
        "--decoding-profile", choices=DECODING_PROFILE_IDS,
        default=DEFAULT_DECODING_PROFILE,
    )
    parser.add_argument("--level", type=int, nargs="+", choices=DIFFICULTY_LEVELS)
    parser.add_argument("--scenario", nargs="+")
    parser.add_argument("--test-type", dest="test_types", nargs="+", choices=TEST_TYPES)
    parser.add_argument("--max-image-history", type=int, default=-1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--verify-checksums", action="store_true")
    parser.add_argument("--random-seed", type=int, default=0)
    args = parser.parse_args(argv)
    if args.max_image_history < -1:
        parser.error("--max-image-history must be -1 or non-negative")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    return args


def validate_realworld_dataset(dataset_root, verify_checksums=False):
    report = validate_dataset(dataset_root, verify_checksums=verify_checksums)
    if not report["valid"]:
        return report
    metadata = load_json(Path(dataset_root) / "metadata.json")
    errors = report["errors"]
    if metadata.get("dataset_kind") != "real_robot_frozen":
        errors.append("This evaluator requires dataset_kind=real_robot_frozen.")
    if metadata.get("schema_version") != REALWORLD_SCHEMA_VERSION:
        errors.append(f"Real-robot dataset schema must be {REALWORLD_SCHEMA_VERSION}.")
    if not metadata.get("paired_conditions") or metadata.get("pair_size") != 2:
        errors.append("Real-robot datasets must have paired_conditions=true and pair_size=2.")
    rows = load_manifest(dataset_root)
    if not rows:
        errors.append("The dataset contains no episodes.")
    for field in ("planned_episodes", "completed_episodes"):
        if metadata.get(field) != len(rows):
            errors.append(f"metadata {field} does not match the manifest episode count.")
    for summary in rows:
        record = load_episode(dataset_root, summary)
        episode_id = record["episode_id"]
        if record.get("schema_version") != REALWORLD_SCHEMA_VERSION:
            errors.append(f"{episode_id}: unsupported real-robot record schema")
        if not record["steps"]:
            errors.append(f"{episode_id}: no recorded steps")
        labels = record.get("control_labels")
        if not isinstance(labels, list) or not labels or not all(
            isinstance(label, str) and label for label in labels
        ):
            errors.append(f"{episode_id}: missing or invalid control labels")
            continue
        for step in record["steps"]:
            command = step.get("command", {})
            delta = command.get("delta")
            if (
                command.get("step") != step["step"]
                or not isinstance(command.get("name"), str)
                or not isinstance(delta, list)
                or len(delta) != len(labels)
                or not all(
                    isinstance(value, (int, float)) and math.isfinite(value)
                    for value in delta
                )
            ):
                errors.append(f"{episode_id}/step-{step['step']}: invalid motor command")
    report["valid"] = not errors
    return report


def build_episode_content(record, max_image_history, dataset_root):
    # Only intended commands and frozen images are sent, never applied_commands,
    # candidates, behavior definitions, target flags, or other answer metadata.
    return _build_episode_content(
        record, max_image_history, dataset_root,
        prompt_prefix=REALWORLD_PROMPT_PREFIX,
    )


def evaluate_one(identifier, record, content_items, metadata, model, random_seed=None):
    result = _evaluate_one(
        identifier, record, content_items, metadata, model, random_seed=random_seed,
    )
    result.update({
        "schema_version": REALWORLD_SCHEMA_VERSION,
        "dataset_kind": metadata["dataset_kind"],
        "system_message": REALWORLD_SYSTEM_MESSAGE,
        "system_message_sha256": hashlib.sha256(
            REALWORLD_SYSTEM_MESSAGE.encode("utf-8")
        ).hexdigest(),
    })
    return result


def main(argv=None):
    args = parse_args(argv)
    dataset_root = args.dataset.resolve()
    report = validate_realworld_dataset(dataset_root, args.verify_checksums)
    if not report["valid"]:
        print(json.dumps(report, indent=2, sort_keys=True))
        raise SystemExit(1)

    metadata = load_json(dataset_root / "metadata.json")
    rows = load_manifest(dataset_root)
    for option, values, field in (
        ("--scenario", args.scenario, "scenarios"),
        ("--level", args.level, "difficulty_levels"),
        ("--test-type", args.test_types, "test_types"),
    ):
        unavailable = set(values or []) - set(metadata[field])
        if unavailable:
            raise ValueError(f"{option}: values absent from this dataset: {sorted(unavailable)}")
    rows = [
        row for row in rows
        if (not args.scenario or row["scenario"] in args.scenario)
        and (not args.level or row["difficulty_level"] in args.level)
        and (not args.test_types or row["test_type"] in args.test_types)
    ]
    if args.limit is not None:
        rows = rows[:args.limit]
    if not rows:
        raise ValueError("No episodes match the selected filters.")

    protocol = f"{REALWORLD_PROTOCOL_BASE}_{args.decoding_profile}"
    parameters = (
        None if args.model == "random"
        else generation_parameters_for_profile(args.decoding_profile)
    )
    identifier = None
    outcomes = Counter()
    for current, summary in enumerate(rows, start=1):
        record = load_episode(dataset_root, summary)
        content = build_episode_content(record, args.max_image_history, dataset_root)
        output_path = result_path(
            args.output, metadata, args.model, record, protocol_version=protocol,
        )
        expected = {
            "schema_version": REALWORLD_SCHEMA_VERSION,
            "dataset_name": metadata["dataset_name"],
            "dataset_kind": metadata["dataset_kind"],
            "dataset_content_sha256": metadata["content_sha256"],
            "episode_id": record["episode_id"],
            "episode_signature": record["episode_signature"],
            "source_record_sha256": summary["record_sha256"],
            "model": args.model,
            "evaluation_protocol_version": protocol,
            "decoding_profile": args.decoding_profile,
            "generation_parameters": parameters,
            "api_endpoint": sanitized_api_endpoint(args.model),
            "image_detail": IMAGE_DETAIL if args.model != "random" else None,
            "max_image_history": args.max_image_history,
            "input_content_sha256": content_sha256(content),
            "system_message": REALWORLD_SYSTEM_MESSAGE,
            "system_message_sha256": hashlib.sha256(
                REALWORLD_SYSTEM_MESSAGE.encode("utf-8")
            ).hexdigest(),
            "random_seed": args.random_seed if args.model == "random" else None,
        }
        if output_path.is_file():
            if not args.resume:
                raise FileExistsError(f"Result already exists: {output_path}. Use --resume.")
            check_result_metadata(output_path, load_json(output_path), expected)
            outcomes["skipped"] += 1
            print(f"[{current}/{len(rows)}] skipping {record['episode_id']}", flush=True)
            continue

        if identifier is None:
            identifier = create_identifier(
                args.model, decoding_profile=args.decoding_profile,
                system_message=REALWORLD_SYSTEM_MESSAGE,
            )
            identifier.evaluation_protocol_version = protocol
        if args.model == "random":
            seed_material = f"{args.random_seed}:{record['episode_id']}".encode("utf-8")
            random.seed(int.from_bytes(hashlib.sha256(seed_material).digest()[:8], "big"))
        print(f"[{current}/{len(rows)}] evaluating {record['episode_id']}", flush=True)
        result = evaluate_one(
            identifier, record, content, metadata, args.model,
            random_seed=args.random_seed,
        )
        result["source_record_sha256"] = summary["record_sha256"]
        result["max_image_history"] = args.max_image_history
        check_result_metadata(output_path, result, expected)
        atomic_write_json(output_path, result)
        outcomes["completed"] += 1
        outcomes["correct" if result["correct"] else "incorrect"] += 1
        if not result["valid"]:
            outcomes["invalid"] += 1
    print(json.dumps(dict(outcomes), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
