"""Load original results and the latest invalid-response retry for each episode."""

import json
from pathlib import Path

from source.dataset_io import load_json, sha256_file


def retry_protocol_version(base_protocol, max_completion_tokens):
    return f"{base_protocol}_retry_invalid_tokens{max_completion_tokens}"


def load_result_files(
    root,
    dataset_name,
    dataset_hash,
    *,
    protocol=None,
    model=None,
    retries_only=False,
):
    """Return {(model, episode_id): (path, row)} for the requested results."""
    matches = {}
    required = {
        "dataset_name",
        "dataset_content_sha256",
        "episode_id",
        "episode_signature",
        "model",
        "evaluation_protocol_version",
        "input_content_sha256",
        "answer_index",
        "answer_options",
        "valid",
        "correct",
    }
    if retries_only:
        required |= {"retry_of_protocol_version", "retry_of_result_sha256"}
    for path in Path(root).rglob("*.json"):
        try:
            row = load_json(path)
        except (OSError, ValueError, TypeError):
            continue
        if not isinstance(row, dict) or not required.issubset(row):
            continue
        if (
            row["dataset_name"] != dataset_name
            or row["dataset_content_sha256"] != dataset_hash
            or (protocol is not None and row["evaluation_protocol_version"] != protocol)
            or (model is not None and row["model"] != model)
            or (retries_only and not row["retry_of_result_sha256"])
        ):
            continue
        key = (row["model"], row["episode_id"])
        if key in matches:
            raise ValueError(f"Duplicate result for {key}: {path}")
        matches[key] = (path, row)
    return matches


def combine_results(originals, retries, *, require_complete=True):
    """Use original valid rows and the latest retry for every original invalid row."""
    if not retries:
        raise ValueError("No retry results were found in the selected directory.")
    protocols = {row["evaluation_protocol_version"] for _, row in retries.values()}
    if len(protocols) != 1:
        raise ValueError(f"Retry directory contains multiple protocols: {protocols}")
    retry_protocol = protocols.pop()
    parameter_sets = {
        json.dumps(row.get("generation_parameters"), sort_keys=True)
        for _, row in retries.values()
    }
    if len(parameter_sets) != 1:
        raise ValueError("Retry directory contains multiple generation settings.")
    unexpected = set(retries) - set(originals)
    if unexpected:
        raise ValueError(f"Retry has no original result: {sorted(unexpected)[:3]}")

    effective = {}
    missing = []
    for key, (original_path, original) in originals.items():
        if not isinstance(original["valid"], bool):
            raise ValueError(f"Original result has non-boolean valid: {original_path}")
        if original["valid"]:
            if key in retries:
                raise ValueError(f"Retry targets an originally valid result: {key}")
            effective[key] = (original_path, original)
            continue
        if key not in retries:
            missing.append(key)
            continue

        retry_path, retry = retries[key]
        original_parameters = original.get("generation_parameters")
        retry_parameters = retry.get("generation_parameters")
        if not isinstance(original_parameters, dict) or not isinstance(
            retry_parameters, dict
        ):
            raise ValueError(f"Missing generation parameters: {retry_path}")
        original_limit = original_parameters.get("max_completion_tokens")
        retry_limit = retry_parameters.get("max_completion_tokens")
        if (
            not isinstance(original_limit, int)
            or retry_limit != 2 * original_limit
            or {
                **original_parameters,
                "max_completion_tokens": retry_limit,
            } != retry_parameters
            or retry_protocol != retry_protocol_version(
                original["evaluation_protocol_version"], retry_limit
            )
        ):
            raise ValueError(f"Retry parameter protocol mismatch: {retry_path}")
        expected = {
            "dataset_name": original["dataset_name"],
            "dataset_content_sha256": original["dataset_content_sha256"],
            "episode_id": original["episode_id"],
            "episode_signature": original["episode_signature"],
            "model": original["model"],
            "input_content_sha256": original["input_content_sha256"],
            "answer_index": original["answer_index"],
            "answer_options": original["answer_options"],
            "retry_of_protocol_version": original["evaluation_protocol_version"],
            "retry_of_result_sha256": sha256_file(original_path),
        }
        mismatches = [
            field for field, value in expected.items() if retry.get(field) != value
        ]
        if mismatches:
            raise ValueError(
                f"Retry metadata mismatch ({', '.join(mismatches)}): {retry_path}"
            )
        if not isinstance(retry["valid"], bool):
            raise ValueError(f"Retry result has non-boolean valid: {retry_path}")
        effective[key] = (retry_path, retry)

    if missing and require_complete:
        raise ValueError(
            f"Missing retries for {len(missing)} originally invalid results; "
            f"first: {missing[0]}"
        )
    return effective, retry_protocol, missing
