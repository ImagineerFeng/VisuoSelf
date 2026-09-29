import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.evaluate_dataset import (
    content_sha256,
    result_path,
    retry_invalid_results,
)
from scripts.evaluate_logic_audit import (
    load_effective_base_results,
    logic_audit_result_path,
    main as audit_main,
)
from scripts.summarize_logic_audit_results import main as audit_summary_main
from scripts.summarize_offline_results import (
    load_combined_results,
    load_offline_results,
    main as summary_main,
)
from source.action import Identification
from source.agent import EVALUATION_PROTOCOL_VERSION
from source.dataset_io import atomic_write_json, load_json, sha256_file
from source.retry_results import combine_results, retry_protocol_version


class FakeIdentifier:
    def __init__(self, valid):
        self.decoding_profile = "compatible"
        self.evaluation_protocol_version = EVALUATION_PROTOCOL_VERSION
        self.generation_parameters = {"max_completion_tokens": 8192}
        self.valid = valid
        self.calls = 0

    def identify(self, content_items, num_candidates):
        self.calls += 1
        return Identification(
            text="Choice: 1\nThought: retry" if self.valid else "",
            choice=1 if self.valid else -1,
            valid=self.valid,
        )


class RetryResultsTest(unittest.TestCase):
    def test_retry_again_overwrites_only_invalid_retry_and_combines_results(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "results"
            dataset = root / "dataset"
            dataset.mkdir()
            metadata = {
                "dataset_name": "test-dataset",
                "content_sha256": "dataset-hash",
                "schema_version": "4.0",
            }
            atomic_write_json(dataset / "metadata.json", metadata)
            records = {}
            summaries = []
            original_bytes = {}
            for index in range(2):
                record = {
                    "episode_id": f"episode-{index}",
                    "episode_signature": f"signature-{index}",
                    "scenario": "scene1_single_command_causality",
                    "scene": 1,
                    "seed": index,
                    "difficulty_level": 1,
                    "difficulty_name": "easy",
                    "test_type": "choice",
                    "target_present": True,
                    "target_index": 1,
                    "answer_index": 1,
                    "answer_text": "arm 1",
                    "answer_options": ["arm 1", "arm 2"],
                }
                records[record["episode_id"]] = record
                summaries.append(record)
                original = {
                    **record,
                    "dataset_name": metadata["dataset_name"],
                    "dataset_content_sha256": metadata["content_sha256"],
                    "model": "fake-model",
                    "evaluation_protocol_version": EVALUATION_PROTOCOL_VERSION,
                    "decoding_profile": "compatible",
                    "generation_parameters": {"max_completion_tokens": 8192},
                    "input_content_sha256": content_sha256(["fixed input"]),
                    "valid": index == 0,
                    "correct": index == 0,
                    "choice": 1 if index == 0 else -1,
                    "response_text": "Choice: 1" if index == 0 else "",
                }
                original_path = result_path(
                    output, metadata, "fake-model", record,
                )
                atomic_write_json(original_path, original)
                original_bytes[record["episode_id"]] = original_path.read_bytes()
            (dataset / "manifest.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in summaries)
            )

            args = SimpleNamespace(
                output=output,
                model="fake-model",
                retry_max_completion_tokens=16384,
                limit=None,
                max_image_history=-1,
            )
            with patch(
                "scripts.evaluate_dataset.load_episode",
                side_effect=lambda dataset_root, summary: records[summary["episode_id"]],
            ), patch(
                "scripts.evaluate_dataset.build_episode_content",
                return_value=["fixed input"],
            ):
                first = FakeIdentifier(valid=False)
                retry_invalid_results(args, dataset, metadata, summaries, first)
                self.assertEqual(first.calls, 1)

                protocol = retry_protocol_version(
                    EVALUATION_PROTOCOL_VERSION, 16384,
                )
                retry_path = result_path(
                    output, metadata, "fake-model", records["episode-1"],
                    protocol_version=protocol,
                )
                saved_retry = retry_path.read_bytes()
                changed = load_json(retry_path)
                changed["generation_parameters"] = {"max_completion_tokens": 12000}
                atomic_write_json(retry_path, changed)
                with self.assertRaisesRegex(ValueError, "generation_parameters"):
                    retry_invalid_results(
                        args, dataset, metadata, summaries,
                        FakeIdentifier(valid=True),
                    )
                retry_path.write_bytes(saved_retry)

                second = FakeIdentifier(valid=True)
                retry_invalid_results(args, dataset, metadata, summaries, second)
                self.assertEqual(second.calls, 1)

                third = FakeIdentifier(valid=True)
                retry_invalid_results(args, dataset, metadata, summaries, third)
                self.assertEqual(third.calls, 0)

            retry = load_json(retry_path)
            self.assertEqual(retry["retry_attempt"], 2)
            self.assertEqual(retry["generation_parameters"], {
                "max_completion_tokens": 16384,
            })
            self.assertTrue(retry["valid"])
            for episode_id, raw in original_bytes.items():
                self.assertEqual(
                    result_path(
                        output, metadata, "fake-model", records[episode_id]
                    ).read_bytes(), raw,
                )

            retry_root = retry_path.parent.parent
            self.assertEqual(len(load_offline_results(output)), 2)
            combined, protocols = load_combined_results(
                output, retry_root, dataset, retry_protocol=protocol,
            )
            self.assertEqual(protocols, [protocol])
            self.assertEqual(len(combined), 2)
            self.assertTrue(all(row["correct"] for row in combined))
            self.assertTrue(
                all(row["evaluation_protocol_version"] == protocol for row in combined)
            )

            original_summary = root / "original-summary.json"
            combined_summary = root / "combined-summary.json"
            with patch("sys.argv", [
                "summarize_offline_results.py", str(output),
                "--bootstrap-samples", "0",
                "--output", str(original_summary),
            ]):
                summary_main()
            with patch("sys.argv", [
                "summarize_offline_results.py", str(output),
                "--dataset", str(dataset),
                "--retry-invalid",
                "--retry-results", str(retry_root),
                "--retry-protocol", protocol,
                "--bootstrap-samples", "0",
                "--output", str(combined_summary),
            ]):
                summary_main()
            self.assertEqual(load_json(original_summary)["groups"][0]["accuracy"], 0.5)
            self.assertEqual(load_json(combined_summary)["groups"][0]["accuracy"], 1.0)
            self.assertEqual(
                load_json(combined_summary)["summary_type"],
                "original_valid_plus_latest_retry",
            )

            effective, audit_protocol = load_effective_base_results(
                output, retry_root, "fake-model", "test-dataset", "dataset-hash",
                retry_protocol=protocol,
            )
            self.assertEqual(audit_protocol, protocol)
            self.assertEqual(
                effective["episode-0"][1]["evaluation_protocol_version"],
                EVALUATION_PROTOCOL_VERSION,
            )
            self.assertEqual(effective["episode-1"][0], retry_path)
            audit_path = logic_audit_result_path(
                root / "audits", metadata, "fake-model", records["episode-1"],
                base_protocol_version=protocol,
            )
            self.assertIn(protocol, audit_path.parts)

            class FakeAuditIdentifier:
                def __init__(self):
                    self.previous_responses = []

                def generate_follow_up(
                    self, content_items, previous_response, prompt,
                    system_message, generation_parameters,
                ):
                    self.previous_responses.append(previous_response)
                    return "{}", {}

            fake_audit = FakeAuditIdentifier()
            audit_output = root / "audits"
            audit_argv = [
                "evaluate_logic_audit.py",
                "--dataset", str(dataset),
                "--base-results", str(output),
                "--retry-invalid",
                "--retry-results", str(retry_root),
                "--retry-protocol", protocol,
                "--model", "fake-model",
                "--output", str(audit_output),
            ]
            with patch("sys.argv", audit_argv), patch(
                "scripts.evaluate_logic_audit.validate_dataset",
                return_value={"valid": True},
            ), patch(
                "scripts.evaluate_logic_audit.load_episode",
                side_effect=lambda dataset_root, summary: records[summary["episode_id"]],
            ), patch(
                "scripts.evaluate_logic_audit.build_episode_content",
                return_value=["fixed input"],
            ), patch(
                "scripts.evaluate_logic_audit.build_logic_audit_prompt",
                return_value="audit prompt",
            ), patch(
                "scripts.evaluate_logic_audit.score_logic_audit",
                return_value={"exact_match": True},
            ), patch(
                "scripts.evaluate_logic_audit.create_identifier",
                return_value=fake_audit,
            ):
                audit_main()
            self.assertEqual(
                fake_audit.previous_responses,
                ["Choice: 1", "Choice: 1\nThought: retry"],
            )
            self.assertEqual(load_json(audit_path)["source_evaluation_protocol_version"], protocol)

            audit_summary = root / "audit-summary.json"
            with patch("sys.argv", [
                "summarize_logic_audit_results.py",
                "--dataset", str(dataset),
                "--base-results", str(output),
                "--audit-results", str(audit_output),
                "--retry-invalid",
                "--retry-results", str(retry_root),
                "--retry-protocol", protocol,
                "--model", "fake-model",
                "--output", str(audit_summary),
            ]):
                audit_summary_main()
            self.assertEqual(
                load_json(audit_summary)["summary_type"],
                "original_valid_plus_latest_retry_logic_audit",
            )

    def test_retry_token_limit_must_be_explicit_double(self):
        identifier = FakeIdentifier(valid=True)
        args = SimpleNamespace(
            retry_max_completion_tokens=8192,
        )
        with self.assertRaisesRegex(ValueError, "exactly double"):
            retry_invalid_results(
                args, Path("unused"), {}, [], identifier,
            )

    def test_combined_result_rejects_missing_retry_or_changed_parameters(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            protocol = retry_protocol_version(EVALUATION_PROTOCOL_VERSION, 16384)
            originals = {}
            for index in range(2):
                path = root / f"original-{index}.json"
                row = {
                    "dataset_name": "dataset",
                    "dataset_content_sha256": "hash",
                    "episode_id": f"episode-{index}",
                    "episode_signature": f"signature-{index}",
                    "model": "model",
                    "evaluation_protocol_version": EVALUATION_PROTOCOL_VERSION,
                    "generation_parameters": {"max_completion_tokens": 8192},
                    "input_content_sha256": f"input-{index}",
                    "answer_index": 1,
                    "answer_options": ["one", "two"],
                    "valid": False,
                    "correct": False,
                }
                atomic_write_json(path, row)
                originals[("model", row["episode_id"])] = (path, row)
            original_path, original = originals[("model", "episode-0")]
            retry_path = root / "retry.json"
            retry = {
                **original,
                "evaluation_protocol_version": protocol,
                "generation_parameters": {"max_completion_tokens": 16384},
                "retry_of_protocol_version": EVALUATION_PROTOCOL_VERSION,
                "retry_of_result_sha256": sha256_file(original_path),
            }
            retries = {("model", "episode-0"): (retry_path, retry)}
            with self.assertRaisesRegex(ValueError, "Missing retries"):
                combine_results(originals, retries)

            retry["generation_parameters"] = {"max_completion_tokens": 12000}
            with self.assertRaisesRegex(ValueError, "parameter protocol mismatch"):
                combine_results(
                    {("model", "episode-0"): (original_path, original)},
                    retries,
                )


if __name__ == "__main__":
    unittest.main()
