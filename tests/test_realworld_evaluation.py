import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from scripts.evaluate_realworld import (
    REALWORLD_PROMPT_PREFIX,
    REALWORLD_SYSTEM_MESSAGE,
    build_episode_content,
    main,
    validate_realworld_dataset,
)
from scripts.evaluate_dataset import build_episode_content as build_simulation_content
from source.agent import OpenAIIdentifier, generation_parameters_for_profile
from source.dataset_io import (
    atomic_write_json,
    atomic_write_jsonl,
    dataset_content_hash,
    image_descriptor,
    load_json,
    load_manifest,
    rebuild_manifest,
)


class RealworldEvaluationTest(unittest.TestCase):
    def build_dataset(self, root):
        for index, target_present in enumerate((True, False)):
            episode_id = f"real-{index}"
            episode_dir = root / "episodes" / episode_id
            episode_dir.mkdir(parents=True)
            images = {}
            for name, value in (("initial", 10), ("observation", 20), ("evidence", 30)):
                path = episode_dir / f"{name}.png"
                Image.fromarray(np.full((12, 16, 3), value, dtype=np.uint8)).save(path)
                images[name] = image_descriptor(root, path)
            options = ["yes, the visible arm is myself", "no, the visible arm is not myself"]
            answer = 1 if target_present else 2
            command = {"step": 1, "name": "intended_command", "delta": [0.5]}
            record = {
                "schema_version": "1.0", "episode_id": episode_id,
                "episode_index": index, "episode_signature": f"signature-{index}",
                "scenario": "scene1_single_command_causality", "scene": 1,
                "seed": index, "difficulty_level": 1, "difficulty_name": "easy",
                "test_type": "judgment", "nuisance_pair_id": "pair-0",
                "nuisance_signature": "shared-nuisance", "arm_type": "ur5_real",
                "camera_view": "external_fixed", "environment_template": "real_workspace",
                "target_present": target_present, "target_index": 1 if target_present else None,
                "answer_index": answer, "answer_text": options[answer - 1],
                "answer_options": options, "control_labels": ["elbow"],
                "candidates": [{"description": "SECRET_BEHAVIOR"}],
                "task": {
                    "episode_steps": 1, "task_mode": "single_binary", "num_arms": 1,
                    "test_type": "judgment", "command_sequence": [command],
                    "nuisance_pair_id": "pair-0", "nuisance_signature": "shared-nuisance",
                },
                "initial_observation": images["initial"],
                "steps": [{
                    "step": 1, "command": command,
                    "applied_commands": {"1": [9999]},
                    "observation": images["observation"], "evidence": images["evidence"],
                }],
            }
            atomic_write_json(episode_dir / "episode.json", record)
        self.refresh_manifest(root)

    def refresh_manifest(self, root):
        rows = rebuild_manifest(root)
        for row in rows:
            for key in ("arm_type", "camera_view", "environment_template"):
                row.pop(key)
        atomic_write_jsonl(root / "manifest.jsonl", rows)
        atomic_write_json(root / "metadata.json", {
            "dataset_name": "real_test", "dataset_kind": "real_robot_frozen",
            "schema_version": "1.0", "scenarios": ["scene1_single_command_causality"],
            "difficulty_levels": [1], "test_types": ["judgment"],
            "paired_conditions": True, "pair_size": 2, "episodes_per_cell": 2,
            "planned_episodes": 2, "completed_episodes": 2,
            "content_sha256": dataset_content_hash(rows),
        })

    def run_main(self, root, output, *extra):
        with contextlib.redirect_stdout(io.StringIO()):
            main(["--dataset", str(root), "--output", str(output), *extra])

    def test_input_uses_recorded_intended_commands_and_realworld_context(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.build_dataset(root)
            self.assertTrue(validate_realworld_dataset(root, True)["valid"])
            record = load_json(root / load_manifest(root)[0]["record_path"])
            content = build_episode_content(record, -1, root)
            text = "".join(item for item in content if isinstance(item, str))
            self.assertTrue(text.startswith(REALWORLD_PROMPT_PREFIX))
            self.assertIn("intended_command (elbow_delta=0.5)", text)
            self.assertNotIn("9999", text)
            self.assertNotIn("SECRET_BEHAVIOR", text)
            self.assertNotIn("simulated", text)
            self.assertEqual(sum(isinstance(item, np.ndarray) for item in content), 2)
            self.assertIn("simulated", build_simulation_content(record, -1, root)[0])
            second = {
                **record["steps"][0], "step": 2,
                "command": {"step": 2, "name": "second_command", "delta": [-0.5]},
            }
            record["steps"].append(second)
            full = build_episode_content(record, -1, root)
            limited = build_episode_content(record, 0, root)
            self.assertEqual(sum(isinstance(item, np.ndarray) for item in full), 3)
            self.assertEqual(sum(isinstance(item, np.ndarray) for item in limited), 2)
            self.assertIn("Step 1: intended_command", limited[0])
            self.assertIn("Step 2: second_command", limited[0])

    def test_command_and_pair_validation_before_any_api_call(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.build_dataset(root)
            path = root / "episodes/real-0/episode.json"
            record = load_json(path)
            record["steps"][0]["command"]["delta"] = [0.5, 1.0]
            atomic_write_json(path, record)
            self.refresh_manifest(root)
            report = validate_realworld_dataset(root)
            self.assertFalse(report["valid"])
            self.assertTrue(any("invalid motor command" in error for error in report["errors"]))
            with patch("scripts.evaluate_realworld.create_identifier") as factory:
                with self.assertRaises(SystemExit):
                    self.run_main(root, root / "out", "--model", "fake-model")
                factory.assert_not_called()
            record["steps"][0]["command"]["delta"] = [0.5]
            record["nuisance_signature"] = "different-pair"
            record["task"]["nuisance_signature"] = "different-pair"
            atomic_write_json(path, record)
            self.refresh_manifest(root)
            self.assertFalse(validate_realworld_dataset(root)["valid"])

    def test_api_request_result_provenance_and_safe_resume(self):
        captured = []

        class FakeCompletions:
            def create(self, **kwargs):
                captured.append(kwargs)
                return SimpleNamespace(
                    id="test-response", model="test-snapshot", created=123,
                    system_fingerprint="test-fingerprint", service_tier="default",
                    usage=SimpleNamespace(model_dump=lambda mode: {
                        "prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15,
                    }),
                    choices=[SimpleNamespace(
                        message=SimpleNamespace(content="Choice: [1]\nThought: motion matches"),
                        finish_reason="stop",
                    )],
                )

        identifier = object.__new__(OpenAIIdentifier)
        identifier.model = "fake-model"
        identifier.name = "fake-model"
        identifier.log_file = None
        identifier.decoding_profile = "compatible"
        identifier.generation_parameters = generation_parameters_for_profile("compatible")
        identifier.system_message = REALWORLD_SYSTEM_MESSAGE
        identifier.client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "dataset"
            output = Path(temp) / "output"
            self.build_dataset(root)
            with patch("scripts.evaluate_realworld.create_identifier", return_value=identifier) as factory:
                self.run_main(root, output, "--model", "fake-model")
                self.assertEqual(factory.call_args.kwargs["system_message"], REALWORLD_SYSTEM_MESSAGE)
            self.assertEqual(len(captured), 2)
            self.assertEqual(captured[0]["messages"][0]["content"], REALWORLD_SYSTEM_MESSAGE)
            self.assertEqual(captured[0]["max_completion_tokens"], 8192)
            self.assertNotIn("temperature", captured[0])
            image = next(x for x in captured[0]["messages"][1]["content"] if x["type"] == "image_url")
            self.assertEqual(image["image_url"]["detail"], "high")
            paths = sorted(output.rglob("*.json"))
            results = [load_json(p) for p in paths]
            self.assertEqual(sum(x["correct"] for x in results), 1)
            self.assertEqual(results[0]["evaluation_protocol_version"], "realworld_eval_v1_compatible")
            self.assertEqual(results[0]["schema_version"], "1.0")
            self.assertEqual(results[0]["dataset_kind"], "real_robot_frozen")
            self.assertEqual(results[0]["token_usage"]["total_tokens"], 15)
            with patch("scripts.evaluate_realworld.create_identifier", side_effect=AssertionError("API called")):
                self.run_main(root, output, "--model", "fake-model", "--resume")
                result = load_json(paths[0])
                result["input_content_sha256"] = "different-input"
                atomic_write_json(paths[0], result)
                with self.assertRaisesRegex(ValueError, "input_content_sha256"):
                    self.run_main(root, output, "--model", "fake-model", "--resume")

    def test_random_resume_is_independent_of_subset_and_dataset_filter_is_checked(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "dataset"
            self.build_dataset(root)
            output = Path(temp) / "output"
            fresh = Path(temp) / "fresh"
            self.run_main(root, output, "--model", "random", "--limit", "1")
            self.run_main(root, output, "--model", "random", "--resume")
            self.run_main(root, fresh, "--model", "random")
            choices = lambda directory: {
                load_json(p)["episode_id"]: load_json(p)["choice"]
                for p in directory.rglob("*.json")
            }
            self.assertEqual(choices(output), choices(fresh))
            with self.assertRaisesRegex(ValueError, "absent from this dataset"):
                self.run_main(root, output, "--model", "random", "--test-type", "choice")


if __name__ == "__main__":
    unittest.main()
