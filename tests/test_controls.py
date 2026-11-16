import unittest

from source.controls import (
    CONDITIONS,
    control_record,
    shuffled_command_assignment,
    select_control_subset,
)


def _judgment(options, index):
    return {
        "test_type": "judgment", "episode_id": "e", "answer_options": options,
        "answer_index": index, "answer_text": options[index - 1],
    }


YES_FIRST = ["yes, the visible arm is myself", "no, the visible arm is not myself"]


class ControlTests(unittest.TestCase):
    def test_shuffle_changes_every_step_and_keeps_multiset(self):
        cmds = [
            {"step": i + 1, "name": n, "delta": [float(i % 3), 0.0]}
            for i, n in enumerate("abcdabcd")
        ]
        cmds = [{**c, "delta": [{"a": 1.0, "b": 2.0, "c": 3.0, "d": 4.0}[c["name"]], 0.0]} for c in cmds]
        out = shuffled_command_assignment(cmds, "sig")
        self.assertEqual([c["step"] for c in out], [c["step"] for c in cmds])
        self.assertTrue(all(o["name"] != c["name"] for o, c in zip(out, cmds)))
        self.assertEqual(sorted(o["name"] for o in out), sorted(c["name"] for c in cmds))
        self.assertEqual(out, shuffled_command_assignment(cmds, "sig"))

    def test_judgment_controls_preserve_answer_position(self):
        for options, index in ((YES_FIRST, 1), (YES_FIRST[::-1], 1)):
            for cond in ("neutral_wording", "reversed_options"):
                rec = control_record(_judgment(options, index), cond)
                self.assertEqual(rec["answer_index"], index)
                self.assertEqual(
                    rec["option_asserts_self"][rec["answer_index"] - 1],
                    options[index - 1].startswith("yes"),
                )

    def test_wrong_test_type_rejected(self):
        rec = _judgment(YES_FIRST, 1)
        rec["test_type"] = "choice"
        with self.assertRaises(ValueError):
            control_record(rec, "neutral_wording")
        self.assertEqual(len(CONDITIONS), 4)

    def test_subset_one_pair_per_cell(self):
        rows = []
        for scene in (1, 2):
            for env in "ab":
                for arm in "xy":
                    for view in "fo":
                        for k in range(2):
                            rows.append({
                                "scene": scene, "difficulty_level": 2,
                                "environment_template": env, "arm_type": arm,
                                "camera_view": view,
                                "nuisance_pair_id": f"{scene}{env}{arm}{view}{k}",
                            })
        ids = select_control_subset(rows, per_scene=8)
        self.assertEqual(len(ids), 16)
        self.assertEqual(ids, select_control_subset(rows[::-1], per_scene=8))


if __name__ == "__main__":
    unittest.main()
