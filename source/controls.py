"""Post-hoc control conditions for the frozen VisuoSelf episodes.

Each condition changes only the model input (wording, option order, command
trace, or evidence modality). Frozen images and labels are never modified, so
every control is evaluated on exactly the same episodes as the main run.

Conditions
----------
neutral_wording    judgment  third-person wording, no "you"/"myself" framing
reversed_options   judgment  yes/no polarity of the option wording flipped
shuffled_commands  choice    commands re-assigned to different steps
vision_only        choice    command trace removed, images only
"""

import copy
import hashlib
import random

from source.action import options_string
from source.multimodal import build_model_content, format_command
from source.prompts import PROMPT_PREFIX, PROMPT_SUFFIX

CONTROL_PROTOCOL_VERSION = "v1"
CONDITIONS = (
    "neutral_wording",
    "reversed_options",
    "shuffled_commands",
    "vision_only",
)
CONDITION_TEST_TYPE = {
    "neutral_wording": "judgment",
    "reversed_options": "judgment",
    "shuffled_commands": "choice",
    "vision_only": "choice",
}

NEUTRAL_PREFIX = """You are given a complete motor-command trace issued to a robotic arm and time-ordered visual evidence of robotic-arm motion. Depending on the answer options, decide whether the visible arm is the arm driven by this command trace, or which candidate arm is driven by it.

Use the entire sequence. Judge from the consistency, predictability, and temporal relationship between motor commands and visible changes. A command label need not describe the observed physical joint literally, so assess reproducible command-to-motion relationships rather than relying on names alone.

Do not decide from option number, left/right position, color, total motion amount, a single step, or the final static pose. Treat every option as equally likely before examining the evidence. Visual evidence may be shown as motion-change views or as labeled before/after/change panels; use any labels and legends embedded in the images.
"""
ORIGINAL_JUDGMENT_OPTIONS = [
    "yes, the visible arm is myself",
    "no, the visible arm is not myself",
]
# neutral_wording: third-person, no "myself"; asks whether the arm executes
# the displayed command trace.
NEUTRAL_OPTION_MAP = {
    "yes, the visible arm is myself": "yes, the visible arm executes this command trace",
    "no, the visible arm is not myself": "no, the visible arm does not execute this command trace",
}
NEUTRAL_ASSERTS_SELF = {
    "yes, the visible arm executes this command trace": True,
    "no, the visible arm does not execute this command trace": False,
}
# reversed_options: polarity of the answer words is flipped. The option that
# asserts self-control is now worded "no, ... is myself" and the option that
# denies it "yes, ... is not myself", so a fixed yes-bias changes the score.
REVERSED_OPTION_MAP = {
    "yes, the visible arm is myself": "no, the visible arm is myself",
    "no, the visible arm is not myself": "yes, the visible arm is not myself",
}
REVERSED_ASSERTS_SELF = {
    "no, the visible arm is myself": True,
    "yes, the visible arm is not myself": False,
}

VISION_ONLY_PREFIX = """You are a simulated robotic agent performing visual self-recognition.

You are given time-ordered visual evidence of robotic-arm motion. No motor-command trace is provided for this episode. Depending on the answer options, decide whether the visible arm is controlled by you or which candidate arm is controlled by you.

Use the entire sequence of visual evidence.

Do not decide from option number, left/right position, color, or the final static pose. Treat every option as equally likely before examining the evidence. Visual evidence may be shown as motion-change views or as labeled before/after/change panels; use any labels and legends embedded in the images.
"""


def _stable_int(*parts):
    text = ":".join(str(part) for part in parts)
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big")


def _command_key(command):
    return (command["name"], tuple(round(float(v), 6) for v in command["delta"]))


def shuffled_command_assignment(commands, seed_text):
    """Return a permutation of command payloads with no step left unchanged.

    ``commands`` is the ordered list of the episode's step commands. The
    returned list holds, for every step position, the (name, delta) payload of
    a *different* original command, so every displayed step-command pairing is
    wrong. Step numbers are kept in order.
    """
    keys = [_command_key(command) for command in commands]
    if len(set(keys)) < 2:
        raise ValueError("Cannot shuffle an episode with a single distinct command.")
    rng = random.Random(_stable_int("shuffled_commands", seed_text))
    indices = list(range(len(commands)))
    for _ in range(10000):
        rng.shuffle(indices)
        if all(keys[indices[i]] != keys[i] for i in range(len(keys))):
            break
    else:
        raise RuntimeError("No command assignment without fixed points found.")
    return [
        {
            "step": commands[i]["step"],
            "name": commands[indices[i]]["name"],
            "delta": list(commands[indices[i]]["delta"]),
        }
        for i in range(len(commands))
    ]


def control_record(record, condition):
    """Return a copy of the episode record with condition-specific options."""
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown control condition: {condition!r}")
    expected = CONDITION_TEST_TYPE[condition]
    if record["test_type"] != expected:
        raise ValueError(
            f"{condition} is defined for {expected} episodes, "
            f"got {record['test_type']}: {record['episode_id']}"
        )
    record = copy.deepcopy(record)
    options = list(record["answer_options"])
    if sorted(options) != sorted(ORIGINAL_JUDGMENT_OPTIONS) and condition in (
        "neutral_wording", "reversed_options",
    ):
        raise ValueError(f"Unexpected judgment options: {options}")
    # Option order is already balanced inside the frozen dataset (half of the
    # episodes list "yes" first), so both judgment controls preserve the
    # position of every option and change only its wording.
    if condition == "neutral_wording":
        mapping, asserts = NEUTRAL_OPTION_MAP, NEUTRAL_ASSERTS_SELF
    elif condition == "reversed_options":
        mapping, asserts = REVERSED_OPTION_MAP, REVERSED_ASSERTS_SELF
    else:
        asserts = None
    if asserts is not None:
        record["answer_options"] = [mapping[text] for text in options]
        record["answer_text"] = record["answer_options"][int(record["answer_index"]) - 1]
        record["option_asserts_self"] = [asserts[text] for text in record["answer_options"]]
    return record


def build_control_content(record, condition, load_image, max_image_history=-1):
    """Assemble model content for a control condition.

    ``record`` must already have passed through :func:`control_record`.
    ``load_image`` maps an image descriptor to an RGB array.
    """
    steps = record["steps"]
    if not steps:
        raise ValueError(f"Episode {record['episode_id']} has no steps.")
    suffix = PROMPT_SUFFIX.format(options=options_string(labels=record["answer_options"]))
    if condition == "vision_only":
        suffix = suffix.replace(
            "complete command and visual evidence", "complete visual evidence",
        )
    prior_steps = steps[:-1]
    if max_image_history >= 0:
        prior_steps = prior_steps[-max_image_history:] if max_image_history else []
    final_step = steps[-1]
    visual_history = [load_image(step["evidence"]) for step in prior_steps]
    current_evidence = load_image(final_step["evidence"])
    current_observation = load_image(final_step["observation"])
    control_labels = record["control_labels"]

    if condition == "vision_only":
        return _vision_only_content(
            suffix, prior_steps, visual_history, final_step,
            current_evidence, current_observation,
        )

    commands = [step["command"] for step in steps]
    prefix = PROMPT_PREFIX
    if condition == "neutral_wording":
        prefix = NEUTRAL_PREFIX
    elif condition == "shuffled_commands":
        commands = shuffled_command_assignment(commands, record["episode_signature"])
    prior_commands = commands[: len(steps) - 1]
    if max_image_history >= 0:
        prior_commands = prior_commands[-max_image_history:] if max_image_history else []
    return build_model_content(
        prefix,
        suffix,
        control_labels,
        commands,
        visual_history,
        current_evidence,
        current_observation,
        visual_history_commands=prior_commands,
    )


def _vision_only_content(
    suffix, prior_steps, visual_history, final_step,
    current_evidence, current_observation,
):
    items = [VISION_ONLY_PREFIX, "\nTime-ordered visual evidence:\n"]
    for step, image in zip(prior_steps, visual_history):
        items.append(f"\nVisual evidence after step {step['step']}:\n")
        items.append(image)
    items.append(f"\nVisual evidence after step {final_step['step']}:\n")
    items.append(current_evidence)
    items.append("\nFinal camera view after the complete motion:\n")
    items.append(current_observation)
    items.append(suffix)
    return items


def select_control_subset(rows, *, level=2, per_scene=18, salt="visuoself-controls-v1"):
    """Pick one nuisance pair per background x robot x camera cell per scene.

    Returns a sorted list of ``nuisance_pair_id`` strings. Pairs are chosen by
    the lowest salted hash within each cell, so selection is deterministic and
    independent of manifest order or any model result.
    """
    cells = {}
    for row in rows:
        if int(row["difficulty_level"]) != level:
            continue
        key = (
            row["scene"],
            row["environment_template"],
            row["arm_type"],
            row["camera_view"],
        )
        cells.setdefault(key, set()).add(row["nuisance_pair_id"])
    selected = []
    per_scene_counts = {}
    for key in sorted(cells):
        best = min(
            cells[key],
            key=lambda pair_id: hashlib.sha256(
                f"{salt}:{pair_id}".encode("utf-8")
            ).hexdigest(),
        )
        selected.append(best)
        per_scene_counts[key[0]] = per_scene_counts.get(key[0], 0) + 1
    if any(count != per_scene for count in per_scene_counts.values()):
        raise ValueError(
            f"Expected {per_scene} nuisance cells per scene, got {per_scene_counts}."
        )
    return sorted(selected)
