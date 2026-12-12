"""Task-progress prompts for a phase-conditioned palm-pose policy.

The caller supplies the next subtask from its task plan. This is intentional
conditioning, so phase accuracy in this mode is not autonomous planning.
"""

from vla.high_level_adapter import PHASE_NAMES


PROMPT_VERSION = "phase_prompt_v1"
PHASE_INSTRUCTIONS = {
    "approach": "Next subtask: approach the object with an open hand.",
    "grasp": "Next subtask: move to the grasp pose and close the hand.",
    "lift": "Next subtask: lift the held object.",
    "hold": "Next subtask: hold the lifted object steady.",
}


def phase_prompt(base_task: str, phase: str) -> str:
    if not isinstance(base_task, str) or not base_task.strip():
        raise ValueError("A nonempty base task is required")
    if phase not in PHASE_NAMES:
        raise ValueError(f"Unsupported phase prompt: {phase}")
    return f"{base_task.strip()} {PHASE_INSTRUCTIONS[phase]}"
