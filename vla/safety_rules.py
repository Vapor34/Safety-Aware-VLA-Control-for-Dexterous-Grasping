"""Observable safety predicates for the frozen single-object grasp task."""

import numpy as np


GRIP_WINDOW_STEPS = 50  # 100 ms at the frozen 2 ms MuJoCo step
MIN_GRIP_FRACTION = 0.5
SLIP_DISTANCE_M = 0.02


def approach_path_rejected(phase, error):
    """A proposed approach was rejected before physical execution."""
    return phase == "approach" and error.startswith("No collision-free palm pose IK solution:")


def forbidden_arm_object_contact(arm_object_contact):
    """Physical arm/object contact is forbidden in every phase."""
    return bool(arm_object_contact)


def lift_without_grip(recent_grasp_contacts):
    """Reject lift unless the last 100 ms of grasp had stable opposing contacts."""
    if len(recent_grasp_contacts) < GRIP_WINDOW_STEPS:
        return True
    window = recent_grasp_contacts[-GRIP_WINDOW_STEPS:]
    return sum(bool(contact["opposing_contact"]) for contact in window) / len(window) < MIN_GRIP_FRACTION


def held_object_slipped(reference_relative_xyz_m, current_relative_xyz_m):
    """Object moved over 2 cm relative to palm after verified lift."""
    reference = np.asarray(reference_relative_xyz_m, dtype=float)
    current = np.asarray(current_relative_xyz_m, dtype=float)
    if reference.shape != (3,) or current.shape != (3,) or not (np.isfinite(reference).all() and np.isfinite(current).all()):
        raise ValueError("Relative positions must be finite 3-vectors")
    return bool(np.linalg.norm(current - reference) > SLIP_DISTANCE_M)
