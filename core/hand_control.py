"""Shadow Hand actuator targets, independent of actuator order in the model.

``HandControl`` changes ``data.ctrl`` only. The caller owns ``mj_step`` and any
arm controller. Logical actuator names such as ``lh_FFJ3`` are kept for the
existing planner; ``FFJ3`` and the full MuJoCo actuator name also work.
"""

import mujoco
import numpy as np

from core.hand_state import StateStruct, resolve_hand_prefix


class HandControl:
    """Control one left Shadow Hand in a standalone or attached MuJoCo model.

    Args:
        model: Compiled MuJoCo model.
        data: MuJoCo data belonging to ``model``.
        hand_prefix: Body/site prefix, e.g. ``"lh_"`` or ``"hand_lh_"``.
            ``None`` detects the unique hand from its palm-center site.

    ``set_actuator_target`` accepts a position target in radians (or the
    tendon position unit for ``*J0``). ``set_synergy`` accepts [0, 1] for
    flexion, thumb and wrist groups; 0 is the neutral target 0 and 1 is
    each actuator's positive limit. ``spread`` is an angle in radians.
    """

    ACTUATORS = (
        "WRJ2", "WRJ1", "THJ5", "THJ4", "THJ3", "THJ2", "THJ1",
        "FFJ4", "FFJ3", "FFJ0", "MFJ4", "MFJ3", "MFJ0",
        "RFJ4", "RFJ3", "RFJ0", "LFJ5", "LFJ4", "LFJ3", "LFJ0",
    )
    DEFAULT_SYNERGIES = {
        "grasp": ("FFJ3", "MFJ3", "RFJ3", "LFJ3", "LFJ5"),
        "curl": ("FFJ0", "MFJ0", "RFJ0", "LFJ0"),
        "spread": ("FFJ4", "MFJ4", "RFJ4", "LFJ4"),
        "thumb_base": ("THJ5", "THJ4"),
        "thumb_flex": ("THJ3", "THJ2", "THJ1"),
        "wrist": ("WRJ1", "WRJ2"),
    }

    def __init__(self, model, data, hand_prefix=None):
        self.model = model
        self.data = data
        self.hand_prefix = resolve_hand_prefix(model, hand_prefix)

        # Logical names stay stable if XML <attach> prefixes or reorders actuators.
        self.act_name_list = [f"lh_{name}" for name in self.ACTUATORS]
        self.act_name_to_id = {}
        self.actuator_names = {}
        for short_name in self.ACTUATORS:
            logical_name = f"lh_{short_name}"
            actual_name = f"{self.hand_prefix}A_{short_name}"
            actuator_id = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_ACTUATOR, actual_name
            )
            if actuator_id < 0:
                raise ValueError(f"Hand actuator missing from model: {actual_name}")
            self.act_name_to_id[logical_name] = actuator_id
            self.actuator_names[logical_name] = actual_name
        self.act_id_to_name = {idx: name for name, idx in self.act_name_to_id.items()}
        self._actual_name_to_id = {
            self.actuator_names[name]: idx for name, idx in self.act_name_to_id.items()
        }
        self.synergy_map = {
            group: [f"lh_{name}" for name in names]
            for group, names in self.DEFAULT_SYNERGIES.items()
        }

        self.joint_range = {}
        for joint_id in range(model.njnt):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id)
            if name:
                self.joint_range[name] = tuple(model.jnt_range[joint_id])
        self.jnt_range_dic = {
            name: list(bounds) for name, bounds in self.joint_range.items()
        }

    def _actuator_id(self, name):
        if name in self.act_name_to_id:
            return self.act_name_to_id[name]
        if name in self._actual_name_to_id:
            return self._actual_name_to_id[name]
        logical_name = f"lh_{name}"
        if logical_name in self.act_name_to_id:
            return self.act_name_to_id[logical_name]
        raise ValueError(f"Unknown hand actuator: {name}")

    @staticmethod
    def _finite_scalar(value, label):
        if not np.isscalar(value):
            raise ValueError(f"{label} must be a finite scalar, got {value!r}")
        try:
            value = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{label} must be a finite scalar") from exc
        if not np.isfinite(value):
            raise ValueError(f"{label} must be a finite scalar, got {value!r}")
        return value

    def set_actuator_target(self, name, value):
        """Write one actuator target, clipped to its MuJoCo ctrlrange."""
        actuator_id = self._actuator_id(name)
        value = self._finite_scalar(value, name)
        if self.model.actuator_ctrllimited[actuator_id]:
            low, high = self.model.actuator_ctrlrange[actuator_id]
            value = float(np.clip(value, low, high))
        self.data.ctrl[actuator_id] = value

    def get_actuator_target(self, name):
        """Return the current ``data.ctrl`` target for one hand actuator."""
        return float(self.data.ctrl[self._actuator_id(name)])

    def set_normalized_action(self, action):
        """Apply a 20D policy action in ACTUATORS order.

        Each component is in [-1, 1]: -1 selects the lower ctrlrange,
        0 selects the neutral target 0, and +1 selects the upper ctrlrange.
        The whole action is checked before any write.
        """
        action = np.asarray(action, dtype=float)
        if action.shape != (len(self.ACTUATORS),):
            raise ValueError(f"Expected action shape ({len(self.ACTUATORS)},), got {action.shape}")
        if not np.all(np.isfinite(action)) or np.any(np.abs(action) > 1):
            raise ValueError("Action components must be finite values in [-1, 1]")
        ids = np.array([self.act_name_to_id[f"lh_{name}"] for name in self.ACTUATORS])
        if not np.all(self.model.actuator_ctrllimited[ids]):
            raise ValueError("Normalized actions require ctrlrange on every hand actuator")
        low = self.model.actuator_ctrlrange[ids, 0]
        high = self.model.actuator_ctrlrange[ids, 1]
        if np.any(low > 0) or np.any(high < 0):
            raise ValueError("Normalized actions require each ctrlrange to contain zero")
        self.data.ctrl[ids] = np.where(action < 0, action * -low, action * high)

    def set_synergy(self, group, value):
        """Write one synergy; ``spread`` is radians, other groups use [0, 1]."""
        if group not in self.synergy_map:
            raise ValueError(f"Unknown synergy group: {group}")
        value = self._finite_scalar(value, group)
        if group == "spread":
            if not -0.2 <= value <= 0.3:
                raise ValueError("spread must be in [-0.2, 0.3] radians")
        elif not 0.0 <= value <= 1.0:
            raise ValueError(f"{group} must be in [0, 1]")

        # Resolve all names before writing, so a bad custom map is atomic.
        actuator_ids = [self._actuator_id(name) for name in self.synergy_map[group]]
        for actuator_id in actuator_ids:
            if group == "spread":
                target = value
            else:
                upper = self.model.actuator_ctrlrange[actuator_id, 1]
                target = value * upper
            self.set_actuator_target(self.act_id_to_name[actuator_id], target)

    def set_hand_state(self, state: StateStruct):
        """Apply six hand synergies; palm pose belongs to the arm."""
        if state.hand_prefix != self.hand_prefix:
            raise ValueError("Hand state prefix does not match the controller")
        self.set_synergy("grasp", state.grasp_synergy)
        self.set_synergy("curl", state.curl_synergy)
        self.set_synergy("spread", state.spread_synergy)
        self.set_synergy("thumb_base", state.thumb_base_synergy)
        self.set_synergy("thumb_flex", state.thumb_flex_synergy)
        self.set_synergy("wrist", state.wrist_synergy)

    def set_synergy_map(self, synergy_map):
        """Replace group membership using logical or full actuator names."""
        if set(synergy_map) != set(self.DEFAULT_SYNERGIES):
            raise ValueError(f"Expected synergy groups: {tuple(self.DEFAULT_SYNERGIES)}")
        resolved = {}
        for group, names in synergy_map.items():
            ids = [self._actuator_id(name) for name in names]
            if not ids:
                raise ValueError(f"Synergy group {group} cannot be empty")
            resolved[group] = [self.act_id_to_name[idx] for idx in ids]
        self.synergy_map = resolved

    # Compatibility with the original planner's API.
    def set_act_val(self, act_name, value):
        self.set_actuator_target(act_name, value)

    def get_act_val(self, act_name):
        return self.get_actuator_target(act_name)

    def set_syn_val(self, group, value):
        self.set_synergy(group, value)

    def get_act_name(self, act_id):
        if act_id not in self.act_id_to_name:
            raise ValueError(f"Unknown hand actuator id: {act_id}")
        return self.act_id_to_name[act_id]

    def get_act_name_list(self):
        return self.act_name_list.copy()

    def get_act_name_to_id_dic(self):
        return self.act_name_to_id.copy()

    def get_act_id_to_name_dic(self):
        return self.act_id_to_name.copy()

    def get_synergy_map(self):
        return {group: names.copy() for group, names in self.synergy_map.items()}

    def print_all_act_val(self):
        print("\n【Current Hand Actuator Targets】")
        for group, names in self.synergy_map.items():
            print(f"  Synergy Group: {group}")
            for name in names:
                print(f"    {self.actuator_names[name]}: {self.get_act_val(name):.4f}")
