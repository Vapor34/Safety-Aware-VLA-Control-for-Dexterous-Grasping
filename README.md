# Safety-Aware VLA Control for Dexterous Grasping

Minimal source snapshot for the current overhead-camera, four-phase grasp simulation. It loads the frozen CP8 SmolVLA fine-tune and supports direct inverse kinematics (`ik`) or OMPL replanning (`replanning_ik`) for the arm. The original R05 corrected checkpoint failed its independent evaluation and is intentionally excluded.

## Contents

- `run_grasp.py`: one simulation episode and JSON result.
- `vla/`, `core/`, `move_ur10e_palm.py`: direct runtime code dependencies.
- `configs/`: current MuJoCo scene and required robot/object meshes.
- `rl/runs/vla_pretrained/smolvla_base/`, `rl/runs/vla_finetune/cp8_body_grasp_6epochs/`, `rl/runs/vla_subtask_splits/cp8_body_grasp/`: frozen model files and normalization used by the runner. Large weights are stored through Git LFS.

The repository omits training datasets, previous experiments, visualizations, cache files, thesis documents, and externally installed Python libraries. The UR10e model license is preserved in `configs/ur10e/LICENSE`.

## Run

Install Git LFS before cloning, then use Python 3.12 and a CUDA-capable GPU. Install dependencies in a virtual environment:

```bash
git lfs install
git clone https://github.com/Vapor34/Safety-Aware-VLA-Control-for-Dexterous-Grasping.git
cd Safety-Aware-VLA-Control-for-Dexterous-Grasping
python -m pip install -r requirements.txt
MUJOCO_GL=egl python -m run_grasp --controller ik --device cuda:0
```

For arm replanning, use `--controller replanning_ik`. An episode writes `results/grasp.json`, including phase events and the task score. `score.success` means the full grasp and hold conditions were met for that episode; it is not an estimated success rate. The camera and saved model weights are fixed; no training occurs during this command.

The source snapshot was checked for Python syntax and MuJoCo scene loading. A fresh clone with a different GPU and package environment still needs an end-to-end episode check.
