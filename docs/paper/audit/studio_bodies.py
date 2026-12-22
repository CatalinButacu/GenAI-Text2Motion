# .\.venv\Scripts\python.exe docs/paper/audit/studio_bodies.py
import json
from pathlib import Path

import numpy as np

from text2motion.studio.fitting import fit_smplx_to_joints
from text2motion.studio.studio_config import Gender, SmplxFitConfig

OUT = Path("runs/outputs/studio_smoke")
MODELS = Path("data/models/smplx_models")
WINDOW = slice(0, 200)


def main():
    rows = []
    for backbone in ("mamba", "transformer"):
        joints = np.load(OUT / f"{backbone}-joints.npy")[WINDOW]
        for gender in (Gender.NEUTRAL, Gender.MALE, Gender.FEMALE):
            fit = fit_smplx_to_joints(
                joints, SmplxFitConfig(model_dir=str(MODELS), device="cuda", gender=gender)
            )
            row = {
                "backbone": backbone,
                "gender": gender.name.lower(),
                "frames": int(joints.shape[0]),
                "joint_err_cm": round(float(fit.joint_err_cm), 2),
            }
            rows.append(row)
            print(json.dumps(row), flush=True)
    (OUT / "bodies.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
