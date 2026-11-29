# .\.venv\Scripts\python.exe scripts/dataset/build_heldout_60fps.py [--fps 60] [--master data/HumanML3D_60fps] [--out data/HumanML3D_60fps_heldout]
import argparse
import csv
import json
import pathlib
import shutil
from collections.abc import Hashable, Mapping
from typing import Any, cast

import numpy as np

from text2motion.common.manifest import write_manifest
from text2motion.dataset.contracts import FEATURES_MANIFEST
from text2motion.dataset.core.windows import CropError
from text2motion.dataset.sources.amass.poses import HELD_OUT_CLOCKED_POSES
from text2motion.dataset.sources.humanml3d.build import reference_params, write_encoded_clips
from text2motion.dataset.sources.humanml3d.index_stage import cut_index_row
from text2motion.dataset.sources.humanml3d.layout import Hml3dPreparationLayout
from text2motion.dataset.sources.humanml3d.official import index_frame_scale
from text2motion.motion.representation import JOINTS, swap_left_right
from text2motion.motion.storage import MEAN_FILE, STD_FILE

REPO = pathlib.Path(__file__).resolve().parents[2]
HELD_OUT_SPLITS = ("val", "test")
REFERENCE_CLIP = "000021"


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Cut the val and test clips at a true 60 fps from the clocked AMASS poses."
    )
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument(
        "--no-stats",
        action="store_true",
        help="do not copy the master Mean and Std (a joints-only master has none)",
    )
    parser.add_argument("--master", type=pathlib.Path, default=REPO / "data" / "HumanML3D_60fps")
    parser.add_argument(
        "--out", type=pathlib.Path, default=REPO / "data" / "HumanML3D_60fps_heldout"
    )
    parser.add_argument(
        "--official", type=pathlib.Path, default=REPO / "data" / "HumanML3D_official"
    )
    return parser.parse_args()


def held_out_names(official: pathlib.Path) -> dict[str, list[str]]:
    names = {}
    for split in HELD_OUT_SPLITS:
        listed = (official / f"{split}.txt").read_text(encoding="utf-8").split()
        names[split] = [name for name in listed if not name.startswith("M")]
    return names


def write_split_lists(out: pathlib.Path, built: dict[str, list[str]]) -> None:
    for split, names in built.items():
        lines = [line for name in names for line in (name, f"M{name}")]
        (out / f"{split}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def cut_clip(
    row: dict[str, str], pose_root: pathlib.Path, joints_dir: pathlib.Path, fps: int
) -> str:
    try:
        data = cut_index_row(
            cast(Mapping[Hashable, Any], row), pose_root, fps, index_frame_scale(fps)
        )
    except CropError:
        return "invalid"
    if data is None:
        return "no_pose"
    name = str(row["new_name"]).removesuffix(".npy")
    np.save(joints_dir / f"{name}.npy", data)
    np.save(joints_dir / f"M{name}.npy", swap_left_right(data))
    return "built"


def cut_held_out(arguments: argparse.Namespace, layout: Hml3dPreparationLayout):
    with (arguments.official / "index.csv").open(newline="", encoding="utf-8") as handle:
        rows = {row["new_name"].removesuffix(".npy"): row for row in csv.DictReader(handle)}
    built: dict[str, list[str]] = {}
    counts: dict[str, dict[str, int]] = {}
    for split, names in held_out_names(arguments.official).items():
        outcomes = {
            name: cut_clip(
                rows[name], arguments.master / HELD_OUT_CLOCKED_POSES, layout.joints, arguments.fps
            )
            for name in names
        }
        built[split] = [name for name, outcome in outcomes.items() if outcome == "built"]
        counts[split] = {
            key: list(outcomes.values()).count(key) for key in ("built", "no_pose", "invalid")
        }
    return built, counts


def main() -> None:
    arguments = parse_arguments()
    layout = Hml3dPreparationLayout(arguments.out)
    layout.mkdirs()
    built, counts = cut_held_out(arguments, layout)
    write_split_lists(arguments.out, built)
    params = reference_params(
        arguments.master / "joints" / f"{REFERENCE_CLIP}.npy", JOINTS, arguments.fps
    )
    clips = sorted(path.name for path in layout.joints.glob("*.npy"))
    frames, failed = write_encoded_clips(clips, layout, params, JOINTS)
    for name in () if arguments.no_stats else (MEAN_FILE, STD_FILE):
        shutil.copyfile(arguments.master / name, arguments.out / name)
    recipe = {
        "fps": arguments.fps,
        "master": arguments.master.as_posix(),
        "reference_clip": REFERENCE_CLIP,
    }
    status = {
        "written": len(clips) - len(failed),
        "frames": frames,
        "failed_names": failed,
        "splits": counts,
    }
    write_manifest(arguments.out / FEATURES_MANIFEST, recipe, {**status, "complete": not failed})
    print(json.dumps(counts, indent=2), flush=True)


if __name__ == "__main__":
    main()
