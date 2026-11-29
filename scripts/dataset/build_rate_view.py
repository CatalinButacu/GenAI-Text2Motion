# .\.venv\Scripts\python.exe scripts/dataset/build_rate_view.py --fps 20 [--method stride|lowpass] [--master data/HumanML3D_120fps]
import argparse
import pathlib

from text2motion.dataset.views import VIEW_METHODS, ensure_rate_view

REPO = pathlib.Path(__file__).resolve().parents[2]


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build joints and 263 features at a target frame rate from a master folder."
    )
    parser.add_argument("--fps", type=int, required=True)
    parser.add_argument("--method", choices=VIEW_METHODS, default="stride")
    parser.add_argument("--master", type=pathlib.Path, default=REPO / "data" / "HumanML3D_120fps")
    parser.add_argument("--views", type=pathlib.Path, default=REPO / "data" / "views")
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    folder = ensure_rate_view(arguments.master, arguments.fps, arguments.method, arguments.views)
    print(f"{folder} is ready at {arguments.fps} fps ({arguments.method})", flush=True)


if __name__ == "__main__":
    main()
