# python scripts/maintenance/show_config.py --parts tokenizer/T generator/G
import argparse
import json
from dataclasses import asdict
from pathlib import PurePath

import yaml

from text2motion.app.config.loading import load_config
from text2motion.app.config.parts import write_merged_config


def posix_text(value: object) -> str:
    return value.as_posix() if isinstance(value, PurePath) else str(value)


def main() -> None:
    parser = argparse.ArgumentParser(description="Print the full config that a run would use.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", help="a complete config file")
    source.add_argument("--parts", nargs="+", help="configs/base.yaml plus <role>/<name> parts")
    args = parser.parse_args()
    path = args.config or write_merged_config(args.parts)
    resolved = json.loads(json.dumps(asdict(load_config(path)), default=posix_text))
    print(f"# from {posix_text(path)}")
    print(yaml.safe_dump(resolved, sort_keys=False), end="")


if __name__ == "__main__":
    main()
