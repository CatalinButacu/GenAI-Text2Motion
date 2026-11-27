# python scripts/maintenance/show_config.py configs/generator/X.yaml
import argparse
import json
from dataclasses import asdict
from pathlib import PurePath

import yaml

from text2motion.app.config.loading import load_config


def posix_text(value: object) -> str:
    return value.as_posix() if isinstance(value, PurePath) else str(value)


def main() -> None:
    parser = argparse.ArgumentParser(description="Print a config with its base file merged in.")
    parser.add_argument("config")
    config = load_config(parser.parse_args().config)
    resolved = json.loads(json.dumps(asdict(config), default=posix_text))
    print(yaml.safe_dump(resolved, sort_keys=False), end="")


if __name__ == "__main__":
    main()
