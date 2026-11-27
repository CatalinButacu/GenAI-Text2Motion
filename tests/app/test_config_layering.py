from pathlib import Path

import pytest

from text2motion.app.config.loading import load_config, merge_sections

BASE = """
seed: 2026
device: cpu
paths:
  checkpoints_dir: base_checkpoints
  outputs_dir: base_outputs
generator:
  d_model: 512
  n_layers: 8
"""


def write(folder: Path, name: str, text: str) -> Path:
    path = folder / name
    path.write_text(text, encoding="utf-8")
    return path


def test_an_experiment_file_keeps_the_base_and_overrides_only_its_own_keys(tmp_path):
    base = write(tmp_path, "base.yaml", BASE)
    experiment = write(
        tmp_path,
        "twin.yaml",
        f"base: {base.as_posix()}\npaths:\n  outputs_dir: twin_outputs\ngenerator:\n  d_model: 320\n",
    )

    config = load_config(experiment)

    assert config.seed == 2026
    assert config.paths.checkpoints_dir == Path("base_checkpoints")
    assert config.paths.outputs_dir == Path("twin_outputs")
    assert (config.generator.d_model, config.generator.n_layers) == (320, 8)


def test_a_file_without_base_loads_as_a_complete_file(tmp_path):
    config = load_config(write(tmp_path, "complete.yaml", BASE))

    assert config.generator.d_model == 512


def test_a_base_cannot_name_a_base_of_its_own(tmp_path):
    root = write(tmp_path, "root.yaml", BASE)
    middle = write(tmp_path, "middle.yaml", f"base: {root.as_posix()}\n")
    experiment = write(tmp_path, "twin.yaml", f"base: {middle.as_posix()}\n")

    with pytest.raises(ValueError, match="cannot name a base of its own"):
        load_config(experiment)


def test_a_missing_base_fails_loud(tmp_path):
    experiment = write(tmp_path, "twin.yaml", f"base: {(tmp_path / 'none.yaml').as_posix()}\n")

    with pytest.raises(FileNotFoundError, match="none.yaml"):
        load_config(experiment)


def test_an_unknown_key_in_the_experiment_file_still_fails(tmp_path):
    base = write(tmp_path, "base.yaml", BASE)
    experiment = write(
        tmp_path, "twin.yaml", f"base: {base.as_posix()}\ngenerator:\n  d_modle: 320\n"
    )

    with pytest.raises(ValueError, match="d_modle"):
        load_config(experiment)


def test_lists_are_replaced_not_joined():
    merged = merge_sections({"data": {"sources": ["humanml3d"]}}, {"data": {"sources": ["amass"]}})

    assert merged == {"data": {"sources": ["amass"]}}


def test_the_repository_base_loads_on_its_own():
    config = load_config("configs/base.yaml")

    assert config.seed == 2026
    assert config.paths.hml3d_out_dir == Path("data/HumanML3D_60fps")
