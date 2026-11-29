from pathlib import Path

import pytest

from text2motion.app.config.loading import load_config, merge_sections
from text2motion.app.config.parts import split_parts, with_parts_config, write_merged_config

BASE = """seed: 2026
device: cpu
paths:
  checkpoints_dir: base_checkpoints
  outputs_dir: base_outputs
generator:
  d_model: 512
  n_layers: 8
"""


def write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def layout(root: Path) -> tuple[Path, Path, Path]:
    base = write(root / "configs" / "base.yaml", BASE)
    parts = root / "configs" / "parts"
    write(parts / "generator" / "w320.yaml", "generator:\n  d_model: 320\n")
    write(parts / "generator" / "w384.yaml", "generator:\n  d_model: 384\n")
    write(parts / "tokenizer" / "causal.yaml", "tokenizer:\n  causal: true\n")
    write(
        parts / "tokenizer" / "sneaky.yaml",
        "tokenizer:\n  causal: true\npaths:\n  outputs_dir: x\n",
    )
    return base, parts, root / "runs" / "configs"


def test_parts_override_only_their_own_keys_on_top_of_the_base(tmp_path):
    base, parts, folder = layout(tmp_path)

    config = load_config(
        write_merged_config(("generator/w320", "tokenizer/causal"), base, parts, folder)
    )

    assert config.seed == 2026
    assert config.paths.checkpoints_dir == Path("base_checkpoints")
    assert (config.generator.d_model, config.generator.n_layers) == (320, 8)
    assert config.tokenizer.causal is True


def test_the_order_of_parts_does_not_matter(tmp_path):
    base, parts, folder = layout(tmp_path)

    first = write_merged_config(("generator/w320", "tokenizer/causal"), base, parts, folder)
    second = write_merged_config(("tokenizer/causal", "generator/w320"), base, parts, folder)

    assert first == second


def test_a_different_part_gives_a_different_merged_file(tmp_path):
    base, parts, folder = layout(tmp_path)

    narrow = write_merged_config(("generator/w320",), base, parts, folder)
    wide = write_merged_config(("generator/w384",), base, parts, folder)

    assert narrow != wide


def test_two_parts_of_one_role_fail(tmp_path):
    base, parts, folder = layout(tmp_path)

    with pytest.raises(ValueError, match="repeated roles: \\['generator'\\]"):
        write_merged_config(("generator/w320", "generator/w384"), base, parts, folder)


def test_a_part_cannot_set_a_section_of_another_role(tmp_path):
    base, parts, folder = layout(tmp_path)

    with pytest.raises(ValueError, match="sets \\['paths'\\]"):
        write_merged_config(("tokenizer/sneaky",), base, parts, folder)


def test_a_data_part_may_point_to_another_data_folder(tmp_path):
    base, parts, folder = layout(tmp_path)
    write(parts / "data" / "view20.yaml", "data:\n  fps: 20\npaths:\n  outputs_dir: view_outputs\n")

    config = load_config(write_merged_config(("data/view20",), base, parts, folder))

    assert config.data.fps == 20
    assert config.paths.outputs_dir == Path("view_outputs")
    assert config.paths.checkpoints_dir == Path("base_checkpoints")


def test_an_unknown_role_or_a_missing_part_fails(tmp_path):
    base, parts, folder = layout(tmp_path)

    with pytest.raises(ValueError, match="must be <role>/<name>"):
        write_merged_config(("model/w320",), base, parts, folder)
    with pytest.raises(FileNotFoundError, match="none.yaml"):
        write_merged_config(("generator/none",), base, parts, folder)


def test_a_part_that_repeats_a_base_value_fails(tmp_path):
    base, parts, folder = layout(tmp_path)
    write(parts / "generator" / "copy.yaml", "generator:\n  d_model: 320\n  n_layers: 8\n")

    with pytest.raises(ValueError, match="already in base: \\['generator.n_layers'\\]"):
        write_merged_config(("generator/copy",), base, parts, folder)


def test_a_misspelled_key_in_a_part_still_fails(tmp_path):
    base, parts, folder = layout(tmp_path)
    write(parts / "generator" / "typo.yaml", "generator:\n  d_modle: 320\n")

    with pytest.raises(ValueError, match="d_modle"):
        load_config(write_merged_config(("generator/typo",), base, parts, folder))


def test_the_flag_is_taken_out_and_replaced_by_the_merged_config(tmp_path, monkeypatch):
    layout(tmp_path)
    monkeypatch.chdir(tmp_path)

    arguments = with_parts_config(
        ["--backbone", "mamba", "--parts", "generator/w320", "--epochs", "3"]
    )

    assert arguments[:4] == ["--backbone", "mamba", "--epochs", "3"]
    assert arguments[4] == "--config"
    assert load_config(arguments[5]).generator.d_model == 320


def test_config_and_parts_together_fail():
    with pytest.raises(ValueError, match="not both"):
        split_parts(["--config", "configs/default.yaml", "--parts", "generator/w320"])
    with pytest.raises(ValueError, match="at least one"):
        split_parts(["--parts", "--epochs", "3"])


def test_without_parts_the_arguments_are_unchanged():
    arguments = ["--config", "configs/default.yaml", "--epochs", "3"]

    assert split_parts(arguments) == (arguments, ())


def test_lists_are_replaced_not_joined():
    merged = merge_sections({"data": {"sources": ["humanml3d"]}}, {"data": {"sources": ["amass"]}})

    assert merged == {"data": {"sources": ["amass"]}}


def test_the_repository_base_loads_on_its_own():
    config = load_config("configs/base.yaml")

    assert config.seed == 2026
    assert config.paths.hml3d_master == Path("data/HumanML3D_120fps")
    assert config.paths.hml3d_out_dir is None
    assert (config.data.fps, config.data.min_motion_len, config.data.max_motion_len) == (
        60,
        120,
        588,
    )


def test_clip_lengths_outside_two_to_ten_seconds_fail(tmp_path):
    short = write(tmp_path / "short.yaml", "data:\n  fps: 60\n  min_motion_len: 40\n")
    long = write(
        tmp_path / "long.yaml", "data:\n  max_motion_len: 600\ngenerator:\n  max_seq_len: 160\n"
    )

    with pytest.raises(ValueError, match="0.67 s"):
        load_config(short)
    with pytest.raises(ValueError, match="30.00 s"):
        load_config(long)
