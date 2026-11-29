from dataclasses import replace
from pathlib import Path

import pytest

from text2motion.app.config.schema import ApplicationConfig, ProjectPathsConfig
from text2motion.app.runtime.context import with_data_view
from text2motion.dataset.contracts import MotionDataConfig


def config(master: Path | None, out: Path | None, fps: int = 20) -> ApplicationConfig:
    data = MotionDataConfig(fps=fps, min_motion_len=2 * fps, max_motion_len=9 * fps)
    paths = ProjectPathsConfig(hml3d_master=master, hml3d_out_dir=out, views_dir=Path("views"))
    return replace(ApplicationConfig(), data=data, paths=paths)


def test_without_a_master_the_data_folder_is_kept(tmp_path):
    original = config(None, tmp_path / "data")

    assert with_data_view(original) is original


def test_a_master_gives_the_view_at_the_data_frame_rate(tmp_path, monkeypatch):
    calls = []

    def fake_view(master, fps, method, views):
        calls.append((master, fps, method, views))
        return views / "chosen"

    monkeypatch.setattr("text2motion.app.runtime.context.ensure_rate_view", fake_view)

    resolved = with_data_view(config(tmp_path / "HumanML3D_120fps", None, fps=60))

    assert calls == [(tmp_path / "HumanML3D_120fps", 60, "stride", Path("views"))]
    assert resolved.paths.hml3d_out_dir == Path("views") / "chosen"


def test_a_master_and_a_data_folder_together_fail(tmp_path):
    with pytest.raises(ValueError, match="not both"):
        with_data_view(config(tmp_path / "master", tmp_path / "data"))


def test_an_unknown_view_method_fails():
    with pytest.raises(ValueError, match="view_method"):
        MotionDataConfig(view_method="nearest")


def babel_config(master: Path | None, sources: tuple[str, ...]) -> ApplicationConfig:
    data = MotionDataConfig(sources=sources)
    paths = ProjectPathsConfig(babel_master=master, views_dir=Path("views"))
    return replace(ApplicationConfig(), data=data, paths=paths)


def test_babel_needs_both_the_source_name_and_the_master_folder(tmp_path):
    with pytest.raises(ValueError, match="babel_master exactly"):
        with_data_view(babel_config(None, ("humanml3d", "babel")))
    with pytest.raises(ValueError, match="babel_master exactly"):
        with_data_view(babel_config(tmp_path / "BABEL_120fps", ("humanml3d",)))


def test_a_babel_master_gives_its_view_at_the_data_frame_rate(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "text2motion.app.runtime.context.ensure_rate_view",
        lambda master, fps, method, views: views / f"{master.name}_{fps}",
    )

    resolved = with_data_view(babel_config(tmp_path / "BABEL_120fps", ("humanml3d", "babel")))

    assert resolved.paths.babel_dir == Path("views") / "BABEL_120fps_20"
