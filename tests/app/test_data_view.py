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


def source_config(masters: dict[str, Path], sources: tuple[str, ...]) -> ApplicationConfig:
    data = MotionDataConfig(sources=sources)
    paths = ProjectPathsConfig(source_masters=masters, views_dir=Path("views"))
    return replace(ApplicationConfig(), data=data, paths=paths)


def test_an_extra_source_needs_its_master_folder_and_humanml3d_stays_first(tmp_path):
    with pytest.raises(ValueError, match="no folder"):
        with_data_view(source_config({}, ("humanml3d", "babel")))
    with pytest.raises(ValueError, match="must name humanml3d"):
        with_data_view(source_config({"babel": tmp_path}, ("babel",)))


def test_each_extra_source_gets_its_view_at_the_data_frame_rate(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "text2motion.app.runtime.context.ensure_rate_view",
        lambda master, fps, method, views: views / f"{master.name}_{fps}",
    )
    masters = {"babel": tmp_path / "BABEL_120fps", "humman": tmp_path / "HuMMan_120fps"}

    resolved = with_data_view(source_config(masters, ("humanml3d", "babel", "humman")))
    unused = with_data_view(source_config(masters, ("humanml3d",)))

    assert resolved.paths.source_dirs == {
        "babel": Path("views") / "BABEL_120fps_20",
        "humman": Path("views") / "HuMMan_120fps_20",
    }
    assert unused.paths.source_dirs == {}
