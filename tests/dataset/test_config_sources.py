import pytest

from text2motion.dataset.contracts import MotionDataConfig


def test_default_source_is_humanml3d() -> None:
    assert MotionDataConfig().sources == ("humanml3d",)


def test_registered_source_names_are_accepted() -> None:
    assert MotionDataConfig(sources=("amass", "humanml3d")).sources == ("amass", "humanml3d")


def test_unknown_source_name_fails_loud() -> None:
    with pytest.raises(ValueError, match="babel-typo"):
        MotionDataConfig(sources=("babel-typo",))


def test_evaluation_scores_the_official_lists_unless_the_config_asks_for_strict() -> None:
    from text2motion.app.config.loading import from_mapping
    from text2motion.motion.contracts import EvalProtocol

    assert MotionDataConfig().eval_protocol is EvalProtocol.OFFICIAL
    strict = from_mapping(MotionDataConfig, {"eval_protocol": "strict"})
    assert strict.eval_protocol is EvalProtocol.STRICT
    with pytest.raises(ValueError):
        from_mapping(MotionDataConfig, {"eval_protocol": "loose"})
