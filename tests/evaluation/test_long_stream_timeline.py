import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scripts.evaluation import long_stream
from scripts.evaluation import long_stream_timeline as timeline
from scripts.qa.long_stream_probe import MemoryPolicy


def write_timeline(tmp_path: Path, data) -> Path:
    path = tmp_path / "timeline.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def entries(*seconds: float) -> tuple[timeline.TimelineEntry, ...]:
    return tuple(timeline.TimelineEntry(f"text {i}", value) for i, value in enumerate(seconds))


def test_load_timeline_reads_text_seconds_and_optional_tokens(tmp_path: Path):
    data = [
        {"text": " a person walks ", "seconds": 5, "tokens": ["walk/VERB"]},
        {"text": "a person jumps", "seconds": 2.5, "tokens": ["jump/VERB"]},
    ]
    first, second = timeline.load_timeline(write_timeline(tmp_path, data))
    assert first == timeline.TimelineEntry("a person walks", 5.0, ("walk/VERB",))
    assert second.seconds == 2.5


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ([], "at least two"),
        ({"text": "a", "seconds": 5}, "at least two"),
        ([{"text": "a", "seconds": 5}], "at least two"),
        ([{"seconds": 5}, {"text": "b", "seconds": 5}], "need keys"),
        ([{"text": "a", "seconds": 5, "speed": 1}, {"text": "b", "seconds": 5}], "need keys"),
        (["a", {"text": "b", "seconds": 5}], "need keys"),
        ([{"text": " ", "seconds": 5}, {"text": "b", "seconds": 5}], "non-empty"),
        ([{"text": 3, "seconds": 5}, {"text": "b", "seconds": 5}], "non-empty"),
        ([{"text": "a", "seconds": 0}, {"text": "b", "seconds": 5}], "positive"),
        ([{"text": "a", "seconds": -2}, {"text": "b", "seconds": 5}], "positive"),
        ([{"text": "a", "seconds": True}, {"text": "b", "seconds": 5}], "positive"),
        ([{"text": "a", "seconds": "5"}, {"text": "b", "seconds": 5}], "positive"),
        ([{"text": "a", "seconds": 5, "tokens": ["walk"]}, {"text": "b", "seconds": 5}], "POS"),
        ([{"text": "a", "seconds": 5, "tokens": ["a/DET"]}, {"text": "b", "seconds": 5}], "none"),
    ],
)
def test_load_timeline_refuses_malformed_files(tmp_path: Path, data, message: str):
    with pytest.raises(ValueError, match=message):
        timeline.load_timeline(write_timeline(tmp_path, data))


def test_load_timeline_refuses_a_missing_file(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        timeline.load_timeline(tmp_path / "missing.json")


def test_timeline_tokens_need_whole_tokens_inside_the_evaluator_range():
    assert timeline.timeline_tokens(entries(5.0, 2.5), 2) == (50, 25)
    with pytest.raises(ValueError, match="whole number"):
        timeline.timeline_tokens(entries(5.0, 2.55), 2)
    with pytest.raises(ValueError, match="40..196"):
        timeline.timeline_tokens(entries(5.0, 1.0), 2)


def test_switch_tokens_land_on_the_first_re_anchor_after_each_boundary():
    assert timeline.switch_tokens((50, 50, 50), 1) == (50, 100)
    assert timeline.switch_tokens((50, 50, 50), 19) == (57, 114)
    with pytest.raises(ValueError, match="ends before"):
        timeline.switch_tokens((50, 40), 45)
    with pytest.raises(ValueError, match="re-anchors"):
        timeline.switch_tokens((50, 50), 0)


def test_check_timeline_tests_every_chosen_policy_before_generation():
    policies = (MemoryPolicy("window", 1, 35), MemoryPolicy("late", 45, 16))
    with pytest.raises(ValueError, match="ends before"):
        timeline.check_timeline(entries(5.0, 4.0), 2, policies)


def test_timeline_mode_drops_full_context_and_refuses_it_by_name():
    names = [policy.name for policy in long_stream.chosen_policies(35, None, True)]
    assert names == ["window_35", "reset_19_keep_16"]
    assert len(long_stream.chosen_policies(35, None)) == 3
    with pytest.raises(ValueError, match="unknown policies"):
        long_stream.chosen_policies(35, ["full_context"], True)


def test_a1_timeline_allows_full_context_at_exact_boundaries():
    policies = long_stream.chosen_policies(35, ["full_context"], True, per_step_text=True)
    assert [policy.name for policy in policies] == ["full_context"]
    timeline.check_timeline(entries(5.0, 4.0), 2, policies)
    assert timeline.switch_tokens((50, 40), 0, per_token=True) == (50,)


def test_parse_args_loads_the_timeline_and_keeps_none_without_it(tmp_path: Path):
    path = write_timeline(tmp_path, [{"text": "a", "seconds": 5}, {"text": "b", "seconds": 5}])
    base = ["--config", "c.yaml", "--backbone", "mamba", "--ckpt", "g.pt"]
    base += ["--tokenizer_ckpt", "t.pt", "--out_path", str(tmp_path / "out.json")]
    assert long_stream.parse_args(base).timeline is None
    assert [e.text for e in long_stream.parse_args([*base, "--timeline", str(path)]).timeline] == [
        "a",
        "b",
    ]


def fake_pipeline(calls: list) -> SimpleNamespace:
    def stream(text, steps, **kwargs):
        calls.append(kwargs)
        for index in range(steps):
            condition = kwargs["anchors"].text_at(index) if index else text
            yield condition.long().expand(-1, 2)

    model = SimpleNamespace(cfg=SimpleNamespace(num_codebooks=2), stream_token_indices=stream)
    network = SimpleNamespace(
        decode=lambda indices: indices[:, :, :1].repeat_interleave(2, 1).expand(-1, -1, 263).float()
    )
    return SimpleNamespace(
        token_generator=model,
        tokenizer=SimpleNamespace(network=network),
        downsample=2,
        text_encoder=lambda texts: torch.tensor([[float(text[-1])] for text in texts]),
    )


def test_timeline_generate_switches_the_text_at_each_boundary_in_one_stream():
    calls: list = []
    args = SimpleNamespace(timeline=entries(2.0, 3.0), prompts=3, batch_size=2)
    resources = SimpleNamespace(device="cpu", denormalize=lambda clip: clip)
    policy = MemoryPolicy("window", 1, 35)
    sampling = long_stream.StudioSamplingConfig()
    features = timeline.timeline_generate(
        fake_pipeline(calls), resources, args, (20, 30), policy, sampling
    )
    assert len(features) == 3 and len(calls) == 2
    assert features[0].shape == (100, 263)
    np.testing.assert_array_equal(features[0][:40, 0], 0.0)
    np.testing.assert_array_equal(features[0][40:, 0], 1.0)
    assert calls[0]["anchors"].every == 1 and calls[0]["uniforms"].shape[1] == 50
    assert not torch.equal(calls[0]["uniforms"][0], calls[0]["uniforms"][1])


def test_window_contrast_finds_a_speed_spike_at_the_switch():
    profile = np.ones((4, 100))
    profile[:, 45:55] = 3.0
    result = timeline.window_contrast(profile, [50])
    assert result["per_switch"] == [pytest.approx(2.0)]
    assert result["ratio"] == pytest.approx(2.0)
    assert result["around_minus_inside"]["last_minus_first"] == pytest.approx(1.0)
    with pytest.raises(ValueError, match="inside the segments"):
        timeline.window_contrast(np.ones((2, 20)), [10])
    with pytest.raises(ValueError, match="no motion"):
        timeline.window_contrast(np.zeros((2, 100)), [50])


def test_text_scores_compare_each_entry_only_with_different_texts():
    text = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 0.0]])
    motion = np.array([[1.0, 0.0], [9.0, 0.0]])
    scores = timeline.text_scores(motion, text, ["a", "b", "a"], 0)
    assert scores["own_entry_top1"] == pytest.approx(0.5)
    assert timeline.text_scores(motion, text[:1], ["a"], 0)["own_entry_top1"] is None


def test_run_timeline_scores_each_entry_and_the_switch(monkeypatch):
    monkeypatch.setattr(
        timeline, "recover_skeleton", lambda clip: np.repeat(clip[:, :22, None], 3, 2)
    )
    monkeypatch.setattr(timeline, "fid", lambda real, generated, **kwargs: 0.0)
    calls: list = []
    resources = SimpleNamespace(
        device="cpu", denormalize=lambda clip: clip + np.arange(len(clip))[:, None] ** 3 / 1e4
    )
    evaluator = SimpleNamespace(
        resources=resources, compute_motion_embeddings=lambda clips: np.zeros((len(clips), 4))
    )
    args = SimpleNamespace(timeline=entries(2.0, 3.0), prompts=2, batch_size=2)
    policy = MemoryPolicy("reset", 15, 16)
    sampling = long_stream.StudioSamplingConfig()
    report = timeline.run_timeline(
        policy, args, fake_pipeline(calls), evaluator, sampling, lambda f: None
    )
    assert [row["seconds_from"] for row in report["entries"]] == [0.0, 2.0]
    assert report["boundary_tokens"] == [20] and report["switch_tokens"] == [30]
    assert report["transitions"]["switch_seconds"] == [3.0]
    assert report["text_scores"] == timeline.TEXT_SKIP_NOTE
    assert "text_distance" not in report["entries"][0]
