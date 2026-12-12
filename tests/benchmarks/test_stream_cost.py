from argparse import Namespace

import pytest
import torch
from scripts.benchmarks import stream_cost as cost
from scripts.benchmarks import stream_cost_measure as measure

from text2motion.app.config.schema import Float32Precision
from text2motion.generation.contracts import (
    NO_ANCHORS,
    Backbone,
    GeneratorConfig,
    PositionEncoding,
    SamplingConfig,
)
from text2motion.generation.model.generator import MotionTokenGenerator

LAYERS, WIDTH, PREFIX, POINTS = 2, 32, 2, (6, 12, 24)
PATH_KEYS = frozenset({"ckpt", "tokenizer_ckpt", "out"})
MAMBA, TRANSFORMER = Backbone.MAMBA, Backbone.TRANSFORMER


def tiny_model(backbone: Backbone) -> MotionTokenGenerator:
    torch.manual_seed(2026)
    cfg = GeneratorConfig(
        backbone=backbone,
        d_model=WIDTH,
        n_layers=LAYERS,
        d_text=16,
        num_codebooks=2,
        codebook_size=8,
        max_seq_len=16,
        dropout=0.0,
        d_state=4,
        d_conv=4,
        expand=2,
        dt_rank=4,
        n_heads=4,
        text_prefix_len=PREFIX,
        position=PositionEncoding.ROTARY,
    )
    return MotionTokenGenerator(cfg).eval()


def measured(backbones, window: int = 0, cfg_scale: float = 2.0, rounds: int = 2):
    request = measure.StreamRequest(SamplingConfig(cfg_scale=cfg_scale), POINTS, 2, rounds)
    with torch.no_grad():
        streams = [
            measure.TimedStream(
                tiny_model(b), torch.randn(1, PREFIX, 16), request, cost.twin_anchors(b, window)
            )
            for b in backbones
        ]
        return measure.measure_streams(streams, request)


def test_default_points_are_100_600_6000_tokens_at_10_tokens_per_second():
    rate = cost.stream_rate(20, 2)
    assert rate == 10
    assert cost.measurement_tokens(cost.DEFAULT_SECONDS, rate, 60) == (100, 600, 6000)


@pytest.mark.parametrize(("fps", "downsample"), [(0, 2), (20, 0), (-20, 2)])
def test_stream_rate_rejects_non_positive_values(fps, downsample):
    with pytest.raises(ValueError, match="must be positive"):
        cost.stream_rate(fps, downsample)


@pytest.mark.parametrize(
    ("seconds", "timed", "message"),
    [
        ((), 5, "at least one"),
        ((0.05, 1.0), 1, "whole token"),
        ((0.0, 1.0), 1, "whole token"),
        ((2.0, 1.0), 1, "increase strictly"),
        ((1.0, 1.0), 1, "increase strictly"),
        ((1.0, 2.0), 0, "fit between points"),
        ((1.0, 2.0), 11, "fit between points"),
        ((1.0, 1.5), 6, "fit between points"),
    ],
)
def test_measurement_points_reject_bad_values(seconds, timed, message):
    with pytest.raises(ValueError, match=message):
        cost.measurement_tokens(seconds, 10.0, timed)


def test_window_applies_to_the_transformer_only():
    assert cost.twin_anchors(TRANSFORMER, 0) is NO_ANCHORS
    assert cost.twin_anchors(MAMBA, 35) is NO_ANCHORS
    anchors = cost.twin_anchors(TRANSFORMER, 35)
    assert (anchors.every, anchors.context) == (1, 35)
    with pytest.raises(ValueError, match=">= 0"):
        cost.twin_anchors(TRANSFORMER, -1)


@pytest.mark.parametrize(
    ("backbones", "ckpts", "window", "message"),
    [
        ([MAMBA, TRANSFORMER], ["a"], 0, "one each"),
        ([MAMBA, MAMBA], ["a", "b"], 0, "each backbone once"),
        ([MAMBA], ["a"], 35, "no transformer"),
    ],
)
def test_twin_lists_are_checked(backbones, ckpts, window, message):
    with pytest.raises(ValueError, match=message):
        cost.check_twins(backbones, ckpts, window)


def test_precision_and_downsample_checks():
    cost.check_precision(Float32Precision.TF32)
    cost.check_downsample(2, 2)
    with pytest.raises(ValueError, match="tf32"):
        cost.check_precision(Float32Precision.HIGHEST)
    with pytest.raises(ValueError, match="downsample"):
        cost.check_downsample(2, 4)


def test_unknown_state_part_is_refused():
    with pytest.raises(TypeError, match="unknown decode state part"):
        measure.state_tensors([("not a tensor",)])


def namespace(tmp_path, **changes) -> Namespace:
    ckpt = tmp_path / "model.pt"
    ckpt.write_bytes(b"")
    values = {
        "backbone": [MAMBA, TRANSFORMER],
        "ckpt": [ckpt, ckpt],
        "window": 0,
        "cfg_scale": 6.0,
        "rounds": 3,
        "tokenizer_ckpt": ckpt,
        "out": tmp_path / "out.json",
    }
    return Namespace(**(values | changes))


def test_valid_arguments_pass(tmp_path):
    cost.check_args(namespace(tmp_path))
    cost.check_args(namespace(tmp_path, backbone=[MAMBA], ckpt=[tmp_path / "model.pt"]))


@pytest.mark.parametrize(
    ("changes", "error"),
    [
        ({"cfg_scale": 0.0}, ValueError),
        ({"rounds": 0}, ValueError),
        ({"window": -1}, ValueError),
        ({"ckpt": ["model.pt", "missing.pt"]}, FileNotFoundError),
        ({"tokenizer_ckpt": "missing.pt"}, FileNotFoundError),
        ({"out": "exists"}, FileExistsError),
    ],
)
def test_bad_arguments_are_refused(tmp_path, changes, error):
    def resolve(value):
        return [tmp_path / v for v in value] if isinstance(value, list) else tmp_path / value

    resolved = {key: resolve(v) if key in PATH_KEYS else v for key, v in changes.items()}
    (tmp_path / "exists").write_text("{}")
    with pytest.raises(error):
        cost.check_args(namespace(tmp_path, **resolved))


def test_mamba_state_is_the_same_size_at_every_point():
    (rows,) = measured([MAMBA])
    assert [row["tokens"] for row in rows] == list(POINTS)
    assert len({row["state"]["bytes"] for row in rows}) == 1
    assert rows[0]["state"]["bytes"] > 0
    assert all(row["context_tokens"] is None for row in rows)
    assert all(row["timed_tokens"] == 4 and len(row["round_medians_ms"]) == 2 for row in rows)
    assert all(row["max_allocated_bytes"] is None for row in rows)


@pytest.mark.parametrize("cfg_scale", [1.0, 2.0])
def test_transformer_kv_cache_grows_by_one_token_per_step(cfg_scale):
    (rows,) = measured([TRANSFORMER], cfg_scale=cfg_scale)
    per_token = 2 * LAYERS * (2 if cfg_scale != 1.0 else 1) * WIDTH
    assert [row["context_tokens"] for row in rows] == [PREFIX + p for p in POINTS]
    for row in rows:
        assert row["state"]["numbers"] == row["context_tokens"] * per_token
        assert row["bytes_per_context_token"] == per_token * 4


def test_interleaved_twins_reach_each_point_together():
    mamba, transformer = measured([MAMBA, TRANSFORMER], rounds=3)
    assert [r["tokens"] for r in mamba] == [r["tokens"] for r in transformer] == list(POINTS)
    assert [r["context_tokens"] for r in transformer] == [PREFIX + p for p in POINTS]
    assert all(len(r["round_medians_ms"]) == 3 for r in mamba + transformer)


def test_interleaved_order_alternates_twins_round_by_round(monkeypatch):
    calls = []
    original = measure.timed_span
    monkeypatch.setattr(measure, "timed_span", lambda s, n: calls.append(s.count) or original(s, n))
    measured([MAMBA, TRANSFORMER], rounds=2)
    assert calls[:4] == [2, 2, 4, 4]


def test_transformer_window_keeps_the_kv_cache_at_prefix_plus_n():
    mamba, transformer = measured([MAMBA, TRANSFORMER], window=3)
    assert [row["context_tokens"] for row in transformer] == [PREFIX + 3] * 3
    assert len({row["state"]["bytes"] for row in mamba}) == 1
