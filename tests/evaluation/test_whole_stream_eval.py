import json
import math
from argparse import Namespace
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scripts.evaluation import whole_stream_data as data
from scripts.evaluation import whole_stream_eval as cli
from scripts.evaluation import whole_stream_run as run
from scripts.evaluation.long_stream import chosen_policies
from scripts.evaluation.long_stream_timeline import text_schedule

from text2motion.generation.contracts import Backbone, GeneratorConfig, SamplingConfig
from text2motion.generation.model.generator import MotionTokenGenerator
from text2motion.generation.model.sampling import seeded_sampling_uniforms
from text2motion.generation.model.streaming.decoding import sample_step

SMALL = GeneratorConfig(
    d_model=32,
    n_layers=2,
    d_text=16,
    num_codebooks=2,
    codebook_size=8,
    max_seq_len=64,
    dropout=0.0,
    d_state=8,
    d_conv=4,
    expand=2,
    dt_rank=4,
    n_heads=4,
    per_step_text=True,
)


def test_buckets_label_the_default_edges_and_reject_bad_edges():
    labels = [bucket.label for bucket in data.buckets()]
    assert labels == ["0-10s", "10-30s", "30-60s", "60s+"]
    assert data.buckets()[-1].holds(500.0)
    for edges in ((5.0, 10.0), (0.0, 10.0, 10.0), ()):
        with pytest.raises(ValueError, match="bucket edges"):
            data.buckets(edges)


def test_window_edges_must_be_whole_windows():
    data.check_window_edges(data.BUCKET_EDGES, 100)
    with pytest.raises(ValueError, match="not a multiple"):
        data.check_window_edges(data.BUCKET_EDGES, 120)


def test_windows_fall_in_the_bucket_of_their_start_and_drop_the_partial_tail():
    starts = data.window_buckets(1250, 100, data.buckets())
    assert starts == {
        "0-10s": [0, 100],
        "10-30s": [200, 300, 400, 500],
        "30-60s": [600, 700, 800, 900, 1000, 1100],
        "60s+": [],
    }
    with pytest.raises(ValueError, match="window_frames"):
        data.window_buckets(1250, 0, data.buckets())
    clips = [np.arange(1300.0)[:, None], np.arange(500.0)[:, None]]
    windows = data.bucket_windows(clips, 100, data.buckets())
    assert [len(windows[b.label]) for b in data.buckets()] == [4, 7, 6, 1]
    assert windows["60s+"][0][0, 0] == 1200.0


def test_tokens_take_the_latest_started_label_as_runs():
    timeline = ((0, 20, "a"), (10, 40, "b"), (60, 80, "c"))
    assert data.token_runs(timeline, 40, 2, 80) == (("a", 5), ("b", 25), ("c", 10))
    assert data.token_runs(((4, 8, "only"),), 6, 2, 12) == (("only", 6),)
    odd = ((0, 400, "a"), (400, 501, "c"))
    assert data.token_runs(odd, 250, 2, 501) == (("a", 200), ("c", 50))


def write_view(tmp_path: Path, lengths: dict[str, int], labels: dict) -> tuple[Path, Path]:
    view = tmp_path / "view"
    (view / "new_joint_vecs").mkdir(parents=True)
    for name, frames in lengths.items():
        np.save(view / "new_joint_vecs" / f"{name}.npy", np.zeros((frames, 263), np.float32))
    (view / "val_strict.txt").write_text("\n".join(lengths), encoding="utf-8")
    path = tmp_path / "labels.json"
    path.write_text(json.dumps(labels), encoding="utf-8")
    return view, path


def test_load_recordings_keeps_long_unmirrored_labeled_recordings(tmp_path: Path):
    labels = {"W000001": [[0.0, 20.0, "walk"], [20.0, 40.0, "run"]], "W000002": [[0, 1, "x"]]}
    view, path = write_view(tmp_path, {"W000001": 800, "W000002": 200, "MW000001": 800}, labels)
    (found,) = data.load_recordings(view, path, "val", 30.0)
    assert found.name == "W000001" and found.seconds == 40.0
    assert found.timeline == ((0, 400, "walk"), (400, 800, "run"))


def test_load_recordings_input_checks(tmp_path: Path):
    view, path = write_view(tmp_path, {"W000001": 800}, {})
    with pytest.raises(KeyError, match="no labels"):
        data.load_recordings(view, path, "val", 30.0)
    with pytest.raises(ValueError, match="unknown split"):
        data.load_recordings(view, path, "train", 30.0)
    with pytest.raises(FileNotFoundError, match="split list"):
        data.load_recordings(view, path, "test", 30.0)
    with pytest.raises(FileNotFoundError, match="labels file"):
        data.load_recordings(view, tmp_path / "none.json", "val", 30.0)
    for bad in (0.0, -1.0, math.nan):
        with pytest.raises(ValueError, match="min_seconds"):
            data.load_recordings(view, path, "val", bad)
    with pytest.raises(ValueError, match="reaches"):
        data.load_recordings(view, path, "val", 60.0)
    np.save(view / "new_joint_vecs" / "W000001.npy", np.zeros((800, 10), np.float32))
    with pytest.raises(ValueError, match="features"):
        data.load_recordings(view, path, "val", 30.0)


def test_thin_buckets_raise():
    data.check_bucket_counts({"0-10s": 2})
    with pytest.raises(ValueError, match="fewer than 2"):
        data.check_bucket_counts({"0-10s": 4, "60s+": 1})


def test_selection_uses_buckets_from_10_s_and_breaks_ties_by_name():
    rows = [{"start_seconds": 0.0, "fid": 100.0}, {"start_seconds": 10.0, "fid": 2.0}]
    rows.append({"start_seconds": 30.0, "fid": 4.0})
    assert data.late_mean_fid(rows) == 3.0
    with pytest.raises(ValueError, match="no bucket"):
        data.late_mean_fid(rows[:1])
    chosen = data.select_checkpoint({"b_check010.pt": 3.0, "a_check005.pt": 3.0, "c.pt": 5.0})
    assert chosen == {"checkpoint": "a_check005.pt", "mean_fid_from_10s": 3.0}
    with pytest.raises(ValueError, match="at least one"):
        data.select_checkpoint({})
    with pytest.raises(ValueError, match="non-finite"):
        data.select_checkpoint({"a.pt": math.nan})


def test_full_context_needs_per_step_text_to_follow_labels():
    full, window, reset = chosen_policies(35, None)
    assert run.text_follow(full, True) == run.PER_TOKEN
    assert run.text_follow(window, False) == run.AT_REANCHORS == run.text_follow(reset, False)
    with pytest.raises(ValueError, match="cannot follow"):
        cli.check_policy_support((window, full), False)


def test_selection_policy_must_be_run():
    policies = chosen_policies(35, ["reset_19_keep_16", "window_35"])
    assert cli.check_selection(None, policies) == "window_35"
    with pytest.raises(ValueError, match="not among"):
        cli.check_selection("full_context", policies)


def test_the_matcher_data_must_run_at_20_fps():
    evaluator = SimpleNamespace(resources=SimpleNamespace(data_fps=30))
    with pytest.raises(ValueError, match="30 fps, need 20"):
        cli.build_setup(Namespace(), evaluator, 2)


def cli_args(tmp_path: Path, **changes) -> Namespace:
    checkpoint = tmp_path / "a_check005.pt"
    checkpoint.write_bytes(b"")
    values = {"samples": 4, "ckpt_list": [checkpoint], "split": "val", "view": tmp_path}
    values["out_path"] = tmp_path / "out.json"
    return Namespace(**{**values, **changes})


@pytest.mark.parametrize(
    ("change", "error", "message"),
    [
        ({"samples": 0}, ValueError, "samples"),
        ({"ckpt_list": [Path("missing.pt")]}, FileNotFoundError, "checkpoints not found"),
        ({"view": Path("no_view")}, FileNotFoundError, "view folder"),
    ],
)
def test_bad_arguments_raise(tmp_path: Path, change, error, message):
    cli.check_args(cli_args(tmp_path))
    with pytest.raises(error, match=message):
        cli.check_args(cli_args(tmp_path, **change))


def test_repeated_test_and_existing_outputs_raise(tmp_path: Path):
    args = cli_args(tmp_path)
    with pytest.raises(ValueError, match="repeats"):
        cli.check_args(cli_args(tmp_path, ckpt_list=args.ckpt_list * 2))
    other = tmp_path / "b_check010.pt"
    other.write_bytes(b"")
    with pytest.raises(ValueError, match="exactly one"):
        cli.check_args(cli_args(tmp_path, split="test", ckpt_list=[*args.ckpt_list, other]))
    args.out_path.write_text("{}", encoding="utf-8")
    with pytest.raises(FileExistsError, match="new output"):
        cli.check_args(args)


@pytest.mark.parametrize("backbone", [Backbone.MAMBA, Backbone.TRANSFORMER])
@pytest.mark.parametrize("cfg_scale", [1.0, 3.0])
def test_per_token_stream_equals_the_trained_forward_with_step_text(backbone, cfg_scale):
    torch.manual_seed(0)
    model = MotionTokenGenerator(replace(SMALL, backbone=backbone)).eval()
    with torch.no_grad():
        model.text_proj.get_parameter("bias").normal_(std=0.5)
    counts, batch = (3, 5, 4), 2
    conditions = [torch.randn(batch, 1, 16) for _ in counts]
    total, config = sum(counts), SamplingConfig(cfg_scale=cfg_scale)
    uniforms = seeded_sampling_uniforms([1, 2], total, 2, "cpu")
    with torch.no_grad():
        tokens = run.per_token_indices(
            model, text_schedule(conditions, counts), total, config, uniforms
        )
        step_text = torch.cat(
            [c.expand(-1, n, -1) for c, n in zip(conditions, counts, strict=True)], 1
        )
        logits = model(tokens, conditions[0], step_text)
        if cfg_scale != 1.0:
            empty = model(tokens, torch.zeros_like(conditions[0]), torch.zeros_like(step_text))
            logits = torch.cat([logits, empty], dim=0)
    for index in range(total):
        expected = sample_step(model, logits[:, index].clone(), config, uniforms, index)
        assert torch.equal(tokens[:, index], expected), index


def test_a_switch_changes_the_stream_only_after_it():
    torch.manual_seed(0)
    model = MotionTokenGenerator(SMALL).eval()
    with torch.no_grad():
        model.text_proj.get_parameter("bias").normal_(std=0.5)
    first, second = torch.randn(2, 1, 16), torch.randn(2, 1, 16) * 3
    uniforms = seeded_sampling_uniforms([1, 2], 12, 2, "cpu")
    with torch.no_grad():
        same = run.per_token_indices(model, lambda i: first, 12, SamplingConfig(), uniforms)
        switched = run.per_token_indices(
            model, text_schedule([first, second], (6, 6)), 12, SamplingConfig(), uniforms
        )
    assert torch.equal(same[:, :6], switched[:, :6])
    assert not torch.equal(same, switched)
