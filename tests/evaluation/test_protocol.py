import zlib
from types import MappingProxyType, SimpleNamespace
from typing import cast

import numpy as np
import pytest

from text2motion.evaluation.contracts import (
    EvaluationSample,
    GenerationEvaluationProtocol,
    GenerationEvaluationSet,
)
from text2motion.evaluation.evaluator import HumanMl3dGenerationEvaluator
from text2motion.evaluation.metrics import replication_summary
from text2motion.evaluation.nn_matcher import GuoEvaluationResources
from text2motion.evaluation.samples import chosen_caption_index, deterministic_generation_seed
from text2motion.generation.pipeline import TextToMotionGenerator
from text2motion.motion.contracts import EvalProtocol
from text2motion.motion.storage import FEATURES_DIR

CLIPS = 40
DROPPED = MappingProxyType(
    {"missing_files": 0, "not_finite": 0, "out_of_length": 0, "no_caption": 0}
)


def write_clip(root, clip_id: str, frames: int, lines: list[str]) -> None:
    np.save(root / FEATURES_DIR / f"{clip_id}.npy", np.zeros((frames, 263), np.float32))
    (root / "texts" / f"{clip_id}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_the_sample_set_follows_the_guo_dataset(tmp_path):
    (tmp_path / FEATURES_DIR).mkdir()
    (tmp_path / "texts").mkdir()
    write_clip(
        tmp_path, "A", 120, ["whole#a/DET#0.0#0.0", "part#b/DET#1.0#4.0", "tiny#c/DET#0.5#1.0"]
    )
    write_clip(tmp_path, "B", 250, ["long#d/DET#0.0#0.0"])
    write_clip(tmp_path, "C", 100, ["only part#e/DET#0.5#3.0"])
    resources = SimpleNamespace(
        clip_ids=lambda split: ["A", "B", "C"],
        annotation_dir=tmp_path / "texts",
        motion_dataset_dir=tmp_path,
        tokenizer_downsample_factor=4,
        data_fps=20,
    )
    evaluator = HumanMl3dGenerationEvaluator(cast(GuoEvaluationResources, resources))

    samples, dropped = evaluator.evaluation_samples("test", None)

    assert [sample.sample_id for sample in samples] == ["A", "A#0", "C#0"]
    assert [sample.reference.shape[0] for sample in samples] == [120, 60, 48]
    assert [sample.captions for sample in samples] == [["whole"], ["part"], ["only part"]]
    assert dropped["out_of_length"] == 2


def test_the_caption_of_a_sample_is_drawn_again_in_each_run():
    sample = EvaluationSample("A", np.zeros((40, 263)), 10, ["x", "y", "z"], [["x"], ["y"], ["z"]])

    assert len({chosen_caption_index(sample, run) for run in range(20)}) > 1
    assert chosen_caption_index(sample, 3) == chosen_caption_index(sample, 3)


def test_run_zero_keeps_the_old_seed_and_each_run_gets_a_new_seed():
    old_seed = zlib.crc32(b"000021")

    assert deterministic_generation_seed("000021") == old_seed
    assert len({deterministic_generation_seed("000021", run) for run in range(20)}) == 20


def test_the_interval_is_the_guo_half_width_over_runs():
    mean, half_width = replication_summary([1.0, 2.0, 3.0])

    assert mean == pytest.approx(2.0)
    assert half_width == pytest.approx(1.96 * np.std([1.0, 2.0, 3.0]) / np.sqrt(3))


def stubbed_evaluator(monkeypatch, ids_of_run) -> tuple[HumanMl3dGenerationEvaluator, list[int]]:
    evaluator = HumanMl3dGenerationEvaluator(
        cast(GuoEvaluationResources, SimpleNamespace(data_fps=20))
    )
    monkeypatch.setattr("text2motion.evaluation.evaluator.set_quality", lambda split, fps: {})
    reference = [np.random.default_rng(index).normal(size=(1, 8)) for index in range(CLIPS)]
    calls: list[int] = []

    def generate(generator, split, max_clips, sampling, batch_size=1, run=0, clip_list=None):
        calls.append(run)
        rng = np.random.default_rng(100 + run)
        return GenerationEvaluationSet(
            sample_ids=ids_of_run(run),
            reference=reference,
            generated=[rng.normal(size=(1, 8)) for _ in range(CLIPS)],
            token_lists=[[["word"]] for _ in range(CLIPS)],
            captions=[f"caption {index}" for index in range(CLIPS)],
            requested=CLIPS,
            dropped=dict(DROPPED),
        )

    def caption_embeddings(split):
        return np.zeros((CLIPS, 8)), [np.array([index]) for index in range(CLIPS)]

    monkeypatch.setattr(evaluator, "generate_evaluation_set", generate)
    monkeypatch.setattr(evaluator, "compute_motion_embeddings", np.concatenate)
    monkeypatch.setattr(evaluator, "caption_embeddings", caption_embeddings)
    return evaluator, calls


def test_each_generation_run_samples_all_clips_again(monkeypatch):
    evaluator, calls = stubbed_evaluator(monkeypatch, lambda run: [f"c{i}" for i in range(CLIPS)])
    protocol = GenerationEvaluationProtocol(reps=3, bootstrap=0, mm_clips=0)

    report = evaluator.run_generation_evaluation_protocol(
        cast(TextToMotionGenerator, None), protocol
    )

    assert calls == [0, 1, 2]
    assert report.runs == 3
    assert report.fid_ci95 > 0


def test_a_run_with_a_different_sample_set_stops_the_evaluation(monkeypatch):
    evaluator, _ = stubbed_evaluator(monkeypatch, lambda run: [f"c{i}-{run}" for i in range(CLIPS)])
    protocol = GenerationEvaluationProtocol(reps=2, bootstrap=0, mm_clips=0)

    with pytest.raises(RuntimeError, match="different sample set"):
        evaluator.run_generation_evaluation_protocol(cast(TextToMotionGenerator, None), protocol)


def test_the_test_split_keeps_the_mirrored_clips_like_the_official_loader(tmp_path):
    (tmp_path / "test.txt").write_text("000001\nM000001\n000002\n", encoding="utf-8")
    (tmp_path / "val.txt").write_text("000003\nM000003\n", encoding="utf-8")
    resources = SimpleNamespace(motion_dataset_dir=tmp_path, eval_protocol=EvalProtocol.OFFICIAL)

    test_ids = GuoEvaluationResources.clip_ids(cast(GuoEvaluationResources, resources), "test")
    val_ids = GuoEvaluationResources.clip_ids(cast(GuoEvaluationResources, resources), "val")

    assert test_ids == ["000001", "M000001", "000002"]
    assert val_ids == ["000003"]


def test_the_strict_protocol_scores_the_strict_lists_with_the_same_population_rule(tmp_path):
    (tmp_path / "test.txt").write_text("000001\n", encoding="utf-8")
    (tmp_path / "val.txt").write_text("000003\n", encoding="utf-8")
    (tmp_path / "test_strict.txt").write_text("000007\nM000007\n", encoding="utf-8")
    (tmp_path / "val_strict.txt").write_text("000008\nM000008\n", encoding="utf-8")
    resources = cast(
        GuoEvaluationResources,
        SimpleNamespace(motion_dataset_dir=tmp_path, eval_protocol=EvalProtocol.STRICT),
    )

    assert GuoEvaluationResources.clip_ids(resources, "test") == ["000007", "M000007"]
    assert GuoEvaluationResources.clip_ids(resources, "val") == ["000008"]


def test_strict_scoring_without_the_strict_list_fails_loud(tmp_path):
    (tmp_path / "val.txt").write_text("000003\n", encoding="utf-8")
    resources = cast(
        GuoEvaluationResources,
        SimpleNamespace(motion_dataset_dir=tmp_path, eval_protocol=EvalProtocol.STRICT),
    )

    with pytest.raises(FileNotFoundError, match="val_strict.txt"):
        GuoEvaluationResources.clip_ids(resources, "val")


def test_at_60_fps_the_sample_window_and_caption_times_scale_with_the_frame_rate(tmp_path):
    (tmp_path / FEATURES_DIR).mkdir()
    (tmp_path / "texts").mkdir()
    write_clip(
        tmp_path, "A", 360, ["whole#a/DET#0.0#0.0", "part#b/DET#1.0#4.0", "tiny#c/DET#0.5#1.0"]
    )
    write_clip(tmp_path, "B", 750, ["long#d/DET#0.0#0.0"])
    write_clip(tmp_path, "C", 300, ["only part#e/DET#0.5#3.0"])
    resources = SimpleNamespace(
        clip_ids=lambda split: ["A", "B", "C"],
        annotation_dir=tmp_path / "texts",
        motion_dataset_dir=tmp_path,
        tokenizer_downsample_factor=4,
        data_fps=60,
    )
    evaluator = HumanMl3dGenerationEvaluator(cast(GuoEvaluationResources, resources))

    samples, dropped = evaluator.evaluation_samples("test", None)

    assert [sample.sample_id for sample in samples] == ["A", "A#0", "C#0"]
    assert [sample.reference.shape[0] for sample in samples] == [360, 180, 148]
    assert dropped["out_of_length"] == 2


def test_60_fps_features_are_resampled_to_20_fps_before_the_motion_encoder(monkeypatch):
    calls = []
    monkeypatch.setattr(
        "text2motion.evaluation.evaluator.resample_features",
        lambda item, source, target: calls.append((item.shape[0], source, target)) or item,
    )
    monkeypatch.setattr(
        "text2motion.evaluation.evaluator.compute_guo_motion_embeddings",
        lambda embedder, feats, mean, std, device: np.zeros((len(feats), 512)),
    )
    resources = SimpleNamespace(
        motion_embedder=None, guo_motion_mean=0, guo_motion_std=1, device="cpu", data_fps=60
    )
    evaluator = HumanMl3dGenerationEvaluator(cast(GuoEvaluationResources, resources))

    evaluator.compute_motion_embeddings([np.zeros((300, 263)), np.zeros((150, 263))])

    assert calls == [(300, 60, 20), (150, 60, 20)]


def test_a_clip_list_keeps_only_the_listed_clips_and_stops_on_an_unknown_id(tmp_path):
    resources = SimpleNamespace(
        clip_ids=lambda split: ["A", "B", "C"],
        tokenizer_downsample_factor=4,
        data_fps=20,
        annotation_dir=tmp_path,
        motion_dataset_dir=tmp_path,
    )
    evaluator = HumanMl3dGenerationEvaluator(cast(GuoEvaluationResources, resources))

    _, every = evaluator.evaluation_samples("test", None)
    _, listed = evaluator.evaluation_samples("test", None, ("C", "A"))

    assert every["missing_files"] == 3
    assert listed["missing_files"] == 2
    with pytest.raises(ValueError, match="1 listed clips are not in the test split"):
        evaluator.evaluation_samples("test", None, ("A", "Z"))
