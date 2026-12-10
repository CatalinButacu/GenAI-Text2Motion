import numpy as np
import pytest
import torch

from text2motion.motion.contracts import Split
from text2motion.motion.normalization import MotionScaler
from text2motion.motion.representation import DIM
from text2motion.motion.storage import FEATURES_DIR, SPLIT_FILES
from text2motion.tokenization.contracts import TokenizerReconstruction
from text2motion.tokenization.network.base import TokenizerNetwork
from text2motion.tokenization.reconstruction_metrics import (
    ReconstructionSetup,
    evaluate_tokenizer_reconstruction,
    select_reconstruction_evaluation_clip_ids,
)


############################################################
#       IdentityTokenizer
############################################################
class IdentityTokenizer(TokenizerNetwork):
    downsample = 4

    def forward(self, motion: torch.Tensor) -> TokenizerReconstruction:
        empty = motion.new_zeros(())
        return TokenizerReconstruction(motion, empty.long(), empty)


def dataset(root, clips: dict[str, int], listed: str):
    features_dir = root / FEATURES_DIR
    features_dir.mkdir()
    generator = np.random.default_rng(2026)
    for clip_id, frames in clips.items():
        features = generator.standard_normal((frames, DIM)).astype(np.float32) * 0.1
        np.save(features_dir / f"{clip_id}.npy", features)
    (root / SPLIT_FILES[Split.VALIDATION]).write_text(listed)
    return MotionScaler(mean=np.zeros(DIM, np.float32), std=np.ones(DIM, np.float32))


def test_a_perfect_reconstruction_scores_zero_and_skips_short_clips(tmp_path):
    scaler = dataset(
        tmp_path, {"000001": 40, "000002": 50, "000003": 6}, "000001\nM000001\n000002\n000003\n"
    )
    scored: list[int] = []

    def count_clips(reference, reconstructed):
        scored.append(len(reference))
        return 0.5

    metrics = evaluate_tokenizer_reconstruction(
        IdentityTokenizer(),
        ReconstructionSetup(
            root=tmp_path,
            scaler=scaler,
            max_frames=30,
            split=Split.VALIDATION,
            reconstruction_fid_scorer=count_clips,
        ),
    )
    assert metrics["clips"] == 2
    assert metrics["mpjpe_mm"] == pytest.approx(0.0, abs=1e-6)
    assert metrics["feature_l2"] == pytest.approx(0.0, abs=1e-6)
    assert metrics["recon_fid"] == 0.5
    assert scored == [2]


def test_a_listed_clip_without_a_feature_file_raises(tmp_path):
    scaler = dataset(tmp_path, {"000001": 40}, "000001\n000009\n")
    with pytest.raises(FileNotFoundError, match="000009"):
        evaluate_tokenizer_reconstruction(
            IdentityTokenizer(),
            ReconstructionSetup(
                root=tmp_path, scaler=scaler, max_frames=30, split=Split.VALIDATION
            ),
        )


@pytest.mark.parametrize(
    ("clips", "listed", "settings"),
    [
        ({"000001": 6}, "000001\n", {}),
        ({}, "\n", {}),
        ({"000001": 40}, "000001\n", {"max_clips": 0}),
        ({"000001": 40}, "000001\n", {"max_frames": 4}),
    ],
    ids=["every_clip_too_short", "empty_list", "max_clips_zero", "max_frames_too_small"],
)
def test_an_evaluation_without_a_usable_clip_raises(tmp_path, clips, listed, settings):
    scaler = dataset(tmp_path, clips, listed)
    arguments = {"max_frames": 30, **settings}
    with pytest.raises(ValueError, match="usable frames"):
        evaluate_tokenizer_reconstruction(
            IdentityTokenizer(),
            ReconstructionSetup(root=tmp_path, scaler=scaler, split=Split.VALIDATION, **arguments),
        )


def test_a_clip_with_nan_features_raises_with_its_name(tmp_path):
    scaler = dataset(tmp_path, {"000001": 40, "000002": 40}, "000001\n000002\n")
    path = tmp_path / FEATURES_DIR / "000002.npy"
    features = np.load(path)
    features[3, 10] = np.nan
    np.save(path, features)
    with pytest.raises(ValueError, match="000002"):
        evaluate_tokenizer_reconstruction(
            IdentityTokenizer(),
            ReconstructionSetup(
                root=tmp_path, scaler=scaler, max_frames=30, split=Split.VALIDATION
            ),
        )


def test_the_strict_protocol_picks_the_strict_reconstruction_clips(tmp_path):
    from text2motion.motion.contracts import EvalProtocol

    (tmp_path / "val.txt").write_text("000001\n", encoding="utf-8")
    (tmp_path / "val_strict.txt").write_text("000002\n000003\n", encoding="utf-8")

    official = select_reconstruction_evaluation_clip_ids(tmp_path, Split.VALIDATION)
    strict = select_reconstruction_evaluation_clip_ids(
        tmp_path, Split.VALIDATION, protocol=EvalProtocol.STRICT
    )
    assert (official, strict) == (["000001"], ["000002", "000003"])
