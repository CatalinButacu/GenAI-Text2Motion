import numpy as np
import pytest
import torch
from scripts.evaluation.action_accuracy import ActionAccuracy
from scripts.evaluation.freeze_action_score import score_action, verify_budget


def test_action_probe_scores_matching_caption_clusters_only():
    probe = ActionAccuracy(
        ("0", "1"),
        {"weight": torch.eye(2), "bias": torch.zeros(2)},
        np.asarray,
    )
    tokens = [[["walk/VERB"]], [["kick/VERB", "walk/VERB"]], [["KICK/VERB"]]]
    reference = np.array([[2, 0], [0, 0], [0, 2]])
    generated = np.array([[2, 0], [1, 0], [2, 0]])
    scores = score_action(probe, reference, generated, tokens, {"walk": "0", "kick": "1"})
    assert scores["clips"] == 2
    assert scores["real_motion"]["balanced_accuracy"] == 1.0
    assert scores["generated_motion"]["balanced_accuracy"] == 0.5


def test_optimizer_budget_rejects_short_phases(tmp_path):
    path = tmp_path / "phase.pt"
    state = {"epoch": 4, "scheduler": {"last_epoch": 50}, "total_steps": 50}
    torch.save(state, path)
    assert verify_budget([path] * 4, 5)["optimizer_steps_per_arm"] == 100
    state["scheduler"]["last_epoch"] = 49
    torch.save(state, path)
    with pytest.raises(RuntimeError, match="49 optimizer steps"):
        verify_budget([path] * 4, 5)
