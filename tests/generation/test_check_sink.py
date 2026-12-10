from contextlib import contextmanager
from types import MappingProxyType
from typing import cast

from text2motion.common.engine import CleanCrossEntropyProgress
from text2motion.generation.requests import GeneratorTrainingRequest
from text2motion.generation.training.epochs import evaluate_validation
from text2motion.generation.training.selection import SelectionState
from text2motion.generation.training.trainer import GeneratorTrainer
from text2motion.motion.contracts import RunOutputs

METRICS = MappingProxyType(
    {"clips": 4.0, "fid": 2.5, "r_top1": 0.2, "r_top3": 0.4, "mm_dist": 5.0, "diversity": 9.0}
)


class FakeTrainer:
    def __init__(self) -> None:
        self.ema_active = False

    @contextmanager
    def ema_weights(self):
        self.ema_active = True
        try:
            yield self
        finally:
            self.ema_active = False


def run_check(on_check) -> SelectionState:
    trainer = FakeTrainer()
    selection = SelectionState(
        best_fid=float("inf"),
        stale_evaluations=0,
        ce_progress=CleanCrossEntropyProgress(best=float("inf"), stale=0),
    )
    evaluate_validation(
        cast(GeneratorTrainer, trainer),
        GeneratorTrainingRequest(),
        lambda split: dict(METRICS),
        lambda epoch, fid: None,
        RunOutputs(on_check=on_check(trainer) if on_check else None),
        selection,
        epoch=9,
    )
    return selection


def test_every_validation_check_saves_a_snapshot_under_the_ema_weights():
    calls = []

    def sink(trainer):
        return lambda epoch, fid: calls.append((epoch, fid, trainer.ema_active))

    run_check(sink)
    assert calls == [(10, 2.5, True)]


def test_without_a_check_sink_selection_is_unchanged():
    assert run_check(None).best_fid == 2.5
