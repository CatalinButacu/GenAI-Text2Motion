from types import SimpleNamespace
from typing import Any, cast

from text2motion.app.stages import train_generator_setup
from text2motion.generation.requests import GeneratorTrainingRequest
from text2motion.motion.contracts import Split


def test_validation_samples_with_the_requested_guidance_and_top_p(monkeypatch):
    seen = {}

    class FakeEvaluator:
        def evaluate_checkpoint_selection_metrics(
            self, pipeline, split, max_clips, sampling, batch_size
        ):
            seen["sampling"] = sampling
            return {"fid": 0.0}

    app = SimpleNamespace(create_humanml3d_generation_evaluator=lambda vocab_dir: FakeEvaluator())
    monkeypatch.setattr(train_generator_setup, "TextToMotionGenerator", lambda *parts: "pipeline")
    setup = SimpleNamespace(module=None, text_encoder=None, tokenizer=None)
    request = GeneratorTrainingRequest(temperature=1.0, top_p=1.0, cfg_scale=6.0)

    evaluate = train_generator_setup.make_evaluate(
        cast(Any, app), cast(Any, SimpleNamespace(vocab_dir=None)), cast(Any, setup), request
    )
    evaluate(Split.VALIDATION)

    assert (seen["sampling"].temperature, seen["sampling"].top_p, seen["sampling"].cfg_scale) == (
        1.0,
        1.0,
        6.0,
    )


def test_old_recipes_keep_the_former_validation_top_p():
    assert GeneratorTrainingRequest().top_p == 0.9
