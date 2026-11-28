from text2motion.app.requests.data import TrainTokenizerRequest
from text2motion.app.stages.train_tokenizer import training_window
from text2motion.tokenization.contracts import TokenizerKind


def request(tmp_path, **fields) -> TrainTokenizerRequest:
    return TrainTokenizerRequest(
        config=tmp_path / "unused.yaml", tokenizer=TokenizerKind.FINITE_SCALAR, **fields
    )


def test_the_default_window_lasts_the_same_time_at_every_frame_rate(tmp_path):
    assert training_window(request(tmp_path), 20) == 64
    assert training_window(request(tmp_path), 60) == 192


def test_an_explicit_window_is_kept(tmp_path):
    assert training_window(request(tmp_path, window=48), 60) == 48
