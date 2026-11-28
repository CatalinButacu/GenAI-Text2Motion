from text2motion.app.requests.data import TrainTokenizerRequest
from text2motion.app.stages.train_tokenizer import scored_split, training_window
from text2motion.motion.contracts import Split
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


def test_the_final_score_uses_test_unless_validation_is_asked_for(tmp_path):
    assert scored_split(request(tmp_path), None) is Split.TEST
    assert scored_split(request(tmp_path, final_split=Split.VALIDATION), None) is Split.VALIDATION
    assert scored_split(request(tmp_path), Split.VALIDATION) is Split.VALIDATION
