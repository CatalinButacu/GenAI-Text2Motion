import json

import pytest

pytestmark = pytest.mark.slow


def test_a_finished_pass_is_not_repeated(tmp_path):
    from scripts.evaluation.locked_test_pass import parse_args

    (tmp_path / "results.json").write_text("{}")
    with pytest.raises(FileExistsError, match="already ran"):
        parse_args(["--lock", "lock.json", "--split", "test", "--out", str(tmp_path)])


def test_a_changed_file_breaks_the_lock(tmp_path):
    from scripts.evaluation.locked_test_pass import checked_lock

    weights = tmp_path / "weights.pt"
    weights.write_bytes(b"new")
    lock = tmp_path / "lock.json"
    lock.write_text(json.dumps({"sha256": {str(weights): "0" * 64}}))
    with pytest.raises(RuntimeError, match="differs from the lock"):
        checked_lock(lock)
