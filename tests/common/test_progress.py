import io

from text2motion.common.progress import progress


class TerminalStream(io.StringIO):
    def isatty(self) -> bool:
        return True


def test_a_log_file_gets_few_rows_for_many_items():
    stream = io.StringIO()
    items = list(progress(range(5000), "joints->263", stream=stream))
    rows = stream.getvalue().replace("\r", "\n").splitlines()
    assert items == list(range(5000))
    assert len([row for row in rows if row.strip()]) <= 3


def test_a_log_file_gets_plain_ascii():
    stream = io.StringIO()
    list(progress(range(10), "encode", stream=stream))
    assert stream.getvalue().isascii()
    assert "encode" in stream.getvalue()


def test_a_terminal_keeps_the_live_bar():
    stream = TerminalStream()
    list(progress(range(3), "encode", total=3, stream=stream))
    assert "3/3" in stream.getvalue()
