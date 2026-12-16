import pytest

from text2motion.studio.live.playback_pacer import FrameRateCap


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def time(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def test_a_fast_render_loop_sleeps_the_rest_of_each_frame():
    clock = FakeClock()
    cap = FrameRateCap(clock.time, clock.sleep)

    for _ in range(4):
        clock.now += 0.004
        cap.wait(50.0)

    assert clock.sleeps == pytest.approx([0.016, 0.016, 0.016])


def test_a_slow_frame_does_not_sleep():
    clock = FakeClock()
    cap = FrameRateCap(clock.time, clock.sleep)

    cap.wait(50.0)
    clock.now += 0.05
    cap.wait(50.0)

    assert clock.sleeps == []


def test_a_rate_that_is_not_positive_fails_loud():
    with pytest.raises(ValueError, match="max_fps"):
        FrameRateCap().wait(0.0)


def test_the_studio_render_step_ends_with_the_frame_cap():
    import inspect

    from text2motion.studio.viewer import StreamingStudioViewer

    source = inspect.getsource(StreamingStudioViewer.on_render).strip().splitlines()

    assert source[-1].strip() == "self.frame_cap.wait(self.state.config.display.max_fps)"
