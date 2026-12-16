from __future__ import annotations

import time

from text2motion.studio.contracts import ViewerHost


class PlaybackPacer:
    def __init__(self, host: ViewerHost, state) -> None:
        self.host = host
        self.state = state

    def frames_ahead_of_playhead(self, accepted_frames: int) -> int:
        buffers = self.state.stream_buffers
        played = buffers.trimmed_frames + self.host.scene.current_frame_id
        return accepted_frames - played

    def wait_for_playback(self, accepted_frames: int) -> None:
        while (
            not self.state.stream_buffers.cancel
            and self.frames_ahead_of_playhead(accepted_frames)
            > self.state.stream_lead_frames * self.state.upsample
        ):
            time.sleep(0.01)


class FrameRateCap:
    def __init__(self, clock=time.perf_counter, sleep=time.sleep) -> None:
        self.clock = clock
        self.sleep = sleep
        self.next_frame_at: float | None = None

    def wait(self, max_fps: float) -> None:
        if max_fps <= 0:
            raise ValueError(f"display.max_fps must be > 0, got {max_fps}")
        now = self.clock()
        if self.next_frame_at is not None and self.next_frame_at > now:
            self.sleep(self.next_frame_at - now)
            now = self.next_frame_at
        self.next_frame_at = now + 1.0 / max_fps


def studio_is_busy(state, run_animations: bool, io) -> bool:
    moving = io.mouse_delta[0] != 0 or io.mouse_delta[1] != 0
    working = state.generating or state.stream_buffers.fitting or state.loading_model
    return run_animations or working or moving or any(io.mouse_down) or io.want_text_input


def render_rate(display, busy: bool) -> float:
    return display.max_fps if busy else display.idle_fps
