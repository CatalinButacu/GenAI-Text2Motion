import threading
from types import SimpleNamespace
from typing import cast

import numpy as np

from text2motion.studio.avatar import SmplxAvatarController
from text2motion.studio.avatar_body import SmplxBodyModels
from text2motion.studio.contracts import ViewerHost
from text2motion.studio.gui.prompt import PromptPanel
from text2motion.studio.live.controller import StudioGenerationController
from text2motion.studio.session.buffers import StudioStreamBuffers
from text2motion.studio.session.fit_state import SmplxFitState
from text2motion.studio.session.live_stats import LiveStatsHistory


def test_a_fit_that_finishes_after_a_new_take_writes_nothing(monkeypatch):
    buffers = StudioStreamBuffers()
    buffers.take = 1
    fit = SmplxFitState()
    state = SimpleNamespace(
        stream_buffers=buffers, smplx_fit=fit, gender="neutral", device="cpu", generating=True
    )
    avatar = SmplxAvatarController(cast(ViewerHost, SimpleNamespace(playback_fps=20.0)), state)
    entered, release = threading.Event(), threading.Event()

    def slow_solve(model, joints, device):
        entered.set()
        release.wait(5)
        return SimpleNamespace(
            global_orient=joints[:, 0], body_pose=joints[:, 1], transl=joints[:, 2], faces=None
        )

    monkeypatch.setattr("text2motion.studio.avatar.solve_smplx_pose_from_joints", slow_solve)
    avatar.body = cast(
        SmplxBodyModels,
        SimpleNamespace(
            body_model=lambda frames, gender: "model",
            upsample_fit=lambda res, factor, gender, anchor: res,
            shaped_vertices=lambda model, res, frames: "verts",
        ),
    )
    joints = np.zeros((4, 22, 3), np.float32)
    new_anchor = (np.ones(3), np.ones(63), np.ones(3))
    worker = threading.Thread(target=avatar.fit_single_chunk, args=(joints, 4, 1, 1))
    worker.start()
    assert entered.wait(5)
    with buffers.lock:
        buffers.take = 2
        buffers.fit_take = 2
        buffers.fit_anchor = new_anchor
    release.set()
    worker.join(5)

    assert buffers.pending_body_chunks == []
    assert fit.orient == []
    assert buffers.fit_anchor is new_anchor


def test_a_stream_error_runs_the_same_cleanup_as_a_finish():
    def failing_generate(*args, **kwargs):
        raise RuntimeError("service died")
        yield

    toggled = []
    buffers = StudioStreamBuffers()
    buffers.fit_progress = 0.5
    state = SimpleNamespace(
        stream_buffers=buffers,
        live_stats=LiveStatsHistory(),
        smplx_fit=SmplxFitState(),
        client=SimpleNamespace(generate=failing_generate),
        generating=True,
        status="",
    )
    host = SimpleNamespace(run_animations=False, toggle_animation=toggled.append)
    controller = StudioGenerationController(
        cast(ViewerHost, host), state, cast(SmplxAvatarController, SimpleNamespace())
    )
    params = {"steps": 8, "downsample": 4, "upsample": 1, "fit_body": False}
    params |= {"temperature": 1.0, "top_p": 0.9, "cfg_scale": 6.0}

    controller.stream_generation("walk", params)

    assert not state.generating
    assert toggled == [True]
    assert buffers.fit_progress is None
    assert "service died" in state.status


def test_live_mode_shows_stop_while_a_stream_runs(monkeypatch):
    pressed = []
    monkeypatch.setattr(
        "text2motion.studio.gui.prompt.imgui",
        SimpleNamespace(button=lambda label, width: pressed.append(label) or label == "Stop"),
    )
    stops = []
    panel = SimpleNamespace(
        state=SimpleNamespace(
            generating=True,
            live=SimpleNamespace(enabled=True),
            stream_buffers=SimpleNamespace(frames_emitted=48),
        ),
        generation=SimpleNamespace(stop=lambda: stops.append(True), submit_prompt=lambda: None),
    )

    PromptPanel.generate_button(panel, 100.0, False)  # type: ignore[arg-type]

    assert pressed == ["Stop"]
    assert stops == [True]
