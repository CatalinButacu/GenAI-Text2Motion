import numpy as np
import pytest

from text2motion.dataset.long.builders import GluedTimeline, LabeledRecording, RealTimeline
from text2motion.dataset.long.contracts import MotionPiece, SegmentKind
from text2motion.dataset.long.gluers import BlendBridge, HardCut, RestBridge, interpolate, rest_pose
from text2motion.dataset.long.matching import NearestStart, RandomNext
from text2motion.dataset.long.registry import GLUERS, MATCHERS, WEIGHTINGS, make
from text2motion.dataset.long.seams import jerk_profile, real_window_scores, seam_scores
from text2motion.dataset.long.weights import RealTransitions, SoftSeams, UniformWeighting
from text2motion.motion.representation import DIM, SLICES


def same_joints(joints: np.ndarray) -> np.ndarray:
    return joints


def clip(value: float, frames: int = 30) -> np.ndarray:
    return np.full((frames, DIM), value, dtype=np.float32)


def pieces() -> tuple[MotionPiece, ...]:
    return tuple(MotionPiece(clip(float(i)), f"caption {i}", f"c{i}") for i in range(3))


def test_interpolate_leaves_out_both_ends():
    bridge = interpolate(np.zeros(DIM), np.ones(DIM), 3)
    assert bridge.shape == (3, DIM)
    np.testing.assert_allclose(bridge[:, 0], [0.25, 0.5, 0.75])


def test_the_cut_adds_nothing_and_the_blend_adds_its_frames():
    assert HardCut().bridge(clip(0), clip(1)).shape == (0, DIM)
    assert BlendBridge(frames=4).bridge(clip(0), clip(1)).shape == (4, DIM)


def test_the_rest_pose_is_still_with_feet_down_and_the_bridge_passes_through_it():
    rest = rest_pose(np.stack([clip(2.0)[0], clip(4.0)[0]]))
    assert (rest[0:3] == 0).all() and (rest[SLICES["vel"]] == 0).all()
    assert (rest[SLICES["foot"]] == 1).all() and rest[SLICES["ric"]][0] == 3.0
    bridge = RestBridge(rest=rest, move_frames=2, hold_frames=3).bridge(clip(0), clip(1))
    assert bridge.shape == (7, DIM)
    np.testing.assert_array_equal(bridge[2:5], np.repeat(rest[None], 3, axis=0))


def test_nearest_matching_picks_the_closest_start_pose():
    starts = np.stack([clip(9.0)[0], clip(1.1)[0], clip(5.0)[0]])
    matcher = NearestStart(starts=starts, candidates=1)
    assert matcher.next_index(clip(1.0), np.random.default_rng(0)) == 1


def test_a_glued_timeline_reaches_its_length_and_marks_every_seam():
    builder = GluedTimeline(pieces(), BlendBridge(frames=5), RandomNext(count=3), target_frames=100)
    sequence = builder.build(np.random.default_rng(2026))
    assert sequence.features.shape == (100, DIM)
    kinds = [s.kind for s in sequence.segments]
    assert kinds[0] is SegmentKind.CLIP and SegmentKind.SEAM in kinds
    assert all(s.end - s.start == 5 for s in sequence.segments if s.kind is SegmentKind.SEAM)
    assert sequence.strategy == "glued:blend:random"


def test_a_real_timeline_marks_a_transition_at_each_label_boundary():
    recording = LabeledRecording(
        clip(0.0, 60), ((0, 20, "walk"), (20, 40, "sit"), (40, 60, "stand"))
    )
    sequence = RealTimeline((recording,), transition_frames=6).build(np.random.default_rng(0))
    assert sequence.seam_frames() == (20, 40)


def test_weightings_lower_seams_and_raise_real_transitions():
    glued = GluedTimeline(pieces(), BlendBridge(frames=4), RandomNext(count=3), 80).build(
        np.random.default_rng(1)
    )
    soft = SoftSeams(weight=0.2, margin=0).weights(glued)
    assert soft.min() == pytest.approx(0.2) and soft.max() == 1.0
    real = RealTimeline((LabeledRecording(clip(0.0, 40), ((0, 20, "a"), (20, 40, "b"))),), 4).build(
        np.random.default_rng(0)
    )
    assert RealTransitions(weight=2.0, margin=0).weights(real)[20] == 2.0
    assert (UniformWeighting().weights(real) == 1).all()


def test_the_registry_builds_by_name_and_fails_loud_on_an_unknown_name():
    assert make(GLUERS, "blend", frames=3).frames == 3
    assert make(MATCHERS, "random", count=2).name == "random"
    assert make(WEIGHTINGS, "uniform").name == "uniform"
    with pytest.raises(KeyError, match="unknown strategy"):
        make(GLUERS, "teleport")


def test_a_sudden_jump_scores_more_jerk_than_smooth_motion():
    smooth = np.zeros((40, 22, 3))
    smooth[:, :, 0] = np.linspace(0, 2, 40)[:, None]
    jump = smooth.copy()
    jump[20:, :, 0] += 0.5
    calm = seam_scores(smooth, [20], 5, same_joints)[0]
    hard = seam_scores(jump, [20], 5, same_joints)[0]
    assert hard["peak_jerk"] > 100 * max(calm["peak_jerk"], 1e-9)
    assert jerk_profile(smooth).shape == (37,)
    reference = real_window_scores([smooth, smooth[:5]], 5, same_joints, np.random.default_rng(0))
    assert len(reference) == 1
