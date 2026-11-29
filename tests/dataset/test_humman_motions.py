import numpy as np

from text2motion.dataset.sources.humman.motions import HUMMAN_FPS, caption_texts, master_clip


def test_the_whole_motion_caption_joins_the_segments_in_time_order_and_long_segments_keep_their_times():
    annotations = [
        {"start_frame": 60, "end_frame": 150, "all": "Then sit  down."},
        {"start_frame": 0, "end_frame": 30, "all": "Stand up."},
    ]

    captions = caption_texts(annotations)

    assert captions == [("Stand up. Then sit down.", 0.0, 0.0), ("Then sit down.", 2.0, 5.0)]


def test_a_clip_is_resampled_to_the_target_rate_flipped_and_dropped_when_short():
    times = np.arange(91) / HUMMAN_FPS
    joints = np.zeros((91, 22, 3), np.float32)
    joints[:, :, 0] = times[:, None]

    clip = master_clip(joints, 120)

    assert clip is not None
    assert clip.shape == (361, 22, 3)
    np.testing.assert_allclose(clip[:, 0, 0], -np.arange(361) / 120, atol=1e-5)
    assert master_clip(joints[:50], 120) is None
