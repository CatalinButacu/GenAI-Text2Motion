import json

import numpy as np
import q4_v2 as probe
import torch
from history import respond
from switch import OUT

from common import draw
from text2motion.evaluation.metrics import motion_quality_metrics

ARMS = ("first", "last", "repeat", "filler", "add", "reset")
STEPS = (0, 1, 2, 4, 8, 16, 32, 40)


def total_variation(logits):
    p = logits.float().softmax(-1)
    return (p[::2] - p[1::2]).abs().sum(-1).mean(-1) * 0.5


def sensitivity(model, texts, embedded):
    prefix = torch.stack(texts, 1).flatten(0, 1)
    h, state = probe.live.inject(model.backbone, None, prefix, prefix[:, :0])
    stream = embedded.roll(4, dims=1).repeat_interleave(2, 0)
    scores = []
    assert model.end_id == model.cfg.codebook_size
    for i in range(41):
        if i in STEPS:
            scores.append(total_variation(model.predict_token_logits(h)[..., :model.end_id]))
        if i < 40:
            h, state = model.backbone.step(stream[:, i], state)
    return torch.stack(scores, 1).cpu().numpy()


def reinforced(model, prefix, old, embedded, draws, arm):
    state = model.backbone.init_state(len(prefix), prefix.device)
    for token in embedded[:, -4:].unbind(1):
        _, state = model.backbone.step(token, state)
    h, state = probe.live.inject(model.backbone, state, prefix, None)
    result = []
    for i in range(40):
        if i in (10, 20, 30) and arm in ("repeat", "filler"):
            prompt = prefix if arm == "repeat" else old
            h, state = probe.live.inject(model.backbone, state, prompt, None)
        token = draw(model, h, draws, i)
        result.append(token)
        x = model.embed_motion_tokens(token)
        if arm == "add":
            x = x + prefix[:, 0]
        h, state = model.backbone.step(x, state)
    return torch.stack(result, 1)


def scores(pipe, resources, history, answer, cue):
    clips = probe.live.decoded_streams(pipe, resources, torch.cat([history[:, -8:], answer], 1))
    result = []
    start, stop = cue.window
    for clip in clips:
        joints = probe.live.recover_skeleton(clip)
        quality = motion_quality_metrics(joints[16:], 20)
        jerk = np.linalg.norm(np.diff(joints, n=3, axis=0), axis=-1).mean(1) * 100
        steps = np.linalg.norm(np.diff(joints[15:, 0][:, [0, 2]], axis=0), axis=1)
        result.append([cue.feature(joints[16 + start:16 + stop], 20), jerk[13:16].mean(),
                       quality["mean_jerk_cm_per_frame3"], quality["foot_skate_m_per_s"],
                       (steps > 0.25).sum()])
    return np.asarray(result)


def trial(pipe, resources, history, old, draws, cue):
    model = pipe.token_generator
    embedded = model.embed_motion_tokens(history)
    texts = [probe.prefixes(pipe, [caption] * len(history)) for caption in (cue.a, cue.b)]
    tv = sensitivity(model, texts, embedded)
    values, outputs = [], []
    for arm in ARMS:
        probe.guard()
        if arm in ("first", "last", "reset"):
            k = 0 if arm == "reset" else 4
            tokens = [respond(model, old, embedded, p, draws, k, arm) for p in texts]
        else:
            tokens = [reinforced(model, p, old, embedded, draws, arm) for p in texts]
        values.append(np.stack([scores(pipe, resources, history, t, cue) for t in tokens], 1))
        outputs.append(torch.stack(tokens, 1).cpu().numpy())
    array = np.stack(outputs)
    for i in (2, 3):
        np.testing.assert_array_equal(array[i, :, :, :10], array[1, :, :, :10])
    np.testing.assert_array_equal(array[4, :, :, :1], array[1, :, :, :1])
    assert np.isfinite(values).all() and np.isfinite(tv).all()
    return np.stack(values), array, tv


@torch.no_grad()
def main():
    assert not list(OUT.glob("conditioning-*.npz"))
    seeds = probe.live.stream_seeds(120032)[120000:]
    resources, pipes = probe.load()
    report = {}
    for name, pipe in pipes.items():
        model = pipe.token_generator
        rows = {cue.name: [] for cue in probe.DESIGNS}
        for i in range(0, 32, 8):
            batch = seeds[i:i + 8]
            draws = probe.live.seeded_sampling_uniforms(batch, 80, model.cfg.num_codebooks, "cuda")
            old = probe.prefixes(pipe, [probe.live.FILLER] * len(batch))
            history = probe.standalone(model, old, draws[:, :40])[0]
            for cue in probe.DESIGNS:
                values, tokens, tv = trial(pipe, resources, history, old, draws[:, 40:], cue)
                with (OUT / f"conditioning-{name}-{cue.name}-{i}.npz").open("xb") as file:
                    np.savez_compressed(file, seeds=batch, arms=ARMS, steps=STEPS, history=history.cpu().numpy(),
                                        values=values, tokens=tokens, sensitivity=tv)
                rows[cue.name].append(values)
                probe.log(name, cue.name, i + 8)
        for cue in probe.DESIGNS:
            values = np.concatenate(rows[cue.name], 1)
            report[name + "-" + cue.name] = probe.strict(values[..., 0], cue).sum(1).tolist()
    with (OUT / "conditioning-result.json").open("x") as file:
        json.dump(report, file, indent=2)
    probe.log("complete", report)


if __name__ == "__main__":
    main()
