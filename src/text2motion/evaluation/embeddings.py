from concurrent.futures import ProcessPoolExecutor
from itertools import repeat

import numpy as np
import torch

from text2motion.motion.recovery import resample_features
from text2motion.motion.representation import FPS

RESAMPLE_WORKERS = 8
CHUNKS_PER_WORKER = 2
PARALLEL_MIN_CLIPS = 64


def resampled_for_matcher(features: list[np.ndarray], source_fps: int) -> list[np.ndarray]:
    if source_fps <= 0:
        raise ValueError(f"source_fps must be positive, got {source_fps}")
    if source_fps % FPS == 0 or len(features) < PARALLEL_MIN_CLIPS:
        return [resample_features(item, source_fps, FPS) for item in features]
    with ProcessPoolExecutor(RESAMPLE_WORKERS) as pool:
        resampled = pool.map(
            resample_features,
            features,
            repeat(source_fps),
            repeat(FPS),
            chunksize=-(-len(features) // (RESAMPLE_WORKERS * CHUNKS_PER_WORKER)),
        )
        return list(resampled)


@torch.no_grad()
def compute_guo_motion_embeddings(
    motion_embedder, motion_features, guo_motion_mean, guo_motion_std, device, batch_size=32
):
    out = []
    for start in range(0, len(motion_features), batch_size):
        group = motion_features[start : start + batch_size]
        max_t = max(f.shape[0] for f in group)
        padded = np.zeros((len(group), max_t, group[0].shape[-1]), np.float32)
        lengths = [f.shape[0] for f in group]
        for row, feat in enumerate(group):
            padded[row, : feat.shape[0]] = (feat - guo_motion_mean) / guo_motion_std
        emb = motion_embedder(
            torch.from_numpy(padded).to(device), torch.tensor(lengths, device=device)
        )
        out.append(emb.cpu().numpy())
    return np.concatenate(out)


@torch.no_grad()
def compute_guo_text_embeddings(text_embedder, text_inputs, device, batch_size=32):
    out = []
    for start in range(0, len(text_inputs), batch_size):
        group = text_inputs[start : start + batch_size]
        max_l = max(we.shape[0] for we, _ in group)
        we_pad = np.zeros((len(group), max_l, group[0][0].shape[-1]), np.float32)
        pe_pad = np.zeros((len(group), max_l, group[0][1].shape[-1]), np.float32)
        lengths = [we.shape[0] for we, _ in group]
        for row, (we, pe) in enumerate(group):
            we_pad[row, : we.shape[0]] = we
            pe_pad[row, : pe.shape[0]] = pe
        emb = text_embedder(
            torch.from_numpy(we_pad).to(device),
            torch.from_numpy(pe_pad).to(device),
            lengths=torch.tensor(lengths, device=device),
        )
        out.append(emb.cpu().numpy())
    return np.concatenate(out)
