import json
import os
from pathlib import Path

import numpy as np
import torch
from control import VelocityProjection, command
from diagnose import prefix
from fresh import ROOT
from probe import chunk
from scripts.evaluation.recall_probe import (
    decoded_streams,
    forward_velocity,
    recover_skeleton,
    seeded_sampling_uniforms,
    stream_seeds,
)
from train import CAPTIONS, guard, load
from trial import encode, inputs
from windows import read, write

from text2motion.motion.contracts import Split

OUT = Path("runs/outputs/A47")
PROMPTS = ("a person","a person moves",CAPTIONS[1])
SPEEDS = (0.,.5,1.)


def restore(pipe, entry):
    name = entry.name
    saved = torch.load(OUT.with_name("A46")/f"{name}-velocity.pt",map_location="cpu",weights_only=True)
    assert (saved["backbone"],saved["arm"],saved["epoch"],saved["base"])==(name,"velocity",5,str(entry.ckpt))
    text = pipe.text_encoder(list(PROMPTS))
    model = pipe.token_generator
    model.text_proj = VelocityProjection(model.text_proj,text.size(-1),model.cfg.d_model)
    model.load_state_dict(saved["state"],strict=True)
    model.eval()
    assert model.text_proj.direction.norm()>0
    assert torch.equal(model.project_text_prefix(text),model.project_text_prefix(command(text,[.5]*3)))
    return text


def run(pipe, scaler, rows, history, seeds, name, text):
    model = pipe.token_generator
    for i in range(0,32,8):
        h = history[i:i+8]
        u = seeded_sampling_uniforms(seeds[i:i+8],40,model.cfg.num_codebooks,h.device)
        for j,caption in enumerate(PROMPTS):
            guard()
            for speed in SPEEDS:
                enc = command(text[j:j+1],[speed]).repeat_interleave(8,0)
                new = chunk(model,h,enc,u)
                clips = decoded_streams(pipe,scaler,torch.cat((h,new),1))
                for k,clip in enumerate(clips):
                    joints = recover_skeleton(clip)[48:]
                    assert len(joints)==64 and np.isfinite(joints).all()
                    horizontal = np.linalg.norm(np.diff(joints[:,0][:,[0,2]],axis=0),axis=1).mean()*20
                    yield dict(model=name,clip=rows[i+k]["clip"],move=rows[i+k]["from_move"],seed=seeds[i+k],
                               caption=caption,target=speed,forward=forward_velocity(joints,20),horizontal=float(horizontal))
        print(name,i+8,flush=True)


@torch.inference_mode()
def main():
    (OUT/(os.environ["A37_TAG"]+".pid")).write_text(str(os.getpid()))
    torch.set_num_threads(2)
    app, entries, pipes = load()
    scaler = app.create_motion_repository().load_scaler()
    rows = read(ROOT/"fresh.csv")
    ids = {r["clip"] for r in rows}
    assert len(rows)==len(ids)==32
    evaluator = app.create_humanml3d_generation_evaluator()
    excluded = {i.removeprefix("M") for i in evaluator.resources.clip_ids(Split.VALIDATION)[:128]}
    assert not ids.intersection(excluded)
    del evaluator
    history = encode(pipes["mamba"].tokenizer.network,prefix(inputs(rows),32))
    assert history.shape==(32,16,8)
    seeds = stream_seeds(190032)[-32:]
    for entry in entries:
        pipe = pipes[entry.name]
        text = restore(pipe,entry)
        records = list(run(pipe,scaler,rows,history,seeds,entry.name,text))
        assert len(records)==288
        write(OUT/f"{entry.name}.csv",records)
    (OUT/"replay-result.json").write_text(json.dumps(dict(rows=576,seeds=seeds)))


if __name__=="__main__":
    main()
