import json
import os
from pathlib import Path

import numpy as np
import torch
from adapt import alignment
from control import VelocityProjection, command
from diagnose import prefix
from probe import chunk
from scripts.evaluation.recall_probe import (
    decoded_streams,
    forward_velocity,
    recover_skeleton,
    seeded_sampling_uniforms,
    stream_seeds,
)
from train import CAPTIONS, gate, guard, load, objective, seed_everything, update, validation
from trial import encode, inputs, snapshot
from windows import ROOT, read, write

from text2motion.evaluation.metrics import motion_quality_metrics
from text2motion.motion.contracts import Split

OUT = Path("runs/outputs/A46")
ARMS = ("original","text","velocity")


def targets(rows):
    return [min(1.6,float(r["velocity"])) if int(r["to_walk"]) else 0. for r in rows]


@torch.no_grad()
def prepare(net,rows):
    x = inputs(rows)
    return torch.cat((encode(net,prefix(x,32)),encode(net,x)[:,16:24]),1)


@torch.no_grad()
def captions(pipe,rows):
    return pipe.text_encoder(list(CAPTIONS))[[int(r["to_walk"]) for r in rows]].clone()


def fit(model,tokens,text,arm):
    seed_everything(2026,deterministic=True)
    direction = model.text_proj.direction
    groups = [dict(params=[p for p in model.parameters() if p is not direction],lr=2e-6)]
    if arm=="velocity":
        groups.append(dict(params=[direction],lr=.003))
    opt = torch.optim.AdamW(groups)
    rng = np.random.default_rng(2026)
    for epoch in range(5):
        model.train()
        stats = [update(model,opt,tokens[idx],text[idx]) for idx in np.split(rng.permutation(128),8)]
        print(arm,epoch+1,float(np.mean(stats,axis=0)[0]),flush=True)
    model.eval()
    assert bool(direction.detach().norm()>0)==(arm=="velocity")


@torch.inference_mode()
def evaluate(pipe,scaler,rows,history,label,speeds=None):
    model = pipe.token_generator
    enc = pipe.text_encoder(list(CAPTIONS))
    if speeds is not None:
        enc = command(enc,speeds)
    seeds = stream_seeds(180032)[-32:]
    result = []
    for i in range(0,32,8):
        guard()
        h = history[i:i+8].repeat(2,1,1)
        u = seeded_sampling_uniforms(seeds[i:i+8],40,model.cfg.num_codebooks,h.device).repeat(2,1,1,1)
        new = chunk(model,h,enc.repeat_interleave(8,0),u)
        for j,clip in enumerate(decoded_streams(pipe,scaler,torch.cat((h,new),1))):
            row = rows[i+j%8]
            joints = recover_skeleton(clip)
            assert len(joints)==112 and np.isfinite(joints).all()
            tail = joints[48:]
            speed = np.linalg.norm(np.diff(tail[:,0][:,[0,2]],axis=0),axis=1).mean()*20
            jerk = np.linalg.norm(np.diff(joints,n=3,axis=0),axis=-1)[29:32].mean()*100
            skate = motion_quality_metrics(joints[32:],20)["foot_skate_m_per_s"]
            blocks = {f"v{b}":forward_velocity(joints[k:k+16],20) for b,k in enumerate(range(32,112,16))}
            result.append(dict(clip=row["clip"],move=row["from_move"],walk=int(j>=8),
                forward=forward_velocity(tail,20),speed=speed,jerk=jerk,skate=skate,**blocks))
    write(OUT/f"{label}.csv",result)


def main():
    (OUT/(os.environ["A37_TAG"]+".pid")).write_text(str(os.getpid()))
    assert not list(OUT.glob("*.pt"))
    torch.set_num_threads(2)
    app, entries, pipes = load()
    scaler = app.create_motion_repository().load_scaler()
    evaluator = app.create_humanml3d_generation_evaluator()
    train = read(ROOT/"training.csv")
    val = read(ROOT/"validation.csv")
    ce_rows = [r for r in read(ROOT.parent/"A39/windows.csv") if r["split"]=="val"]
    fid_ids = {s.removeprefix("M") for s in evaluator.resources.clip_ids(Split.VALIDATION)[:128]}
    assert not fid_ids.intersection(r["clip"] for r in val)
    net = pipes["mamba"].tokenizer.network
    history = encode(net,prefix(inputs(val),32))
    real = prepare(net,train)
    ce_tokens = prepare(net,ce_rows)
    assert real.shape==(128,24,8)
    for name,pipe in pipes.items():
        text = captions(pipe,train)
        model = pipe.token_generator
        model.text_proj = VelocityProjection(model.text_proj,text.size(-1),model.cfg.d_model)
        init = snapshot(model)
        tagged = command(text,targets(train))
        print(name,text.shape,tagged.shape,flush=True)
        with torch.no_grad():
            assert torch.equal(model.project_text_prefix(text),model.project_text_prefix(tagged))
        for arm,emb in (("text",text),("velocity",tagged)):
            print("overfit",name,arm,flush=True)
            gate(model,real,emb)
            model.load_state_dict(init)
            model.eval()
        del init
    scores = {}
    for entry in entries:
        name = entry.name
        pipe = pipes[name]
        model = pipe.token_generator
        init = snapshot(model)
        text = captions(pipe,train)
        ce_text = captions(pipe,ce_rows)
        for arm in ARMS:
            label = name+"-"+arm
            model.load_state_dict(init)
            model.eval()
            print("trial",label,flush=True)
            controlled = arm=="velocity"
            if arm!="original":
                fit(model,real,command(text,targets(train)) if controlled else text,arm)
            if controlled:
                alignment(model,real[:2],command(text[:2],[0.,1.]))
            with torch.no_grad():
                ce = objective(model,ce_tokens,ce_text)[0].item()
                if controlled:
                    neutral = command(ce_text,[.5]*len(ce_text))
                    assert torch.equal(model.project_text_prefix(ce_text),model.project_text_prefix(neutral))
            fid = validation(evaluator,pipe)
            if arm!="original":
                state = snapshot(model)
                torch.save(dict(state=state,backbone=name,arm=arm,epoch=5,base=str(entry.ckpt),fid=fid),
                           OUT/f"{label}.pt")
                del state
            scores[label]=dict(fid=fid,ce=ce,vector_norm=model.text_proj.direction.detach().norm().item())
            (OUT/f"{label}.json").write_text(json.dumps(scores[label]))
            evaluate(pipe,scaler,val,history,label,[0.,1.] if controlled else None)
            if controlled:
                evaluate(pipe,scaler,val,history,label+"-swap",[1.,0.])
                evaluate(pipe,scaler,val,history,label+"-neutral",None)
            print("finished",label,scores[label],flush=True)
        del init
    (OUT/"velocity-result.json").write_text(json.dumps(scores,indent=2))


if __name__=="__main__":
    main()
