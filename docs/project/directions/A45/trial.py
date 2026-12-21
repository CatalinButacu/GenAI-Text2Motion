import json
import os
from pathlib import Path

import numpy as np
import torch
from diagnose import prefix
from probe import chunk
from scripts.evaluation.recall_probe import (
    decoded_streams,
    forward_velocity,
    recover_skeleton,
    seeded_sampling_uniforms,
    stream_seeds,
)
from train import CAPTIONS, gate, guard, load, seed_everything, update, validation
from windows import ROOT, VIEW, crop, read, write

from text2motion.app.runtime.checkpoint import GeneratorBundle, load_generator_checkpoint
from text2motion.evaluation.metrics import motion_quality_metrics
from text2motion.motion.contracts import Split

OUT = Path("runs/outputs/A45")
ARMS = ("original","real","mixed")


def inputs(rows):
    x = np.stack([crop(r) for r in rows])
    return torch.tensor((x-np.load(VIEW/"Mean.npy"))/np.load(VIEW/"Std.npy"),device="cuda",dtype=torch.float32)


@torch.no_grad()
def encode(net,x):
    return torch.cat([net.encode(b).long() for b in x.split(16)])


def error(a,b):
    joint = (a[-1,4:67]-b[-1,4:67]).reshape(21,3)
    pose = np.linalg.norm(joint,axis=1).mean()
    velocity = np.linalg.norm((a[-4:,1:3]-b[-4:,1:3]).mean(0))*20
    return float(pose),float(velocity)


@torch.no_grad()
def proposals(pipe, scaler, rows, x, real, name):
    model = pipe.token_generator
    base = encode(pipe.tokenizer.network,prefix(x,24))
    cond = pipe.text_encoder(list(CAPTIONS))[[int(r["from_move"]) for r in rows]]
    draws = seeded_sampling_uniforms(stream_seeds(170128)[-128:],4,model.cfg.num_codebooks,x.device)
    generated = []
    audit = []
    for i in range(0,128,16):
        guard()
        sl = slice(i,i+16)
        new = chunk(model,base[sl],cond[sl],draws[sl])
        alt = torch.cat((base[sl],new),1)
        generated.append(alt)
        clips = decoded_streams(pipe,scaler,alt)
        for j,c in enumerate(clips):
            row = rows[i+j]
            pose, velocity = error(c,crop(row)[:32])
            assert np.isfinite([pose,velocity]).all()
            ok = pose <= .15 and velocity <= .35
            audit.append(dict(clip=row["clip"],pose=pose,velocity=velocity,eligible=int(ok),used=0))
    allowed = [i for i,r in enumerate(audit) if r["eligible"]]
    if len(allowed)<4:
        raise RuntimeError(f"{name} has only {len(allowed)} compatible histories")
    selected = np.random.default_rng(2026).choice(allowed,len(allowed)//4,replace=False)
    mixed = real.clone()
    mixed[selected,:16] = torch.cat(generated)[selected]
    for i in selected:
        audit[i]["used"]=1
    assert torch.equal(mixed[:,16:],real[:,16:])
    assert (mixed!=real).flatten(1).any(1).sum().item()==len(selected)
    write(OUT/f"{name}-audit.csv",audit)
    print("compatible",name,len(allowed),"used",len(selected),flush=True)
    return mixed


def snapshot(model):
    return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}


def fit(model,tokens,text,name):
    seed_everything(2026,deterministic=True)
    opt = torch.optim.AdamW(model.parameters(),lr=2e-6)
    rng = np.random.default_rng(2026)
    for epoch in range(5):
        model.train()
        stats = [update(model,opt,tokens[idx],text[idx]) for idx in np.split(rng.permutation(128),8)]
        print(name,epoch+1,float(np.mean(stats,axis=0)[0]),flush=True)
    model.eval()


def save(entry,pipe,fid,label):
    _,_,base = load_generator_checkpoint(entry.ckpt)
    assert base is not None
    path = OUT/f"{label}.pt"
    assert not path.exists()
    GeneratorBundle.capture(pipe.token_generator,pipe.text_encoder,backbone=entry.name,
        tokenizer_ckpt=entry.tokenizer_ckpt,resolved_generator_config=base.resolved_generator_config,
        epoch=5,validation_fid=fid).save(path)


@torch.inference_mode()
def evaluate(pipe,scaler,rows,history,label):
    model = pipe.token_generator
    enc = pipe.text_encoder(list(CAPTIONS))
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
    fid_ids = {s.removeprefix("M") for s in evaluator.resources.clip_ids(Split.VALIDATION)[:128]}
    assert not fid_ids.intersection(r["clip"] for r in val)
    net = pipes["mamba"].tokenizer.network
    x = inputs(train)
    history = encode(net,prefix(inputs(val),32))
    real = torch.cat((encode(net,prefix(x,32)),encode(net,x)[:,16:24]),1)
    assert real.shape==(128,24,8)
    variants = {}
    texts = {}
    for name,pipe in pipes.items():
        mixed = proposals(pipe,scaler,train,x,real,name)
        variants[name] = dict(real=real,mixed=mixed)
        with torch.no_grad():
            texts[name] = pipe.text_encoder(list(CAPTIONS))[[int(r["to_walk"]) for r in train]].clone()
    for name,pipe in pipes.items():
        model = pipe.token_generator
        init = snapshot(model)
        for arm,tokens in variants[name].items():
            print("overfit",name,arm,flush=True)
            gate(model,tokens,texts[name])
            model.load_state_dict(init)
            model.eval()
        del init
    scores = {}
    for entry in entries:
        name = entry.name
        pipe = pipes[name]
        model = pipe.token_generator
        init = snapshot(model)
        for arm in ARMS:
            label = name+"-"+arm
            model.load_state_dict(init)
            model.eval()
            print("trial",label,flush=True)
            if arm!="original":
                fit(model,variants[name][arm],texts[name],label)
            fid = validation(evaluator,pipe)
            if arm!="original":
                save(entry,pipe,fid,label)
            scores[label]=fid
            (OUT/f"{label}.json").write_text(json.dumps(dict(fid=fid)))
            evaluate(pipe,scaler,val,history,label)
            print("finished",label,fid,flush=True)
        del init
    (OUT/"trial-result.json").write_text(json.dumps(scores,indent=2))


if __name__=="__main__":
    main()
