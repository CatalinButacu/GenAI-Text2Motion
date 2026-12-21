import json
import os
from pathlib import Path

import torch
from diagnose import prefix
from train import CAPTIONS, guard, load, objective
from trial import OUT, encode, inputs
from windows import ROOT, read

from text2motion.generation.contracts import Backbone


@torch.inference_mode()
def main():
    (OUT/(os.environ["A37_TAG"]+".pid")).write_text(str(os.getpid()))
    torch.set_num_threads(2)
    app, entries, pipes = load()
    rows = [r for r in read(ROOT.parent/"A39/windows.csv") if r["split"]=="val"]
    assert len(rows)==32
    x = inputs(rows)
    net = pipes["mamba"].tokenizer.network
    tokens = torch.cat((encode(net,prefix(x,32)),encode(net,x)[:,16:24]),1)
    result = {}
    for entry in entries:
        base = pipes[entry.name]
        text = base.text_encoder(list(CAPTIONS))[[int(r["to_walk"]) for r in rows]]
        for arm in ("original","real","mixed"):
            guard()
            label=entry.name+"-"+arm
            pipe = base if arm=="original" else app.models.load_text_to_motion_generator(
                Backbone(entry.name),OUT/(label+".pt"),base.tokenizer,Path(entry.tokenizer_ckpt)
            ).eval()
            ce=objective(pipe.token_generator,tokens,text)[0]
            assert torch.isfinite(ce)
            result[label]=ce.item()
            print(label,ce.item(),flush=True)
            del pipe
    (OUT/"crossentropy-result.json").write_text(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
