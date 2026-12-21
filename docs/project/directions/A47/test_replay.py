import json
from collections import Counter

import numpy as np
from tabulate_results import OUT, ROOT, read, summarize


def test_fresh():
    fresh = read(ROOT/"fresh.csv")
    ids = {r["clip"] for r in fresh}
    view = ROOT.parents[3]/"data/views/HumanML3D_120fps_to_20fps_stride"
    assert ids<=set((view/"val.txt").read_text().splitlines())
    assert len(ids)==len(fresh)==32 and Counter(r["from_move"] for r in fresh)=={"0":16,"1":16}
    for path in ("A39/windows.csv","A42/starts.csv","A45/training.csv","A45/validation.csv"):
        assert not ids.intersection(r["clip"].removeprefix("M") for r in read(ROOT.parent/path))
    for r in fresh:
        k=int(r["boundary"])
        x=np.load(view/"new_joint_vecs"/(r["clip"]+".npy"))
        speed=np.linalg.norm(x[k-20:k,1:3],axis=1).mean()*20
        assert np.isclose(speed,float(r["before"]))
        assert speed>=.55 if int(r["from_move"]) else speed<=.24


def test_endpoints():
    values = [{0:dict(forward=0.,horizontal=h),.5:dict(forward=.2),1:dict(forward=f)}
              for h,f in ((.1,.8),(.3,.7),(.1,.5),(.1,.1))]
    row=summarize(values)
    assert (row["increasing"],row["both"],row["walking"],row["stopped"])==(3,1,2,3)


def test_paired():
    ids=[r["clip"] for r in read(ROOT/"fresh.csv")]
    seeds=json.loads((OUT/"replay-result.json").read_text())["seeds"]
    assert len(set(seeds))==32
    expected=dict(zip(ids,seeds,strict=True))
    for model in ("mamba","transformer"):
        rows=read(OUT/f"{model}.csv")
        assert all(int(r["seed"])==expected[r["clip"]] for r in rows)
        assert len({(r["clip"],r["caption"],float(r["target"])) for r in rows})==288
        assert {float(r["target"]) for r in rows}=={0,.5,1}
        assert all(np.isfinite([float(r["forward"]),float(r["horizontal"])]).all() for r in rows)
