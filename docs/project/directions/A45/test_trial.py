from collections import Counter

import numpy as np
from summary import OUT, eligible
from windows import ROOT, VIEW, crop, read


def test_splits():
    train = read(ROOT/"training.csv")
    val = read(ROOT/"validation.csv")
    assert len({r["clip"] for r in train+val})==160
    assert Counter((r["from_move"],r["to_walk"]) for r in train)=={(a,b):32 for a in "01" for b in "01"}
    assert Counter(r["from_move"] for r in val)=={"0":16,"1":16}
    prior={r["clip"] for name in ("A39/windows.csv","A42/starts.csv") for r in read(ROOT.parent/name)}
    assert not prior.intersection(r["clip"] for r in val)
    for group,split in ((train,"train_legal"),(val,"val")):
        ids=set((VIEW/(split+".txt")).read_text().splitlines())
        for row in group:
            assert row["clip"] in ids
            x=crop(row)
            assert x.shape==(64,263) and np.isfinite(x).all()
            assert np.isclose(float(row["before"]),np.linalg.norm(x[12:32,1:3],axis=1).mean()*20)
            if group is train:
                speed=np.linalg.norm(x[32:48,1:3],axis=1).mean()*20
                assert speed>=.6 if int(row["to_walk"]) else speed<=.12


def test_eligibility():
    for model in ("mamba","transformer"):
        rows=read(OUT/(model+"-audit.csv"))
        assert [r["clip"] for r in rows]==[r["clip"] for r in read(ROOT/"training.csv")]
        expected={r["clip"] for r in rows if float(r["pose"])<=.15 and float(r["velocity"])<=.35}
        used={r["clip"] for r in rows if int(r["used"])}
        assert used<=expected and len(used)==len(expected)//4 and used


def test_gates():
    base=dict(paired=2,start=3,stop=4,jerk=.2,skate=.1,fid=9.)
    winner=dict(base,paired=3)
    assert eligible(winner,[base,base])
    assert not eligible(winner,[base,winner])
    for key in ("jerk","skate","fid"):
        assert not eligible(dict(winner,**{key:10}),[base,base])
    for key in ("start","stop"):
        assert not eligible(dict(winner,**{key:1}),[base,base])
