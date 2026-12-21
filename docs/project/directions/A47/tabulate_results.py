import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).parent
OUT = Path("runs/outputs/A47")


def read(path):
    with path.open() as file:
        return list(csv.DictReader(file))


def summarize(group):
    triples = [tuple(float(g[v]["forward"]) for v in (0.,.5,1.)) for g in group]
    delta = [c-a for a,b,c in triples]
    return dict(n=len(group),zero=mean(t[0] for t in triples),mid=mean(t[1] for t in triples),
                one=mean(t[2] for t in triples),gain=mean(delta),median_gain=median(delta),
                faster=sum(d>0 for d in delta),increasing=sum(a<b<c for a,b,c in triples),
                stopped=sum(float(g[0.]["horizontal"])<.30 for g in group),
                walking=sum(t[2]>.5 for t in triples),
                both=sum(float(g[0.]["horizontal"])<.30 and float(g[1.]["forward"])>.50 for g in group),
                mae=mean(abs(t[i]-v) for t in triples for i,v in enumerate((0.,.5,1.))))


def report(name):
    rows = read(OUT/f"{name}.csv")
    assert len(rows)==288
    groups = defaultdict(dict)
    for r in rows:
        key = r["caption"],r["clip"]
        assert r["model"]==name and float(r["target"]) not in groups[key]
        groups[key][float(r["target"])]=r
    ids = {r["clip"]:r["from_move"] for r in read(ROOT/"fresh.csv")}
    captions = sorted({c for c,k in groups})
    assert len(captions)==3 and len(ids)==32
    for caption in captions:
        for state in ("all","0","1"):
            selected = [groups[caption,k] for k,v in ids.items() if state in ("all",v)]
            assert len(selected)==(32 if state=="all" else 16)
            yield dict(model=name,caption=caption,state=state,**summarize(selected))


def main():
    rows = [r for m in ("mamba","transformer") for r in report(m)]
    with (ROOT/"summary.csv").open("w",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    main()
