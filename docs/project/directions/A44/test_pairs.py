import csv
from pathlib import Path


def read(path):
    with Path(path).open() as file:
        return list(csv.DictReader(file))


def test_pairs():
    rows = read("runs/outputs/A44/measures.csv")
    ids = {r["clip"] for r in read("docs/project/directions/A42/starts.csv")}
    assert len(rows)==2072 and len(ids)==37
    keys = {(r["model"],r["arm"],r["block"],r["clip"],r["action"]):r for r in rows}
    assert len(keys)==len(rows)
    for model in ("mamba","transformer"):
        for clip in ids:
            for action in ("walk","stand"):
                for arm, start in (("free",0),("onset",1)):
                    for b in range(start,5):
                        a=keys[model,arm,str(b),clip,action]
                        r=keys[model,"refreshed",str(b),clip,action]
                        assert a["actual"]==r["actual"]
                        if b==start:
                            assert a["forward"]==r["forward"] and a["speed"]==r["speed"]
    summary = read(Path(__file__).with_name("summary.csv"))
    assert len(summary)==28
    for result in summary:
        group = [r for r in rows if all(r[k]==result[k] for k in ("model","arm","block"))]
        assert len(group)==74
        walk = {r["clip"] for r in group if r["action"]=="walk" and float(r["forward"])>.5}
        stand = {r["clip"] for r in group if r["action"]=="stand" and float(r["speed"])<.3}
        assert len(walk)==int(result["walk"]) and len(stand)==int(result["stand"])
        assert len(walk & stand)==int(result["both"])
        assert sum(r["action"]=="stand" and float(r["forward"])>.5 for r in group)==int(result["walk_under_stand"])
