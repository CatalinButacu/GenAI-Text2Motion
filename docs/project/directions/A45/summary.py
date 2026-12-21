import csv
import json
from pathlib import Path
from statistics import mean

from windows import ROOT, read

OUT = Path("runs/outputs/A45")
ARMS = ("original","real","mixed")


def summarize(model,arm):
    label = model+"-"+arm
    rows = read(OUT/(label+".csv"))
    walk,stand = [{r["clip"]:r for r in rows if int(r["walk"])==i} for i in (1,0)]
    assert len(rows)==64 and len(walk)==32 and walk.keys()==stand.keys()
    assert set(walk)=={r["clip"] for r in read(ROOT/"validation.csv")}
    go = {key for key,r in walk.items() if float(r["forward"])>.50}
    halt = {key for key,r in stand.items() if float(r["speed"])<.30}
    moving = {key for key,r in walk.items() if int(r["move"])}
    assert len(moving)==16
    fid = json.loads((OUT/(label+".json")).read_text())["fid"]
    return dict(model=model,arm=arm,fid=fid,walk=len(go),stand=len(halt),paired=len(go&halt),
                start=len(go-moving),stop=len(halt&moving),continued=len(go&moving),still=len(halt-moving),
                jerk=mean(float(r["jerk"]) for r in rows),skate=mean(float(r["skate"]) for r in rows),
                **{f"block{i}":sum(float(r[f"v{i}"])>.5 for r in walk.values()) for i in range(5)})


def eligible(mixed, controls):
    return all(mixed["paired"]>control["paired"]
               and all(mixed[k]>=control[k] for k in ("start","stop"))
               and all(mixed[k]<=control[k] for k in ("jerk","skate","fid")) for control in controls)


def main():
    report = []
    for model in ("mamba","transformer"):
        a,b,c = [summarize(model,arm) for arm in ARMS]
        print(model,"eligible",eligible(c,(a,b)))
        report.extend((a,b,c))
    with (ROOT/"summary.csv").open("w",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=list(report[0]))
        writer.writeheader()
        writer.writerows(report)


if __name__=="__main__":
    main()
