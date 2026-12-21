import csv
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).parent
OUT = Path("runs/outputs/A46")
ARMS = ("original","text","velocity")


def read(path):
    with path.open() as file:
        return list(csv.DictReader(file))


def samples(label):
    rows = read(OUT/(label+".csv"))
    ids = {r["clip"] for r in read(ROOT.parent/"A45/validation.csv")}
    walk,stand = [{r["clip"]:r for r in rows if int(r["walk"])==i} for i in (1,0)]
    assert len(rows)==64 and len(ids)==32 and walk.keys()==stand.keys()==ids
    return walk,stand


def summarize(model,arm):
    label = model+"-"+arm
    walk,stand = samples(label)
    rows = list(walk.values())+list(stand.values())
    go = {key for key,r in walk.items() if float(r["forward"])>.50}
    halt = {key for key,r in stand.items() if float(r["speed"])<.30}
    moving = {key for key,r in walk.items() if int(r["move"])}
    assert len(moving)==16
    metrics = json.loads((OUT/(model+"-"+arm.split("-")[0]+".json")).read_text()) if arm in ARMS else {}
    return dict(model=model,arm=arm,fid=metrics.get("fid"),ce=metrics.get("ce"),walk=len(go),stand=len(halt),
                paired=len(go&halt),start=len(go-moving),stop=len(halt&moving),continued=len(go&moving),
                still=len(halt-moving),jerk=mean(float(r["jerk"]) for r in rows),
                skate=mean(float(r["skate"]) for r in rows),
                **{f"block{i}":sum(float(r[f"v{i}"])>.5 for r in walk.values()) for i in range(5)})


def contrasts(model):
    label=model+"-velocity"
    full=samples(label)
    swap=samples(label+"-swap")
    neutral=samples(label+"-neutral")
    for j,caption in enumerate(("walk","stand")):
        high,low=(full[j],swap[j]) if j==0 else (swap[j],full[j])
        for key in high:
            a,b,c = [float(g[key]["forward"]) for g in (low,neutral[j],high)]
            yield dict(model=model,caption=caption,clip=key,zero=a,neutral=b,one=c,delta=c-a,
                       increasing=int(c>b>a),trigger=int(c>.50 and float(low[key]["speed"])<.30))


def write(name,rows):
    with (ROOT/name).open("w",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    report,changes=[],[]
    for model in ("mamba","transformer"):
        report.extend(summarize(model,arm) for arm in (*ARMS,"velocity-neutral"))
        changes.extend(contrasts(model))
    write("summary.csv",report)
    write("response.csv",changes)


if __name__=="__main__":
    main()
