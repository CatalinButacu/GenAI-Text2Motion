import csv
from pathlib import Path

OUT = Path("runs/outputs")


def read_rows(epic):
    with (OUT / epic / "measures.csv").open() as file:
        return {(r["clip"], r["model"], r["supplied"], r["action"], r.get("mode","rebuild")):r
                for r in csv.DictReader(file) if r["model"] in ("mamba","transformer")}


def test_replay():
    old, new = read_rows("A42"), read_rows("A43")
    assert len(old) == 296 and len(new) == 592
    for key, row in old.items():
        for metric in ("onset","forward","speed"):
            assert abs(float(row[metric])-float(new[key][metric])) < 1e-5
        for mode in ("rebuild","continuous"):
            item = new[(*key[:4], mode)]
            assert (item["v0"] == "") == (item["supplied"] == "16")
            assert int(item["first_diff"]) == -1 or int(item["first_diff"]) >= 8


def test_summary():
    measures = read_rows("A43")
    with Path(__file__).with_name("summary.csv").open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 8
    for row in rows:
        group = [r for r in measures.values() if all(r[k]==row[k] for k in ("model","supplied","mode"))]
        assert len(group)==74
        walk = {r["clip"] for r in group if r["action"]=="walk" and float(r["forward"])>.50}
        stand = {r["clip"] for r in group if r["action"]=="stand" and float(r["speed"])<.30}
        assert len(walk)==int(row["walk_forward_gt_050"])
        assert len(stand)==int(row["stand_speed_lt_030"])
        assert len(walk & stand)==int(row["both_success"])
