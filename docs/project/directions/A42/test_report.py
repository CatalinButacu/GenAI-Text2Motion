import csv
from pathlib import Path

from report import ROOT, summarize


def test_starts():
    with (ROOT/"starts.csv").open() as file:
        rows = list(csv.DictReader(file))
    val = Path("data/views/HumanML3D_120fps_to_20fps_stride/val.txt")
    ids = {r["clip"] for r in rows}
    assert ids <= set(val.read_text().splitlines())
    assert len(rows) == len(ids) == 37
    for row in rows:
        assert not row["clip"].startswith("M")
        assert float(row["before"]) <= .24
        assert float(row["onset"]) >= .55
        assert float(row["later"]) > .50


def test_pairs():
    groups = {("test", 16, "walk"): {1:(1., .6, .7), 2:(1., .5, .7)},
              ("test", 16, "stand"): {1:(1., .6, .7), 2:(1., .1, .2)}}
    row = summarize(groups, "test", 16)
    assert row["onset"] is None and row["both_windows"] is None
    assert row["stand"] == row["later"] == row["walk_under_stand"] == 1
    assert row["both_prompts"] == 0
