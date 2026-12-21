from results import eligible, summarize


def test_paired():
    rows = [dict(context=8, seed=i, walk=j, forward=.6 if i < 10 else .5,
                 speed=.2 if i >= 4 else .3, jerk=.25, skate=.12)
            for i in range(32) for j in (0, 1)]
    row = summarize(rows, "mamba", "adapted", 8)
    assert (row["both"], row["walk"], row["stand"]) == (6, 10, 28)
    base = dict(row, both=0, walk=0)
    fid = dict(before=8., after=7.)
    assert eligible(base, row, fid)
    assert not eligible(base, row, dict(fid, after=8.))
    for key in ("jerk", "skate"):
        assert not eligible(base, dict(row, **{key: .5}), fid)
    assert not eligible(base, dict(row, stand=27), fid)
