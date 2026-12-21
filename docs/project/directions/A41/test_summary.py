from summary import eligible, groups_for, summarize


def test_ranking_and_availability():
    rows = [dict(keep=4, seed=7, walk=action, candidate=c, chosen=int(c == 1), rank=-abs(c-1),
                 speed=.2 if c == 1 else .3, forward=.6 if c == 2 else .5, jerk=.25, skate=.1)
            for action in (0, 1) for c in range(4)]
    groups = groups_for(rows[::-1], 4)
    base = summarize(groups, "first")
    chosen = summarize(groups, "chosen")
    assert base["stand"] == base["walk"] == 0
    assert chosen["stand"] == 1 and chosen["walk"] == 0
    assert summarize(groups, "available")["both"] == 1
    assert not eligible(base, chosen, 40)
    good = dict(chosen, walk=1, both=1)
    assert eligible(base, good, 799)
    assert not eligible(base, good, 800)
    assert not eligible(base, dict(good, jerk=.3), 100)
    assert not eligible(base, dict(good, skate=.2), 100)
