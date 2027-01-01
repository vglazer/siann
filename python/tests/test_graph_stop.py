"""The CPU graph search's early termination, as calibration chooses it: distance-based termination, rank-based
termination (its depth and patience tuned) or both (named; "auto" tries each alone), kept with stop="auto" where they save at least STOP_GAIN of the distances
(STOP_GAIN where the search reads bytes, STOP_GAIN_FLOAT where it reads float rows; here the threshold is moved,
since small random data saves little) and wherever they reach the target when named, the width then a cap of
STOP_CAP times the calibrated one; the plan says what was decided; a kept rule still reaches the target, and an
index saved with it loads with it and finds the same neighbors. The inner product, whose scores are not distances,
is never offered distance-based termination, but may get rank-based termination. Files from siann 3.3 load with their
patience as the rank-based rule at depth 10, files from siann 4.x with their "abs" and "terminus" as "distance" and
"rank"."""
import siann
import siann._graph

import numpy as np
import pytest


def set_gain(monkeypatch, gain: float) -> None:
    """The share of distances a rule must save to be kept untuned, whatever the search reads."""
    monkeypatch.setattr(siann._graph, "STOP_GAIN", gain)
    monkeypatch.setattr(siann._graph, "STOP_GAIN_FLOAT", gain)


def data(seed: int):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((4000, 24), dtype=np.float32), rng.standard_normal((300, 24), dtype=np.float32)


def recall(found: np.ndarray, truth: np.ndarray) -> float:
    return float(np.mean([len(set(a) & set(t)) / truth.shape[1] for a, t in zip(found, truth, strict=True)]))


def graph_line(index: siann.Index) -> str:
    return next(line for line in str(index.plan).splitlines() if "graph index" in line)


def build(x, q, metric="l2", stop="auto"):
    return siann.Index(x, metric, recall=0.95, kind="graph", graph_builder="siann", graph_search="siann",
                       calibration_queries=q, stop=stop)


def check_kept_and_saved(index, q, tmp_path):
    g = index._ivf.graph
    truth = index.search(q, 10, path="cpu-exact").indices
    found = index.search(q, 10, path="cpu-graph").indices
    assert recall(found, truth) >= 0.95 - 0.03
    path = tmp_path / "i.siann"
    index.save(path)
    loaded = siann.Index.load(path)
    assert loaded._ivf.graph.distance_rule == g.distance_rule and loaded._ivf.graph.rank_rule == g.rank_rule
    assert loaded._stop_choice == index._stop_choice
    assert np.array_equal(loaded.search(q, 10, path="cpu-graph").indices, found)


@pytest.mark.parametrize("metric", ["l2", "l1", "linf", "cosine"])
def test_adaptive_beam_search_named_is_kept_and_saved(metric, monkeypatch, tmp_path):
    x, q = data(1)
    set_gain(monkeypatch, 1.0)              # the width alone: no rule saves everything
    plain_width = build(x, q, metric)._ivf.graph.ef
    index = build(x, q, metric, stop="distance")
    g = index._ivf.graph
    assert g.distance_rule is not None and g.distance_rule >= 1.0 and g.rank_rule is None
    assert g.ef == min(siann._graph.MAX_EF, max(plain_width, int(np.ceil(siann._graph.STOP_CAP * plain_width))))
    assert "distance-based termination: stopping a search once its next candidate is beyond" in graph_line(index)
    check_kept_and_saved(index, q, tmp_path)


@pytest.mark.parametrize("metric", ["l2", "cosine", "ip"])
def test_terminus_named_is_kept_and_saved(metric, tmp_path):
    x, q = data(4)
    index = build(x, q, metric, stop="rank")
    g = index._ivf.graph
    t = g.rank_rule
    assert g.distance_rule is None and t is not None and 1 <= t["patience"] <= siann._graph.PATIENCE_MAX
    assert t["depth"] in siann._graph.RANK_DEPTHS and t["decay"] is None
    assert "rank-based termination: stopping a search after" in graph_line(index)
    check_kept_and_saved(index, q, tmp_path)


def test_both_named_are_kept_together_and_saved(tmp_path):
    x, q = data(5)
    index = build(x, q, "l2", stop="both")
    g = index._ivf.graph
    if g.distance_rule is None:                                                  # could not reach the target together
        assert "not used" in graph_line(index)
        return
    assert g.rank_rule is not None
    assert "distance-based termination and rank-based termination: stopping a search" in graph_line(index)
    check_kept_and_saved(index, q, tmp_path)


def test_auto_keeps_the_cheapest_rule_that_saves_enough(monkeypatch):
    x, q = data(6)
    set_gain(monkeypatch, -1.0)             # any rule that reaches the target is kept
    index = build(x, q, "l2")                                           # (small random data saves little)
    g = index._ivf.graph
    assert g.distance_rule is not None or g.rank_rule is not None
    tried = index._stop_tried
    kept = tried["tried"][tried["kept"]]
    assert kept["work"] == min(v["work"] for v in tried["tried"].values() if v is not None)


def test_a_rule_that_saves_too_little_is_not_used(monkeypatch):
    set_gain(monkeypatch, 1.0)              # no rule saves every distance
    x, q = data(2)
    index = build(x, q, "l2")
    assert index._ivf.graph.distance_rule is None and index._ivf.graph.rank_rule is None
    assert "early termination tried, none used" in graph_line(index)


def test_stop_none_tries_nothing_and_a_bad_choice_is_refused():
    x, q = data(7)
    index = build(x, q, "l2", stop="none")
    assert index._ivf.graph.distance_rule is None and index._ivf.graph.rank_rule is None
    assert "stopping a search" not in graph_line(index) and "early termination" not in graph_line(index)
    with pytest.raises(ValueError, match="stop must be one of"):
        build(x, q, "l2", stop="sometimes")


def test_the_inner_product_is_not_offered_adaptive_beam_search(monkeypatch):
    set_gain(monkeypatch, 0.0)
    x, q = data(3)
    for stop in ("auto", "distance"):                                        # named, it falls back to patience
        index = build(x, q, "ip", stop=stop)
        assert index._ivf.graph.distance_rule is None
        assert "distance-based termination" not in graph_line(index)
    with pytest.raises(ValueError, match="not distances"):
        index._ivf.core("graph").set_graph_distance_rule(1.1)


@pytest.mark.parametrize(("used", "baseline", "words"), [
    (700, 1000, "saved 30% of the distances"), (1002, 1000, "saved none of the distances"),
    (1050, 1000, "computed 5% more distances")])
def test_the_plan_says_what_the_unused_rules_saved(used, baseline, words):
    """Not kept: the plan says what each rule saved, none where that rounds to zero (not "-0%"), or what it cost."""
    from types import SimpleNamespace

    from siann._index import Index
    index = Index.__new__(Index)
    index._stop_tried = {"choice": "auto", "cap": 60, "fixed_work": baseline, "kept": None,
                         "tried": {"distance": {"gamma": 0.1, "rank": None, "recall": 0.95, "work": used},
                                   "rank": None}}
    g = SimpleNamespace(distance_rule=None, rank_rule=None, ef=40)
    words_out = index._stop_words(g)
    assert f"distance-based termination {words}" in words_out
    assert "rank-based termination did not reach the target within ef 60" in words_out
    assert "-0%" not in words_out


@pytest.mark.parametrize("stop", ["distance", "rank"])
def test_a_rule_reaches_the_target_on_other_queries_as_the_width_does(stop):
    """Tuned on the calibration sample, a rule's recall on other queries stays about the target: within three
    standard errors of both samples (no margin, as for the width)."""
    rng = np.random.default_rng(11)
    x = rng.standard_normal((4000, 24), dtype=np.float32)
    q, other = rng.standard_normal((300, 24), dtype=np.float32), rng.standard_normal((3000, 24), dtype=np.float32)
    index = build(x, q, "l2", stop=stop)
    assert index._stop_tried["kept"] == stop
    truth = index.search(other, 10, path="cpu-exact").indices
    found = index.search(other, 10, path="cpu-graph").indices
    each = np.array([len(set(a) & set(t)) / 10 for a, t in zip(found, truth, strict=True)])
    error = np.sqrt(each.var() / len(q) + each.var() / len(other))
    assert each.mean() >= 0.95 - 3 * error


@pytest.mark.parametrize(("metric", "stop"), [("l2", {"gamma": 0.3}), ("l1", {"gamma": 0.25}),
                                              ("ip", {"patience": 7}), ("cosine", {"gamma": 0.2, "patience": 40}),
                                              ("l2", {"patience": 12, "depth": 32}),
                                              ("ip", {"patience": 5, "tau": 1.8, "beta": 0.5, "epsilon": 0.05})])
def test_settings_given_are_kept_as_given_and_saved(metric, stop, tmp_path):
    x, q = data(8)
    plain_width = build(x, q, metric, stop="none")._ivf.graph.ef
    index = build(x, q, metric, stop=stop)
    g = index._ivf.graph
    square = metric in ("l2", "cosine")
    assert g.distance_rule == (None if "gamma" not in stop else (1 + stop["gamma"]) ** (2 if square else 1))
    assert g.rank_rule == siann._graph.rank_rule_of(stop)
    assert g.ef == min(siann._graph.MAX_EF, max(plain_width, int(np.ceil(siann._graph.STOP_CAP * plain_width))))
    line = graph_line(index)
    assert "as given (stop=)" in line
    given = index._stop_tried["tried"]["given"]
    assert f"ef {g.ef} reaches {given['recall']:.3f}" in line
    path = tmp_path / "i.siann"
    index.save(path)
    loaded = siann.Index.load(path)
    assert loaded._stop_choice == stop and graph_line(loaded) == line
    assert loaded._ivf.graph.distance_rule == g.distance_rule and loaded._ivf.graph.rank_rule == g.rank_rule


@pytest.mark.parametrize("bad", [{}, {"gama": 0.1}, {"gamma": -0.1}, {"gamma": float("inf")}, {"gamma": "0.1"},
                                 {"patience": 0}, {"patience": 2.5}, {"patience": True}, ["distance"], "pip",
                                 {"depth": 16}, {"patience": 5, "depth": 0}, {"patience": 5, "tau": 1.8},
                                 {"patience": 5, "tau": 0, "beta": 0.5, "epsilon": 0.1},
                                 {"patience": 5, "tau": 1.8, "beta": 0.5, "epsilon": -1}])
def test_bad_settings_are_refused(bad):
    x, q = data(9)
    with pytest.raises(ValueError, match="stop"):
        build(x[:500], q[:50], "l2", stop=bad)


def test_a_gamma_is_refused_with_the_inner_product():
    x, q = data(9)
    with pytest.raises(ValueError, match="needs distances"):
        build(x[:500], q[:50], "ip", stop={"gamma": 0.1})


@pytest.mark.parametrize("pick", ["none", "rule"])
def test_tune_times_the_rules_against_the_width_and_keeps_the_faster(pick, monkeypatch, tmp_path):
    """index.tune() times each option calibration tuned (stop="auto") against the width alone, and keeps what
    timing picks (here siann._timing.fastest made to pick the width alone, or the first rule): the plan says so,
    and the saved index keeps it."""
    import siann._timing
    x, q = data(6)
    set_gain(monkeypatch, -1.0)             # counted, a rule is kept
    index = build(x, q, "l2")
    tried = index._stop_tried
    options = [k for k, v in tried["tried"].items() if v is not None]
    assert tried["kept"] in options and "timed" not in tried
    chosen = "none" if pick == "none" else options[0]
    real = siann._timing.fastest                                        # routing's own choices left alone
    monkeypatch.setattr(siann._timing, "fastest",
                        lambda timed, default: chosen if set(timed) == {"none", *options} else real(timed, default))
    index.tune()
    tried = index._stop_tried
    assert set(tried["timed"]) == {"none", *options} and all(r > 0 for r in tried["timed"].values())
    g = index._ivf.graph
    line = graph_line(index)
    if pick == "none":
        assert tried["kept"] is None and g.distance_rule is None and g.rank_rule is None and g.ef == tried["width"]
        assert "none used" in line and "measurably faster on this machine" in line
        assert f"ef {tried['width']} reaches {tried['width_recall']:.3f}" in line
    else:
        assert tried["kept"] == chosen and g.ef == tried["cap"]
        assert "times its speed on this machine" in line
        assert f"ef {tried['cap']} reaches {tried['tried'][chosen]['recall']:.3f}" in line
    path = tmp_path / "i.siann"
    index.save(path)
    assert graph_line(siann.Index.load(path)) == line


def test_index_stop_says_what_calibration_kept(tmp_path):
    x, q = data(12)
    none = build(x, q, "l2", stop="none")
    stop = dict(none.stop)
    gpu = stop.pop("gpu")
    assert stop == {"choice": "none", "rule": "none", "gamma": None, "patience": None, "depth": None,
                    "decay": None, "ef": none._ivf.graph.ef, "ef_alone": none._ivf.graph.ef}
    assert gpu is None or (gpu["rule"] == "none" and gpu["width"] == none._ivf.graph.itopk)   # Apple's GPU: its own
    given = build(x, q, "l1", stop={"gamma": 0.3, "patience": 9})
    s = given.stop
    assert s["choice"] == {"gamma": 0.3, "patience": 9} and s["rule"] == "both" and s["patience"] == 9
    assert s["depth"] == siann._graph.RANK_DEPTH and s["decay"] is None
    assert s["gamma"] == pytest.approx(0.3) and s["ef"] == given._ivf.graph.ef
    squared = build(x, q, "l2", stop={"gamma": 0.2})
    assert squared.stop["rule"] == "distance" and squared.stop["gamma"] == pytest.approx(0.2)   # squared L2 inside
    weighted = build(x, q, "l2", stop={"patience": 4, "depth": 16, "tau": 2.0, "beta": 1.0, "epsilon": 0.01})
    assert weighted.stop["rule"] == "rank" and weighted.stop["decay"] == {"tau": 2.0, "beta": 1.0, "epsilon": 0.01}
    path = tmp_path / "i.siann"
    given.save(path)
    assert siann.Index.load(path).stop == s
    assert siann.Index(x, "l2").stop is None                                              # exact: no graph


def test_ef_alone_is_the_width_calibrated_without_a_rule(tmp_path):
    """Where a rule is kept, the CPU searches at its cap; ``index.stop["ef_alone"]`` is the width calibration found
    reaching the target without a rule, so ``stop="none", ef=ef_alone`` is the search as calibrated without one (the
    fair comparison), while ``stop="none"`` alone keeps the cap."""
    x, q = data(12)
    index = build(x, q, "l2", stop="distance")
    tried, s = index._stop_tried, index.stop
    assert s["rule"] == "distance" and s["ef"] == tried["cap"] and s["ef_alone"] == tried["width"] < tried["cap"]
    calibration = q                                                                # the calibration sample
    truth = siann.Index(x, "l2").search(calibration, 10).indices

    def reached(**kw):
        found = index.search(calibration, 10, path="cpu-graph", **kw).indices
        return np.mean([len(set(a) & set(b)) / 10 for a, b in zip(found, truth)])
    assert reached(stop="none", ef=s["ef_alone"]) == pytest.approx(tried["width_recall"], abs=0.02)
    assert reached(stop="none") >= reached(stop="none", ef=s["ef_alone"])            # the cap: wider
    path = tmp_path / "i.siann"
    index.save(path)
    assert siann.Index.load(path).stop["ef_alone"] == s["ef_alone"]


def test_a_search_can_set_its_own_rule():
    """search(stop=...) and graph_stats(stop=...) apply the rule given for that search alone: "none" is the width
    alone, settings as given; the index's own rule is unchanged, and giving its own settings changes nothing."""
    x, q = data(13)
    index = build(x, q, "l2", stop={"gamma": 0.1, "patience": 6})
    own = index.graph_stats(q, 10)
    alone = index.graph_stats(q, 10, stop="none")
    assert alone.distances.sum() >= own.distances.sum()
    assert np.array_equal(index.search(q, 10, stop="none").indices, alone.indices)
    same = index.graph_stats(q, 10, stop={"gamma": 0.1, "patience": 6})
    assert np.array_equal(same.indices, own.indices) and np.array_equal(same.distances, own.distances)
    eager = index.graph_stats(q, 10, stop={"patience": 1})
    assert eager.distances.sum() < alone.distances.sum()
    assert np.array_equal(index.search(q, 10, stop={"patience": 1}).indices, eager.indices)
    deeper = index.graph_stats(q, 10, stop={"patience": 1, "depth": 64})      # more counts as progress
    assert (deeper.distances >= eager.distances).all() and deeper.distances.sum() > eager.distances.sum()
    assert index.stop["rule"] == "both"                                    # the index's own rule, unchanged
    assert np.array_equal(index.graph_stats(q, 10).distances, own.distances)


def test_a_search_s_rule_merges_added_vectors_first():
    x, q = data(14)
    index = build(x[:3500], q, "l2", stop="none")
    index.add(x[3500:])
    found = index.search(q, 10, stop={"patience": 3}).indices
    assert index._buf is None and index.n == len(x)
    assert np.array_equal(found, index.graph_stats(q, 10, stop={"patience": 3}).indices)


def test_a_search_s_rule_is_checked():
    x, q = data(15)
    index = build(x, q, "l2", stop="none")
    for bad, match in [("distance", "chooses among rules at the build"), ({"gamma": -1}, "gamma"),
                       ({"patience": 0}, "patience"), ("sometimes", "stop must be one of")]:
        with pytest.raises(ValueError, match=match):
            index.search(q, 10, stop=bad)
    with pytest.raises(ValueError, match="the graph's searches, not 'cpu-list'"):
        index.search(q, 10, stop="none", path="cpu-list")
    if index._ivf.graph.rules_on_gpu and "gpu-graph" in index.paths:      # Apple's GPU applies them too
        assert index.search(q, 10, stop="none", device="gpu").indices.shape == (len(q), 10)
    else:
        with pytest.raises(ValueError, match="graph's search on the CPU"):
            index.search(q, 10, stop="none", device="gpu")
    with pytest.raises(ValueError, match="give one"):
        index.search(q, 10, stop="none", nprobe=4)
    with pytest.raises(ValueError, match="needs distances"):
        build(x, q, "ip", stop="none").search(q, 10, stop={"gamma": 0.1})
    with pytest.raises(ValueError, match="no graph"):
        siann.Index(x, "l2").search(q, 10, stop="none")


def test_internal_names_stay_private():
    assert not hasattr(siann.Index, "GRAPH_LINES")


def test_auto_tries_each_rule_alone_and_keeps_by_what_the_search_reads():
    """stop="auto" tries Adaptive Beam Search and Terminus, never both together (it never saved more), and
    keeps a rule from STOP_GAIN fewer distances where the search reads bytes, STOP_GAIN_FLOAT where it reads float
    rows; the threshold used is recorded, and the plan says it."""
    assert siann._graph.stop_gain("bytes") == siann._graph.STOP_GAIN
    assert siann._graph.stop_gain("float32") == siann._graph.stop_gain("float16") == siann._graph.STOP_GAIN_FLOAT
    assert siann._graph.STOP_GAIN_FLOAT < siann._graph.STOP_GAIN
    x, q = data(16)
    floats = build(x, q, "l2")
    assert set(floats._stop_tried["tried"]) <= {"distance", "rank"}
    assert floats._stop_tried["gain"] == siann._graph.STOP_GAIN_FLOAT
    ints = np.clip(np.rint((x + 3) * 40), 0, 255).astype(np.float32)       # whole numbers 0-255: stored as bytes
    qi = np.clip(np.rint((q + 3) * 40), 0, 255).astype(np.float32)
    byte_index = build(ints, qi, "l2")
    assert byte_index._storage == "uint8" and byte_index._stop_tried["gain"] == siann._graph.STOP_GAIN
    if byte_index._stop_tried["kept"] is None:
        assert f"kept from {siann._graph.STOP_GAIN:.0%} saved" in graph_line(byte_index)


def test_a_file_from_siann_3_3_loads_its_patience_as_terminus_at_depth_10(tmp_path):
    """siann 3.3 saved Patience in Proximity as a patience alone (and named it "pip" in what calibration tried):
    loaded, it is the rank-based rule at depth 10, which searches exactly as it did, and the plan names it so."""
    import json
    x, q = data(17)
    index = build(x, q, "l2", stop={"patience": 6})
    path = tmp_path / "new.siann"
    index.save(path)
    with np.load(path) as z:
        arrays = {k: z[k] for k in z.files}
    meta = json.loads(bytes(arrays["meta"]).decode("utf-8"))
    for key in ("depth", "decay"):
        del meta["graph"][key]
    tried = meta["graph"]["stop_tried"]
    tried["tried"] = {"pip" if k == "rank" else k: v for k, v in tried["tried"].items()}
    for v in tried["tried"].values():
        if v is not None:
            t = v.pop("rank")
            v["patience"] = None if t is None else t["patience"]
    arrays["meta"] = np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8)
    old = tmp_path / "old.siann"
    with open(old, "wb") as f:                                          # np.savez would add ".npz" to a name
        np.savez(f, **arrays)
    loaded = siann.Index.load(old)
    assert loaded._ivf.graph.rank_rule == {"depth": 10, "patience": 6, "decay": None}
    assert loaded.stop["rule"] == "rank"
    assert np.array_equal(loaded.graph_stats(q, 10).distances, index.graph_stats(q, 10).distances)
    assert "rank-based termination" in graph_line(loaded) and "Patience in Proximity" not in graph_line(loaded)


def test_calibrate_recalibrates_the_graph_and_its_rule(monkeypatch):
    """index.calibrate(queries) calibrates the graph again, its width and its early-termination rule as at the build
    (here Terminus, built with depth 10 alone allowed and calibrated with depth 64 alone): the plan's graph line is
    replaced, not added to."""
    x, q = data(18)
    monkeypatch.setattr(siann._graph, "RANK_DEPTHS", (10,))
    index = build(x, q, "l2", stop="rank")
    assert index._ivf.graph.rank_rule["depth"] == 10
    monkeypatch.setattr(siann._graph, "RANK_DEPTHS", (64,))
    index.calibrate(q)
    g = index._ivf.graph
    assert g.rank_rule is not None and g.rank_rule["depth"] == 64 and index.stop["depth"] == 64
    lines = [line for line in str(index.plan).splitlines() if "graph index" in line]
    assert len(lines) == 1 and "the 64 nearest found" in lines[0]


def test_a_merge_recalibrates_the_width_without_the_kept_rule():
    """A merge calibrates the grown graph's width with the width alone, as the build does, not under the rule kept
    before (which would stop the calibration's searches early and leave no width reaching the target)."""
    x, q = data(19)
    index = build(x[:3500], q, "l2", stop={"patience": 2})
    index.add(x[3500:])
    index._merge("test")
    g = index._ivf.graph
    assert index._graph_reached is None and g.rank_rule == {"depth": 10, "patience": 2, "decay": None}
    assert g.ef < siann._graph.MAX_EF and "kept below the target" not in str(index.plan)


@pytest.mark.parametrize(("metric", "gain", "terminus_tried"), [("l2", -1.0, False), ("l2", 1.0, True),
                                                                 ("ip", -1.0, True)])
def test_auto_tries_terminus_only_where_adaptive_beam_search_does_not_pay(metric, gain, terminus_tried, monkeypatch):
    """stop="auto" tunes Terminus only where Adaptive Beam Search saves too little to be kept (here: it always pays,
    or never can), or cannot apply (the inner product)."""
    set_gain(monkeypatch, gain)
    x, q = data(20)
    tried = build(x, q, metric)._stop_tried["tried"]
    assert ("rank" in tried) == terminus_tried and ("distance" in tried) == (metric != "ip")


def test_terminus_s_depths_are_tuned_within_the_last_one_s_patience(monkeypatch):
    """Each depth's patience is found by bisection within the patience the shallower depth needed: the same settings
    as a bisection from PATIENCE_MAX at every depth (a deeper depth never needs a longer patience), and fewer
    calibration searches."""
    import siann._index
    x, q = data(21)
    calls = []
    real = siann._graph.Graph.search_cpu
    monkeypatch.setattr(siann._graph.Graph, "search_cpu", lambda self, *a, **k: (calls.append(1), real(self, *a, **k))[1])
    warm = build(x, q, "l2", stop="rank")
    warm_calls = len(calls)
    per_depth = {}
    for d in siann._graph.RANK_DEPTHS:          # each depth alone: a bisection from PATIENCE_MAX
        monkeypatch.setattr(siann._graph, "RANK_DEPTHS", (d,))
        calls.clear()
        alone = build(x, q, "l2", stop="rank")
        per_depth[d] = (alone._stop_tried["tried"]["rank"], len(calls))
    calls.clear()
    build(x, q, "l2", stop="none")                  # the build's own searches, the rule's tuning aside
    base = len(calls) + 1                           # and the width alone's, which every tuning measures once
    monkeypatch.undo()
    best = min((t for t, _ in per_depth.values() if t is not None), key=lambda t: t["work"])
    assert warm._stop_tried["tried"]["rank"] == best
    assert warm_calls - base < sum(n - base for _, n in per_depth.values())


def test_old_rule_names_are_refused_with_the_new_one():
    """siann 5.0 names the rules by what they read: 4.x's "abs" and "terminus" are refused, naming "distance" and
    "rank", at the build and for one search."""
    x, q = data(15)
    for old, new in (("abs", "distance"), ("terminus", "rank")):
        with pytest.raises(ValueError, match=f"stop='{old}' is stop='{new}' since siann 5.0"):
            build(x, q, "l2", stop=old)
    index = build(x, q, "l2", stop="none")
    with pytest.raises(ValueError, match="stop='abs' is stop='distance'"):
        index.search(q, 10, stop="abs")


def test_a_4x_file_loads_with_the_new_names(tmp_path):
    """siann 4.x saved what calibration tried under "abs" and "terminus" (the rank rule's settings under "terminus"):
    loaded, the rules are "distance" and "rank", and the index searches exactly as saved."""
    import json
    x, q = data(17)
    index = build(x, q, "l2", stop="both")
    path = tmp_path / "new.siann"
    index.save(path)
    with np.load(path) as z:
        arrays = {k: z[k] for k in z.files}
    meta = json.loads(bytes(arrays["meta"]).decode("utf-8"))
    tried = meta["graph"]["stop_tried"]
    old = {"distance": "abs", "rank": "terminus"}
    tried["choice"] = old.get(tried["choice"], tried["choice"])
    tried["kept"] = old.get(tried["kept"], tried["kept"])
    tried["tried"] = {old.get(k, k): (None if v is None else {**{a: b for a, b in v.items() if a != "rank"},
                                                              "terminus": v["rank"]})
                      for k, v in tried["tried"].items()}
    arrays["meta"] = np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8)
    saved = tmp_path / "old.siann"
    with open(saved, "wb") as f:
        np.savez(f, **arrays)
    loaded = siann.Index.load(saved)
    assert loaded.stop["rule"] == index.stop["rule"] == "both"
    assert set(loaded._stop_tried["tried"]) == set(index._stop_tried["tried"])
    assert np.array_equal(loaded.graph_stats(q, 10).distances, index.graph_stats(q, 10).distances)
