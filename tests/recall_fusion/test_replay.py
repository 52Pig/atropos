"""Offline fusion regression fixtures. No producer data is required."""

from pathlib import Path

import pytest

from backtest.recall_pipeline import fusion_report as report
from backtest.recall_pipeline.baseline_catalog import validate_baseline_catalog
from recall_fusion import pipeline as p


def records(ids):
    return [(r, s, s, float(r)) for r, s in enumerate(ids, 1)]


def test_proxy_strict_maturity_and_future_mutation():
    item = {"orders": {"F01": ["a", "b"]}, "routes": [("r", ["a", "b"])]}
    c = report.proxy_counts(item, {"a", "b"}, {"b"})
    past = [(str(d), str(d + 5), "high", c) for d in range(1000, 1126)]
    assert "all" not in report.proxy_weights(past, "1130")
    w = report.proxy_weights(past, "1131")
    assert w["days"] == 126
    assert w["all"]["weights"][0][0] == 0.5
    for end in ("1131", "1132"):
        assert report.proxy_weights(past + [("1126", end, "low", c * 0)], "1131") == w


def test_stage_release_flags(tmp_path):
    from backtest.recall_pipeline.baseline_catalog import published_route_specs

    assert published_route_specs([{"recall_fusion_published": True}]) == []
    assert published_route_specs([{"recall_published": True}]) == [{"status": "published"}]
    with pytest.raises(ValueError, match="Conflicting"):
        published_route_specs([{"recall_published": False, "status": "published"}])
    path = tmp_path / "release.json"
    for flag in (False, "true", 1, None):
        p.write(
            path,
            {
                "policy": "F51",
                "version": "1.0.0",
                "recall_published": True,
                "recall_fusion_published": flag,
            },
        )
        with pytest.raises(ValueError, match="Invalid published fusion"):
            p.export_holdings(path)


def test_review_keeps_unknown_and_original_order():
    import csv
    from collections import defaultdict

    raw = (
        ",".join(p.HEADER)
        + "\n"
        + "".join(f"2025-12-01,00000{i},F51,published,1.0.0,-5,{i},long\n" for i in range(1, 4))
    ).encode()
    counts = defaultdict(int)
    result = report.review_csv(raw, "20251201", {"000001", "000003"}, {"000003"}, counts)
    rows = list(csv.reader(result.decode("utf-8-sig").splitlines()))
    assert [r[:-1] for r in rows] == list(csv.reader(raw.decode().splitlines()))
    assert [r[-1] for r in rows] == ["recall_target", "false", "", "true"]
    assert counts == {"unknown": 1, "true": 1, "false": 1}
    with pytest.raises(ValueError, match="Wrong signal day"):
        report.review_csv(raw, "20251202", set(), set(), counts)


def test_f51_holdings():
    a, b = "000001", "000002"
    item = {
        "orders": {"F01": [a, b], "F34": [b, a], "F51": [a, b]},
        "scores": {a: 0.8, b: 0.2},
        "cutoff": "2025-01-02T23:59:59+08:00",
    }
    raw = p.f51_csv("20250102", item)
    assert p.parse_route(raw, "20250102", "F51", "1.0.0", {}, 500) == [(1, a, a, -6), (2, b, b, -9)]
    item["orders"]["F51"].reverse()
    with pytest.raises(ValueError, match="ranking mismatch"):
        p.f51_csv("20250102", item)


def test_priority_and_consensus():
    routes = {"A": records("abc"), "B": records("ade"), "C": records("fb")}
    order, evidence, _ = p.fuse_day(routes, "F00")
    assert order == list("afbdce")
    assert [r[2] for r in evidence["a"]] == ["A", "B"]
    for method in ("F02", "F03"):
        assert p.fuse_day(routes, method)[0][:2] == list("ab")
    assert p.fuse_day({k: routes[k] for k in "BAC"}, "F00")[0][:3] == list("afd")
    with pytest.raises(ValueError):
        p.fuse_day(routes, "F04")


@pytest.mark.parametrize("size", [0, 499, 500, 501])
def test_budget(size):
    inputs = {"days": {"d": "stamp"}, "plan": {"budget": 500}, "routes": {"n": {"version": "v"}}}
    routes = {"n": records([str(i) for i in range(size)])}
    for policy in p.POLICIES:
        rows = p.tables(inputs, "d", routes, policy, "pool")
        assert len(rows["union"]) == size
        assert len(rows["candidates"]) == (size if policy == "F01" else min(size, 500))


def test_reject_bad_rows():
    header = ",".join(p.HEADER) + "\n"
    line = "2021-01-04,000001,A,published,v,1,1,long\n"

    def parse(raw):
        return p.parse_route(raw.encode(), "20210104", "A", "v", {"000002": "000001"}, 100)

    assert parse(header) == []
    assert parse(header + line)[0][1] == "000001"
    for bad in (
        "",
        header + line * 2,
        header + line.replace("1,1,long", "nan,1,long"),
        header + line.replace("1,1,long", "1,2,long"),
        header + line.replace("long", "bottom"),
        header + line + line.replace("000001", "000002").replace("1,1,long", "1,2,long"),
    ):
        with pytest.raises(ValueError):
            parse(bad)


def test_pairing_and_block_statistics():
    row = report.compare(set("abcdef"), set("abde"), set("abce"), set("abcdefg"), set("abcg"))
    assert row["net_hits"] == 1 and row["efficiency"] == 1.5
    assert all(row[k] == 0.75 for k in report.METRICS)
    assert report.inference([row] * 21, {"block": 20, "repeats": 200, "seed": 123})["net_hits"] == [
        1,
        1,
    ]
    assert report.holm({"a": 0.01, "b": 0.02, "c": 1, "d": 1})["b"] == 0.06
    with pytest.raises(ValueError):
        report.compare(set("ab"), set("a"), set("c"), set(), set())


@pytest.fixture
def replay(tmp_path, monkeypatch):
    pytest.importorskip("pyarrow")
    root = tmp_path / "output" / "recall_fusion_pipeline"
    monkeypatch.setattr(p, "ROOT", root)
    monkeypatch.setattr(report, "ROOT", root)
    cfg = p.read(Path(__file__).parents[2] / "config/recall_fusion.example.json")
    cfg.update(
        output_root=str(root),
        start="2021-01-04",
        end="2021-01-05",
        calendar_manifest="calendar.csv",
        identity_manifest="alias.json",
        recall_config="recall.json",
    )
    path = tmp_path / "config.json"
    p.write(path, cfg)
    p.write(tmp_path / "alias.json", {})
    (tmp_path / "calendar.csv").write_text(
        "session_idx,trade_date,as_of\n0,20210104,2021-01-04T18:00:00+08:00\n1,20210105,2021-01-05T18:00:00+08:00\n"
    )
    factor = {"name": "A", "status": "published", "version": "v"}
    p.write(
        tmp_path / "recall.json",
        {
            "recall_pipeline": {
                "baseline_catalog_root": "catalog",
                "max_merged_candidates": 500,
                "candidate_per_factor": 100,
                "factors": [factor],
            }
        },
    )
    folder = tmp_path / "catalog" / "A"
    (folder / "holdings").mkdir(parents=True)
    p.write(
        folder.parent / "catalog.json", {"routes": {"A": dict(factor, path="A", signal_days=2)}}
    )

    def generate(symbol):
        files = {}
        for day in ("04", "05"):
            f = folder / "holdings" / f"202101{day}.csv"
            raw = (
                ",".join(p.HEADER)
                + "\n"
                + (f"2021-01-05,{symbol},A,published,v,1,1,long\n" if day == "05" else "")
            ).encode()
            f.write_bytes(raw)
            files[f.name] = p.digest(raw)
        p.write(
            folder / "route_manifest.json",
            {
                "route_name": "A",
                "route_version": "v",
                "signal_days": 2,
                "status": "published",
                "files": files,
            },
        )
        return p.build_pool(path, validate_baseline_catalog)

    return path, generate


def test_frozen_future_and_damage(replay):
    path, generate = replay
    first = generate("000001")
    other = generate("000002")
    assert first != other
    for m in [first, other]:
        assert p.verify_pool(path, m) == 2

    def audit(m, d):
        return p.read(m.parent / "F00" / "days" / d / "audit.json")["day_input_sha256"]

    assert audit(first, "20210104") == audit(other, "20210104")
    assert audit(first, "20210105") != audit(other, "20210105")
    with pytest.raises(ValueError, match="Already frozen"):
        generate("000002")
    (first.parent / "F02/days/20210105/union.parquet").write_bytes(b"broken")
    with pytest.raises(ValueError, match="Corrupt"):
        p.verify_pool(path, first)


@pytest.mark.parametrize("number", [1, 2, 3, 4, 5, 6, 7])
def test_report(replay, tmp_path, number):
    path, generate = replay
    if number > 1:
        enable_round(path, number)
    m = generate("000001")
    labels = tmp_path / "labels"
    labels.mkdir()
    raw = b"signal_date,security_id,symbol,label_status,recall_target,forward_end_date\n2021-01-04,000001,000001,valid,true,2021-01-11\n2021-01-05,000001,000001,not_matured,,\n"
    (labels / "202101.csv").write_bytes(raw)
    dataset = tmp_path / "dataset.json"
    p.write(
        dataset,
        {
            "dataset_version": "v2",
            "symbol_aliases": {},
            "outputs": {"labels/202101.csv": p.digest(raw)},
        },
    )
    out = report.evaluate(path, m, dataset)
    assert out.is_file()
    if number == 7:
        assert (out.parent / "dynamic.csv").exists()
        assert "F30" in out.read_text(encoding="utf8")
    result = p.read(out.parent / "summary.json")
    assert result["mature"] == 1 and result["excluded"] == {"20210105": "not_matured"}


def test_legacy_alias_never_double_votes():
    rows = {
        "X": [(1, "a", "old", 1.0), (2, "a", "new", 1.0), (3, "b", "b", 0.1)],
        "Y": records("b"),
    }
    for policy in p.POLICIES:
        order, groups, scores = p.fuse_day(rows, policy)
        assert len(groups["a"]) == 1
        assert groups["b"][0][0] == 3
        if policy == "F02":
            assert scores["a"] == 1 / 61 and order == ["b", "a"]


def test_bad_calendar_and_checksum(replay):
    path, generate = replay
    generate("000001")
    folder = path.parent / "catalog/A/holdings"
    (folder / "20210104.csv").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="checksum"):
        p.build_pool(path, validate_baseline_catalog)
    (path.parent / "calendar.csv").write_text(
        "session_idx,trade_date,as_of\n0,20210104,2021-01-04T18:00:00+08:00\n"
    )
    with pytest.raises(ValueError, match="calendar endpoints"):
        generate("000002")


def test_no_partial_publication(replay, monkeypatch):
    _, generate = replay

    def fail(*args):
        raise OSError("full")

    with monkeypatch.context() as patch:
        patch.setattr(p, "_save_day", fail)
        with pytest.raises(OSError, match="full"):
            generate("000001")
    assert not list((p.ROOT / "pools").iterdir())
    assert generate("000001").exists()


def test_rank_reader_isolated(replay):
    from backtest.rank_output import load_fusion_scores

    path, generate = replay
    m = generate("000001").parent / "F00/manifest.json"
    (path.parent / "catalog").rename(path.parent / "offline")
    with pytest.raises(ValueError, match="Historical"):
        load_fusion_scores(m, "20210105", capacity=500)
    assert load_fusion_scores(m, "20210105", capacity=500, research=True) == {"000001": {"A": 1.0}}
    assert not load_fusion_scores(m, "20210104", capacity=500, research=True)


def enable_round(path, number=2):
    config = p.read(path)
    plan = p.read(Path(__file__).parents[2] / f"config/recall_fusion_round{number}.json")
    for key in ("policies", "policy_version", "comparison_family", "rules"):
        config[key] = plan[key]
    if number == 7:
        config["capacity_policy"] = plan["capacity_policy"]
    path.write_bytes(p.encode(config))


def test_history_excludes_today_and_future():
    h = p.RouteHistory()
    past = {"a": records("ab"), "b": records("ba"), "c": records("c")}
    today = {"a": records("d"), "b": records("e"), "c": records("a")}
    for i in range(60):
        prior = h.advance(i, past)
        assert ("F14" in prior) == (i >= 5)
        assert "F07" not in prior
    snapshot = h.advance(60, today)
    assert snapshot["F07"][0] == {"a": 0.5, "b": 0.5, "c": 1.0}
    assert snapshot["F14"][0] == {"a": 5, "b": 5, "c": 5}
    for k in ("F07", "F14"):
        assert p.fuse_day(today, k, snapshot[k])[0][0] == "a"
        assert p.fuse_day(today, k) == p.fuse_day(today, "F02")
    frozen = p.encode(snapshot)
    newer = h.advance(61, {"a": [], "b": [], "c": []})
    assert newer["F14"][0]["d"] == 1 and p.encode(snapshot) == frozen
    with pytest.raises(ValueError, match="Unordered"):
        h.advance(61, past)


def test_relative_and_head_scores():
    rows = {"a": records("ab"), "b": records("cdefb")}
    assert p.fuse_day(rows, "F12")[2]["b"] == 0.5
    assert p.fuse_day(rows, "F13")[2]["b"] == pytest.approx(0.7)
    for policy in p.ROUND2:
        assert p.fuse_day({"a": []}, policy)[0] == []


@pytest.mark.parametrize("number", [2, 3, 4])
def test_future_file_mutation(replay, number):
    path, generate = replay
    enable_round(path, number)
    first = generate("000001")
    second = generate("000002")
    for policy in p.read(path)["comparison_family"]:

        def stamp(m):
            return p.read(m.parent / policy / "days" / "20210104" / "audit.json")[
                "day_input_sha256"
            ]

        assert stamp(first) == stamp(second)
    plan = p.read(path)
    plan["comparison_family"].pop()
    path.write_bytes(p.encode(plan))
    with pytest.raises(ValueError, match="Unsupported plan"):
        p.settings(path)


def test_trajectory_bonus_and_freeze():
    h = p.RouteHistory(trajectory=True)
    today = {"A": records("xab"), "B": records("ax"), "C": records("x")}
    for i in range(5):
        prior = h.advance(i, {"A": records("abx" if i in (0, 3, 4) else "ab"), "B": [], "C": []})
        assert not set(prior) & set(p.ROUND3)
    context = h.advance(5, today)
    expected = {"F15": 10 / 15, "F16": 2 / 5, "F17": 2 / 100, "F18": 1}
    base = p.fuse_day(today, "F02")[2]["x"]
    for k, bonus in expected.items():
        score = p.fuse_day(today, k, context[k])[2]["x"]
        assert score == pytest.approx(base * (1 + bonus))
        assert p.fuse_day(today, k) == p.fuse_day(today, "F02")
    before = p.encode(context)
    h.advance(6, {"A": records("new"), "B": [], "C": []})
    assert before == p.encode(context)


def test_one_prior_observation_is_not_improvement():
    h = p.RouteHistory(trajectory=True)
    for i in range(5):
        h.advance(i, {"A": records("ax" if i == 4 else "a"), "B": []})
    today = {"A": records("x"), "B": records("x")}
    context = h.advance(5, today)
    for k in ("F17", "F18"):
        assert p.fuse_day(today, k, context[k]) == p.fuse_day(today, "F02")


def test_paired_reference_difference():
    rows = [
        dict.fromkeys(
            [
                "net_hits",
                "delta_precision",
                "delta_recall",
                "delta_f1",
                "retention",
                "delta_retention",
            ],
            0,
        )
        | {"vs_f14": -1}
        for _ in range(20)
    ]
    assert report.inference(rows, {"block": 20, "seed": 1, "repeats": 20})["vs_f14"] == [-1, -1]


def test_fourth_round_windows():
    history = p.RouteHistory(extended=True)
    for day in range(20):
        current = history.advance(day, {"A": records("x" if day in (0, 10, 19) else "")})
        assert "F19" not in current
        assert ("F21" in current) == (day >= 5)
    today = {"A": records("xy")}
    snapshot = history.advance(20, today)
    assert snapshot["F19"][0]["x"] == 11
    assert p.fuse_day(today, "F19", snapshot["F19"])[2]["x"] == pytest.approx((1 + 11 / 60) / 61)
    score = p.fuse_day(today, "F22", snapshot["F22"])[2]
    assert score["x"] == pytest.approx(1.05 / 61)
    assert score["y"] == pytest.approx(1.25 / 62)
    before = p.encode(snapshot)
    history.advance(21, {"A": records("z")})
    assert p.encode(snapshot) == before


def test_locked_boundary_and_fresh_reserve():
    routes = {str(j): records([str(7 * i + j) for i in range(100)]) for j in range(7)}
    baseline = p.fuse_day(routes, "F00")[0]
    prior = ({s: 5 for s in baseline[500:]}, "old")
    order = p.fuse_day(routes, "F21", prior)[0]
    assert order[:400] == baseline[:400] and order[600:] == baseline[600:]
    assert set(order[400:500]) == set(baseline[500:600])
    prior = ({s: 5 for s in baseline[:600]}, "old")
    fresh = p.fuse_day(routes, "F20", prior)[0]
    assert set(fresh[:500]) == set(baseline[:450] + baseline[600:650])
    assert len(set(fresh)) == len(baseline)
    for k in p.ROUND4:
        assert p.fuse_day(routes, k) == p.fuse_day(routes, "F02")
        assert p.fuse_day({"A": []}, k)[0] == []


def test_round5_history_and_future_mutation():
    hist = p.RouteHistory(extended=True, detailed=True)
    today = {"A": records("xy"), "B": records("x")}
    for i in range(20):
        context = hist.advance(i, {"A": records("x" if i >= 15 else "y"), "B": records("z")})
        for k in p.ROUND5:
            assert k not in context
            assert p.fuse_day(today, k) == p.fuse_day(today, "F02")
    snapshot = hist.advance(20, today)

    def scores():
        return {k: p.fuse_day(today, k, snapshot[k])[2] for k in p.ROUND5}

    before = scores()
    ref = p.fuse_day(today, "F19", snapshot["F19"])[2]
    assert before["F23"]["x"] == pytest.approx((2 + 35 / 60) / 61)
    assert before["F25"]["x"] == pytest.approx(2 * ref["x"])
    assert before["F25"]["y"] == ref["y"]
    assert before["F26"]["x"] == pytest.approx(1.5 * ref["x"])
    assert before["F26"]["y"] == pytest.approx(0.5 * ref["y"])
    for i in range(21, 43):
        hist.advance(i, {"A": records("zy"), "B": records("y")})
    assert scores() == before


def test_round5_ties_and_fingerprint():
    routes = {"A": [(1, "x", "x", 2.0), (2, "y", "y", 2.0), (3, "z", "z", -1.0)], "B": []}
    order, _, scores = p.fuse_day(routes, "F24", ({}, "h"))
    assert order == ["x", "y", "z"]
    assert scores["x"] == scores["y"] == 1 / 61
    assert scores["z"] == 1 / 160
    assert p.fuse_day({"A": routes["A"][:2]}, "F24", ({}, "h"))[2]["x"] == 1 / 110.5
    fingerprints = []
    for name in ("A", "B"):
        hist = p.RouteHistory(extended=True, detailed=True)
        for i in range(20):
            hist.advance(i, {k: records("x" if k == name else "") for k in routes})
        context = hist.advance(20, routes)
        fingerprints.append(context["F23"][1])
        assert p.fuse_day(routes, "F23", context["F23"])[2]["x"] == (2 if name == "A" else 1) / 61
    assert fingerprints[0] != fingerprints[1]


def test_round6_route_weighting_and_score_ablation():
    routes = {"A": [(1, "x", "x", 4.0), (2, "y", "y", 2.0)], "B": records("x"), "C": []}
    past = ({"x": 60}, "fingerprint")
    scores = {k: p.fuse_day(routes, k, past)[2] for k in p.ROUND6}
    assert scores["F28"]["x"] == pytest.approx(2 * (1.5 / 61 + 2 / 110.5))
    assert scores["F28"]["y"] == pytest.approx(1.5 / 160)
    assert scores["F29"]["x"] == pytest.approx(2 * (1.75 / 61 + 1.5 / 110.5))
    assert scores["F29"]["y"] == pytest.approx(1.75 / 160)
    assert scores["F30"]["x"] == pytest.approx(4 / 110.5)
    assert scores["F30"]["y"] == pytest.approx(1 / 110.5)
    long = {"A": [(i, str(i), str(i), 100.0 if i == 1 else 11.0 - i) for i in range(1, 12)]}
    assert p.fuse_day(long, "F27", past)[2]["2"] == pytest.approx(1 / (61 + 99 * 0.91))
    assert p.fuse_day(long, "F24", past)[2]["2"] == pytest.approx(1 / 61)


def test_round6_freeze_and_future_isolation():
    cfg = p.settings(Path("config/recall_fusion_round6.json"))
    assert cfg["comparison_family"] == list(p.ROUND6)
    hist = p.RouteHistory(extended=True)
    routes = {"A": records("axy"), "B": records("x")}
    for day in range(20):
        context = hist.advance(day, routes)
        for k in p.ROUND6:
            assert k not in context
            assert p.fuse_day(routes, k) == p.fuse_day(routes, "F02")
    snapshot = hist.advance(20, routes)

    def decisions():
        return {k: p.fuse_day(routes, k, snapshot[k]) for k in p.ROUND6}

    before = decisions()
    fingerprint = p.encode(snapshot)
    for day in range(21, 43):
        hist.advance(day, {"A": [], "B": records("y")})
    assert p.encode(snapshot) == fingerprint
    assert decisions() == before
    assert report.inference([{"vs_f24": 1}] * 20, cfg["bootstrap"])["vs_f24"] == [1, 1]


def test_early_replay_matches_all_missing_f51():
    from collections import deque

    history = p.RouteHistory(long_window=True)
    previous = deque(maxlen=20)
    for i in range(25):
        routes = {"r": records("000001 000002".split() if i >= 20 else ["000002"])}
        ctx = history.advance(i, routes)
        trend = p.fuse_day(routes, "F34", ctx.get("F34"))[0][:500]
        order = p.early_order(routes, previous)
        assert order == trend
        if i == 20:
            assert order == ["000002", "000001"]
        union = p.fuse_day(routes, "F01")[0]
        raw = p.f51_csv(
            "20000104",
            {
                "cutoff": "2000-01-04T23:59:59+08:00",
                "orders": {"F01": union, "F34": trend, "F51": order},
                "scores": dict.fromkeys(union),
            },
        )
        assert [r[3] for r in p.parse_route(raw, "20000104", "F51", "1.0.0", {}, 500)] == [
            -5 * rank for rank in range(1, len(order) + 1)
        ]


def test_round7_cutoffs_and_ties():
    hist = p.RouteHistory(long_window=True)
    routes = {"a": records("xy"), "b": records("x")}
    for i in range(60):
        ctx = hist.advance(i, {"a": records("x" if i in (0, 40, 59) else ""), "b": []})
        for k in p.ROUND7:
            assert (k in ctx) == (i >= p.WARMUP[k])
            if k not in ctx:
                assert p.fuse_day(routes, k) == p.fuse_day(routes, "F02")
    snap = hist.advance(60, routes)
    old = p.encode(snap)
    scores = {k: p.fuse_day(routes, k, snap[k])[2] for k in p.ROUND7}
    assert scores["F31"]["x"] == pytest.approx(68 * 2**0.5)
    assert scores["F32"]["x"] == 68
    assert scores["F33"]["x"] == 126
    assert scores["F34"]["x"] == 44
    assert scores["F36"]["x"] / 2 - scores["F36"]["y"] == 1000000 + round(1000000 * 2 ** (-19 / 5))
    hist.advance(61, {"a": [], "b": records("y")})
    assert old == p.encode(snap)
    same = {"a": records("axy"), "b": records("a")}
    past = ({"x": 7, "y": 7}, {"y": 1})
    assert p.fuse_day(same, "F35", (past, "hash"))[0] == ["a", "y", "x"]
    assert p.fuse_day(same, "F30", (past[0], "hash"))[0] == ["a", "x", "y"]


def test_volume_matching():
    sizes = {"d": (600, 400), "a": (10, 10), "c": (600, 600), "b": (600, 501)}
    assert report.matched_capacity(sizes) == {"a": 10, "b": 501, "c": 500, "d": 500}
    assert report.matched_capacity({}) == {}
    with pytest.raises(ValueError, match="Invalid dynamic capacity"):
        report.matched_capacity({"x": (1, 2)})


def test_simultaneous_band_uses_paired_blocks():
    params = {"block": 20, "repeats": 100, "seed": 42}
    x = list(range(43))
    gaps = report.simultaneous_hit_gaps({"A": x, "B": [n + 2 for n in x], "C": x}, params)
    assert gaps["B"][0] == 0
    assert gaps["A"][0] == 2 and gaps["A"][1] < 1e-10
    assert gaps["A"] == gaps["C"]
    with pytest.raises(ValueError):
        report.simultaneous_hit_gaps({"A": [0] * 19}, params)


def test_comparison_checks_control_and_maturity():
    row = dict(
        policy="F00",
        date="20160104",
        eligible="True",
        reason="",
        baseline_id="x",
        union_n="600",
        sent="500",
        target_n="100",
        union_hits="60",
        valid_n="500",
        hits="50",
        cut_hits="10",
        missed_outside="40",
        net_hits="0",
        added_hits="0",
        lost_hits="0",
        precision="0.1",
        recall="0.5",
        f1=str(1 / 6),
    )
    days = [row["date"]]
    keys = ["F00", "F02"]
    other = dict(row, policy="F02")
    assert report._audit_round([row, other], days, keys)["F02"][days[0]] == other
    for field, value in (
        ("sent", "501"),
        ("hits", "51"),
        ("baseline_id", "y"),
        ("recall", "0.6"),
        ("eligible", "False"),
        ("net_hits", "1"),
    ):
        with pytest.raises(ValueError):
            report._audit_round([row, {**other, field: value}], days, keys)
    with pytest.raises(ValueError, match="Duplicate"):
        report._audit_round([row, other, other], days, keys)


def test_n08_reuse_ties_missing_and_budget():
    union = [str(i) for i in range(505)]
    scores = {"504": 0.8, "17": 0.8, "3": 0.0}
    ranked = p.n08_order(union, scores)
    assert ranked[:6] == ["17", "504", "3", "0", "1", "2"]
    assert len(set(ranked[:500])) == 500
    assert set(ranked) == set(union)
    assert p.n08_order(union, {}) == union
    with pytest.raises(ValueError):
        p.n08_order(union, {"0": float("nan")})


def test_hybrid_budget_and_no_later_input():
    union = [str(i) for i in range(630)]
    scores = {s: int(s) / 630 for s in union}
    item = {
        "orders": {"F01": union, "F34": union[:500], "F37": union[::-1][:500]},
        "routes": [("n08_lightgbm", ["0"]), ("other", ["0", "1"]), ("third", ["1"])],
        "scores": scores,
    }
    results = p.hybrid_orders(item)
    assert set(results) == set(p.HYBRIDS)
    assert all(len(v) == len(set(v)) == 500 and set(v) <= set(union) for v in results.values())
    assert results["F41"][0] == "1" and "0" not in results["F41"]
    assert results["F43"][:400] == union[::-1][:400]
    assert results["F44"] == results["F42"] == item["orders"]["F37"]
    assert results == p.hybrid_orders({**item, "future": {"0": 1}, "labels": {"1": False}})
    item["orders"]["F37"] = []
    with pytest.raises(ValueError):
        p.hybrid_orders(item)


@pytest.mark.parametrize("cutoff", [0, 95, 250, 630])
def test_missing_controls_preserve_score_subset(cutoff):
    union = [str(i) for i in range(630)]
    missing = set(union[:cutoff])
    scores = {s: int(s) / 630 for s in union if s not in missing}
    item = {
        "scores": {s: scores.get(s) for s in union},
        "orders": {"F01": union, "F34": union[:500], "F37": p.n08_order(union, scores)[:500]},
        "routes": [("r", union[:20])],
    }
    item["orders"].update(p.hybrid_orders(item))
    result = p.fallback_orders(item, "20210104")
    assert result == p.fallback_orders(
        {**item, "later_labels": {s: True for s in missing}}, "20210104"
    )
    assert all(len(set(seq)) == 500 and set(seq) <= set(union) for seq in result.values())
    for k in ("F48", "F53"):
        assert set(result[k]) - missing == set(item["orders"]["F42"]) - missing
    assert len(set(result["F46"]) & missing) == min(cutoff, 500)
    assert len(set(result["F49"]) & missing) == (500 * cutoff + 315) // 630


def test_confidence_day_isolation_and_votes():
    routes = [(str(i), list(seq)) for i, seq in enumerate(["aab", "bc", "c", "", "", "", "", ""])]
    routes.append(("n08_lightgbm", ["a"]))
    item = dict(
        routes=routes,
        cutoff="2021-01-04T23:59:59+08:00",
        scores={"a": 0.5, "b": 0.5, "c": None},
        orders={"F01": list("abc"), "F51": list("acb"), "F34": []},
    )
    history = {"20210104": item, "20210105": {"scores": {"a": 1}}}

    def replay(day):
        return p.confidence_orders(history[day], day)

    before = replay("20210104")
    assert before["F54"] == list("acb")
    assert before["F56"] == before["F55"] == list("bca")
    history["20210105"] = {"scores": {"b": 1}, "routes": []}
    item["future_return"] = -1
    assert replay("20210104") == before
    with pytest.raises(ValueError, match="Wrong day"):
        p.confidence_orders(item, "20210105")
    routes[1] = ("1", list("ab"))
    assert replay("20210104")["F56"] == list("acb")
    item["scores"]["a"] = float("nan")
    with pytest.raises(ValueError, match="Invalid probability"):
        replay("20210104")


def test_allocation_replay_without_future():
    ids = [str(i) for i in range(540)]
    routes = [(str(i), ids[i::9]) for i in range(8)] + [("n08_lightgbm", ids[8::9])]
    orders = {"F01": ids, "F34": ids[:500], "F51": ids[:500], "F54": ids[:500]}
    item = dict(
        cutoff="2022-01-04T23:59:59+08:00",
        orders=orders,
        routes=routes,
        scores=dict.fromkeys(ids, 0.5),
    )
    before = p.allocation_orders(item, "20220104")
    assert all(len(set(v)) == len(v) == 500 for v in before.values())
    assert before["F62"] == before["F63"] == before["F65"] == ids[:500]
    assert before["F68"] != ids[:500]
    fingerprint = p.digest(p.encode(item))
    future = {"20220105": {"routes": routes, "labels": ids}}
    daily = {"20220104": item, **future}
    daily["20220105"] = {"routes": [], "labels": [], "revision": 1}
    assert p.allocation_orders(daily["20220104"], "20220104") == before
    assert p.digest(p.encode(daily["20220104"])) == fingerprint
    with pytest.raises(ValueError, match="Wrong day"):
        p.allocation_orders(item, "20220105")
