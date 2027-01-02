import numpy as np
import pytest

from recall.recall_n13_tail import select_tail


def inputs():
    return (
        np.ones((21, 503, 7)),
        np.full((3, 503), 0.5, dtype=np.float32),
        np.arange(499, -1, -1),
        np.ones(503, dtype=bool),
    )


def test_equal_signals_keep_anchor_and_cap():
    ids, scores = select_tail(*inputs())
    np.testing.assert_array_equal(ids, np.arange(499, 399, -1))
    np.testing.assert_allclose(np.diff(scores), -1)


def test_history_is_bounded_and_adjusted():
    bars, stats, anchor, pool = inputs()
    history = np.concatenate([bars, bars.copy()])
    expected = select_tail(history[:21], stats, anchor, pool)
    history[21:] = np.nan
    history[:10, :, :4] *= 2
    history[:10, :, 6] /= 2
    pool[502] = False
    history[:, 502] = np.nan
    actual = select_tail(history[:21], stats, anchor, pool)
    np.testing.assert_array_equal(actual[0], expected[0])
    with pytest.raises(ValueError):
        select_tail(history, stats, anchor, pool)


def test_tail_penalizes_close_far_below_high():
    bars, stats, anchor, pool = inputs()
    bars[:, 499, 1] = 1.2
    ids, _ = select_tail(bars, stats, anchor, pool)
    assert 499 not in ids
    assert len(set(ids)) == 100


@pytest.mark.parametrize(
    "case", ["duplicate", "baseline", "missing", "invalid_percentile", "short"]
)
def test_fail_closed(case):
    bars, stats, anchor, pool = inputs()
    if case == "duplicate":
        anchor[1] = anchor[0]
    if case == "baseline":
        pool[anchor[1]] = False
    if case == "missing":
        bars[9, 0, 2] = np.nan
    if case == "invalid_percentile":
        stats[0, 0] = 0
    if case == "short":
        bars = bars[1:]
    with pytest.raises(ValueError):
        select_tail(bars, stats, anchor, pool)


def test_published_tail_uses_catalog_without_loading_market_data(tmp_path, monkeypatch, capsys):
    import json
    from pathlib import Path

    from backtest.recall_pipeline import cli

    example = Path(__file__).parents[1] / "config" / "recall_pipeline.example.json"
    config = json.loads(example.read_text(encoding="utf-8"))
    config["data_root"] = str(tmp_path)
    config["recall_pipeline"]["baseline_catalog_root"] = "catalog"
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config), encoding="utf-8")

    def check(root, start, end, factors):
        assert Path(root) == tmp_path / "catalog"
        published = [f for f in factors if f.get("status") == "published"]
        assert len(published) == 11
        n27 = published.pop()
        assert n27["name"] == "n27_residual_reversal"
        assert n27["version"] == "0.3.0"
        assert n27["params"] == {
            "top_k": 150,
            "selection_limit": 10,
            "sustained": True,
            "candidate_source": "baseline_catalog",
        }
        n26 = published.pop()
        assert n26["name"] == "multitimeframe_support_retest_v036"
        assert n26["version"] == "0.3.6"
        assert n26["params"]["candidate_source"] == "baseline_catalog"
        assert n26["params"]["mode"] == "support_v036"
        fusion = json.loads((example.parent / "recall_fusion_release.json").read_bytes())
        n18 = next(f for f in factors if f["name"] == "n18_ma_alignment")
        assert n18["status"] != "published"
        assert n18["archived_fusion_version"] == n18["version"]
        assert fusion["input_routes"] == [f["name"] for f in published] + [n18["name"]]
        assert n18["name"] == "n18_ma_alignment"
        assert n18["version"] == "0.1.0"
        assert n18["params"] == {"top_k": 150, "candidate_source": "baseline_catalog"}
        assert published[-1]["name"] == "n08_lightgbm"
        assert published[-1]["version"] == "1.1.0"
        assert published[-1]["params"]["candidate_source"] == "baseline_catalog"
        assert published[-2]["name"] == "n13_5258_tail"
        assert published[-2]["version"] == "2.0.1"
        assert published[-2]["params"] == {"top_k": 150, "candidate_source": "baseline_catalog"}
        return {"status": "validated"}

    monkeypatch.setattr(cli, "validate_baseline_catalog", check)
    monkeypatch.setattr(cli, "RecallPipelineRunner", lambda *_: pytest.fail("unexpected runner"))
    assert cli.main(["baseline-check", "--config", str(path)]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "validated"


def test_independent_tail_small_universe_missing_st_ties_and_cap():
    from recall.recall_n13_tail import independent_tail

    symbols = [f"{i:06d}" for i in range(155, 0, -1)]
    bars = np.ones((21, len(symbols), 7))
    tradable = np.ones(len(symbols), dtype=bool)
    tradable[-1] = False
    bars[1, -2, 0] = np.nan
    bars[10, -3, 5] = 0
    bars[12, -4, 1] = 0.5
    result = independent_tail(bars, symbols, tradable)
    assert list(result) == [f"{i:06d}" for i in range(5, 155)]
    assert independent_tail(bars[:, ::-1], symbols[::-1], tradable[::-1]) == result
    assert independent_tail(bars, symbols, ~np.ones_like(tradable)) == {}


def test_independent_tail_pit_window_and_adjustment():
    from recall.recall_n13_tail import rank_sessions

    sessions = []
    for i in range(22):
        values = np.ones((3, 8))
        values[:, 1] += [0.1, 0.2, 0.3]
        values[:, 2] -= [0.01, 0.02, 0.03]
        sessions.append((i, "", ["000001", "000002", "000003"], values))
    assert rank_sessions(sessions[:20]) == {}
    before = rank_sessions(sessions[:21])
    sessions[21][3][:] = np.nan
    assert before == rank_sessions(sessions[:21])
    assert rank_sessions(sessions) == {}
    sessions[4][3][:, :4] *= 2
    sessions[4][3][:, 6] /= 2
    assert rank_sessions(sessions[:21]) == before
    sessions[2] = (2, "", ["000001", "000002"], sessions[2][3][:2])
    assert set(rank_sessions(sessions[:21])) == {"000001", "000002"}
    with pytest.raises(ValueError):
        rank_sessions(sessions[:20] + [sessions[19]])


def test_independent_from_raw_partitions_only(tmp_path):
    import json
    from datetime import date, timedelta

    from recall.recall_n13_tail import generate_independent

    days = [date(2023, 1, 2) + timedelta(days=i) for i in range(22)]
    (tmp_path / "2023").mkdir()
    for day in days[:21]:
        key = day.strftime("%Y%m%d")
        info = dict(
            trade_date=key,
            feature_cutoff="after_close",
            adjustment_weight=1,
            front_adjusted=False,
            adjustment_basis_uses_future_actions=False,
            historical_name_status="available",
            name="A",
            name_available_date=key,
            name_as_of_date=key,
        )
        records = {}
        for i, changes in enumerate(({}, {"name": "ST A"}, {"name_available_date": "20250101"})):
            records[f"{i + 1:06d}"] = {
                "i": {**info, **changes},
                "d": [[key + "150000", 10, 10, 11, 9, 1, 1]],
            }
        path = tmp_path / "2023" / f"hs_quant_base_{key}.json"
        path.write_text(json.dumps(records), encoding="utf8")
    stream = generate_independent(tmp_path, days)
    assert all(next(stream)[1] == {} for _ in range(20))
    assert list(next(stream)[1]) == ["000001"]
    with pytest.raises(FileNotFoundError):
        next(stream)


def _pit_record(key, **overrides):
    info = dict(
        trade_date=key,
        feature_cutoff="after_close",
        adjustment_weight=1,
        front_adjusted=False,
        adjustment_basis_uses_future_actions=False,
        historical_name_status="available",
        name="A",
        exchange="BSE",
        name_available_date=key,
        name_as_of_date=key,
        adjustment_anchor_date=key,
    )
    return {"i": {**info, **overrides}, "d": [[key + "150000", 10, 10, 11, 9, 1, 1]]}


def _partition(tmp_path, key, rows):
    import json

    path = tmp_path / key[:4] / f"hs_quant_base_{key}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(rows), encoding="utf8")
    return path


def test_same_day_bse_duplicates_are_removed_before_ranking(tmp_path):
    from recall.recall_n13_tail import read_session

    key = "20220510"
    rows = {
        "920167": _pit_record(key),
        "839167": _pit_record(key),
        "600001": _pit_record(key, exchange="SSE"),
    }
    assert read_session(_partition(tmp_path, key, rows))[2] == ["839167", "600001"]
    rows["920167"]["d"][0][5] = 3
    assert read_session(_partition(tmp_path, key, rows))[2] == ["600001"]
    del rows["839167"]
    assert read_session(_partition(tmp_path, key, rows))[2] == ["920167", "600001"]


@pytest.mark.parametrize("time", ["20220511100000", "20220510150001", "20220509145900"])
def test_future_or_cross_session_minutes_rejected(tmp_path, time):
    from recall.recall_n13_tail import read_session

    row = _pit_record("20220510")
    row["d"][0][0] = time
    with pytest.raises(ValueError, match="minute timestamp"):
        read_session(_partition(tmp_path, "20220510", {"839167": row}))


def test_no_retroactive_metadata_or_forward_adjustment(tmp_path):
    from recall.recall_n13_tail import read_session

    key = "20220510"
    row = _pit_record(key, name_as_of_date="20220511")
    assert read_session(_partition(tmp_path, key, {"839167": row}))[3][0, 7] == 0
    row["i"]["adjustment_anchor_date"] = "20220511"
    with pytest.raises(ValueError, match="adjustment anchor"):
        read_session(_partition(tmp_path, key, {"839167": row}))
    row = _pit_record(key, adjustment_basis_uses_future_actions=True)
    with pytest.raises(ValueError, match="future actions"):
        read_session(_partition(tmp_path, key, {"839167": row}))


def test_future_file_and_post_close_vendor_mutation_cannot_change_T(tmp_path):
    from itertools import islice
    import pandas as pd
    from recall.recall_n13_tail import generate_independent

    days = [d.date() for d in pd.bdate_range("2022-03-01", periods=22)]
    for day in days:
        key = day.strftime("%Y%m%d")
        _partition(tmp_path, key, {"839167": _pit_record(key)})
    original = list(generate_independent(tmp_path, days[:21]))[-1][1]
    assert list(original) == ["839167"]
    future = days[21].strftime("%Y%m%d")
    _partition(tmp_path, future, {"invalid": None}).write_text("invalid", encoding="utf8")
    key = days[20].strftime("%Y%m%d")
    row = _pit_record(key, post_close={"daily_volume": -99, "bar_high": 999}, industry_name="X")
    _partition(tmp_path, key, {"839167": row})
    actual = list(islice(generate_independent(tmp_path, days), 21))[-1][1]
    assert actual == original
