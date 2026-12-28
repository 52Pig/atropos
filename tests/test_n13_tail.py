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
        assert len(published) == 8
        assert published[-1]["name"] == "n13_5258_tail"
        assert published[-1]["params"] == {"top_k": 100, "candidate_source": "baseline_catalog"}
        return {"status": "validated"}

    monkeypatch.setattr(cli, "validate_baseline_catalog", check)
    monkeypatch.setattr(cli, "RecallPipelineRunner", lambda *_: pytest.fail("unexpected runner"))
    assert cli.main(["baseline-check", "--config", str(path)]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "validated"
