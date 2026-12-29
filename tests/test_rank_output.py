import pytest

from backtest.rank_output import create_rank_run, prepare_rank_output


def test_standalone_ranking_layout(tmp_path):
    root = tmp_path / "output" / "rank_pipeline"
    runs = prepare_rank_output(tmp_path, "baseline")
    assert runs == root / "baseline" / "runs"
    assert not list(runs.iterdir())
    assert (root / "pools").is_dir()
    run = create_rank_run(tmp_path, "baseline", "r1")
    for name in ("rank/predictions", "rank/backtest", "evaluation_input", "evaluations"):
        assert (run / name).is_dir()
    (run / "rank/manifest.json").write_text("frozen")
    with pytest.raises(FileExistsError):
        create_rank_run(tmp_path, "baseline", "r1")
    assert (run / "rank/manifest.json").read_text() == "frozen"
    assert create_rank_run(tmp_path, "other", "r1") != run
    assert not (tmp_path / "output/recall_pipeline").exists()


@pytest.mark.parametrize("value", ["../escape", "", "C:/root", "con", "a/b", "a\\b", "."])
def test_invalid_identifier(tmp_path, value):
    with pytest.raises(ValueError):
        create_rank_run(tmp_path, value, "r1")
    with pytest.raises(ValueError):
        create_rank_run(tmp_path, "baseline", value)
    assert not (tmp_path / "output").exists()


def test_pool_namespace_reserved(tmp_path):
    with pytest.raises(ValueError):
        prepare_rank_output(tmp_path, "pools")


def test_pool_uses_published_order_after_alias_mapping():
    from backtest.rank_output import _day_pool, _alignment
    from collections import Counter

    header = b"date,factor,side,rank,symbol\n"
    holdings = {
        "a": header + b"2024-01-02,a,long,1,831445\n2024-01-02,a,long,2,000001\n",
        "b": header + b"2024-01-02,b,long,1,920445\n2024-01-02,b,bottom,1,000002\n",
    }
    rows = _day_pool("20240102", "test", holdings, {"831445": "920445"}, 2)
    assert [r["security_id"] for r in rows] == ["920445", "000001"]
    assert rows[0]["routes"] == ["a", "b"]
    assert rows[0]["symbol"] == "831445"
    counts = Counter()
    _alignment(rows, {"000001": {"reason": "partial", "symbol": "000001"}}, counts)
    assert counts["partial"] == counts["unmapped"] == counts["missing_920445"] == 1
    with pytest.raises(ValueError):
        _day_pool("20240103", "test", holdings, {}, 2)


def test_pool_cli_does_not_ignore_rank_options():
    from backtest.recall_pipeline.cli import main

    for args in (
        ["rank-pool"],
        ["rank-pool", "--rank-build", "x", "--force"],
        ["all", "--verify-pool"],
    ):
        with pytest.raises(SystemExit) as error:
            main([*args, "--config", "unused.json"])
        assert error.value.code == 2


def test_pool_rejects_duplicate_axis(tmp_path):
    from backtest.rank_output import _read_axis

    folder = tmp_path / "universe/u002/20240102"
    folder.mkdir(parents=True)
    (folder / "securities.csv").write_text("signal_date,security_id\n" + "20240102,000001\n" * 2)
    with pytest.raises(ValueError, match="Invalid axis"):
        _read_axis(tmp_path, "20240102")


def test_pool_empty_day_schema(tmp_path):
    pq = pytest.importorskip("pyarrow.parquet")
    from backtest.rank_output import _write_pool_day, _day_pool

    rows = _day_pool(
        "20240102",
        "test",
        {"a": b"date,factor,side,rank,symbol\n2024-01-02,a,long,1,000001\n"},
        {},
        500,
    )
    _write_pool_day(rows, tmp_path / "full.parquet")
    _write_pool_day([], tmp_path / "empty.parquet")
    full = pq.read_table(tmp_path / "full.parquet")
    assert full.schema == pq.read_schema(tmp_path / "empty.parquet")
    assert full.to_pylist() == rows


def test_identity_audit_keeps_missing_candidates_and_detects_label_drift(tmp_path):
    import json

    pytest.importorskip("pyarrow.parquet")
    from backtest.rank_output import _audit_identity, _sha, _write_pool_day

    day = "20250102"
    meta = tmp_path / "metadata"
    name = f"{day}.parquet"
    _write_pool_day(
        [{"security_id": sid} for sid in ("000001", "000002", "000003")], tmp_path / name
    )
    frozen = {"pool_id": "p", "files": {name: {"count": 3, "sha256": _sha(tmp_path / name)}}}
    evidence = {
        "calendar.csv": "trade_date\n20250102\n",
        "audit/sources.jsonl": json.dumps({"day": day, "unlisted": ["000002", "000003", "000004"]}),
        f"universe/u002/{day}/securities.csv": "signal_date,security_id\n20250102,000001\n",
    }
    records = []
    for key, text in evidence.items():
        path = meta / key
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(text)
        records.append(json.dumps({"path": "metadata/" + key, "sha256": _sha(path)}))
    index = meta / "files.jsonl"
    index.write_text("\n".join(records))
    labels = tmp_path / "v2"
    month = labels / "labels/202501.csv"
    month.parent.mkdir(parents=True)
    month.write_text("signal_date,security_id\n2025-01-02,000002\n")
    v2 = labels / "manifest.json"
    v2.write_text(json.dumps({"outputs": {"labels/202501.csv": _sha(month)}}))
    (tmp_path / "manifest.json").write_text(
        json.dumps({"files_sha256": _sha(index), "source_v2": _sha(v2)})
    )
    result = _audit_identity(tmp_path, frozen, meta, labels, [day])
    assert not result["accepted_for_training"]
    assert result["alignment"]["unmapped"] == 2
    assert result["alignment"]["outside_roster"] == 3
    assert result["alignment"]["without_label_row"] == 1
    assert result["by_id"]["000002"]["with_label_row"] == 1
    month.write_text("changed")
    with pytest.raises(ValueError, match="Changed audit input"):
        _audit_identity(tmp_path, frozen, meta, labels, [day])
