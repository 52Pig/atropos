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
