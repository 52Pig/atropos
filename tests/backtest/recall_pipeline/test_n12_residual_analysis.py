import numpy as np
import pytest

from backtest.recall_pipeline.n12_paired_residual_analysis import _one_sample_t_test_p
from backtest.recall_pipeline.n12_residual_analysis import BASELINE_ROUTES, _route_holdings


def test_route_holdings_reads_independent_baseline_catalog_directories(tmp_path):
    for index, route in enumerate(BASELINE_ROUTES):
        holdings = tmp_path / "routes" / route / "holdings"
        holdings.mkdir(parents=True)
        (holdings / "20210104.csv").write_text(
            f"date,symbol,score\n2021-01-04,{index + 1:06d},1.0\n", encoding="utf-8"
        )

    routes = _route_holdings(tmp_path)

    assert set(routes) == set(BASELINE_ROUTES)
    assert all(values["2021-01-04"] for values in routes.values())
    assert len(set.union(*(values["2021-01-04"] for values in routes.values()))) == 7


def test_one_sample_t_test_matches_student_t_two_sided_probability():
    values = np.full(11, 2.0)
    values[0] = 2.0 + np.sqrt(55.0)
    values[1] = 2.0 - np.sqrt(55.0)

    assert _one_sample_t_test_p(values) == pytest.approx(0.07338803477074024)


def test_bottom_and_over_budget_are_not_long_holdings(tmp_path):
    from backtest.recall_pipeline.n12_residual_analysis import _holdings

    (tmp_path / "20210104.csv").write_text(
        "symbol,side,rank\n000001,long,1\n000002,bottom,2\n000003,long,101\n", encoding="utf-8"
    )
    assert _holdings(tmp_path)["2021-01-04"] == {"000001"}
