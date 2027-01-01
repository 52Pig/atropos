import numpy as np

from backtest.recall_pipeline.ma_convergence_research import _add_combined_routes, _route_scores


def test_route_scores_match_registered_raw_and_cv_formulas():
    prices = np.arange(1.0, 121.0)
    aligned = {
        "close": prices,
        "volume": prices * 10,
        "amount": prices * 100,
    }

    scores = _route_scores(aligned, np.asarray([119]), np.asarray([2.0]))

    assert scores["r23_pcf_raw"][0] == -np.log1p(
        np.std([120, 118, 115.5, 110.5, 90.5, 60.5], ddof=1) / 2.0
    )
    assert scores["r23_pcf_cv"][0] == -np.std(
        [120, 118, 115.5, 110.5, 90.5, 60.5], ddof=1
    ) / np.mean([120, 118, 115.5, 110.5, 90.5, 60.5])


def test_combined_routes_are_cross_sectional_and_intersection_is_top100_overlap():
    score_matrices = {
        "r23_pcf_raw": np.asarray([[3.0], [2.0], [1.0]], dtype=np.float32),
        "r23_pcf_cv": np.asarray([[3.0], [2.0], [1.0]], dtype=np.float32),
        "r23_vcf_raw": np.asarray([[1.0], [2.0], [3.0]], dtype=np.float32),
        "r23_vcf_cv": np.asarray([[1.0], [2.0], [3.0]], dtype=np.float32),
        "r23_acf_raw": np.asarray([[3.0], [2.0], [1.0]], dtype=np.float32),
        "r23_acf_cv": np.asarray([[3.0], [2.0], [1.0]], dtype=np.float32),
    }

    _add_combined_routes(score_matrices, np.asarray(["000001", "000002", "000003"]))

    assert score_matrices["r23_pvcf_cv"].shape == (3, 1)
    assert np.all(np.isfinite(score_matrices["r23_pvcf_cv"]))
    assert score_matrices["r23_pvcf_cv_intersection"][1, 0] == np.float32(-4 / 3)
