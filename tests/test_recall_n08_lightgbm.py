import numpy as np
import pytest

from recall.recall_n08_lightgbm import LightGBMEngine, leaf_probabilities


def test_precision_preserves_close_ranking():
    ids = np.array([[0, 1], [0, 2]], dtype=np.int32)
    leaves = np.array([0.5, 0.125, 0.125000001])
    scores = leaf_probabilities(ids, leaves)
    assert scores[1] > scores[0]
    assert np.unique(scores.astype(np.float32)).size == 1
    assert np.array_equal(scores, leaf_probabilities(ids[::-1], leaves)[::-1])


@pytest.mark.parametrize("ids", [[-1], [2], [], [0, -1]])
def test_invalid_leaf_indices(ids):
    with pytest.raises(ValueError):
        leaf_probabilities(np.array([ids], dtype=np.int32), np.ones(2))


def test_wrong_fold_and_bad_features_fail_before_gpu():
    engine = object.__new__(LightGBMEngine)
    engine.year = 2023
    engine.width = 1
    with pytest.raises(ValueError, match="year"):
        engine.predict("2024-01-03", np.ones((1, 1)))
    with pytest.raises(ValueError, match="matrix"):
        engine.predict("2023-01-03", np.array([[np.nan]]))


def test_published_top100_and_ties():
    from recall.recall_n08_lightgbm import top100, top_candidates

    universe = np.array([f"{i:06}" for i in range(160, 0, -1)])
    assert list(universe[top_candidates(universe, np.ones(160))]) == sorted(universe)[:150]

    symbols = np.array([f"{i:06}" for i in range(110, 0, -1)])
    order = top100(symbols, np.ones(110))
    assert list(symbols[order]) == sorted(symbols)[:100]
    with pytest.raises(ValueError):
        top100(["000001", "000001"], np.ones(2))


def test_early_history_requires_exact_previous_five_years(tmp_path):
    import json

    from recall.recall_n08_lightgbm import _verify_history_folds, digest

    def write(path, obj):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(obj))
        return digest(path)

    dataset, source = tmp_path / "data", tmp_path / "models"
    files = [
        {"path": f"{y}{m:02}.parquet", "max_maturity": "1999-12-30"}
        for y in range(1995, 2000)
        for m in range(1, 13)
    ]
    spec = dict(
        prediction_year=2000,
        label_version="v2",
        train_cutoff="1999-12-30",
        feature_columns=["ret_5"],
        files=files,
    )
    model = source / "2000/lgb"
    write(model / "comparison.json", {"passed": True})

    def verify():
        pin = write(dataset / "train/2000/n08_manifest.json", spec)
        write(model / "manifest.json", {"training": pin})
        report = {
            "feature_manifest_sha256": write(dataset / "manifest.json", {}),
            "folds": {"2000": {"manifests": {"n08": {"sha256": pin}}}},
        }
        freeze = {"training": write(dataset / "train/report.json", report)}
        _verify_history_folds(dataset, source, freeze, ["ret_5"], 2000, 2000)

    verify()
    files[-1]["max_maturity"] = "2000-01-04"
    with pytest.raises(ValueError, match="history contract"):
        verify()
    files[-1]["max_maturity"] = "1999-12-30"
    files.pop(0)
    with pytest.raises(ValueError, match="history contract"):
        verify()


def test_published_model_must_match_pin_and_artifacts(tmp_path):
    import json
    from recall.recall_n08_lightgbm import digest, load_release

    path = tmp_path / "release.json"
    leaf = tmp_path / "leaf_values.npy"
    leaf.write_bytes(b"original")
    path.write_text(
        json.dumps(
            dict(
                route="n08_lightgbm",
                status="published",
                version="1.1.0",
                files={leaf.name: digest(leaf)},
            )
        )
    )
    with pytest.raises(ValueError, match="fingerprint"):
        load_release(path, "bad")
    leaf.write_bytes(b"changed")
    with pytest.raises(ValueError, match="artifact mismatch"):
        load_release(path, digest(path))
    leaf.unlink()
    with pytest.raises(FileNotFoundError):
        load_release(path, digest(path))
