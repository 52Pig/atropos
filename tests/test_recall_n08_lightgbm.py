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
    from recall.recall_n08_lightgbm import top100

    symbols = np.array([f"{i:06}" for i in range(110, 0, -1)])
    order = top100(symbols, np.ones(110))
    assert list(symbols[order]) == sorted(symbols)[:100]
    with pytest.raises(ValueError):
        top100(["000001", "000001"], np.ones(2))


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
