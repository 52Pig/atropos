import hashlib
import json

import numpy as np
import pytest

from recall.recall_n14_genetic_programming import GeneticProgramming


@pytest.mark.parametrize("key", ["gp", "genetic_programming"])
def test_frozen_names_year_and_rejected_control(tmp_path, key):
    folder = tmp_path / "2025"
    folder.mkdir()

    def save(file, data):
        payload = json.dumps(data).encode()
        file.write_bytes(payload)
        return hashlib.sha256(payload).hexdigest()

    arms = {
        key: {"tree": ["rank", ["x"]], "passed": True},
        "random": {"tree": ["neg", ["x"]], "passed": False},
    }
    save(
        folder / "handoff.json",
        {
            "year": 2025,
            "reference_day": "2024-01-02",
            "arms": arms,
            "selection": save(folder / "selected.json", arms),
            "attempts": save(folder / "attempts.jsonl", {}),
            "freeze": save(tmp_path / "freeze.json", {"status": "research_only"}),
        },
    )
    model = GeneticProgramming(tmp_path, 2025)
    data = {"x": [2, 2, 1]}
    result = model.predict("2025-01-02", data)
    np.testing.assert_allclose(result["genetic_programming"], [2.5 / 3, 2.5 / 3, 1 / 3])
    assert result["random"].size == 0
    with pytest.raises(ValueError, match="year"):
        model.predict("2024-12-31", data)
    save(folder / "selected.json", {})
    with pytest.raises(ValueError, match="fingerprint"):
        GeneticProgramming(tmp_path, 2025)
