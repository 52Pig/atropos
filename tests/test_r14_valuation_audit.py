import gzip
import json
from datetime import date

from backtest.recall_pipeline.r14_valuation_audit import audit_valuation_inputs


def test_r14_audit_reports_coverage_without_labels(tmp_path):
    source = tmp_path / "reference"
    source.mkdir()
    with gzip.open(source / "20210104.jsonl.gz", "wt", encoding="utf-8") as stream:
        stream.write(
            json.dumps(
                {
                    "data": {
                        "trade_date": "20210104",
                        "secu_code": "000001.SZ",
                        "observed_at": "2026-11-23T00:00:00+08:00",
                        "non_limited_a_market_cap_cny": 1.0,
                        "total_market_cap_cny": 2.0,
                        "pe_ttm": 10.0,
                        "pb_mrq": 1.0,
                    }
                }
            )
            + "\n"
        )
        stream.write(
            json.dumps(
                {
                    "data": {
                        "trade_date": "20210104",
                        "secu_code": "000002.SZ",
                        "observed_at": "2026-11-23T00:00:00+08:00",
                        "non_limited_a_market_cap_cny": 3.0,
                        "total_market_cap_cny": 4.0,
                        "pe_ttm": -1.0,
                        "pb_mrq": 0.0,
                    }
                }
            )
            + "\n"
        )
    result = audit_valuation_inputs(source, date(2021, 1, 1), date(2021, 1, 5), tmp_path / "out")
    assert result["row_count"] == 2
    assert result["fields"]["pb_mrq"]["positive"] == 1
    assert result["provider_revision_history_verified"] is False
    assert result["labels_read"] is False
    assert result["candidates_generated"] is False
