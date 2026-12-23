import json

from backtest.recall_pipeline.r12_news_archive import audit_news


def test_archive_audit_uses_published_time_and_rejects_unmapped(tmp_path):
    day = tmp_path / "2021"
    day.mkdir()
    records = [
        {
            "source": "sina",
            "event_id": "e1",
            "story_key": "story-1",
            "published_at": "2021-01-04T10:00:00+08:00",
            "first_seen_at": "2026-01-01T00:00:00+08:00",
            "related_symbols": [],
        },
        {
            "source": "sina",
            "event_id": "e2",
            "story_key": "story-1",
            "published_at": "2021-01-04T10:00:00+08:00",
            "related_symbols": [],
        },
        {
            "source": "sina",
            "event_id": "e3",
            "story_key": "story-3",
            "published_at": "2026-01-04T10:00:00+08:00",
            "related_symbols": ["000001.SZ"],
        },
    ]
    (day / "news_20210104.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records), encoding="utf-8"
    )

    result = audit_news(tmp_path, "2021-01-01", "2021-12-31")

    assert result["raw_records"] == 2
    assert result["unique_events"] == 1
    assert result["duplicate_records"] == 1
    assert result["mapped_events"] == 0
    assert result["first_seen_is_production_only"] is True
