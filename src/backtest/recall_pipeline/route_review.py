"""Validate the v1.7 exploration tables and export a comparable route scorecard."""

import csv
import io
import json
from pathlib import Path

from .storage import sha256_file


def _json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _rows(path, fields):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != fields:
            raise ValueError(f"{path.name}: expected columns in order {fields}")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"{path.name}: malformed row {reader.line_num}")
            yield row


def _validate_baseline(config, manifest):
    factors = config["recall_pipeline"]["factors"]
    required = sorted(f["name"] for f in factors if f.get("status") == "published")
    actual = sorted(manifest["methodology"].get("explicit_baseline_routes") or [])
    if (
        not required
        or actual != required
        or set(required).intersection(manifest["selected_strategies"])
    ):
        raise ValueError(f"Expected published baseline {required}, got {actual}")
    return required


def export_review(root: Path, config_path: Path) -> Path:
    schema = _json(Path(__file__).resolve().parents[3] / "config/recall_report_v1_7.json")
    manifest = _json(root / "manifest.json")
    baseline = _validate_baseline(_json(config_path), manifest)
    method = manifest["methodology"]
    if (
        manifest["status"] != "complete"
        or manifest["dataset_version"] != "v2"
        or method["candidate_top_k"] != 100
        or sorted(method["budgets"]) != [100, 200, 300, 500]
    ):
        raise ValueError("Expected completed v2 evaluation, K=100, budgets 100/200/300/500")
    quality = _json(root / "b500_daily_metrics.json")
    for key in ("run_id", "dataset_version", "recall_manifest_sha256", "dataset_manifest_sha256"):
        if not manifest.get(key) or manifest[key] != quality[key]:
            raise ValueError(f"Quality and incremental evaluations disagree on {key}")
    routes = manifest["selected_strategies"]
    if (
        quality["cap"] != 500
        or sorted(quality["baseline_routes"] or []) != baseline
        or sorted(quality["added_routes"] or []) != sorted(routes)
    ):
        raise ValueError("Inconsistent route sets or cap")
    tables = {}
    for name, fields in schema.items():
        if name == "route_review.csv":
            continue
        path = root / name
        if (
            name == "event_cluster_stability.csv"
            and not manifest.get("event_clusters_sha256")
            and not path.exists()
        ):
            tables[name] = []
            continue
        if name != "b500_daily_metrics.csv" and manifest["outputs"].get(name) != sha256_file(path):
            raise ValueError(f"Unverified file {name}")
        tables[name] = list(_rows(path, fields))
    quality_days = {}
    for x in tables["b500_daily_metrics.csv"]:
        key = x["combination"], x["date"]
        if key in quality_days:
            raise ValueError(f"Duplicate quality day {key}")
        quality_days[key] = x
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(schema["route_review.csv"])
    days = manifest["mature_signal_days"]
    if not routes or not days:
        raise ValueError("Empty comparison")
    for route in routes:
        daily = [
            x
            for x in tables["natural_increment_daily.csv"]
            if x["scope"] == "baseline_routes" and x["added_routes"] == route
        ]
        if len(daily) != days or len({x["signal_date"] for x in daily}) != days:
            raise ValueError(f"Missing or duplicate dates for {route}")
        comparison = daily[0]["comparison"]
        fixed_daily = {
            (row["signal_date"], row["budget"]): row
            for row in tables["fixed_budget_daily.csv"]
            if row["comparison"] == comparison
        }
        if len(fixed_daily) != 4 * days:
            raise ValueError("Missing daily fixed-budget comparisons")
        for x in daily:
            if sorted(x["baseline_routes"].split("|")) != baseline or x["comparison"] != comparison:
                raise ValueError("Baseline changed within comparison")
            for group, prefix in [
                ("baseline_only", "baseline"),
                ("baseline_plus_" + route, "augmented"),
            ]:
                y = quality_days[group, x["signal_date"]]
                capped = fixed_daily[x["signal_date"], "500"]
                if (y["candidates"], y["hits"], y["targets"]) != (
                    capped[prefix + "_evaluable"],
                    capped[prefix + "_hits"],
                    capped["valid_targets"],
                ):
                    raise ValueError(f"Denominator or hits mismatch {group} {x['signal_date']}")
            if ("route_only_" + route, x["signal_date"]) not in quality_days:
                raise ValueError("Missing single-route comparison")

        def selected(name):
            return [row for row in tables[name + ".csv"] if row["comparison"] == comparison]

        summary = selected("summary")
        if sorted(x["budget"] for x in summary) != ["", "100", "200", "300", "500"]:
            raise ValueError(f"Incomplete budget panel for {route}")
        s = next(x for x in summary if not x["budget"])
        fixed = next(x for x in summary if x["budget"] == "500")
        windows = [
            float(x["mean_random_recall_advantage"])
            for x in selected("rolling_stability")
            if not x["budget"] and x["mean_random_recall_advantage"]
        ]
        clusters = [
            float(x["leave_cluster_out_random_recall_advantage"])
            for x in selected("event_cluster_stability")
            if x["leave_cluster_out_random_recall_advantage"]
        ]
        metrics = quality["summaries"]
        pair = [metrics["baseline_only"], metrics["baseline_plus_" + route]]
        writer.writerow(
            [
                "1.7",
                manifest["run_id"],
                manifest["evaluation_id"],
                "v2",
                "|".join(baseline),
                route,
                500,
                days,
                *(
                    v[k]
                    for k in (
                        "mean_candidates",
                        "mean_precision",
                        "mean_recall",
                        "mean_f1",
                        "mean_return_5d",
                    )
                    for v in pair
                ),
                *(
                    s[k]
                    for k in (
                        "mean_random_sample_count",
                        "mean_unique_precision",
                        "mean_unique_lift",
                        "mean_unique_target_hits_added",
                        "mean_random_expected_hits",
                        "mean_random_hit_advantage",
                        "random_hit_advantage_lower_95",
                        "random_hit_advantage_upper_95",
                        "mean",
                        "mean_random_recall_advantage",
                        "random_recall_advantage_lower_95",
                        "random_recall_advantage_upper_95",
                    )
                ),
                *(
                    fixed[k]
                    for k in (
                        "observations",
                        "mean_net_target_hits",
                        "mean",
                        "lower_95",
                        "upper_95",
                    )
                ),
                len(windows),
                sum(x > 0 for x in windows),
                min(windows, default=None),
                len(clusters),
                min(clusters, default=None),
            ]
        )
    path = root / "route_review.csv"
    content = output.getvalue().encode("utf-8-sig")
    if path.exists() and path.read_bytes() == content:
        return path
    with path.open("xb") as stream:
        stream.write(content)
    return path
