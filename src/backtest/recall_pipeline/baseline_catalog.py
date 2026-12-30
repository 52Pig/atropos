"""Validate independently frozen recall-route candidates for research runs."""

from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path
from typing import Any

from recall.combine import normalize_recall_release


class BaselineCatalogError(ValueError):
    """Raised when a registered baseline route cannot be replayed."""


def published_route_specs(factors: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return published route declarations in configuration order."""
    specs = map(normalize_recall_release, factors)
    return [factor for factor in specs if factor.get("status") == "published"]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_baseline_catalog(
    catalog_root: str | Path,
    start_date: date,
    end_date: date,
    published_factors: list[dict[str, Any]],
) -> dict[str, Any]:
    """Validate all published routes without regenerating any candidates.

    The catalog stores each route under ``routes/<route>/`` and keeps a
    ``route_manifest.json`` beside that route's holdings. A missing route,
    manifest, day file, or checksum is a hard error for a comparison run.
    """
    root = Path(catalog_root).expanduser().resolve()
    catalog_path = root / "catalog.json"
    if not catalog_path.is_file():
        raise BaselineCatalogError(f"Baseline catalog is missing: {catalog_path}")
    catalog = json.loads(catalog_path.read_text(encoding="utf-8-sig"))
    routes = catalog.get("routes")
    if not isinstance(routes, dict):
        raise BaselineCatalogError(f"Baseline catalog routes must be an object: {catalog_path}")
    if start_date > end_date:
        raise BaselineCatalogError("Invalid baseline date range")
    first, last = start_date.strftime("%Y%m%d"), end_date.strftime("%Y%m%d")
    missing_routes: list[str] = []
    invalid_routes: dict[str, list[str]] = {}
    checked: dict[str, Any] = {}
    canonical_days: set[str] | None = None
    source_path = root / "source_manifest.json"
    if source_path.is_file():
        source = json.loads(source_path.read_bytes())
        if not isinstance(source.get("files"), dict):
            raise BaselineCatalogError("Invalid source_manifest calendar")
        canonical_days = {day for day in source["files"] if first <= day <= last}
    for factor in published_route_specs(published_factors):
        route = str(factor.get("name", "")).strip()
        declaration = routes.get(route)
        errors: list[str] = []
        if not isinstance(declaration, dict):
            missing_routes.append(route)
            invalid_routes[route] = ["route is not registered in catalog.json"]
            continue
        route_root = root / str(declaration.get("path", f"routes/{route}"))
        manifest_path = route_root / "route_manifest.json"
        if not manifest_path.is_file():
            errors.append(f"missing route_manifest.json: {manifest_path}")
        else:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
            if manifest.get("route_name") != route:
                errors.append("route_manifest route_name mismatch")
            if manifest.get("status") != factor.get("status"):
                errors.append("route_manifest status does not match configuration")
            if factor.get("version") and manifest.get("route_version") != factor.get("version"):
                errors.append("route_manifest route_version does not match configuration")
            model_hash = factor.get("params", {}).get("model_sha256")
            if model_hash and model_hash != manifest.get("model_sha256"):
                errors.append("route_manifest model fingerprint mismatch")
            holdings_root = route_root / "holdings"
            records = manifest.get("files", {})
            if not isinstance(records, dict):
                errors.append("route_manifest files must be an object")
                records = {}
            manifest_days = {str(name)[:-4] for name in records if str(name).endswith(".csv")}
            in_period = {day for day in manifest_days if first <= day <= last}
            if not in_period:
                errors.append("no signal dates in requested period")
            if any(len(day) != 8 or not day.isdigit() for day in manifest_days) or len(
                manifest_days
            ) != len(records):
                errors.append("unexpected route_manifest filename")
            if manifest.get("signal_days", len(manifest_days)) != len(manifest_days):
                errors.append("route_manifest signal_days mismatch")
            if canonical_days is None:
                canonical_days = in_period
            elif in_period != canonical_days:
                errors.append("route does not cover the expected baseline signal dates")
            declared_days = declaration.get("signal_days", manifest.get("signal_days"))
            if declared_days is not None and int(declared_days) != len(manifest_days):
                errors.append("catalog signal_days does not match route_manifest files")
            for day_key in sorted(in_period):
                relative = f"{day_key}.csv"
                candidate_path = holdings_root / relative
                if not candidate_path.is_file():
                    errors.append(f"{route}: missing {relative}")
                    continue
                expected_hash = records.get(relative)
                if not expected_hash:
                    errors.append(f"{route}: missing hash for {relative}")
                elif _sha256(candidate_path) != expected_hash:
                    errors.append(f"{route}: checksum mismatch for {relative}")
            if holdings_root.is_dir():
                physical_days = {
                    path.stem for path in holdings_root.glob("*.csv") if first <= path.stem <= last
                }
                if physical_days != in_period:
                    errors.append("holdings files do not match route_manifest files")
            checked[route] = {
                "path": str(route_root),
                "version": manifest.get("route_version"),
                "status": manifest.get("status"),
                "signal_days": len(in_period),
            }
        if errors:
            invalid_routes[route] = errors
    if missing_routes or invalid_routes:
        detail = {"missing_routes": missing_routes, "invalid_routes": invalid_routes}
        raise BaselineCatalogError(json.dumps(detail, ensure_ascii=False, indent=2))
    return {
        "catalog_root": str(root),
        "period": [start_date.isoformat(), end_date.isoformat()],
        "routes": checked,
        "status": "validated",
    }
