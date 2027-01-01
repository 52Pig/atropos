"""Command-line interface for the recall, ranking, and portfolio pipeline."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from .baseline_catalog import validate_baseline_catalog
from .config import RecallPipelineConfig
from .pipeline import RecallPipelineRunner
from .storage import ArtifactManifest


def build_parser(phase: str | None = None) -> argparse.ArgumentParser:
    phase_description = {
        "recall": "Run the Atropos recall phase (Stage 1)",
        "rank": "Run the Atropos ranking phase (Stage 2)",
        "portfolio": "Run the Atropos portfolio phase (Stage 3)",
    }
    parser = argparse.ArgumentParser(
        description=phase_description.get(
            phase, "Run Atropos recall, ranking, and portfolio phases"
        )
    )
    if phase is None:
        parser.add_argument(
            "phase",
            choices=(
                "recall",
                "rank",
                "portfolio",
                "all",
                "status",
                "review",
                "daily-freeze",
                "daily-evaluate",
                "baseline-check",
                "rank-pool",
                "r24-audit",
                "fusion",
                "fusion-compare",
                "fusion-holdings",
                "fusion-review",
                "fusion-verify",
                "fusion-diagnose",
                "fusion-evaluate",
            ),
        )
        parser.add_argument(
            "--rank-build", type=Path, help="Explicit quant_etl build for rank-pool"
        )
        mode = parser.add_mutually_exclusive_group()
        mode.add_argument(
            "--audit-targets",
            type=Path,
            help="Read-only frozen pool identity audit against a v2 directory",
        )
        mode.add_argument(
            "--verify-pool",
            action="store_true",
            help="Compare the frozen research pool without replacing it",
        )
        parser.add_argument("--evaluation-dir", type=Path, help="v1.7 review input directory")
    if phase is None:
        parser.add_argument("--manifest", type=Path, help="Frozen fusion batch manifest")
        parser.add_argument("--dataset", type=Path, help="Mature v2 dataset manifest")
    if phase is None:
        parser.add_argument("--routes", type=Path, nargs="+")
        parser.add_argument("--daily-run", type=Path)
    parser.add_argument("--config", "-c", required=True, help="Recall pipeline JSON configuration")
    parser.add_argument("--force", action="store_true", help="Rebuild the selected phase outputs")
    parser.add_argument("--verbose", "-v", action="store_true", help="Enable debug logging")
    return parser


def main(argv=None, phase: str | None = None) -> int:
    parser = build_parser(phase)
    args = parser.parse_args(argv)
    if phase is None:
        if (args.manifest or args.dataset) and not args.phase.startswith("fusion"):
            parser.error("Fusion inputs require a fusion phase")
        if args.phase == "rank-pool":
            if args.force or not args.rank_build or args.evaluation_dir:
                parser.error(
                    "rank-pool requires --rank-build and forbids --force or --evaluation-dir"
                )
        elif args.rank_build or args.verify_pool or args.audit_targets:
            parser.error("Ranking options require rank-pool")
    if phase is None and args.phase in ("daily-freeze", "daily-evaluate"):
        from .daily_routes import evaluate, run_daily

        if args.phase == "daily-freeze" and args.routes:
            run_daily(args.routes, Path(args.config))
        elif args.phase == "daily-evaluate" and args.daily_run:
            if (
                RecallPipelineConfig.from_json(args.config).pipeline_id
                != args.daily_run.parent.name
            ):
                parser.error("Mismatched daily run")
            print(evaluate(args.daily_run))
        else:
            parser.error("Specify --routes for freeze or --daily-run for evaluation")
        return 0
    if phase is None and args.phase.startswith("fusion"):
        from recall_fusion.pipeline import build_pool, verify_pool

        if (
            args.force
            or args.evaluation_dir
            or bool(args.dataset) != (args.phase in ("fusion-evaluate", "fusion-review"))
            or bool(args.manifest)
            != (args.phase not in ("fusion", "fusion-compare", "fusion-holdings", "fusion-review"))
        ):
            parser.error(
                "fusion-review requires config and dataset, verify requires manifest, evaluate requires manifest and dataset"
            )
        if args.phase == "fusion-review":
            from .fusion_report import export_target_review

            print(export_target_review(Path(args.config), args.dataset))
        elif args.phase == "fusion-holdings":
            from recall_fusion.pipeline import export_holdings

            print(export_holdings(Path(args.config)))
        elif args.phase == "fusion-compare":
            from .fusion_report import compare_rounds

            print(compare_rounds(Path(args.config)))
        elif args.phase == "fusion":
            print(build_pool(Path(args.config), validate_baseline_catalog))
        elif args.phase == "fusion-diagnose":
            from .fusion_report import freeze

            print(freeze(Path(args.config), args.manifest))
        elif args.phase == "fusion-verify":
            print(verify_pool(Path(args.config), args.manifest))
        else:
            from .fusion_report import evaluate

            print(evaluate(Path(args.config), args.manifest, args.dataset))
        return 0
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    try:
        if phase is None and args.phase == "review":
            from .route_review import export_review

            if not args.evaluation_dir:
                raise ValueError("review requires --evaluation-dir")
            print(export_review(args.evaluation_dir, Path(args.config)))
            return 0
        config = RecallPipelineConfig.from_json(args.config)
        selected_phase = phase or args.phase
        if selected_phase == "rank-pool":
            from ..rank_output import replay_pool

            result = replay_pool(
                config, Path(args.config), args.rank_build, args.verify_pool, args.audit_targets
            )
            print(json.dumps(result, indent=2))
            return (
                1
                if result["alignment"].get("unmapped") or result["alignment"].get("outside_roster")
                else 0
            )
        if selected_phase == "baseline-check":
            if not config.baseline_catalog_root:
                raise ValueError("baseline_catalog_root is required for baseline validation")
            result = validate_baseline_catalog(
                config.baseline_catalog_root, config.start_date, config.end_date, config.factors
            )
            print(json.dumps(result, indent=2, ensure_ascii=False))
            return 0
        runner = RecallPipelineRunner(config)
        if selected_phase == "r24-audit":
            from .r24_diffusion_audit import audit_market_diffusion

            result = audit_market_diffusion(runner)
        elif selected_phase == "recall":
            result = runner.run_recall(force=args.force)
        elif selected_phase == "rank":
            result = runner.run_rank(force=args.force)
        elif selected_phase == "portfolio":
            result = runner.run_portfolio(force=args.force)
        elif selected_phase == "all":
            result = runner.run_all(force=args.force)
        else:
            result = _stage_status(runner)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    except Exception as exc:
        logging.getLogger(__name__).error("%s", exc, exc_info=args.verbose)
        return 1


def phase_main(phase: str) -> int:
    return main(sys.argv[1:], phase=phase)


def _stage_status(runner: RecallPipelineRunner) -> dict:
    result = {"run_id": runner.run_id, "run_root": str(runner.run_root), "phases": {}}
    for phase, stage in (("recall", "stage1"), ("rank", "stage2"), ("portfolio", "stage3")):
        stage_root = runner._stage_root(stage)
        try:
            manifest = ArtifactManifest.verify(stage_root, stage)
        except FileNotFoundError:
            result["phases"][phase] = {"status": "missing"}
        except ValueError as exc:
            result["phases"][phase] = {"status": "invalid", "error": str(exc)}
        else:
            result["phases"][phase] = {
                "status": "complete",
                "manifest": str(stage_root / "manifest.json"),
                "output_count": len(manifest.get("outputs", {})),
            }
    return result


if __name__ == "__main__":
    sys.exit(main())
