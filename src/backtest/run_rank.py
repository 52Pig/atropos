"""Run the Stage 2 ranking phase from the configured recall pipeline."""

from .recall_pipeline.cli import phase_main


def main() -> int:
    return phase_main("rank")


if __name__ == "__main__":
    raise SystemExit(main())
