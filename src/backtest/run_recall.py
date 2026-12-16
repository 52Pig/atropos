"""Run the Stage 1 recall phase from the configured recall pipeline."""

from .recall_pipeline.cli import phase_main


def main() -> int:
    return phase_main("recall")


if __name__ == "__main__":
    raise SystemExit(main())
