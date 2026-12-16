"""Run the Stage 3 portfolio phase from the configured recall pipeline."""

from .recall_pipeline.cli import phase_main


def main() -> int:
    return phase_main("portfolio")


if __name__ == "__main__":
    raise SystemExit(main())
