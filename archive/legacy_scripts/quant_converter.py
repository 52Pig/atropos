"""Convert Hephaestus-Forge quant_data JSON files to daily OHLCV CSV files.

Input: D:/tool/dataset/quant_data/hs_quant_base_YYYYMMDD.json
       Each file is JSON-lines: {"STOCK_CODE": {"i": [...], "d": [minute_bars]}}
       minute_bars: [timestamp, open, high, low, close, volume, amount, ...]

Output: output_dir/STOCK_CODE.csv
        Columns: date,open,high,low,close,volume,amount,adj_factor

Usage:
    python -m market_data.quant_converter \
        --input D:/tool/dataset/quant_data \
        --output D:/tool/dataset/csv_data \
        --start 2026-01-01 \
        --end 2026-05-18
"""

import argparse
import json
import logging
import os
from collections import defaultdict
from datetime import date as DateType
from typing import Optional, Tuple

logger = logging.getLogger(__name__)


class QuantToOHLCVConverter:
    """Converts quant_data JSON files to per-stock daily OHLCV CSV files."""

    def __init__(self, input_dir: str, output_dir: str):
        self._input_dir = input_dir
        self._output_dir = output_dir
        self._buffers: dict[str, list[tuple]] = defaultdict(list)

    def convert(
        self,
        start_date: DateType,
        end_date: DateType,
        batch_write: bool = True,
    ) -> int:
        """Convert all quant data files in the date range.

        Returns total number of daily bars written.
        """
        import glob

        os.makedirs(self._output_dir, exist_ok=True)
        total_bars = 0

        files = sorted(glob.glob(os.path.join(self._input_dir, "hs_quant_base_*.json")))

        for filepath in files:
            # Extract date from filename
            basename = os.path.basename(filepath)
            date_str = basename.replace("hs_quant_base_", "").replace(".json", "")

            try:
                dt = DateType(int(date_str[:4]), int(date_str[4:6]), int(date_str[6:8]))
            except ValueError:
                continue

            if dt < start_date or dt > end_date:
                continue

            logger.info(f"Processing {date_str}...")
            bars_today = self._process_file(filepath, dt)
            total_bars += bars_today

            if batch_write and total_bars % 50000 == 0:
                self._flush_buffers()

        # Final flush
        self._flush_buffers()
        logger.info(f"Total bars written: {total_bars}")
        return total_bars

    def _process_file(self, filepath: str, dt: DateType) -> int:
        """Process a single quant data file. Returns number of bars written."""
        bars = 0

        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue

                try:
                    # Each line is: {"STOCK_CODE": {"i": [...], "d": [minute_bars]}}
                    data = json.loads(line)
                except json.JSONDecodeError:
                    continue

                for symbol, content in data.items():
                    if not isinstance(content, dict):
                        continue

                    minute_bars = content.get("d", [])
                    if not minute_bars:
                        continue

                    # Compute daily OHLCV from minute bars
                    ohlcv = self._aggregate_minutes(minute_bars)
                    if ohlcv is None:
                        continue

                    open_p, high_p, low_p, close_p, volume, amount = ohlcv
                    self._buffers[symbol].append(
                        (
                            dt.isoformat(),
                            f"{open_p:.2f}",
                            f"{high_p:.2f}",
                            f"{low_p:.2f}",
                            f"{close_p:.2f}",
                            str(volume),
                            f"{amount:.2f}",
                            "1.0",  # adj_factor
                        )
                    )
                    bars += 1

        return bars

    def _aggregate_minutes(self, minute_bars: list) -> Optional[Tuple]:
        """Aggregate minute bars into daily OHLCV.

        minute_bars: [[timestamp, open, high, low, close, volume, amount, ...], ...]

        Returns (open, high, low, close, volume, amount) or None.
        """
        if not minute_bars:
            return None

        first = minute_bars[0]
        last = minute_bars[-1]

        try:
            open_p = float(first[1])
            close_p = float(last[4])
        except (IndexError, ValueError, TypeError):
            return None

        high_p = open_p
        low_p = open_p
        total_volume = 0
        total_amount = 0.0

        for bar in minute_bars:
            try:
                h = float(bar[2])
                low = float(bar[3])
                v = int(float(bar[5])) if len(bar) > 5 else 0
                a = float(bar[6]) if len(bar) > 6 else 0.0
            except (IndexError, ValueError, TypeError):
                continue

            if h > high_p:
                high_p = h
            if low < low_p:
                low_p = low
            total_volume += v
            total_amount += a

        if total_volume <= 0:
            return None

        return (open_p, high_p, low_p, close_p, total_volume, total_amount)

    def _flush_buffers(self) -> None:
        """Write all buffered bars to CSV files."""
        if not self._buffers:
            return

        logger.info(f"Flushing {len(self._buffers)} stocks to disk...")

        for symbol, rows in self._buffers.items():
            # Sort by date
            rows.sort(key=lambda r: r[0])

            csv_path = os.path.join(self._output_dir, f"{symbol}.csv")

            # Append mode if file exists
            file_exists = os.path.exists(csv_path)
            mode = "a" if file_exists else "w"

            with open(csv_path, mode, newline="", encoding="utf-8") as f:
                if not file_exists:
                    f.write("date,open,high,low,close,volume,amount,adj_factor\n")

                for row in rows:
                    f.write(",".join(row) + "\n")

        self._buffers.clear()


def main():
    parser = argparse.ArgumentParser(description="Convert quant_data JSON to daily OHLCV CSV files")
    parser.add_argument("--input", required=True, help="quant_data directory")
    parser.add_argument("--output", required=True, help="Output directory for CSV files")
    parser.add_argument("--start", required=True, help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", required=True, help="End date (YYYY-MM-DD)")
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    start = DateType.fromisoformat(args.start)
    end = DateType.fromisoformat(args.end)

    converter = QuantToOHLCVConverter(args.input, args.output)
    total = converter.convert(start, end)

    logger.info(f"Done. {total} daily bars written to {args.output}")


if __name__ == "__main__":
    main()
