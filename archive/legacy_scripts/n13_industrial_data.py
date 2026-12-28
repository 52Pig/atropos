"""Extract SHFE historical industrial contract series for lagged research."""

import io
import json
import sys
import zipfile
from pathlib import Path
import n13_peer_partition as src
from n13_minute_phase import log
import numpy as np
import pandas as pd

OUT = src.ROOT / "independent500_5558"
CODES = ["RB", "HC", "RU", "BU"]


def parse(path, keep):
    from python_calamine import CalamineWorkbook

    table = {}
    with zipfile.ZipFile(path) as z:
        for item in z.infolist():
            if (
                item.is_dir()
                or item.filename.lower().startswith("ine")
                or not item.filename.endswith((".xls", ".xlsx"))
            ):
                continue
            assert item.file_size < 140000000
            book = CalamineWorkbook.from_filelike(io.BytesIO(z.read(item)))
            sheet = book.get_sheet_by_index(0)
            it = sheet.iter_rows()
            head = [next(it) for _ in range(3)][2]
            offset = head.index("合约")
            head = head[offset:]
            assert head[1] in ("日期", "交易日期") and [head[j] for j in (3, 8, 11, 13)] == [
                "前结算",
                "结算价",
                "成交量",
                "持仓量",
            ]
            code = ""
            for row in it:
                row = row[offset:]
                if str(row[0]).strip():
                    code = str(row[0]).strip().upper()
                elif not str(row[1]).strip():
                    code = ""
                if len(code) != 6 or code[:2] not in CODES or not code[2:].isdigit():
                    continue
                d = keep.get(str(row[1]).split(".")[0].strip())
                if not d:
                    continue
                mat = int(code[2:])
                delta = (mat // 100 - int(d[2:4])) * 12 + mat % 100 - int(d[5:7])
                if delta < 2:
                    continue
                vals = [row[j] for j in (3, 8, 11, 13)]
                if "" in vals:
                    continue
                prev, close, vol, oi = map(float, vals)
                if vol < 10 or min(prev, close, oi) <= 0:
                    continue
                assert np.isfinite([prev, close, vol, oi]).all()
                series = table.setdefault((d, code[:2]), {})
                assert mat not in series
                series[mat] = (prev, close, vol, oi)
            del it, sheet, book
    return table


def extract(days, table):
    out = []
    for d in days:
        series = [table.get((d, c), {}) for c in CODES]
        common = series[0].keys() & series[1].keys()
        pair = max(
            common, key=lambda j: (min(series[0][j][-1], series[1][j][-1]), -j), default=None
        )
        mats = [pair, pair] + [
            max(t, key=lambda j: (t[j][-1], -j), default=None) for t in series[2:]
        ]
        for c, m, t in zip(CODES, mats, series, strict=True):
            if m is not None:
                a, b, v, oi = t[m]
                out.append((d, c, m, a, b, v, oi, np.log(b / a)))
    return pd.DataFrame(
        out, columns="day code maturity previous settle volume interest change".split()
    )


def main():
    log(sys.argv)
    OUT.mkdir()
    lib = src.ROOT / "independent500_5317/libs"
    sys.path.insert(0, str(lib))
    sources = src.read(src.ROOT / "independent500_5322/sources.json")
    parts = {}
    for p in src.PERIODS:
        f = src.file(5353, p)
        assert src.sha(f) == src.audit(p)[1]
        parts[p] = np.load(f)["days"]
    keep = {d.replace("-", ""): d for d in np.concatenate(list(parts.values()))}
    assert len(keep) == 2420
    config = dict(
        script=src.sha(Path(__file__)),
        reader=src.sha(next(lib.rglob("*.pyd"))),
        sources=sources,
        codes=CODES,
        cutoff="T-1",
    )
    (OUT / "plan.json").write_text(json.dumps(config, indent=2))
    table = {}
    for y in range(2016, 2026):
        path = src.file(5316 if y <= 2023 else 5319, "recent").parent / f"{y}.zip"
        assert src.sha(path) == sources[path.name][0]
        rows = parse(path, keep)
        assert not (table.keys() & rows.keys())
        table.update(rows)
        log(y, len(rows))
    for p, days in parts.items():
        frame = extract(days, table)
        frame.to_csv(OUT / f"{p}.csv", index=False)

        def panel(col):
            return (
                frame.pivot(index="day", columns="code", values=col)
                .reindex(index=days, columns=CODES)
                .to_numpy(dtype=float)
            )

        mat = panel("maturity")
        same = mat[1:] == mat[:-1]
        error = np.abs(panel("previous")[1:] - panel("settle")[:-1])
        log(
            p,
            "available",
            np.isfinite(mat).sum(0),
            "same",
            same.sum(0),
            "mismatch",
            ((error > 1e-8) & same).sum(0),
        )
        assert np.array_equal(mat[:, 0], mat[:, 1], equal_nan=True)
        f = OUT / f"{p}.npz"
        np.savez(f, days=days, mat=mat, change=panel("change"), same=same, error=error)
        f.with_suffix(".sha").write_text(src.sha(f))


if __name__ == "__main__":
    main()
