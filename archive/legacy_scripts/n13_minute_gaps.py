"""Inspect gaps without reading labels."""

import sys
import io
import hashlib
import pandas as pd
import numpy as np
import orjson
import n13_minute_phase as m
from n13_minute_phase import src

out = src.ROOT / "independent500_5540"
out.mkdir()
m.log(sys.argv)
slots = src.read(m.OUT / "plan.json")["slots"]
cache = src.read(m.OUT / "activation.json")["cache"]
for p in src.PERIODS:
    z = np.load(src.file(5518, p))
    days, sym, v = z["days"], z["symbols"], z["vol"]
    if p == "recent":
        bj = np.load(src.file("974b", p))
        col, legacy, tick = [bj[k] for k in ("allcol", "legacy", "alltickers")]
    gaps = []
    for i, day in enumerate(days):
        d = day.replace("-", "")
        f = m.OUT / f"{d}.npz"
        assert src.sha(f) == cache[d]
        with np.load(f) as a:
            ids = np.setdiff1d(np.flatnonzero(v[i] > 0), a["idx"])
        if len(ids):
            codes = sym.copy()
            if p == "recent":
                codes[col[legacy[i]]] = tick[legacy[i]]
            gaps.extend((d, sym[j], codes[j]) for j in ids)
    df = pd.DataFrame(gaps, columns=["day", "symbol", "raw"])
    df.to_csv(out / f"{p}.csv", index=False)
    m.log(
        p,
        len(df),
        df.symbol.nunique(),
        df.raw.str[-2:].value_counts().to_dict(),
        df.raw.value_counts().head().to_dict(),
    )
    rows = []
    for d in df.day.value_counts().head(5).index:
        want = set(df.raw[df.day == d])
        raw = (m.BASE / d[:4] / f"hs_quant_base_{d}.json").read_bytes()
        assert hashlib.sha256(raw).hexdigest() == np.load(m.OUT / f"{d}.npz")["sha"].item()
        full = [d + t + "00" for t in slots]
        win = set(full[10:110] + full[130:230])
        for line in io.BytesIO(raw):
            ((code, x),) = orjson.loads(line).items()
            if code not in want:
                continue
            want.remove(code)
            bars = x["d"]
            stamps = [b[0] for b in bars]
            sub = [b for b in bars if b[0] in win]
            valid = len(sub) == 200 and win.issubset(stamps)
            if valid:
                data = np.array([[b[1], b[2], b[6]] for b in sub], float)
                valid = (
                    np.isfinite(data).all()
                    and data[:, :2].min() > 0
                    and data[:, 2].min() >= 0
                    and data[:, 2].sum() > 0
                )
            rows.append(
                (d, code, len(bars), "timestamps" if stamps != full else "values", bool(valid))
            )
        rows.extend((d, c, 0, "absent", False) for c in want)
        m.log(d, len(want))
    r = pd.DataFrame(rows, columns=["day", "raw", "bars", "reason", "usable"])
    r.to_csv(out / f"{p}_probe.csv", index=False)
    m.log(r.groupby(["reason", "usable"]).size(), r.bars.value_counts().head())
