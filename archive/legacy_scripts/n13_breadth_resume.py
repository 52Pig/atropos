import pandas as pd
import numpy as np
from n13_breadth_side import OUT, NAMES, src, diag, log

if __name__ == "__main__":
    for p in src.PERIODS:
        f = OUT / f"{p}.npz"
        assert src.sha(f) == f.with_suffix(".sha").read_text()
    for p in src.PERIODS:
        if p == "early":
            src.evaluate(p, OUT, NAMES)
            diag.changes(p, OUT, NAMES)
        daily = pd.read_csv(OUT / f"{p}_daily.csv")
        b = pd.read_csv(OUT / f"{p}_breadth.csv")
        np.testing.assert_equal(b.iloc[:, 0].to_numpy(), daily.day.to_numpy())
        cols = ["miss", "control"] + [n + "_500" for n in NAMES[1:]]
        g = daily[cols].groupby(pd.cut(b.breadth, [-1, 0.3, 0.7, 2], right=False), observed=True)
        report = g.mean()
        report["days"] = g.size()
        report.to_csv(OUT / f"{p}_states.csv")
        log(report.to_string())
