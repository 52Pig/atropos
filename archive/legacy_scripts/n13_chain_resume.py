"""Resume from the two frozen lists after the log column error."""

from n13_range_chain import OUT, NAMES, src, diag, log, pd, np
import n13_range_chain as model
from pathlib import Path

if __name__ == "__main__":
    assert src.read(OUT / "plan.json")["script"] == src.sha(Path(model.__file__))
    for p in src.PERIODS:
        f = OUT / f"{p}.npz"
        assert src.sha(f) == f.with_suffix(".sha").read_text()
    for p in src.PERIODS:
        src.evaluate(p, OUT, NAMES)
        diag.changes(p, OUT, NAMES)

        df = pd.read_csv(OUT / f"{p}_daily.csv")
        assert df.miss.min() > 0
        groups = pd.cut(df.miss, [0, 250, 500, 1000, np.inf])
        tab = df.groupby(groups, observed=True)[["control"] + [n + "_500" for n in NAMES]].mean()
        tab["days"] = groups.value_counts()
        tab.to_csv(OUT / f"{p}_bands_miss.csv")
        log(p, tab[["days", "control", "chain_500"]].to_string())

    import n13_run_audit as qa

    qa.SCRIPTS = {5662: Path(model.__file__).name}
    qa.OUT = OUT / "audit"
    qa.OUT.mkdir()
    for p in src.PERIODS:
        qa.verify(p)
