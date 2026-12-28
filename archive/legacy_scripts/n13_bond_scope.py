"""Retrospective coverage limits only. No symbol lists are exported."""

from pathlib import Path
import csv
import json
import os
import sys
import time
import numpy as np
import pandas as pd

from n13_peer_partition import ROOT, PERIODS, sha, read, file

OUT = ROOT / "independent500_5523"


def dates(path):
    assert path.stat().st_size % 32 == 0
    x = np.fromfile(path, dtype="<i4")[::8]
    assert np.all(np.diff(x) > 0)
    return x


def source_audit(root):
    mapping = root / "T0002/hq_cache/speckzzdata.txt"
    cal = root / "vipdoc/sh/lday/sh000001.day"
    fs = sorted(
        f
        for code in ["sh11", "sz12"]
        for f in (root / "vipdoc" / code[:2] / "lday").glob(code + "*.day")
    )
    assert fs
    cfg = dict(
        diagnostic_only=True,
        code=sha(Path(__file__)),
        inputs={str(f.relative_to(root)): sha(f) for f in [mapping, cal, *fs]},
        periods={p: [sha(file(k, p)) for k in [5518, 4310]] for p in PERIODS},
    )
    (OUT / "plan.json").write_text(json.dumps(cfg, indent=2))
    ix = dates(cal)
    link = {}
    for row in csv.reader(mapping.read_text(encoding="gbk").splitlines()):
        if row[0] in ("0", "1"):
            code = ("sh" if row[0] == "1" else "sz") + row[1]
            assert code not in link
            link[code] = row[2]
    seen = np.zeros((len(ix), len(fs)), bool)
    for j, f in enumerate(fs):
        days = dates(f)
        inside = days[(days >= ix[0]) & (days <= ix[-1])]
        assert np.isin(inside, ix).all()
        seen[:, j] = np.isin(ix, inside)
    assert all(sha(root / k) == v for k, v in cfg["inputs"].items())
    print(
        "files, links, matched files",
        len(fs),
        len(link),
        sum(f.stem in link for f in fs),
        flush=True,
    )
    return ix, seen, [link.get(f.stem, "") for f in fs]


def report(p, ix, seen, stock):
    z = file(5518, p)
    assert sha(z) == z.with_suffix(".sha").read_text()
    a = np.load(z)
    days, sym = a["days"], a["symbols"]
    idx = np.searchsorted(ix, np.char.replace(days, "-", "").astype(int))
    assert (
        idx.min() >= 19
        and np.array_equal(ix[idx], np.char.replace(days, "-", "").astype(int))
        and np.all(np.diff(idx) == 1)
    )
    ref = file(4310, p)
    assert sha(ref) == read(ref.with_suffix(".json"))[0]
    b = np.load(ref)
    assert np.array_equal(days, b["days"])
    ctrl = b["orders"][:, read(ref.parent / "plan.json")["names"].index("steadyTilt")]
    assert (
        ctrl.shape == (len(days), 500) and (np.diff(np.sort(ctrl.astype(int), 1), axis=1) > 0).all()
    )
    assert not a["blocked"][np.arange(len(days))[:, None], ctrl].any()
    h = ROOT / "independent500_10" / p / "history.npz"
    assert sha(h) == read(h.with_suffix(".json"))["digest"]
    y, m = [np.load(h)[k] for k in ("label", "miss")]
    target = y == 1
    assert (target.sum(1) == m).all()
    hit = target[np.arange(len(days))[:, None], ctrl].sum(1)
    target[np.arange(len(days))[:, None], ctrl] = False
    lookup = {s: i for i, s in enumerate(sym)}
    keys = np.array([lookup.get(s, -1) for s in stock])
    for w in [1, 20]:
        rows = []
        for i, t in enumerate(idx):
            k = keys[seen[t - w + 1 : t + 1].any(0)]
            known = np.unique(k[k >= 0])
            unknown = (k < 0).sum()
            extra = target[i, known].sum()
            rows.append([len(k), len(known), unknown, extra])
        df = pd.DataFrame(rows, columns=["bonds", "stocks", "unknown", "outside_hits"], index=days)
        denom = np.where(m > 0, m, np.nan)
        df["miss"] = m
        df["control"] = hit / denom
        df["quantity_limit"] = np.minimum(np.minimum(hit + df.bonds, m), 500) / denom
        df["snapshot_diagnostic"] = (
            np.minimum(np.minimum(hit + df.outside_hits + df.unknown, m), 500) / denom
        )
        assert (df.quantity_limit.dropna() >= df.snapshot_diagnostic.dropna()).all()
        df.to_csv(OUT / f"{p}_{w}.csv")
        annual = df.groupby(df.index.str[:4]).mean()
        annual.to_csv(OUT / f"{p}_{w}_annual.csv")
        print(p, w, df.mean().round(6).to_dict(), flush=True)


if __name__ == "__main__":
    print(os.getpid(), sys.argv, time.ctime(), flush=True)
    OUT.mkdir()
    src = source_audit(Path(sys.argv[1]))
    for p in PERIODS:
        report(p, *src)
