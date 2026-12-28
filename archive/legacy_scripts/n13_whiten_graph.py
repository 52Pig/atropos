"""Rolling links using lagged daily paths, with no label dependencies."""

# ruff: noqa: E402 -- set BLAS thread limits before importing numpy
import os

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import json
import sys
from pathlib import Path
import numpy as np
import n13_peer_partition as src
from n13_minute_phase import log

OUT = src.ROOT / "independent500_5548"


def normalized(a):
    return a / np.maximum(1e-15, np.linalg.norm(a, axis=0))


def links(r, sym, check):
    assert len(r) == 55
    valid = np.isfinite(r).sum(0) >= 50
    x = r - np.nanmedian(r[:, valid], axis=1, keepdims=True)
    x = np.where(np.isfinite(x), x, 0)
    x -= x.mean(0)
    idx = np.flatnonzero(valid & (np.linalg.norm(x, axis=0) > 1e-8))
    idx = idx[np.argsort(sym[idx])]
    x = normalized(x[:, idx])
    gram = x @ x.T
    lam = np.trace(gram) / 550
    vals, u = np.linalg.eigh(gram)
    whiten = normalized((u.T @ x) / np.sqrt(vals[:, None] + lam))
    out = np.full((2, len(sym), 16), -1, np.int32)
    for k, z in enumerate((whiten, x)):
        for start in range(0, len(idx), 512):
            col = np.arange(start, min(start + 512, len(idx)))
            score = z[:, col].T @ z
            score[np.arange(len(col)), col] = -np.inf
            best = np.argpartition(-score, 16, axis=1)[:, :17]
            val = np.take_along_axis(score, best, axis=1)
            best = np.take_along_axis(best, np.lexsort((best, -val)), axis=1)
            val = np.take_along_axis(score, best, axis=1)
            for row in np.flatnonzero(val[:, 15] == val[:, 16]):
                best[row] = np.argsort(-score[row], kind="stable")[:17]
            out[k, idx[col]] = idx[best[:, :16]]
        if check:
            sample = np.linspace(0, len(idx) - 1, 25, dtype=int)
            inv = np.linalg.solve(gram + lam * np.eye(len(gram)), x) if k == 0 else x
            scale = np.sqrt((x * inv).sum(0))
            direct = (x[:, sample].T @ inv) / scale[sample, None] / scale[None, :]
            direct[np.arange(len(sample)), sample] = -np.inf
            chosen = np.searchsorted(sym[idx], sym[out[k, idx[sample]]])
            np.testing.assert_allclose(
                np.take_along_axis(direct, chosen, axis=1),
                np.sort(direct, axis=1)[:, -16:][:, ::-1],
                atol=1e-10,
            )
    assert not (out == np.arange(len(sym))[None, :, None]).any()
    return out


def price(p):
    panel = np.load(src.ROOT / src.PERIODS[p])
    data = panel["data"]
    if p == "recent":
        bj = np.load(src.file("974b", p))
        data[61:, bj["allcol"], :7] = bj["combined"]
    with np.errstate(divide="ignore", invalid="ignore"):
        adj = data[:, :, 3].astype(float) * data[:, :, 6]
        r = np.diff(np.log(np.where((data[:, :, 4] > 0) & (adj > 0), adj, np.nan)), axis=0)
    return panel["days"], panel["symbols"], r


if __name__ == "__main__":
    log(sys.argv)
    OUT.mkdir()
    inputs = {p: src.audit(p) for p in src.PERIODS}
    (OUT / "plan.json").write_text(
        json.dumps(
            dict(script=src.sha(Path(__file__)), inputs=inputs, window=55, step=20, neighbors=16)
        )
    )
    for p in src.PERIODS:
        days, sym, r = price(p)
        assert len(r) == len(days) + 60
        graphs = []
        for i in range(0, len(days), 20):
            if i % 100 == 0:
                log(p, i, days[i])
            graphs.append(links(r[i : i + 55], sym, i in (0, 400, 900)))
        f = OUT / f"{p}.npz"
        np.savez(f, days=days, symbols=sym, links=np.stack(graphs))
        f.with_suffix(".sha").write_text(src.sha(f))
        log(p, "done")
