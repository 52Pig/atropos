"""5720 Offline consensus. Read only already frozen rankings."""

import json
from pathlib import Path
import numpy as np
import n13_peer_partition as s
import n13_route_carry as shared
from n13_minute_phase import log

out = s.ROOT / "independent500_5720"
names = "tail median best_mean mean_median votes anchored".split()
batches = (5713, 5715, 5717)


def select(a, sym):
    ids, inv = np.unique(a, return_inverse=True)
    votes = np.zeros((3, 7, len(ids)), float)
    np.put_along_axis(votes, inv.reshape(a.shape), np.arange(500, 0, -1) / 500, axis=2)
    tail = votes[0, 0]
    peaks = votes[:, 1:].max(1)
    mean = peaks.mean(0)
    scores = [
        np.median(peaks, axis=0),
        mean,
        np.median(votes[:, 1:].mean(1), axis=0),
        (peaks > 0).sum(0),
        (mean + tail) / 2,
    ]
    return np.stack([ids[np.lexsort((sym[ids], -tail, -x))[:500]] for x in scores])


def freeze(p, hashes):
    f = s.file(5518, p)
    assert s.sha(f) == f.with_suffix(".sha").read_text()
    z = np.load(f)
    days, sym, blocked = z["days"], z["symbols"], z["blocked"]
    arrays = []
    for k, digest in zip(batches, hashes, strict=True):
        path = s.file(k, p)
        assert digest == s.sha(path) == path.with_suffix(".sha").read_text()
        data = np.load(path)
        np.testing.assert_equal(days, data["days"])
        arrays.append(data["orders"])
    a = np.stack(arrays, axis=1)
    assert a.shape == (len(days), 3, 7, 500)
    assert (a[:, :, 0] == a[:, :1, 0]).all()
    orders = np.empty((len(days), len(names), 500), np.uint16)
    orders[:, 0] = a[:, 0, 0]
    for i, x in enumerate(a):
        if i % 400 == 0:
            log(p, i)
        orders[i, 1:] = select(x, sym)
        if i in (20, 600, 1100):
            np.testing.assert_equal(orders[i, 1:], select(a[: i + 1][-1], sym))
    assert not blocked[np.arange(len(days))[:, None, None], orders].any()
    assert (np.diff(np.sort(orders.astype(int), axis=2), axis=2) > 0).all()
    path = out / f"{p}.npz"
    np.savez_compressed(path, days=days, orders=orders)
    path.with_suffix(".sha").write_text(s.sha(path))
    log(p, "frozen")


if __name__ == "__main__":
    out.mkdir()
    inputs = {p: [s.sha(s.file(k, p)) for k in batches] for p in s.PERIODS}
    plan = dict(
        names=names,
        batches=batches,
        inputs=inputs,
        k=[300, 400, 500],
        primary=names[1],
        target=0.3,
        scripts=[s.sha(Path(f)) for f in (__file__, shared.__file__, s.__file__)],
    )
    (out / "plan.json").write_text(json.dumps(plan))
    for p in s.PERIODS:
        freeze(p, inputs[p])
    for p in s.PERIODS:
        shared.evaluate(p, out, names, 5720)
