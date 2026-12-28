import sys
import json
from pathlib import Path
import numpy as np
import n13_path_symmetry as diag
import n13_peer_partition as src
from n13_transition_audit import frozen
from n13_minute_phase import log

OUT = src.ROOT / "independent500_5578"
NAMES = "risk agree first second union reverse volatile".split()


def freeze(p):
    src.audit(p)
    z = frozen(5568, p)
    v = z["vol"]
    s = z["symbols"]
    votes = z["votes"]
    ref = src.file(4310, p)
    assert src.sha(ref) == src.read(ref.with_suffix(".json"))[0]
    base = np.load(ref)["orders"][
        :, src.read(ref.parent / "plan.json")["names"].index("steadyTilt")
    ]
    signals = []
    for k in [5574, 5576]:
        a = frozen(k, p)
        for key in ["days", "symbols", "blocked"]:
            np.testing.assert_equal(a[key], z[key])
        signals.append(
            a["orders"][:, src.read(src.file(k, p).parent / "plan.json")["names"].index("pure")]
        )
    orders = np.repeat(base[:, None, :], len(NAMES), axis=1)
    orders[:, 0] = z["orders"][:, 0]
    counts = []
    for i, (x, y) in enumerate(zip(*signals, strict=True)):
        rank = np.full((2, len(s)), 501)
        rank[0, x] = rank[1, y] = np.arange(1, 501)
        a, b = rank
        best, worst = rank.min(0), rank.max(0)

        def sort(mask, r, t):
            ids = np.flatnonzero(mask & (votes[i] == 0))
            return ids[np.lexsort((s[ids], t[ids], r[ids]))]

        both = worst <= 500
        share = sort(both, worst, best)
        counts.append(len(share))
        for j, items in enumerate(
            [
                share,
                sort((a <= 500) & ~both, a, b),
                sort((b <= 500) & ~both, b, a),
                sort(best <= 500, best, worst),
                share[::-1],
                sort(both, -v[i], worst),
            ],
            1,
        ):
            n = min(100, len(items))
            if n:
                orders[i, j, -n:] = items[:n]
    assert (np.diff(np.sort(orders, axis=2), axis=2) > 0).all()
    assert (
        not np.load(src.file(5353, p))["ranks"]
        .any(1)[np.arange(len(v))[:, None, None], orders]
        .any()
    )
    assert (v[np.arange(len(v))[:, None, None], orders] > 0).all()
    target = OUT / f"{p}.npz"
    np.savez(
        target,
        orders=orders,
        counts=counts,
        **{k: z[k] for k in ["vol", "days", "symbols", "blocked", "groups"]},
    )
    target.with_suffix(".sha").write_text(src.sha(target))
    log(p, "frozen", np.mean(counts), np.mean(np.array(counts) > 0))


if __name__ == "__main__":
    log(sys.argv)
    OUT.mkdir()
    (OUT / "plan.json").write_text(
        json.dumps(
            dict(
                names=NAMES,
                primary="agree",
                script=src.sha(Path(__file__)),
                inputs={
                    p: [src.sha(src.file(k, p)) for k in [4310, 5568, 5574, 5576]]
                    for p in src.PERIODS
                },
            )
        )
    )
    for p in src.PERIODS:
        freeze(p)
    for p in src.PERIODS:
        src.evaluate(p, OUT, NAMES)
        diag.changes(p, OUT, NAMES)
