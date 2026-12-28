"""Build label-free intra-session periodicity panels on two historical periods."""

import ctypes as ct
import hashlib
import io
import json
import os
import subprocess
import sys
import time
from operator import itemgetter
from pathlib import Path

import numpy as np
import orjson
import n13_peer_partition as src

OUT = src.ROOT / "independent500_5541"
BASE = Path("D:/tool/dataset/source_data/quant_data/point-in-time")
MARKET = src.ROOT.parent / "pit_momentum_2021_2025/pit_conversion_manifest.json"
NAMES = ["phase", "shift", "direction", "drift", "lag", "intensity", "am", "pm"]
WORKERS = 4


def log(*a):
    print(time.ctime(), os.getpid(), *a, flush=True)


def derive(z):
    o, c, a = z.transpose(2, 0, 1)
    move = np.log(c / o).reshape(-1, 2, 100)
    v = np.log1p(a).reshape(-1, 2, 20, 5)
    v -= v.mean(-1, keepdims=True)
    v -= v.mean(0, keepdims=True)
    scale = np.sqrt((v * v).mean((2, 3), keepdims=True))
    v /= np.maximum(scale, 1e-10)
    profile = v.mean(2)
    signed = (v * np.sign(move.reshape(v.shape))).mean(2)
    am, pm = profile.transpose(1, 0, 2)
    peak = am.argmax(1)
    ret = move[:, 1].reshape(-1, 20, 5).mean(1)
    drift = ret[np.arange(len(ret)), peak] - ret.mean(1)
    x = v.reshape(-1, 2, 100)

    def ac(k):
        return (x[:, :, k:] * x[:, :, :-k]).mean((1, 2))

    return np.stack(
        [
            (am * pm).mean(1),
            (am * np.roll(pm, 1, axis=1)).mean(1),
            (signed[:, 0] * signed[:, 1]).mean(1),
            drift,
            ac(5) - 0.5 * (ac(4) + ac(6)),
            (profile**2).mean((1, 2)),
            (am**2).mean(1),
            (pm**2).mean(1),
        ],
        1,
    )


def extract(content, d, mapping, slots):
    stamps = [d + t + "00" for t in slots]
    required = stamps[10:110] + stamps[130:230]
    wanted = set(required)
    take = itemgetter(1, 2, 6)
    ids = []
    rows = []
    for line in io.BytesIO(content):
        ((code, x),) = orjson.loads(line).items()
        if code not in mapping:
            continue
        info = x["i"]
        assert (
            info["trade_date"] == d
            and info["feature_cutoff"] == "after_close"
            and info["adjustment_basis_uses_future_actions"] is False
        )
        bars = x["d"]
        if list(map(itemgetter(0), bars)) == stamps:
            bars = bars[10:110] + bars[130:230]
        else:
            bars = [b for b in bars if b[0] in wanted]
        if list(map(itemgetter(0), bars)) != required:
            continue
        ids.append(mapping[code])
        rows.append(list(map(take, bars)))
    assert len(set(ids)) == len(ids)
    if not ids:
        return np.empty(0, int), np.empty((0, len(NAMES)), np.float32)
    z = np.asarray(rows, dtype=np.float32)
    ok = (
        np.isfinite(z).all((1, 2))
        & (z[:, :, :2] > 0).all((1, 2))
        & (z[:, :, 2] >= 0).all(1)
        & (z[:, :, 2].sum(1) > 0)
    )
    out = derive(z[ok]) if ok.any() else np.empty((0, len(NAMES)), np.float32)
    assert np.isfinite(out).all()
    return np.asarray(ids)[ok], out


def worker(offset):
    log("start", sys.argv)
    plan = src.read(OUT / "recovery.json")
    assert plan["script"] == src.sha(Path(__file__))
    parts = {Path(x["path"]).stem[-8:]: x["sha256"] for x in src.read(MARKET)["partitions"]}
    for p in src.PERIODS:
        z = np.load(src.file(5518, p))
        days, sym, vol = z["days"], z["symbols"], z["vol"]
        if p == "recent":
            bj = np.load(src.file("974b", p))
            col, legacy, tickers = [bj[k] for k in ("allcol", "legacy", "alltickers")]
        for i in range(offset, len(days), WORKERS):
            d = days[i].replace("-", "")
            dest = OUT / f"{d}.npz"
            if d not in plan["dates"]:
                continue
            active = sym.copy()
            if p == "recent":
                active[col[legacy[i]]] = tickers[legacy[i]]
            mapping = {active[j]: j for j in np.flatnonzero(vol[i] > 0)}
            assert len(mapping) == (vol[i] > 0).sum()
            content = (BASE / d[:4] / f"hs_quant_base_{d}.json").read_bytes()
            digest = hashlib.sha256(content).hexdigest()
            if p == "recent":
                assert digest == parts[d]
            if dest.exists():
                with np.load(dest) as old:
                    assert old["sha"].item() == digest
                continue
            ix, out = extract(content, d, mapping, plan["slots"])
            del content
            prior = src.ROOT / "independent500_5536" / dest.name
            assert src.sha(prior) == plan["prior"][d]
            with np.load(prior) as old:
                assert old["sha"].item() == digest and np.isin(old["idx"], ix).all()
            np.savez(dest, idx=ix, out=out, sha=digest, day=d, total=len(mapping))
            if i // WORKERS % 10 == 0:
                log(p, i, d, len(ix), len(mapping))
    log("done")


def main():
    log("supervise", sys.argv)
    kernel = ct.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.restype = ct.c_void_p
    job = ct.c_void_p(kernel.CreateJobObjectW(None, None))
    limits = (ct.c_byte * 144)()
    ct.c_uint32.from_buffer(limits, 16).value = 8192
    assert job and kernel.SetInformationJobObject(job, 9, ct.byref(limits), 144)
    assert kernel.AssignProcessToJobObject(job, ct.c_void_p(-1))
    OUT.mkdir(exist_ok=True)
    slots = src.read(src.file(2411, "recent").parent / "plan.json")["slots"]
    assert len(slots) == 240 and [slots[k] for k in (10, 109, 130, 229)] == [
        "0941",
        "1120",
        "1311",
        "1450",
    ]
    assert src.sha(MARKET) == src.read(src.ROOT / "discovery07/activation.json")["manifest"]
    inputs = {}
    for p in src.PERIODS:
        f = src.file(5518, p)
        assert src.sha(f) == f.with_suffix(".sha").read_text()
        inputs[p] = [src.sha(f), *src.audit(p)]
    gaps = src.ROOT / "independent500_5540"
    dates = sorted(
        {
            line.split(",")[0]
            for p in src.PERIODS
            for line in (gaps / f"{p}.csv").read_text().splitlines()[1:]
        }
    )
    assert len(dates) == 447
    prior = src.read(src.ROOT / "independent500_5536/activation.json")["cache"]
    cfg = dict(
        dates=dates,
        prior=prior,
        script=src.sha(Path(__file__)),
        inputs=inputs,
        slots=slots,
        names=NAMES,
    )
    plan = OUT / "recovery.json"
    if plan.exists():
        assert src.read(plan) == cfg
    else:
        plan.write_text(json.dumps(cfg, indent=2))
    workers = []
    try:
        for i in range(WORKERS):
            cmd = [sys.executable, "-u", __file__, str(i)]
            with (OUT / f"{i}.log").open("a") as stream:
                child = subprocess.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT)
            workers.append(child)
            log(child.pid, cmd)
        prior = -1
        for tick in range(600):
            codes = [w.poll() for w in workers]
            if any(c for c in codes):
                raise RuntimeError(codes)
            if None not in codes:
                break
            if tick % 20 == 0:
                count = len(list(OUT.glob("*.npz")))
                log("files", count)
                if tick and count <= prior:
                    raise TimeoutError("stalled")
                prior = count
            time.sleep(2)
        else:
            raise TimeoutError("scan")
    finally:
        for w in workers:
            if w.poll() is None:
                w.kill()
            w.wait(timeout=10)
        log([w.returncode for w in workers])
    files = sorted(OUT.glob("*.npz"))
    assert [f.stem for f in files] == dates
    (OUT / "activation.json").write_text(
        json.dumps(
            dict(plan=src.sha(plan), cache=cfg["prior"] | {f.stem: src.sha(f) for f in files})
        )
    )
    log("complete", len(files))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        worker(int(sys.argv[1]))
    else:
        main()
