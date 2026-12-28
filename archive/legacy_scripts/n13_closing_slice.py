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

OUT = src.ROOT / "independent500_5683"
BASE = Path("D:/tool/dataset/source_data/quant_data/point-in-time")
MARKET = src.ROOT.parent / "pit_momentum_2021_2025/pit_conversion_manifest.json"
NAMES = (
    "close pre placebo share pre_share placebo_share last_share trend body tick open_share".split()
)
WORKERS = 4


def log(*a):
    print(time.ctime(), os.getpid(), *a, flush=True)


def derive(z):
    o, c, a = z.transpose(2, 0, 1)
    total = a.sum(1)

    def ret(i, j):
        return np.log(c[:, j - 1] / c[:, i - 1])

    def share(j):
        return a[:, j - 3 : j].sum(1) / total

    return np.stack(
        [
            ret(237, 240),
            ret(234, 237),
            ret(231, 234),
            share(240),
            share(237),
            share(234),
            a[:, -1] / total,
            ret(210, 237),
            np.log(c[:, 236] / o[:, 0]),
            ret(239, 240),
            share(3),
        ],
        1,
    )


def extract(content, d, mapping, slots):
    stamps = [d + t + "00" for t in slots]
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
        if list(map(itemgetter(0), bars)) != stamps:
            continue
        ids.append(mapping[code])
        rows.append(list(map(take, bars)))
    assert len(set(ids)) == len(ids)
    if not ids:
        return np.empty(0, int), np.empty((0, len(NAMES)), np.float64)
    z = np.asarray(rows, dtype=np.float64)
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
    plan = src.read(OUT / "plan.json")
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
            with np.load(src.file(5536, p).parent / dest.name) as prior:
                assert prior["sha"].item() == digest
            del content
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
    assert slots[-4:] == ["1457", "1458", "1459", "1500"]
    inputs = {}
    for p in src.PERIODS:
        f = src.file(5518, p)
        assert src.sha(f) == f.with_suffix(".sha").read_text()
        inputs[p] = [src.sha(f), *src.audit(p)]
    cfg = dict(script=src.sha(Path(__file__)), inputs=inputs, slots=slots, names=NAMES)
    plan = OUT / "plan.json"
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
    assert len(files) == 2420
    (OUT / "activation.json").write_text(
        json.dumps(dict(plan=src.sha(plan), cache={f.stem: src.sha(f) for f in files}))
    )
    log("complete", len(files))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        worker(int(sys.argv[1]))
    else:
        main()
