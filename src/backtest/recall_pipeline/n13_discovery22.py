from pathlib import Path
import numpy as np
from backtest.recall_pipeline.n13_validation import digest, write
from backtest.recall_pipeline.n13_evaluation import read

root = Path("output/recall_pipeline/n13_current_7_route_2021_2025/discovery22")
parent = root.parent / "discovery06"
root.mkdir(exist_ok=True)
cfg = read(parent / "activation.json")
with np.load(parent / "panel.npz") as z:
    data, status, days, symbols = [z[k] for k in ["data", "status", "days", "symbols"]]
assert len(days) == 1207 and digest(parent / "panel.npz") == cfg["panel"]


def masks(w, st):
    op, hi, lo, cl, vol, amt, fac, _ = w.transpose(2, 0, 1)
    p = cl * fac
    r = p[1:] / p[:-1] - 1
    valid = st & ((p > 0) & (vol > 0) & (amt > 0) & np.isfinite(w).all(2)).all(0)
    amp = np.median((hi[-21:-1] - lo[-21:-1]) * fac[-21:-1] / p[-22:-2], 0)
    down = p[-1] / p[-6] - 1
    fivevol = amt[-5:].mean(0) / np.maximum(amt[-25:-5].mean(0), 1)
    # H1: high amplitude with positive close location and improving value
    loc = (cl[-5:] - lo[-5:]) / np.maximum(hi[-5:] - lo[-5:], 1e-12)
    H1 = (amp >= np.nanpercentile(amp[valid], 70)) & (loc.mean(0) >= 0.62) & (fivevol >= 0.9)
    # H2: relative strength after market weakness, with stable liquidity
    market = np.nanmedian(r[-1][valid]) if valid.any() else np.nan
    rel = (r[-1] - market) >= 0.02
    H2 = rel & (down > -0.02) & (fivevol >= 0.8)
    out = []
    for cond in [H1, H2]:
        idx = np.flatnonzero(valid & cond & np.isfinite(amp))
        idx = idx[np.argsort(-amp[idx], kind="stable")[:100]]
        row = np.zeros_like(valid)
        row[idx] = True
        out.append(row)
    return np.stack([valid, *out])


packed = []
for i in range(len(days)):
    if i % 300 == 0:
        print(days[i], flush=True)
    packed.append(np.packbits(masks(data[i : i + 62], status[i]), axis=1))
np.savez(
    root / "activation.npz",
    days=days,
    symbols=symbols,
    groups=packed,
    old=np.zeros_like(np.array(packed)[:, 0]),
)
cfg2 = dict(
    groups=digest(root / "activation.npz"),
    panel=cfg["panel"],
    patterns=["control", "H1", "H2"],
    budget=100,
    include_g39=True,
    criteria=dict(daily=0.22, days=0.8, coverage=0.01, lift=1.2),
    role="exploratory preregistered",
    source=digest(Path(__file__).with_name("n13_discovery22.py")),
)
write(root / "activation.json", cfg2)
