"""F334 单层融合。输入为连续交易日的原始十路去重池，按同日证券对齐。"""

import numpy as np
import pandas as pd


def fuse(route_rank, symbols, probability, bars, mature_hits, *, start, return_scores=False):
    """返回从 start 开始每日入选证券的列索引，按得分降序。

    本轮只验证满 800 只的日期。各路原始名次为 1–150，缺席填 151。
    probability 是 N-08 当日全池概率。bars 依次为开收高低、量额、实现方差、
    上下行方差、成交集中度和零成交占比。历史命中按原输入池对齐，未命中
    及无效名额记 0。调用方须校验完整交易日历和标签成熟时间，末日仅传到 T-7。
    """
    n = len(symbols)
    if (
        not 762 <= start < n
        or symbols.shape != (n, 800)
        or route_rank.shape != (n, 10, 800)
        or bars.shape != (n, 800, 11)
        or probability.shape != (n, 800)
        or mature_hits.shape != (n - 7, 800)
        or not np.isin(mature_hits, [0, 1]).all()
    ):
        raise ValueError("Expected aligned full sessions and T-7 history")
    if (
        route_rank.dtype.kind not in "iu"
        or route_rank.min() < 1
        or route_rank.max() > 151
        or route_rank.min(axis=1).max() > 150
        or symbols.dtype.kind not in "iu"
        or (np.diff(np.sort(symbols, axis=1), axis=1) == 0).any()
        or ((probability < 0) | (probability > 1)).any()
    ):
        raise ValueError("Invalid rank, duplicate security or invalid probability")
    board = np.select(
        [symbols >= 900000, symbols // 1000 == 688, symbols // 100000 == 3], [3, 2, 1], 0
    )
    op, close, high, low, volume, amount, rv, up, down, concentration, zero = bars.astype(
        np.float32, copy=False
    ).transpose(2, 0, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        features = [
            amount,
            volume,
            amount / volume,
            (high - low) / op,
            close / op,
            rv,
            up,
            down,
            concentration,
            zero,
        ]
    # 每日横截面八档，平局取平均名次，缺失单列第九档。
    buckets = []
    for x in features:
        pct = pd.DataFrame(x).rank(axis=1, pct=True).to_numpy()
        buckets.append(np.nan_to_num(np.minimum(7, np.floor(pct * 8)), nan=8).astype(np.int16))
    excess = mature_hits - mature_hits.mean(axis=1, keepdims=True)

    def estimate(group):
        # 只用过去 756 个已成熟的交易日；50 个等效零超额样本抑制小组噪声。
        total = np.zeros(100)
        count = np.zeros(100)
        values = np.empty((n - start, 800))
        for i in range(start - 755, n):
            t = i - 7
            total += np.bincount(group[t], excess[t], minlength=100)
            count += np.bincount(group[t], minlength=100)
            if i > start:
                total -= np.bincount(group[t - 756], excess[t - 756], minlength=100)
                count -= np.bincount(group[t - 756], minlength=100)
            if i >= start:
                values[i - start] = total[group[i]] / (count[group[i]] + 50)
        return values

    pairs = [(0, 2), (1, 5), (4, 5), (5, 9), (5, 8), (2, 5)]
    sector = sum(estimate(board * 10 + x) for x in buckets) / len(buckets)
    joint = sum(estimate(buckets[a] * 10 + buckets[b]) for a, b in pairs) / len(pairs)
    # 用原始通路支持数、最佳名次和此前 20 日出现次数度量关注度。
    # 每只股票独立累计，不使用任何历史融合名单。
    _, ids = np.unique(symbols, return_inverse=True)
    ids = ids.reshape(symbols.shape)
    seen = np.zeros(ids.max() + 1, dtype=int)
    attention = np.empty_like(joint)
    for i in range(start - 20, n):
        if i >= start:
            support = (route_rank[i] <= 150).sum(0)
            best = route_rank[i].min(0)
            attention[i - start] = support * (1 + seen[ids[i]] / 20) + (151 - best) / 150
            seen[ids[i - 20]] -= 1
        seen[ids[i]] += 1
    # 原始概率和关注度转为同日百分位，缺概率仅用关注度。两项均不截断。
    active = pd.DataFrame(attention).rank(axis=1, pct=True).to_numpy()
    model = pd.DataFrame(probability[start:]).rank(axis=1, pct=True).to_numpy()
    signal = np.where(np.isnan(model), active, 0.8 * model + 0.2 * active)
    # 分组超额命中率与百分位直接相加。唯一一次选股，同分按输入顺序。
    score = 0.6 * sector + 0.4 * joint + 0.08 * signal
    order = np.argsort(-score, axis=1, kind="stable")[:, :500]
    return (order, score) if return_scores else order
