"""F51 单层模型与趋势融合。仅使用当日原始通路、模型概率和此前去重输入池。"""

from collections import Counter, defaultdict
from math import isfinite


def fuse_day(union, routes, scores, previous):
    """输入通路记录为（原名次、证券 ID、代码、原分数），历史按交易日升序。

    每路只记录证券首次出现的名次。历史必须来自原始去重输入，不得传入融合输出。
    由调用方按交易日维护前 20 日窗口，冷启动时用倒数名次和。
    """
    votes = defaultdict(list)
    for j, rows in enumerate(routes.values()):
        seen = set()
        for rank, s, _, _ in rows:
            if s not in seen:
                votes[s].append((rank, j))
                seen.add(s)
    if (
        len(previous) > 20
        or len(union) != len(votes)
        or set(union) != set(votes)
        or set(scores) != set(votes)
    ):
        raise ValueError("Inconsistent raw inputs")
    if any(v is not None and not isfinite(v) for v in scores.values()):
        raise ValueError("Invalid model probability")
    counts = Counter(s for day in previous for s in set(day))

    def trend_key(s):
        rows = votes[s]
        points = (
            len(rows) * (20 + counts[s])
            if len(previous) == 20
            else sum(1 / (60 + r) for r, _ in rows)
        )
        return -points, *min(rows), s

    # 501 是持续性名次的封顶值。直接对全体计算名次，不生成中间入选池。
    trend = {s: min(i, 501) for i, s in enumerate(sorted(union, key=trend_key), 1)}
    model = sorted(union, key=lambda s: -scores[s] if scores[s] is not None else 1)
    keys = {
        s: 5 * trend[s] if scores[s] is None else 4 * i + trend[s] for i, s in enumerate(model, 1)
    }
    return sorted(union, key=keys.get), keys
