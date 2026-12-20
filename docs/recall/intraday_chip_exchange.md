# R-03 日内筹码交换

## 研究状态

| 项目 | 当前值 |
|---|---|
| 需求编号 | R-03，P0 |
| 设计版本 | 0.1.0 |
| 状态 | 详细设计与实现候选，等待无标签审计 |
| 信号时点 | T 日连续竞价结束后 |
| 正式基线 | 动量、R-18 OLS、R-10 趋势带 |
| 评价预算 | B=500，单路最多 100 只 |

“筹码交换”是成交额加权分钟价格分布的代理。分钟 OHLCV 不能观察真实持仓成本、主动买卖方向或订单簿，因此结论只能描述为“成交价格集中度/价带宽度”，不能确认实际筹码交换。

## 1. 输入与边界

只使用 09:31–11:30、13:01–14:56 的 236 个连续竞价分钟。14:57 集合竞价不参与。每个分钟使用收盘价和成交额，T 日信号只读取 T 日及 T-1 以前数据。

分钟重复、缺失、价格无效、OHLC 顺序异常或成交额非有限时拒绝股票日。真实零成交保留为零。历史窗口固定为 T-20 至 T-1，至少 18 个有效历史日，不能跳过无效日向更早日期补齐。

## 2. 特征

对有效分钟价格 p 和成交额 a：

    VWAP = sum(a_j * p_j) / sum(a_j)
    PriceMAD = sum(a_j * abs(p_j - VWAP)) / sum(a_j)
    PriceBand = weighted 90th percentile(p) - weighted 10th percentile(p)
    Activity = total_amount / median(total_amount[T-20:T-1])
    ClosePosition = (close_1456 - low_session) / (high_session - low_session)

历史基准使用 T-20 至 T-1 的同一特征中位数。主分数是价带收窄、成交活跃和收盘位置的双标准化组合：

    Score = z(log(Activity)) - z(PriceBand / historical_median_band)

所有 z 分数只使用历史窗口。历史标准差、小分母或有效样本不足时不评分。

## 3. 预登记版本

- r03_chip_exchange 主版本：Activity >= 2、PriceBand 低于历史中位数、ClosePosition >= 0.7。
- r03_price_band：移除 ClosePosition 条件，保留成交活跃和窄价带。
- r03_activity_control：只按 Activity 降序，作为纯成交活跃对照。
- r03_mad_control：使用 PriceMAD 替代 PriceBand，检验价带定义的敏感性。

每路降序最多 100 只，不补位，四路必须并列运行，不能按标签结果选择版本。

## 4. 无标签审计

审计必须报告槽位完整度、有效分钟数、历史覆盖、价带分布、成交活跃度、极端分钟贡献、删除最大影响分钟后的排名稳定性，以及按流动性和年份的覆盖率。必须执行 T+1 之后分区随机改写测试。候选冻结前不得读取 v2 标签。

## 5. 评价

每路报告 Precision、Recall、F1、Lift、候选填充率、独有候选质量、五日超额收益、回撤、年度和 252 日滚动稳定性。加入正式三路基线后按 B=500 自然扩容，报告等数量随机扩容的命中、Recall 和 F1 优势及 20 日区块 bootstrap 区间。

必须与 R-02、float_activity、cost_discount 和 R-20 逐日比较重合与独有命中。匹配对照按当日 Activity 十分位、PriceBand 十分位和历史成交额五分位分箱，不使用未来标签。

## 6. 预登记准入门槛

- 日均新增有效命中至少 1 只；
- 合并池 Precision 下降不超过 0.2 个百分点；
- 随机扩容命中、Recall、F1 优势的 95% 区间下限均大于 0；
- 主版本相对 r03_activity_control 具有正向独立增益；
- 数据审计和未来污染测试通过。

未满足任一条件时，策略不上线并保留诊断结果。
