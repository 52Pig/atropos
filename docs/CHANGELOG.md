# Changelog

## Unreleased

- Register R-23 for price, volume, amount, turnover and price-volume convergence factors based on six moving-average windows. Preserve both raw and pause-as-missing variants, PIT data requirements, and the article's Rank IC and layered-backtest limitations. No implementation or backtest is included.

- Register R-22 for the six genetic-programming daily cross-sectional factors F005–F010. Preserve their formulas, PIT market-cap and OHLCV requirements, article-methodology limitations, and independent per-factor recall evaluation. No implementation or backtest is included.

- Register R-21 for retrieving stocks that closed at the daily limit in the same calendar month of the previous year. Define the point-in-time event window, date-aware price-limit rules, stable ranking, and random-expansion evaluation requirements. No implementation or backtest is included.

- Revise the R-10 design around the user-provided futures strategy notes. Define the minute-bar MA trend bands, Fibonacci discount zone, a causal swing-point proposal, and a price-action confirmation proposal. Keep unquantified volume-profile and adaptive-timeframe ideas open for review. No implementation or backtest is included.
- Expand the R-10 design with minute-quality gates, deterministic pivot confirmation, A-share limit-state diagnostics, frozen parameters, and a registered development/validation/final time split. Keep the strategy in design review with no implementation or label access.
- Add the newly整理 Kelvin principles to R-10. Record hot-symbol selection, trend-structure confirmation, discount pullbacks, the confirmation buffer, risk-based position sizing, opportunity-cost rules, and the separation between recall features and execution controls.
- Freeze the R-10 v0.4.0 development contract. Define exact route names, calculation order, pivot pairing, rejection precedence, output reconstruction requirements, and deterministic tests. Permit implementation and label-free audit while keeping performance evaluation blocked until the audit passes.
- Implement and evaluate the frozen R-10 routes over 2021–2025. Store the run `r10_multi_period_discount_20210101_20251231_20261219T104649Z_6dfeb628`, including single-route, natural-expansion, random-control, annual-stability, CSV, and HTML artifacts. The three routes did not demonstrate positive equal-count random expansion value at B=500 and are recorded as research-concluded, not admitted, and paused for tuning.
- Refine the R-10 evaluation conclusion after expert review. Keep `r10_trend_band` as the only follow-up expansion candidate because its daily equal-weight Recall random advantage is positive, while its daily hit-count random advantage is negative. Record both conflicting random-control definitions and defer formal admission pending an independent out-of-sample check. Keep `r10_trend_discount` and `r10_discount_price_action` out of the release pool.
- Publish `r10_trend_band` v0.4.0 by explicit user decision. Add its standard PIT-minute `Factor` adapter, register the published route in the example pipeline configuration, and retain the conflicting random-control metrics as post-release monitoring requirements. The other two R-10 routes remain unpublished.

- Standardize multi-route recall evaluation artifacts and fixed CSV schemas. Add published-baseline validation and the `recall review` schema checker for route-level exploration reports.

- Complete the R-07 label-free audit, shared PIT factor implementation, future-pollution tests, and 2021-2025 v2 evaluation. Record Q95 stability limits, R-07A random-expansion evidence, R-07B's nested underperformance, B=500 underfill, F1 and overlapping-return diagnostics. Add 252-mature-day rolling stability and pressure-event leave-one-cluster-out results to incremental evaluations. Generalize the multi-route evaluator for explicit route sets, security identity aliases, mature zero-candidate dates, versioned JSON, and HTML reports. Neither view is approved for release. Record that no blind final sample split was registered before historical labels were accessed.
- Explore R-07C as a precision-focused S3/high-Beta subset of R-07A. Evaluate it with v2 labels, B=500, equal-count random expansion, rolling windows and event-cluster diagnostics. Single-route precision improved on a very small candidate count, but the incremental random interval crossed zero, the combined pool precision did not improve, and annual/rolling results drifted. Keep exploratory and do not publish.
- Close the R-07 research route. Record that A increased recall by adding below-baseline-precision candidates, while C's higher single-route precision came with negligible candidate volume and no measurable combined-pool precision gain. Mark A/B/C as not admitted and the full route as concluded.

- Revise R-07 to v0.2.1 after the second and third reviews. Define R-07B as a strict nested re-ranking of R-07A with zero Beta-adjusted return excluded, specify linear-interpolation pressure quantiles and boundary handling, separate label-free event-cluster coverage from post-label cluster robustness, define cross-sectional exposure percentiles and invalid activity baselines, and clarify that B=500 natural expansion is distinct from fixed-budget replacement. Add Q95 stability diagnostics without assuming 30 historical down days are sufficient, and name the score Beta-adjusted return rather than a full regression residual. The review-approved design proceeded through label-free audit and retrospective evaluation.

- Revise the R-07 market-panic design to v0.2.0 after the first review. Replace the invalid B formula with abnormal-decline resilience plus a non-negative beta-adjusted return constraint, separate ordinary declines from S0-S3 pressure states using a T-1 120-session distribution, add market-breadth and standardized-residual diagnostics, correct random-expansion evidence to require a 95% interval lower bound above zero, define B=500 evidence limits, and require label-free daily-data audit before implementation. Design and implementation remain on the same branch.

- Update the recall evaluation standard to v1.6. Define the 252-mature-signal-day rolling stability window and require leave-one-event-cluster robustness for strategies with pre-registered event clusters.

- Publish the R-18 raw-OLS route as `intraday_price_elasticity_ols` v1.0.0 by explicit user decision. Add a Stage 1 factor adapter that uses only PIT minute partitions, preserves the positive-score Top100 rule, and fingerprints the run's minute partitions with its market inputs. Record the historical Precision trade-off in the strategy summary and release evidence.

- Implement R-18 Pearson and raw-OLS independent candidate routes with fixed positive-score Top100 selection, Stage 1 manifests, single-route v2 metrics, B=100/200/300/500 incremental evaluation, equal-count random expansion controls, annual stability, and moving-block confidence intervals. Complete the 2021–2025 run. The routes remain exploratory and are not admitted to the formal recall pool.

- Extend the multi-route recall evaluation standard with mandatory B=500 natural-expansion Precision, Recall, F1, candidate five-day forward return, cumulative diagnostic return, and maximum drawdown. Add the reproducible frozen-output metrics command and report for R-18.

- Clarify the R-18 v0.5.1 market-session boundary. Exclude the 14:57–15:00 closing auction from all 236 continuous-auction minute slots and leave only the minute start/end timestamp semantics for production-contract confirmation.

- Close the R-18 design review at v0.5.0. Fix empty market cross-sections and add deterministic audit tests. Record the fifth-review design approval while keeping parameter freeze and A2 rerun blocked on the minute timestamp production contract. Do not run the label-free A2 rerun or performance backtest before that contract is confirmed.

- Revise the R-15 research design after the third review as v0.3.1. Fix signal-specific matching variables and control-pool exclusion, distinguish formal admission criteria from conditional-matching diagnostics, unify A1/A2 cutoffs, define unknown-label scope, and require three-age diagnostics. Strategy freeze, full backtest, and release remain blocked.

- Add the R-18 intraday price-elasticity design proposal for review. No strategy implementation or backtest is included.

- Complete the R-18 label-free PIT coverage audit for 2021–2025. Record field and amount-unit checks, historical same-slot coverage distributions, label-access safeguards, slope stability diagnostics, and the unresolved timestamp interval and CSI 300 coverage limitations. No strategy implementation or backtest is included.

- Revise R-18 after the second review. Prioritize standardized Pearson price-volume correlation, retain raw OLS as an independent comparison, correct incomplete-minute coverage reporting, and pre-register m=18, N_min=180, positive-score natural candidates, zero-return diagnostics, and a cross-sectional market proxy for the next label-free audit. Strategy implementation and performance evaluation remain blocked on timestamp-contract confirmation and parameter freeze.

- Complete the R-18 A2 label-free audit on 65 sampled dates with m=18, N_min=180, Pearson/OLS diagnostics, quadrant contributions, return decomposition, per-security leave-one-minute stability, global same-slot deletion, and a cross-sectional market proxy. Record low Pearson single-point sign flips, fixed-slot Top100 retention, persistent intraday-return exposure, and the unresolved timestamp/14:57 contract. No labels, performance metrics, strategy implementation, or parameter freeze are included.

- Apply the fourth-review corrections to the R-18 audit entry point. Use a consistent centered OLS slope, fixed 09:31-to-14:56 intraday-return diagnostics, reject duplicate-minute security-days and prevent them from entering history, and add trimmed-mean and breadth market diagnostics. Keep the timestamp contract as the only freeze blocker and retain the approximately 60.2% per-security deletion Top100 retention as a known stability risk.

- Add R-20 PIT minute-amount concentration research with a T-1 20-session HHI baseline, 2021–2025 v2 evaluation, B=500 natural-increment and 100/200/300 sensitivity reports, and activity/peak-time diagnostic cohorts. Record positive natural recall expansion with below-random unique-candidate Lift, negative B=100 substitution, and the resulting observe-only decision. Add evaluation recovery from a frozen stage1 run so label post-processing can resume without rescanning PIT partitions.

- Add the mandatory equal-count random expansion baseline to recall increment evaluation. Report exact conditional random hit expectations, actual-minus-random hit and Recall advantages, moving-block confidence intervals, annual slices, and frozen-candidate methodology. Archive the current R-20 definition after its added hits fell below the random expansion expectation.

- CI creates the ignored `output/build` egg-info target, upgrades pip before editable installation, and pins the build backend floor to setuptools 64 for PEP 660. Git attributes now enforce LF checkout to keep Ruff formatting deterministic on Windows runners.

- 阶段二新增评分前去重上限 `max_merged_candidates`（默认 500），默认 `top_n` 从 50 调整到 20。多路召回评估标准 v1.3 分开考核扩容与满额替换，增量评估增加 500 只预算和独有候选精度等指标。

- 完成 R-17 日内波动率召回历史评估，补记四个独立特征、五路扩容、100/200/300/500 预算、年度与滚动窗口结果及未准入理由。五路保持探索状态，不改变当前仅 `momentum_60_skip_1` 获准上线的决定。

- Close the current sell-pressure route study. Record paired G0–G4 stage changes, archive G1–G11, retain G0 only as a research feature, and withdraw the previous preference to continue the absorption G11 route. Add R-17 to independently evaluate upside semivolatility, downside semivolatility, total realized volatility, and early-session decline against the existing v2 labels and fixed-budget flow.

- Add reproducible P0 sell-pressure gate candidates G0–G8 and G2 continuous E/L ranking, evaluate all pre-registered routes against v2 labels and the fixed 100-candidate momentum baseline, and store daily, annual, bootstrap, and HTML results. Restrict comparisons to the research manifest's signal range, stream labels one month at a time, verify the baseline run and target version, and record the 2021–2025 outcome in the recall summary and route pages.

- Revise the sell-pressure recall designs after logic review. Both routes now require positive relative decay, tail pressure below the route's own historical baseline, explicit price-stabilization gates, fixed T-20..T-1 history, complete minute windows, and expanded future-data poisoning tests. Separate tail volume classification from the primary decay score and define one-variable ablations.

- Update both sell-pressure designs to use the observed 13:01 afternoon opening minute, pre-register the initial Q-return floor at 40/54, and detect sustained limit-down trading from six minutes of High/Low/Close equality regardless of traded amount. The PIT-embedded limit field is deferred, so the research runner uses the local daily cache where present and otherwise derives limits from T-day PIT prior close, name status, and date-aware execution rules. Special resumption-day limits remain a documented data limitation.

- Implement the sell-pressure PIT minute research runner, causal T-20 baselines, dual-route G0–G11 coverage tables, daily candidate files, source/code manifests, and fixed v2 label evaluation. The initial minimum valid Q count is pre-registered at 40 of 54 observations; future label metrics do not affect signal generation.

- Add exploratory float activity, close discount and high positive P/E recall factors, offline tests and paired v2 screening results. Published routes remain unchanged.

- Add exploratory locked-price and range momentum recall routes with causal window tests, configuration and v2 paired comparisons. No change to published routes or execution.

- Record the 2026-12-16 recall admission decision: `momentum_60_skip_1` is approved for launch and the other ten current route versions are retired from consideration; preserve their historical experiment records.
- Store offline strategy evaluations under the recall run's `evaluations/` directory. Both evaluators reject report destinations inside the shared label store.

- Add opt-in v2 recall and ranking labels using the adjusted T+1 high and T+5 close. Blocked entries/exits count as misses, unknown observations remain unscored. Validate calendars and listing age, reconcile Beijing aliases, and retain open, cost and delayed-exit diagnostics. Legacy v1 data and simulated fills remain unchanged.

- Split recall-strategy research knowledge into a concise results summary, shared evaluation methodology and lessons, and one detailed calculation page per strategy under `docs/recall/`. Link the project documentation index directly to the recall index.
- Add a reproducible recall incremental-evaluation command for natural unique-target gains, fixed-budget leave-one-out tests, annual stability, moving-block confidence intervals, input hash verification, and versioned HTML/CSV output.
- Add a shared, monthly-sharded CSV evaluation dataset for recall and ranking targets. Its PIT partition builder lives in `backtest.recall_pipeline`, writes outside strategy run folders, records source/output checksums, and keeps future labels out of strategy inference.
- Add a post-run evaluator for recall Top-K and ranking Top-N outputs against the shared daily labels, including per-day and aggregate metrics plus strategy and CSI 300 backtest statistics.
- Generate a version-specific HTML report automatically for every recall, ranking, and portfolio backtest, register report files in each stage manifest, and include CSI 300 total return, annualized return, maximum drawdown, annualized volatility, and Sharpe metrics.
- Add configurable Stage 1 IC acceptance threshold and horizon, record missing point-in-time factor inputs, and report acceptance per strategy version.
- Vectorize the existing rolling market-beta recall calculation over point-in-time daily returns and add a future-bar regression test.
- Add versioned recall inputs for next-session PIT float market capitalization and PE TTM, plus prior-session PB MRQ snapshots, with source manifests included in run fingerprints.

- Added a PIT-minute daily-input preparation command with open/close/high/low field-order validation, dated backward-adjustment factors, explicit volume/amount conversion, source checksums, and a CSI 300 calendar check. The command writes derived inputs under the selected output directory and rejects append-overwrite of an existing daily dataset.
- Optimized stable client-order lookup with a complete index so long event-engine backtests do not degrade quadratically as historical orders accumulate.
- Cached pending-buy cash reservations and refresh them once when pending orders change, avoiding repeated full-order scans during multi-stock rebalances.
- Documented package ownership, file naming, UTF-8/LF encoding, and Python formatting conventions; added `.editorconfig` defaults for source, documentation, and configuration files.
- Explicitly prohibited convenience directories and standalone scripts; documented the required destination for commands, reusable modules, tests, and legacy diagnostics.
- Removed the unused portfolio/factor attribution implementation, moved backtest performance reporting into `backtest/application/`, and placed cross-sectional factor metrics in `recall/metrics.py`, removing the `analysis/` top-level package.
- Reserved `output/` for all project-local data files, snapshots, caches, logs, checkpoints, and generated reports. Expanded Git ignores for common dataset formats while allowing JSON configuration files under `config/`.
- Reorganized shared runtime into `engine/`, `execution/`, `market_data/`, `analysis/`, and `backtest/`; kept stage responsibilities in `recall/`, `ranker/`, and `portfolio/`. Removed unused analysis/cache helpers and the in-process Hephaestus inference mode. Archived historical all-in-one strategies and old converters. Ranking model modules use the `ranker_` prefix.
- Moved project-local prediction and metadata files under the Git-ignored `output/archive/legacy_project_inputs/`; supported run configs use external data paths.
- Redirected the model backtest's prediction input to the existing external Hephaestus-Forge export and documented external ownership for market and prediction data.
- Renamed the generic research package and entry point to `recall_pipeline`, added `run_recall`, `run_rank`, and `run_portfolio` commands, and kept generated results under `output/recall_pipeline/` with `recall/`, `rank/`, and `portfolio/` phase folders.
- Kept all factor-pipeline results under the configured `output/` run directory and renamed phase output folders to `recall/`, `rank/`, and `portfolio/`. Run manifests now reference these semantic paths.
- Moved the supported model backtest runner into `src/backtest/model_backtest.py`, added a package CLI entry point, and archived one-off scripts under `archive/legacy_scripts/` so the root `scripts/` directory can be retired.
- Archived obsolete Windows Task Scheduler registration helpers and legacy daily export entry points after confirming the current scheduling manager has no Atropos commands.
- Standardized standalone full-strategy backtests under the Git-ignored `output/end_to_end_backtests/` directory. Factor research backtests remain grouped under their `stage1/`, `stage2/`, and `stage3/` outputs. Archived existing `results/` artifacts under `output/archive/historical_results/` and redirected retained legacy writers to `output/legacy_backtests/`.
- Added optional Stage 1 cross-sectional market-cap and industry neutralization. Exposures are read from point-in-time metadata, included in reproducibility fingerprints, and missing requested exposures fail explicitly.
- Added an independently rerunnable factor pipeline for daily factor holdings, IC/RankIC/ICIR, long-versus-bottom diagnostics, factor-correlation redundancy, ranked stock selection, cash-aware position allocation, and event-engine backtests. Daily artifacts are checksummed under the ignored `output/recall_pipeline/` directory.
- Added explicit `exploratory` and `published` factor lifecycle states. Stage 1 evaluates both, records a factor catalog, and emits versioned release artifacts for reviewed factors. Stage 2 selects published factors by default, with an explicit scope for controlled exploratory experiments.
- Anchored the repository-level `/output/` ignore rule and added a run-level manifest with stage configurations, input snapshots, code fingerprint, Git provenance when available, and stage-manifest checksums.
- Updated the architecture, configuration contract, agent guide, development guide, and documentation index for the three-stage factor workflow. Added `docs/USER_GUIDE.md` with data preparation, commands, output interpretation, reproducibility, and point-in-time timing rules.
- Added a date-limited data-source view for custom factors, causal-history regression tests, matched the vectorized momentum lookback to its original calendar window, and made illiquidity scores independent of adjusted-price scale.
- Changed overlapping multi-session forward-label summaries to report sample means and medians without annualizing them as daily portfolio returns. Added a Chinese guide that explains stage execution, metrics, data requirements, and timing limits.
- Extracted complete backtest dependency wiring into `application.backtest` while preserving `backtest.run.run_backtest`.
- Added the `python -m backtest` entry point and project metadata for reproducible installation and test discovery.
- Moved installable application code into `src/backtest/` and retained compatibility shims for existing Windows imports and launch commands.
- Organized legacy runners and diagnostics under `archive/legacy_scripts/`, centralized prediction paths under `data/predictions/`, and archived dated prediction exports without deleting them.
- Centralized model-strategy construction in `application.factory`, added an explicit prediction-to-bar-source attachment API, and moved manual diagnostics out of the supported backtest directory.
- Renamed the run-configuration directory to `config/` and updated project examples and runner help text.
- Added an agent handoff guide, architecture constraints, configuration guide, and decision records; made test fixtures independent of process-randomized hashes.
- Documented package boundaries, development checks, and the separation between Atropos backtesting and Hephaestus-Forge training.
- Added a repeatable development gate with Ruff formatting, linting, pre-commit hooks, and CI coverage for maintained code and the supported model runner.
- Applied one formatter policy across the complete Python tree, including retained scripts, while keeping lint scope limited to supported maintained code.
- Rewrote the architecture and architecture-constraints documents in Chinese and added system-context, module-dependency, runtime-sequence, and data-flow diagrams.
