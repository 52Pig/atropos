# Agent guide

This document is the shortest path for an agent taking over Atropos. Read it
after the root `AGENTS.md`, then follow the links for the area being changed.

For changes between recall and ranking, start with the [fusion design](recall_fusion/README.md). The [implementation checklist](recall_fusion/IMPLEMENTATION.md) covers migration and replay. The [experiment plan](recall_fusion/EXPERIMENTS.md) separates fixed-budget tests from capacity tests. The fusion CLI supports historical F00–F03, F07, F12–F22 replay. Production handoff remains gated.

## Mission and system boundary

Use `recall-fusion-backtest-report` from AweKit whenever optimizing multi-route candidate fusion or preparing a fusion report. Follow the [project routing rules](../AGENTS.md) for related recall and ranking tasks.

Atropos provides deterministic historical simulation for China A share
strategies. It owns data adapters, strategy
execution, portfolio state, simulated brokerage, risk controls, and reports.

Apply [project boundaries](PROJECT_BOUNDARIES.md) to every development task.
quant_etl owns sample and feature datasets. Hephaestus-Forge trains, validates
and exports models. Atropos performs inference and simulation, retains external
prediction input support and enforces decision-time availability.

The package trading path is simulated. Operational score exporters write
files for external consumers; they do not place broker orders.

## First five minutes

From `D:\software\atropos`:

```powershell
Get-ChildItem -Force
Get-Content AGENTS.md
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m backtest --help
```

Before a real data run, inspect the selected JSON under `config/`. Its paths
can point to large local datasets outside this project. Use validation first:

```powershell
.\.venv\Scripts\python.exe -m backtest --config config\model_backtest.json --validate-only
```

Do not launch a full run merely to discover whether a path or prediction file
is valid.

## Where a change belongs

| Need | Location | Keep out of |
|---|---|---|
| Event ordering or simulation lifecycle | `src/engine/` | CLI and scripts |
| CSV or prediction loading | `src/market_data/` | strategy implementations |
| Event strategy lifecycle | `src/engine/strategy.py` | stage-specific selection logic |
| Orders, fills, costs, market rules | `src/execution/` | strategies and CLI |
| Positions, sizing, and allocation | `src/portfolio/` | data adapters |
| Portfolio risk limits | `src/portfolio/risk_limits.py` | ad hoc runner checks |
| Composition, reports, and performance metrics | `src/backtest/application/` | engine state mutation |
| Cross-sectional factor metrics | `src/recall/metrics.py` | order execution and portfolio mutation |
| One independent Stage 1 factor route per script | `src/recall/` | Stage 2 and CLI code |
| Stage 2 score ranking | `src/ranker/` | recall implementations |
| Stage orchestration, metrics, and artifact verification | `src/backtest/recall_pipeline/` | factor strategy implementations |
| Shared recall/ranking evaluation datasets | `src/backtest/recall_pipeline/evaluation_dataset.py` (CLI and v1), `evaluation_v2.py` (high-price stress labels) | recall route modules and strategy inputs |
| Stable commands | package CLI in `src/backtest/` | project root |
| Run inputs | `config/` | hard coded Python constants |
| Historical experiments | `archive/legacy_scripts/` | supported command surface |

## Runtime contract

The supported composition path is:

```text
CLI -> application.backtest -> application.factory
    -> data source + validator
    -> portfolio + broker + fill/cost model + risk limits
    -> strategy + engine event loop
    -> completed context -> backtest application reports
```

The factory is the single place for shared concrete wiring. A new runner may
provide a strategy or a specialized adapter, but it should reuse the factory
for the common runtime and should not duplicate broker, cost, portfolio, and
risk construction.

The research pipeline has three explicit file boundaries. Stage 1 writes
factor holdings and diagnostics for both exploratory and published factors.
Published factors include a versioned review record. Stage 2 reads published
factors by default and verifies Stage 1 before writing stock scores. Stage 3
reads and verifies Stage 2 before writing stock and cash weights. Research
backtests use the same application factory, event engine, broker, fill model,
costs, T+1 settlement, and risk limits.

## Invariants to protect

- A prediction can only be consumed at or after its declared availability
  time. Never use a future row to make an earlier decision.
- Orders submitted from a session decision are processed by the configured
  next session fill model; do not introduce same bar fills accidentally.
- A share purchase follows the configured T+1 settlement rule and lot size.
- Price limits, suspensions, corporate actions, costs, and participation caps
  remain execution concerns, not strategy shortcuts.
- Relative paths in JSON resolve against the JSON file directory. Do not make a
  run depend on the current working directory.
- Producer-owned inputs remain external. Local data snapshots, caches, and
  generated output belong under Git-ignored `output/`, never in `src/`.

## Standard change loop

1. Identify the layer and read its existing tests before editing.
2. Prefer a small reusable service or factory function over copied setup.
3. Add a deterministic focused test for changed behavior.
4. Update architecture or configuration documentation when a boundary changes.
5. Run the verification commands below and inspect the final file tree.

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m compileall -q src
.\.venv\Scripts\python.exe -m ruff format --check .
.\.venv\Scripts\python.exe -m ruff check src/backtest src/engine src/execution src/market_data src/recall src/ranker src/portfolio src/utils tests
.\.venv\Scripts\python.exe -m backtest --help
.\.venv\Scripts\python.exe -m backtest.model_backtest --help
.\.venv\Scripts\python.exe -m backtest.run_recall --help
.\.venv\Scripts\python.exe -m backtest.run_rank --help
.\.venv\Scripts\python.exe -m backtest.run_portfolio --help
```

For research changes, read [`USER_GUIDE.md`](USER_GUIDE.md) and
[`RECALL_PIPELINE.md`](RECALL_PIPELINE.md). Confirm the
CSV input convention, the configured price-adjustment meaning, and the
after-close signal contract before running a real dataset. Add deterministic
tests when changing factor lifecycle transitions or selection scope. The
current factor CLI does not consume the daily PIT JSON Lines directory
directly.

These checks are also run by `.github/workflows/ci.yml`. Formatting covers all
Python files. Lint covers maintained package code, tests, and the supported
model runner. Historical research and training experiments remain outside the
lint scope because they are retained for reference rather than supported as
reusable commands.

## Handoff template

```text
Scope:
Changed files:
Behavioral changes:
Verification:
External prerequisites:
Known risks or follow ups:
```

## Current project state

- CLI and application package: `src/backtest/`; shared runtime packages live beside it in `src/`.
- Compatibility shims: root `run.py`, `config.py`, and module entry points.
  Install the editable package before using package imports from the project
  directory. The project-local `atropos/` launcher shim has been retired.
- Supported run configurations: `config/`.
- Market data and prediction inputs: external paths declared in the run config.
- Standalone full-strategy backtests: `output/end_to_end_backtests/`.
- Factor research outputs: `output/recall_pipeline/<pipeline>/<run>/recall|rank|portfolio/`.
- Archived historical backtest artifacts: `output/archive/historical_results/`.
- Fingerprinted three-stage factor research artifacts: `output/recall_pipeline/`.

- For standalone Stage 2, follow the [local handoff contract](ranker/DELIVERY.md). Keep generated pools, predictions and evaluations under `output/rank_pipeline/`. Verify `git ls-files output` is empty before committing.
- Factor research user manual: `docs/USER_GUIDE.md`.
- Training experiments under `archive/legacy_scripts/research/training/` are
  historical material. They do not make training part of the supported workflow;
  active training belongs to Hephaestus-Forge.
