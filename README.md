# Atropos

[Stage 2 directory layout and rerun rules](docs/ranker/INFERENCE.md#排序输出目录) cover local pools and model runs under `output/rank_pipeline/`. See the [handoff contract](docs/ranker/DELIVERY.md) for training and inference inputs. Existing pipeline runs retain their original paths.

Atropos is a local research and event-driven backtesting system for China A-share strategies. It simulates portfolio decisions, A-share execution constraints, transaction costs, T+1 settlement, risk limits, and performance reporting. Under the [project boundaries](docs/PROJECT_BOUNDARIES.md), quant_etl produces samples and features, Hephaestus-Forge trains and exports models, and Atropos owns inference and backtesting with support for external prediction files. Training scripts remain historical research material and are not part of the supported backtest workflow.

## Quick start

Create the local environment and install the project from `D:\software\atropos`:

```powershell
python -m venv .venv
New-Item -ItemType Directory -Force output\build | Out-Null
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".[dev,reports,research]"
```

Then run from the project directory:

```powershell
cd D:\software\atropos
.\.venv\Scripts\python.exe -m backtest --help
.\.venv\Scripts\python.exe -m backtest.model_backtest --help
.\.venv\Scripts\python.exe -m backtest --config config\model_backtest.json
```

The installed console commands are also available:

```powershell
.\.venv\Scripts\atropos-backtest.exe --config config\model_backtest.json
.\.venv\Scripts\atropos-model-backtest.exe --help
```

The repository's data paths and prediction files may point to external local drives. Review each JSON config before running; a backtest can scan a large dataset and write reports under its configured output directory. Use `--validate-only` to validate inputs without starting a simulation.

## Project map

| Path | Responsibility |
|---|---|
| `src/backtest/` | CLI, run configuration, application services, and research orchestration |
| `src/backtest/application/` | Dependency assembly, validation, performance statistics, and reports |
| `src/engine/` | Event bus, simulation clock, runtime context, strategy lifecycle, and event loop |
| `src/market_data/` | Market-data schemas, data sources, validation, and prediction loading |
| `src/execution/` | Orders, fill simulation, A-share market rules, costs, and reconciliation |
| `src/recall/metrics.py` | Cross-sectional factor evaluation metrics |
| `src/recall/` | Factor API and one Python module per recall route |
| `src/ranker/` | Stage 2 ranking models |
| `src/portfolio/` | Portfolio state, sizing, allocation, and rebalancing |
| `src/portfolio/risk_limits.py` | Position, sector, and leverage safeguards enforced by the backtest engine |
| `src/backtest/recall_pipeline/` | Cross-stage orchestration, metrics, storage, and point-in-time guards |
| [`src/recall_fusion/`](src/recall_fusion/README.md) | Reserved for [candidate fusion](docs/recall_fusion/README.md) between parallel recall and ranking. Design only |
| `src/utils/` | Shared calendar, time, and numerical utilities |
| `output/` | Git-ignored run artifacts and archived local data |
| `config/` | Reproducible JSON run configurations |
| `tests/` | Offline unit and integration tests |
| `archive/legacy_scripts/` | Retained one-off scripts and historical experiments |
| `output/end_to_end_backtests/` | Standalone full-strategy backtest reports; ignored by Git |
| `output/recall_pipeline/` | Local, fingerprinted daily research artifacts; ignored by Git |
| `output/recall_fusion_pipeline/` | Planned location for frozen candidate pools, route evidence and fusion diagnostics. Existing ranking pools stay in place |
| `output/evaluation_datasets/` | Shared, versioned offline evaluation labels for recall and ranking; ignored by Git |
| `output/recall_pipeline/<pipeline>/<run_id>/evaluations/<evaluation_id>/` | Run-specific recall/ranking evaluation tables, manifests, and HTML reports; separate from the shared label dataset |
| `output/archive/historical_results/` | Preserved reports and snapshots from older runs |
| `output/archive/legacy_project_inputs/` | Preserved former local prediction and metadata files; Git-ignored |

The supported shared-label builder is `python -m backtest.build_evaluation_dataset`.
Use `--version v2` for the current next-session-high stress label contract.
The v2 dataset is stored under `output/evaluation_datasets/recall_rank_targets/v2/`.
Evaluation results are written under the corresponding recall run's `evaluations/`
directory and are never stored inside the shared label dataset.

All project-local data, predictions, snapshots, caches, logs, checkpoints, and
generated reports belong under the repository-root `/output/`, which is ignored
by Git. Raw producer data can remain at its external source path and is
referenced by configuration. Do not place data files in source, test,
documentation, archive, or configuration directories. `config/` is reserved
for JSON configuration files. Each research run
includes a `run_manifest.json` index and stage manifests containing model and
strategy parameters, input snapshots, code fingerprints, Git commit when
available, and output checksums.

Research results and intermediate caches stay in
`output/recall_pipeline/<pipeline>/<run_id>/`. Its domain folders are
`recall/`, `rank/`, and `portfolio/`, with the run-level index beside them.

The maintained source uses a small set of top-level domain packages. `backtest` owns CLI entry points, configuration, application wiring, and research orchestration. The reusable simulation engine, execution rules, and market-data adapters remain in their own top-level packages. `recall`, `ranker`, `portfolio`, and `utils` own stage-specific or shared logic. Install in editable mode to use `import backtest` and `python -m backtest`. Each recall module exports `create_factor(params, name)` and is selected by its module name in the factor configuration.

## Common commands

Run these from `D:\software\atropos` through the local `.venv` environment:

```powershell
# Run all project tests (pytest is restricted to tests/ in pyproject.toml)
.\.venv\Scripts\python.exe -m pytest

# Check formatting and linting for maintained code
.\.venv\Scripts\python.exe -m ruff format --check .
.\.venv\Scripts\python.exe -m ruff check src/backtest src/engine src/execution src/market_data src/recall src/ranker src/portfolio src/utils tests

# Validate a run configuration and its data
.\.venv\Scripts\python.exe -m backtest --config config\model_backtest.json --validate-only

# Write output to a separate run directory
.\.venv\Scripts\python.exe -m backtest --config config\model_backtest.json --output output\end_to_end_backtests\my_run

# Copy the example, set the local market-data directory, then run stages
Copy-Item config\recall_pipeline.example.json config\recall_pipeline.local.json
.\.venv\Scripts\python.exe -m backtest.run_recall --config config\recall_pipeline.local.json
.\.venv\Scripts\python.exe -m backtest.run_rank --config config\recall_pipeline.local.json
.\.venv\Scripts\python.exe -m backtest.run_portfolio --config config\recall_pipeline.local.json
```

The example marks its factors as exploratory. The three commands run recall,
ranking, and portfolio phases respectively. Use `python -m backtest.recall_pipeline
all --config config\recall_pipeline.local.json` to run all phases in sequence.
See [`docs/USER_GUIDE.md`](docs/USER_GUIDE.md) for configuration and results.

The factor pipeline writes one selected-holdings file per factor and session,
then daily stock scores and daily stock/cash weights. Set a valid local CSV
market-data directory in the copied configuration before running. The factor
pipeline reads per-stock daily CSV files. Use `python -m backtest.prepare_recall_market`
to prepare these inputs from historical PIT minute partitions. See
[`docs/USER_GUIDE.md`](docs/USER_GUIDE.md) for the complete Chinese user manual.
See [`docs/RECALL_PIPELINE.md`](docs/RECALL_PIPELINE.md) for
stage metrics, artifact schemas, and extension points.

Each completed recall, ranking, or portfolio backtest automatically writes a
versioned HTML report under that stage's `report.html` index and
`reports/<role>/<name>/<version>/report.html`. Reports include strategy and CSI
300 return and risk metrics, with NAV and drawdown plotted together. They are
checksummed in the stage manifest and remain under the Git-ignored `output/`.

## Documentation map

See [`docs/README.md`](docs/README.md) for the documentation index, including
the recall strategy summary and one detailed page per strategy.

The supported code path, configuration contract, and generated artifact
locations are documented above. `config/` contains run inputs, external paths
provide market data and model predictions, and `output/` contains generated
run artifacts. `output/archive/historical_results/` retains reports from older
workflows. Research outputs are grouped under each run's `recall/`, `rank/`,
and `portfolio/` directories.
Historical runners and diagnostics under `archive/legacy_scripts/` are retained
for reference; they are not interchangeable with the package CLI.
