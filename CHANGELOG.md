# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-05-20

### Added

- **Regression engine** (`models.py`): `run_regression` with HAC standard
  errors and Newey-West auto-lag selection by default; preset wrappers
  `capm`, `ff3`, `carhart4`, `ff5`, `ff6`; `compare_models` for side-by-
  side model tables; frozen `RegressionResult` dataclass with full
  inference fields and a `summary()` / `to_dict()` / `coef_table()` API.
- **Data layer** (`data.py`): `load_ff_factors` for the Ken French data
  library with parquet caching and the `-99.99` / `-999.0` missing-data
  sentinels stripped before percent→decimal conversion; `load_returns`
  via yfinance with a Stooq fallback over a `curl_cffi` impersonating
  session; `build_factor_set` for named model presets; `resample_to_monthly`
  (`min_count=1` so empty months map to NaN, not 0); `compute_excess_returns`.
- **Rolling regressions** (`rolling.py`): `rolling_regression` returning a
  frozen `RollingResult` with `.ci_band(factor)`; convenience wrappers
  `rolling_alpha`, `rolling_beta`, `rolling_r_squared`.
- **Attribution** (`attribution.py`): `attribution` returning a frozen
  `AttributionResult` with closure-gap validation (>5 bps annualised
  triggers a warning); `attribution_by_period` for time-bucketed splits;
  `waterfall_frame` returning a plot-ready DataFrame.
- **GRS test** (`grs.py`): hand-rolled implementation of the
  Gibbons-Ross-Shanken (1989) joint test under the canonical
  `Σ̂ = (1/T) E'E` convention, with `alpha_vector` and `max_sharpe_squared`
  helpers and a tiered-interpretation `summary()`. No `linearmodels`
  dependency at runtime.
- **Diagnostics** (`diagnostics.py`): `diagnose` returning a frozen
  `DiagnosticReport` (Durbin-Watson, Breusch-Pagan, White, Jarque-Bera,
  per-factor VIF, condition number, top-N Cook's distance, leverage
  flagging) with an action-oriented `report()` prose summary; `vif`,
  `cooks_distance`, `chow_test`, `rolling_stability_flag`.
- **Tables** (`tables.py`): `regression_table`, `compare_table` (with
  significance stars and parenthesised SEs), `coefficient_grid` (for
  heatmaps), `ascii_table` (80-char terminal-safe), `latex_table` with
  optional label/caption.
- **Plain-English `interpret()`** (`interpret.py`): generates a multi-
  sentence paragraph describing each factor loading, gates directional
  tilt sentences on statistical significance, and reports the alpha and
  R² in human terms; `interpret_short` and `interpret_attribution`.
- **Streamlit dashboard** (`app/streamlit_app.py`): three-tab interface
  (single-asset, multi-asset, attribution) with shared sidebar controls
  and a residual-diagnostics expander.
- **Plotting** (`plots.py`): `plot_waterfall`, `plot_rolling_exposures`
  (with confidence bands), `plot_factor_heatmap`, `plot_alpha_bars`,
  `plot_residual_diagnostics`; Okabe-Ito colourblind-safe palette.
- **Tests**: 346 tests covering hand-calculations, property invariants
  (via Hypothesis), library parity vs `linearmodels.asset_pricing`, and
  mock-based data-layer coverage. Overall ~96% line coverage.
- **Tooling**: hatchling build backend, `py.typed` marker, ruff +
  mypy (default + strict) configured to zero errors, CI matrix over
  Python 3.10 / 3.11 / 3.12, `uv.lock` committed for reproducible installs.
- **Docs**: `docs/CONTRIBUTING.md` and `docs/DESIGN.md` (ten architectural
  decisions covering HAC default, monthly default, FF6 default, in-house
  GRS, Newey-West auto-lag, etc.).
- **Notebooks**: `00_setup_and_data.ipynb` and `01_case_study_arkk.ipynb`
  (Cathie Wood / ARK Innovation ETF factor-teardown case study).

[Unreleased]: https://github.com/FatihHekim0glu/factorlab/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/FatihHekim0glu/factorlab/releases/tag/v0.1.0
