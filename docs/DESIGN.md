# Design notes

This is a flat list of architectural decisions, recorded for future maintainers
(including future me). Each item is short on purpose: it states the choice, the
forces, and what would cause us to revisit.

## 1. Why `src/` layout

We adopt the `src/` layout (`src/factorlab/...`) rather than a flat package.
Importing `factorlab` during tests then requires the installed wheel rather than
the working tree, which catches packaging mistakes early (a missing
`__init__.py`, a forgotten `package-data` entry, etc.) and prevents accidental
imports of test-only modules. Cost: one extra line in `pyproject.toml`. Worth
it. Would revisit only if we drop `pyproject.toml` altogether.

## 2. Why hatchling

Hatchling is the PEP 517 build backend used here. It is the reference backend
for `hatch`, supports dynamic version reading from `__init__.py`, and produces
deterministic wheels without a `setup.py`. We considered `poetry-core` but
rejected it because it pins to a non-PEP-621 metadata layout. We considered
`setuptools` and rejected it because the configuration surface area is far
larger than we need.

## 3. Why statsmodels and not scikit-learn

We need standard errors, t-statistics, HAC covariance estimators, and access to
the residual vector. `sklearn.linear_model.LinearRegression` exposes coefficients
and that is it. Re-implementing inference on top of sklearn for the sake of a
single dependency was not a trade we were willing to make. `statsmodels` gives
us `OLS`, `cov_type="HAC"`, the residual diagnostics suite, and a
well-tested results object.

## 4. Why HAC default (not opt-in)

Monthly factor returns are mildly autocorrelated and heteroskedastic. Reporting
i.i.d. OLS standard errors as the default tempts users into over-confident
inference. We make HAC (Newey-West) the default and require an explicit
`cov_type="nonrobust"` to opt out. The cost is that beginners see slightly
larger SEs than they would in a finance textbook; the benefit is that t-stats
the library prints are the t-stats a referee would want.

## 5. Why monthly frequency default

Fama-French factor data is published monthly. The original FF3/FF5 papers, the
SPIVA scorecards, and the Carhart momentum work all use monthly observations.
Daily factor regressions invite microstructure noise and require careful
return-syncing across exchanges. Library default is monthly; daily and weekly
are supported but the user must pass `frequency=` explicitly.

## 6. Why FF6 default model

When users call `factorlab.diagnose()` without specifying a model, we run FF6
(Mkt-RF, SMB, HML, RMW, CMA, MOM). FF3 leaves momentum unpriced; FF5 leaves
momentum unpriced; FF6 captures it. Empirically the momentum factor explains a
non-trivial fraction of single-stock and fund-level returns that FF5 attributes
to alpha, especially over 2019-2022. CAPM as a default would be misleading by
omission.

## 7. Why an in-house GRS implementation

`linearmodels` ships a GRS implementation, but pulling `linearmodels` into the
runtime closure adds `pyarrow`, `pyhdfe`, and several transitive deps for a
single function. Our `factorlab.grs_test` is roughly 30 lines of numpy and a
finite-sample F-distribution call from scipy. We keep `linearmodels` as a
**test-only** extra to validate that our coefficients match theirs.

## 8. Why the Newey-West auto-lag rule `int(floor(4 * (T / 100) ** (2 / 9)))`

When the user does not pass `hac_lags`, we derive it from sample size using the
Newey-West rule reported in Greene (Econometric Analysis, 7e, table 20.5) and
adopted by `statsmodels`. The cube-root-times-T-to-the-two-ninths growth rate is
the bandwidth that minimises asymptotic MSE under standard regularity
conditions. For T=240 that gives lag=5, which is what we have been hand-coding
in research notebooks for years anyway.

## 9. Why kaleido pinned to 0.2.1

The Streamlit Cloud Linux image bundles `kaleido==0.2.1` and the next version
(0.2.2) breaks PNG export in headless containers as of writing. Pinning matches
the deployment environment exactly. When Streamlit Cloud upgrades, so will we;
until then this pin is load-bearing.

## 10. Why we excluded percent-vs-decimal as a runtime check

A natural defensive check would be: "if any return magnitude exceeds 1.0, the
user probably passed percentages instead of decimals; warn or raise." We
considered this and rejected it. Cryptocurrencies, leveraged ETFs, and tail
events in daily samples can all produce >100% returns legitimately. A
heuristic that fires on real data more often than on user error is worse than
no check. Instead we enforce the decimal convention at the **data layer**:
`load_returns`, `load_ff_factors`, and `build_factor_set` all return decimals,
documented in their docstrings, and the test suite asserts the convention.
Anything downstream that breaks if a user hand-builds a percentage frame is the
user's problem to fix, not ours to silently paper over.
