# factorlab

> **Now live as an interactive web tool at https://fatihhekimoglu-platform.vercel.app/tools/factorlab** — part of the fatihhekimoglu.com quantitative-tools platform. The Streamlit app here remains usable for local development; the hosted version uses the same compute library wrapped in a FastAPI backend.

Factor regression and asset-pricing diagnostics for Python. CAPM, Fama-French 3/5/6, Carhart 4, GRS, rolling exposures, return attribution, and plain-English interpretation.

[![CI](https://github.com/FatihHekim0glu/factorlab/actions/workflows/ci.yml/badge.svg)](https://github.com/FatihHekim0glu/factorlab/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/FatihHekim0glu/factorlab/blob/main/LICENSE)
[![codecov](https://codecov.io/gh/FatihHekim0glu/factorlab/branch/main/graph/badge.svg)](https://codecov.io/gh/FatihHekim0glu/factorlab)

## Install

```bash
# Library only (numpy + pandas + scipy + statsmodels)
pip install git+https://github.com/FatihHekim0glu/factorlab.git@main

# With Ken French and yfinance loaders
pip install "factorlab[data] @ git+https://github.com/FatihHekim0glu/factorlab.git@main"

# Full install (data + linearmodels + Streamlit dashboard + dev tooling)
pip install "factorlab[all] @ git+https://github.com/FatihHekim0glu/factorlab.git@main"
```

Tagged releases (`@v0.1.0`, etc.) will be available once the first version is cut; track `@main` until then.

## Quick start

```python
import factorlab as fl

# Requires the [data] extra. The Ken French dataset is monthly, so we
# resample yfinance's daily returns to month-end before fitting.
factors = fl.load_ff_factors("F-F_Research_Data_5_Factors_2x3")
ret = fl.load_returns("AAPL")["AAPL"]
ret = fl.resample_to_monthly(ret)

res = fl.ff5(ret, factors)
print(fl.interpret(res))
# Apple has very strong positive exposure to the market factor
# (beta=1.18, t=21.4). Value loading is not statistically distinguishable
# from zero (HML=-0.04, p=0.31). It loads negatively on the profitability
# factor (RMW=-0.18, significant at the 1% level). After accounting for
# factor exposures, the asset earned +6.1% annualized alpha (p=0.013,
# statistically significant at the 5% level). The FF5 model explains 71%
# of the asset's return variance.
```

### Streamlit dashboard

```bash
uv run streamlit run app/streamlit_app.py
```

Requires the `[dashboard]` extra.

## What's included

- Data loaders for Kenneth French factor library and equity returns
- Regression engine with HAC (Newey-West) standard errors as the default
- Rolling factor exposures with configurable window and step
- Return attribution waterfall decomposing performance into factor contributions
- Diagnostics suite covering residual autocorrelation, heteroskedasticity, and normality
- GRS test for joint significance of pricing errors across a panel of assets
- Streamlit dashboard for interactive exploration of factor exposures

## Why this library

- HAC errors are the default, not an opt-in flag tucked away in a parameter
- `interpret()` turns a regression into a paragraph of plain English you can paste into a report
- The GRS test ships natively and works without requiring `linearmodels`

## Development

```bash
git clone https://github.com/FatihHekim0glu/factorlab.git
cd factorlab
uv sync --all-extras
uv run pytest
```

## License

MIT. See [LICENSE](LICENSE) for the full text.
