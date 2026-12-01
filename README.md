<div align="center">

# 📈 AlphaEdge: AI-Powered Multi-Market Portfolio Manager

**A quantitative portfolio system with a fully automated daily MLOps pipeline**

Machine-learning driven stock selection and portfolio allocation, deployed on the CAC40 with an architecture designed to extend to other markets.

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://cac40-smart-portfolio-asset.streamlit.app/)
[![MLflow Registry](https://img.shields.io/badge/MLflow-Model%20Registry-0194E2.svg)](https://soradata-alphaedge-registry.hf.space)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code Style: Black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

[🌐 **Live Dashboard**](https://cac40-smart-portfolio-asset.streamlit.app/) •
[📊 **Performance**](#-performance) •
[🏗️ **Architecture**](#️-architecture) •
[🚀 **Quick Start**](#-quick-start) •
[👥 **Authors**](#-authors) •
[🐛 **Issues**](https://github.com/mathiawelia-cyber/Alphaedge-quant-analytics/issues)

</div>

---

## 🎯 Overview

AlphaEdge predicts, every month, which stocks of an index are likely to deliver a positive return, then turns those predictions into a risk-controlled portfolio.

It combines in a single codebase:

- **Feature engineering** on daily price data (momentum, risk, liquidity, technical indicators)
- **An ensemble classifier** (XGBoost + LightGBM + Ridge, stacked) that outputs an upside probability per stock
- **Portfolio optimization** (Black-Litterman + CVaR minimization)
- **A daily automated pipeline** (GitHub Actions) that refreshes data, signals and the dashboard
- **A model registry and promotion workflow** (MLflow) so that a new model only goes live if it beats the current champion

The production setup targets the **CAC40**. Market-specific settings live in `config/markets/`, so other universes can be added without touching the core code.

---

## 🌟 Core Features

### 🧠 Machine Learning
- Stacked ensemble: **XGBoost + LightGBM + calibrated Ridge**, combined by a **Logistic Regression** meta-model
- Hyperparameter search with **Optuna**, validated with **purged cross-validation and embargo** to avoid temporal leakage
- **Walk-forward evaluation** and a **shadow test** against the current champion before any promotion

### ⚖️ Portfolio Construction
- **Black-Litterman**, with views derived from the model's upside probabilities
- **EfficientCVaR (95%)** to control tail risk, with weight bounds
- **Ledoit-Wolf** covariance shrinkage for stable estimates
- Monthly rebalancing with turnover, transaction costs and management fees; equal-weight fallback if the optimizer fails

### ☁️ MLOps
- Daily scheduled run (Mon-Fri) via GitHub Actions, plus manual trigger
- **MLflow** registry with a `champion` alias; artifacts stored on Hugging Face
- Local model fallback (`ensemble_model.pkl` + `model_card.json`) if the remote registry is unavailable
- Hugging Face Dataset used as the single source of truth for the dashboard

### 📊 Visualization
- Streamlit dashboard: KPIs, strategy vs benchmark, drawdown, allocation, daily signals, model details, rebalance history

---

## 📸 Dashboard Preview

<div align="center">

| Portfolio Performance | AI Trading Signals |
|:---:|:---:|
| ![Dashboard Overview](docs/images/Dashboard.png) | ![Trading Signals](docs/images/Signal.png) |

</div>

---

## 📊 Performance

> ⚠️ Backtest results, **not live trading results**. Past performance does not guarantee future results.

The daily pipeline publishes the backtest (strategy vs CAC40, drawdown, turnover) to the dashboard. Since the corrections below, the backtest **only starts after the end of the model's training data**, so the curve is out-of-sample.

Latest model card (`src/models/model_card.json`), test set of the last months:

| Metric | Value |
|---|:---:|
| ROC AUC (test) | 0.58 (baseline 0.50) |
| Average precision (test) | 0.64 |
| Walk-forward AUC | 0.50 – 0.66 depending on the window |

**Backtest setup**: monthly rebalancing, 10 bps per trade (`TRANSACTION_COST`), 2 % annual management fee, universe = current CAC40 constituents _(see Limitations: survivorship bias)_.

---

## 🛠️ Corrections in this version

This repository is a copy of the original [SORADATA/Alphaedge-quant-analytics](https://github.com/SORADATA/Alphaedge-quant-analytics) with three methodological fixes in `src/pipeline/backtest.py`:

1. **Out-of-sample backtest.** The model now records the last date seen in training (`train_end_`); the dashboard backtest starts after it. Before, the 2-year backtest overlapped the training period and overstated performance.
2. **Black-Litterman views now drive the weights.** `min_cvar()` ignores expected returns, so the ML views had no effect on allocation. The optimizer now targets a return halfway between the minimum-CVaR portfolio and the best attainable Black-Litterman return. The prior is the equilibrium (equal-weight, risk aversion 2.5) instead of the noisy historical mean, which swamped the views.
3. **No same-day look-ahead.** Features are computed at the rebalancing-day close; the position now earns returns from the *next* session only.

Also: weight bounds are widened when fewer than 5 stocks are selected (3 × 20 % could not sum to 100 %, which silently forced an equal-weight fallback).

---

## 🏗️ Architecture

```mermaid
flowchart LR
    A["⏰ GitHub Actions<br/>daily, Mon-Fri"] --> B["📥 Extract<br/>yfinance"]
    B --> C["⚙️ Transform<br/>indicators + monthly aggregation"]
    C --> D["🧪 Feature Engineering<br/>momentum, risk, liquidity"]
    D --> E["🤖 Champion Model<br/>XGBoost + LightGBM + Ridge"]
    E --> F["⚖️ Portfolio Optimization<br/>Black-Litterman + CVaR"]
    F --> G["📊 Backtest & Signals<br/>monthly rebalancing"]
    G --> H[("🤗 Hugging Face<br/>Dataset")]
    H --> I["🖥️ Streamlit Dashboard"]

    subgraph Training["Training pipeline (ml_pipeline.yml)"]
        direction LR
        T1["Optuna tuning<br/>purged CV"] --> T2["Walk-forward<br/>+ shadow test"] --> T3{"Promote?"}
        T3 -- yes --> T4[("MLflow<br/>champion")]
    end

    T4 -.-> E
```

The top row is the **daily inference pipeline**; the bottom box is the **training pipeline**, which only updates the production model when a challenger beats the champion.

👉 For a step-by-step breakdown of each stage, see [`docs/architecture.md`](docs/architecture.md).

### Main Components

| Layer | Responsibility | Location |
|---|---|---|
| Extraction | Market data download, validation, incremental update | `src/extract/` |
| Transform | Cleaning, daily indicators, monthly aggregation, Fama-French betas | `src/transform/` |
| Features | Momentum, mean reversion, risk-adjusted, liquidity, seasonality | `src/features/` |
| Models | Ensemble, purged CV, training, champion loading | `src/models/` |
| Pipeline | ETL, backtest, optimization, daily run | `src/pipeline/` |
| Presentation | Streamlit dashboard | `app.py` |

---

## 🧭 Design Choices

- **Purged CV with embargo**: monthly targets overlap in time, so a standard K-fold would leak future information into training. Purging and an embargo period prevent this.
- **Stacking with out-of-fold probabilities**: the meta-model is trained on OOF predictions only, so it never sees in-sample base-model outputs.
- **Black-Litterman**: ML probabilities are used as *views* on top of a market prior, which avoids the extreme weights that raw expected-return forecasts typically produce.
- **CVaR instead of variance**: equity returns have fat tails; minimizing Expected Shortfall targets the losses that actually matter.
- **Ledoit-Wolf shrinkage**: with ~40 assets and 252 daily observations, the sample covariance matrix is noisy. Shrinkage makes the optimization more stable.
- **Champion / challenger promotion**: a new model must pass walk-forward metrics and a shadow test (`SHARPE_THRESHOLD`, `MAX_DD_THRESHOLD`) before replacing the production model.

---

## 🚀 Quick Start

### Prerequisites

- Python 3.10+
- Git
- Recommended: a virtual environment
- Optional: `HF_TOKEN` for Hugging Face sync and registry access

### Installation

```bash
git clone https://github.com/mathiawelia-cyber/Alphaedge-quant-analytics.git
cd Alphaedge-quant-analytics
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### Usage

```bash
# Launch the dashboard
streamlit run app.py

# Run the daily pipeline (extract -> features -> scoring -> optimization -> publish)
python src/pipeline/daily_run.py

# Train a new challenger model
python src/models/train.py
```

---

## 📂 Project Structure

```text
.
├── .github/workflows/        # daily_update, ml_pipeline, release, pre-release, python-app
├── config/markets/           # one config file per market (cac40.yml, nasdaq.yml, em_core.yml)
├── docs/                     # architecture.md and dashboard screenshots
├── notebooks/                # exploratory analysis
├── src/
│   ├── extract/              # MarketExtractor (yfinance)
│   ├── transform/            # MarketDataProcessor, ticker management
│   ├── features/             # alpha_features.py
│   ├── models/               # ensemble, cv, train, model_loader, local fallback models
│   ├── pipeline/             # etl, backtest, daily_run
│   └── utils/                # config, logging, metrics, math helpers
├── tests/
├── app.py                    # Streamlit dashboard
├── const.py                  # global parameters and thresholds
├── requirements.txt
├── CHANGELOG.md
└── CONTRIBUTING.md
```

---

## 🔧 Customization

### Add a new market

Create a new file in `config/markets/`, for example `sp500.yml`:

```yaml
market_name: "SP500"
benchmark_ticker: "^GSPC"
ff_region: "US"
tickers:
  - "AAPL"
  - "MSFT"
  - "NVDA"
```

`daily_run.py` loops over every market configuration, so the new market is picked up automatically. A dedicated model can be trained and stored in `src/models/<MARKET>/`.

### Key parameters

| Parameter | Role |
|---|---|
| `SHARPE_THRESHOLD` | Minimum Sharpe required for promotion |
| `MAX_DD_THRESHOLD` | Maximum drawdown allowed for promotion |
| `PROBA_MIN` | Minimum upside probability for a stock to be selected |
| `MAX_STOCKS_SELECT` | Maximum number of selected stocks |
| `MIN_STOCKS_OPTIM` | Minimum number of stocks required to run the optimizer |
| `TRANSACTION_COST` | Cost applied at each rebalance |
| `BACKTEST_YEARS` | Lookback window used in backtesting |

---

## ⚠️ Limitations

- **Survivorship bias**: the universe is based on current constituents, which flatters historical results.
- **Simplified execution**: no slippage, market impact or liquidity constraints beyond the flat transaction cost.
- **Data quality**: yfinance is a free source with occasional gaps and corporate-action errors.
- **Backtest overfitting risk**: hyperparameter tuning and repeated model selection on the same history can overstate performance.
- **Single-market validation**: results on the CAC40 do not necessarily transfer to other universes.

---

## 🤝 Contributing

Contributions are welcome through issues, discussions and pull requests. See [CONTRIBUTING.md](CONTRIBUTING.md).

Before opening a PR:

```bash
black src/ --check
flake8 src/
pytest tests/
```

---

## ⚠️ Disclaimer

This repository is for **educational and research purposes only**. It does not constitute financial advice, and past performance does not guarantee future results.

---

## 👥 Authors

- **Moussa Sissoko** ([SORADATA](https://github.com/SORADATA)): project lead, ML models and original codebase.
- **Mathias Ewakina AWELI** ([mathiawelia-cyber](https://github.com/mathiawelia-cyber)): portfolio optimization (Black-Litterman, CVaR, backtest), economic analysis and report, dashboard and automated pipeline; methodological corrections in this version.

---

## 🙏 Acknowledgments

Developed as part of the **Master 2 - Statistics Expertise for Finance & Economics** program at **Université de Lorraine**.

Built on the open-source ecosystem around Streamlit, scikit-learn, XGBoost, LightGBM, PyPortfolioOpt, Optuna and MLflow.

---

<div align="center">

**Developed by [Moussa Sissoko](https://github.com/SORADATA) & [Mathias Ewakina AWELI](https://github.com/mathiawelia-cyber)**

</div>