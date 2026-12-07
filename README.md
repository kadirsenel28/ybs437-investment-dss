# AI-Based Personal Investment Decision-Support System (YBS437)

**Team:** Abdulkadir Şenel, Enes Arda Ersöz, Poyraz Kaan Akyol  
**Live Prototype:** https://ybs437-investment-dss-bumuyvwq4c5tqdjmsxvfey.streamlit.app

## Overview
An educational, risk-budgeted personal investment decision-support system for retail investors in Turkey. It combines:
1. **Risk Profile Classifier:** Multinomial Logistic Regression with a safety threshold ($P(\text{tier}) \ge 0.60$) to reduce over-risking of Conservative users.
2. **30-Day Volatility Forecaster:** Ridge Regression + persistence/mean blend trained on chronological splits with a 21-day embargo (`2020–2026`).
3. **Portfolio Optimizer:** Evaluates 1,771 candidate allocations on a 5% grid subject to profile risk ceilings ($\le 5\%$, $\le 9\%$, $\le 16\%$) and outputs deterministic TRY rebalancing steps.

## Repository Structure
* `app.py` — Interactive Streamlit web application (model training, guardrail checks, scenario table, and rule-based explanation).
* `frozen_prices_2020_2026.csv` — Frozen daily market dataset (`XU100.IS`, `USDTRY=X`, `GC=F`, 2020–2026) for full reproducibility.
* `requirements.txt` — Python dependencies.
## Data Documentation

### 1. Market Data (`frozen_prices_2020_2026.csv`)
* **Source:** Yahoo Finance (`yfinance`, daily adjusted close prices), frozen on `2026-09-30` for reproducibility (MD5: `0fd30d13f0842ae0b897234635cdb90d`).
* **Date Range & Size:** `2020-01-02` to `2026-09-30` (1,760 business days after business-day alignment and forward/backward filling of holiday gaps: `GC=F: 63`, `USDTRY=X: 5`, `XU100.IS: 77`).
* **Asset Classes & Target:**
  * `Shares`: Daily returns of `XU100.IS` (BIST 100), clipped at 0.1% / 99.9% quantiles.
  * `FX_Gold`: Equal-weighted composite (50% `USDTRY=X` + 50% TRY-denominated `GC=F`).
  * `Funds`: Modelled composite (`0.60 * Shares + 0.30 * FX_Gold + drift + noise`).
  * `Cash_Deposit`: Regime-based TRY deposit benchmark (18% pre-2023, 30% in 2023, 45% in 2024–2026).
  * **Target:** Next-21-trading-day annualized volatility; chronological split with a 21-day embargo (`Train: 2020–2023`, `Validation: 2024`, `Test: 2025–2026`).

### 2. Synthetic Investor Dataset (Generated in `app.py`, `seed=42`)
* **Size:** 1,000 synthetic users (800 train / 200 stratified test) with 5 features: `Age` (20–65), `Horizon_Months` (3–60), `Loss_Tolerance_1_5`, `Income_Stability_1_5`, and `Fin_Literacy_1_5`.
* **Labels:** `Conservative`, `Balanced`, `Growth` derived from a rule-based suitability score plus Gaussian noise $\mathcal{N}(0, 6.5^2)$.
* **Limitation:** Synthetic user data is used strictly to demonstrate and test the pipeline; it is not real investor data.
## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
