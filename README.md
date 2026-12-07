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

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
