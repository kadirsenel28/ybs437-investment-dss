import os
import warnings
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.metrics import mean_absolute_error

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="AI-Based Personal Investment Decision-Support System",
    page_icon="📊",
    layout="wide",
)

FROZEN_PRICES = "frozen_prices_2020_2026.csv"
TICKERS = ["XU100.IS", "USDTRY=X", "GC=F"]
WINDOW = 21
EMBARGO = 21
ASSETS = ["Cash_Deposit", "FX_Gold", "Shares", "Funds"]
ASSET_LABELS = [
    "Lira Cash / Deposits",
    "Foreign Currency & Gold",
    "BIST 100 Shares",
    "Investment Funds",
]
GROWTH_POTENTIAL = np.array([38.0, 46.0, 58.0, 52.0])
CEILINGS = {"Conservative": 5.0, "Balanced": 9.0, "Growth": 16.0}
ALPHAS = [1.0, 10.0, 50.0, 100.0, 300.0, 500.0]
BLEND_GRID = [
    (a, b)
    for a in np.round(np.arange(0.50, 1.0001, 0.05), 2)
    for b in np.round(np.arange(0.0, 1.0001, 0.05), 2)
    if a + b <= 1.0 + 1e-9
]


@st.cache_resource(show_spinner="Loading market data and training M4 models...")
def load_and_train():
    np.random.seed(42)

    if os.path.exists(FROZEN_PRICES):
        raw_data = pd.read_csv(FROZEN_PRICES, index_col=0, parse_dates=True)
    else:
        import yfinance as yf
        raw_data = yf.download(
            TICKERS, start="2020-01-01", end="2026-10-01", auto_adjust=True, progress=False
        )["Close"]
        raw_data.index = pd.to_datetime(raw_data.index)
        if raw_data.index.tz is not None:
            raw_data.index = raw_data.index.tz_convert(None)

    df_prices = raw_data.copy().asfreq("B").ffill().bfill()
    df_prices["GOLD_TRY"] = (df_prices["GC=F"] * df_prices["USDTRY=X"]) / 31.1035

    df_Returns = pd.DataFrame(index=df_prices.index)
    df_Returns["Shares"] = df_prices["XU100.IS"].pct_change()
    fx_ret = df_prices["USDTRY=X"].pct_change()
    gold_ret = df_prices["GOLD_TRY"].pct_change()
    df_Returns["FX_Gold"] = 0.5 * fx_ret + 0.5 * gold_ret
    df_Returns["Funds"] = (
        0.60 * df_Returns["Shares"]
        + 0.30 * df_Returns["FX_Gold"]
        + 0.001
        + np.random.normal(0, 0.002, len(df_Returns))
    )
    daily_rates = np.where(
        df_Returns.index.year < 2023,
        0.18 / 252,
        np.where(df_Returns.index.year == 2023, 0.30 / 252, 0.45 / 252),
    )
    df_Returns["Cash_Deposit"] = daily_rates + np.random.normal(0, 0.0003, len(df_Returns))
    df_Returns = df_Returns.dropna()
    for col in ["Shares", "FX_Gold", "Funds"]:
        lo, hi = df_Returns[col].quantile([0.001, 0.999])
        df_Returns[col] = df_Returns[col].clip(lo, hi)

    # Volatility target & chronological splits with 21-day embargo
    vol_df = pd.DataFrame(index=df_Returns.index)
    for col in df_Returns.columns:
        vol_df[f"{col}_past30d_vol"] = df_Returns[col].rolling(WINDOW).std() * np.sqrt(252) * 100
        vol_df[f"{col}_target_next30d_vol"] = vol_df[f"{col}_past30d_vol"].shift(-WINDOW)
    vol_full = vol_df.copy()
    vol_df = vol_df.dropna()

    train_df = vol_df[vol_df.index < "2024-01-01"].copy()
    val_df = vol_df[(vol_df.index >= "2024-01-01") & (vol_df.index < "2025-01-01")].copy()
    test_df = vol_df[vol_df.index >= "2025-01-01"].copy()

    train_emb_idx = train_df.index[:-EMBARGO]
    trainval_emb_idx = train_df.index.append(val_df.index[:-EMBARGO])
    turb_threshold = float(test_df["Shares_target_next30d_vol"].quantile(0.75))

    # Synthetic users (same seed sequence as M4)
    N_USERS = 1000
    ages = np.clip(np.random.normal(36, 11, N_USERS).astype(int), 20, 65)
    horizon_months = np.random.choice([3, 6, 12, 24, 36, 60], size=N_USERS, p=[0.15, 0.20, 0.25, 0.20, 0.10, 0.10])
    loss_tolerance_score = np.random.choice([1, 2, 3, 4, 5], size=N_USERS, p=[0.22, 0.26, 0.24, 0.16, 0.12])
    income_stability = np.random.choice([1, 2, 3, 4, 5], size=N_USERS, p=[0.15, 0.25, 0.30, 0.20, 0.10])
    fin_literacy = np.random.choice([1, 2, 3, 4, 5], size=N_USERS, p=[0.20, 0.25, 0.25, 0.18, 0.12])
    _ = np.random.dirichlet(alpha=[2.5, 2.0, 1.2, 0.8], size=N_USERS)
    true_score = (
        ((65 - ages) / 45 * 20)
        + (np.minimum(horizon_months / 60, 1.0) * 25)
        + ((loss_tolerance_score - 1) / 4 * 35)
        + (((income_stability + fin_literacy) - 2) / 8 * 20)
    )
    noisy_score = true_score + np.random.normal(0, 6.5, N_USERS)
    labels = np.where(noisy_score < 38, "Conservative", np.where(noisy_score < 58, "Balanced", "Growth"))

    df_users = pd.DataFrame({
        "Age": ages,
        "Horizon_Months": horizon_months,
        "Loss_Tolerance_1_5": loss_tolerance_score,
        "Income_Stability_1_5": income_stability,
        "Fin_Literacy_1_5": fin_literacy,
        "Risk_Profile": labels,
    })
    user_features = ["Age", "Horizon_Months", "Loss_Tolerance_1_5", "Income_Stability_1_5", "Fin_Literacy_1_5"]
    u_train, _ = train_test_split(df_users, test_size=0.20, stratify=df_users["Risk_Profile"], random_state=42)
    u_scaler = StandardScaler().fit(u_train[user_features])
    clf_model = LogisticRegression(C=1.0, random_state=42).fit(
        u_scaler.transform(u_train[user_features]), u_train["Risk_Profile"]
    )

    # Features with rolling drawdowns (M4 final)
    feat_full = pd.DataFrame(index=df_Returns.index)
    for col in ASSETS:
        r = df_Returns[col]
        feat_full[f"{col}_vol_5d"] = r.rolling(5).std() * np.sqrt(252) * 100
        feat_full[f"{col}_vol_10d"] = r.rolling(10).std() * np.sqrt(252) * 100
        feat_full[f"{col}_vol_21d"] = vol_full[f"{col}_past30d_vol"]
        feat_full[f"{col}_vol_42d"] = r.rolling(42).std() * np.sqrt(252) * 100
        feat_full[f"{col}_vol_63d"] = r.rolling(63).std() * np.sqrt(252) * 100
        feat_full[f"{col}_vol_shock_5_21"] = feat_full[f"{col}_vol_5d"] - feat_full[f"{col}_vol_21d"]
        feat_full[f"{col}_ret_21d"] = r.rolling(21).sum() * 100
        feat_full[f"{col}_abs_ret_10d"] = r.abs().rolling(10).mean() * 252 * 100
        idx = (1 + r).cumprod()
        feat_full[f"{col}_dd_21d"] = (idx / idx.rolling(21).max() - 1) * 100
        feat_full[f"{col}_dd_63d"] = (idx / idx.rolling(63).max() - 1) * 100

    f_vol = feat_full.loc[vol_df.index].dropna()
    valid_idx = f_vol.index

    m4_models = {}
    for col in ASSETS:
        own = [c for c in f_vol.columns if c.startswith(col)]
        cols = list(dict.fromkeys(own + ["Shares_vol_21d", "FX_Gold_vol_21d"]))
        tgt, past = f"{col}_target_next30d_vol", f"{col}_past30d_vol"
        tr_idx = train_emb_idx.intersection(valid_idx)
        fin_idx = trainval_emb_idx.intersection(valid_idx)
        va_idx = val_df.index

        sc = StandardScaler().fit(f_vol.loc[tr_idx, cols])
        best = (np.inf, None, None)
        for a in ALPHAS:
            m = Ridge(alpha=a).fit(sc.transform(f_vol.loc[tr_idx, cols]), vol_df.loc[tr_idx, tgt])
            p = m.predict(sc.transform(f_vol.loc[va_idx, cols]))
            mae = mean_absolute_error(vol_df.loc[va_idx, tgt], p)
            if mae < best[0]:
                best = (mae, a, p)
        _, alpha, ridge_val = best
        y_val = vol_df.loc[va_idx, tgt].values
        persist_val = vol_df.loc[va_idx, past].values
        mean_tr = vol_df.loc[tr_idx, tgt].mean()

        wa, wb = min(
            BLEND_GRID,
            key=lambda w: mean_absolute_error(
                y_val, w[0] * ridge_val + w[1] * persist_val + (1 - w[0] - w[1]) * mean_tr
            ),
        )
        wc = round(1 - wa - wb, 2)
        pred_val = np.clip(wa * ridge_val + wb * persist_val + wc * mean_tr, 0.01, None)

        sc_f = StandardScaler().fit(f_vol.loc[fin_idx, cols])
        m_f = Ridge(alpha=alpha).fit(sc_f.transform(f_vol.loc[fin_idx, cols]), vol_df.loc[fin_idx, tgt])
        mean_fin = vol_df.loc[fin_idx, tgt].mean()

        asof = df_Returns.index[-1]
        raw_asof = m_f.predict(sc_f.transform(feat_full.loc[[asof], cols]))[0]
        pred_asof = float(np.clip(wa * raw_asof + wb * vol_full.loc[asof, past] + wc * mean_fin, 0.01, None))

        m4_models[col] = {
            "val_mae": float(mean_absolute_error(y_val, pred_val)),
            "pred_val": pd.Series(pred_val, index=va_idx),
            "pred_asof": pred_asof,
        }

    # Decision layer: 5% grid (1,771 candidates)
    steps = np.linspace(0, 1, 21)
    G = np.array([
        [round(w1, 2), round(w2, 2), round(w3, 2), round(max(0.0, 1.0 - (w1 + w2 + w3)), 2)]
        for w1 in steps for w2 in steps for w3 in steps
        if -1e-5 <= round(1.0 - (w1 + w2 + w3), 4) <= 1.00001
    ])
    corr_matrix = df_Returns.loc[df_Returns.index < "2025-01-01", ASSETS].corr().values
    profile_bounds = {
        "Conservative": (G[:, 0] >= 0.55) & (G[:, 0] <= 0.65) & (G[:, 2] <= 0.10) & (G[:, 3] >= 0.10),
        "Balanced": (G[:, 0] >= 0.35) & (G[:, 0] <= 0.45) & (G[:, 1] >= 0.20) & (G[:, 2] >= 0.15) & (G[:, 3] >= 0.15),
        "Growth": (G[:, 0] <= 0.20) & (G[:, 1] >= 0.20) & (G[:, 2] >= 0.35) & (G[:, 3] >= 0.20),
    }
    val_maes = np.array([m4_models[c]["val_mae"] for c in ASSETS])

    def optimize(pred_vols, k_buf):
        D = np.diag(np.asarray(pred_vols) / 100.0)
        cov = D @ corr_matrix @ D
        pv = np.sqrt(np.einsum("ij,jk,ik->i", G, cov, G)) * 100.0
        pm = G @ val_maes
        out = {}
        for prof, ceil in CEILINGS.items():
            feas = np.where((pv + k_buf * pm <= ceil) & profile_bounds[prof])[0]
            fallback = len(feas) == 0
            if fallback:
                cand = np.where(profile_bounds[prof])[0]
                best = cand[np.argmin(pv[cand] + k_buf * pm[cand])]
            else:
                best = feas[np.argmax((G[feas] @ GROWTH_POTENTIAL) / np.maximum(pv[feas], 1.0))]
            out[prof] = {
                "weights": G[best],
                "pred_vol": float(pv[best]),
                "buffer_pp": float(k_buf * pm[best]),
                "ceiling": ceil,
                "fallback": fallback,
            }
        return out

    # Select k_buffer on 2024 validation year
    val_dates = val_df.index[:-WINDOW][::WINDOW]
    k_buffer = 1.0
    for kb in [0.0, 0.15, 0.25, 0.5, 0.75, 1.0]:
        breaches = {p: [] for p in CEILINGS}
        for t in val_dates:
            sel = optimize([m4_models[c]["pred_val"].loc[t] for c in ASSETS], kb)
            for prof, s in sel.items():
                r = df_Returns.loc[df_Returns.index > t, ASSETS].iloc[:WINDOW] @ s["weights"]
                rv = float(r.std() * np.sqrt(252) * 100)
                breaches[prof].append(rv > s["ceiling"])
        if all(100 * np.mean(breaches[p]) <= 10.0 for p in CEILINGS):
            k_buffer = kb
            break

    asof = df_Returns.index[-1]
    latest_pred_vols = np.array([m4_models[c]["pred_asof"] for c in ASSETS])
    optimal_scenarios = optimize(latest_pred_vols, k_buffer)

    test_dates = test_df.index[::WINDOW]
    span_idx = pd.concat([df_Returns.loc[df_Returns.index > t, ASSETS].iloc[:WINDOW] for t in test_dates]).index
    R_span = df_Returns.loc[span_idx, ASSETS]

    return {
        "clf_model": clf_model,
        "u_scaler": u_scaler,
        "user_features": user_features,
        "corr_matrix": corr_matrix,
        "val_maes": val_maes,
        "k_buffer": k_buffer,
        "turb_threshold": turb_threshold,
        "asof": asof,
        "latest_pred_vols": latest_pred_vols,
        "optimal_scenarios": optimal_scenarios,
        "R_span": R_span,
    }


def perf(r):
    val = (1 + r).cumprod()
    return {
        "ann_return_%": round(float((val.iloc[-1] ** (252 / len(r)) - 1) * 100), 2),
        "max_drawdown_%": round(float(abs((val / val.cummax() - 1).min()) * 100), 2),
    }


def run_pipeline(art, age, horizon, loss_tol, inc, lit, amounts):
    errs = []
    if not (20 <= age <= 65):
        errs.append("Age must be between 20 and 65 (range of the training data).")
    if horizon not in [3, 6, 12, 24, 36, 60]:
        errs.append("Horizon must be one of 3, 6, 12, 24, 36, 60 months.")
    for name, v in [("Loss tolerance", loss_tol), ("Income stability", inc), ("Financial literacy", lit)]:
        if v not in [1, 2, 3, 4, 5]:
            errs.append(f"{name} must be an integer from 1 to 5.")
    if any(a is None or a < 0 for a in amounts):
        errs.append("Holdings cannot be negative.")
    elif sum(amounts) <= 0:
        errs.append("Enter at least one holding greater than 0 TL.")
    if errs:
        return {"status": "REJECTED", "errors": errs}

    amounts = np.asarray(amounts, float)
    total = amounts.sum()
    cur_w = amounts / total
    u = pd.DataFrame([{
        "Age": age,
        "Horizon_Months": horizon,
        "Loss_Tolerance_1_5": loss_tol,
        "Income_Stability_1_5": inc,
        "Fin_Literacy_1_5": lit,
    }])
    P = art["clf_model"].predict_proba(art["u_scaler"].transform(u[art["user_features"]]))[0]
    cl = list(art["clf_model"].classes_)
    pc, pb, pg = P[cl.index("Conservative")], P[cl.index("Balanced")], P[cl.index("Growth")]

    if pg >= 0.60:
        prof, conf = "Growth", pg
    elif (pb + pg) >= 0.60:
        prof, conf = "Balanced", pb + pg
    else:
        prof, conf = "Conservative", pc

    D = np.diag(art["latest_pred_vols"] / 100.0)
    cov = D @ art["corr_matrix"] @ D
    cur_vol = float(np.sqrt(cur_w @ cov @ cur_w) * 100)
    rec = art["optimal_scenarios"][prof]
    delta = (rec["weights"] - cur_w) * total

    flags = []
    if cur_vol > rec["ceiling"]:
        flags.append(f"Current portfolio ({cur_vol:.2f}%) exceeds the {prof} ceiling ({rec['ceiling']:.0f}%).")
    if max(pc, pb, pg) < 0.60:
        flags.append("Low classifier confidence: profile assigned by the safety rule (one tier lower).")
    if rec["fallback"]:
        flags.append("No candidate met ceiling + buffer; most conservative in-profile allocation shown.")
    if horizon <= 6 and prof == "Growth":
        flags.append("Short horizon with Growth profile: review with a licensed adviser.")

    return {
        "status": "OK",
        "profile": prof,
        "p_tier": round(float(conf), 2),
        "probs": f"{pc:.2f}/{pb:.2f}/{pg:.2f}",
        "current_vol": round(cur_vol, 2),
        "cur_w": cur_w,
        "rec_vol": round(rec["pred_vol"], 2),
        "ceiling": rec["ceiling"],
        "rebalance_TL": [round(float(d)) for d in delta],
        "total": total,
        "flags": flags,
    }


# --- UI ---
st.title("📊 AI-Based Personal Investment Decision-Support System")
st.caption("YBS437 Final Product · Team: Abdulkadir Şenel, Enes Arda Ersöz, Poyraz Kaan Akyol")
st.warning(
    "**Educational disclaimer:** Scenario-analysis tool using historical/delayed and partly modelled data. "
    "Not investment advice under SPK regulation; no return is guaranteed and no transaction is executed. "
    "Review any decision with a licensed adviser."
)

art = load_and_train()

with st.sidebar:
    st.header("1. Risk Questionnaire")
    in_age = st.number_input("Age (20–65)", min_value=1, max_value=100, value=34, step=1)
    in_hor = st.selectbox("Investment horizon", [3, 6, 12, 24, 36, 60], index=2, format_func=lambda x: f"{x} Months")
    loss_opts = {1: "1 - Very low", 2: "2 - Low", 3: "3 - Moderate", 4: "4 - High", 5: "5 - Very high"}
    inc_opts = {1: "1 - Unstable", 2: "2 - Somewhat stable", 3: "3 - Stable", 4: "4 - Very stable", 5: "5 - Guaranteed"}
    lit_opts = {1: "1 - Novice", 2: "2 - Basic", 3: "3 - Intermediate", 4: "4 - Advanced", 5: "5 - Expert"}
    in_loss = st.selectbox("Loss tolerance", list(loss_opts.keys()), index=2, format_func=lambda x: loss_opts[x])
    in_inc = st.selectbox("Income stability", list(inc_opts.keys()), index=2, format_func=lambda x: inc_opts[x])
    in_lit = st.selectbox("Financial literacy", list(lit_opts.keys()), index=2, format_func=lambda x: lit_opts[x])

    st.header("2. Current Holdings (TL)")
    in_cash = st.number_input("Lira cash / deposits", value=160000, step=10000)
    in_fx = st.number_input("Foreign currency & gold", value=120000, step=10000)
    in_sh = st.number_input("BIST 100 shares", value=80000, step=10000)
    in_fnd = st.number_input("Investment funds", value=40000, step=10000)

out = run_pipeline(art, int(in_age), in_hor, in_loss, in_inc, in_lit, [in_cash, in_fx, in_sh, in_fnd])

if out["status"] != "OK":
    st.error("**Input rejected:**\n\n" + "\n".join(f"- {e}" for e in out["errors"]))
else:
    prof = out["profile"]
    bist_vol = art["latest_pred_vols"][2]
    bist_err = art["val_maes"][2]
    regime = "TURBULENT" if bist_vol >= art["turb_threshold"] else "CALM"

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Assigned Risk Profile", prof.upper(), f"P(tier) = {out['p_tier']:.2f} (rule >= 0.60)")
    c2.metric("30d BIST 100 Forecast", regime, f"{bist_vol:.1f}% ± {bist_err:.1f} pp · {art['asof'].date()}")
    c3.metric("Current Portfolio Vol", f"{out['current_vol']:.2f}%", f"{prof} ceiling <= {out['ceiling']:.0f}%")
    c4.metric("Recommended Vol", f"{out['rec_vol']:.2f}%", f"buffer k = {art['k_buffer']} x MAE")

    st.subheader(
        f"Portfolio Scenarios (5% grid, 1,771 candidates) · Backtest "
        f"{art['R_span'].index.min().date()} to {art['R_span'].index.max().date()}"
    )
    table_rows = []
    b_cur = perf(art["R_span"] @ out["cur_w"])
    table_rows.append({
        "Scenario": "Your current portfolio",
        "Cash": f"{100 * out['cur_w'][0]:.0f}%",
        "FX/Gold": f"{100 * out['cur_w'][1]:.0f}%",
        "Shares": f"{100 * out['cur_w'][2]:.0f}%",
        "Funds": f"{100 * out['cur_w'][3]:.0f}%",
        "Pred. 30d vol (ceiling)": f"{out['current_vol']:.2f}%",
        "Max DD": f"{b_cur['max_drawdown_%']:.2f}%",
        "Ann. return": f"{b_cur['ann_return_%']:.2f}%",
    })
    for i, p in enumerate(CEILINGS, 1):
        s = art["optimal_scenarios"][p]
        b = perf(art["R_span"] @ s["weights"])
        star = "★ " if p == prof else ""
        table_rows.append({
            "Scenario": f"{star}Profile {i}: {p}",
            "Cash": f"{100 * s['weights'][0]:.0f}%",
            "FX/Gold": f"{100 * s['weights'][1]:.0f}%",
            "Shares": f"{100 * s['weights'][2]:.0f}%",
            "Funds": f"{100 * s['weights'][3]:.0f}%",
            "Pred. 30d vol (ceiling)": f"{s['pred_vol']:.2f}% (<= {s['ceiling']:.0f}%)",
            "Max DD": f"{b['max_drawdown_%']:.2f}%",
            "Ann. return": f"{b['ann_return_%']:.2f}%",
        })
    st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)
    st.caption("Past backtest results on partly modelled series; they are not a forecast or a guarantee of future returns.")

    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader(f"Rebalancing Steps (Total {out['total']:,.0f} TL)")
        for lab, d in zip(ASSET_LABELS, out["rebalance_TL"]):
            if d > 0:
                st.success(f"**Increase** {lab}: **+{d:,.0f} TL**")
            elif d < 0:
                st.error(f"**Reduce** {lab}: **{d:,.0f} TL**")
            else:
                st.info(f"**Hold** {lab}: **0 TL**")

    with col_right:
        st.subheader("Why This Suggestion (Rule-Based Template, No LLM)")
        st.markdown(
            f"1. **Profile:** Age {int(in_age)}, {in_hor}-month horizon, loss tolerance {in_loss}/5, "
            f"income {in_inc}/5, literacy {in_lit}/5 → classifier probabilities C/B/G = `{out['probs']}`; "
            f"the **{prof}** tier is assigned because $P(\\text{{tier}}) = {out['p_tier']:.2f} \\ge 0.60$.\n"
            f"2. **Risk:** The Ridge model forecasts **{bist_vol:.1f}%** (BIST 100) and **{art['latest_pred_vols'][1]:.1f}%** "
            f"(FX/Gold) volatility for the next 30 days. Moving from **{out['current_vol']:.2f}%** to **{out['rec_vol']:.2f}%** "
            f"keeps the portfolio under the **{out['ceiling']:.0f}%** ceiling.\n"
            f"3. **Guardrails:**"
        )
        if out["flags"]:
            for fl in out["flags"]:
                st.warning(fl)
        else:
            st.info("No guardrail flags triggered.")
