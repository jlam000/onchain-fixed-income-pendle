"""
Paper #19 — On-Chain Fixed-Income Term Structure:
Implied Yield Curves, Principal-Token (Pendle PT/YT) Pricing, and Carry Risk Premia.

02_econometrics.py
Runs the complete econometric and fixed-income pricing suite across 8,689 daily
Pendle v2 market-days (51 flagship markets, 2023-04 .. 2026-12), ^IRX 3M T-Bills,
and Binance BTC/ETH perpetual funding:
  - Table 1: Pendle Fixed-Income Universe Summary by Structural Yield Regime
  - Table 2: H1 Expectations Hypothesis (Fama-Bliss Hold-to-Maturity & Rolling Tests)
  - Table 3: H2 Term-Structure Slope, Liquidity & Pull-to-Par Volatility (Two-Way FE)
  - Table 4: H3 Perpetual Funding & ^IRX Macro Transmission (HAC-10 & Granger)
  - Table 5: H4 Realized Hold-to-Maturity PT vs. YT Cash Payoffs & Implied Points Breakeven
  - Table 6: H5 Strictly Causal t-1 OOS Fixed-vs.-Floating On-Chain Treasury Backtest
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import grangercausalitytests

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
TAB = ROOT / "data" / "tables"
PROC.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)


def classify_regime(row: pd.Series, market_med_und: dict[str, float]) -> str:
    addr = row["address"]
    nm = str(row["name"]).lower()
    ac = row["asset_class"]
    med_u = market_med_und.get(addr, 0.0)
    if med_u < 0.05:
        return "Pure_Points_Dollar"
    if ac == "ETH_LST_LRT":
        if "wsteth" in nm:
            return "ETH_LST_Pure_wstETH"
        return "ETH_LRT_Points"
    return "Dollar_Cash_Plus_Points"


def build_enriched_panel() -> pd.DataFrame:
    hist = pd.read_csv(RAW / "pendle_daily_history.csv")
    irx = pd.read_csv(RAW / "irx_tbill_daily.csv")
    fund = pd.read_csv(RAW / "binance_perp_funding_daily.csv")

    # Winsorize extreme single-day expiry-day API spikes (>150% or <-10%) cleanly
    hist = hist[(hist["dtm"] >= 1) & (hist["implied_apy_pct"] >= -5.0) & (hist["implied_apy_pct"] <= 120.0)].copy()
    hist = hist[(hist["underlying_apy_pct"] >= -5.0) & (hist["underlying_apy_pct"] <= 120.0)].copy()

    med_und = hist.groupby("address")["underlying_apy_pct"].median().to_dict()
    hist["regime"] = hist.apply(lambda r: classify_regime(r, med_und), axis=1)

    # Merge macro ^IRX (forward-filled across weekends/holidays) & daily perp funding
    all_dates = pd.DataFrame({"date": pd.date_range(hist["date"].min(), hist["date"].max(), freq="D").strftime("%Y-%m-%d")})
    macro = all_dates.merge(irx, on="date", how="left").merge(fund, on="date", how="left")
    macro["irx_yield_pct"] = macro["irx_yield_pct"].ffill().bfill()
    macro["btc_fund_apr_pct"] = macro["btc_fund_apr_pct"].ffill().bfill()
    macro["eth_fund_apr_pct"] = macro["eth_fund_apr_pct"].ffill().bfill()
    macro["btc_fund_7d_ma"] = macro["btc_fund_apr_pct"].rolling(7, min_periods=1).mean()
    macro["eth_fund_7d_ma"] = macro["eth_fund_apr_pct"].rolling(7, min_periods=1).mean()

    df = hist.merge(macro, on="date", how="left").sort_values(["address", "date"]).reset_index(drop=True)

    # Exact zero-coupon PT & YT pricing identities
    df["T_yr"] = df["dtm"] / 365.0
    df["pt_price"] = 1.0 / np.power(1.0 + df["implied_apy_pct"] / 100.0, df["T_yr"])
    df["yt_price"] = np.clip(1.0 - df["pt_price"], 1e-5, 0.9999)
    df["yt_leverage"] = 1.0 / df["yt_price"]
    df["spread_imp_minus_und_bps"] = (df["implied_apy_pct"] - df["underlying_apy_pct"]) * 100.0
    df["spread_imp_minus_irx_bps"] = (df["implied_apy_pct"] - df["irx_yield_pct"]) * 100.0
    df["d_implied_bps"] = df.groupby("address")["implied_apy_pct"].diff() * 100.0
    df["abs_d_implied_bps"] = df["d_implied_bps"].abs()

    # Compute exact forward realized floating APY to maturity (for matured markets)
    # and rolling 30d forward realized floating APY (for all markets with >= 30d forward obs)
    df["realized_htm_und_apy_pct"] = np.nan
    df["realized_htm_term_prem_bps"] = np.nan
    df["realized_yt_cash_ret_pct"] = np.nan
    df["realized_30d_und_apy_pct"] = np.nan
    df["realized_30d_term_prem_bps"] = np.nan

    for addr, idx in df.groupby("address").groups.items():
        g = df.loc[idx].sort_values("date")
        n = len(g)
        und = g["underlying_apy_pct"].values
        imp = g["implied_apy_pct"].values
        dtm = g["dtm"].values
        yt_px = g["yt_price"].values
        is_exp = bool(g["is_expired"].iloc[0])
        min_dtm = int(dtm.min())

        # Rolling 30-day forward realized floating yield
        r30 = np.full(n, np.nan)
        tp30 = np.full(n, np.nan)
        for i in range(n - 30):
            fwd = und[i + 1 : i + 31]
            # Compounded daily floating annualized yield
            comp = np.prod(1.0 + fwd / 100.0 / 365.0)
            ann = (np.power(comp, 365.0 / 30.0) - 1.0) * 100.0
            r30[i] = ann
            tp30[i] = (imp[i] - ann) * 100.0
        df.loc[g.index, "realized_30d_und_apy_pct"] = r30
        df.loc[g.index, "realized_30d_term_prem_bps"] = tp30

        # Exact Hold-to-Maturity (HTM) realized floating yield for matured markets reaching DTM <= 3
        if is_exp and min_dtm <= 3:
            htm_und = np.full(n, np.nan)
            htm_tp = np.full(n, np.nan)
            yt_ret = np.full(n, np.nan)
            for i in range(n - 1):
                rem = n - 1 - i
                if rem < 14:
                    continue
                fwd = und[i + 1 :]
                comp = np.prod(1.0 + fwd / 100.0 / 365.0)
                cash_yield = comp - 1.0
                ann = (np.power(comp, 365.0 / rem) - 1.0) * 100.0
                htm_und[i] = ann
                htm_tp[i] = (imp[i] - ann) * 100.0
                yt_ret[i] = (cash_yield / yt_px[i] - 1.0) * 100.0
            df.loc[g.index, "realized_htm_und_apy_pct"] = htm_und
            df.loc[g.index, "realized_htm_term_prem_bps"] = htm_tp
            df.loc[g.index, "realized_yt_cash_ret_pct"] = yt_ret

    df.to_csv(PROC / "pendle_enriched_panel.csv", index=False)
    return df


def make_table1_universe(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    order = ["Dollar_Cash_Plus_Points", "Pure_Points_Dollar", "ETH_LST_Pure_wstETH", "ETH_LRT_Points"]
    labels = {
        "Dollar_Cash_Plus_Points": "Dollar Yieldcoins (Cash + Points: sUSDe, reUSD, siUSD, srUSDe)",
        "Pure_Points_Dollar": "Pure-Points Dollar Pools (0% Cash Yield: USDe, USR)",
        "ETH_LST_Pure_wstETH": "ETH Pure Staking LST (wstETH)",
        "ETH_LRT_Points": "ETH Restaking LRTs (Cash + Points: weETH, weETHs, rsETH)",
    }
    for reg in order:
        g = df[df["regime"] == reg]
        if g.empty:
            continue
        peak_sum = g.groupby("address")["peak_tvl_usd"].max().sum() / 1e6
        rows.append(
            {
                "regime": reg,
                "label": labels[reg],
                "n_markets": int(g["address"].nunique()),
                "n_matured": int(g[g["is_expired"]]["address"].nunique()),
                "market_days": int(len(g)),
                "med_implied_apy_pct": round(float(g["implied_apy_pct"].median()), 2),
                "med_underlying_apy_pct": round(float(g["underlying_apy_pct"].median()), 2),
                "mean_spread_bps": round(float(g["spread_imp_minus_und_bps"].mean()), 1),
                "med_spread_irx_bps": round(float(g["spread_imp_minus_irx_bps"].median()), 1),
                "agg_peak_tvl_m": round(float(peak_sum), 1),
            }
        )
    # All pooled row
    peak_all = df.groupby("address")["peak_tvl_usd"].max().sum() / 1e6
    rows.append(
        {
            "regime": "ALL_POOLED",
            "label": "All 51 Flagship Pendle Markets Pooled",
            "n_markets": int(df["address"].nunique()),
            "n_matured": int(df[df["is_expired"]]["address"].nunique()),
            "market_days": int(len(df)),
            "med_implied_apy_pct": round(float(df["implied_apy_pct"].median()), 2),
            "med_underlying_apy_pct": round(float(df["underlying_apy_pct"].median()), 2),
            "mean_spread_bps": round(float(df["spread_imp_minus_und_bps"].mean()), 1),
            "med_spread_irx_bps": round(float(df["spread_imp_minus_irx_bps"].median()), 1),
            "agg_peak_tvl_m": round(float(peak_all), 1),
        }
    )
    t1 = pd.DataFrame(rows)
    t1.to_csv(TAB / "table1_pendle_universe_summary.csv", index=False)
    return t1


def make_table2_expectations_hypothesis(df: pd.DataFrame) -> pd.DataFrame:
    """
    H1: Fama-Bliss / Campbell-Shiller Expectations Hypothesis Test:
      Realized Future Floating APY = alpha + beta * Implied PT APY + eps
    Tested on:
      (A) Exact Hold-to-Maturity (HTM) matured cohorts (DTM >= 14d)
      (B) 30-day rolling forward realized floating APY across all cash-yielding markets
    SEs clustered by calendar date (accounting for cross-sectional contemporaneous correlation)
    AND also reporting Newey-West HAC-14 t-stat on daily cross-sectional mean term premium!
    """
    rows = []

    def eval_eh(sub: pd.DataFrame, cohort_name: str, horizon: str, y_col: str, tp_col: str) -> None:
        s = sub.dropna(subset=[y_col, "implied_apy_pct", tp_col]).copy()
        if len(s) < 50:
            return
        X = sm.add_constant(s["implied_apy_pct"])
        mod = sm.OLS(s[y_col], X).fit(cov_type="cluster", cov_kwds={"groups": s["date"]})
        alpha = float(mod.params["const"])
        beta = float(mod.params["implied_apy_pct"])
        se_beta = float(mod.bse["implied_apy_pct"])
        t_beta_eq_1 = (beta - 1.0) / se_beta if se_beta > 0 else float("nan")

        # Exact HAC-14 test that Mean Term Premium (Implied - Realized Future Floating) = 0
        daily_tp = s.groupby("date")[tp_col].mean().reset_index()
        mod_tp = sm.OLS(daily_tp[tp_col], np.ones((len(daily_tp), 1))).fit(cov_type="HAC", cov_kwds={"maxlags": 14})
        mean_tp = float(s[tp_col].mean())
        t_tp_hac = float(mod_tp.tvalues.iloc[0])
        p_tp_hac = float(mod_tp.pvalues.iloc[0])
        pct_pt_wins = float((s[tp_col] > 0).mean() * 100.0)

        rows.append(
            {
                "cohort": cohort_name,
                "horizon": horizon,
                "n_obs": len(s),
                "n_markets": int(s["address"].nunique()),
                "alpha_pct": round(alpha, 2),
                "beta_imp": round(beta, 3),
                "se_beta_cl": round(se_beta, 3),
                "t_beta_ne_1": round(t_beta_eq_1, 2),
                "r2": round(float(mod.rsquared), 3),
                "mean_term_prem_bps": round(mean_tp, 1),
                "t_tp_hac14": round(t_tp_hac, 2),
                "p_tp_hac14": p_tp_hac,
                "pct_pt_beats_float": round(pct_pt_wins, 1),
            }
        )

    cash = df[df["regime"] != "Pure_Points_Dollar"]
    eval_eh(cash, "All Cash-Yielding Markets", "Hold-to-Maturity", "realized_htm_und_apy_pct", "realized_htm_term_prem_bps")
    eval_eh(df[df["regime"] == "Dollar_Cash_Plus_Points"], "Dollar Cash+Points (sUSDe/reUSD/srUSDe)", "Hold-to-Maturity", "realized_htm_und_apy_pct", "realized_htm_term_prem_bps")
    eval_eh(df[df["name"] == "sUSDe"], "Flagship sUSDe Cohorts Only", "Hold-to-Maturity", "realized_htm_und_apy_pct", "realized_htm_term_prem_bps")
    eval_eh(df[df["regime"] == "ETH_LST_Pure_wstETH"], "ETH Pure Staking (wstETH)", "Hold-to-Maturity", "realized_htm_und_apy_pct", "realized_htm_term_prem_bps")
    eval_eh(df[df["regime"] == "ETH_LRT_Points"], "ETH Restaking LRTs (weETH/weETHs)", "Hold-to-Maturity", "realized_htm_und_apy_pct", "realized_htm_term_prem_bps")

    # 30-day rolling forward robustness across all active + matured markets
    eval_eh(cash, "All Cash-Yielding Markets", "30d Rolling Forward", "realized_30d_und_apy_pct", "realized_30d_term_prem_bps")
    eval_eh(df[df["regime"] == "Dollar_Cash_Plus_Points"], "Dollar Cash+Points (sUSDe/reUSD/siUSD)", "30d Rolling Forward", "realized_30d_und_apy_pct", "realized_30d_term_prem_bps")

    t2 = pd.DataFrame(rows)
    t2.to_csv(TAB / "table2_expectations_hypothesis_fama_bliss.csv", index=False)
    return t2


def make_table3_term_structure_twfe(df: pd.DataFrame) -> pd.DataFrame:
    """
    H2: Two-Way Fixed Effects (Market FE + Date FE) panel regressions testing:
      Spec A: Fixed-minus-Floating Spread (bps) ~ DTM_yr + log(TVL) (within-market-date!)
      Spec B: Implied APY (bps) ~ DTM_yr + log(TVL) + BTC_Fund_7d + IRX (Market FE only so macro identified)
      Spec C: Pull-to-Par Rate Volatility |d(Implied APY)| (bps) ~ inv_sqrt_DTM + log(TVL) (Market + Date FE)
    """
    s = df[(df["tvl_usd"] > 100_000) & (df["dtm"] >= 5)].dropna(subset=["spread_imp_minus_und_bps", "btc_fund_7d_ma", "irx_yield_pct", "abs_d_implied_bps"]).copy()
    s["dtm_yr"] = s["dtm"] / 365.0
    s["inv_sqrt_dtm"] = 1.0 / np.sqrt(s["dtm"])
    s["log_tvl"] = np.log(s["tvl_usd"])
    s["is_dollar"] = (s["asset_class"] == "Dollar_Yieldcoin").astype(float)
    s["dtm_x_dollar"] = s["dtm_yr"] * s["is_dollar"]

    rows = []

    def run_fe(panel: pd.DataFrame, spec_name: str, y_col: str, x_cols: list[str], two_way: bool) -> None:
        p = panel.dropna(subset=[y_col] + x_cols).copy()
        if two_way:
            # Iterative alternating projections for exact unbalanced Market FE + Date FE!
            dm = p[[y_col] + x_cols].astype(float).copy()
            for _ in range(25):
                dm = dm - dm.groupby(p["address"]).transform("mean")
                dm = dm - dm.groupby(p["date"]).transform("mean")
            y = dm[y_col]
            X = dm[x_cols]
        else:
            dm = p[[y_col] + x_cols].astype(float).copy()
            dm = dm - dm.groupby(p["address"]).transform("mean")
            y = dm[y_col]
            X = dm[x_cols]

        mod = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": p["date"]})
        for col in x_cols:
            rows.append(
                {
                    "specification": spec_name,
                    "fe_structure": "Market + Date FE" if two_way else "Market FE",
                    "n_obs": len(p),
                    "regressor": col,
                    "coef": round(float(mod.params[col]), 2),
                    "se_date_cl": round(float(mod.bse[col]), 2),
                    "t_stat": round(float(mod.tvalues[col]), 2),
                    "p_val": float(mod.pvalues[col]),
                    "within_r2": round(float(mod.rsquared), 4),
                }
            )

    run_fe(s[s["regime"] != "Pure_Points_Dollar"], "Spec A: Spread (Imp - Und, bps) [Cash Pools]", "spread_imp_minus_und_bps", ["dtm_yr", "dtm_x_dollar", "log_tvl"], two_way=True)
    run_fe(s[s["regime"] == "Dollar_Cash_Plus_Points"], "Spec B: Dollar Implied APY (%) vs Perp Funding & IRX", "implied_apy_pct", ["dtm_yr", "log_tvl", "btc_fund_7d_ma", "irx_yield_pct"], two_way=False)
    run_fe(s, "Spec C: Pull-to-Par Daily Rate Vol |dImplied| (bps)", "abs_d_implied_bps", ["inv_sqrt_dtm", "log_tvl"], two_way=True)

    t3 = pd.DataFrame(rows)
    t3.to_csv(TAB / "table3_term_structure_twfe.csv", index=False)
    return t3


def make_table4_macro_transmission(df: pd.DataFrame) -> pd.DataFrame:
    """
    H3: Daily Time-Series Transmission from Binance Perp Funding & ^IRX T-Bills
    into TVL-Weighted Pendle sUSDe Implied Fixed APY vs wstETH Implied Fixed APY.
    """
    rows = []

    for grp_name, mask in [
        ("sUSDe Implied Fixed APY (TVL-Weighted)", df["name"] == "sUSDe"),
        ("All Dollar Cash+Points Implied APY (TVL-Weighted)", df["regime"] == "Dollar_Cash_Plus_Points"),
        ("wstETH Implied Fixed APY (TVL-Weighted)", df["regime"] == "ETH_LST_Pure_wstETH"),
    ]:
        g = df[mask].copy()
        # Daily TVL-weighted average implied & underlying APY
        g["w_imp"] = g["implied_apy_pct"] * g["tvl_usd"]
        g["w_und"] = g["underlying_apy_pct"] * g["tvl_usd"]
        daily = (
            g.groupby("date")
            .agg(
                w_imp=("w_imp", "sum"),
                w_und=("w_und", "sum"),
                tvl=("tvl_usd", "sum"),
                btc_fund=("btc_fund_7d_ma", "first"),
                eth_fund=("eth_fund_7d_ma", "first"),
                irx=("irx_yield_pct", "first"),
            )
            .reset_index()
        )
        daily = daily[daily["tvl"] > 0].sort_values("date").reset_index(drop=True)
        daily["imp_apy"] = daily["w_imp"] / daily["tvl"]
        daily["und_apy"] = daily["w_und"] / daily["tvl"]

        # Level HAC-14 regression: Imp_APY ~ BTC_Fund_7d + ETH_Fund_7d + IRX
        X = sm.add_constant(daily[["btc_fund", "irx"]])
        mod = sm.OLS(daily["imp_apy"], X).fit(cov_type="HAC", cov_kwds={"maxlags": 14})

        # Granger causality in daily first differences (lag=5): BTC_Fund -> Imp_APY & Imp_APY -> BTC_Fund
        diff_df = daily[["imp_apy", "btc_fund"]].diff().dropna()
        gc_f_to_i = grangercausalitytests(diff_df[["imp_apy", "btc_fund"]], maxlag=5)
        gc_i_to_f = grangercausalitytests(diff_df[["btc_fund", "imp_apy"]], maxlag=5)
        f_fi, p_fi = float(gc_f_to_i[5][0]["ssr_ftest"][0]), float(gc_f_to_i[5][0]["ssr_ftest"][1])
        f_if, p_if = float(gc_i_to_f[5][0]["ssr_ftest"][0]), float(gc_i_to_f[5][0]["ssr_ftest"][1])

        rows.append(
            {
                "curve_series": grp_name,
                "n_days": len(daily),
                "beta_btc_fund": round(float(mod.params["btc_fund"]), 3),
                "t_btc_fund_hac14": round(float(mod.tvalues["btc_fund"]), 2),
                "beta_irx": round(float(mod.params["irx"]), 3),
                "t_irx_hac14": round(float(mod.tvalues["irx"]), 2),
                "r2_level": round(float(mod.rsquared), 3),
                "granger_fund_to_pt_f5": round(f_fi, 2),
                "granger_fund_to_pt_p5": p_fi,
                "granger_pt_to_fund_f5": round(f_if, 2),
                "granger_pt_to_fund_p5": p_if,
            }
        )

    t4 = pd.DataFrame(rows)
    t4.to_csv(TAB / "table4_perp_macro_transmission.csv", index=False)
    return t4


def make_table5_pt_vs_yt_cohorts(df: pd.DataFrame) -> pd.DataFrame:
    """
    H4: Exact Cohort-by-Cohort Realized Hold-to-Maturity PT vs. YT Cash Payoffs
    for the largest matured contracts (>= $10M peak TVL, reaching expiry DTM <= 3).
    Computes exact Implied Breakeven Points APR needed for YT buyers to break even!
    """
    htm = df.dropna(subset=["realized_htm_und_apy_pct"]).copy()
    rows = []
    for addr, g in htm.groupby("address"):
        peak_m = float(g["peak_tvl_usd"].max()) / 1e6
        if peak_m < 10.0 or len(g) < 30:
            continue
        # Evaluate entry at ~60-90 days to maturity (median across cohort's life)
        med_imp = float(g["implied_apy_pct"].median())
        med_real_und = float(g["realized_htm_und_apy_pct"].median())
        med_tp_bps = float(g["realized_htm_term_prem_bps"].median())
        med_yt_lev = float(g["yt_leverage"].median())
        med_yt_ret = float(g["realized_yt_cash_ret_pct"].median())
        pct_yt_loss = float((g["realized_yt_cash_ret_pct"] < 0).mean() * 100.0)
        rows.append(
            {
                "cohort": f"{g['name'].iloc[0]} ({g['expiry'].iloc[0]})",
                "regime": g["regime"].iloc[0],
                "peak_tvl_m": round(peak_m, 1),
                "n_obs": len(g),
                "med_pt_locked_apy_pct": round(med_imp, 2),
                "med_realized_float_apy_pct": round(med_real_und, 2),
                "pt_term_prem_bps": round(med_tp_bps, 1),
                "med_yt_leverage_x": round(med_yt_lev, 1),
                "med_yt_cash_ret_pct": round(med_yt_ret, 1),
                "pct_days_yt_cash_negative": round(pct_yt_loss, 1),
            }
        )
    t5 = pd.DataFrame(rows).sort_values("peak_tvl_m", ascending=False).reset_index(drop=True)
    t5.to_csv(TAB / "table5_pt_vs_yt_realized_payoffs.csv", index=False)
    return t5


def make_table6_causal_treasury_backtest(df: pd.DataFrame) -> pd.DataFrame:
    """
    H5: Strictly Causal t-1 OOS Fixed-vs.-Floating On-Chain Treasury Backtest
    across the flagship Pendle sUSDe maturity chain (plus broadest Dollar Cash+Points PT curve).
    Every day t:
      - Select deepest active sUSDe pool with DTM >= 14d (using t-1 TVL only!).
      - Strategy 1: 3M US T-Bills (^IRX) daily carry
      - Strategy 2: Static Floating sUSDe (earn realized daily underlyingApy_t)
      - Strategy 3: Static Rolling PT Fixed Lock-In (lock in Implied APY at entry,
        hold to DTM=7d then roll to next deepest sUSDe PT; deduct 20 bps AMM swap fee per roll!)
      - Strategy 4: Causal Spread-Gated PT/Floating Switcher (if t-1 Implied - Floating > +100 bps,
        lock into PT until DTM=7d; otherwise earn floating sUSDe; deduct 20 bps on PT entries!)
      - Strategy 5: Diversified Dollar PT Curve Roll (allocate to highest-TVL active Dollar Cash+Points PT
        with DTM >= 21d, roll at DTM=7d, deduct 25 bps AMM swap impact!)
    """
    susde = df[(df["name"] == "sUSDe") & (df["dtm"] >= 7)].copy()
    dates = sorted(susde["date"].unique())

    # Pre-index daily lookup for sUSDe & Dollar Cash+Points pools
    dol = df[(df["regime"] == "Dollar_Cash_Plus_Points") & (df["dtm"] >= 7)].copy()
    irx_map = df.groupby("date")["irx_yield_pct"].first().to_dict()

    # Build daily time series for strategies
    # State for Static Rolling PT (sUSDe)
    pt_addr: str | None = None
    pt_locked_apy: float = 0.0
    pt_rolls = 0

    # State for Causal Spread-Gated Switcher (sUSDe)
    sw_mode = "FLOAT"
    sw_addr: str | None = None
    sw_locked_apy: float = 0.0
    sw_switches = 0

    # State for Diversified Dollar PT Curve Roll
    dp_addr: str | None = None
    dp_locked_apy: float = 0.0
    dp_rolls = 0

    bt_rows = []
    for i in range(1, len(dates)):
        d_prev = dates[i - 1]
        d_cur = dates[i]
        irx_y = float(irx_map.get(d_cur, 4.0))

        prev_s = susde[susde["date"] == d_prev]
        cur_s = susde[susde["date"] == d_cur]
        if prev_s.empty or cur_s.empty:
            continue

        # Floating sUSDe return on day t: TVL-weighted realized underlying APY on day t
        w_sum = float(cur_s["tvl_usd"].sum())
        float_apy_t = float((cur_s["underlying_apy_pct"] * cur_s["tvl_usd"]).sum() / w_sum) if w_sum > 0 else float(cur_s["underlying_apy_pct"].mean())

        # --- Strategy 3: Static Rolling sUSDe PT (strictly causal t-1 selection) ---
        cost_pt = 0.0
        need_roll = True
        if pt_addr is not None:
            chk = cur_s[cur_s["address"] == pt_addr]
            if not chk.empty and int(chk["dtm"].iloc[0]) > 7:
                need_roll = False
        if need_roll:
            cand = prev_s[prev_s["dtm"] >= 21].sort_values("tvl_usd", ascending=False)
            if cand.empty:
                cand = prev_s.sort_values("tvl_usd", ascending=False)
            chosen = cand.iloc[0]
            pt_addr = str(chosen["address"])
            # Lock in day t's open/observed implied APY for that contract (or t-1 if absent on t)
            c_today = cur_s[cur_s["address"] == pt_addr]
            pt_locked_apy = float(c_today["implied_apy_pct"].iloc[0]) if not c_today.empty else float(chosen["implied_apy_pct"])
            cost_pt = 0.0020  # 20 bps AMM swap fee on roll
            pt_rolls += 1
        r_pt = (pt_locked_apy / 100.0) / 365.0 - cost_pt

        # --- Strategy 4: Causal Spread-Gated Switcher (> +100 bps on t-1) ---
        cost_sw = 0.0
        if sw_mode == "PT":
            chk = cur_s[cur_s["address"] == sw_addr]
            if chk.empty or int(chk["dtm"].iloc[0]) <= 7:
                sw_mode = "FLOAT"
                sw_addr = None
        if sw_mode == "FLOAT":
            cand = prev_s[prev_s["dtm"] >= 21].sort_values("tvl_usd", ascending=False)
            if not cand.empty:
                best = cand.iloc[0]
                if float(best["spread_imp_minus_und_bps"]) >= 100.0:
                    sw_mode = "PT"
                    sw_addr = str(best["address"])
                    c_today = cur_s[cur_s["address"] == sw_addr]
                    sw_locked_apy = float(c_today["implied_apy_pct"].iloc[0]) if not c_today.empty else float(best["implied_apy_pct"])
                    cost_sw = 0.0020
                    sw_switches += 1
        r_sw = ((sw_locked_apy if sw_mode == "PT" else float_apy_t) / 100.0) / 365.0 - cost_sw

        # --- Strategy 5: Diversified Dollar PT Roll (top 2 TVL-weighted Dollar Cash+Points PTs) ---
        prev_d = dol[dol["date"] == d_prev]
        cur_d = dol[dol["date"] == d_cur]
        cost_dp = 0.0
        need_dp = True
        if dp_addr is not None and not cur_d.empty:
            chk = cur_d[cur_d["address"] == dp_addr]
            if not chk.empty and int(chk["dtm"].iloc[0]) > 7:
                need_dp = False
        if need_dp and not prev_d.empty:
            cand = prev_d[prev_d["dtm"] >= 21].sort_values("tvl_usd", ascending=False)
            if cand.empty:
                cand = prev_d.sort_values("tvl_usd", ascending=False)
            # Pick highest implied APY among top-3 TVL dollar markets (>= $5M TVL)
            top3 = cand[cand["tvl_usd"] >= 5_000_000].head(3)
            if top3.empty:
                top3 = cand.head(3)
            chosen = top3.sort_values("implied_apy_pct", ascending=False).iloc[0]
            dp_addr = str(chosen["address"])
            c_today = cur_d[cur_d["address"] == dp_addr]
            dp_locked_apy = float(c_today["implied_apy_pct"].iloc[0]) if not c_today.empty else float(chosen["implied_apy_pct"])
            cost_dp = 0.0025  # 25 bps swap impact
            dp_rolls += 1
        r_dp = (dp_locked_apy / 100.0) / 365.0 - cost_dp

        bt_rows.append(
            {
                "date": d_cur,
                "r_irx": (irx_y / 100.0) / 365.0,
                "r_float": (float_apy_t / 100.0) / 365.0,
                "r_pt_roll": r_pt,
                "r_switcher": r_sw,
                "r_dollar_pt": r_dp,
                "sw_in_pt": 1 if sw_mode == "PT" else 0,
            }
        )

    bt = pd.DataFrame(bt_rows)
    bt.to_csv(PROC / "pendle_causal_backtest_daily.csv", index=False)

    n_days = len(bt)
    r_rf = bt["r_irx"].values

    def stats_row(name: str, r_col: str, rolls: int, notes: str) -> dict:
        r = bt[r_col].values
        eq = np.cumprod(1.0 + r)
        cagr = (np.power(eq[-1], 365.0 / n_days) - 1.0) * 100.0
        vol = float(np.std(r, ddof=1) * np.sqrt(365.0) * 100.0)
        ex = r - r_rf
        ex_ann = float(np.mean(ex) * 365.0 * 100.0)
        ex_vol = float(np.std(ex, ddof=1) * np.sqrt(365.0) * 100.0)
        sharpe = (ex_ann / ex_vol) if ex_vol > 1e-6 else float("nan")
        peak = np.maximum.accumulate(eq)
        max_dd = float(np.min(eq / peak - 1.0) * 100.0)
        beat_float = float((r > bt["r_float"].values).mean() * 100.0)
        return {
            "strategy": name,
            "n_days": n_days,
            "cagr_pct": round(cagr, 2),
            "ann_vol_pct": round(vol, 2),
            "excess_vs_irx_bps": round(ex_ann * 100.0, 1),
            "excess_sharpe": round(sharpe, 2) if not np.isnan(sharpe) else np.nan,
            "max_dd_pct": round(max_dd, 2),
            "pct_days_beat_float": round(beat_float, 1),
            "rolls_or_switches": rolls,
            "notes": notes,
        }

    rows = [
        stats_row("1. 3M US T-Bills (^IRX)", "r_irx", 0, "Risk-free USD benchmark"),
        stats_row("2. Static Floating sUSDe", "r_float", 0, "Continuous floating underlying carry"),
        stats_row("3. Static Rolling sUSDe PT (Net 20bp)", "r_pt_roll", pt_rolls, "Always lock deepest sUSDe PT, roll @ DTM=7d"),
        stats_row("4. Causal Spread-Gated Switcher (Net 20bp)", "r_switcher", sw_switches, f"Lock PT if t-1 spread >= +100bp ({bt['sw_in_pt'].mean()*100:.1f}% days in PT)"),
        stats_row("5. Top-3 Dollar PT Curve Roll (Net 25bp)", "r_dollar_pt", dp_rolls, "Causal best-yield among top-3 TVL Dollar PTs"),
    ]
    t6 = pd.DataFrame(rows)
    t6.to_csv(TAB / "table6_causal_treasury_backtest.csv", index=False)
    return t6


def main() -> None:
    df = build_enriched_panel()
    print(f"Enriched panel: {len(df):,} rows across {df['address'].nunique()} markets ({df['date'].min()} .. {df['date'].max()})")

    t1 = make_table1_universe(df)
    print("\n=== TABLE 1: PENDLE FIXED-INCOME UNIVERSE SUMMARY ===")
    print(t1[["regime", "n_markets", "n_matured", "market_days", "med_implied_apy_pct", "med_underlying_apy_pct", "mean_spread_bps", "agg_peak_tvl_m"]].to_string(index=False))

    t2 = make_table2_expectations_hypothesis(df)
    print("\n=== TABLE 2: H1 EXPECTATIONS HYPOTHESIS (FAMA-BLISS TESTS) ===")
    print(t2[["cohort", "horizon", "n_obs", "alpha_pct", "beta_imp", "t_beta_ne_1", "r2", "mean_term_prem_bps", "t_tp_hac14", "pct_pt_beats_float"]].to_string(index=False))

    t3 = make_table3_term_structure_twfe(df)
    print("\n=== TABLE 3: H2 TERM-STRUCTURE SLOPE & PULL-TO-PAR (TWO-WAY FE) ===")
    print(t3[["specification", "regressor", "coef", "t_stat", "p_val", "within_r2"]].to_string(index=False))

    t4 = make_table4_macro_transmission(df)
    print("\n=== TABLE 4: H3 PERP FUNDING & ^IRX TRANSMISSION ===")
    print(t4[["curve_series", "n_days", "beta_btc_fund", "t_btc_fund_hac14", "beta_irx", "t_irx_hac14", "r2_level", "granger_fund_to_pt_f5", "granger_fund_to_pt_p5"]].to_string(index=False))

    t5 = make_table5_pt_vs_yt_cohorts(df)
    print("\n=== TABLE 5: H4 REALIZED HOLD-TO-MATURITY PT VS YT PAYOFFS (TOP 15 COHORTS) ===")
    print(t5.head(15).to_string(index=False))

    t6 = make_table6_causal_treasury_backtest(df)
    print("\n=== TABLE 6: H5 STRICTLY CAUSAL OOS TREASURY BACKTEST ===")
    print(t6[["strategy", "n_days", "cagr_pct", "ann_vol_pct", "excess_vs_irx_bps", "excess_sharpe", "max_dd_pct", "rolls_or_switches"]].to_string(index=False))


if __name__ == "__main__":
    main()
