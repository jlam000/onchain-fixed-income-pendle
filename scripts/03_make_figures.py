"""
Paper #19 — On-Chain Fixed-Income Term Structure:
Implied Yield Curves, Principal-Token (Pendle PT/YT) Pricing, and Carry Risk Premia.

03_make_figures.py
Generates 5 publication-grade 300-DPI figures (saved to figures/ and
paper/arxiv/figures/):
  - fig1_pendle_yield_curves_and_regimes.png
  - fig2_expectations_hypothesis_fama_bliss.png
  - fig3_yt_cash_payoff_graveyard.png
  - fig4_perp_funding_macro_transmission.png
  - fig5_causal_treasury_backtest.png
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
TAB = ROOT / "data" / "tables"
FIG = ROOT / "figures"
ARX = ROOT / "paper" / "arxiv" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
ARX.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.2,
        "axes.titlesize": 10.4,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def save_fig(fig: plt.Figure, name: str) -> None:
    fig.savefig(FIG / name, dpi=300, bbox_inches="tight")
    fig.savefig(ARX / name, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {name}")


def tvl_weighted_daily(df: pd.DataFrame, mask: pd.Series) -> pd.DataFrame:
    g = df[mask & (df["dtm"] >= 5)].copy()
    g["w_imp"] = g["implied_apy_pct"] * g["tvl_usd"]
    g["w_und"] = g["underlying_apy_pct"] * g["tvl_usd"]
    d = (
        g.groupby("date")
        .agg(w_imp=("w_imp", "sum"), w_und=("w_und", "sum"), tvl=("tvl_usd", "sum"), irx=("irx_yield_pct", "first"), btc_fund=("btc_fund_7d_ma", "first"))
        .reset_index()
    )
    d = d[d["tvl"] > 0].sort_values("date").reset_index(drop=True)
    d["dt"] = pd.to_datetime(d["date"])
    d["imp"] = d["w_imp"] / d["tvl"]
    d["und"] = d["w_und"] / d["tvl"]
    return d


def fig1_yield_curves_and_regimes(df: pd.DataFrame, active: pd.DataFrame) -> None:
    susde = tvl_weighted_daily(df, df["name"] == "sUSDe")
    wst = tvl_weighted_daily(df, df["regime"] == "ETH_LST_Pure_wstETH")
    wst = wst[wst["date"] >= susde["date"].min()]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.9))

    ax1.plot(susde["dt"], susde["imp"], color="#dc2626", lw=1.9, label="sUSDe Implied PT Fixed APY (TVL-Wtd)")
    ax1.plot(susde["dt"], susde["und"], color="#2563eb", lw=1.5, ls="--", label="sUSDe Floating Underlying APY")
    ax1.fill_between(susde["dt"], susde["und"], susde["imp"], where=(susde["imp"] >= susde["und"]), color="#bbf7d0", alpha=0.55, label="Positive PT Fixed-Rate Term Premium")
    ax1.plot(susde["dt"], susde["irx"], color="#0f172a", lw=1.3, ls=":", label="3M US T-Bill (^IRX)")
    ax1.plot(wst["dt"], wst["imp"], color="#7c3aed", lw=1.4, label="wstETH Implied PT Fixed APY")
    ax1.set_title("Panel A: On-Chain Fixed vs. Floating Yield Curves (2024–2026)")
    ax1.set_ylabel("Annualized Yield (% APY)")
    ax1.set_xlabel("Date")
    ax1.set_ylim(0, 32)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax1.tick_params(axis="x", rotation=20)
    ax1.legend(loc="upper right", fontsize=7.8, framealpha=0.94)

    # Right: Live active Ethereum yield curve snapshot (DTM vs Implied APY, bubble size = Liquidity)
    act = active[(active["chain_id"] == 1) & (active["liquidity_usd"] >= 200_000) & (active["implied_apy_pct"] > 0) & (active["implied_apy_pct"] <= 35)].copy()
    today_dt = pd.Timestamp(df["date"].max())
    act["dtm"] = (pd.to_datetime(act["expiry"]) - today_dt).dt.days
    act = act[act["dtm"] > 0]
    color_map = {"Dollar_Yieldcoin": "#dc2626", "ETH_LST_LRT": "#7c3aed", "BTC_Yield": "#ea580c", "Other": "#0284c7"}
    for ac, lbl in [("Dollar_Yieldcoin", "Dollar Yieldcoin PT"), ("ETH_LST_LRT", "ETH LST/LRT PT"), ("Other", "Other PT")]:
        sub = act[act["asset_class"] == ac]
        if len(sub):
            ax2.scatter(sub["dtm"], sub["implied_apy_pct"], s=np.sqrt(sub["liquidity_usd"] / 1e4) * 9.0 + 25.0, color=color_map[ac], alpha=0.78, edgecolors="white", lw=0.8, label=lbl)
    # Annotate top 6 liquid active markets
    for _, r in act.sort_values("liquidity_usd", ascending=False).head(6).iterrows():
        ax2.annotate(
            f"{r['name']} ({r['implied_apy_pct']:.1f}%)",
            xy=(r["dtm"], r["implied_apy_pct"]),
            xytext=(6, 4),
            textcoords="offset points",
            fontsize=7.8,
            fontweight="bold",
        )
    irx_now = float(susde["irx"].iloc[-1])
    ax2.axhline(irx_now, color="#0f172a", lw=1.2, ls="--", label=f"3M T-Bill Floor ({irx_now:.2f}%)")
    ax2.set_title("Panel B: Active Ethereum Pendle Fixed-Income Term Structure")
    ax2.set_xlabel("Days to Maturity (DTM)")
    ax2.set_ylabel("Implied PT Fixed APY (%)")
    ax2.set_ylim(0, 32)
    ax2.legend(loc="upper right", fontsize=7.9, framealpha=0.94)

    fig.tight_layout()
    save_fig(fig, "fig1_pendle_yield_curves_and_regimes.png")


def fig2_expectations_hypothesis(df: pd.DataFrame, t5: pd.DataFrame) -> None:
    htm = df[(df["regime"] != "Pure_Points_Dollar")].dropna(subset=["realized_htm_und_apy_pct", "implied_apy_pct"]).copy()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.9))

    cfg = [
        ("Dollar_Cash_Plus_Points", "Dollar Cash+Points (TP = +272 bps)", "#dc2626", 0.35),
        ("ETH_LRT_Points", "ETH Restaking LRTs (TP = +109 bps)", "#ea580c", 0.45),
        ("ETH_LST_Pure_wstETH", "ETH Pure wstETH (TP = +37 bps)", "#2563eb", 0.45),
    ]
    for reg, lbl, c, al in cfg:
        sub = htm[htm["regime"] == reg]
        ax1.scatter(sub["implied_apy_pct"], sub["realized_htm_und_apy_pct"], s=11, color=c, alpha=al, label=lbl, edgecolors="none")
    ax1.plot([0, 26], [0, 26], color="#0f172a", lw=1.5, ls="--", label="45-deg Pure Expectations Line (y = x)")
    # Pooled OLS fit line
    x_grid = np.linspace(1, 24, 100)
    ax1.plot(x_grid, 0.93 + 0.594 * x_grid, color="#16a34a", lw=2.0, label="Pooled HTM Fit: y = 0.93 + 0.594x (R2=0.78)")
    ax1.set_xlim(0, 26)
    ax1.set_ylim(0, 26)
    ax1.set_title("Panel A: H1 Fama–Bliss Hold-to-Maturity Test (N = 5,284 Obs)")
    ax1.set_xlabel("Ex-Ante Implied PT Fixed APY at Entry (%)")
    ax1.set_ylabel("Ex-Post Realized Floating APY to Maturity (%)")
    ax1.legend(loc="upper left", fontsize=7.6, framealpha=0.94)

    # Right: Sequential sUSDe maturity term-premium compression arc + benchmark peers
    susde_arc = t5[t5["cohort"].str.startswith("sUSDe")].copy()
    susde_arc["exp"] = susde_arc["cohort"].str.extract(r"\(([^)]+)\)")
    susde_arc = susde_arc.sort_values("exp")
    peers = t5[t5["cohort"].isin(["srUSDe (2026-01-15)", "reUSD (2025-12-18)", "weETHs (2025-06-26)", "wstETH (2025-12-25)"])]
    comb = pd.concat([susde_arc, peers], ignore_index=True)

    colors = ["#dc2626" if c.startswith("sUSDe") else ("#2563eb" if "wstETH" in c else "#7c3aed") for c in comb["cohort"]]
    bars = ax2.barh(comb["cohort"], comb["pt_term_prem_bps"], color=colors, alpha=0.88)
    ax2.axvline(0.0, color="#0f172a", lw=0.9)
    for bar, v in zip(bars, comb["pt_term_prem_bps"]):
        xpos = v + 18 if v >= 0 else v - 18
        ha = "left" if v >= 0 else "right"
        ax2.text(xpos, bar.get_y() + bar.get_height() / 2.0, f"{v:+.0f} bp", va="center", ha=ha, fontsize=8.0, fontweight="bold")
    ax2.set_xlim(-120, 920)
    ax2.set_title("Panel B: Realized PT Term Premium Compression Across Cohorts")
    ax2.set_xlabel("Median Hold-to-Maturity Term Premium: Implied - Realized Float (bps)")
    ax2.invert_yaxis()

    fig.tight_layout()
    save_fig(fig, "fig2_expectations_hypothesis_fama_bliss.png")


def fig3_yt_payoffs_and_pull_to_par(df: pd.DataFrame, t5: pd.DataFrame) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.9))

    top12 = t5.head(12).copy()
    colors = [
        "#991b1b" if r == "Pure_Points_Dollar" else ("#dc2626" if r == "Dollar_Cash_Plus_Points" else ("#2563eb" if r == "ETH_LST_Pure_wstETH" else "#ea580c"))
        for r in top12["regime"]
    ]
    bars = ax1.barh(top12["cohort"], top12["med_yt_cash_ret_pct"], color=colors, alpha=0.88)
    ax1.axvline(0.0, color="#0f172a", lw=0.9)
    for bar, ret, lev in zip(bars, top12["med_yt_cash_ret_pct"], top12["med_yt_leverage_x"]):
        ax1.text(ret - 2.0 if ret > -85 else ret + 2.0, bar.get_y() + bar.get_height() / 2.0, f"{ret:.1f}% ({lev:.0f}x)", va="center", ha="right" if ret > -85 else "left", fontsize=7.6, fontweight="bold", color="white" if ret <= -85 else "#0f172a")
    ax1.set_xlim(-112, 8)
    ax1.invert_yaxis()
    ax1.set_title("Panel A: Realized Hold-to-Maturity YT Cash Returns (Ex-Points)")
    ax1.set_xlabel("Median Realized YT Cash Return to Maturity (%) [Label: Median YT Leverage]")

    # Right: Binned Pull-to-Par Daily Rate Vol & Dollar Spread by Days-to-Maturity
    bins = [5, 15, 30, 60, 90, 130, 180, 365]
    labels = ["5-15d", "15-30d", "30-60d", "60-90d", "90-130d", "130-180d", "180-365d"]
    sub = df[(df["dtm"] >= 5) & (df["dtm"] <= 365) & (df["regime"] == "Dollar_Cash_Plus_Points")].copy()
    sub["dtm_bin"] = pd.cut(sub["dtm"], bins=bins, labels=labels)
    g = sub.groupby("dtm_bin", observed=False).agg(
        vol_bps=("abs_d_implied_bps", "mean"),
        spread_bps=("spread_imp_minus_und_bps", "mean"),
    ).reset_index()

    x = np.arange(len(g))
    ax2.bar(x - 0.18, g["spread_bps"], width=0.36, color="#7c3aed", alpha=0.85, label="Mean Fixed - Floating Spread (bps, left)")
    ax2.set_ylabel("Fixed - Floating Spread (bps)", color="#6d28d9")
    ax2.tick_params(axis="y", labelcolor="#6d28d9")
    ax2.set_xticks(x)
    ax2.set_xticklabels(g["dtm_bin"], rotation=15)
    ax2.set_xlabel("Days to Maturity (DTM Bucket)")

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.plot(x + 0.18, g["vol_bps"], color="#dc2626", marker="o", lw=2.0, ms=6.0, label="Mean Daily |dImplied APY| (bps, right)")
    ax2_r.set_ylabel("Daily Rate Volatility |dImplied APY| (bps)", color="#b91c1c")
    ax2_r.tick_params(axis="y", labelcolor="#b91c1c")
    ax2.set_title("Panel B: Dollar PT Inverted Spread Slope & Pull-to-Par Volatility")
    l1, lb1 = ax2.get_legend_handles_labels()
    l2, lb2 = ax2_r.get_legend_handles_labels()
    ax2.legend(l1 + l2, lb1 + lb2, loc="upper right", fontsize=7.6, framealpha=0.94)

    fig.tight_layout()
    save_fig(fig, "fig3_yt_cash_payoff_graveyard.png")


def fig4_macro_and_perp_transmission(df: pd.DataFrame) -> None:
    susde = tvl_weighted_daily(df, df["name"] == "sUSDe")
    wst = tvl_weighted_daily(df, df["regime"] == "ETH_LST_Pure_wstETH")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.8))

    ax1.plot(susde["dt"], susde["imp"], color="#dc2626", lw=1.9, label="sUSDe Implied PT APY (TVL-Wtd)")
    ax1.plot(susde["dt"], susde["btc_fund"], color="#0284c7", lw=1.4, alpha=0.85, label="Binance BTC 7d Perp Funding APR (beta=+0.44, t=+5.12)")
    ax1.axhline(0.0, color="#64748b", lw=0.8, ls="--")
    ax1.set_title("Panel A: Perpetual Carry Transmission into sUSDe PT Fixed Yields")
    ax1.set_ylabel("Annualized Rate (% APR / APY)")
    ax1.set_xlabel("Date (2024–2026)")
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax1.tick_params(axis="x", rotation=20)
    ax1.legend(loc="upper right", fontsize=7.8, framealpha=0.94)

    ax2.plot(wst["dt"], wst["imp"], color="#7c3aed", lw=1.9, label="wstETH Implied PT APY (beta_fund=-0.006, Granger p=0.85)")
    ax2.plot(wst["dt"], wst["und"], color="#16a34a", lw=1.5, ls="--", label="wstETH Underlying ETH Staking APY")
    ax2.plot(wst["dt"], wst["irx"], color="#0f172a", lw=1.3, ls=":", label="3M US T-Bill (^IRX, R2=0.76)")
    ax2.set_title("Panel B: Clean Placebo — wstETH PT Decoupled from Perp Funding")
    ax2.set_ylabel("Annualized Rate (% APY)")
    ax2.set_xlabel("Date (2023–2026)")
    ax2.set_ylim(0, 7.5)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax2.tick_params(axis="x", rotation=20)
    ax2.legend(loc="upper right", fontsize=7.8, framealpha=0.94)

    fig.tight_layout()
    save_fig(fig, "fig4_perp_funding_macro_transmission.png")


def fig5_causal_backtest() -> None:
    bt = pd.read_csv(PROC / "pendle_causal_backtest_daily.csv")
    bt["dt"] = pd.to_datetime(bt["date"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.8))

    series_cfg = [
        ("r_dollar_pt", "Top-3 Dollar PT Curve Roll (11.06% CAGR, Net 25bp)", "#16a34a", "-", 2.2),
        ("r_switcher", "Causal Spread-Gated Switcher (8.45% CAGR, Net 20bp)", "#7c3aed", "-", 2.0),
        ("r_pt_roll", "Static Rolling sUSDe PT (8.21% CAGR, Net 20bp)", "#dc2626", "--", 1.7),
        ("r_float", "Static Floating sUSDe (6.34% CAGR)", "#2563eb", "-", 1.6),
        ("r_irx", "3M US T-Bills ^IRX (4.01% CAGR)", "#475569", ":", 1.4),
    ]
    for col, lbl, c, ls, lw in series_cfg:
        eq = 100.0 * np.cumprod(1.0 + bt[col].values)
        ax1.plot(bt["dt"], eq, color=c, ls=ls, lw=lw, label=lbl)
    ax1.set_title("Panel A: Strictly Causal OOS On-Chain Treasury Equity Curves ($100 Base)")
    ax1.set_ylabel("Portfolio Value (USD, Net of AMM Swap Fees)")
    ax1.set_xlabel("Date (768 OOS Days)")
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax1.tick_params(axis="x", rotation=20)
    ax1.legend(loc="upper left", fontsize=7.6, framealpha=0.94)

    # Right: Rolling 60d annualized excess yield over Static Floating sUSDe (bps/yr)
    ex_sw = (bt["r_switcher"] - bt["r_float"]).rolling(60, min_periods=20).mean() * 365.0 * 10000.0
    ex_dp = (bt["r_dollar_pt"] - bt["r_float"]).rolling(60, min_periods=20).mean() * 365.0 * 10000.0
    ax2.axhline(0.0, color="#0f172a", lw=0.9, ls="--")
    ax2.plot(bt["dt"], ex_dp, color="#16a34a", lw=1.9, label="Top-3 Dollar PT Roll minus Floating sUSDe (60d MA)")
    ax2.plot(bt["dt"], ex_sw, color="#7c3aed", lw=1.8, label="Causal Switcher minus Floating sUSDe (60d MA)")
    # Shade Switcher-in-PT regime
    in_pt = bt["sw_in_pt"].values > 0
    ax2.fill_between(bt["dt"], -200, 1000, where=in_pt, color="#ede9fe", alpha=0.55, label="Switcher Locked in Fixed PT (t-1 Spread >= +100bp)")
    ax2.set_ylim(-200, 1000)
    ax2.set_title("Panel B: Rolling 60-Day Net Fixed-Rate Alpha Over Floating sUSDe")
    ax2.set_ylabel("Annualized Excess Yield vs. Floating (bps/yr)")
    ax2.set_xlabel("Date")
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax2.tick_params(axis="x", rotation=20)
    ax2.legend(loc="upper right", fontsize=7.6, framealpha=0.94)

    fig.tight_layout()
    save_fig(fig, "fig5_causal_treasury_backtest.png")


def main() -> None:
    print("Generating Paper #19 figures (300 DPI)...")
    df = pd.read_csv(PROC / "pendle_enriched_panel.csv")
    active = pd.read_csv(RAW / "pendle_active_markets.csv")
    t5 = pd.read_csv(TAB / "table5_pt_vs_yt_realized_payoffs.csv")

    fig1_yield_curves_and_regimes(df, active)
    fig2_expectations_hypothesis(df, t5)
    fig3_yt_payoffs_and_pull_to_par(df, t5)
    fig4_macro_and_perp_transmission(df)
    fig5_causal_backtest()
    print("All 5 Paper #19 figures generated successfully.")


if __name__ == "__main__":
    main()
