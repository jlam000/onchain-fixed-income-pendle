"""
Paper #19 — Automated Quantitative & Fixed-Income Invariants Test Suite.
"""
from __future__ import annotations

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
TAB = ROOT / "data" / "tables"
FIG = ROOT / "figures"


def test_panel_completeness() -> None:
    df = pd.read_csv(PROC / "pendle_enriched_panel.csv")
    assert len(df) >= 8_000, f"Expected >= 8,000 market-days, got {len(df)}"
    assert df["address"].nunique() >= 45
    assert (df["pt_price"] > 0).all() and (df["pt_price"] <= 1.05).all()


def test_expectations_hypothesis_rejection() -> None:
    t2 = pd.read_csv(TAB / "table2_expectations_hypothesis_fama_bliss.csv")
    all_htm = t2[(t2["cohort"] == "All Cash-Yielding Markets") & (t2["horizon"] == "Hold-to-Maturity")].iloc[0]
    assert all_htm["n_obs"] >= 5_000
    assert all_htm["beta_imp"] < 0.75
    assert all_htm["t_beta_ne_1"] < -20.0
    assert all_htm["mean_term_prem_bps"] > 150.0
    assert all_htm["t_tp_hac14"] > 8.0
    assert all_htm["pct_pt_beats_float"] > 80.0

    dol = t2[(t2["cohort"].str.startswith("Dollar Cash+Points")) & (t2["horizon"] == "Hold-to-Maturity")].iloc[0]
    wst = t2[t2["cohort"].str.contains("wstETH")].iloc[0]
    assert dol["mean_term_prem_bps"] > 5.0 * wst["mean_term_prem_bps"]


def test_twfe_macro_and_causal_backtest() -> None:
    t3 = pd.read_csv(TAB / "table3_term_structure_twfe.csv")
    slope = t3[t3["regressor"] == "dtm_x_dollar"].iloc[0]
    assert slope["coef"] < -300.0 and slope["t_stat"] < -5.0

    t4 = pd.read_csv(TAB / "table4_perp_macro_transmission.csv").set_index("curve_series")
    assert t4.loc["sUSDe Implied Fixed APY (TVL-Weighted)", "t_btc_fund_hac14"] > 3.0
    assert t4.loc["wstETH Implied Fixed APY (TVL-Weighted)", "granger_fund_to_pt_p5"] > 0.20

    t6 = pd.read_csv(TAB / "table6_causal_treasury_backtest.csv").set_index("strategy")
    assert t6.loc["4. Causal Spread-Gated Switcher (Net 20bp)", "cagr_pct"] > t6.loc["2. Static Floating sUSDe", "cagr_pct"] + 1.5
    assert t6.loc["5. Top-3 Dollar PT Curve Roll (Net 25bp)", "cagr_pct"] > 10.0


def test_all_five_figures_exist() -> None:
    for fn in [
        "fig1_pendle_yield_curves_and_regimes.png",
        "fig2_expectations_hypothesis_fama_bliss.png",
        "fig3_yt_cash_payoff_graveyard.png",
        "fig4_perp_funding_macro_transmission.png",
        "fig5_causal_treasury_backtest.png",
    ]:
        p = FIG / fn
        assert p.exists() and p.stat().st_size > 40_000, f"Missing or tiny figure: {fn}"
