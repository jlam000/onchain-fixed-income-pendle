# Paper #19 — On-Chain Fixed-Income Term Structure: Implied Yield Curves, Principal-Token (`Pendle PT/YT`) Pricing, and Carry Risk Premia

**Author:** Dr. Tsz Leung Lam (*Independent Researcher, Hong Kong*)  
**Portfolio:** [GitHub](https://github.com/jlam000) · [Research Website](https://jlam000.github.io)

## Headline Empirical Findings (`8,680` Market-Days · `51` Flagship Pendle Pools · `37` Matured Cohorts · `\$1.32B` Peak TVL)

1. **H1 Expectations Hypothesis Crushing Rejection (`N = 5,284` Exact Hold-to-Maturity Obs):** Regressing realized future floating APY on ex-ante implied PT APY yields $\beta = 0.594$ ($t_{\beta \ne 1} = -51.70$, $R^2 = 0.779$) and a **Fixed-Rate Term Premium of `+173.7 bps/yr` (`t = +13.13`, HAC-14)**, with fixed-rate `PT` beating realized floating carry on **`86.7%`** of all trading days.
2. **Points-Subsidized Convenience Yield Decomposition:** The PT term premium is **`7.3x` larger** in Dollar Cash+Points pools (`+272.0 bps/yr`, `t = +8.22`, `88.0%` win rate) and **`2.9x` larger** in ETH restaking LRTs (`+108.9 bps/yr`, `t = +7.90`) than in points-free `wstETH` (`+37.3 bps/yr`, `t = +9.19`), while zero-cash pure-points pools (`USDe`, `USR`) pay a `7.28%` median (`+775.2 bps` mean) pure airdrop subsidy to PT lenders.
3. **H2 Two-Way FE Term-Structure Dynamics:** Dollar yieldcoins exhibit a sharply **inverted Fixed−Floating spread slope** (`-643.6 bps/yr`, `t = -11.39`) and significant **pull-to-par rate volatility** (`+129.9 bps` on $1/\sqrt{\text{DTM}}$, `t = +2.67`) cushioned by pool depth (`log(TVL)`, `t = -4.19`).
4. **H3 Perp Carry & Macro Transmission:** Binance `BTC` perpetual funding drives TVL-weighted `sUSDe` PT fixed yields ($\beta = +0.439$, `t = +5.12`, Granger $p = 0.032$, $R^2 = 0.557$), whereas `wstETH` serves as a clean null placebo ($\beta = -0.006$, Granger $p = 0.846$).
5. **H4 Leveraged `YT` Payoff Graveyard & Maturation Arc:** Across flagship matured cohorts, `28x–117x` leveraged YT buyers lost `-19.0%` to `-62.7%` cash (and `-100%` in pure-points pools) before `sUSDe` term premia compressed monotonically from `+752 bps` (`May 2025`) to `-3 bps` (`May 2026`).
6. **H5 Strictly Causal OOS Treasury Backtest (`768` Days, Net of `20–25 bps` AMM Costs):** `Causal Spread-Gated Switcher` achieves **`8.45%` CAGR** (`8.87` Excess Sharpe, `-0.19%` MaxDD) and `Top-3 Dollar PT Curve Roll` delivers **`11.06%` CAGR** (`11.00` Excess Sharpe, `-0.24%` MaxDD) vs. `6.34%` Static Floating `sUSDe` and `4.01%` 3M US T-Bills (`^IRX`).

## Quickstart

```bash
python run_all.py
pytest -v
```
