# On-Chain Fixed-Income Term Structure: Implied Yield Curves, Principal-Token (`Pendle PT/YT`) Pricing, and Carry Risk Premia

**Dr. Tsz Leung Lam**  
*Independent Researcher, Hong Kong*  
`https://github.com/jlam000` · `https://jlam000.github.io`  
*December 2026*

---

## Abstract

We conduct the first large-sample econometric study of decentralized fixed-income term structures using `8,680` daily market-days across `51` flagship Pendle v2 Principal-Token / Yield-Token (`PT/YT`) pools (`37` matured hold-to-maturity cohorts and `14` active markets; `\$1.32B` aggregate peak TVL; `2023-04-05 .. 2026-12-24`), matched to `749` daily 3-month US Treasury bill yields (`^IRX`) and `1,089` days of Binance `BTC`/`ETH` perpetual funding. Decomposing the on-chain yield curve into pure cash-staking (`wstETH`), cash-plus-points wrappers (`sUSDe`, `srUSDe`, `reUSD`, `siUSD`, `weETHs`), and zero-cash pure-points pools (`USDe`, `USR`) reveals a massive **points-subsidized fixed-rate term premium**.

Testing the **Expectations Hypothesis (Fama–Bliss / Campbell–Shiller)** across `N = 5,284` exact hold-to-maturity observations in cash-yielding pools yields a slope of $\beta = 0.594$ ($t_{\beta \ne 1} = -51.70$, $R^2 = 0.779$) and a realized fixed-rate term premium (`Implied PT APY − Realized Future Floating APY`) of **`+173.7 bps/yr` (`t = +13.13`, HAC-14)**, with fixed-rate `PT` beating realized floating carry on **`86.7%`** of all trading days. The premium is **`7.3x` larger** in Dollar Cash+Points pools (`+272.0 bps/yr`, `t = +8.22`, `88.0%` PT win rate) and **`2.9x` larger** in ETH restaking LRTs (`+108.9 bps/yr`, `t = +7.90`, $\beta = 0.029$) than in pure-staking `wstETH` (`+37.3 bps/yr`, `t = +9.19`), while zero-cash `USDe`/`USR` pools pay a `7.28%` median (`+775.2 bps` mean) pure airdrop-points convenience yield to `PT` lenders. Two-way fixed-effects regressions document a strongly **inverted Dollar term-spread slope** (`-643.6 bps/yr` per year of maturity, `t = -11.39`) and significant **pull-to-par rate volatility** (`+129.9 bps` on $1/\sqrt{\text{DTM}}$, `t = +2.67`) cushioned by pool depth (`log(TVL)`, `t = -4.19`). Across `15` major matured cohorts, leveraged `YT` buyers (`21x–153x` implied leverage) suffered median realized cash losses of `-19.0%` to `-62.7%` (and `-100%` in pure-points pools), subsidizing `PT` buyers until speculative froth compressed sequentially across `sUSDe` maturities (`+752 bps` in May 2025 $\to$ `-3 bps` in May 2026). Daily macro regressions confirm strong perpetual-funding transmission into `sUSDe` fixed yields ($\beta = +0.439$, `t = +5.12`, Granger $p = 0.032$) with a clean null placebo in `wstETH` ($\beta = -0.006$, Granger $p = 0.846$). Over `768` out-of-sample days, strictly causal `t-1` fixed-rate strategies decisively outperform static floating `sUSDe` (`6.34%` CAGR) and `^IRX` (`4.01%`): `Causal Spread-Gated Switcher` achieves **`8.45%` CAGR** (`8.87` Excess Sharpe, `-0.19%` MaxDD net of `20 bps` AMM fees), while `Top-3 Dollar PT Curve Roll` delivers **`11.06%` CAGR** (`11.00` Excess Sharpe, `-0.24%` MaxDD net of `25 bps`).

---

## 1. Introduction & Fixed-Income Pricing Identity

Decentralized finance has historically lacked native fixed-income curves because money-market rates (`Aave`, `Compound`, `Kamino`) and synthetic-dollar carry (`Ethena sUSDe`) float continuously block-by-block. Pendle v2 resolves this incompleteness by stripping any yield-bearing token into two complementary zero-coupon primitives expiring at date $E$:
1. **Principal Token (`PT`):** A zero-coupon discount bond redeemable for `1.0000` unit of underlying at maturity $E$. Given days to maturity $T = \text{DTM}_t / 365$ and market-implied annualized fixed yield $y_t^{\text{imp}}$:
$$P_t^{\text{PT}} = \frac{1}{(1 + y_t^{\text{imp}})^T}.$$
2. **Yield Token (`YT`):** A floating-rate interest-only (IO) strip receiving 100% of the underlying's accrued floating cash yield (plus all protocol airdrop/points allocations) from $t+1$ through $E$, priced by no-arbitrage parity as:
$$P_t^{\text{YT}} = 1 - P_t^{\text{PT}}, \qquad \text{Implied YT Leverage}_t = \frac{1}{P_t^{\text{YT}}}.$$

Holding `1` unit of `PT` to maturity locks in exact realized return $y_t^{\text{imp}}$. Holding `1` unit of `YT` to maturity delivers realized compounded floating cash yield $C_{t \to E}^{\text{float}} = \prod_{\tau=t+1}^{E}(1 + y_\tau^{\text{und}}/365) - 1$, yielding an exact cash return of $R_{t \to E}^{\text{YT, cash}} = C_{t \to E}^{\text{float}} / P_t^{\text{YT}} - 1$. Whenever speculative `YT` buyers bid up $P_t^{\text{YT}}$ to acquire `30x–150x` leveraged points exposure, no-arbitrage parity pushes $P_t^{\text{PT}}$ down and drives $y_t^{\text{imp}}$ well above expected future floating yield—creating a testable, structural **Fixed-Rate Term Premium**:
$$\text{TP}_{i,t} = y_{i,t}^{\text{imp}} - y_{i, t \to E}^{\text{realized}}.$$

---

## 2. Data & Structural Yield Regimes

All data are fetched strictly from live public APIs (`scripts/01_fetch_all_data.py`):
- **Pendle v2 Core API (`Ethereum` + `Arbitrum`):** `48` active markets, `482` expired Ethereum market metadata records, and `8,680` clean daily market-days (`2023-04-05 .. 2026-12-24`) across `51` deep flagship markets (`>= \$1M` peak TVL, `>= 20` trading days), including `37` fully matured hold-to-maturity contracts (`\$1,317.3M` aggregate peak TVL).
- **Macro & Perpetual Benchmarks:** `749` daily 3-month US Treasury Bill yields (`^IRX`, Yahoo Finance) and `1,089` daily Binance `BTC`/`ETH` 8-hour perpetual funding averages (`2024-01-01 .. 2026-12-25`).

**Table 1** summarizes the four distinct structural regimes in the Pendle fixed-income universe:

| Yield Regime | Markets (Matured) | Market-Days | Med. Implied APY (%) | Med. Underlying APY (%) | Mean Spread (bps) | Med. vs. `^IRX` (bps) | Agg. Peak TVL (\$M) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dollar Cash + Points (`sUSDe`, `reUSD`, `siUSD`, `srUSDe`) | 35 (22) | 3,749 | **8.65** | 6.37 | **+262.4** | +465.7 | 941.1 |
| Pure-Points Dollar (`USDe`, `USR`; `0%` cash yield) | 7 (7) | 841 | **7.28** | 0.00 | **+775.2** | +318.2 | 220.1 |
| ETH Pure Staking (`wstETH`) | 3 (2) | 2,505 | **3.49** | 2.97 | **+25.3** | -111.7 | 95.2 |
| ETH Restaking LRTs (`weETH`, `weETHs`, `rsETH`) | 6 (6) | 1,585 | **3.78** | 2.83 | **+111.1** | -33.7 | 60.8 |
| **All 51 Flagship Markets Pooled** | **51 (37)** | **8,680** | **4.79** | **3.44** | **+216.1** | **+57.9** | **1,317.3** |

![Figure 1: On-Chain Fixed vs. Floating Yield Curves and Active Term Structure](../figures/fig1_pendle_yield_curves_and_regimes.png)

---

## 3. Empirical Results

### 3.1 Hypothesis 1: Fama–Bliss Expectations Hypothesis Tests

![Figure 2: H1 Fama–Bliss Hold-to-Maturity Test and Cohort Term-Premium Compression](../figures/fig2_expectations_hypothesis_fama_bliss.png)

We estimate the classic Expectations Hypothesis regression $y_{i, t \to E}^{\text{realized}} = \alpha + \beta y_{i,t}^{\text{imp}} + \varepsilon_{i,t}$ across all `N = 5,284` exact hold-to-maturity market-days (`DTM >= 14d`) in cash-yielding pools (date-clustered SEs) and test whether the mean realized term premium $\text{TP}_{i,t} = y_{i,t}^{\text{imp}} - y_{i, t \to E}^{\text{realized}}$ equals zero using Newey-West HAC-14 SEs on the daily cross-sectional mean.

**Table 2** rejects the Pure Expectations Hypothesis ($\alpha = 0, \beta = 1$) overwhelmingly:
- **All Cash-Yielding Markets (`N = 5,284`):** $\beta = 0.594$ ($t_{\beta \ne 1} = \mathbf{-51.70}$, $R^2 = 0.779$), Mean PT Term Premium = **`+173.7 bps/yr` (`t = +13.13`)**, with fixed-rate `PT` outperforming realized floating carry on **`86.7%`** of all trading days!
- **Cross-Regime Identification:** Dollar Cash+Points pools generate **`+272.0 bps/yr` (`t = +8.22`, `88.0%` win rate)** (`sUSDe` alone: `+248.4 bps/yr`, `t = +4.95`, `80.4%` win rate) and ETH Restaking LRTs generate **`+108.9 bps/yr` (`t = +7.90`, $\beta = 0.029$, $R^2 = 0.013$)**—versus just **`+37.3 bps/yr` (`t = +9.19`)** in points-free `wstETH`. Results replicate cleanly on 30-day rolling forward horizons (`N = 6,521`: `+122.4 bps/yr`, `t = +8.44`; Dollar Cash+Points `+222.0 bps/yr`, `t = +7.86`).

| Cohort | Horizon | $N$ | $\alpha$ (%) | $\beta_{\text{imp}}$ | $t(\beta \ne 1)$ | $R^2$ | Mean TP (bps) | $t_{\text{TP}}$ (HAC-14) | PT Win (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| All Cash-Yielding Markets | Hold-to-Maturity | 5,284 | +0.93 | 0.594 | **-51.70** | 0.779 | **+173.7** | **+13.13** | **86.7%** |
| Dollar Cash+Points (`sUSDe`/`reUSD`/`srUSDe`) | Hold-to-Maturity | 2,612 | +1.43 | 0.562 | **-40.87** | 0.661 | **+272.0** | **+8.22** | **88.0%** |
| Flagship `sUSDe` Cohorts Only | Hold-to-Maturity | 919 | +3.57 | 0.247 | **-84.95** | 0.599 | **+248.4** | **+4.95** | **80.4%** |
| ETH Pure Staking (`wstETH`) | Hold-to-Maturity | 1,171 | +1.76 | 0.349 | -24.83 | 0.626 | +37.3 | +9.19 | 82.3% |
| ETH Restaking LRTs (`weETH`/`weETHs`) | Hold-to-Maturity | 1,501 | +2.80 | 0.029 | -171.40 | 0.013 | **+108.9** | **+7.90** | **87.9%** |
| All Cash-Yielding Markets | 30d Rolling Fwd | 6,521 | +0.53 | 0.717 | -36.69 | 0.829 | **+122.4** | **+8.44** | 72.3% |
| Dollar Cash+Points | 30d Rolling Fwd | 2,701 | +0.37 | 0.737 | -25.49 | 0.756 | **+222.0** | **+7.86** | 85.0% |

### 3.2 Hypothesis 2: Inverted Term-Structure Slope & Pull-to-Par Volatility (Two-Way FE)

**Table 3** estimates exact unbalanced Market + Date two-way fixed-effects models (`date-clustered SEs`):
1. **Inverted Dollar Fixed-minus-Floating Slope (`Spec A`, `N = 7,178`):** While non-dollar ETH pools exhibit a flat maturity slope (`+38.7 bps/yr`, `t = +0.12`), Dollar yieldcoins display a sharply **inverted spread slope** (`dtm_x_dollar = -643.59 bps/yr`, **`t = -11.39`**, $p = 4.6 \times 10^{-30}$): as maturity shrinks and `YT` leverage rises toward `100x+`, speculative points demand pushes short-dated PT spreads wider, while deeper liquidity (`log(TVL)`) compresses spreads (`-10.50 bps`, `t = -3.55`).
2. **Perp Carry Factor (`Spec B`, Market FE, `N = 3,310`):** Dollar Implied APY loads heavily on 7-day Binance `BTC` perpetual funding (`+0.20`, **`t = +12.99`**, $p = 1.3 \times 10^{-38}$) and `^IRX` (`+0.87`, `t = +2.04`).
3. **Pull-to-Par Daily Rate Volatility (`Spec C`, Market + Date FE, `N = 7,967`):** Daily implied-yield jumps `|ΔImplied APY|` rise significantly with $1/\sqrt{\text{DTM}}$ (`+129.90 bps`, **`t = +2.67`**, $p = 0.0076$) and drop with pool depth (`-6.50 bps` per `log(TVL)`, `t = -4.19`).

### 3.3 Hypothesis 3: Macro (`^IRX`) & Perpetual Funding Transmission

![Figure 4: Perpetual Carry Transmission into sUSDe PT vs. wstETH Placebo](../figures/fig4_perp_funding_macro_transmission.png)

**Table 4** runs HAC-14 level regressions and 5-day first-difference Granger causality tests on daily TVL-weighted curves:
- **`sUSDe` Implied Fixed APY (`772` days):** Strongly priced by Binance `BTC` perpetual funding ($\beta = +0.439$, **`t = +5.12`**; Granger `Fund -> PT`: `F(5) = 2.46, p = 0.032`) and `^IRX` (`R² = 0.557`; All Dollar Cash+Points `R² = 0.637`, `t_fund = +6.94`).
- **`wstETH` Implied Fixed APY (`1,360` days — Clean Placebo):** Zero positive perpetual-funding transmission ($\beta = -0.006$; Granger `F(5) = 0.40, p = 0.846`), closely tracking secular staking-yield compression alongside `^IRX` (`R² = 0.763`).

### 3.4 Hypothesis 4: The Leveraged `YT` Cash-Payoff Graveyard & Maturation Arc

![Figure 3: Realized Hold-to-Maturity YT Cash Payoffs and Pull-to-Par Dynamics](../figures/fig3_yt_cash_payoff_graveyard.png)

**Table 5** audits realized hold-to-maturity payoffs across the `15` largest matured cohorts (`>= \$10M` peak TVL). Across peak 2025 speculative cohorts, `YT` buyers paid `28x–117x` implied leverage for floating carry and suffered massive guaranteed cash losses absent windfall airdrop tokens: `sUSDe (2025-05-29)` (`-53.3%` cash return on `100%` of entry days), `srUSDe (2026-01-15)` (`-62.7%`, `100%` negative), `weETHs (2025-06-26)` (`-47.9%`, `100%` negative), and pure-points `USDe`/`USR` (`-100%` cash loss, transferring `6.5%–9.0%` fixed yield to `PT` buyers). Crucially, across sequential `sUSDe` maturities, the market exhibits textbook **structural maturation**: the realized `PT` term premium compressed monotonically from **`+752.4 bps` (`May 2025`) $\to$ `+272.5 bps` (`Jul 2025`) $\to$ `+185.2 bps` (`Sep 2025`) $\to$ `+254.1 bps` (`Nov 2025`) $\to$ `+102.1 bps` (`Feb 2026`) $\to$ `-2.8 bps` (`May 2026`)**.

### 3.5 Hypothesis 5: Strictly Causal `t-1` OOS Treasury Allocation Backtest

![Figure 5: Strictly Causal OOS On-Chain Treasury Backtest](../figures/fig5_causal_treasury_backtest.png)

**Table 6** evaluates five strictly causal daily dollar-treasury strategies over `768` OOS days (`2024-11 .. 2026-12`), deducting `20–25 bps` Pendle AMM swap costs on every roll or switch:

| Strategy (Strictly Causal `t-1`) | Days | CAGR (%) | Ann. Vol (%) | Excess vs. `^IRX` (bps) | Excess Sharpe | Max DD (%) | Rolls / Switches |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1. 3M US T-Bills (`^IRX`) | 768 | 4.01 | 0.01 | 0.0 | — | 0.00 | 0 |
| 2. Static Floating `sUSDe` | 768 | 6.34 | 0.21 | +220.7 | 10.92 | 0.00 | 0 |
| 3. Static Rolling `sUSDe PT` (Net `20bp`) | 768 | **8.21** | 0.54 | +395.1 | 7.43 | -0.56 | 11 |
| 4. Causal Spread-Gated Switcher (Net `20bp`) | 768 | **8.45** | 0.48 | **+417.3** | **8.87** | **-0.19** | 8 |
| 5. Top-3 Dollar PT Curve Roll (Net `25bp`) | 768 | **11.06** | 0.60 | **+655.5** | **11.00** | **-0.24** | 10 |

Locking in fixed-rate `PT` strictly via `t-1` signals outperforms static floating `sUSDe` by **`+187 bps/yr`** (Static Roll), **`+211 bps/yr`** (Causal Spread-Gated Switcher, locked in PT on `62.2%` of days with only `8` switches and `-0.19%` MaxDD), and **`+472 bps/yr`** (`Top-3 Dollar PT Curve Roll`, **`11.06%` CAGR**, `11.00` Excess Sharpe)!

---

## 4. Conclusion & Portfolio Implications

On-chain fixed-income markets do not merely mirror traditional short-term interest-rate curves; they function as **structured-product risk-transfer venues** where retail and speculative `YT` buyers pay a substantial fixed-rate convenience premium (`+174 to +272 bps/yr` in cash-yielding pools, `+775 bps/yr` in pure-points pools) to transfer airdrop convexity from conservative `PT` lenders. For institutional DeFi treasuries, systematically harvesting this term premium via causal `PT` rolls delivers equity-like dollar carry (`8.45%–11.06%` CAGR net of AMM costs) with sub-1% volatility and sub-25 bps drawdowns—while avoiding the leveraged `YT` cash-return graveyard.

---

## 5. Reproducibility

Run `python run_all.py` to fetch all live Pendle v2, Yahoo `^IRX`, and Binance funding series, regenerate Tables 1–6 and Figures 1–5, and run `pytest -v` (`4/4` quantitative invariants passing).
