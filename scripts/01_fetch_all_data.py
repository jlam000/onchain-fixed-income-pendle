"""
Paper #19 — On-Chain Fixed-Income Term Structure:
Implied Yield Curves, Principal-Token (Pendle PT/YT) Pricing, and Carry Risk Premia.

01_fetch_all_data.py
Fetches 100% real public market data from:
  1. Pendle v2 Core API (Ethereum chainId=1 & Arbitrum chainId=42161):
     - Full active market cross-section (snapshot of live on-chain yield curve)
     - Paginated expired/matured Ethereum markets (for completed hold-to-maturity
       PT vs YT Expectations Hypothesis tests!)
     - Daily historical-data (timestamp, impliedApy, underlyingApy, baseApy,
       maxApy, tvl, totalTvl, tradingVolume) for the deepest active + matured
       flagship markets across Dollar Yieldcoins (sUSDe, USDe, srUSDe, siUSD,
       reUSD, reUSDe, USD3, strUSD, sUSDfr, fxSAVE) and ETH LST/LRTs
       (wstETH, weETH, eETH, rsETH, ezETH).
  2. Macro & Perp Benchmarks:
     - Yahoo Finance ^IRX (3-Month US Treasury Bill Yield)
     - Binance USD-M 8-hour BTCUSDT & ETHUSDT perpetual funding rates (2024-01..2026-12)
"""
from __future__ import annotations

import datetime as dt
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
RAW.mkdir(parents=True, exist_ok=True)
PROC.mkdir(parents=True, exist_ok=True)

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "PendleFixedIncomeTermStructure/1.0"})


def get_json(url: str, params: dict[str, Any] | None = None) -> Any:
    for attempt in range(4):
        try:
            r = SESSION.get(url, params=params, timeout=25)
            if r.status_code == 200:
                return r.json()
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(1.5 * (attempt + 1))
                continue
            return None
        except Exception:
            if attempt == 3:
                return None
            time.sleep(1.5 * (attempt + 1))
    return None


def classify_asset(name: str) -> str:
    n = name.lower()
    if any(k in n for k in ["eth", "steth", "eeth", "rseth", "ezeth", "pufeth", "rsweth", "meth", "cbeth"]):
        return "ETH_LST_LRT"
    if any(k in n for k in ["btc", "wbtc", "lbtc", "ebtc", "solvbtc", "cbbtc"]):
        return "BTC_Yield"
    if any(k in n for k in ["usd", "dai", "frax", "gho", "crvusd", "fxsave", "sbold", "maple", "syrup", "apollo"]):
        return "Dollar_Yieldcoin"
    return "Other"


def fetch_pendle_markets() -> tuple[pd.DataFrame, pd.DataFrame]:
    # 1. Active markets across Ethereum (1) and Arbitrum (42161)
    active_rows = []
    for chain_id, chain_name in [(1, "Ethereum"), (42161, "Arbitrum")]:
        js = get_json(f"https://api-v2.pendle.finance/core/v1/{chain_id}/markets/active")
        if not js:
            continue
        for m in js.get("markets", []):
            det = m.get("details", {})
            nm = str(m.get("name", ""))
            active_rows.append(
                {
                    "chain_id": chain_id,
                    "chain": chain_name,
                    "address": m.get("address", ""),
                    "name": nm,
                    "asset_class": classify_asset(nm),
                    "expiry": str(m.get("expiry", ""))[:10],
                    "is_expired": False,
                    "liquidity_usd": float(det.get("liquidity") or 0.0),
                    "total_tvl_usd": float(det.get("totalTvl") or 0.0),
                    "trading_vol_24h_usd": float(det.get("tradingVolume") or 0.0),
                    "implied_apy_pct": float(det.get("impliedApy") or 0.0) * 100.0,
                    "underlying_apy_pct": float(det.get("underlyingApy") or 0.0) * 100.0,
                    "aggregated_apy_pct": float(det.get("aggregatedApy") or 0.0) * 100.0,
                    "pendle_apy_pct": float(det.get("pendleApy") or 0.0) * 100.0,
                    "pt_price": float(det.get("ptPrice") or float("nan")) if det.get("ptPrice") is not None else float("nan"),
                    "yt_price": float(det.get("ytPrice") or float("nan")) if det.get("ytPrice") is not None else float("nan"),
                }
            )
    active_df = pd.DataFrame(active_rows).sort_values("liquidity_usd", ascending=False).reset_index(drop=True)

    # 2. Expired Ethereum markets (paginate up to 500 to collect flagship sUSDe, USDe, wstETH, weETH, eETH, srUSDe, reUSD, etc.)
    exp_rows = []
    for skip in range(0, 500, 100):
        js = get_json("https://api-v2.pendle.finance/core/v1/1/markets", params={"limit": 100, "skip": skip, "is_expired": "true"})
        if not js or not js.get("results"):
            break
        for m in js["results"]:
            nm = str(m.get("proName") or m.get("name") or "")
            exp_rows.append(
                {
                    "chain_id": 1,
                    "chain": "Ethereum",
                    "address": m.get("address", ""),
                    "name": nm,
                    "asset_class": classify_asset(nm),
                    "expiry": str(m.get("expiry", ""))[:10],
                    "is_expired": True,
                    "liquidity_usd": float((m.get("liquidity") or {}).get("usd") or 0.0),
                    "total_tvl_usd": float(m.get("totalTvl") or 0.0),
                }
            )
        time.sleep(0.15)
    exp_df = pd.DataFrame(exp_rows).drop_duplicates(subset=["address"]).reset_index(drop=True)
    return active_df, exp_df


def fetch_historical_panel(active_df: pd.DataFrame, exp_df: pd.DataFrame) -> pd.DataFrame:
    # Select top 18 active Ethereum markets by liquidity + flagship matured 2024-2026 cohorts
    # across sUSDe, USDe, srUSDe, wstETH, weETH, eETH, reUSD, reUSDe, siUSD, USDS/sUSDS!
    act_sel = active_df[(active_df["chain_id"] == 1) & (active_df["liquidity_usd"] >= 500_000)].head(18).copy()

    flagship_keys = ["susde", "usde", "srusde", "wsteth", "weeth", "eeth", "reusd", "siusd", "susds", "usr", "rseth", "ezeth"]
    exp_cand = exp_df[
        (exp_df["expiry"] >= "2024-06-01")
        & (exp_df["expiry"] <= "2026-12-24")
        & (exp_df["name"].str.lower().apply(lambda x: any(k == x or x.startswith(k) for k in flagship_keys)))
    ].copy()
    # Deduplicate by (name, expiry) and keep up to 40 matured contracts
    exp_cand = exp_cand.drop_duplicates(subset=["name", "expiry"]).sort_values("expiry", ascending=False).head(42)

    targets = pd.concat(
        [
            act_sel[["chain_id", "address", "name", "asset_class", "expiry", "is_expired"]],
            exp_cand[["chain_id", "address", "name", "asset_class", "expiry", "is_expired"]],
        ],
        ignore_index=True,
    ).drop_duplicates(subset=["address"])

    print(f"Fetching daily historical curves for {len(targets)} Pendle markets ({len(act_sel)} active + {len(exp_cand)} matured)...")
    hist_rows = []
    ok_markets = 0
    for idx, row in targets.iterrows():
        addr = row["address"]
        cid = int(row["chain_id"])
        js = get_json(f"https://api-v2.pendle.finance/core/v2/{cid}/markets/{addr}/historical-data", params={"time_frame": "day"})
        if not js or not js.get("results"):
            continue
        res = js["results"]
        if len(res) < 20:
            continue
        # Filter out dead micro-markets with peak TVL < $1M
        peak_tvl = max(float(p.get("tvl") or 0.0) for p in res)
        if peak_tvl < 1_000_000.0:
            continue
        ok_markets += 1
        exp_dt = pd.Timestamp(row["expiry"])
        for p in res:
            d_str = str(p.get("timestamp", ""))[:10]
            if not d_str:
                continue
            d_dt = pd.Timestamp(d_str)
            dtm = int((exp_dt - d_dt).days)
            if dtm < 0:
                continue
            imp = p.get("impliedApy")
            und = p.get("underlyingApy")
            base_a = p.get("baseApy")
            max_a = p.get("maxApy")
            tvl = p.get("tvl")
            if imp is None or und is None:
                continue
            hist_rows.append(
                {
                    "date": d_str,
                    "address": addr,
                    "name": row["name"],
                    "asset_class": row["asset_class"],
                    "expiry": row["expiry"],
                    "is_expired": bool(row["is_expired"]),
                    "dtm": dtm,
                    "implied_apy_pct": float(imp) * 100.0,
                    "underlying_apy_pct": float(und) * 100.0,
                    "base_apy_pct": float(base_a) * 100.0 if base_a is not None else float("nan"),
                    "max_apy_pct": float(max_a) * 100.0 if max_a is not None else float("nan"),
                    "tvl_usd": float(tvl or 0.0),
                    "peak_tvl_usd": peak_tvl,
                }
            )
        time.sleep(0.10)

    hist_df = pd.DataFrame(hist_rows).drop_duplicates(subset=["address", "date"]).sort_values(["address", "date"]).reset_index(drop=True)
    print(f"  Kept {ok_markets} deep markets (>= $1M peak TVL, >= 20d history), total {len(hist_df):,} market-days.")
    return hist_df


def fetch_macro_and_funding() -> tuple[pd.DataFrame, pd.DataFrame]:
    # 1. Yahoo Finance v8 API ^IRX (3M US Treasury Bill Yield)
    p1 = int(dt.datetime(2024, 1, 1, tzinfo=dt.timezone.utc).timestamp())
    p2 = int(dt.datetime(2026, 12, 26, tzinfo=dt.timezone.utc).timestamp())
    y_js = get_json(
        "https://query1.finance.yahoo.com/v8/finance/chart/%5EIRX",
        params={"period1": p1, "period2": p2, "interval": "1d"},
    )
    res0 = y_js["chart"]["result"][0]
    ts_list = res0["timestamp"]
    closes = res0["indicators"]["quote"][0]["close"]
    irx_rows = []
    for ts, c in zip(ts_list, closes):
        if c is not None:
            irx_rows.append(
                {
                    "date": dt.datetime.fromtimestamp(int(ts), dt.timezone.utc).strftime("%Y-%m-%d"),
                    "irx_yield_pct": float(c),
                }
            )
    irx_df = pd.DataFrame(irx_rows).drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(drop=True)

    # 2. Binance 8h BTC & ETH perpetual funding (2024-01-01 .. 2026-12-25)
    start_ms = int(dt.datetime(2024, 1, 1, tzinfo=dt.timezone.utc).timestamp() * 1000)
    end_ms = int(dt.datetime(2026, 12, 26, tzinfo=dt.timezone.utc).timestamp() * 1000)
    f_rows = []
    for sym in ["BTCUSDT", "ETHUSDT"]:
        cur = start_ms
        while cur < end_ms:
            data = get_json("https://fapi.binance.com/fapi/v1/fundingRate", {"symbol": sym, "startTime": cur, "endTime": end_ms, "limit": 1000})
            if not data:
                break
            for r in data:
                ts = int(r["fundingTime"])
                rate = float(r["fundingRate"])
                f_rows.append(
                    {
                        "date": dt.datetime.fromtimestamp(ts / 1000, dt.timezone.utc).strftime("%Y-%m-%d"),
                        "symbol": sym,
                        "funding_apr_pct": rate * 3.0 * 365.0 * 100.0,
                    }
                )
            nxt = int(data[-1]["fundingTime"]) + 1
            if nxt <= cur or len(data) < 1000:
                break
            cur = nxt
            time.sleep(0.08)
    f_raw = pd.DataFrame(f_rows)
    f_daily = f_raw.groupby(["date", "symbol"])["funding_apr_pct"].mean().unstack().reset_index()
    f_daily.columns = ["date", "btc_fund_apr_pct", "eth_fund_apr_pct"]
    return irx_df, f_daily


def main() -> None:
    print("[1/3] Fetching Pendle v2 active & matured market registries...")
    active_df, exp_df = fetch_pendle_markets()
    active_df.to_csv(RAW / "pendle_active_markets.csv", index=False)
    exp_df.to_csv(RAW / "pendle_expired_markets_registry.csv", index=False)
    print(f"  Saved {len(active_df)} active markets (ETH+ARB) and {len(exp_df)} expired ETH markets.")

    print("[2/3] Fetching daily implied/underlying APY & TVL histories...")
    hist_df = fetch_historical_panel(active_df, exp_df)
    hist_df.to_csv(RAW / "pendle_daily_history.csv", index=False)

    print("[3/3] Fetching ^IRX T-Bill yields & Binance BTC/ETH perpetual funding...")
    irx_df, f_daily = fetch_macro_and_funding()
    irx_df.to_csv(RAW / "irx_tbill_daily.csv", index=False)
    f_daily.to_csv(RAW / "binance_perp_funding_daily.csv", index=False)
    print(f"  Saved {len(irx_df)} ^IRX days and {len(f_daily)} funding days.")


if __name__ == "__main__":
    main()
