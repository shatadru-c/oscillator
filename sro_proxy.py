import json
import os
import urllib.request
import numpy as np
import pandas as pd
import yfinance as yf

SECTORS = ["XLK", "XLF", "XLV", "XLY", "XLP", "XLE", "XLI", "XLB", "XLU", "XLRE", "XLC"]
TICKERS = ["^GSPC", "RSP"] + SECTORS

OVERBOUGHT = 4.0
OVERSOLD = -4.0
LOOKBACK_DAYS = 400      # Calendar days (~275 trading days for clean 252d rolling z-score)
Z_WINDOW = 252
SCALE_SIGMA = 1.65       # Maps +/-1.65 sigma (~5th/95th pct) to +/-4.0%


def zscore(s: pd.Series, window: int = Z_WINDOW) -> pd.Series:
    mean = s.rolling(window, min_periods=60).mean()
    std = s.rolling(window, min_periods=60).std().replace(0, np.nan)
    return (s - mean) / std


def compute_oscillator() -> pd.DataFrame:
    raw = yf.download(TICKERS, period=f"{LOOKBACK_DAYS}d", auto_adjust=True, progress=False)
    close = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw
    close = close.dropna(how="all").ffill()

    spx = close["^GSPC"]
    rsp = close["RSP"]
    sec = close[SECTORS]

    # 1. Cap-weighted S&P 500 short-term extension & momentum
    spx_ext5 = (spx / spx.ewm(span=5, adjust=False).mean() - 1.0) * 100
    spx_ext10 = (spx / spx.ewm(span=10, adjust=False).mean() - 1.0) * 100
    spx_roc5 = spx.pct_change(5) * 100
    price_comp = 0.45 * zscore(spx_ext5) + 0.35 * zscore(spx_ext10) + 0.20 * zscore(spx_roc5)

    # 2. Equal-weight S&P 500 extension (broad participation)
    rsp_ext5 = (rsp / rsp.ewm(span=5, adjust=False).mean() - 1.0) * 100
    rsp_ext10 = (rsp / rsp.ewm(span=10, adjust=False).mean() - 1.0) * 100
    rsp_comp = 0.55 * zscore(rsp_ext5) + 0.45 * zscore(rsp_ext10)

    # 3. 11-Sector breadth thrust + mean sector extension
    sec_ret1 = sec.pct_change()
    sec_net_adv = ((sec_ret1 > 0).sum(axis=1) - (sec_ret1 < 0).sum(axis=1)) / len(SECTORS)
    sec_thrust = sec_net_adv.ewm(span=5, adjust=False).mean()
    sec_mean_ext10 = ((sec / sec.ewm(span=10, adjust=False).mean() - 1.0) * 100).mean(axis=1)
    breadth_comp = 0.50 * zscore(sec_thrust) + 0.50 * zscore(sec_mean_ext10)

    # Composite blend -> scaled to +/-4.0% thresholds
    composite_z = 0.40 * price_comp + 0.35 * rsp_comp + 0.25 * breadth_comp
    oscillator = composite_z * (OVERBOUGHT / SCALE_SIGMA)

    out = pd.DataFrame({
        "SPX": spx.round(2),
        "Price_Z": price_comp.round(2),
        "RSP_Z": rsp_comp.round(2),
        "Breadth_Z": breadth_comp.round(2),
        "Oscillator": oscillator.round(2),
    }).dropna()

    out.index = pd.to_datetime(out.index).tz_localize(None)
    out.index.name = "Date"

    out["Regime"] = np.where(
        out["Oscillator"] >= OVERBOUGHT, "OVERBOUGHT (>= +4%)",
        np.where(out["Oscillator"] <= OVERSOLD, "OVERSOLD (<= -4%)", "NEUTRAL")
    )
    return out


def send_webhook_alert(latest_date: str, row: pd.Series) -> None:
    webhook_url = os.getenv("ALERT_WEBHOOK_URL")
    if not webhook_url:
        return

    msg = (
        f"**S&P Short Range Proxy ({latest_date})**\n"
        f"Reading: **{row['Oscillator']:+.2f}%** | Regime: **{row['Regime']}**\n"
        f"SPX: {row['SPX']:.2f} | Components (z): Price {row['Price_Z']:+.2f}, "
        f"RSP {row['RSP_Z']:+.2f}, Breadth {row['Breadth_Z']:+.2f}"
    )
    payload = json.dumps({"content": msg, "text": msg}).encode("utf-8")
    req = urllib.request.Request(
        webhook_url, data=payload, headers={"Content-Type": "application/json"}
    )
    urllib.request.urlopen(req, timeout=10)


def main() -> None:
    df = compute_oscillator()
    df.to_csv("sro_proxy_history.csv", date_format="%Y-%m-%d")

    latest_date = df.index[-1].strftime("%Y-%m-%d")
    latest = df.iloc[-1]

    print(f"=== S&P Short Range Proxy ({latest_date}) ===")
    print(f"Oscillator: {latest['Oscillator']:+.2f}%  [{latest['Regime']}]")
    print(f"SPX Close:  {latest['SPX']:.2f}")
    print("\nLast 10 Trading Days:")
    print(df.tail(10).to_string())

    # Notify on extremes (or set ALERT_ALWAYS=1 for daily pings)
    if os.getenv("ALERT_ALWAYS") == "1" or latest["Regime"] != "NEUTRAL":
        send_webhook_alert(latest_date, latest)


if __name__ == "__main__":
    main()
