import numpy as np
import pandas as pd
import yfinance as yf

# --- Model Configuration (Calibrated to MarketEdge SRO) ---
LOOKBACK_PERIOD = "2y"       # Fetch 2y so rolling windows + EMA warm up cleanly
Z_WINDOW = 63                # ~1 quarter rolling baseline for raw Z-scores
EMA_SPAN = 10                # 10-day EMA to match MarketEdge's ~2-week memory
WEIGHT_PRICE = 0.20          # Cap-weighted SPX extension
WEIGHT_RSP = 0.40            # Equal-weight S&P 500 (RSP) extension
WEIGHT_BREADTH = 0.40        # 11-Sector breadth momentum
SCALE_SIGMA = 1.30           # Maps ±1.30σ -> ±4.0% bands
BAND_THRESHOLD = 4.0         # ±4.0% Overbought / Oversold thresholds
OUTPUT_CSV = "sro_proxy_history.csv"

SECTORS = [
    "XLK", "XLF", "XLV", "XLY", "XLC",
    "XLI", "XLP", "XLE", "XLU", "XLRE", "XLB"
]


def rolling_zscore(series: pd.Series, window: int = Z_WINDOW) -> pd.Series:
    mean = series.rolling(window=window, min_periods=20).mean()
    std = series.rolling(window=window, min_periods=20).std()
    return (series - mean) / std.replace(0, np.nan)


def smooth_and_standardize(series: pd.Series, span: int = EMA_SPAN) -> pd.Series:
    """Apply 10-day EMA and re-standardize to unit variance."""
    ema = series.ewm(span=span, adjust=False).mean()
    return ema / ema.std()


def classify_regime(val: float) -> str:
    if val >= BAND_THRESHOLD:
        return f"OVERBOUGHT (>= +{BAND_THRESHOLD:.0f}%)"
    if val <= -BAND_THRESHOLD:
        return f"OVERSOLD (<= -{BAND_THRESHOLD:.0f}%)"
    return "NEUTRAL"


def main():
    tickers = ["^GSPC", "RSP"] + SECTORS
    raw = yf.download(tickers, period=LOOKBACK_PERIOD, auto_adjust=True, progress=False)

    # Handle both MultiIndex (standard yfinance) and flat columns
    close = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw
    close = close.dropna(how="all").ffill()

    spx = close["^GSPC"]
    rsp = close["RSP"]
    sector_closes = close[SECTORS]

    # 1. Raw short-term extension features (5-day % distance from 10-day MA)
    spx_ext = (spx / spx.rolling(10).mean() - 1.0) * 100.0
    rsp_ext = (rsp / rsp.rolling(10).mean() - 1.0) * 100.0

    # 2. 11-Sector breadth: % of sectors above their 10-day MA + avg 5-day return
    pct_above_ma = (sector_closes > sector_closes.rolling(10).mean()).mean(axis=1)
    avg_sec_ret = sector_closes.pct_change(5).mean(axis=1)
    breadth_raw = pct_above_ma + (avg_sec_ret * 10.0)

    # 3. Convert to rolling Z-scores, drop warmup NaNs
    df = pd.DataFrame({
        "SPX": spx,
        "Price_Z_raw": rolling_zscore(spx_ext),
        "RSP_Z_raw": rolling_zscore(rsp_ext),
        "Breadth_Z_raw": rolling_zscore(breadth_raw),
    }).dropna()

    # 4. Apply 10-day EMA smoothing and re-standardize each component
    df["Price_Z"] = smooth_and_standardize(df["Price_Z_raw"], span=EMA_SPAN)
    df["RSP_Z"] = smooth_and_standardize(df["RSP_Z_raw"], span=EMA_SPAN)
    df["Breadth_Z"] = smooth_and_standardize(df["Breadth_Z_raw"], span=EMA_SPAN)

    # 5. Weighted composite scaled to ±4.0% at ±SCALE_SIGMA
    composite = (
        WEIGHT_PRICE * df["Price_Z"]
        + WEIGHT_RSP * df["RSP_Z"]
        + WEIGHT_BREADTH * df["Breadth_Z"]
    )
    df["Oscillator"] = composite * (BAND_THRESHOLD / SCALE_SIGMA)
    df["Regime"] = df["Oscillator"].apply(classify_regime)

    # 6. Format and export
    out = df[["SPX", "Price_Z", "RSP_Z", "Breadth_Z", "Oscillator", "Regime"]].copy()
    out.index = pd.to_datetime(out.index).strftime("%Y-%m-%d")
    out.index.name = "Date"

    for col in ["SPX", "Price_Z", "RSP_Z", "Breadth_Z", "Oscillator"]:
        out[col] = out[col].round(2)

    out.to_csv(OUTPUT_CSV)
    latest = out.iloc[-1]
    print(f"Saved {len(out)} rows to {OUTPUT_CSV}")
    print(f"Latest ({out.index[-1]}): SPX={latest['SPX']} | Osc={latest['Oscillator']:+.2f}% | {latest['Regime']}")


if __name__ == "__main__":
    main()
