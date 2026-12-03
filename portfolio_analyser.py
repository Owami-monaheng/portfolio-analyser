"""Portfolio analyser.

Downloads prices, compares the Current and Alternative portfolios, and writes a
self-contained HTML report to reports/index.html.

If the download fails (yfinance rate limits are common), it falls back to the
last good copy in data/prices_cache.csv and says so on the report.
"""

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import yfinance as yf

# Fixed start date (not a rolling "3y") so the two event windows below always
# sit inside the data. A rolling window would drop 22 Dec 2023 in mid-December 2026.
START = "2023-01-01"
CASH_RATE = 0.07  # PLACEHOLDER annual rand cash yield: replace with a sourced current figure
PRICE_GLITCH = 0.40  # no stock, ETF or index here moves 40% in a day; treat as bad data
FX_GLITCH = 0.05  # a USDZAR daily move bigger than this is treated as bad data

CACHE = Path("data/prices_cache.csv")
OUT = Path("reports/index.html")

TICKERS = {
    "NPN": "NPN.JO",  # Naspers, rand
    "SPX_USD": "^GSPC",  # S&P 500, dollars
    "USDZAR": "ZAR=X",  # rand per dollar
    "STX40": "STX40.JO",  # Satrix 40 ETF, rand
}

EVENTS = {
    "China gaming-rules day (22 Dec 2023)": ("2023-12-22", "2023-12-22"),
    "Feb-Apr 2025 selloff (19 Feb to 8 Apr)": ("2025-02-19", "2025-04-08"),
}

# keep these keys in the same order as the columns of `returns`
PORTFOLIOS = {
    "Current": pd.Series({"NPN": 0.50, "SPX_ZAR": 0.30, "STX40": 0.00, "CASH": 0.20}),
    "Alternative": pd.Series({"NPN": 0.15, "SPX_ZAR": 0.35, "STX40": 0.30, "CASH": 0.20}),
}


# ---------------------------------------------------------------- data
def get_close(ticker):
    s = yf.download(ticker, start=START, progress=False)["Close"].squeeze()
    if s.empty:
        raise ValueError(f"No data returned for {ticker}")
    return s


def load_prices():
    """Live download, falling back to the cached copy. Returns (prices, note)."""
    try:
        prices = pd.concat(
            {name: get_close(t) for name, t in TICKERS.items()}, axis=1, sort=True
        ).dropna()
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        prices.to_csv(CACHE)
        return prices, "Live download"
    except Exception as exc:  # noqa: BLE001 - any failure should trigger the fallback
        if not CACHE.exists():
            raise
        prices = pd.read_csv(CACHE, index_col=0, parse_dates=True)
        return prices, f"CACHED DATA - live download failed ({type(exc).__name__})"


def clean(prices):
    """Drop days where a series moves by an implausible amount."""
    r = prices.pct_change().dropna()
    bad = (r["USDZAR"].abs() > FX_GLITCH) | (
        r.drop(columns="USDZAR").abs() > PRICE_GLITCH
    ).any(axis=1)
    bad_days = r.index[bad]
    prices = prices.drop(index=bad_days)
    r = prices.pct_change().dropna()
    assert r.abs().max().max() < PRICE_GLITCH, "Unremoved data glitch"
    return prices, r, [d.date().isoformat() for d in bad_days]


# ------------------------------------------------------------ analytics
def summarise(rets):
    growth = (1 + rets).cumprod()
    years = len(rets) / 252
    return {
        "CAGR": float(growth.iloc[-1] ** (1 / years) - 1),
        "Volatility": float(rets.std() * 252 ** 0.5),
        "Max drawdown": float((growth / growth.cummax() - 1).min()),
        "Worst day": float(rets.min()),
    }


def risk_contribution(returns, weights):
    cov = returns.cov() * 252
    port_vol = (weights @ cov @ weights) ** 0.5
    return weights * (cov @ weights) / port_vol / port_vol


def event_return(rets, start, end):
    window = rets.loc[start:end]
    if window.empty:
        return float("nan")
    return float((1 + window).prod() - 1)


# --------------------------------------------------------------- report
def pct_table(df):
    fmt = lambda x: "n/a" if pd.isna(x) else f"{x:.1%}"  # noqa: E731
    return df.map(fmt).to_html(classes="t", border=0)


CSS = """
body{font-family:system-ui,Segoe UI,Arial,sans-serif;max-width:960px;margin:2rem auto;
padding:0 1rem;color:#1a1a1a;line-height:1.5}
h1{margin-bottom:.2rem}h2{margin-top:2.2rem;border-bottom:1px solid #ddd;padding-bottom:.3rem}
.sub{color:#666;margin-top:0}
.banner{background:#fff4e5;border-left:4px solid #e08a00;padding:.7rem 1rem;margin:1rem 0}
.warn{background:#fdeaea;border-left:4px solid #c0392b;padding:.7rem 1rem;margin:1rem 0}
.headline{background:#eef5ff;border-left:4px solid #2b6cb0;padding:.7rem 1rem;margin:1rem 0}
table.t{border-collapse:collapse;width:100%;margin:.5rem 0}
table.t th,table.t td{padding:.4rem .7rem;text-align:right;border-bottom:1px solid #eee}
table.t th:first-child,table.t td:first-child{text-align:left}
table.t thead th{background:#f6f6f6}
.small{font-size:.85rem;color:#666}
"""


def build_report(prices, returns, port_rets, bad_days, data_note):
    first, last = prices.index[0].date(), prices.index[-1].date()
    built = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    standalone = pd.DataFrame({c: summarise(returns[c]) for c in returns}).T
    comparison = pd.DataFrame({k: summarise(v) for k, v in port_rets.items()})
    weights = pd.DataFrame(PORTFOLIOS)
    risk = pd.DataFrame({n: risk_contribution(returns, w) for n, w in PORTFOLIOS.items()})
    events = pd.DataFrame(
        {
            name: {label: event_return(v, *dates) for label, dates in EVENTS.items()}
            for name, v in port_rets.items()
        }
    )

    fig_growth = go.Figure()
    for name, rets in port_rets.items():
        fig_growth.add_trace(go.Scatter(x=rets.index, y=100 * (1 + rets).cumprod(), name=name))
    fig_growth.update_layout(
        title="Growth of R100", yaxis_title="Rand", template="plotly_white",
        height=380, margin=dict(l=50, r=20, t=50, b=40),
    )

    fig_risk = go.Figure([go.Bar(name=n, x=risk.index, y=risk[n] * 100) for n in risk])
    fig_risk.update_layout(
        title="Share of portfolio risk (%)", barmode="group", template="plotly_white",
        height=380, margin=dict(l=50, r=20, t=50, b=40),
    )

    top = risk["Current"].idxmax()
    headline = (
        f"{top} is {weights.loc[top, 'Current']:.0%} of the Current portfolio's weight "
        f"but {risk.loc[top, 'Current']:.0%} of its risk. "
        f"In the Alternative it is {risk.loc[top, 'Alternative']:.0%}."
    )

    stale = "warn" if data_note.startswith("CACHED") else "banner"
    dropped = ", ".join(bad_days) if bad_days else "none"

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Portfolio risk report</title><style>{CSS}</style></head><body>
<h1>Portfolio risk report</h1>
<p class="sub">Data {first} to {last} &middot; built {built} &middot; {data_note}</p>
<div class="{stale}"><b>Historical backtest, not a forecast.</b> Simulated portfolios on
historical prices. The Alternative weights were chosen with hindsight. Not investment advice.</div>
<div class="headline">{headline}</div>

<h2>Portfolio comparison</h2>
{pct_table(comparison)}
{fig_growth.to_html(full_html=False, include_plotlyjs="cdn")}

<h2>Where the risk comes from</h2>
{fig_risk.to_html(full_html=False, include_plotlyjs=False)}
<p class="small">Weights</p>
{pct_table(weights)}

<h2>Stress events</h2>
{pct_table(events)}
<p class="small">Return of each portfolio over the window. The Alternative protects well against a
single-stock shock (22 Dec 2023) but only modestly in a broad global selloff (Feb-Apr 2025).</p>

<h2>Standalone holdings</h2>
{pct_table(standalone)}

<h2>Assumptions and data notes</h2>
<ul class="small">
<li>Cash yield is a placeholder of {CASH_RATE:.1%} a year, not a sourced figure.</li>
<li>S&amp;P 500 is converted to rand using USDZAR (SPX_ZAR).</li>
<li>Days where a series moved more than {PRICE_GLITCH:.0%} (FX: {FX_GLITCH:.0%}) are treated as bad
data and dropped. Dropped: {dropped}.</li>
<li>Prices from Yahoo Finance via yfinance; 252 trading days per year.</li>
</ul></body></html>"""


def main():
    prices, data_note = load_prices()
    prices, r, bad_days = clean(prices)
    print("Data:", data_note)
    print("Dropped glitch days:", bad_days)
    print("\nLargest daily move per series:")
    print(r.abs().max().round(3))

    returns = pd.DataFrame(
        {
            "NPN": r["NPN"],
            "SPX_ZAR": (1 + r["SPX_USD"]) * (1 + r["USDZAR"]) - 1,
            "STX40": r["STX40"],
            "CASH": CASH_RATE / 252,
        }
    )
    port_rets = {name: returns @ w for name, w in PORTFOLIOS.items()}

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(build_report(prices, returns, port_rets, bad_days, data_note), encoding="utf-8")
    print(f"\nReport written to {OUT.resolve()}")


if __name__ == "__main__":
    main()