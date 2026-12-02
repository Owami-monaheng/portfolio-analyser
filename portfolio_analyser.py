import yfinance as yf # type: ignore
import pandas as pd # type: ignore

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)

PERIOD = "3y"
CASH_RATE = 0.07   # PLACEHOLDER annual rand cash yield: replace with a sourced current figure
PRICE_GLITCH = 0.40   # no stock, ETF or index here moves 40% in a day; treat as bad data
FX_GLITCH = 0.05   # a USDZAR daily move bigger than this is treated as bad data


def get_close(ticker):
    s = yf.download(ticker, period=PERIOD, progress=False)["Close"].squeeze()
    if s.empty:
        raise SystemExit(f"No data returned for {ticker}")
    return s


prices = pd.concat(
    {
        "NPN": get_close("NPN.JO"),      # Naspers, rand
        "SPX_USD": get_close("^GSPC"),   # S&P 500, dollars
        "USDZAR": get_close("ZAR=X"),    # rand per dollar
        "STX40": get_close("STX40.JO"),  # Satrix 40 ETF, rand
    },
    axis=1,
    sort=True,
).dropna()

r = prices.pct_change().dropna()
bad = (r["USDZAR"].abs() > FX_GLITCH) | (
    r.drop(columns="USDZAR").abs() > PRICE_GLITCH
).any(axis=1)
bad_days = r.index[bad]
print("Dropped glitch days:", [d.date() for d in bad_days])
prices = prices.drop(index=bad_days)
r = prices.pct_change().dropna()
assert r.abs().max().max() < PRICE_GLITCH, "Unremoved data glitch"
print("\nLargest daily move per series (look for anything implausible):")
print(r.abs().max().round(3))

returns = pd.DataFrame(
    {
        "NPN": r["NPN"],
        "SPX_ZAR": (1 + r["SPX_USD"]) * (1 + r["USDZAR"]) - 1,
        "STX40": r["STX40"],
        "CASH": CASH_RATE / 252,
    }
)


def summarise(rets):
    growth = (1 + rets).cumprod()
    years = len(rets) / 252
    return {
        "CAGR": growth.iloc[-1] ** (1 / years) - 1,
        "Volatility": rets.std() * 252 ** 0.5,
        "Max drawdown": (growth / growth.cummax() - 1).min(),
        "Worst day": rets.min(),
    }


def risk_contribution(returns, weights):
    cov = returns.cov() * 252
    port_vol = (weights @ cov @ weights) ** 0.5
    return weights * (cov @ weights) / port_vol / port_vol


# keep these keys in the same order as the columns of `returns`
portfolios = {
    "Current": pd.Series({"NPN": 0.50, "SPX_ZAR": 0.30, "STX40": 0.00, "CASH": 0.20}),
    "Alternative": pd.Series({"NPN": 0.15, "SPX_ZAR": 0.35, "STX40": 0.30, "CASH": 0.20}),
}
port_rets = {name: returns @ w for name, w in portfolios.items()}

print("\nStandalone holdings:")
print(pd.DataFrame({c: summarise(returns[c]) for c in returns}).T.round(3))

print("\nPortfolio comparison:")
print(pd.DataFrame({k: summarise(v) for k, v in port_rets.items()}).round(3))

for name, w in portfolios.items():
    print(f"\nShare of risk, {name}:")
    print(risk_contribution(returns, w).round(3))

print("\nChina gaming-rules day (22 Dec 2023):")
print({k: round(v.loc["2023-12-22"], 3) for k, v in port_rets.items()})

print("\nFeb-Apr 2025 selloff (19 Feb to 8 Apr):")
print({k: round((1 + v.loc["2025-02-19":"2025-04-08"]).prod() - 1, 3) for k, v in port_rets.items()})