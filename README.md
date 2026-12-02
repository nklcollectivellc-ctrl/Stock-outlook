# Stock Outlook

> **Educational tool only. Not financial advice. It places no trades and does not predict prices.**
> Most day traders lose money. Paper trade first, and talk to a licensed advisor before making real decisions.

Two small Python tools for learning how stock screening works:

| File | What it does |
|---|---|
| `stock_outlook.py` | Scores stocks on short/medium-term and long-term factors, shows a statistical price range, and backtests a simple trend rule |
| `daytrader.py` | Ranks stocks by how much they tend to move in a day, plans an "opening range breakout" entry/exit, and backtests it |
| `Stock_Outlook.ipynb` | Google Colab notebook with `stock_outlook.py` built in, so there is nothing to install |

## Quick start (easiest): Google Colab

1. Click the badge: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nklcollectivellc-ctrl/Stock-outlook/blob/main/Stock_Outlook.ipynb)
2. Choose **Runtime > Run all**.
3. Change the ticker in the "Look up one stock" cell and run it again.

## Run on your own computer

```bash
pip install -r requirements.txt

python stock_outlook.py rank              # score a watchlist
python stock_outlook.py outlook AAPL      # one stock, every point explained
python stock_outlook.py backtest AAPL     # 200-day trend rule vs buy and hold
python stock_outlook.py demo              # made-up data, no internet needed

python daytrader.py scan                  # biggest likely movers
python daytrader.py plan AAPL             # today's levels after 10:00 AM Eastern
python daytrader.py backtest AAPL
```

On a Mac you may need `python3` and `pip3`.

## What gets scored

**Short/medium term (days to 12 months):** earnings surprise, analyst estimate revisions, 12-1 month momentum, price vs 200-day average, 50/200-day crossover, RSI, insider cluster buying, short interest.

**Long term (1 to 5+ years):** free cash flow yield and conversion, EV/EBITDA, forward P/E, gross margin, net debt/EBITDA, share count change, ROIC (optional, see below).

**Market backdrop (shown, not scored):** 10-year yield trend, credit spreads, yield curve.

Each rule is +1, -1 or 0. Rules with missing data are skipped, and the output shows how many signals were available. Scores say how favorable a setup looks. They are **not** price targets, and the price range is centered on today's price on purpose.

## Optional free upgrades

Everything works without these. Both are free.

| Setting | What it adds | How to get it |
|---|---|---|
| `FRED_API_KEY` | Real high-yield credit spreads and the yield curve from the St. Louis Fed, instead of a bond-ETF proxy | Free account and key at fred.stlouisfed.org |
| `EDGAR_USER_AGENT` | ROIC calculated from SEC filings | No key. The SEC just requires you to identify yourself: set it to `Your Name you@email.com` |

**In Colab:** click the key icon (Secrets) on the left, add a secret with that name, turn on notebook access, then run the "Optional" cell.

**On your computer:**

```bash
export FRED_API_KEY="your-key"                         # Mac/Linux
export EDGAR_USER_AGENT="Your Name you@email.com"
```

On Windows, use `setx FRED_API_KEY "your-key"` and reopen the terminal.

**Never put keys in files you upload to GitHub.** `.gitignore` already excludes `.env` and `.csv` files.

## Data sources

- **Yahoo Finance** via the `yfinance` library: prices, fundamentals, estimates, insider and short-interest data. It is unofficial and intended for personal use, so fields can be missing or change without notice.
- **FRED** (Federal Reserve Bank of St. Louis): optional macro data. Some series are licensed from third parties for internal use, so do not republish downloaded data.
- **SEC EDGAR**: optional. Free, limited to 10 requests per second, and requires a declared User-Agent.

Other free sources worth exploring (free limits change, so check each site): Finnhub, Financial Modeling Prep, Twelve Data, Tiingo, Alpha Vantage.

## Limits to keep in mind

- Only price-based rules are backtested. Free data has no as-of-the-date history for earnings, estimates or fundamentals, so testing those would peek into the future.
- Even well-documented factors like momentum and estimate revisions are small edges that work on average across many stocks, not reliable calls on any single one.
- Short backtests are mostly luck. Test across many months and many tickers.

## License

MIT. See `LICENSE`.
