"""
STOCK OUTLOOK  (educational tool, NOT financial advice, places NO trades)

Scores stocks in three groups:
  SHORT/MEDIUM TERM (days to 12 months): earnings surprise, analyst estimate
      revisions, 12-1 month momentum, trend, RSI, insider cluster buying, short interest
  LONG TERM (1 to 5+ years): free cash flow yield and conversion, valuation
      (EV/EBITDA, forward P/E), gross margin, debt load, share buybacks, ROIC (optional)
  MACRO BACKDROP (shown, not scored): interest-rate and credit trends

Also shows a statistical price RANGE (not a price target) and can backtest a
simple trend rule.

Optional free upgrades (environment variables, see README):
    FRED_API_KEY      real credit spreads + yield curve from the St. Louis Fed
    EDGAR_USER_AGENT  "Your Name you@email.com" -> adds ROIC from SEC filings

One-time setup:   pip install -r requirements.txt
Run it:
    python stock_outlook.py rank
    python stock_outlook.py outlook AAPL
    python stock_outlook.py backtest AAPL
    python stock_outlook.py demo          (made-up data, no internet needed)
"""
import os
import sys
from functools import lru_cache

import numpy as np
import pandas as pd

# ------------------------- SETTINGS (safe to edit) -------------------------
WATCHLIST = ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "JPM", "JNJ", "XOM", "COST"]
HORIZON_DAYS = 21     # price range looks this many trading days ahead (about 1 month)
COST_BPS = 2.0        # assumed cost per switch in the backtest (0.02%)
# ---------------------------------------------------------------------------

SHORT, LONG = "Short/medium term", "Long term"
GROUPS = (SHORT, LONG)


# ------------------------------ DATA HELPERS -------------------------------
def get_history(ticker, years=5):
    import yfinance as yf
    df = yf.download(ticker, period=f"{years}y", interval="1d", progress=False, auto_adjust=True)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df.dropna()


def _try(fn):
    """Free data is patchy. Anything that fails is just skipped, never a crash."""
    try:
        v = fn()
        return None if v is None or pd.isna(v) else float(v)
    except Exception:
        return None


def get_data(ticker):
    """Fundamentals, estimates, insider and short-interest data (None = unavailable)."""
    import yfinance as yf
    t = yf.Ticker(ticker)
    info = _try(lambda: None) or {}
    try:
        info = t.info
    except Exception:
        pass

    def g(k):
        v = info.get(k)
        return v if isinstance(v, (int, float)) else None

    mc, fcf, ni, ebitda = g("marketCap"), g("freeCashflow"), g("netIncomeToCommon"), g("ebitda")
    debt, cash, gm, sp, fpe = g("totalDebt"), g("totalCash"), g("grossMargins"), g("shortPercentOfFloat"), g("forwardPE")

    def surprise():
        e = t.earnings_dates.dropna(subset=["Reported EPS"])
        return e["Surprise(%)"].iloc[0]

    def revision():
        r = t.eps_trend.loc["0y"]
        return (r["current"] - r["90daysAgo"]) / abs(r["90daysAgo"]) * 100

    def insiders():
        df = t.insider_transactions
        recent = df[pd.to_datetime(df["Start Date"]) >= pd.Timestamp.today() - pd.Timedelta(days=90)]
        return recent[recent["Text"].str.contains("purchase", case=False, na=False)]["Insider"].nunique()

    def shares():
        s = t.get_shares_full(start=(pd.Timestamp.today() - pd.Timedelta(days=380)).strftime("%Y-%m-%d")).dropna()
        return (s.iloc[-1] / s.iloc[0] - 1) * 100

    return {
        "surprise": _try(surprise), "revision": _try(revision), "insiders": _try(insiders),
        "short_pct": sp * 100 if sp is not None else None, "days_to_cover": g("shortRatio"),
        "fcf_yield": fcf / mc * 100 if fcf is not None and mc else None,
        "fcf_conv": fcf / ni if fcf is not None and ni and ni > 0 else None,
        "ev_ebitda": g("enterpriseToEbitda"),
        "fwd_pe": fpe if fpe and fpe > 0 else None,
        "gross_margin": gm * 100 if gm is not None else None,
        "net_debt_ebitda": (debt - cash) / ebitda if None not in (debt, cash) and ebitda and ebitda > 0 else None,
        "share_chg": _try(shares),
        "roic": _try(lambda: _edgar_roic(ticker)),
    }


@lru_cache(maxsize=1)
def _edgar_cik_map(user_agent):
    import requests
    data = requests.get("https://www.sec.gov/files/company_tickers.json",
                        headers={"User-Agent": user_agent}, timeout=20).json()
    return {v["ticker"]: int(v["cik_str"]) for v in data.values()}


def _edgar_roic(ticker):
    """Approximate ROIC from the latest annual SEC filing (free, needs EDGAR_USER_AGENT):
    operating income x (1 - tax rate) / (equity + debt - cash)."""
    ua = os.environ.get("EDGAR_USER_AGENT", "")
    if "@" not in ua:
        return None
    import time
    import requests
    cik = _edgar_cik_map(ua)[ticker.upper()]
    time.sleep(0.2)  # stay well under the SEC's 10 requests/second limit
    facts = requests.get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json",
                         headers={"User-Agent": ua}, timeout=30).json()["facts"]["us-gaap"]

    def latest(*tags):
        for tag in tags:
            rows = [r for r in facts.get(tag, {}).get("units", {}).get("USD", [])
                    if r.get("form") == "10-K" and r.get("fp") == "FY"]
            if rows:
                return max(rows, key=lambda r: r["end"])["val"]
        return None

    op, equity = latest("OperatingIncomeLoss"), latest("StockholdersEquity")
    cash = latest("CashAndCashEquivalentsAtCarryingValue") or 0
    debt = latest("LongTermDebt", "LongTermDebtNoncurrent") or 0
    tax = latest("IncomeTaxExpenseBenefit")
    pretax = latest("IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
                    "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments")
    rate = min(max(tax / pretax, 0), 0.4) if tax is not None and pretax else 0.21
    if op is None or equity is None or equity + debt - cash <= 0:
        return None
    return op * (1 - rate) / (equity + debt - cash) * 100


def _fred_series(series_id, key, days=130):
    import requests
    r = requests.get("https://api.stlouisfed.org/fred/series/observations", timeout=20,
                     params={"series_id": series_id, "api_key": key, "file_type": "json",
                             "observation_start": (pd.Timestamp.today() - pd.Timedelta(days=days)).strftime("%Y-%m-%d")})
    r.raise_for_status()
    rows = {pd.Timestamp(o["date"]): float(o["value"]) for o in r.json()["observations"] if o["value"] not in (".", "")}
    return pd.Series(rows).sort_index()


def _change(s, days=91):
    """Latest value minus the value about `days` days earlier."""
    return s.iloc[-1] - s[s.index <= s.index[-1] - pd.Timedelta(days=days)].iloc[-1]


def get_macro():
    """Market-wide backdrop. Uses FRED (real credit spreads, free key) if FRED_API_KEY is set,
    otherwise falls back to Yahoo bond ETFs as a rough proxy."""
    key = os.environ.get("FRED_API_KEY")
    if key:
        try:
            y, hy, curve = (_fred_series(sid, key) for sid in ("DGS10", "BAMLH0A0HYM2", "T10Y2Y"))
            return {"yield_chg": _change(y), "hy_spread": hy.iloc[-1],
                    "hy_spread_chg": _change(hy), "curve": curve.iloc[-1]}
        except Exception:
            pass
    try:
        import yfinance as yf

        def close(sym):
            return yf.download(sym, period="6mo", interval="1d", progress=False, auto_adjust=True)["Close"].squeeze()

        y = close("^TNX")
        ratio = (close("HYG") / close("LQD")).dropna()
        return {"yield_chg": y.iloc[-1] - y.iloc[-64], "credit_chg": (ratio.iloc[-1] / ratio.iloc[-64] - 1) * 100}
    except Exception:
        return None


def print_macro(m):
    if not m:
        print("\nMarket backdrop: unavailable")
        return
    y = m["yield_chg"]
    print("\nMarket backdrop (same for every stock, not scored):")
    print(f"  10-yr Treasury yield {y:+.2f} pts in ~3 months: "
          f"{'headwind' if y > 0.25 else 'tailwind' if y < -0.25 else 'neutral'} for valuations")
    if "hy_spread" in m:
        c = m["hy_spread_chg"]
        print(f"  High-yield credit spread {m['hy_spread']:.2f}% ({c:+.2f} pts in ~3 months): "
              f"{'widening (risk-off)' if c > 0.3 else 'tightening (risk-on)' if c < -0.3 else 'stable'}")
        print(f"  10-yr minus 2-yr Treasury curve {m['curve']:+.2f} pts{' (inverted)' if m['curve'] < 0 else ''}")
    else:
        c = m["credit_chg"]
        print(f"  High-yield vs investment-grade bond ratio {c:+.1f}%: "
              f"{'credit tightening (risk-on)' if c > 1 else 'credit widening (risk-off)' if c < -1 else 'credit stable'}"
              " (rough proxy; add a free FRED key for real spreads)")


def fake_history(days=1260, seed=3):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=days)
    return pd.DataFrame({"Close": 100 * np.cumprod(1 + rng.normal(0.0004, 0.015, days))}, index=idx)


FAKE_DATA = {"surprise": 6.5, "revision": 3.2, "insiders": 1, "short_pct": 2.1, "days_to_cover": 1.8,
             "fcf_yield": 4.2, "fcf_conv": 0.95, "ev_ebitda": 17.0, "fwd_pe": 22.0,
             "gross_margin": 58.0, "net_debt_ebitda": 0.6, "share_chg": -2.1, "roic": 14.0}
FAKE_MACRO = {"yield_chg": 0.40, "hy_spread": 3.2, "hy_spread_chg": 0.15, "curve": 0.35}


# ------------------------------- INDICATORS --------------------------------
def add_indicators(df):
    d = df.copy()
    c = d["Close"]
    d["SMA50"], d["SMA200"] = c.rolling(50).mean(), c.rolling(200).mean()
    delta = c.diff()
    gain, loss = delta.clip(lower=0).rolling(14).mean(), (-delta.clip(upper=0)).rolling(14).mean()
    d["RSI"] = 100 - 100 / (1 + gain / loss)
    d["MOM12_1"] = c.shift(21) / c.shift(252) - 1      # 12-month change, skipping the latest month
    d["VOL"] = np.log(c / c.shift(1)).rolling(60).std() * np.sqrt(252)
    return d


# --------------------------------- SCORING ---------------------------------
class Score:
    """Each rule gives +1, -1 or 0. Rules with missing data are skipped, not counted."""

    def __init__(self):
        self.pts = {g: 0 for g in GROUPS}
        self.n = {g: 0 for g in GROUPS}
        self.why = {g: [] for g in GROUPS}

    def rule(self, group, value, good, bad, text):
        if value is None or pd.isna(value):
            return
        self.n[group] += 1
        p = 1 if good(value) else -1 if bad(value) else 0
        self.pts[group] += p
        if p:
            self.why[group].append(f"{p:+d}  " + text.format(v=value))

    def pct(self, g):
        return self.pts[g] / self.n[g] if self.n[g] else 0.0

    def label(self, g):
        if not self.n[g]:
            return "No data"
        p = self.pct(g)
        return ("Strong" if p >= .6 else "Leaning positive" if p >= .25 else
                "Neutral" if p > -.25 else "Leaning negative" if p > -.6 else "Weak")


NEVER = lambda v: False


def score_stock(row, d):
    s = Score()
    # --- Short/medium term: how fast news gets priced in, and positioning ---
    s.rule(SHORT, d.get("surprise"), lambda v: v > 5, lambda v: v < -5,
           "Last earnings EPS surprise {v:+.1f}% (prices tend to keep drifting that way)")
    s.rule(SHORT, d.get("revision"), lambda v: v > 2, lambda v: v < -2,
           "Analysts' current-year EPS estimate {v:+.1f}% over 90 days")
    s.rule(SHORT, row["MOM12_1"] * 100, lambda v: v > 0, lambda v: v <= 0,
           "12-month price change, skipping latest month: {v:+.1f}%")
    s.rule(SHORT, (row["Close"] / row["SMA200"] - 1) * 100, lambda v: v > 0, lambda v: v <= 0,
           "Price {v:+.1f}% vs 200-day average")
    s.rule(SHORT, (row["SMA50"] / row["SMA200"] - 1) * 100, lambda v: v > 0, lambda v: v <= 0,
           "50-day average {v:+.1f}% vs 200-day average")
    s.rule(SHORT, row["RSI"], lambda v: v < 30, lambda v: v > 70,
           "RSI {v:.0f} (under 30 = oversold, over 70 = overbought)")
    s.rule(SHORT, d.get("insiders"), lambda v: v >= 3, NEVER,
           "{v:.0f} different insiders bought with their own cash in 90 days")
    s.rule(SHORT, d.get("short_pct"), NEVER, lambda v: v > 15,
           "Short interest {v:.1f}% of float: heavy skepticism (unless a catalyst triggers a squeeze)")
    # --- Long term: business quality and starting valuation ---
    s.rule(LONG, d.get("fcf_yield"), lambda v: v > 5, lambda v: v < 1, "Free cash flow yield {v:.1f}%")
    s.rule(LONG, d.get("fcf_conv"), lambda v: v >= 0.8, lambda v: v < 0.5,
           "Free cash flow is {v:.2f}x net income (earnings quality)")
    s.rule(LONG, d.get("ev_ebitda"), lambda v: 0 < v < 12, lambda v: v <= 0 or v > 25, "EV/EBITDA {v:.1f}")
    s.rule(LONG, d.get("fwd_pe"), lambda v: v < 15, lambda v: v > 35, "Forward P/E {v:.1f}")
    s.rule(LONG, d.get("gross_margin"), lambda v: v > 50, lambda v: v < 20, "Gross margin {v:.0f}%")
    s.rule(LONG, d.get("net_debt_ebitda"), lambda v: v < 1, lambda v: v > 3, "Net debt is {v:.1f}x EBITDA")
    s.rule(LONG, d.get("share_chg"), lambda v: v < -1, lambda v: v > 2, "Share count {v:+.1f}% over ~12 months")
    s.rule(LONG, d.get("roic"), lambda v: v > 12, lambda v: v < 6,
           "ROIC about {v:.0f}% (above ~10% usually beats the cost of capital)")
    return s


def price_range(price, vol, days=HORIZON_DAYS):
    """Range from the stock's own volatility, centered on today's price on purpose:
    no score here has been shown to reliably shift the center."""
    s = vol * np.sqrt(days / 252)
    return (price * np.exp(-s), price * np.exp(s)), (price * np.exp(-2 * s), price * np.exp(2 * s))


# --------------------------------- REPORTS ---------------------------------
def outlook(ticker, df=None, d=None, macro=None):
    df = add_indicators(df if df is not None else get_history(ticker))
    d = d if d is not None else get_data(ticker)
    row = df.iloc[-1]
    s = score_stock(row, d)
    print(f"\n{ticker}: ${row['Close']:.2f}")
    for g in GROUPS:
        print(f"\n{g}: {s.pts[g]:+d} from {s.n[g]} signals -> {s.label(g)}")
        for w in s.why[g]:
            print("  " + w)
    if d.get("short_pct") is not None or d.get("days_to_cover") is not None:
        sp, dc = d.get("short_pct"), d.get("days_to_cover")
        print(f"\nShort interest: {f'{sp:.1f}% of float' if sp is not None else 'n/a'}, "
              f"{f'{dc:.1f} days to cover' if dc is not None else 'days to cover n/a'}")
    (lo1, hi1), (lo2, hi2) = price_range(row["Close"], row["VOL"])
    print(f"\nLikely price range in {HORIZON_DAYS} trading days (from its recent volatility):")
    print(f"  About 68% of the time: ${lo1:.2f} to ${hi1:.2f}")
    print(f"  About 95% of the time: ${lo2:.2f} to ${hi2:.2f}")
    print_macro(get_macro() if macro is None else macro)
    print("\nNot scored: unusual options flow / implied volatility skew (needs paid data)."
          + ("" if d.get("roic") is not None else " ROIC needs the free SEC setting (see README)."))
    print("Scores show how favorable the setup looks. They are not price targets.")


def rank(watchlist=WATCHLIST):
    rows = []
    for t in watchlist:
        try:
            df = add_indicators(get_history(t))
            s = score_stock(df.iloc[-1], get_data(t))
            rows.append({"Ticker": t, "Price": round(df["Close"].iloc[-1], 2),
                         SHORT: f"{s.pts[SHORT]:+d}/{s.n[SHORT]} {s.label(SHORT)}",
                         LONG: f"{s.pts[LONG]:+d}/{s.n[LONG]} {s.label(LONG)}",
                         "Volatility %/yr": round(df["VOL"].iloc[-1] * 100, 1),
                         "_k": (s.pct(SHORT) + s.pct(LONG)) / 2})
        except Exception as e:
            print(f"Skipping {t}: {e}")
    out = pd.DataFrame(rows).sort_values("_k", ascending=False).drop(columns="_k")
    print("\n" + out.to_string(index=False))
    print_macro(get_macro())
    print("\nScores read as points/signals available. Run 'outlook TICKER' to see the reasons.")


# -------------------------------- BACKTEST ---------------------------------
def _stats(daily):
    equity = (1 + daily).cumprod()
    years = len(daily) / 252
    return {"Total return %": (equity.iloc[-1] - 1) * 100,
            "Per year %": (equity.iloc[-1] ** (1 / years) - 1) * 100,
            "Worst drop %": (equity / equity.cummax() - 1).min() * 100}


def backtest(df, label_=""):
    """Hold while price is above its 200-day average, otherwise cash. Signal delayed one day."""
    c = df["Close"]
    ma = c.rolling(200).mean()
    ret = c.pct_change().fillna(0)
    signal = (c > ma).astype(int).shift(1).fillna(0)
    strat = (signal * ret - signal.diff().abs().fillna(0) * COST_BPS / 10_000)[ma.notna()]
    res = pd.DataFrame({"Trend rule": _stats(strat), "Buy & hold": _stats(ret[ma.notna()])}).round(1)
    print(f"\nBACKTEST {label_}: 200-day trend rule vs buy & hold")
    print(res.to_string())
    print(f"Time invested: {signal[strat.index].mean() * 100:.0f}% of days, switches: {int(signal.diff().abs().sum())}")
    print("\nOnly price-based rules can be tested honestly. Free data lacks as-of-the-date history")
    print("for earnings, estimates, insider trades and fundamentals, so testing those would peek ahead.")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "help"
    if cmd == "rank":
        rank()
    elif cmd == "outlook" and len(sys.argv) > 2:
        outlook(sys.argv[2].upper())
    elif cmd == "backtest" and len(sys.argv) > 2:
        backtest(get_history(sys.argv[2].upper()), sys.argv[2].upper())
    elif cmd == "demo":
        h = fake_history()
        outlook("DEMO", h, FAKE_DATA, FAKE_MACRO)
        backtest(h, "(made-up data)")
    else:
        print(__doc__)
