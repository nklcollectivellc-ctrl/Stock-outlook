"""
DAY-TRADING HELPER  (educational tool, NOT financial advice, places NO trades)

What it does
  1. SCAN      Ranks a watchlist by how much each stock has tended to move
               lately (average daily range + unusual volume).
  2. BACKTEST  Tests a simple "opening range breakout" entry/exit plan on
               past 5-minute data, including trading costs, so you can see
               whether the plan would have made or lost money.
  3. DEMO      Runs the backtester on made-up random data (no internet needed).

How to run (one-time setup first):
    pip install yfinance pandas numpy

    python daytrader.py scan
    python daytrader.py backtest AAPL
    python daytrader.py demo

Edit the settings just below to change the watchlist or rules.
"""
import sys
import numpy as np
import pandas as pd

# ------------------------- SETTINGS (safe to edit) -------------------------
WATCHLIST = ["SPY", "QQQ", "AAPL", "MSFT", "NVDA", "TSLA", "AMD", "AMZN", "META", "GOOGL"]
OPENING_RANGE_BARS = 6      # first 6 five-minute bars = first 30 minutes
REWARD_TO_RISK = 2.0        # profit target = 2x the amount you risk
SLIPPAGE_BPS = 2.0          # assumed cost per side, in basis points (0.02%)
RISK_PER_TRADE = 0.01       # risk 1% of the account on each trade
ACCOUNT_SIZE = 10_000       # used only for the share-count example
# ---------------------------------------------------------------------------


# ------------------------------ DATA HELPERS -------------------------------
def get_daily(ticker, days=60):
    import yfinance as yf
    df = yf.download(ticker, period=f"{days}d", interval="1d", progress=False, auto_adjust=True)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df.dropna()


def get_intraday(ticker, days=30):
    import yfinance as yf
    df = yf.download(ticker, period=f"{days}d", interval="5m", progress=False, auto_adjust=True)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.dropna()
    return df.between_time("09:30", "15:55")  # regular trading hours only


def fake_intraday(days=40, seed=1):
    """Made-up random-walk data so the demo works offline."""
    rng = np.random.default_rng(seed)
    frames, price = [], 100.0
    for d in pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=days):
        idx = pd.date_range(d + pd.Timedelta(hours=9, minutes=30), periods=78, freq="5min")
        rets = rng.normal(0, 0.0012, 78)
        close = price * np.cumprod(1 + rets)
        open_ = np.r_[price, close[:-1]]
        spread = np.abs(rng.normal(0, 0.0008, 78)) * close
        frames.append(pd.DataFrame({"Open": open_, "High": np.maximum(open_, close) + spread,
                                    "Low": np.minimum(open_, close) - spread, "Close": close}, index=idx))
        price = close[-1]
    return pd.concat(frames)


# --------------------------------- SCANNER ---------------------------------
def scan(watchlist=WATCHLIST):
    """Rank tickers by recent typical daily range, boosted by unusual volume.
    This estimates HOW MUCH a stock tends to move, not WHICH DIRECTION."""
    rows = []
    for t in watchlist:
        try:
            df = get_daily(t)
            avg_range = ((df["High"] - df["Low"]) / df["Close"]).tail(14).mean() * 100
            rel_vol = df["Volume"].iloc[-1] / df["Volume"].tail(20).mean()
            score = avg_range * min(max(rel_vol, 0.5), 3.0)
            rows.append({"Ticker": t, "Avg daily range %": round(avg_range, 2),
                         "Volume vs 20-day avg": round(rel_vol, 2), "Score": round(score, 2)})
        except Exception as e:
            print(f"Skipping {t}: {e}")
    out = pd.DataFrame(rows).sort_values("Score", ascending=False).reset_index(drop=True)
    print("\nMost likely to MOVE a lot (direction unknown):\n")
    print(out.to_string(index=False))
    print("\nNext step: backtest the top names before risking real money.")
    return out


# ----------------------- OPENING RANGE BREAKOUT PLAN -----------------------
def run_orb_day(day):
    """One day, at most one trade. Returns (R multiple, side) or None.
    Plan: wait for the first 30 min to set a high/low. If price closes above the
    high -> buy; below the low -> short. Stop at the other side of the range,
    target = REWARD_TO_RISK x risk, otherwise exit at the close."""
    n = OPENING_RANGE_BARS
    if len(day) < n + 3:
        return None
    or_high, or_low = day["High"].iloc[:n].max(), day["Low"].iloc[:n].min()
    slip = SLIPPAGE_BPS / 10_000

    for i in range(n, len(day) - 1):
        close = day["Close"].iloc[i]
        if close > or_high:
            side = "long"
        elif close < or_low:
            side = "short"
        else:
            continue

        j = i + 1  # enter at the NEXT bar's open (no peeking at the future)
        raw = day["Open"].iloc[j]
        entry = raw * (1 + slip) if side == "long" else raw * (1 - slip)
        stop = or_low if side == "long" else or_high
        risk = abs(entry - stop)
        if risk <= 0 or risk / entry > 0.05:      # skip silly/huge-risk setups
            return None
        target = entry + REWARD_TO_RISK * risk if side == "long" else entry - REWARD_TO_RISK * risk

        exit_px = day["Close"].iloc[-1]
        for k in range(j, len(day)):
            hi, lo = day["High"].iloc[k], day["Low"].iloc[k]
            if side == "long":
                if lo <= stop:   exit_px = stop;   break   # assume stop hits first (conservative)
                if hi >= target: exit_px = target; break
            else:
                if hi >= stop:   exit_px = stop;   break
                if lo <= target: exit_px = target; break
        exit_px = exit_px * (1 - slip) if side == "long" else exit_px * (1 + slip)
        pnl = (exit_px - entry) if side == "long" else (entry - exit_px)
        return pnl / risk, side, entry, stop, target
    return None


def backtest(df, label=""):
    trades = []
    for date, day in df.groupby(df.index.date):
        res = run_orb_day(day)
        if res:
            trades.append({"date": date, "side": res[1], "R": res[0]})
    if not trades:
        print("No trades found.")
        return
    t = pd.DataFrame(trades)
    equity = (1 + RISK_PER_TRADE * t["R"]).cumprod()
    drawdown = (equity / equity.cummax() - 1).min() * 100
    print(f"\nBACKTEST {label}: {len(t)} trades over {df.index.normalize().nunique()} days")
    print(f"  Win rate:            {(t['R'] > 0).mean() * 100:.0f}%")
    print(f"  Average result:      {t['R'].mean():+.2f} R per trade  (R = amount risked)")
    print(f"  Account change:      {(equity.iloc[-1] - 1) * 100:+.1f}%  (risking {RISK_PER_TRADE*100:.0f}% per trade)")
    print(f"  Worst drop:          {drawdown:.1f}%")
    print("\nA positive number here is NOT a promise. Small samples are mostly luck.")


def todays_plan(ticker):
    """Shows the levels for today once the first 30 minutes have printed."""
    df = get_intraday(ticker, days=5)
    today = df[df.index.date == df.index.date[-1]]
    n = OPENING_RANGE_BARS
    if len(today) < n:
        print("Wait until 10:00 AM Eastern, then run again.")
        return
    hi, lo = today["High"].iloc[:n].max(), today["Low"].iloc[:n].min()
    risk = hi - lo
    shares = int(ACCOUNT_SIZE * RISK_PER_TRADE / risk) if risk > 0 else 0
    print(f"\n{ticker} opening range: {lo:.2f} to {hi:.2f}")
    print(f"  BUY if a 5-min bar closes above {hi:.2f}: stop {lo:.2f}, target {hi + REWARD_TO_RISK*risk:.2f}")
    print(f"  SELL SHORT if it closes below {lo:.2f}: stop {hi:.2f}, target {lo - REWARD_TO_RISK*risk:.2f}")
    print(f"  Size: about {shares} shares on a ${ACCOUNT_SIZE:,} account risking {RISK_PER_TRADE*100:.0f}%")
    print("  If neither level breaks, no trade. Exit anything still open by 3:55 PM.")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "help"
    if cmd == "scan":
        scan()
    elif cmd == "backtest" and len(sys.argv) > 2:
        backtest(get_intraday(sys.argv[2]), sys.argv[2])
    elif cmd == "plan" and len(sys.argv) > 2:
        todays_plan(sys.argv[2])
    elif cmd == "demo":
        backtest(fake_intraday(), "(made-up random data)")
    else:
        print(__doc__)
