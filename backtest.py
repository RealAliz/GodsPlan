"""
Crypto backtest (rule-based trend + breakout + momentum).
Data: Binance public klines. Run on GitHub Actions.

Risk formula (yours):  stop% x leverage x position_size = risk% x capital
  position_size = margin put in. Notional = margin x leverage = risk% x capital / stop%
"""
import os, sys, time, json, argparse
import numpy as np
import pandas as pd
import requests

BASES = ["https://data-api.binance.vision", "https://api.binance.com"]
COLS = ["t", "open", "high", "low", "close", "volume", "ct", "qav", "n", "tbb", "tbq", "x"]
FEE = 0.0004   # 0.04% taker per side
SLIP = 0.0002  # 0.02% slippage per side


# ---------- data ----------
def fetch(symbol, interval, years):
    end = int(time.time() * 1000)
    cur = end - int(years * 365 * 24 * 3600 * 1000)
    rows = []
    while cur < end:
        data = None
        for b in BASES:
            try:
                r = requests.get(f"{b}/api/v3/klines", timeout=30,
                                 params=dict(symbol=symbol, interval=interval, startTime=cur, limit=1000))
                if r.status_code == 200:
                    data = r.json()
                    break
            except requests.RequestException:
                pass
        if data is None:
            raise RuntimeError(f"fetch failed for {symbol}")
        if not data:
            break
        rows += data
        cur = data[-1][0] + 1
        if len(data) < 1000:
            break
        time.sleep(0.2)
    df = pd.DataFrame(rows, columns=COLS)
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = df[c].astype(float)
    df["time"] = pd.to_datetime(df["t"], unit="ms")
    return df[["time", "open", "high", "low", "close", "volume"]].reset_index(drop=True)


def synthetic(n=6000, seed=1):
    rng = np.random.default_rng(seed)
    drift = np.repeat(rng.normal(0, 0.0008, n // 200 + 1), 200)[:n]
    ret = drift + rng.normal(0, 0.01, n)
    close = 100 * np.exp(np.cumsum(ret))
    open_ = np.r_[close[0], close[:-1]]
    high = np.maximum(open_, close) * (1 + rng.uniform(0, 0.005, n))
    low = np.minimum(open_, close) * (1 - rng.uniform(0, 0.005, n))
    vol = rng.uniform(50, 150, n)
    t = pd.date_range("2023-01-01", periods=n, freq="4h")
    return pd.DataFrame(dict(time=t, open=open_, high=high, low=low, close=close, volume=vol))


# ---------- indicators ----------
def add_indicators(df, donch=20):
    c = df["close"]
    df["ema20"] = c.ewm(span=20, adjust=False).mean()
    df["ema50"] = c.ewm(span=50, adjust=False).mean()
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    df["rsi"] = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    tr = pd.concat([df["high"] - df["low"],
                    (df["high"] - c.shift()).abs(),
                    (df["low"] - c.shift()).abs()], axis=1).max(axis=1)
    df["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    df["hh"] = df["high"].shift(1).rolling(donch).max()   # prior N-bar high
    df["ll"] = df["low"].shift(1).rolling(donch).min()
    df["vma"] = df["volume"].rolling(20).mean()
    long_ = (c > df["ema50"]) & (df["ema20"] > df["ema50"]) & (c > df["hh"]) & (df["rsi"] > 55) & (df["volume"] > 1.2 * df["vma"])
    short_ = (c < df["ema50"]) & (df["ema20"] < df["ema50"]) & (c < df["ll"]) & (df["rsi"] < 45) & (df["volume"] > 1.2 * df["vma"])
    df["sig"] = np.where(long_, 1, np.where(short_, -1, 0))
    return df


# ---------- backtest ----------
def run(df, risk_pct, lev, rr, atr_mult, capital=1000.0):
    o, h, l = df["open"].values, df["high"].values, df["low"].values
    sig, atr, times = df["sig"].values, df["atr"].values, df["time"].values
    eq = capital
    pos = None
    trades = []
    for i in range(1, len(df)):
        if pos is None and sig[i - 1] != 0 and not np.isnan(atr[i - 1]):
            side = int(sig[i - 1])
            entry = o[i] * (1 + SLIP * side)
            dist = atr_mult * atr[i - 1]
            stop_pct = dist / entry
            if stop_pct * lev > 0.8:      # would be near liquidation -> skip
                continue
            notional = risk_pct / 100 * eq / stop_pct
            notional = min(notional, eq * lev)   # margin cannot exceed capital
            pos = dict(side=side, entry=entry, stop=entry - side * dist, tp=entry + side * rr * dist,
                       notional=notional, risk_amt=risk_pct / 100 * eq, t=times[i])
        if pos is not None:
            s = pos["side"]
            hit_stop = (l[i] <= pos["stop"]) if s == 1 else (h[i] >= pos["stop"])
            hit_tp = (h[i] >= pos["tp"]) if s == 1 else (l[i] <= pos["tp"])
            exit_px = None
            if hit_stop:                       # stop first if both in same bar (conservative)
                exit_px = pos["stop"]
                if (s == 1 and o[i] < pos["stop"]) or (s == -1 and o[i] > pos["stop"]):
                    exit_px = o[i]             # gap through the stop
                exit_px *= (1 - SLIP * s)
            elif hit_tp:
                exit_px = pos["tp"]
            if exit_px is not None:
                gross = pos["notional"] * (exit_px / pos["entry"] - 1) * s
                fees = pos["notional"] * FEE * 2
                pnl = gross - fees
                eq += pnl
                trades.append(dict(entry_time=str(pos["t"]), side="long" if s == 1 else "short",
                                   pnl=pnl, R=pnl / pos["risk_amt"], equity=eq))
                pos = None
                if eq <= 0:
                    break
    return pd.DataFrame(trades), capital


def stats(tr, capital):
    if tr.empty:
        return dict(trades=0)
    wins, losses = tr[tr.pnl > 0].pnl.sum(), -tr[tr.pnl <= 0].pnl.sum()
    eqc = np.r_[capital, tr["equity"].values]
    dd = (eqc / np.maximum.accumulate(eqc) - 1).min() * 100
    return dict(trades=len(tr), winrate=round((tr.pnl > 0).mean() * 100, 1),
                pf=round(wins / losses, 2) if losses > 0 else 99.0,
                avgR=round(tr.R.mean(), 2), ret=round((eqc[-1] / capital - 1) * 100, 1),
                maxdd=round(dd, 1))


def split_stats(tr, df, capital):
    """first half vs second half of the period (second half = out-of-sample feel)"""
    if tr.empty:
        return stats(tr, capital), stats(tr, capital), stats(tr, capital)
    mid = df["time"].iloc[len(df) // 2]
    t = pd.to_datetime(tr["entry_time"])
    a, b = tr[t < mid].copy(), tr[t >= mid].copy()
    def rebase(x):
        if x.empty: return x
        x = x.copy(); x["equity"] = capital + x["pnl"].cumsum(); return x
    return stats(tr, capital), stats(rebase(a), capital), stats(rebase(b), capital)


# ---------- reporting ----------
def telegram(text):
    tok, chat = os.getenv("TELEGRAM_BOT_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
    if not tok or not chat:
        print("(telegram secrets not set, skipping)")
        return
    try:
        requests.post(f"https://api.telegram.org/bot{tok}/sendMessage",
                      data=dict(chat_id=chat, text=text), timeout=30)
    except requests.RequestException as e:
        print("telegram failed:", e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", default="BTCUSDT,ETHUSDT,SOLUSDT,BNBUSDT")
    ap.add_argument("--interval", default="4h")
    ap.add_argument("--years", type=float, default=3)
    ap.add_argument("--risk", type=float, default=1.0, help="risk %% of capital per trade")
    ap.add_argument("--lev", type=float, default=3)
    ap.add_argument("--rr", type=float, default=2.0, help="take-profit in R multiples")
    ap.add_argument("--atr", type=float, default=2.0, help="stop = atr x this")
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()

    lines = [f"بک‌تست | تایم‌فریم {a.interval} | {a.years} سال | ریسک {a.risk}% | لوریج {a.lev}x | TP={a.rr}R | SL={a.atr}ATR", ""]
    result, all_trades = {}, []
    for sym in a.symbols.split(","):
        df = synthetic() if a.synthetic else fetch(sym, a.interval, a.years)
        df = add_indicators(df)
        tr, cap = run(df, a.risk, a.lev, a.rr, a.atr)
        full, h1, h2 = split_stats(tr, df, cap)
        bh = round((df.close.iloc[-1] / df.close.iloc[0] - 1) * 100, 1)
        result[sym] = dict(full=full, first_half=h1, second_half=h2, buy_hold=bh)
        if not tr.empty:
            tr["symbol"] = sym
            all_trades.append(tr)
        lines.append(f"{sym}  (خرید و نگه‌داری: {bh}%)")
        for name, s in (("کل", full), ("نیمه اول", h1), ("نیمه دوم", h2)):
            if s["trades"] == 0:
                lines.append(f"  {name}: بدون معامله")
            else:
                lines.append(f"  {name}: {s['trades']} معامله | برد {s['winrate']}% | PF {s['pf']} | "
                             f"میانگین R {s['avgR']} | بازده {s['ret']}% | افت سرمایه {s['maxdd']}%")
        lines.append("")
    lines.append("نکته: اگر نیمه دوم با نیمه اول جور نباشه، استراتژی احتمالا فقط به گذشته فیت شده.")
    text = "\n".join(lines)
    print(text)
    os.makedirs("out", exist_ok=True)
    json.dump(result, open("out/results.json", "w"), indent=2, ensure_ascii=False)
    if all_trades:
        pd.concat(all_trades).to_csv("out/trades.csv", index=False)
    telegram(text)


if __name__ == "__main__":
    main()
