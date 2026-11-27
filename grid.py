"""
Robustness grid: runs many TP / ATR-stop combos on the same data and prints one compact table.
If most cells are positive in both halves -> edge is probably real. If only one cell shines -> luck.
"""
import os, json, argparse, itertools
import pandas as pd
from backtest import fetch, synthetic, add_indicators, run, split_stats, telegram


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", default="BTCUSDT,ETHUSDT,SOLUSDT,BNBUSDT")
    ap.add_argument("--interval", default="1h")
    ap.add_argument("--years", type=float, default=3)
    ap.add_argument("--risk", type=float, default=0.25)
    ap.add_argument("--lev", type=float, default=10)
    ap.add_argument("--tps", default="2,3,4")
    ap.add_argument("--atrs", default="1.5,2,3")
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()

    syms = a.symbols.split(",")
    tps = [float(x) for x in a.tps.split(",")]
    atrs = [float(x) for x in a.atrs.split(",")]

    data = {}
    for s in syms:
        df = synthetic() if a.synthetic else fetch(s, a.interval, a.years)
        data[s] = add_indicators(df)

    rows = []
    for tp, atr in itertools.product(tps, atrs):
        tot, avgRs, rets, dds, good = 0, [], [], [], 0
        for s in syms:
            tr, cap = run(data[s], a.risk, a.lev, tp, atr)
            full, h1, h2 = split_stats(tr, data[s], cap)
            if full["trades"] == 0:
                continue
            tot += full["trades"]
            avgRs.append(full["avgR"]); rets.append(full["ret"]); dds.append(full["maxdd"])
            if h1.get("avgR", 0) > 0 and h2.get("avgR", 0) > 0:
                good += 1
        n = max(len(avgRs), 1)
        rows.append(dict(tp=tp, atr=atr, trades=tot, avgR=round(sum(avgRs) / n, 3),
                         ret=round(sum(rets) / n, 1), worst_dd=min(dds) if dds else 0,
                         good=f"{good}/{len(syms)}"))

    lines = [f"جدول پایداری | {a.interval} | {a.years} سال | ریسک {a.risk}% | لوریج {a.lev}x", "",
             "TP | ATR | معامله | میانگین R | بازده میانگین | بدترین افت | ارز مثبت در هر دو نیمه"]
    for r in rows:
        lines.append(f"{r['tp']}R | {r['atr']} | {r['trades']} | {r['avgR']} | {r['ret']}% | {r['worst_dd']}% | {r['good']}")
    pos = sum(1 for r in rows if r["avgR"] > 0)
    lines += ["", f"{pos} از {len(rows)} ترکیب میانگین R مثبت دارن."]
    text = "\n".join(lines)
    print(text)
    os.makedirs("out", exist_ok=True)
    json.dump(rows, open("out/grid.json", "w"), indent=2, ensure_ascii=False)
    telegram(text)


if __name__ == "__main__":
    main()
