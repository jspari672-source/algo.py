import os, json, math, datetime as dt
import numpy as np
import pandas as pd
import yfinance as yf
import requests

CFG = {
    "telegram_token": "8676684186:AAFcyF0HtTs1OJ5B6IJSZKC6s4XjmvJKJP8",
    "telegram_chat_id": "8614440597",
    "equity_watchlist": [
        "RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS", "ICICIBANK.NS",
        "SBIN.NS", "ITC.NS", "LT.NS", "MARUTI.NS", "BHARTIARTL.NS"
    ],
    "crypto_watchlist": ["BTC-USD", "ETH-USD"],
    "indices": {
        "NIFTY": {"yf": "^NSEI", "step": 50, "iv": 0.14},
        "BANKNIFTY": {"yf": "^NSEBANK", "step": 100, "iv": 0.16}
    },
    "capital": 100000,
    "risk_per_trade": 0.01,
    "enable_short_intraday": True,
    "intraday_atr_sl": 1.5,
    "intraday_rr1": 1.5,
    "intraday_rr2": 2.5,
    "swing_atr_sl": 2.0,
    "swing_rr1": 2.0,
    "swing_rr2": 3.0,
    "swing_max_hold_days": 15,
    "opt_dte": 5,
    "opt_sl_pct": 0.30,
    "opt_t1_pct": 0.50,
    "opt_t2_pct": 1.00,
    "max_open_per_kind": 5,
    "state_file": "signal_state.json",
}

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))

def now_ist():
    return dt.datetime.now(IST).replace(tzinfo=None)

def market_open(n):
    return n.weekday() < 5 and dt.time(9, 15) <= n.time() <= dt.time(15, 30)

def get_data(sym, interval, period):
    df = yf.download(sym, period=period, interval=interval, progress=False, auto_adjust=True)
    if df.empty:
        return df
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns=str.lower).dropna()
    if len(df) and df.index.tz is not None:
        df.index = df.index.tz_convert("Asia/Kolkata").tz_localize(None)
    if interval == "1d":
        df.index = df.index.normalize()
    return df

def closed(df, interval, now):
    if df.empty:
        return df
    if interval == "1d":
        today = pd.Timestamp(now.date())
        return df[(df.index < today) | ((df.index == today) & (now.time() >= dt.time(15, 45)))]
    mins = int(interval[:-1])
    return df[df.index + pd.Timedelta(minutes=mins) <= pd.Timestamp(now)]

def prep(df, intraday=False):
    d, c = df.copy(), df["close"]
    for n in (9, 20, 21, 50):
        d[f"ema{n}"] = c.ewm(span=n, adjust=False).mean()
    dl = c.diff()
    g = dl.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    l = (-dl.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    d["rsi"] = 100 - 100 / (1 + g / l.replace(0, np.nan))
    tr = pd.concat([d.high - d.low, (d.high - c.shift()).abs(), (d.low - c.shift()).abs()], axis=1).max(axis=1)
    d["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    m = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    d["macd"], d["msig"] = m, m.ewm(span=9, adjust=False).mean()
    d["vavg"] = d.volume.rolling(20).mean()
    d["hh10"] = d.high.rolling(10).max().shift(1)
    if intraday and d.volume.sum() > 0:
        tp, k = (d.high + d.low + c) / 3, d.index.normalize()
        d["vwap"] = (tp * d.volume).groupby(k).cumsum() / d.volume.groupby(k).cumsum()
    else:
        d["vwap"] = np.nan
    return d

def intraday_signal(d, i):
    if i < 30:
        return None
    r, p = d.iloc[i], d.iloc[i - 1]
    up = p["ema9"] <= p["ema21"] and r["ema9"] > r["ema21"]
    dn = p["ema9"] >= p["ema21"] and r["ema9"] < r["ema21"]
    vw_up = pd.isna(r["vwap"]) or r["close"] > r["vwap"]
    vw_dn = pd.isna(r["vwap"]) or r["close"] < r["vwap"]
    if up and vw_up and r["macd"] > r["msig"] and 50 <= r["rsi"] <= 75:
        return "BUY", f"EMA9 > EMA21 crossover, VWAP upar, MACD+, RSI {r['rsi']:.0f}"
    if dn and vw_dn and r["macd"] < r["msig"] and 25 <= r["rsi"] <= 50:
        return "SELL", f"EMA9 < EMA21 crossover, VWAP neeche, MACD-, RSI {r['rsi']:.0f}"
    return None

def swing_signal(d, i):
    if i < 60:
        return None
    r = d.iloc[i]
    if pd.isna(r["atr"]) or pd.isna(r["hh10"]):
        return None
    trend = r["close"] > r["ema50"] and r["ema20"] > r["ema50"] and r["macd"] > r["msig"]
    if trend and r["close"] > r["hh10"] and r["volume"] >= 1.2 * r["vavg"] and 50 <= r["rsi"] <= 72:
        return f"Uptrend + 10-din high breakout + volume surge, RSI {r['rsi']:.0f}"
    if trend and r["low"] <= r["ema20"] * 1.005 and r["close"] > r["ema20"] and r["close"] > r["open"] and 45 <= r["rsi"] <= 65:
        return f"Uptrend mein EMA20 se pullback bounce, RSI {r['rsi']:.0f}"
    return None

def _ncdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))

def bs_price(S, K, T, r, sigma, kind):
    d1 = (math.log(S / K) + (r + sigma ** 2 / 2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    if kind == "CE":
        return S * _ncdf(d1) - K * math.exp(-r * T) * _ncdf(d2)
    return K * math.exp(-r * T) * _ncdf(-d2) - S * _ncdf(-d1)

def mk(kind, symbol, side, dirn, entry, sl, t1, t2, ts, reason, data_sym, group=None, qty=None, prem=None):
    return {
        "id": f"{kind}|{symbol}|{side}|{ts}", "kind": kind, "symbol": symbol,
        "group": group or symbol, "side": side, "dir": dirn,
        "entry": float(entry), "sl": float(sl), "t1": float(t1), "t2": float(t2),
        "ts": str(ts), "last_ts": str(ts), "reason": reason, "data_sym": data_sym,
        "qty": qty, "prem": prem, "t1_hit": False
    }

def fmt(s):
    pct = abs(s["entry"] - s["sl"]) / s["entry"] * 100
    if s["kind"] == "OPTION":
        p = s["prem"]
        return (
            f"🎯 OPTION BUY | {s['symbol']}\n"
            f"Spot: {s['entry']:.1f} | SL: {s['sl']:.1f} | T1: {s['t1']:.1f} | T2: {s['t2']:.1f}\n"
            f"Est. Premium ~{p['entry']:.0f} | SL ~{p['sl']:.0f} | T1 ~{p['t1']:.0f} | T2 ~{p['t2']:.0f}\n"
            f"(3:10 PM tak square-off)\n"
            f"Reason: {s['reason']}"
        )
    if s["kind"] == "CRYPTO":
        head = ("🟢 BUY (LONG)" if s["side"] == "BUY" else "🔴 SELL (SHORT)") + f" | CRYPTO | {s['symbol']}"
        return (
            f"{head}\n"
            f"Entry: {s['entry']:.2f} | SL: {s['sl']:.2f} (-{pct:.2f}%)\n"
            f"T1: {s['t1']:.2f} | T2: {s['t2']:.2f}\n"
            f"Reason: {s['reason']}"
        )
    head = ("🟢 BUY" if s["side"] == "BUY" else "🔴 SELL (MIS)") + f" | {s['kind']} | {s['symbol']}"
    hold = "3:10 PM square-off" if s["kind"] == "INTRADAY" else f"Delivery (max {CFG['swing_max_hold_days']}d)"
    return (
        f"{head}\n"
        f"Entry: {s['entry']:.2f} | SL: {s['sl']:.2f} (-{pct:.1f}%)\n"
        f"T1: {s['t1']:.2f} | T2: {s['t2']:.2f}\n"
        f"Qty: {s['qty']} | {hold}\n"
        f"Reason: {s['reason']}"
    )

def notify(msg):
    print(f"[{now_ist():%d-%b %H:%M}] {msg}\n")
    if CFG["telegram_token"] and CFG["telegram_chat_id"]:
        try:
            requests.post(
                f"https://api.telegram.org/bot{CFG['telegram_token']}/sendMessage",
                data={"chat_id": CFG["telegram_chat_id"], "text": msg},
                timeout=10
            )
        except Exception as e:
            print("Telegram error:", e)

def new_state():
    return {"sent": [], "open": [], "history": [], "flags": {}, "initialized": False}

def load_state():
    if os.path.exists(CFG["state_file"]):
        try:
            with open(CFG["state_file"]) as f:
                return {**new_state(), **json.load(f)}
        except Exception:
            pass
    return new_state()

def save_state(s):
    with open(CFG["state_file"], "w") as f:
        json.dump(s, f, indent=1)

def emit(state, s):
    if s["id"] in state["sent"]:
        return
    if any(o["kind"] == s["kind"] and o["group"] == s["group"] for o in state["open"]):
        return
    if sum(o["kind"] == s["kind"] for o in state["open"]) >= CFG["max_open_per_kind"]:
        return
    state["sent"] = (state["sent"] + [s["id"]])[-500:]
    state["open"].append(s)
    notify(fmt(s))

def qty_for(entry, sl):
    risk = abs(entry - sl)
    return int(max(0, min(CFG["capital"] * CFG["risk_per_trade"] // risk, CFG["capital"] // entry))) if risk > 0 else 0

def scan_crypto(state, now):
    for sym in CFG["crypto_watchlist"]:
        cl = closed(get_data(sym, "15m", "5d"), "15m", now)
        if len(cl) < 40:
            continue
        d = prep(cl, True)
        i = len(d) - 1
        res = intraday_signal(d, i)
        if not res:
            continue
        side, why = res
        dirn, r = (1 if side == "BUY" else -1), d.iloc[i]
        risk = CFG["intraday_atr_sl"] * r["atr"]
        e = r["close"]
        sig = mk(
            "CRYPTO", sym, side, dirn, e,
            e - dirn * risk, e + dirn * CFG["intraday_rr1"] * risk, e + dirn * CFG["intraday_rr2"] * risk,
            d.index[i], why, sym
        )
        emit(state, sig)

def scan_intraday(state, now):
    for sym in CFG["equity_watchlist"]:
        cl = closed(get_data(sym, "15m", "10d"), "15m", now)
        if len(cl) < 40 or cl.index[-1].date() != now.date():
            continue
        d = prep(cl, True)
        i = len(d) - 1
        t = d.index[i].time()
        res = intraday_signal(d, i) if dt.time(9, 30) <= t <= dt.time(14, 30) else None
        if not res or (res[0] == "SELL" and not CFG["enable_short_intraday"]):
            continue
        side, why = res
        dirn, r = (1 if side == "BUY" else -1), d.iloc[i]
        risk = CFG["intraday_atr_sl"] * r["atr"]
        e = r["close"]
        sig = mk(
            "INTRADAY", sym, side, dirn, e,
            e - dirn * risk, e + dirn * CFG["intraday_rr1"] * risk, e + dirn * CFG["intraday_rr2"] * risk,
            d.index[i], why, sym, qty=qty_for(e, e - dirn * risk)
        )
        if sig["qty"] > 0:
            emit(state, sig)

def scan_swing(state, now):
    for sym in CFG["equity_watchlist"]:
        cl = closed(get_data(sym, "1d", "1y"), "1d", now)
        if len(cl) < 70:
            continue
        d = prep(cl)
        i = len(d) - 1
        why = swing_signal(d, i)
        if not why:
            continue
        r = d.iloc[i]
        e, risk = r["close"], CFG["swing_atr_sl"] * r["atr"]
        sig = mk(
            "SWING", sym, "BUY", 1, e,
            e - risk, e + CFG["swing_rr1"] * risk, e + CFG["swing_rr2"] * risk,
            d.index[i], why, sym, qty=qty_for(e, e - risk)
        )
        if sig["qty"] > 0:
            emit(state, sig)

def scan_options(state, now):
    for name, ic in CFG["indices"].items():
        cl = closed(get_data(ic["yf"], "15m", "10d"), "15m", now)
        if len(cl) < 40 or cl.index[-1].date() != now.date():
            continue
        d = prep(cl)
        i = len(d) - 1
        t = d.index[i].time()
        res = intraday_signal(d, i) if dt.time(9, 30) <= t <= dt.time(14, 30) else None
        if not res:
            continue
        side, why = res
        dirn, r = (1 if side == "BUY" else -1), d.iloc[i]
        spot, risk = r["close"], CFG["intraday_atr_sl"] * r["atr"]
        strike, typ = round(spot / ic["step"]) * ic["step"], ("CE" if side == "BUY" else "PE")
        p = bs_price(spot, strike, CFG["opt_dte"] / 365, 0.07, ic["iv"], typ)
        prem = {
            "entry": p, "sl": p * (1 - CFG["opt_sl_pct"]),
            "t1": p * (1 + CFG["opt_t1_pct"]), "t2": p * (1 + CFG["opt_t2_pct"])
        }
        sig = mk(
            "OPTION", f"{name} {strike} {typ}", "BUY", dirn, spot,
            spot - dirn * risk, spot + dirn * CFG["intraday_rr1"] * risk, spot + dirn * CFG["intraday_rr2"] * risk,
            d.index[i], why, ic["yf"], group=f"{name}-{typ}", prem=prem
        )
        emit(state, sig)

def _close_sig(state, s, result):
    state["open"] = [o for o in state["open"] if o["id"] != s["id"]]
    state["history"] = (state["history"] + [{"id": s["id"], "result": result, "at": str(now_ist())}])[-100:]

def track(state, now, kinds=("INTRADAY", "OPTION", "SWING", "CRYPTO")):
    for s in list(state["open"]):
        if s["kind"] not in kinds:
            continue
        iv = "1d" if s["kind"] == "SWING" else "15m"
        df = closed(get_data(s["data_sym"], iv, "1y" if iv == "1d" else "5d"), iv, now)
        new = df[df.index > pd.Timestamp(s["last_ts"])]
        if new.empty:
            continue
        tag = f"{s['kind']} {s['symbol']}"
        done = False
        for ts, r in new.iterrows():
            d = s["dir"]
            hit_sl = r["low"] <= s["sl"] if d > 0 else r["high"] >= s["sl"]
            hit_t1 = r["high"] >= s["t1"] if d > 0 else r["low"] <= s["t1"]
            hit_t2 = r["high"] >= s["t2"] if d > 0 else r["low"] <= s["t2"]
            if hit_sl:
                if s["t1_hit"]:
                    notify(f"🟡 EXIT at Entry (Breakeven) | {tag}\nT1 pehle mil chuka tha. Baaki position band karein.")
                    _close_sig(state, s, "T1 then breakeven")
                else:
                    notify(f"🛑 STOP-LOSS HIT | {tag}\nSL: {s['sl']:.2f} | Position band karein.")
                    _close_sig(state, s, "SL")
                done = True
            elif hit_t2:
                notify(f"✅ TARGET 2 HIT | {tag}\nLevel: {s['t2']:.2f} | Poora profit book karein!")
                _close_sig(state, s, "T2")
                done = True
            elif hit_t1 and not s["t1_hit"]:
                s["t1_hit"], s["sl"] = True, s["entry"]
                notify(f"🎯 TARGET 1 HIT | {tag}\nLevel: {s['t1']:.2f} | 50% book karein, SL entry ({s['entry']:.2f}) par layein.")
            if done:
                break
        if done:
            continue
        s["last_ts"] = str(new.index[-1])
        if s["kind"] == "SWING":
            r = prep(df).iloc[-1]
            held = (new.index[-1] - pd.Timestamp(s["ts"])).days
            if r["close"] < r["ema20"]:
                notify(f"🔴 TREND EXIT | {tag}\nClose {r['close']:.2f} EMA20 ke neeche gaya.")
                _close_sig(state, s, "trend exit")
            elif held >= CFG["swing_max_hold_days"]:
                notify(f"⏰ TIME EXIT | {tag}\n{held} din poore hue, position review karein.")
                _close_sig(state, s, "time exit")

def squareoff(state):
    for s in list(state["open"]):
        if s["kind"] in ("INTRADAY", "OPTION"):
            notify(f"⏰ SQUARE-OFF NOW | {s['kind']} {s['symbol']}\nMarket band hone wala hai, position abhi band karein.")
            _close_sig(state, s, "squareoff")

def main():
    now = now_ist()
    state = load_state()
    f, today = state["flags"], str(now.date())

    if not state.get("initialized"):
        state["initialized"] = True
        notify("🚀 JS Algo Pro v3.0 (Intraday + Options + Swing + Crypto + Live SL/Target Tracking) 24x7 Active ho gaya hai!")

    hr_slot = f"{today}-{now.hour // 2}"
    if f.get("heartbeat") != hr_slot:
        f["heartbeat"] = hr_slot
        notify(f"🟢 JS Algo Pro v3.0 Active ({now:%I:%M %p}) | Market: {'KHULA' if market_open(now) else 'BAND'} | Open Trades: {len(state['open'])}")

    scan_crypto(state, now)
    track(state, now, ("CRYPTO",))

    if market_open(now) and now.time() >= dt.time(9, 30):
        scan_intraday(state, now)
        scan_options(state, now)
        track(state, now, ("INTRADAY", "OPTION"))

    if now.weekday() < 5 and now.time() >= dt.time(15, 10) and f.get("squareoff") != today:
        f["squareoff"] = today
        squareoff(state)

    if now.weekday() < 5 and now.time() >= dt.time(16, 0) and f.get("evening") != today:
        f["evening"] = today
        scan_swing(state, now)
        track(state, now, ("SWING",))
        res_today = [h["result"] for h in state["history"] if h["at"][:10] == today]
        notify(f"📊 Aaj ka Summary | Open Swing: {sum(o['kind'] == 'SWING' for o in state['open'])} | Results: {res_today or 'koi nahi'}")

    save_state(state)

if __name__ == "__main__":
    main()
           
