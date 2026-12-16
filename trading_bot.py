"""
AI Trading Bot — Complete Paper Trading Lab
Educational simulation only. No broker connection, no real-money orders.
"""
from contextlib import contextmanager
from datetime import datetime, date, timedelta
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from streamlit_autorefresh import st_autorefresh

# -------------------- CONFIG --------------------
APP_DIR = Path(__file__).resolve().parent
DB_PATH = APP_DIR / "trading_bot.db"
DEFAULT_STARTING_CASH = 5.00
FEE_RATE = 0.001          # simulated 0.10% each side
SLIPPAGE_RATE = 0.0005    # simulated 0.05% adverse fill each side
MAX_OPEN_POSITIONS = 3
AUTO_BUY_CASH_FRACTION = 0.20
MARKET_CACHE_SECONDS = 300
COOLDOWN_HOURS = 12

ASSETS = {
    "Bitcoin": "BTC-USD",
    "Ethereum": "ETH-USD",
    "Solana": "SOL-USD",
    "NVIDIA": "NVDA",
    "Apple": "AAPL",
    "Microsoft": "MSFT",
    "Amazon": "AMZN",
    "Tesla": "TSLA",
    "Google": "GOOGL",
    "Meta": "META",
    "S&P 500 ETF": "SPY",
    "Nasdaq 100 ETF": "QQQ",
    "MSCI World ETF": "URTH",
}

STRATEGIES = ["Trend Momentum", "MACD Crossover", "RSI Pullback"]

st.set_page_config(
    page_title="AI Trading Bot — Complete Lab",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)


# -------------------- DATABASE --------------------
@contextmanager
def db_conn():
    """Always close SQLite connections; keep bounded lock-wait time."""
    con = sqlite3.connect(DB_PATH, timeout=30)
    con.execute("PRAGMA busy_timeout=30000")
    con.execute("PRAGMA foreign_keys=ON")
    try:
        yield con
        con.commit()
    except Exception:
        con.rollback()
        raise
    finally:
        con.close()


def table_columns(con, table_name):
    return {row[1] for row in con.execute(f"PRAGMA table_info({table_name})").fetchall()}


def init_db():
    # Keep and upgrade existing V3/V4/V5 databases. Never delete or reset user data.
    with db_conn() as con:
        con.execute("""
            CREATE TABLE IF NOT EXISTS settings (
                id INTEGER PRIMARY KEY,
                cash REAL NOT NULL
            )
        """)
        con.execute("""
            CREATE TABLE IF NOT EXISTS positions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                symbol TEXT NOT NULL UNIQUE,
                quantity REAL NOT NULL,
                avg_price REAL NOT NULL,
                stop_loss REAL NOT NULL DEFAULT 3.0,
                take_profit REAL NOT NULL DEFAULT 6.0
            )
        """)
        con.execute("""
            CREATE TABLE IF NOT EXISTS trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT,
                action TEXT,
                name TEXT,
                quantity REAL,
                price REAL,
                total REAL,
                profit REAL
            )
        """)

        settings_cols = table_columns(con, "settings")
        for col, definition in [
            ("initial_cash", "REAL NOT NULL DEFAULT 5.0"),
            ("peak_equity", "REAL NOT NULL DEFAULT 5.0"),
        ]:
            if col not in settings_cols:
                con.execute(f"ALTER TABLE settings ADD COLUMN {col} {definition}")

        position_cols = table_columns(con, "positions")
        for col, definition in [
            ("entry_fee", "REAL NOT NULL DEFAULT 0"),
            ("strategy", "TEXT NOT NULL DEFAULT 'Legacy'"),
            ("opened_at", "TEXT NOT NULL DEFAULT ''"),
        ]:
            if col not in position_cols:
                con.execute(f"ALTER TABLE positions ADD COLUMN {col} {definition}")

        trade_cols = table_columns(con, "trades")
        for col, definition in [
            ("fee", "REAL NOT NULL DEFAULT 0"),
            ("realized_pnl", "REAL NOT NULL DEFAULT 0"),
            ("reason", "TEXT NOT NULL DEFAULT ''"),
            ("strategy", "TEXT NOT NULL DEFAULT 'Legacy'"),
        ]:
            if col not in trade_cols:
                con.execute(f"ALTER TABLE trades ADD COLUMN {col} {definition}")

        if con.execute("SELECT 1 FROM settings WHERE id=1").fetchone() is None:
            con.execute(
                "INSERT INTO settings (id, cash, initial_cash, peak_equity) VALUES (1, ?, ?, ?)",
                (DEFAULT_STARTING_CASH, DEFAULT_STARTING_CASH, DEFAULT_STARTING_CASH),
            )

        # V5.0/V5.1 recorded entry fees as negative profit on BUY rows.
        con.execute("""
            UPDATE positions
            SET entry_fee = COALESCE((
                SELECT ABS(t.profit) FROM trades t
                WHERE t.name = positions.name AND t.action = 'PAPER BUY'
                ORDER BY t.id DESC LIMIT 1
            ), 0)
            WHERE entry_fee = 0
        """)
        # Carry forward realized P/L from older SELL rows where the old "profit" field held it.
        con.execute("""
            UPDATE trades SET realized_pnl = profit
            WHERE realized_pnl = 0
              AND UPPER(action) LIKE '%SELL%'
              AND profit IS NOT NULL AND profit != 0
        """)

        con.execute("""
            CREATE TABLE IF NOT EXISTS daily_risk (
                day TEXT PRIMARY KEY,
                starting_equity REAL NOT NULL
            )
        """)
        con.execute("""
            CREATE TABLE IF NOT EXISTS equity_snapshots (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                equity REAL NOT NULL
            )
        """)


init_db()


def get_cash():
    with db_conn() as con:
        row = con.execute("SELECT cash FROM settings WHERE id=1").fetchone()
    return float(row[0]) if row else DEFAULT_STARTING_CASH


def get_initial_cash():
    with db_conn() as con:
        row = con.execute("SELECT initial_cash FROM settings WHERE id=1").fetchone()
    return float(row[0]) if row else DEFAULT_STARTING_CASH


def get_peak_equity():
    with db_conn() as con:
        row = con.execute("SELECT peak_equity FROM settings WHERE id=1").fetchone()
    return float(row[0]) if row else DEFAULT_STARTING_CASH


def set_cash(value):
    with db_conn() as con:
        con.execute("UPDATE settings SET cash=? WHERE id=1", (float(value),))


def update_peak_equity(equity):
    with db_conn() as con:
        peak = con.execute("SELECT peak_equity FROM settings WHERE id=1").fetchone()[0]
        if equity > float(peak):
            con.execute("UPDATE settings SET peak_equity=? WHERE id=1", (float(equity),))
            return float(equity)
        return float(peak)


def get_positions():
    with db_conn() as con:
        return pd.read_sql_query("SELECT * FROM positions ORDER BY id", con)


def get_history():
    with db_conn() as con:
        return pd.read_sql_query("SELECT * FROM trades ORDER BY id DESC", con)


def log_trade(action, name, quantity, price, total, fee, realized_pnl, reason, strategy):
    # Entry fee is a cost, not realized P/L until the position is closed.
    with db_conn() as con:
        con.execute("""
            INSERT INTO trades
            (date, action, name, quantity, price, total, profit, fee, realized_pnl, reason, strategy)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            datetime.now().astimezone().isoformat(timespec="seconds"),
            action, name, float(quantity), float(price), float(total),
            float(realized_pnl), float(fee), float(realized_pnl), reason, strategy
        ))


# -------------------- MARKET DATA --------------------
@st.cache_data(ttl=MARKET_CACHE_SECONDS, max_entries=150, show_spinner=False)
def download_history(symbol, period="6mo", interval="1d"):
    try:
        frame = yf.download(
            symbol,
            period=period,
            interval=interval,
            auto_adjust=True,
            progress=False,
            threads=False,
            timeout=15,
        )
        if frame is None or frame.empty:
            return pd.DataFrame()
        if isinstance(frame.columns, pd.MultiIndex):
            frame.columns = frame.columns.get_level_values(0)
        if "Close" not in frame.columns:
            return pd.DataFrame()
        return frame.dropna(subset=["Close"])
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=MARKET_CACHE_SECONDS, max_entries=5, show_spinner=False)
def eurusd_rate():
    frame = download_history("EURUSD=X", period="5d", interval="1d")
    if frame.empty:
        return None
    rate = float(frame["Close"].iloc[-1])
    return rate if rate > 0 else None


def latest_eur_price(symbol):
    frame = download_history(symbol, period="5d", interval="1d")
    fx = eurusd_rate()
    if frame.empty or fx is None:
        return None
    # Yahoo's EURUSD=X is USD per EUR; convert USD-denominated quotes into EUR.
    return float(frame["Close"].iloc[-1]) / fx


def latest_quote_timestamp(symbol):
    frame = download_history(symbol, period="5d", interval="1d")
    if frame.empty:
        return "nicht verfügbar"
    return str(frame.index[-1])


# -------------------- INDICATORS AND STRATEGIES --------------------
def add_indicators(frame):
    out = frame.copy()
    close = out["Close"].astype(float)

    out["EMA20"] = close.ewm(span=20, adjust=False).mean()
    out["EMA50"] = close.ewm(span=50, adjust=False).mean()
    out["EMA100"] = close.ewm(span=100, adjust=False).mean()

    delta = close.diff()
    gains = delta.clip(lower=0)
    losses = -delta.clip(upper=0)
    avg_gain = gains.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    avg_loss = losses.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    out["RSI"] = 100 - 100 / (1 + rs)

    macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    out["MACD"] = macd
    out["MACD_signal"] = macd.ewm(span=9, adjust=False).mean()

    prev_close = close.shift(1)
    true_range = pd.concat(
        [
            out["High"] - out["Low"] if "High" in out else close * 0,
            (out["High"] - prev_close).abs() if "High" in out else close * 0,
            (out["Low"] - prev_close).abs() if "Low" in out else close * 0,
        ],
        axis=1,
    ).max(axis=1)
    out["ATR14"] = true_range.rolling(14).mean()
    out["ATR_PCT"] = out["ATR14"] / close * 100

    return out


def strategy_signal(frame, strategy):
    """Returns BUY/SELL/HOLD, using only indicators available at candle close."""
    if len(frame) < 3:
        return "HOLD"
    row = frame.iloc[-1]
    prev = frame.iloc[-2]
    rsi = float(row["RSI"]) if pd.notna(row["RSI"]) else 50.0

    if strategy == "Trend Momentum":
        buy = (
            row["EMA20"] > row["EMA50"]
            and row["MACD"] > row["MACD_signal"]
            and 45 <= rsi <= 68
        )
        sell = row["EMA20"] < row["EMA50"] and row["MACD"] < row["MACD_signal"]

    elif strategy == "MACD Crossover":
        buy = (
            prev["MACD"] <= prev["MACD_signal"]
            and row["MACD"] > row["MACD_signal"]
            and row["Close"] > row["EMA50"]
            and 40 <= rsi <= 70
        )
        sell = (
            prev["MACD"] >= prev["MACD_signal"]
            and row["MACD"] < row["MACD_signal"]
        )

    else:  # RSI Pullback
        prev_rsi = float(prev["RSI"]) if pd.notna(prev["RSI"]) else 50.0
        buy = (
            row["Close"] > row["EMA50"]
            and prev_rsi < 35
            and 35 <= rsi <= 50
            and row["MACD"] > row["MACD_signal"]
        )
        sell = rsi >= 72 or (
            row["Close"] < row["EMA50"]
            and row["MACD"] < row["MACD_signal"]
        )

    return "BUY" if buy else ("SELL" if sell else "HOLD")


@st.cache_data(ttl=MARKET_CACHE_SECONDS, max_entries=150, show_spinner=False)
def analyse_asset(symbol, strategy):
    raw = download_history(symbol, period="2y", interval="1d")
    if len(raw) < 120:
        return None
    frame = add_indicators(raw).dropna()
    if len(frame) < 3:
        return None
    row = frame.iloc[-1]
    rsi = float(row["RSI"])
    score = 50
    score += 20 if row["EMA20"] > row["EMA50"] else -20
    score += 20 if row["MACD"] > row["MACD_signal"] else -20
    score += 10 if 40 <= rsi <= 65 else (-10 if rsi < 25 or rsi > 75 else 0)
    score = int(max(0, min(100, score)))
    signal = strategy_signal(frame, strategy)
    previous_close = float(frame["Close"].iloc[-2])
    daily_change = (float(row["Close"]) / previous_close - 1) * 100 if previous_close else 0
    return {
        "price_usd": float(row["Close"]),
        "rsi": rsi,
        "score": score,
        "signal": signal,
        "daily_change": daily_change,
        "date": str(frame.index[-1].date()),
    }


# -------------------- PORTFOLIO AND RISK --------------------
def current_equity():
    total = get_cash()
    for _, pos in get_positions().iterrows():
        price = latest_eur_price(pos["symbol"])
        if price is not None:
            total += float(pos["quantity"]) * price * (1 - SLIPPAGE_RATE) * (1 - FEE_RATE)
    return total


def daily_risk_baseline(equity):
    today = date.today().isoformat()
    with db_conn() as con:
        row = con.execute("SELECT starting_equity FROM daily_risk WHERE day=?", (today,)).fetchone()
        if row is None:
            con.execute("INSERT INTO daily_risk (day, starting_equity) VALUES (?, ?)", (today, float(equity)))
            return float(equity)
        return float(row[0])


def save_equity_snapshot(equity):
    now = datetime.now().astimezone()
    with db_conn() as con:
        row = con.execute("SELECT timestamp FROM equity_snapshots ORDER BY id DESC LIMIT 1").fetchone()
        if row is None:
            should_save = True
        else:
            previous = pd.to_datetime(row[0], errors="coerce")
            should_save = pd.isna(previous) or (pd.Timestamp(now) - previous).total_seconds() >= 1800
        if should_save:
            con.execute(
                "INSERT INTO equity_snapshots (timestamp, equity) VALUES (?, ?)",
                (now.isoformat(timespec="seconds"), float(equity)),
            )


def risk_limited_amount(equity, stop_pct, risk_pct):
    # Approximate worst-case planned loss at stop, plus simulated costs.
    per_euro_risk = stop_pct / 100 + 2 * SLIPPAGE_RATE + 2 * FEE_RATE
    if per_euro_risk <= 0:
        return 0.0
    return max(0.0, equity * (risk_pct / 100) / per_euro_risk)


def daily_auto_buy_count():
    today = date.today().isoformat()
    with db_conn() as con:
        return int(con.execute(
            "SELECT COUNT(*) FROM trades WHERE action='PAPER BUY' AND date LIKE ? AND reason='Auto-Signal'",
            (today + "%",),
        ).fetchone()[0])


def has_recent_trade(name, cooldown_hours):
    with db_conn() as con:
        rows = con.execute(
            "SELECT date FROM trades WHERE name=? ORDER BY id DESC LIMIT 1", (name,)
        ).fetchall()
    if not rows:
        return False
    ts = pd.to_datetime(rows[0][0], utc=True, errors="coerce")
    if pd.isna(ts):
        return False
    return (pd.Timestamp.now(tz="UTC") - ts) < pd.Timedelta(hours=cooldown_hours)


# -------------------- PAPER ORDERS --------------------
def paper_buy(name, symbol, quote_eur, stop_pct, target_pct, amount, strategy, reason):
    if quote_eur is None or not np.isfinite(quote_eur) or quote_eur <= 0:
        return False, "Kein gültiger Kurs verfügbar."
    amount = round(float(amount), 2)
    positions = get_positions()
    if symbol in positions.get("symbol", pd.Series(dtype=str)).tolist():
        return False, "Diese Anlage ist bereits offen."
    if len(positions) >= MAX_OPEN_POSITIONS:
        return False, f"Maximal {MAX_OPEN_POSITIONS} offene Positionen."
    with db_conn() as con:
        con.execute("BEGIN IMMEDIATE")
        row = con.execute("SELECT cash FROM settings WHERE id=1").fetchone()
        available = float(row[0])
        if amount < 0.10 or amount > available + 1e-8:
            con.rollback()
            return False, "Betrag ist ungültig oder übersteigt dein Bargeld."
        fee = amount * FEE_RATE
        fill = quote_eur * (1 + SLIPPAGE_RATE)
        quantity = (amount - fee) / fill
        con.execute("UPDATE settings SET cash=? WHERE id=1", (available - amount,))
        con.execute("""
            INSERT INTO positions
            (name, symbol, quantity, avg_price, stop_loss, take_profit, entry_fee, strategy, opened_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            name, symbol, quantity, fill, float(stop_pct), float(target_pct),
            fee, strategy, datetime.now().astimezone().isoformat(timespec="seconds")
        ))
    log_trade("PAPER BUY", name, quantity, fill, amount, fee, 0.0, reason, strategy)
    return True, f"{name}: Kauf simuliert für {amount:.2f} €."


def paper_sell(position_id, quote_eur, reason):
    if quote_eur is None or not np.isfinite(quote_eur) or quote_eur <= 0:
        return False, "Kein gültiger Kurs verfügbar."
    with db_conn() as con:
        con.execute("BEGIN IMMEDIATE")
        row = con.execute("SELECT * FROM positions WHERE id=?", (int(position_id),)).fetchone()
        if row is None:
            con.rollback()
            return False, "Position wurde bereits geschlossen."
        cols = [x[1] for x in con.execute("PRAGMA table_info(positions)").fetchall()]
        pos = dict(zip(cols, row))
        qty = float(pos["quantity"])
        avg_price = float(pos["avg_price"])
        entry_fee = float(pos.get("entry_fee", 0))
        fill = quote_eur * (1 - SLIPPAGE_RATE)
        gross = qty * fill
        fee = gross * FEE_RATE
        proceeds = gross - fee
        cost_basis = qty * avg_price + entry_fee
        realized = proceeds - cost_basis
        con.execute("UPDATE settings SET cash=cash+? WHERE id=1", (proceeds,))
        con.execute("DELETE FROM positions WHERE id=?", (int(position_id),))
    log_trade(reason, pos["name"], qty, fill, proceeds, fee, realized, reason, pos.get("strategy", "Legacy"))
    return True, f"{pos['name']}: realisiertes Ergebnis {realized:+.2f} € (Simulation)."


def check_auto_exits():
    messages = []
    for _, pos in get_positions().iterrows():
        quote = latest_eur_price(pos["symbol"])
        if quote is None:
            continue
        stop = float(pos["avg_price"]) * (1 - float(pos["stop_loss"]) / 100)
        target = float(pos["avg_price"]) * (1 + float(pos["take_profit"]) / 100)
        if quote <= stop:
            ok, msg = paper_sell(pos["id"], quote, "AUTO STOP")
            if ok:
                messages.append(msg)
        elif quote >= target:
            ok, msg = paper_sell(pos["id"], quote, "AUTO TAKE PROFIT")
            if ok:
                messages.append(msg)
    return messages


def run_auto_trading(strategy, stop_pct, target_pct, risk_pct, min_score, daily_limit, daily_loss_pct, max_drawdown_pct):
    messages = check_auto_exits()
    equity = current_equity()
    baseline = daily_risk_baseline(equity)
    peak = update_peak_equity(equity)
    daily_loss = (baseline - equity) / baseline * 100 if baseline > 0 else 0
    drawdown = (peak - equity) / peak * 100 if peak > 0 else 0

    # Kill switch blocks new entries. Existing stop/target checks above remain active.
    if daily_loss >= daily_loss_pct:
        messages.append(f"RISIKOPAUSE: Tagesverlustlimit ({daily_loss:.2f} %) erreicht.")
        return messages
    if drawdown >= max_drawdown_pct:
        messages.append(f"RISIKOPAUSE: maximaler Drawdown ({drawdown:.2f} %) erreicht.")
        return messages
    if daily_auto_buy_count() >= daily_limit:
        return messages

    for name, symbol in ASSETS.items():
        current = get_positions()
        if len(current) >= MAX_OPEN_POSITIONS or get_cash() < 0.10:
            break
        if symbol in current.get("symbol", pd.Series(dtype=str)).tolist():
            continue
        if has_recent_trade(name, COOLDOWN_HOURS):
            continue
        analysis = analyse_asset(symbol, strategy)
        if not analysis or analysis["signal"] != "BUY" or analysis["score"] < min_score:
            continue
        quote = latest_eur_price(symbol)
        allowed_by_risk = risk_limited_amount(current_equity(), stop_pct, risk_pct)
        amount = min(get_cash() * AUTO_BUY_CASH_FRACTION, allowed_by_risk, get_cash())
        if amount < 0.10:
            continue
        ok, msg = paper_buy(
            name, symbol, quote, stop_pct, target_pct, amount, strategy, "Auto-Signal"
        )
        if ok:
            messages.append(msg)
        if daily_auto_buy_count() >= daily_limit:
            break
    return messages


# -------------------- BACKTEST ENGINE --------------------
def strategy_backtest(symbol, strategy, stop_pct, target_pct, starting_cash=1000.0):
    raw = download_history(symbol, period="5y", interval="1d")
    if len(raw) < 150 or not {"Open", "High", "Low", "Close"}.issubset(raw.columns):
        return None
    frame = add_indicators(raw).dropna().copy()
    if len(frame) < 100:
        return None

    cash = float(starting_cash)
    quantity = 0.0
    entry_fill = None
    entry_cost = 0.0
    closed_pnls = []
    equity_points = []

    for idx in range(1, len(frame)):
        prior = frame.iloc[idx - 1]
        daybar = frame.iloc[idx]
        open_px = float(daybar["Open"])
        high_px = float(daybar["High"])
        low_px = float(daybar["Low"])
        close_px = float(daybar["Close"])

        if not all(np.isfinite(v) and v > 0 for v in [open_px, high_px, low_px, close_px]):
            equity_points.append(cash + quantity * (close_px if np.isfinite(close_px) else 0))
            continue

        prior_frame = frame.iloc[:idx]
        signal = strategy_signal(prior_frame, strategy)
        exited_today = False

        if quantity > 0 and entry_fill is not None:
            stop_level = entry_fill * (1 - stop_pct / 100)
            target_level = entry_fill * (1 + target_pct / 100)
            exit_quote = None

            # Gap rules first. If both intraday barriers hit, assume the adverse stop happens first.
            if open_px <= stop_level:
                exit_quote = open_px
            elif open_px >= target_level:
                exit_quote = open_px
            elif low_px <= stop_level:
                exit_quote = stop_level
            elif high_px >= target_level:
                exit_quote = target_level
            elif signal == "SELL":
                exit_quote = open_px

            if exit_quote is not None:
                fill = exit_quote * (1 - SLIPPAGE_RATE)
                proceeds = quantity * fill * (1 - FEE_RATE)
                closed_pnls.append(proceeds - entry_cost)
                cash += proceeds
                quantity = 0.0
                entry_fill = None
                entry_cost = 0.0
                exited_today = True

        if quantity == 0 and not exited_today and signal == "BUY":
            spend = cash * 0.95
            if spend > 1:
                buy_fee = spend * FEE_RATE
                entry_fill = open_px * (1 + SLIPPAGE_RATE)
                quantity = (spend - buy_fee) / entry_fill
                entry_cost = spend
                cash -= spend

        equity_points.append(cash + quantity * close_px)

    last_close = float(frame["Close"].iloc[-1])
    final_value = cash
    if quantity > 0:
        final_value += quantity * last_close * (1 - SLIPPAGE_RATE) * (1 - FEE_RATE)
        closed_pnls.append(final_value - cash - entry_cost)

    eq = pd.Series(equity_points, dtype=float)
    max_dd = float(((eq / eq.cummax()) - 1).min() * 100) if len(eq) else 0.0
    wins = [x for x in closed_pnls if x > 0]
    losses = [x for x in closed_pnls if x < 0]
    gross_profit = sum(wins)
    gross_loss = abs(sum(losses))
    return {
        "return_pct": (final_value / starting_cash - 1) * 100,
        "final_value": final_value,
        "trades": len(closed_pnls),
        "win_rate": (len(wins) / len(closed_pnls) * 100) if closed_pnls else 0.0,
        "profit_factor": (gross_profit / gross_loss) if gross_loss > 0 else None,
        "max_drawdown": max_dd,
        "equity": pd.DataFrame({"Index": range(len(eq)), "Equity": eq.values}),
    }


def buy_hold_backtest(symbol, starting_cash=1000.0):
    raw = download_history(symbol, period="5y", interval="1d")
    if len(raw) < 2:
        return None
    first_open = float(raw["Open"].iloc[0])
    last_close = float(raw["Close"].iloc[-1])
    if first_open <= 0 or last_close <= 0:
        return None
    spend = starting_cash * 0.95
    qty = (spend * (1 - FEE_RATE)) / (first_open * (1 + SLIPPAGE_RATE))
    final = starting_cash - spend + qty * last_close * (1 - SLIPPAGE_RATE) * (1 - FEE_RATE)
    return (final / starting_cash - 1) * 100


# -------------------- PERFORMANCE METRICS --------------------
def closed_trade_stats():
    h = get_history()
    if h.empty:
        return {"count": 0, "win_rate": 0.0, "profit_factor": None, "realized": 0.0}
    exits = h[h["action"].astype(str).str.contains("SELL|STOP|TAKE PROFIT", case=False, regex=True)].copy()
    if exits.empty:
        return {"count": 0, "win_rate": 0.0, "profit_factor": None, "realized": 0.0}
    pnl = pd.to_numeric(exits["realized_pnl"], errors="coerce").fillna(0)
    wins = pnl[pnl > 0]
    losses = pnl[pnl < 0]
    pf = float(wins.sum() / abs(losses.sum())) if losses.sum() < 0 else None
    return {
        "count": len(exits),
        "win_rate": float((pnl > 0).mean() * 100),
        "profit_factor": pf,
        "realized": float(pnl.sum()),
    }


# -------------------- UI --------------------
st.title("🤖 AI TRADING BOT — COMPLETE LAB")
st.caption("Marktscanner · Paper Trading · Risikomanagement · Strategie-Vergleich · Backtesting")
st.warning(
    "Echtgeld ist noch nicht verfügbar. Der Schalter „Echtgeldmodus (Vorschau)“ "
    "ändert nur die Farben und die Statusanzeige. Es besteht keine Broker-Verbindung "
    "und es werden niemals echte Orders gesendet. Die Analyse ist regelbasiert, "
    "keine echte KI und keine Gewinnprognose."
)

with st.sidebar:
    st.header("⚙️ Einstellungen")
    real_mode_preview = st.toggle(
        "Echtgeldmodus (Vorschau)",
        value=False,
        help="Ändert nur die Darstellung. Es gibt noch keine Broker-Verbindung und keine Echtgeld-Orders."
    )
    auto_enabled = st.toggle("Automatisches Paper Trading", value=False)

# The real-money switch is deliberately visual-only until a broker integration,
# secure credential handling, order validation and explicit live-trading safeguards exist.
if real_mode_preview:
    auto_enabled = False
    st.markdown("""
    <style>
      .stApp, [data-testid="stAppViewContainer"] {
        background: #210f14 !important;
      }
      [data-testid="stSidebar"] {
        background: #2b1119 !important;
      }
      [data-testid="stHeader"] {
        background: rgba(33, 15, 20, 0.95) !important;
      }
    </style>
    """, unsafe_allow_html=True)
    st.error(
        "🔴 ECHTGELDMODUS – VORSCHAU AKTIV | "
        "Es wird KEIN echtes Geld eingesetzt. Keine Broker-Verbindung; "
        "echte Käufe und Verkäufe sind noch nicht verfügbar."
    )
else:
    st.markdown("""
    <style>
      .stApp, [data-testid="stAppViewContainer"] {
        background: #111820 !important;
      }
    </style>
    """, unsafe_allow_html=True)
    st.success("🟢 PAPER-TRADING-MODUS AKTIV | Es wird ausschließlich virtuell gehandelt.")
    refresh_seconds = st.number_input("Dashboard aktualisieren (Sekunden)", 2, 3600, 30, 1)
    selected_strategy = st.selectbox("Strategie für Scanner/Auto-Trading", STRATEGIES)
    stop_pct = st.slider("Stop-Loss (%)", 1.0, 15.0, 3.0, 0.5)
    target_pct = st.slider("Take-Profit (%)", 2.0, 30.0, 6.0, 0.5)
    risk_pct = st.slider("Max. geplantes Risiko je Trade (% Equity)", 0.5, 2.0, 1.0, 0.1)
    min_score = st.slider("Mindest-Score für Auto-Kauf", 70, 100, 80, 5)
    daily_limit = st.slider("Max. Auto-Käufe pro Tag", 1, 5, 3)
    daily_loss_limit = st.slider("Tagesverlust-Limit (%)", 1.0, 10.0, 3.0, 0.5)
    max_drawdown_limit = st.slider("Drawdown-Pause (%)", 5.0, 30.0, 15.0, 1.0)
    st.caption(
        f"Max. {MAX_OPEN_POSITIONS} offene Positionen · Auto-Kauf max. 20 % Bargeld · "
        f"{COOLDOWN_HOURS} h Kaufpause pro Anlage"
    )
    if st.button("🧹 Marktdaten-Cache leeren"):
        st.cache_data.clear()
        st.rerun()

# UI rerun may be frequent; external quotes remain cached for 5 minutes.
refresh_seconds = st.sidebar.number_input(
    "Dashboard aktualisieren (Sekunden)",
    min_value=2,
    max_value=3600,
    value=30,
    step=1
)
st_autorefresh(interval=int(refresh_seconds * 1000), key="custom_refresh_v6")

# Get current portfolio mark before the risk check.
portfolio_cash = get_cash()
portfolio_positions = get_positions()
position_value = 0.0
position_rows = []
unrealized_pnl = 0.0

for _, p in portfolio_positions.iterrows():
    quote = latest_eur_price(p["symbol"])
    if quote is None:
        continue
    quantity = float(p["quantity"])
    value = quantity * quote
    cost_basis = quantity * float(p["avg_price"]) + float(p.get("entry_fee", 0.0))
    estimated_net_exit = quantity * quote * (1 - SLIPPAGE_RATE) * (1 - FEE_RATE)
    open_pnl = estimated_net_exit - cost_basis
    position_value += value
    unrealized_pnl += open_pnl
    position_rows.append({
        "Anlage": p["name"],
        "Symbol": p["symbol"],
        "Menge": quantity,
        "Einstand EUR": float(p["avg_price"]),
        "Letzter Kurs EUR": quote,
        "Positionswert EUR": value,
        "Offener P/L nach geschätzten Kosten EUR": open_pnl,
        "Stop-Loss %": float(p["stop_loss"]),
        "Take-Profit %": float(p["take_profit"]),
    })

equity = portfolio_cash + position_value
initial_cash = get_initial_cash()
peak_equity = update_peak_equity(equity)
today_baseline = daily_risk_baseline(equity)
daily_loss_pct = max(0.0, (today_baseline - equity) / today_baseline * 100) if today_baseline > 0 else 0.0
drawdown_pct = max(0.0, (peak_equity - equity) / peak_equity * 100) if peak_equity > 0 else 0.0
daily_paused = daily_loss_pct >= daily_loss_limit
drawdown_paused = drawdown_pct >= max_drawdown_limit
save_equity_snapshot(equity)

if auto_enabled:
    auto_messages = run_auto_trading(
        selected_strategy, stop_pct, target_pct, risk_pct,
        min_score, daily_limit, daily_loss_limit, max_drawdown_limit
    )
    for message in auto_messages:
        st.toast(message)

# Market scanner
st.subheader("🏆 Markt-Scanner")
st.caption("Tagesdaten, keine Tick-by-Tick-Livekurse. Datenstand je Anlage steht in der Tabelle.")
scanner_rows = []
progress = st.progress(0)
for i, (name, symbol) in enumerate(ASSETS.items(), start=1):
    analysis = analyse_asset(symbol, selected_strategy)
    if analysis:
        scanner_rows.append({
            "Anlage": name,
            "Symbol": symbol,
            "Letzter Kurs (USD)": round(analysis["price_usd"], 4),
            "RSI": round(analysis["rsi"], 1),
            "Score": analysis["score"],
            "Signal": analysis["signal"],
            "Tagesänderung %": round(analysis["daily_change"], 2),
            "Datenstand": analysis["date"],
        })
    progress.progress(i / len(ASSETS))
progress.empty()

if scanner_rows:
    scanner_df = pd.DataFrame(scanner_rows).sort_values(["Score", "Anlage"], ascending=[False, True])
    st.dataframe(scanner_df, use_container_width=True, hide_index=True)
    alerts = scanner_df[scanner_df["Tagesänderung %"].abs() >= 3]
    if not alerts.empty:
        st.warning("Ungewöhnliche Tagesbewegung (mindestens ±3 %): " +
                   ", ".join(alerts["Anlage"].tolist()))
else:
    st.error("Keine Kursdaten erhalten. Prüfe Internetverbindung oder versuche es später erneut.")

# Portfolio performance
st.divider()
st.subheader("💰 Paper-Portfolio")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Bargeld", f"{portfolio_cash:.2f} €")
m2.metric("Positionswert", f"{position_value:.2f} €")
m3.metric("Gesamtwert", f"{equity:.2f} €")
m4.metric("Gesamtergebnis seit Start", f"{equity - initial_cash:+.2f} €")

stats = closed_trade_stats()
r1, r2, r3, r4 = st.columns(4)
r1.metric("Geschlossene Trades", stats["count"])
r2.metric("Trefferquote", f"{stats['win_rate']:.1f} %")
r3.metric("Realisierter P/L", f"{stats['realized']:+.2f} €")
r4.metric("Profit-Faktor", "–" if stats["profit_factor"] is None else f"{stats['profit_factor']:.2f}")

risk1, risk2, risk3 = st.columns(3)
risk1.metric("Tagesverlust", f"{daily_loss_pct:.2f} %")
risk2.metric("Drawdown vom Höchststand", f"{drawdown_pct:.2f} %")
risk3.metric("Geplantes Risiko je Trade", f"{risk_pct:.1f} %")

if daily_paused or drawdown_paused:
    st.error("RISIKOPAUSE: Neue automatische Käufe werden blockiert. Bestehende Stop-/Take-Profit-Prüfungen laufen weiter, sobald Daten verfügbar sind.")
else:
    st.success("Risikokontrollen: keine Pause ausgelöst.")

if position_rows:
    st.dataframe(pd.DataFrame(position_rows), use_container_width=True, hide_index=True)
else:
    st.info("Keine offenen Positionen.")

# Manual paper trade
st.divider()
st.subheader("🧾 Manueller Paper-Trade")
current_balance = get_cash()
if current_balance < 0.10:
    st.info("Zu wenig Bargeld für einen neuen Kauf.")
else:
    risk_cap = min(current_balance, risk_limited_amount(equity, stop_pct, risk_pct))
    st.caption(
        f"Geschätzter maximaler Kaufbetrag bei {risk_pct:.1f} % Risiko und "
        f"{stop_pct:.1f} % Stop-Loss: {risk_cap:.2f} €."
    )
    with st.form("manual_paper_buy"):
        manual_name = st.selectbox("Anlage", list(ASSETS.keys()))
        max_amount = max(0.10, risk_cap)
        amount = st.number_input(
            "Kaufbetrag EUR",
            min_value=0.10,
            max_value=float(max_amount),
            value=float(min(1.0, max_amount)),
            step=0.10,
        )
        manual_stop = st.number_input("Stop-Loss %", 1.0, 30.0, float(stop_pct))
        manual_target = st.number_input("Take-Profit %", 1.0, 50.0, float(target_pct))
        manual_submit = st.form_submit_button("Kauf simulieren")
    if manual_submit:
        ok, msg = paper_buy(
            manual_name, ASSETS[manual_name], latest_eur_price(ASSETS[manual_name]),
            manual_stop, manual_target, amount, selected_strategy, "Manuell"
        )
        (st.success if ok else st.error)(msg)
        if ok:
            st.rerun()

# Manual close
if not portfolio_positions.empty:
    st.markdown("**Offene Position manuell schließen**")
    for _, p in portfolio_positions.iterrows():
        ca, cb = st.columns([3, 2])
        ca.write(f"{p['name']} · Einstand {float(p['avg_price']):.4f} €")
        if cb.button(f"Verkauf simulieren: {p['name']}", key=f"manual_sell_{int(p['id'])}"):
            ok, msg = paper_sell(int(p["id"]), latest_eur_price(p["symbol"]), "MANUAL SELL")
            (st.success if ok else st.error)(msg)
            if ok:
                st.rerun()

# Strategy comparison and benchmark
st.divider()
st.subheader("🧪 Strategie-Vergleich und Backtesting")
st.caption(
    "Signal nach Tages-Schluss, simulierte Ausführung am nächsten Tages-Open. "
    "Stop/Target auf Tages-OHLC; wenn beide Intraday getroffen würden, wird konservativ der Stop zuerst angenommen. "
    "Gebühren und Slippage sind enthalten. Vereinfachtes Modell, keine Garantie."
)
backtest_asset = st.selectbox("Anlage für Strategievergleich", list(ASSETS.keys()))
if st.button("Alle Strategien vergleichen"):
    comparisons = []
    curves = []
    with st.spinner("Teste Strategien mit historischen Tagesdaten …"):
        for strategy in STRATEGIES:
            result = strategy_backtest(
                ASSETS[backtest_asset], strategy, stop_pct, target_pct
            )
            if result:
                comparisons.append({
                    "Strategie": strategy,
                    "Rendite %": result["return_pct"],
                    "Endwert aus 1.000 €": result["final_value"],
                    "Trades": result["trades"],
                    "Trefferquote %": result["win_rate"],
                    "Profit-Faktor": result["profit_factor"],
                    "Max. Drawdown %": result["max_drawdown"],
                })
                curve = result["equity"].copy()
                curve["Strategie"] = strategy
                curves.append(curve)
        benchmark = buy_hold_backtest(ASSETS[backtest_asset])
    if comparisons:
        comp_df = pd.DataFrame(comparisons)
        st.dataframe(comp_df, use_container_width=True, hide_index=True)
        if curves:
            combined = pd.concat(curves, ignore_index=True)
            st.plotly_chart(
                px.line(combined, x="Index", y="Equity", color="Strategie",
                        title="Strategie-Kontoverläufe (Start 1.000 €)"),
                use_container_width=True,
            )
        if benchmark is not None:
            st.metric("Buy-and-Hold-Benchmark (5 Jahre)", f"{benchmark:+.2f} %")
        st.caption("Wichtig: Ein Backtest kann durch Datenfehler, Modellannahmen und Überanpassung irreführen.")
    else:
        st.error("Nicht genügend historische Daten für den Vergleich.")

# Performance history, exports
st.divider()
st.subheader("📜 Trading-Historie")
trade_history = get_history()
if trade_history.empty:
    st.info("Noch keine Trades gespeichert.")
else:
    preferred = [
        "id", "date", "action", "name", "quantity", "price", "total",
        "fee", "realized_pnl", "reason", "strategy",
    ]
    available = [c for c in preferred if c in trade_history.columns]
    st.dataframe(trade_history[available], use_container_width=True, hide_index=True)
    st.download_button(
        "📥 Trade-Historie als CSV",
        data=trade_history[available].to_csv(index=False).encode("utf-8-sig"),
        file_name="trading_history.csv",
        mime="text/csv",
    )

with db_conn() as con:
    snapshots = pd.read_sql_query(
        "SELECT timestamp, equity FROM equity_snapshots ORDER BY id", con
    )
if len(snapshots) >= 2:
    snapshots["equity"] = pd.to_numeric(snapshots["equity"], errors="coerce")
    st.subheader("📉 Gespeicherter Eigenkapital-Verlauf")
    st.plotly_chart(
        px.line(snapshots, x="timestamp", y="equity", title="Portfolio-Wert im Zeitverlauf"),
        use_container_width=True,
    )

st.caption(
    "COMPLETE LAB · Experimentelle Paper-Trading-Lernsoftware. "
    "Daten via yfinance/Yahoo Finance, meist Tagesdaten und ggf. verzögert. "
    "Keine Broker-Verbindung, keine Echtgeld-Orders, keine Anlageberatung."
)
