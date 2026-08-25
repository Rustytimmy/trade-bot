"""
Full Discord Trading Signal Bot
--------------------------------
Slash commands + buttons + multi-symbol watching + confidence-scored alerts.

This is a REAL Discord bot (not a webhook script) — it needs a bot token because
slash commands require a bot connection, not a one-way webhook post.

=====================================================================
SETUP (do this once)
=====================================================================
1. Go to https://discord.com/developers/applications -> New Application
2. Left sidebar -> "Bot" -> "Add Bot" -> copy the TOKEN (keep this secret, never share it)
3. Still on "Bot" page -> enable "MESSAGE CONTENT INTENT" (toggle on) -> Save
4. Left sidebar -> "OAuth2" -> "URL Generator":
   - Scopes: check "bot" AND "applications.commands"
   - Bot Permissions: check "Send Messages", "Embed Links", "Read Message History", "Use Slash Commands"
   - Copy the generated URL at the bottom, open it in your browser, pick your server, Authorize
5. In your Discord server, right-click the channel you want alerts in -> Copy Channel ID
   (if you don't see this option: User Settings -> Advanced -> enable Developer Mode)

=====================================================================
INSTALL
=====================================================================
pip install discord.py pandas numpy pandas_ta ccxt --break-system-packages

=====================================================================
CONFIGURE (environment variables — never hardcode your token in the file)
=====================================================================
Windows (cmd):
    set DISCORD_BOT_TOKEN=your_token_here
    set DISCORD_CHANNEL_ID=your_channel_id_here

Or create a .env file (see .env.example) and use python-dotenv (already wired in below).

=====================================================================
RUN
=====================================================================
python bot.py

=====================================================================
SLASH COMMANDS (once the bot is running and invited)
=====================================================================
/watchlist              - show symbols currently being scanned
/addsymbol <symbol>     - add a symbol, e.g. ETH/USDT
/removesymbol <symbol>  - remove a symbol
/setexchange <exchange> - switch exchange (bybit, kucoin, okx, binance...)
/settimeframe <tf>      - change timeframe (5m, 15m, 1h, 4h)
/status                 - show bot status, watchlist, last check time
/backtest <symbol> <timeframe> - runs a quick backtest and replies with win rate/expectancy
"""

import os
import asyncio
import sqlite3
import numpy as np
import pandas as pd
import pandas_ta as ta
import discord
from discord import app_commands
from discord.ext import tasks

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # dotenv optional — env vars can be set directly instead

BOT_TOKEN = os.getenv("DISCORD_BOT_TOKEN")
CHANNEL_ID = int(os.getenv("DISCORD_CHANNEL_ID", "0"))
DB_PATH = os.getenv("BOT_DB_PATH", "bot_trades.db")


def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS trades (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol TEXT,
            timeframe TEXT,
            entry_time TEXT,
            entry REAL,
            sl REAL,
            tp1 REAL,
            tp2 REAL,
            confidence_score INTEGER,
            confidence_label TEXT,
            leverage INTEGER DEFAULT 1,
            timeout_minutes REAL,
            status TEXT DEFAULT 'open',   -- open, tp1_hit, runner, closed_tp2, closed_be, closed_sl, closed_runner, closed_timeout
            runner_high REAL,             -- highest close seen since runner mode started (for trailing stop)
            outcome_r REAL,
            closed_time TEXT
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS settings (
            key TEXT PRIMARY KEY,
            value TEXT
        )
    """)
    conn.commit()
    conn.close()


def save_setting(key, value):
    conn = sqlite3.connect(DB_PATH)
    conn.execute("INSERT INTO settings (key, value) VALUES (?, ?) "
                 "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (key, value))
    conn.commit()
    conn.close()


def load_setting(key, default=None):
    conn = sqlite3.connect(DB_PATH)
    row = conn.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
    conn.close()
    return row[0] if row else default


def load_persisted_state():
    """Called once at startup — restores watchlist/exchange/timeframe from the DB
    if they were saved on a previous run, so a redeploy doesn't reset them."""
    watchlist_str = load_setting("watchlist")
    if watchlist_str:
        state["watchlist"] = set(watchlist_str.split(","))
    exchange = load_setting("exchange")
    if exchange:
        state["exchange"] = exchange
    timeframe = load_setting("timeframe")
    if timeframe:
        state["timeframe"] = timeframe
    market_type = load_setting("market_type")
    if market_type:
        state["market_type"] = market_type
    leverage = load_setting("leverage")
    if leverage:
        state["leverage"] = int(leverage)
    timeout_multiplier = load_setting("timeout_multiplier")
    if timeout_multiplier:
        state["timeout_multiplier"] = float(timeout_multiplier)


def persist_watchlist():
    save_setting("watchlist", ",".join(sorted(state["watchlist"])))


def log_new_trade(symbol, timeframe, entry_time, entry, sl, tp1, tp2, score, label, leverage=1, timeout_minutes=None):
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "INSERT INTO trades (symbol, timeframe, entry_time, entry, sl, tp1, tp2, confidence_score, confidence_label, leverage, timeout_minutes) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (symbol, timeframe, str(entry_time), entry, sl, tp1, tp2, score, label, leverage, timeout_minutes)
    )
    conn.commit()
    conn.close()


def get_open_trades():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    rows = conn.execute("SELECT * FROM trades WHERE status IN ('open', 'tp1_hit', 'runner')").fetchall()
    conn.close()
    return rows


def update_trade_status(trade_id, status, outcome_r=None, closed=False, runner_high=None):
    conn = sqlite3.connect(DB_PATH)
    if closed:
        conn.execute(
            "UPDATE trades SET status=?, outcome_r=?, closed_time=? WHERE id=?",
            (status, outcome_r, str(pd.Timestamp.now()), trade_id)
        )
    elif runner_high is not None:
        conn.execute("UPDATE trades SET status=?, runner_high=? WHERE id=?", (status, runner_high, trade_id))
    else:
        conn.execute("UPDATE trades SET status=? WHERE id=?", (status, trade_id))
    conn.commit()
    conn.close()


def get_performance_stats(symbol=None):
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    if symbol:
        rows = conn.execute(
            "SELECT * FROM trades WHERE status LIKE 'closed%' AND symbol=?", (symbol,)
        ).fetchall()
    else:
        rows = conn.execute("SELECT * FROM trades WHERE status LIKE 'closed%'").fetchall()
    conn.close()
    if not rows:
        return None
    results = [r["outcome_r"] for r in rows]
    wins = [r for r in results if r > 0]
    return {
        "count": len(results),
        "win_rate": len(wins) / len(results) * 100,
        "expectancy": sum(results) / len(results),
    }

# ----------------------------
# MUTABLE BOT STATE (in-memory — resets if the bot restarts)
# ----------------------------
state = {
    "watchlist": {"BTC/USDT", "ETH/USDT"},
    "exchange": "bybit",
    "timeframe": "15m",
    "market_type": "spot",   # "spot" or "futures"
    "leverage": 10,          # only meaningful when market_type == "futures"
    "timeout_multiplier": 2.0,  # time-stop deadline = avg historical duration * this multiplier
    "last_checked": None,
    "last_alerted": {},  # symbol -> last alerted candle timestamp
}


# ----------------------------
# STRATEGY ENGINE (same core logic as before)
# ----------------------------

def to_market_symbol(symbol, market_type):
    """Converts a plain 'BTC/USDT' into ccxt's unified perpetual futures notation
    'BTC/USDT:USDT' when trading futures. Leaves spot symbols untouched."""
    symbol = symbol.upper()
    if market_type == "futures" and ":" not in symbol:
        quote = symbol.split("/")[-1]
        return f"{symbol}:{quote}"
    return symbol


def load_ccxt_data(exchange_id, symbol, timeframe, limit=300, market_type="spot"):
    import ccxt
    exchange = getattr(ccxt, exchange_id)({"enableRateLimit": True})
    market_symbol = to_market_symbol(symbol, market_type)
    raw = exchange.fetch_ohlcv(market_symbol, timeframe=timeframe, limit=limit)
    df = pd.DataFrame(raw, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
    df.set_index("timestamp", inplace=True)
    return df


def add_indicators(df):
    df["ema200"] = ta.ema(df["close"], length=200)
    df["rsi"] = ta.rsi(df["close"], length=14)
    df["atr"] = ta.atr(df["high"], df["low"], df["close"], length=14)
    df["vol_avg20"] = df["volume"].rolling(20).mean()
    return df


def signal_proximity(df, rsi_dip=40, rsi_reclaim=42):
    """
    Returns a plain-language readout of where the last closed candle stands
    relative to firing a signal — so you're not just waiting blind.
    """
    row = df.iloc[-2]  # last fully closed candle, same one the strategy checks
    uptrend = row["close"] > row["ema200"]
    recent_low = df["rsi"].iloc[-6:-1].min()  # matches rolling(5) window used in generate_signals
    dipped_recently = recent_low < rsi_dip
    rsi_now = row["rsi"]

    if not uptrend:
        stage = "❌ Below EMA200 — no long setups possible until trend flips"
    elif not dipped_recently:
        stage = f"⏳ In uptrend, waiting for RSI to dip below {rsi_dip} (currently {rsi_now:.1f}, recent low {recent_low:.1f})"
    elif rsi_now < rsi_reclaim:
        gap = rsi_reclaim - rsi_now
        stage = f"🔶 RSI dipped, now reclaiming — needs {gap:.1f} more points above {rsi_reclaim} to fire (currently {rsi_now:.1f})"
    else:
        stage = "✅ Conditions met — should have just fired or is about to on next check"

    return stage


def generate_signals(df, rsi_dip=40, rsi_reclaim=42, atr_mult_sl=1.8, tp1_r=1.5, tp2_r=3.0):
    df = df.copy()
    df["uptrend"] = df["close"] > df["ema200"]
    # Lowest RSI in the 5 bars strictly before this one — how oversold the dip
    # was that this candle is reclaiming from. Excludes the current bar itself
    # (shift(1) first) so it isn't diluted by the reclaim value on signal bars.
    df["rsi_recent_low"] = df["rsi"].shift(1).rolling(5).min()
    df["rsi_was_low"] = df["rsi"].rolling(5).min() < rsi_dip
    df["rsi_cross_up"] = (df["rsi"] > rsi_reclaim) & (df["rsi"].shift(1) <= rsi_reclaim)
    df["signal"] = df["uptrend"] & df["rsi_was_low"] & df["rsi_cross_up"]

    risk = df["atr"] * atr_mult_sl
    df["entry"] = np.where(df["signal"], df["close"], np.nan)
    df["sl"] = np.where(df["signal"], df["close"] - risk, np.nan)
    df["tp1"] = np.where(df["signal"], df["close"] + risk * tp1_r, np.nan)
    df["tp2"] = np.where(df["signal"], df["close"] + risk * tp2_r, np.nan)
    return df


def confidence_score(row):
    """
    Heuristic confluence score, 0-100. This is NOT a statistically validated
    probability of winning — it's a weighted count of how many supporting
    conditions are present. Treat it as 'how clean is this setup', not
    'chance this trade wins'. Only backtesting gives you real win-rate numbers.
    """
    score = 0
    reasons = []

    # 1. Trend strength: how far above EMA200 (stronger trend = more room)
    trend_pct = (row["close"] - row["ema200"]) / row["ema200"] * 100
    trend_pts = min(max(trend_pct * 8, 0), 30)
    score += trend_pts
    if trend_pts > 15:
        reasons.append("Strong trend")

    # 2. RSI reclaim strength: how sharp the bounce off the recent oversold dip
    # was. NOT distance above the 42 line — on the exact bar a cross-up fires,
    # RSI is only ever a couple points above 42 by definition (that's what
    # "just crossed" means), so scoring off the line itself was structurally
    # near-zero on every single signal. Scoring off the recovery from the dip
    # actually reflects how clean the bounce was.
    recovery = row["rsi"] - row["rsi_recent_low"] if pd.notna(row.get("rsi_recent_low")) else 0
    rsi_pts = min(max((recovery - 3) * 2.5, 0), 25)
    score += rsi_pts
    if rsi_pts > 12:
        reasons.append("Clean RSI reclaim")

    # 3. Volume confirmation: current volume vs 20-period average
    if row["vol_avg20"] and row["vol_avg20"] > 0:
        vol_ratio = row["volume"] / row["vol_avg20"]
        vol_pts = min(max((vol_ratio - 1) * 25, 0), 25)
        score += vol_pts
        if vol_ratio > 1.3:
            reasons.append("Volume confirmation")

    # 4. ATR sanity check: penalize if volatility is extremely low (choppy/dead market)
    atr_pct = row["atr"] / row["close"] * 100
    if atr_pct > 0.15:
        score += 20
    else:
        reasons.append("Low volatility (weaker setup)")

    score = round(min(score, 100))
    if score >= 70:
        label = "High"
    elif score >= 45:
        label = "Medium"
    else:
        label = "Low"

    return score, label, reasons


def timeframe_to_minutes(tf):
    """Converts a ccxt-style timeframe string ('5m', '15m', '1h', '4h', '1d') to minutes."""
    unit = tf[-1]
    value = int(tf[:-1])
    return value * {"m": 1, "h": 60, "d": 1440}.get(unit, 1)


def format_duration(minutes):
    if minutes < 60:
        return f"{minutes:.0f}m"
    hours = minutes / 60
    if hours < 24:
        return f"{hours:.1f}h"
    return f"{hours / 24:.1f}d"


def quick_backtest(df, timeframe="15m"):
    trades = []
    bars_held_list = []
    signal_rows = df[df["signal"]].index
    for entry_time in signal_rows:
        idx = df.index.get_loc(entry_time)
        entry = df.loc[entry_time, "entry"]
        sl = df.loc[entry_time, "sl"]
        tp1 = df.loc[entry_time, "tp1"]
        tp2 = df.loc[entry_time, "tp2"]
        moved_be = False
        outcome = None
        bars_held = None
        for i in range(idx + 1, min(idx + 200, len(df))):
            bar = df.iloc[i]
            cur_sl = entry if moved_be else sl
            if bar["low"] <= cur_sl:
                outcome = "BE" if moved_be else "SL"
                bars_held = i - idx
                break
            if not moved_be and bar["high"] >= tp1:
                moved_be = True
            if moved_be and bar["high"] >= tp2:
                outcome = "TP2"
                bars_held = i - idx
                break
        if outcome is None:
            continue
        r = {"TP2": 0.5*1.5+0.5*3.0, "BE": 0.5*1.5, "SL": -1.0}[outcome]
        trades.append(r)
        bars_held_list.append(bars_held)
    if not trades:
        return None
    trades_s = pd.Series(trades)
    avg_bars = pd.Series(bars_held_list).mean()
    tf_minutes = timeframe_to_minutes(timeframe)
    return {
        "count": len(trades_s),
        "win_rate": (trades_s > 0).mean() * 100,
        "expectancy": trades_s.mean(),
        "avg_bars_held": avg_bars,
        "avg_duration_minutes": avg_bars * tf_minutes,
    }


# ----------------------------
# DISCORD BOT SETUP
# ----------------------------

intents = discord.Intents.default()
client = discord.Client(intents=intents)
tree = app_commands.CommandTree(client)


class AlertView(discord.ui.View):
    """Buttons attached to each alert message."""
    def __init__(self, symbol):
        super().__init__(timeout=None)
        self.symbol = symbol

    @discord.ui.button(label="✅ Took the trade", style=discord.ButtonStyle.success)
    async def took_trade(self, interaction: discord.Interaction, button: discord.ui.Button):
        await interaction.response.send_message(
            f"Logged — {interaction.user.mention} took the {self.symbol} signal.", ephemeral=False
        )

    @discord.ui.button(label="❌ Skipped", style=discord.ButtonStyle.secondary)
    async def skipped(self, interaction: discord.Interaction, button: discord.ui.Button):
        await interaction.response.send_message(
            f"Noted — {interaction.user.mention} skipped this one.", ephemeral=True
        )


def build_alert_embed(symbol, timeframe, row, score, label, reasons, avg_duration_minutes=None, timeout_minutes=None):
    risk = row["entry"] - row["sl"]
    rr1 = (row["tp1"] - row["entry"]) / risk
    rr2 = (row["tp2"] - row["entry"]) / risk

    color_map = {"High": 0x2ECC71, "Medium": 0xF1C40F, "Low": 0xE67E22}

    embed = discord.Embed(
        title=f"📈 LONG — {symbol} ({timeframe})",
        color=color_map[label],
    )
    embed.add_field(name="Entry", value=f"{row['entry']:.4f}", inline=True)
    embed.add_field(name="SL", value=f"{row['sl']:.4f}", inline=True)
    embed.add_field(name="Confidence", value=f"{label} ({score}/100)", inline=True)
    embed.add_field(name="TP1", value=f"{row['tp1']:.4f} ({rr1:.1f}R)", inline=True)
    embed.add_field(name="TP2", value=f"{row['tp2']:.4f} ({rr2:.1f}R)", inline=True)
    if timeout_minutes:
        embed.add_field(name="Expected time", value=f"{format_duration(timeout_minutes)} (cut loss if TP not hit by then)", inline=True)
    if state["market_type"] == "futures":
        margin_risk_pct = (risk / row["entry"]) * 100 * state["leverage"]
        embed.add_field(name=f"Margin risk @ {state['leverage']}x", value=f"~{margin_risk_pct:.1f}% of margin per trade", inline=True)
    embed.add_field(name="Rule", value="Close 50% at TP1, SL to breakeven, ride to TP2", inline=False)
    if reasons:
        embed.add_field(name="Confluence", value=", ".join(reasons), inline=False)
    footer = "Heuristic confidence score, not a guaranteed outcome. Not financial advice."
    if avg_duration_minutes:
        footer = f"Expected time = {state['timeout_multiplier']}x historical avg ({format_duration(avg_duration_minutes)}), not a promise. " + footer
    embed.set_footer(text=footer)
    return embed


# ----------------------------
# BACKGROUND SCANNING LOOP
# ----------------------------

def build_outcome_embed(trade, outcome, r_multiple):
    labels = {
        "closed_tp2": ("🎯 TP2 hit", 0x2ECC71),
        "closed_be": ("⚪ Stopped at breakeven (after TP1)", 0xF1C40F),
        "closed_sl": ("🛑 Stop loss hit", 0xE74C3C),
        "closed_timeout": ("⏰ TIME STOP — close this manually now", 0xE67E22),
    }
    title, color = labels.get(outcome, ("Trade closed", 0x95A5A6))
    embed = discord.Embed(title=f"{title} — {trade['symbol']}", color=color)
    embed.add_field(name="Entry", value=f"{trade['entry']:.4f}", inline=True)
    embed.add_field(name="Result", value=f"{r_multiple:+.2f}R", inline=True)
    embed.add_field(name="Was flagged", value=f"{trade['confidence_label']} ({trade['confidence_score']}/100)", inline=True)
    if outcome == "closed_timeout":
        embed.add_field(
            name="Action needed",
            value="Expected time window passed without hitting TP — close the position manually on your exchange. "
                  "This R value is unrealized/estimated from current price, not a confirmed exit.",
            inline=False,
        )
    return embed


async def check_open_trades(channel, symbol, df):
    """Checks any open trades for this symbol against the latest 3 candles and
    updates/closes them if SL, TP1, TP2, or the time-stop deadline was hit."""
    recent = df.iloc[-4:-1]  # last few closed candles since we last checked
    current_price = df.iloc[-2]["close"]
    now = pd.Timestamp.now()
    open_trades = [t for t in get_open_trades() if t["symbol"] == symbol]

    for trade in open_trades:
        moved_be = trade["status"] == "tp1_hit"
        closed_this_trade = False

        for _, bar in recent.iterrows():
            cur_sl = trade["entry"] if moved_be else trade["sl"]
            if bar["low"] <= cur_sl:
                outcome = "closed_be" if moved_be else "closed_sl"
                r_multiple = (0.5 * 1.5) if moved_be else -1.0
                update_trade_status(trade["id"], outcome, r_multiple, closed=True)
                await channel.send(embed=build_outcome_embed(trade, outcome, r_multiple))
                closed_this_trade = True
                break
            if not moved_be and bar["high"] >= trade["tp1"]:
                moved_be = True
                update_trade_status(trade["id"], "tp1_hit")
            if moved_be and bar["high"] >= trade["tp2"]:
                r_multiple = 0.5 * 1.5 + 0.5 * 3.0
                update_trade_status(trade["id"], "closed_tp2", r_multiple, closed=True)
                await channel.send(embed=build_outcome_embed(trade, "closed_tp2", r_multiple))
                closed_this_trade = True
                break

        # time-stop check — only if the trade wasn't just closed above and has a deadline set
        if not closed_this_trade and trade["timeout_minutes"]:
            entry_time = pd.Timestamp(trade["entry_time"])
            elapsed_minutes = (now - entry_time).total_seconds() / 60
            if elapsed_minutes >= trade["timeout_minutes"]:
                risk = trade["entry"] - trade["sl"]
                r_multiple = (current_price - trade["entry"]) / risk if risk else 0
                update_trade_status(trade["id"], "closed_timeout", r_multiple, closed=True)
                await channel.send(embed=build_outcome_embed(trade, "closed_timeout", r_multiple))


@tasks.loop(seconds=60)
async def scan_loop():
    channel = client.get_channel(CHANNEL_ID)
    if channel is None:
        print("[Warning] Channel not found — check DISCORD_CHANNEL_ID")
        return

    state["last_checked"] = pd.Timestamp.now()

    for symbol in list(state["watchlist"]):
        try:
            df = await asyncio.to_thread(load_ccxt_data, state["exchange"], symbol, state["timeframe"], market_type=state["market_type"])
            df = add_indicators(df)
            df = generate_signals(df)
            last_closed = df.iloc[-2]

            # check outcomes of any trades already open on this symbol first
            await check_open_trades(channel, symbol, df)

            if last_closed["signal"] and state["last_alerted"].get(symbol) != last_closed.name:
                score, label, reasons = confidence_score(last_closed)
                bt = quick_backtest(df, state["timeframe"])
                avg_duration = bt["avg_duration_minutes"] if bt else None
                timeout_minutes = (avg_duration * state["timeout_multiplier"]) if avg_duration else 720  # fallback: 12h
                embed = build_alert_embed(symbol, state["timeframe"], last_closed, score, label, reasons, avg_duration, timeout_minutes)
                view = AlertView(symbol)
                await channel.send(embed=embed, view=view)
                state["last_alerted"][symbol] = last_closed.name
                log_new_trade(symbol, state["timeframe"], last_closed.name,
                               last_closed["entry"], last_closed["sl"], last_closed["tp1"], last_closed["tp2"],
                               score, label, leverage=state["leverage"], timeout_minutes=timeout_minutes)
        except Exception as e:
            print(f"[Error scanning {symbol}] {type(e).__name__}: {e}")

        await asyncio.sleep(1)  # small gap between symbols to be nice to the exchange API


@scan_loop.before_loop
async def before_scan():
    await client.wait_until_ready()


# ----------------------------
# SLASH COMMANDS
# ----------------------------

@tree.command(name="watchlist", description="Show symbols currently being scanned")
async def watchlist_cmd(interaction: discord.Interaction):
    await interaction.response.send_message(
        f"Watching: {', '.join(sorted(state['watchlist']))}\n"
        f"Exchange: {state['exchange']} | Timeframe: {state['timeframe']}"
    )


@tree.command(name="addsymbol", description="Add a symbol to the watchlist, e.g. ETH/USDT")
@app_commands.describe(symbol="Symbol in EXCHANGE format, e.g. ETH/USDT")
async def addsymbol_cmd(interaction: discord.Interaction, symbol: str):
    state["watchlist"].add(symbol.upper())
    persist_watchlist()
    await interaction.response.send_message(f"Added {symbol.upper()} to the watchlist.")


@tree.command(name="removesymbol", description="Remove a symbol from the watchlist")
async def removesymbol_cmd(interaction: discord.Interaction, symbol: str):
    state["watchlist"].discard(symbol.upper())
    persist_watchlist()
    await interaction.response.send_message(f"Removed {symbol.upper()} from the watchlist.")


@tree.command(name="setexchange", description="Switch exchange (bybit, kucoin, okx, binance...)")
async def setexchange_cmd(interaction: discord.Interaction, exchange: str):
    state["exchange"] = exchange.lower()
    save_setting("exchange", exchange.lower())
    await interaction.response.send_message(f"Exchange set to {exchange.lower()}.")


@tree.command(name="settimeframe", description="Change timeframe (5m, 15m, 1h, 4h)")
async def settimeframe_cmd(interaction: discord.Interaction, timeframe: str):
    state["timeframe"] = timeframe
    save_setting("timeframe", timeframe)
    await interaction.response.send_message(f"Timeframe set to {timeframe}.")


@tree.command(name="settimeout", description="Set how many multiples of the avg historical duration before a time-stop fires")
async def settimeout_cmd(interaction: discord.Interaction, multiplier: float):
    state["timeout_multiplier"] = multiplier
    save_setting("timeout_multiplier", str(multiplier))
    await interaction.response.send_message(
        f"Time-stop set to {multiplier}x the historical average duration. "
        f"E.g. if a pair usually resolves in 2h, the deadline will be {multiplier * 2:.1f}h."
    )


@tree.command(name="setmarket", description="Switch between spot and futures")
async def setmarket_cmd(interaction: discord.Interaction, market_type: str):
    market_type = market_type.lower()
    if market_type not in ("spot", "futures"):
        await interaction.response.send_message("Must be 'spot' or 'futures'.")
        return
    state["market_type"] = market_type
    save_setting("market_type", market_type)
    await interaction.response.send_message(
        f"Market set to {market_type}." + (f" Leverage: {state['leverage']}x" if market_type == "futures" else "")
    )


@tree.command(name="setleverage", description="Set leverage used for margin-risk display (futures only)")
async def setleverage_cmd(interaction: discord.Interaction, leverage: int):
    state["leverage"] = leverage
    save_setting("leverage", str(leverage))
    await interaction.response.send_message(f"Leverage set to {leverage}x. This only affects the displayed margin-risk estimate — it doesn't place any real orders.")


@tree.command(name="watching", description="Show how close each watched symbol is to firing a signal right now")
async def watching_cmd(interaction: discord.Interaction):
    await interaction.response.defer()
    lines = []
    for symbol in sorted(state["watchlist"]):
        try:
            df = await asyncio.to_thread(load_ccxt_data, state["exchange"], symbol, state["timeframe"], market_type=state["market_type"])
            df = add_indicators(df)
            stage = signal_proximity(df)
            lines.append(f"**{symbol}**\n{stage}")
        except Exception as e:
            lines.append(f"**{symbol}**\n⚠️ Couldn't check: {type(e).__name__}")
        await asyncio.sleep(0.5)
    await interaction.followup.send(
        f"**Signal proximity — {state['timeframe']} ({state['exchange']})**\n\n" + "\n\n".join(lines)
    )


@tree.command(name="status", description="Show bot status")
async def status_cmd(interaction: discord.Interaction):
    last_check = state["last_checked"].strftime("%H:%M:%S UTC") if state["last_checked"] else "not yet"
    market_line = f"Market: {state['market_type']}"
    if state["market_type"] == "futures":
        market_line += f" ({state['leverage']}x leverage)"
    await interaction.response.send_message(
        f"🟢 Bot running\nExchange: {state['exchange']} | Timeframe: {state['timeframe']}\n"
        f"{market_line} | Time-stop: {state['timeout_multiplier']}x avg duration\n"
        f"Watchlist: {', '.join(sorted(state['watchlist']))}\n"
        f"Last check: {last_check} (server runs UTC — Nigeria/WAT is UTC+1, so this will read ~1h behind your local clock)"
    )


@tree.command(name="backtest", description="Quick backtest a symbol/timeframe with this strategy")
async def backtest_cmd(interaction: discord.Interaction, symbol: str, timeframe: str = "15m"):
    await interaction.response.defer()  # backtest may take a few seconds
    try:
        df = await asyncio.to_thread(load_ccxt_data, state["exchange"], symbol.upper(), timeframe, limit=1000, market_type=state["market_type"])
        df = add_indicators(df)
        df = generate_signals(df)
        result = quick_backtest(df, timeframe)
        if result is None:
            await interaction.followup.send(f"No trades found for {symbol.upper()} on {timeframe}. Try a longer timeframe.")
            return
        await interaction.followup.send(
            f"**Backtest — {symbol.upper()} ({timeframe}, {state['exchange']})**\n"
            f"Trades: {result['count']} | Win rate: {result['win_rate']:.1f}% | "
            f"Expectancy: {result['expectancy']:.3f}R | "
            f"Avg time to resolve: {format_duration(result['avg_duration_minutes'])}\n"
            f"_Expectancy > 0 = viable. Win rate alone doesn't tell you if it's profitable. "
            f"Duration is a historical average, not a promise for the next trade._"
        )
    except Exception as e:
        await interaction.followup.send(f"Backtest failed: {type(e).__name__}: {e}")


@tree.command(name="stats", description="Show live signal performance tracked so far (real outcomes, not backtest)")
async def stats_cmd(interaction: discord.Interaction, symbol: str = None):
    stats = get_performance_stats(symbol.upper() if symbol else None)
    if stats is None:
        await interaction.response.send_message(
            "No closed signals yet — stats build up as live alerts actually resolve (hit SL, TP1, or TP2)."
        )
        return
    scope = symbol.upper() if symbol else "all watched pairs"
    await interaction.response.send_message(
        f"**Live performance — {scope}**\n"
        f"Closed signals: {stats['count']} | Win rate: {stats['win_rate']:.1f}% | "
        f"Expectancy: {stats['expectancy']:.3f}R\n"
        f"_This is real tracked outcomes from alerts this bot sent, not a backtest. "
        f"Small sample sizes are noisy — treat early numbers as low-confidence._"
    )


@tree.command(name="livetrades", description="Show currently open (unresolved) signals being tracked")
async def livetrades_cmd(interaction: discord.Interaction):
    open_trades = get_open_trades()
    if not open_trades:
        await interaction.response.send_message("No open signals being tracked right now.")
        return
    lines = [
        f"**{t['symbol']}** — entry {t['entry']:.4f} | status: {t['status']} | flagged {t['confidence_label']}"
        for t in open_trades
    ]
    await interaction.response.send_message("**Open signals:**\n" + "\n".join(lines))


@client.event
async def on_ready():
    await tree.sync()
    print(f"[Ready] Logged in as {client.user}")
    if not scan_loop.is_running():
        scan_loop.start()


def main():
    if not BOT_TOKEN:
        raise SystemExit("DISCORD_BOT_TOKEN is not set. See the setup instructions at the top of this file.")
    if not CHANNEL_ID:
        raise SystemExit("DISCORD_CHANNEL_ID is not set. See the setup instructions at the top of this file.")
    init_db()
    load_persisted_state()
    client.run(BOT_TOKEN)


if __name__ == "__main__":
    main()
