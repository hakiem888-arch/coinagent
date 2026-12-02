"""CoinAgentX Dual-Bot Reversal Arena Engine (v7.1.2 — ADX + Perpetual Sizing + SL Guardrails).

Head-to-Head paper trading comparison on the exact same live Futures market feed:
- BOT_A: Bollinger Bands (20, 2) on closed M15 + RSI(14) & two-candle reversal on closed M5.
- BOT_B: All BOT_A conditions + ADX(14) M15 < threshold (default 30) anti-runaway-trend filter.

Shared execution & safety features (Paper Trading Only — never submits exchange orders):
- Perpetual USDT-Linear sizing: MARGIN_PCT (% Modal x Leverage), MARGIN_USD (Nominal USD x Leverage), or RISK_PCT.
- Isolated liquidation protection (CLOSED_LIQ) capped at allocated margin.
- Step-Based R-Multiple Trailing Stop (Option 1: +1.0R -> BE +0.05R, +1.5R -> +0.50R, +2.0R -> +1.20R...).
- Adaptive SL Memory Guardrails (Level 1 Post-SL Cooldown + Level 2 Auto-Mute on consecutive SL) tracked independently per bot.
- Fast parallel scan + M15 BB touch pre-filter + single-connection Supabase scan state & dashboard snapshot.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import json
import math
import os
import time
import uuid

import numpy as np
import pandas as pd
import requests

from futures.db_backend import (
    SupabaseStateSync,
    atomic_transaction,
    configured_database_url,
    configured_supabase_rest,
    connect_database,
    verify_postgres_health,
)
from futures.market import MarketError
from futures.ai_gatekeeper import (
    PostTradeAILearner,
    classify_coin_behavior,
    compute_coin_microstructure,
    compute_trade_chart_excursion,
)
from futures.provider_router import FuturesProviderRouter

APP_VERSION = "7.4.1-bbrsi-vs-ai"
BB_PERIOD = 20
BB_STD = 2.0
RSI_PERIOD = 14
RSI_OVERSOLD = 30.0
RSI_OVERBOUGHT = 70.0
ADX_PERIOD = 14
DEFAULT_ADX_MAX = 30.0
CANDLE_FETCH_LIMIT = 70
SCAN_MAX_WORKERS = 6

BOT_A_ID = "BOT_A"
BOT_B_ID = "BOT_B"
BOT_IDS = (BOT_A_ID, BOT_B_ID)
DUEL_ADX_VS_AI = "ADX_VS_AI"    # Backward-compatible constant
DUEL_BOTH_ADX = "BOTH_ADX"
DUEL_NO_ADX = "NO_ADX"
BOT_LABELS = {
    BOT_A_ID: "BOT A · BB(20, 2) + RSI(14)",
    BOT_B_ID: "BOT B · BOT A + AI",
}
BOT_SHORT_LABELS = {
    BOT_A_ID: "BOT A (BB+RSI)",
    BOT_B_ID: "BOT B (BOT A + AI)",
}

SIZING_MARGIN_PCT = "MARGIN_PCT"
SIZING_MARGIN_USD = "MARGIN_USD"
SIZING_RISK_PCT = "RISK_PCT"
VALID_SIZING_MODES = (SIZING_MARGIN_PCT, SIZING_MARGIN_USD, SIZING_RISK_PCT)

# Option 1: Step-Based R-Multiple Trailing Stop ladder: (trigger_r, lock_r)
TRAILING_STEP_LADDER = (
    (1.2, 0.10),   # Profit >= +1.2R -> geser SL ke Break-Even (+0.10R buffer fee)
    (1.8, 0.70),   # Profit >= +1.8R -> kunci +0.70R
    (2.5, 1.50),   # Profit >= +2.5R -> kunci +1.50R (aktif bila TP > 2.5R atau Open)
)


@dataclass(frozen=True)
class ScanSettings:
    symbols: int = 50
    interval_seconds: int = 60
    initial_equity: float = 1000.0
    sizing_mode: str = SIZING_MARGIN_PCT   # MARGIN_PCT | MARGIN_USD | RISK_PCT
    margin_pct: float = 5.0                # % dari modal per entry (MARGIN_PCT)
    margin_usd: float = 50.0               # Nominal USDT margin per entry (MARGIN_USD)
    risk_pct: float = 0.5                  # % risiko ke SL (RISK_PCT)
    leverage: int = 10                     # 1x - 50x Perpetual Leverage
    send_telegram: bool = True
    trailing_stop_enabled: bool = True
    tp_multiple: float = 2.0               # 2.0 = 2R, 3.0 = 3R, 4.0 = 4R, 0.0 = Open (Trailing Only)
    dual_bot_enabled: bool = True
    adx_max_threshold: float = DEFAULT_ADX_MAX  # BOT B: hanya entry jika ADX(14) M15 < threshold
    telegram_bot_scope: str = "BOTH"       # "BOTH", "BOT_A", "BOT_B"
    guardrails_enabled: bool = True        # Level 1 + Level 2 SL Memory Guardrails
    sl_cooldown_minutes: int = 60          # Level 1: Cooldown per pair setelah 1x SL/LIQ
    max_consecutive_sl: int = 2            # Level 2: Batas SL beruntun pemicu Auto-Mute
    mute_hours: int = 24                   # Level 2: Durasi Auto-Mute (jam)
    guardrail_lookback_days: int = 7       # Jendela memori riwayat SL (hari)
    sl_filter_enabled: bool = True         # Filter rentang SL awal sehat (Min - Max %)
    min_sl_pct: float = 0.25               # Tolak SL terlalu mepet (< 0.25%, rawan wick M5)
    max_sl_pct: float = 2.0                # Tolak SL terlalu lebar (> 2.0%, rawan rugi besar)
    auto_leverage_enabled: bool = True     # Turunkan leverage otomatis jika SL lebar agar anti-likuidasi
    max_sl_roe_pct: float = 30.0           # Batas maksimal loss ROE per SL (%) untuk auto-leverage (maks 65%)
    spike_ban_enabled: bool = True         # Detektor koin gorengan -> Auto-Ban 30 hari
    max_m15_spike_pct: float = 8.0         # Spike 1 candle M15 >= 8% (dalam 24 bar / 6 jam terakhir)
    max_24h_change_pct: float = 25.0       # Perubahan harga 24 jam >= +/-25%
    max_sl_7d_for_ban: int = 3             # Level 3: 3x total SL dalam 7 hari -> Auto-Ban 30 hari
    ban_days: int = 30                     # Durasi ban (default 30 hari / 1 bulan)
    btc_trend_filter_enabled: bool = True  # Wajib ikut arah tren BTC (H1 EMA20/50 + M15 EMA20)
    pair_h1_trend_enabled: bool = True     # Pair sendiri wajib searah EMA50 H1
    duel_mode: str = DUEL_ADX_VS_AI        # Backward-compatible field
    ai_gatekeeper_enabled: bool = True     # Mengaktifkan AI Post-Trade Learner (tidak memblokir sinyal)
    ai_provider: str = "GROQ"              # GROQ | OPENROUTER | AUTO
    ai_min_confidence: int = 70            # Backward-compatible field
    ai_fail_mode: str = "SKIP"             # Backward-compatible field
    bot_b_adaptive_exit: bool = True       # BOT B pakai TP & Trailing BE hasil pembelajaran AI per koin
    ai_entry_filter_enabled: bool = False  # Opsional: saring entry BOT B via AI (default False agar 0 blokir)
    ai_notify_telegram: bool = True        # Kirim ringkasan pelajaran AI setelah posisi ditutup


def normalize_bot_id(bot_id: str | None) -> str:
    val = str(bot_id or BOT_A_ID).strip().upper()
    if val in (BOT_B_ID, "B", "ADX", "BB_RSI_ADX"):
        return BOT_B_ID
    return BOT_A_ID



EMA_FAST = 20
EMA_SLOW = 50
RSI_PULLBACK_LONG_MAX = 40.0
RSI_PULLBACK_SHORT_MIN = 60.0
M15_MIN_BODY_RATIO = 0.45


def ema_series(close: pd.Series, period: int) -> pd.Series:
    values = pd.to_numeric(close, errors="coerce")
    return values.ewm(span=int(period), adjust=False, min_periods=int(period)).mean()


def evaluate_btc_trend(btc_h1: pd.DataFrame | None, btc_m15: pd.DataFrame | None) -> dict:
    """Global BTC trend filter using H1 EMA(20/50) + M15 EMA(20)."""
    base = {
        "regime": "NEUTRAL",
        "allowed_direction": None,
        "btc_close_m15": 0.0,
        "btc_ema20_m15": 0.0,
        "btc_ema20_h1": 0.0,
        "btc_ema50_h1": 0.0,
        "summary": "Data BTC H1/M15 belum cukup",
    }
    if btc_h1 is None or btc_m15 is None or len(btc_h1) < EMA_SLOW + 1 or len(btc_m15) < EMA_FAST + 1:
        return base
    h1_c = pd.to_numeric(btc_h1["close"], errors="coerce")
    m15_c = pd.to_numeric(btc_m15["close"], errors="coerce")
    ema20_h1 = float(ema_series(h1_c, EMA_FAST).iloc[-1])
    ema50_h1 = float(ema_series(h1_c, EMA_SLOW).iloc[-1])
    ema20_m15 = float(ema_series(m15_c, EMA_FAST).iloc[-1])
    close_m15 = float(m15_c.iloc[-1])
    if not all(math.isfinite(x) for x in (ema20_h1, ema50_h1, ema20_m15, close_m15)):
        return base
    if ema20_h1 > ema50_h1 and close_m15 > ema20_m15:
        return {
            "regime": "BULLISH", "allowed_direction": "LONG",
            "btc_close_m15": close_m15, "btc_ema20_m15": ema20_m15,
            "btc_ema20_h1": ema20_h1, "btc_ema50_h1": ema50_h1,
            "summary": f"🟢 BTC BULLISH (H1 EMA20>{ema50_h1:,.1f} & M15>{ema20_m15:,.1f}) → Mode LONG Saja",
        }
    if ema20_h1 < ema50_h1 and close_m15 < ema20_m15:
        return {
            "regime": "BEARISH", "allowed_direction": "SHORT",
            "btc_close_m15": close_m15, "btc_ema20_m15": ema20_m15,
            "btc_ema20_h1": ema20_h1, "btc_ema50_h1": ema50_h1,
            "summary": f"🔴 BTC BEARISH (H1 EMA20<{ema50_h1:,.1f} & M15<{ema20_m15:,.1f}) → Mode SHORT Saja",
        }
    return {
        "regime": "NEUTRAL", "allowed_direction": None,
        "btc_close_m15": close_m15, "btc_ema20_m15": ema20_m15,
        "btc_ema20_h1": ema20_h1, "btc_ema50_h1": ema50_h1,
        "summary": f"⚪ BTC SIDEWAYS/BENTROK (Close {close_m15:,.1f} · M15 EMA20 {ema20_m15:,.1f}) → Tahan Entry Baru",
    }


def check_pair_h1_trend(h1: pd.DataFrame | None, direction: str) -> tuple[bool, float, float]:
    """Verify the coin's own H1 structure aligns with trade direction (Close H1 vs EMA 50 H1)."""
    if h1 is None or len(h1) < EMA_SLOW + 1 or "close" not in h1.columns:
        return False, 0.0, 0.0
    c = pd.to_numeric(h1["close"], errors="coerce")
    close_h1 = float(c.iloc[-1])
    ema50_h1 = float(ema_series(c, EMA_SLOW).iloc[-1])
    if not (math.isfinite(close_h1) and math.isfinite(ema50_h1)):
        return False, 0.0, 0.0
    ok = (close_h1 > ema50_h1) if str(direction).upper() == "LONG" else (close_h1 < ema50_h1)
    return ok, close_h1, ema50_h1


def bollinger_bands(close: pd.Series, period: int = BB_PERIOD, deviations: float = BB_STD) -> pd.DataFrame:
    """SMA + population standard deviation; standard BB(20, 2)."""
    values = pd.to_numeric(close, errors="coerce")
    mid = values.rolling(period, min_periods=period).mean()
    std = values.rolling(period, min_periods=period).std(ddof=0)
    return pd.DataFrame({"middle": mid, "upper": mid + deviations * std, "lower": mid - deviations * std})


def rsi_wilder(close: pd.Series, period: int = RSI_PERIOD) -> pd.Series:
    """Wilder RSI(14)."""
    values = pd.to_numeric(close, errors="coerce")
    delta = values.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    result = 100.0 - 100.0 / (1.0 + rs)
    result = result.mask((avg_loss == 0) & (avg_gain > 0), 100.0)
    result = result.mask((avg_gain == 0) & (avg_loss > 0), 0.0)
    result = result.mask((avg_gain == 0) & (avg_loss == 0), 50.0)
    return result


def adx_wilder(high: pd.Series, low: pd.Series, close: pd.Series, period: int = ADX_PERIOD) -> pd.Series:
    """Wilder ADX(14) measuring trend strength (0-100) regardless of direction."""
    h = pd.to_numeric(high, errors="coerce")
    l = pd.to_numeric(low, errors="coerce")
    c = pd.to_numeric(close, errors="coerce")
    prev_h = h.shift(1)
    prev_l = l.shift(1)
    prev_c = c.shift(1)

    tr = pd.concat([(h - l).abs(), (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    up_move = h - prev_h
    down_move = prev_l - l
    plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0), up_move, 0.0), index=h.index)
    minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0), down_move, 0.0), index=h.index)

    alpha = 1.0 / float(period)
    smooth_tr = tr.ewm(alpha=alpha, adjust=False, min_periods=period).mean()
    smooth_plus = plus_dm.ewm(alpha=alpha, adjust=False, min_periods=period).mean()
    smooth_minus = minus_dm.ewm(alpha=alpha, adjust=False, min_periods=period).mean()

    safe_tr = smooth_tr.replace(0.0, np.nan)
    plus_di = 100.0 * (smooth_plus / safe_tr)
    minus_di = 100.0 * (smooth_minus / safe_tr)
    di_sum = (plus_di + minus_di).replace(0.0, np.nan)
    dx = 100.0 * (plus_di - minus_di).abs() / di_sum
    dx = dx.fillna(0.0).where(smooth_tr.notna())
    adx = dx.ewm(alpha=alpha, adjust=False, min_periods=period).mean()
    return adx.clip(lower=0.0, upper=100.0)


def compute_safe_leverage(
    entry: float,
    stop: float,
    configured_leverage: int,
    auto_leverage_enabled: bool = True,
    max_sl_roe_pct: float = 30.0,
) -> tuple[int, bool]:
    """Automatically reduce leverage when SL% is wide so SL never approaches isolated liquidation.

    Guarantees SL ROE loss <= min(max_sl_roe_pct, 65%), keeping at least a 35% safety buffer
    above isolated liquidation price.
    """
    req_lev = max(1, min(int(configured_leverage), 50))
    entry_f = float(entry)
    stop_f = float(stop)
    if not auto_leverage_enabled or entry_f <= 0:
        return req_lev, False
    sl_pct = abs(entry_f - stop_f) / entry_f * 100.0
    if not math.isfinite(sl_pct) or sl_pct <= 0:
        return req_lev, False
    cap_roe = min(max(10.0, float(max_sl_roe_pct)), 65.0)
    safe_lev = max(1, min(req_lev, int(math.floor(cap_roe / sl_pct))))
    return safe_lev, (safe_lev < req_lev)


def check_sl_range(entry: float, stop: float, settings: ScanSettings) -> tuple[bool, float, str]:
    """Validate initial SL% against configured [min_sl_pct, max_sl_pct] and anti-liquidation guard."""
    entry_f = float(entry)
    stop_f = float(stop)
    if entry_f <= 0:
        return False, 0.0, "INVALID_ENTRY"
    sl_pct = abs(entry_f - stop_f) / entry_f * 100.0
    if not math.isfinite(sl_pct) or sl_pct <= 0:
        return False, 0.0, "INVALID_SL"
    if getattr(settings, "sl_filter_enabled", True):
        min_sl = max(0.0, float(getattr(settings, "min_sl_pct", 0.25)))
        max_sl = max(0.0, float(getattr(settings, "max_sl_pct", 2.0)))
        if min_sl > 0 and sl_pct < min_sl:
            return False, sl_pct, "SL_TOO_TIGHT"
        if max_sl > 0 and sl_pct > max_sl:
            return False, sl_pct, "SL_TOO_WIDE"
    # Hard anti-liquidation guard: even if auto-leverage is off, block SL >= 70% of liquidation distance
    eff_lev, _ = compute_safe_leverage(
        entry_f,
        stop_f,
        settings.leverage,
        auto_leverage_enabled=getattr(settings, "auto_leverage_enabled", True),
        max_sl_roe_pct=getattr(settings, "max_sl_roe_pct", 30.0),
    )
    if eff_lev > 1:
        liq_dist_pct = (1.0 / eff_lev) * 0.995 * 100.0
        if sl_pct >= 0.70 * liq_dist_pct:
            return False, sl_pct, "SL_NEAR_LIQ"
    return True, sl_pct, "OK"


def calculate_position_sizing(entry: float, stop: float, available_equity: float, settings: ScanSettings) -> dict:
    """Calculate Perpetual USDT-Linear quantity, margin, notional, effective safe leverage, and SL risk."""
    entry = float(entry)
    stop = float(stop)
    equity = max(10.0, float(available_equity))
    req_lev = max(1, min(int(settings.leverage), 50))
    lev, lev_adjusted = compute_safe_leverage(
        entry,
        stop,
        req_lev,
        auto_leverage_enabled=getattr(settings, "auto_leverage_enabled", True),
        max_sl_roe_pct=getattr(settings, "max_sl_roe_pct", 30.0),
    )
    risk_distance = abs(entry - stop)
    sl_pct = (risk_distance / entry * 100.0) if entry > 0 else 0.0
    if entry <= 0 or risk_distance <= 0:
        return {
            "qty": 0.0, "margin_usdt": 0.0, "notional_usdt": 0.0, "risk_usdt": 0.0,
            "leverage": lev, "requested_leverage": req_lev, "leverage_adjusted": lev_adjusted,
            "sl_pct": sl_pct, "est_sl_roe_pct": 0.0,
        }

    mode = str(settings.sizing_mode or SIZING_MARGIN_PCT).upper()
    if mode == SIZING_MARGIN_USD:
        margin_usdt = max(1.0, min(float(settings.margin_usd), equity))
        notional_usdt = margin_usdt * lev
        qty = notional_usdt / entry
    elif mode == SIZING_MARGIN_PCT:
        pct = min(max(float(settings.margin_pct), 0.5), 100.0)
        margin_usdt = max(1.0, equity * pct / 100.0)
        notional_usdt = margin_usdt * lev
        qty = notional_usdt / entry
    else:  # SIZING_RISK_PCT
        pct = min(max(float(settings.risk_pct), 0.1), 10.0)
        target_risk = equity * pct / 100.0
        qty = min(target_risk / risk_distance, (equity * lev) / entry)
        notional_usdt = qty * entry
        margin_usdt = notional_usdt / lev

    if not math.isfinite(qty) or qty <= 0:
        return {
            "qty": 0.0, "margin_usdt": 0.0, "notional_usdt": 0.0, "risk_usdt": 0.0,
            "leverage": lev, "requested_leverage": req_lev, "leverage_adjusted": lev_adjusted,
            "sl_pct": sl_pct, "est_sl_roe_pct": 0.0,
        }

    risk_usdt = qty * risk_distance
    est_sl_roe_pct = (risk_usdt / margin_usdt * 100.0) if margin_usdt > 0 else 0.0
    return {
        "qty": qty,
        "margin_usdt": margin_usdt,
        "notional_usdt": notional_usdt,
        "risk_usdt": risk_usdt,
        "leverage": lev,
        "requested_leverage": req_lev,
        "leverage_adjusted": lev_adjusted,
        "sl_pct": sl_pct,
        "est_sl_roe_pct": est_sl_roe_pct,
    }


def trade_financials(trade: dict) -> dict:
    """Derive Perpetual margin, notional, PnL, and ROE% cleanly without extra DB columns."""
    entry = float(trade["entry"])
    qty = float(trade["quantity"])
    lev = max(1, int(trade.get("leverage") or 1))
    notional = entry * qty
    margin = notional / lev if lev > 0 else notional
    sign = 1 if trade["direction"] == "LONG" else -1
    if trade["status"] == "OPEN":
        pnl = (float(trade["mark_price"]) - entry) * qty * sign
    else:
        pnl = float(trade.get("pnl_usdt") or 0.0)
    roe_pct = (pnl / margin * 100.0) if margin > 0 else 0.0
    return {"notional_usdt": notional, "margin_usdt": margin, "pnl_usdt": pnl, "roe_pct": roe_pct}


def isolated_liquidation_price(entry: float, direction: str, leverage: int) -> float:
    """Approximate isolated-margin liquidation price (0.5% maintenance buffer)."""
    lev = max(1, int(leverage or 1))
    if lev <= 1:
        return 0.0 if direction == "LONG" else float("inf")
    move = max(0.005, (1.0 / lev) * 0.995)
    return max(0.0, entry * (1.0 - move)) if direction == "LONG" else entry * (1.0 + move)


def initial_risk_distance(trade: dict) -> float:
    """Recover original 1R price distance cleanly from risk_usdt / quantity."""
    qty = float(trade.get("quantity") or 0.0)
    risk_usdt = float(trade.get("risk_usdt") or 0.0)
    if qty > 0 and risk_usdt > 0:
        dist = risk_usdt / qty
        if math.isfinite(dist) and dist > 0:
            return dist
    return abs(float(trade["entry"]) - float(trade["stop"]))


def compute_step_trailing_lock_r(favorable_r: float, be_trigger_r: float = 1.2) -> float | None:
    """Return locked R-multiple for Step-Based Trailing Stop with configurable BE trigger R."""
    trig_be = max(1.0, float(be_trigger_r))
    if not math.isfinite(favorable_r) or favorable_r < trig_be:
        return None
    ladder = (
        (trig_be, 0.10),
        (max(trig_be + 0.5, 1.8), 0.70),
        (max(trig_be + 1.0, 2.5), 1.50),
    )
    locked = None
    for trigger_r, lock_r in ladder:
        if favorable_r >= trigger_r:
            locked = lock_r
    if favorable_r >= 3.0:
        extra_steps = int(math.floor((favorable_r - 2.5) / 0.5))
        dynamic_lock = round(1.50 + extra_steps * 0.50, 4)
        if locked is None or dynamic_lock > locked:
            locked = dynamic_lock
    return locked


def describe_trailing_state(trade: dict) -> dict:
    """Compute human-readable trailing stop state and R-multiple metrics for UI/reporting."""
    entry = float(trade["entry"])
    stop = float(trade["stop"])
    mark = float(trade["mark_price"])
    sign = 1 if trade["direction"] == "LONG" else -1
    r_dist = initial_risk_distance(trade)
    if r_dist <= 0:
        return {"initial_stop": stop, "current_r": 0.0, "locked_r": -1.0, "trail_stage": "SL Awal"}
    initial_stop = entry - sign * r_dist
    current_r = (mark - entry) * sign / r_dist
    locked_r = (stop - entry) * sign / r_dist
    if locked_r >= 0.45:
        stage = f"🔒 Kunci +{locked_r:.2f}R"
    elif locked_r >= 0.01:
        stage = f"🛡️ BE (+{locked_r:.2f}R)"
    elif locked_r >= -0.01:
        stage = "🛡️ Break-Even"
    else:
        stage = "SL Awal (-1.00R)"
    return {"initial_stop": initial_stop, "current_r": current_r, "locked_r": locked_r, "trail_stage": stage}


def is_loss_trade(trade: dict) -> bool:
    """Return True if a closed paper trade ended in Stop Loss, Liquidation, or negative PnL."""
    status = str(trade.get("status") or "").upper()
    if status in ("CLOSED_SL", "CLOSED_LIQ"):
        return True
    if status in ("CLOSED_TP", "CLOSED_TRAIL_TP", "CLOSED_BE"):
        return float(trade.get("pnl_usdt") or 0.0) < -1e-9
    return float(trade.get("pnl_usdt") or 0.0) < -1e-9


def evaluate_pair_guardrails(closed_trades: list[dict], now_ms: int, settings: ScanSettings, bot_id: str = BOT_A_ID) -> dict[str, dict]:
    """Level 1 + Level 2 Adaptive SL Memory Guardrails evaluated independently per bot."""
    if not getattr(settings, "guardrails_enabled", True) or not closed_trades:
        return {}

    bid = normalize_bot_id(bot_id)
    lookback_ms = max(1, int(getattr(settings, "guardrail_lookback_days", 7))) * 86_400_000
    cooldown_min = max(0, int(getattr(settings, "sl_cooldown_minutes", 60)))
    max_streak = max(2, int(getattr(settings, "max_consecutive_sl", 2)))
    mute_hrs = max(0, int(getattr(settings, "mute_hours", 24)))
    cutoff_ms = int(now_ms) - lookback_ms

    by_symbol: dict[str, list[tuple[int, dict]]] = {}
    for t in closed_trades:
        if str(t.get("status") or "").upper() == "OPEN":
            continue
        ts = int(t.get("closed_ms") or t.get("updated_ms") or t.get("opened_ms") or 0)
        if ts <= 0 or ts < cutoff_ms:
            continue
        sym = str(t.get("symbol") or "").upper()
        if not sym:
            continue
        by_symbol.setdefault(sym, []).append((ts, t))

    blocked: dict[str, dict] = {}
    for sym, items in by_symbol.items():
        items.sort(key=lambda x: x[0], reverse=True)
        latest_ts, latest_trade = items[0]
        if not is_loss_trade(latest_trade):
            continue

        streak = 0
        for _, tr in items:
            if is_loss_trade(tr):
                streak += 1
            else:
                break

        if streak >= max_streak and mute_hrs > 0:
            until_ms = latest_ts + mute_hrs * 3_600_000
            if int(now_ms) < until_ms:
                blocked[sym] = {
                    "bot_id": bid,
                    "symbol": sym,
                    "level": 2,
                    "reason": "AUTO_MUTE_STREAK",
                    "label": f"🔇 Auto-Mute ({streak}x SL beruntun)",
                    "consecutive_losses": streak,
                    "last_loss_ms": latest_ts,
                    "until_ms": until_ms,
                    "remaining_ms": until_ms - int(now_ms),
                    "last_status": str(latest_trade.get("status") or ""),
                    "last_pnl_usdt": float(latest_trade.get("pnl_usdt") or 0.0),
                }
                continue

        if streak >= 1 and cooldown_min > 0:
            until_ms = latest_ts + cooldown_min * 60_000
            if int(now_ms) < until_ms:
                blocked[sym] = {
                    "bot_id": bid,
                    "symbol": sym,
                    "level": 1,
                    "reason": "COOLDOWN_SL",
                    "label": f"⏳ Cooldown Pasca-SL ({cooldown_min}m)",
                    "consecutive_losses": streak,
                    "last_loss_ms": latest_ts,
                    "until_ms": until_ms,
                    "remaining_ms": until_ms - int(now_ms),
                    "last_status": str(latest_trade.get("status") or ""),
                    "last_pnl_usdt": float(latest_trade.get("pnl_usdt") or 0.0),
                }

    return blocked



def detect_gorengan_spike(
    m15: pd.DataFrame | None,
    change_24h_pct: float | None = None,
    *,
    max_m15_spike_pct: float = 8.0,
    max_24h_change_pct: float = 25.0,
    lookback_bars: int = 24,
) -> tuple[bool, str, str]:
    """Detect abnormal pump/dump or bandar spike candles before entry."""
    if change_24h_pct is not None and math.isfinite(float(change_24h_pct)):
        chg = abs(float(change_24h_pct))
        if max_24h_change_pct > 0 and chg >= float(max_24h_change_pct):
            return True, "PUMP_DUMP_24H", f"Perubahan 24j {float(change_24h_pct):+.1f}% (batas ±{float(max_24h_change_pct):g}%)"
    if m15 is not None and len(m15) > 0 and {"high", "low"}.issubset(m15.columns):
        recent = m15.tail(max(1, int(lookback_bars)))
        lows = pd.to_numeric(recent["low"], errors="coerce")
        highs = pd.to_numeric(recent["high"], errors="coerce")
        valid = (lows > 0) & (highs >= lows)
        if valid.any():
            max_spike = float((((highs[valid] - lows[valid]) / lows[valid]) * 100.0).max())
            if math.isfinite(max_spike) and max_m15_spike_pct > 0 and max_spike >= float(max_m15_spike_pct):
                return True, "SPIKE_M15", f"Spike candle M15 {max_spike:.1f}% dalam {len(recent)} bar (batas {float(max_m15_spike_pct):g}%)"
    return False, "OK", ""


def evaluate_sl_ban_candidates(
    closed_trades: list[dict],
    now_ms: int,
    *,
    max_sl_7d: int = 3,
    lookback_days: int = 7,
) -> dict[str, tuple[str, str]]:
    """Level 3 Auto-Ban: symbols with >= max_sl_7d total losses in 7d (ignores wins) OR any CLOSED_LIQ."""
    if not closed_trades:
        return {}
    cutoff_ms = int(now_ms) - max(1, int(lookback_days)) * 86_400_000
    loss_counts: dict[str, int] = {}
    liq_syms: set[str] = set()
    for t in closed_trades:
        status = str(t.get("status") or "").upper()
        if status == "OPEN":
            continue
        ts = int(t.get("closed_ms") or t.get("updated_ms") or t.get("opened_ms") or 0)
        if ts <= 0 or ts < cutoff_ms:
            continue
        sym = str(t.get("symbol") or "").upper()
        if not sym:
            continue
        if status == "CLOSED_LIQ":
            liq_syms.add(sym)
        if is_loss_trade(t):
            loss_counts[sym] = loss_counts.get(sym, 0) + 1
    out: dict[str, tuple[str, str]] = {}
    for sym in liq_syms:
        out[sym] = ("LIQ_EVENT", "Terkena likuidasi (CLOSED_LIQ)")
    thr = max(2, int(max_sl_7d))
    for sym, cnt in loss_counts.items():
        if sym not in out and cnt >= thr:
            out[sym] = ("SL_REPEAT_7D", f"{cnt}x total SL dalam {int(lookback_days)} hari (batas {thr}x)")
    return out


def detect_m15_bb_touch(m15: pd.DataFrame) -> dict | None:
    """Fast M15 outer Bollinger Band touch detector used as pre-filter to skip unnecessary M5 downloads."""
    if m15 is None or len(m15) < BB_PERIOD:
        return None
    if not {"open_time", "close_time", "open", "high", "low", "close"}.issubset(m15.columns):
        return None
    m15_work = m15.reset_index(drop=True)
    bb = bollinger_bands(m15_work["close"]).reset_index(drop=True)
    for idx in range(len(m15_work) - 1, max(-1, len(m15_work) - 3), -1):
        row, bands = m15_work.iloc[idx], bb.iloc[idx]
        low_b, up_b = float(bands.lower), float(bands.upper)
        if not (math.isfinite(low_b) and math.isfinite(up_b)):
            continue
        hit_lower = float(row.low) <= low_b
        hit_upper = float(row.high) >= up_b
        if hit_lower and hit_upper:
            return None
        if hit_lower:
            return {"direction": "LONG", "band": "LOWER", "band_value": low_b, "close_ms": int(row.close_time)}
        if hit_upper:
            return {"direction": "SHORT", "band": "UPPER", "band_value": up_b, "close_ms": int(row.close_time)}
    return None


def evaluate_reversal(
    m15: pd.DataFrame,
    m5: pd.DataFrame | None = None,
    symbol: str = "",
    tp_multiple: float = 2.0,
    m15_touch: dict | None = None,
    allowed_direction: str | None = None,
) -> dict | None:
    """BOT A (v7.1.5): M15 Trend-Aligned Pullback (BB 20,2 or EMA20 + RSI14) + Solid M15 Confirmation (no M5!)."""
    _ = (m5, m15_touch)
    if m15 is None or len(m15) < BB_PERIOD + 2:
        return None
    required = {"open_time", "close_time", "open", "high", "low", "close"}
    if not required.issubset(m15.columns):
        return None

    w = m15.reset_index(drop=True)
    bb = bollinger_bands(w["close"])
    ema20 = ema_series(w["close"], EMA_FAST)
    rsi = rsi_wilder(w["close"])

    prev = w.iloc[-2]
    curr = w.iloc[-1]
    bb_low_prev = float(bb["lower"].iloc[-2])
    bb_up_prev = float(bb["upper"].iloc[-2])
    ema20_prev = float(ema20.iloc[-2])
    rsi_prev = float(rsi.iloc[-2])
    rsi_now = float(rsi.iloc[-1])
    if not all(math.isfinite(v) for v in (bb_low_prev, bb_up_prev, ema20_prev, rsi_prev, rsi_now)):
        return None

    c_open = float(curr.open)
    c_high = float(curr.high)
    c_low = float(curr.low)
    c_close = float(curr.close)
    p_high = float(prev.high)
    p_low = float(prev.low)
    p_close = float(prev.close)
    candle_range = c_high - c_low
    body_ratio = (abs(c_close - c_open) / candle_range) if candle_range > 1e-12 else 0.0

    long_zone = (p_low <= bb_low_prev) or (p_low <= ema20_prev)
    long_rsi = (rsi_prev <= RSI_PULLBACK_LONG_MAX) and (rsi_now > rsi_prev)
    long_candle = c_close > c_open and c_close > p_close and ((c_close > p_high) or (body_ratio >= M15_MIN_BODY_RATIO))
    is_long = (allowed_direction in (None, "LONG")) and long_zone and long_rsi and long_candle

    short_zone = (p_high >= bb_up_prev) or (p_high >= ema20_prev)
    short_rsi = (rsi_prev >= RSI_PULLBACK_SHORT_MIN) and (rsi_now < rsi_prev)
    short_candle = c_close < c_open and c_close < p_close and ((c_close < p_low) or (body_ratio >= M15_MIN_BODY_RATIO))
    is_short = (allowed_direction in (None, "SHORT")) and short_zone and short_rsi and short_candle

    if is_long and is_short:
        return None
    if not is_long and not is_short:
        return None

    direction = "LONG" if is_long else "SHORT"
    tp_mult = max(0.0, float(tp_multiple))
    if direction == "LONG":
        band_label = "LOWER_BB" if p_low <= bb_low_prev else "EMA20_M15"
        band_val = bb_low_prev if p_low <= bb_low_prev else ema20_prev
        stop = min(p_low, c_low)
        risk = c_close - stop
        target = (c_close + tp_mult * risk) if tp_mult > 0 else 0.0
    else:
        band_label = "UPPER_BB" if p_high >= bb_up_prev else "EMA20_M15"
        band_val = bb_up_prev if p_high >= bb_up_prev else ema20_prev
        stop = max(p_high, c_high)
        risk = stop - c_close
        target = (c_close - tp_mult * risk) if tp_mult > 0 else 0.0

    if risk <= 0 or c_close <= 0 or (tp_mult > 0 and target <= 0):
        return None

    adx_val = None
    if len(w) >= ADX_PERIOD * 2:
        adx_last = float(adx_wilder(w["high"], w["low"], w["close"], ADX_PERIOD).iloc[-1])
        if math.isfinite(adx_last):
            adx_val = adx_last

    return {
        "bot_id": BOT_A_ID,
        "symbol": str(symbol).upper(),
        "direction": direction,
        "m15_touch_band": band_label,
        "m15_touch_close_ms": int(prev.close_time),
        "m15_band_value": float(band_val),
        "m5_close_ms": int(curr.close_time),  # Stores M15 confirmation close_time for DB compatibility
        "entry": float(c_close),
        "stop": float(stop),
        "target": float(target),
        "tp_multiple": tp_mult,
        "rsi_previous": rsi_prev,
        "rsi_current": rsi_now,
        "adx_m15": adx_val,
        "body_ratio": float(body_ratio),
        "previous_high": p_high,
        "current_high": c_high,
        "previous_low": p_low,
        "current_low": c_low,
        "previous_close": p_close,
        "current_close": c_close,
    }


def evaluate_reversal_with_adx(
    m15: pd.DataFrame,
    m5: pd.DataFrame | None = None,
    symbol: str = "",
    tp_multiple: float = 2.0,
    adx_max: float = DEFAULT_ADX_MAX,
    base_signal: dict | None = None,
    allowed_direction: str | None = None,
) -> dict | None:
    """BOT B (v7.1.5): M15 Pullback + M15 Confirmation + ADX(14) M15 < adx_max."""
    if m15 is None or len(m15) < ADX_PERIOD * 2:
        return None
    sig = (
        base_signal
        if base_signal is not None
        else evaluate_reversal(m15, m5, symbol=symbol, tp_multiple=tp_multiple, allowed_direction=allowed_direction)
    )
    if sig is None:
        return None
    adx_val = sig.get("adx_m15")
    if adx_val is None:
        w = m15.reset_index(drop=True)
        raw_adx = float(adx_wilder(w["high"], w["low"], w["close"], ADX_PERIOD).iloc[-1])
        if not math.isfinite(raw_adx):
            return None
        adx_val = raw_adx
    threshold = max(10.0, float(adx_max))
    if adx_val >= threshold:
        return None
    out = dict(sig)
    out.update(bot_id=BOT_B_ID, adx_m15=float(adx_val), adx_max=threshold)
    return out


def _compute_bot_summary_from_rows(bot_id: str, base_equity: float, trades: list[dict], signals_count: int) -> dict:
    bid = normalize_bot_id(bot_id)
    closed_trades = [t for t in trades if t["status"] != "OPEN"]
    open_trades = [t for t in trades if t["status"] == "OPEN"]

    realized = sum(float(t["pnl_usdt"] or 0.0) for t in closed_trades)
    unrealized = sum(
        (float(t["mark_price"]) - float(t["entry"])) * float(t["quantity"]) * (1 if t["direction"] == "LONG" else -1)
        for t in open_trades
    )
    equity = base_equity + realized + unrealized
    total_pnl = realized + unrealized
    roi_pct = (total_pnl / base_equity * 100.0) if base_equity > 0 else 0.0

    wins = sum(1 for t in closed_trades if float(t["pnl_usdt"] or 0.0) > 1e-9)
    losses = sum(1 for t in closed_trades if float(t["pnl_usdt"] or 0.0) < -1e-9)
    breakevens = len(closed_trades) - wins - losses
    win_rate = (wins / len(closed_trades) * 100.0) if closed_trades else 0.0

    gross_profit = sum(float(t["pnl_usdt"] or 0.0) for t in closed_trades if float(t["pnl_usdt"] or 0.0) > 0)
    gross_loss = abs(sum(float(t["pnl_usdt"] or 0.0) for t in closed_trades if float(t["pnl_usdt"] or 0.0) < 0))
    if gross_loss > 0:
        profit_factor = gross_profit / gross_loss
    elif gross_profit > 0:
        profit_factor = float("inf")
    else:
        profit_factor = 0.0

    avg_win = (gross_profit / wins) if wins > 0 else 0.0
    avg_loss = (-gross_loss / losses) if losses > 0 else 0.0

    chron_closed = sorted(closed_trades, key=lambda t: int(t.get("closed_ms") or t.get("updated_ms") or 0))
    running_eq = base_equity
    peak_eq = base_equity
    max_dd_pct = 0.0
    for t in chron_closed:
        running_eq += float(t["pnl_usdt"] or 0.0)
        if running_eq > peak_eq:
            peak_eq = running_eq
        if peak_eq > 0:
            dd = (peak_eq - running_eq) / peak_eq * 100.0
            if dd > max_dd_pct:
                max_dd_pct = dd

    return {
        "bot_id": bid,
        "label": BOT_LABELS[bid],
        "short_label": BOT_SHORT_LABELS[bid],
        "initial_equity": base_equity,
        "realized": realized,
        "unrealized": unrealized,
        "total_pnl": total_pnl,
        "roi_pct": roi_pct,
        "equity": equity,
        "active": len(open_trades),
        "closed": len(closed_trades),
        "wins": wins,
        "losses": losses,
        "breakevens": breakevens,
        "win_rate": win_rate,
        "profit_factor": profit_factor,
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "max_drawdown_pct": max_dd_pct,
        "signals_count": signals_count,
    }


def _enrich_telegram_signals(rows: list[dict], sent_only: bool = False) -> list[dict]:
    enriched = []
    for s in rows:
        alert_status = str(s.get("alert_status") or "")
        is_sent = alert_status == "Alert Telegram terkirim"
        if sent_only and not is_sent:
            continue
        entry = float(s["entry"])
        stop = float(s["stop"])
        target = float(s["target"])
        risk_dist = abs(entry - stop)
        reward_dist = abs(target - entry) if target > 0 else 0.0
        item = dict(s)
        item.update(
            sl_pct=(risk_dist / entry * 100.0) if entry > 0 else 0.0,
            tp_pct=(reward_dist / entry * 100.0) if (entry > 0 and target > 0) else 0.0,
            rr_ratio=(reward_dist / risk_dist) if (risk_dist > 0 and target > 0) else 0.0,
            delta_rsi=float(s["rsi_current"]) - float(s["rsi_previous"]),
            telegram_sent=is_sent,
        )
        enriched.append(item)
    return enriched


class SimpleStore:
    """Durable store supporting BOT_A (`simple_*`) and BOT_B (`simple_*_b`) with single-connection batching."""

    SUPABASE_REST_NAMESPACE = "SIMPLE_REVERSAL_V7"
    _SIG_KEYS = (
        "signal_id", "symbol", "direction", "m15_touch_close_ms", "m5_close_ms", "entry", "stop", "target",
        "rsi_previous", "rsi_current", "touch_band", "provider", "instrument_kind", "created_ms", "alert_status", "paper_status",
    )
    _TRADE_KEYS = (
        "signal_id", "symbol", "direction", "entry", "stop", "target", "quantity", "leverage", "risk_usdt", "status",
        "opened_ms", "updated_ms", "closed_ms", "exit_price", "pnl_usdt", "mark_price", "instrument_kind",
    )

    def __init__(self, db_path: str | Path, secret_getter=None, supabase_sync: SupabaseStateSync | None = None):
        self.db_path = Path(db_path)
        self.secret_getter = secret_getter
        self.pg_url = configured_database_url(get_secret=secret_getter)
        sb_url, sb_key = configured_supabase_rest(get_secret=secret_getter)
        if supabase_sync is not None:
            self.supabase_sync = supabase_sync
        elif not self.pg_url and sb_url and sb_key:
            self.supabase_sync = SupabaseStateSync(
                supabase_url=sb_url,
                supabase_key=sb_key,
                writer_id="simple-reversal-v7",
                enforce_single_writer=False,
            )
        else:
            self.supabase_sync = None
        self.restored_from_supabase = False
        self.last_supabase_sync_note = ""
        self._initialized_target: str | None = None
        self._defer_rest_sync = False
        self._init_schema()
        if not self.pg_url and self.supabase_sync and self.supabase_sync.enabled:
            self._restore_from_supabase_if_empty()

    @staticmethod
    def _tables_for_bot(bot_id: str) -> tuple[str, str, str]:
        bid = normalize_bot_id(bot_id)
        if bid == BOT_B_ID:
            return "simple_signals_b", "simple_paper_trades_b", "initial_equity_bot_b"
        return "simple_signals", "simple_paper_trades", "initial_equity"

    @property
    def storage_mode(self) -> str:
        if self.pg_url:
            return "SUPABASE_POSTGRES"
        if self.supabase_sync and self.supabase_sync.enabled:
            return "SUPABASE_REST_SYNC"
        return "LOCAL_SQLITE"

    @property
    def storage_label(self) -> str:
        if self.pg_url:
            return "Supabase / PostgreSQL (Permanen)"
        if self.supabase_sync and self.supabase_sync.enabled:
            return "Supabase REST Backup Sync (Permanen)"
        return "SQLite Lokal (Sementara — hilang saat reboot cloud)"

    @property
    def is_persistent_cloud(self) -> bool:
        return self.storage_mode in ("SUPABASE_POSTGRES", "SUPABASE_REST_SYNC")

    def _refresh_target_config(self) -> str:
        current_pg = configured_database_url(get_secret=self.secret_getter)
        if current_pg != self.pg_url:
            self.pg_url = current_pg
            if self.pg_url:
                self.supabase_sync = None
        return self.pg_url or f"sqlite:{self.db_path.resolve()}"

    def _raw_connect(self):
        return connect_database(self.db_path, pg_url=self.pg_url, get_secret=self.secret_getter)

    def connect(self):
        target = self._refresh_target_config()
        if self._initialized_target != target:
            self._init_schema()
        return self._raw_connect()

    @staticmethod
    def _repair_postgres_signals_table(conn, table_name: str):
        """Auto-fix legacy PostgreSQL tables where `paper_status` was created as `<prefix>_paper_status`."""
        rows = conn.execute(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_schema = 'public' AND table_name = ?",
            (table_name,),
        ).fetchall()
        cols = {str(r[0]) for r in (rows or [])}
        if cols and "paper_status" not in cols:
            legacy_col = next((c for c in sorted(cols) if c.endswith("_paper_status")), None)
            if legacy_col and legacy_col.replace("_", "").isalnum():
                conn.execute(f'ALTER TABLE public.{table_name} RENAME COLUMN "{legacy_col}" TO paper_status')
            else:
                conn.execute(f"ALTER TABLE public.{table_name} ADD COLUMN IF NOT EXISTS paper_status TEXT NOT NULL DEFAULT ''")

    def _init_schema(self):
        target = self._refresh_target_config()
        with closing(self._raw_connect()) as conn:
            for sig_tbl, trade_tbl, idx_suffix in (
                ("simple_signals", "simple_paper_trades", ""),
                ("simple_signals_b", "simple_paper_trades_b", "_b"),
            ):
                conn.execute(f"""CREATE TABLE IF NOT EXISTS {sig_tbl} (
                    signal_id TEXT PRIMARY KEY, symbol TEXT NOT NULL, direction TEXT NOT NULL,
                    m15_touch_close_ms BIGINT NOT NULL, m5_close_ms BIGINT NOT NULL,
                    entry_price DOUBLE PRECISION NOT NULL, stop_price DOUBLE PRECISION NOT NULL,
                    target_price DOUBLE PRECISION NOT NULL, rsi_previous DOUBLE PRECISION NOT NULL,
                    rsi_current DOUBLE PRECISION NOT NULL, touch_band TEXT NOT NULL,
                    provider TEXT NOT NULL, instrument_kind TEXT NOT NULL, created_ms BIGINT NOT NULL,
                    alert_status TEXT NOT NULL DEFAULT '', paper_status TEXT NOT NULL DEFAULT '',
                    UNIQUE(symbol, direction, m15_touch_close_ms, m5_close_ms))""")
                conn.execute(f"""CREATE TABLE IF NOT EXISTS {trade_tbl} (
                    signal_id TEXT PRIMARY KEY, symbol TEXT NOT NULL, direction TEXT NOT NULL,
                    entry_price DOUBLE PRECISION NOT NULL, stop_price DOUBLE PRECISION NOT NULL,
                    target_price DOUBLE PRECISION NOT NULL, quantity DOUBLE PRECISION NOT NULL,
                    leverage INTEGER NOT NULL, risk_usdt DOUBLE PRECISION NOT NULL,
                    status TEXT NOT NULL, opened_ms BIGINT NOT NULL, updated_ms BIGINT NOT NULL,
                    closed_ms BIGINT, exit_price DOUBLE PRECISION, pnl_usdt DOUBLE PRECISION NOT NULL DEFAULT 0,
                    mark_price DOUBLE PRECISION NOT NULL, instrument_kind TEXT NOT NULL)""")
                conn.execute(f"CREATE INDEX IF NOT EXISTS idx_simple_signals{idx_suffix}_created ON {sig_tbl}(created_ms)")
                conn.execute(f"CREATE INDEX IF NOT EXISTS idx_simple_trades{idx_suffix}_status ON {trade_tbl}(status)")
                if getattr(conn, "is_postgres", False):
                    self._repair_postgres_signals_table(conn, sig_tbl)
            conn.execute("""CREATE TABLE IF NOT EXISTS simple_scan_lock (
                lock_key TEXT PRIMARY KEY, owner_id TEXT NOT NULL, expires_ms BIGINT NOT NULL)""")
            conn.execute("""CREATE TABLE IF NOT EXISTS simple_scan_runs (
                run_id TEXT PRIMARY KEY, at_ms BIGINT NOT NULL, provider TEXT NOT NULL,
                instrument_kind TEXT NOT NULL, scanned INTEGER NOT NULL, signals INTEGER NOT NULL,
                failed INTEGER NOT NULL, status TEXT NOT NULL, note TEXT NOT NULL)""")
            conn.execute("CREATE TABLE IF NOT EXISTS simple_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            conn.execute("""CREATE TABLE IF NOT EXISTS simple_banned_symbols (
                symbol TEXT PRIMARY KEY, reason TEXT NOT NULL, detail TEXT NOT NULL DEFAULT '',
                banned_ms BIGINT NOT NULL, until_ms BIGINT NOT NULL, permanent INTEGER NOT NULL DEFAULT 0)""")
            conn.execute("""CREATE TABLE IF NOT EXISTS simple_coin_profiles (
                symbol TEXT PRIMARY KEY,
                total_trades INTEGER NOT NULL DEFAULT 0,
                wins INTEGER NOT NULL DEFAULT 0,
                losses INTEGER NOT NULL DEFAULT 0,
                quick_sl_count INTEGER NOT NULL DEFAULT 0,
                win_rate REAL NOT NULL DEFAULT 0,
                avg_pnl_usdt REAL NOT NULL DEFAULT 0,
                avg_wick_ratio REAL NOT NULL DEFAULT 0,
                avg_range_pct REAL NOT NULL DEFAULT 0,
                avg_max_r REAL NOT NULL DEFAULT 0,
                learned_tp_r REAL NOT NULL DEFAULT 0,
                learned_trail_be_r REAL NOT NULL DEFAULT 0,
                behavior_tag TEXT NOT NULL DEFAULT 'NEW_UNRATED',
                ai_notes TEXT NOT NULL DEFAULT '',
                updated_ms BIGINT NOT NULL DEFAULT 0)""")
            conn.commit()
            is_pg = bool(getattr(conn, "is_postgres", False))
            for col_name, pg_def, sq_def in (
                ("avg_max_r", "DOUBLE PRECISION NOT NULL DEFAULT 0", "REAL NOT NULL DEFAULT 0"),
                ("learned_tp_r", "DOUBLE PRECISION NOT NULL DEFAULT 0", "REAL NOT NULL DEFAULT 0"),
                ("learned_trail_be_r", "DOUBLE PRECISION NOT NULL DEFAULT 0", "REAL NOT NULL DEFAULT 0"),
            ):
                try:
                    if is_pg:
                        conn.execute(f"ALTER TABLE simple_coin_profiles ADD COLUMN IF NOT EXISTS {col_name} {pg_def}")
                    else:
                        conn.execute(f"ALTER TABLE simple_coin_profiles ADD COLUMN {col_name} {sq_def}")
                    conn.commit()
                except Exception:
                    try:
                        conn.rollback()
                    except Exception:
                        pass
            conn.execute("""CREATE TABLE IF NOT EXISTS simple_ai_trade_reviews (
                review_id TEXT PRIMARY KEY,
                signal_id TEXT NOT NULL,
                bot_id TEXT NOT NULL,
                symbol TEXT NOT NULL,
                direction TEXT NOT NULL,
                status TEXT NOT NULL,
                entry_price REAL NOT NULL DEFAULT 0,
                exit_price REAL NOT NULL DEFAULT 0,
                pnl_usdt REAL NOT NULL DEFAULT 0,
                realized_r REAL NOT NULL DEFAULT 0,
                peak_price_in_trade REAL NOT NULL DEFAULT 0,
                max_r_in_trade REAL NOT NULL DEFAULT 0,
                post_exit_peak_price REAL NOT NULL DEFAULT 0,
                post_exit_max_r REAL NOT NULL DEFAULT 0,
                overall_peak_price REAL NOT NULL DEFAULT 0,
                overall_max_r REAL NOT NULL DEFAULT 0,
                left_on_table_r REAL NOT NULL DEFAULT 0,
                outcome_tag TEXT NOT NULL DEFAULT '',
                recommended_tp_r REAL NOT NULL DEFAULT 2.5,
                recommended_trail_be_r REAL NOT NULL DEFAULT 1.3,
                lesson TEXT NOT NULL DEFAULT '',
                improvement_tip TEXT NOT NULL DEFAULT '',
                provider TEXT NOT NULL DEFAULT '',
                model TEXT NOT NULL DEFAULT '',
                opened_ms BIGINT NOT NULL DEFAULT 0,
                closed_ms BIGINT NOT NULL DEFAULT 0,
                reviewed_ms BIGINT NOT NULL DEFAULT 0)""")
            conn.commit()
        self._initialized_target = target

    def _export_snapshot_dict(self) -> dict:
        now_ms = int(time.time() * 1000)
        sig_keys = (
            "signal_id", "symbol", "direction", "m15_touch_close_ms", "m5_close_ms",
            "entry_price", "stop_price", "target_price", "rsi_previous", "rsi_current",
            "touch_band", "provider", "instrument_kind", "created_ms", "alert_status", "paper_status",
        )
        trade_keys = (
            "signal_id", "symbol", "direction", "entry_price", "stop_price", "target_price",
            "quantity", "leverage", "risk_usdt", "status", "opened_ms", "updated_ms",
            "closed_ms", "exit_price", "pnl_usdt", "mark_price", "instrument_kind",
        )
        run_keys = ("run_id", "at_ms", "provider", "instrument_kind", "scanned", "signals", "failed", "status", "note")
        with closing(self.connect()) as conn:
            meta_rows = conn.execute("SELECT key, value FROM simple_meta").fetchall()
            sig_a = conn.execute(
                "SELECT signal_id,symbol,direction,m15_touch_close_ms,m5_close_ms,entry_price,stop_price,target_price,"
                "rsi_previous,rsi_current,touch_band,provider,instrument_kind,created_ms,alert_status,paper_status "
                "FROM simple_signals ORDER BY created_ms DESC LIMIT 1000"
            ).fetchall()
            sig_b = conn.execute(
                "SELECT signal_id,symbol,direction,m15_touch_close_ms,m5_close_ms,entry_price,stop_price,target_price,"
                "rsi_previous,rsi_current,touch_band,provider,instrument_kind,created_ms,alert_status,paper_status "
                "FROM simple_signals_b ORDER BY created_ms DESC LIMIT 1000"
            ).fetchall()
            tr_a = conn.execute(
                "SELECT signal_id,symbol,direction,entry_price,stop_price,target_price,quantity,leverage,risk_usdt,status,"
                "opened_ms,updated_ms,closed_ms,exit_price,pnl_usdt,mark_price,instrument_kind "
                "FROM simple_paper_trades ORDER BY opened_ms DESC LIMIT 2000"
            ).fetchall()
            tr_b = conn.execute(
                "SELECT signal_id,symbol,direction,entry_price,stop_price,target_price,quantity,leverage,risk_usdt,status,"
                "opened_ms,updated_ms,closed_ms,exit_price,pnl_usdt,mark_price,instrument_kind "
                "FROM simple_paper_trades_b ORDER BY opened_ms DESC LIMIT 2000"
            ).fetchall()
            run_rows = conn.execute(
                "SELECT run_id,at_ms,provider,instrument_kind,scanned,signals,failed,status,note "
                "FROM simple_scan_runs ORDER BY at_ms DESC LIMIT 200"
            ).fetchall()
            ban_rows = conn.execute(
                "SELECT symbol,reason,detail,banned_ms,until_ms,permanent FROM simple_banned_symbols"
            ).fetchall()
            prof_rows = conn.execute(
                "SELECT symbol,total_trades,wins,losses,quick_sl_count,win_rate,avg_pnl_usdt,"
                "avg_wick_ratio,avg_range_pct,avg_max_r,learned_tp_r,learned_trail_be_r,behavior_tag,ai_notes,updated_ms "
                "FROM simple_coin_profiles"
            ).fetchall()
            rev_rows = conn.execute(
                "SELECT review_id,signal_id,bot_id,symbol,direction,status,entry_price,exit_price,pnl_usdt,realized_r,"
                "peak_price_in_trade,max_r_in_trade,post_exit_peak_price,post_exit_max_r,overall_peak_price,overall_max_r,"
                "left_on_table_r,outcome_tag,recommended_tp_r,recommended_trail_be_r,lesson,improvement_tip,provider,model,"
                "opened_ms,closed_ms,reviewed_ms FROM simple_ai_trade_reviews ORDER BY reviewed_ms DESC LIMIT 300"
            ).fetchall()
        return {
            "namespace": self.SUPABASE_REST_NAMESPACE,
            "state_updated_ms": now_ms,
            "meta": {str(k): str(v) for k, v in meta_rows},
            "signals": [dict(zip(sig_keys, r)) for r in sig_a],
            "signals_b": [dict(zip(sig_keys, r)) for r in sig_b],
            "trades": [dict(zip(trade_keys, r)) for r in tr_a],
            "trades_b": [dict(zip(trade_keys, r)) for r in tr_b],
            "runs": [dict(zip(run_keys, r)) for r in run_rows],
            "bans": [dict(zip(("symbol", "reason", "detail", "banned_ms", "until_ms", "permanent"), r)) for r in ban_rows],
            "coin_profiles": [
                dict(zip(self._PROFILE_KEYS, r))
                for r in prof_rows
            ],
            "ai_trade_reviews": [
                dict(zip(self._REVIEW_KEYS, r))
                for r in rev_rows
            ],
        }

    def _sync_to_supabase_rest(self, force: bool = False) -> bool:
        if self._defer_rest_sync and not force:
            return False
        if self.pg_url or not (self.supabase_sync and self.supabase_sync.enabled):
            return False
        try:
            snap = self._export_snapshot_dict()
            ok = self.supabase_sync.push_backup(self.SUPABASE_REST_NAMESPACE, snap)
            self.last_supabase_sync_note = (
                "Backup Supabase REST berhasil"
                if ok
                else f"Backup Supabase REST gagal: {self.supabase_sync.last_error}"
            )
            return bool(ok)
        except Exception as exc:
            self.last_supabase_sync_note = f"Backup Supabase REST error: {type(exc).__name__}: {str(exc)[:140]}"
            return False

    def _restore_from_supabase_if_empty(self) -> bool:
        if self.pg_url or not (self.supabase_sync and self.supabase_sync.enabled):
            return False
        with closing(self.connect()) as conn:
            has_any = (
                conn.execute("SELECT COUNT(*) FROM simple_paper_trades").fetchone()[0] > 0
                or conn.execute("SELECT COUNT(*) FROM simple_paper_trades_b").fetchone()[0] > 0
                or conn.execute("SELECT COUNT(*) FROM simple_signals").fetchone()[0] > 0
                or conn.execute("SELECT COUNT(*) FROM simple_signals_b").fetchone()[0] > 0
                or conn.execute("SELECT COUNT(*) FROM simple_meta").fetchone()[0] > 0
            )
        if has_any:
            return False
        row = self.supabase_sync.pull_backup(self.SUPABASE_REST_NAMESPACE)
        if not isinstance(row, dict):
            if self.supabase_sync.last_error:
                self.last_supabase_sync_note = f"Restore Supabase REST gagal: {self.supabase_sync.last_error}"
            return False
        payload = row.get("payload")
        if not isinstance(payload, dict):
            return False
        with closing(self.connect()) as conn:
            with atomic_transaction(conn):
                for k, v in (payload.get("meta") or {}).items():
                    conn.execute(
                        "INSERT INTO simple_meta(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                        (str(k), str(v)),
                    )
                for sig_tbl, sig_list in (("simple_signals", payload.get("signals") or []), ("simple_signals_b", payload.get("signals_b") or [])):
                    for s in sig_list:
                        conn.execute(
                            f"INSERT INTO {sig_tbl}(signal_id,symbol,direction,m15_touch_close_ms,m5_close_ms,entry_price,stop_price,target_price,"
                            "rsi_previous,rsi_current,touch_band,provider,instrument_kind,created_ms,alert_status,paper_status) "
                            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(signal_id) DO NOTHING",
                            (
                                s["signal_id"], s["symbol"], s["direction"], s["m15_touch_close_ms"], s["m5_close_ms"],
                                s["entry_price"], s["stop_price"], s["target_price"], s["rsi_previous"], s["rsi_current"],
                                s["touch_band"], s["provider"], s["instrument_kind"], s["created_ms"],
                                s.get("alert_status", ""), s.get("paper_status", ""),
                            ),
                        )
                for tr_tbl, tr_list in (("simple_paper_trades", payload.get("trades") or []), ("simple_paper_trades_b", payload.get("trades_b") or [])):
                    for t in tr_list:
                        conn.execute(
                            f"INSERT INTO {tr_tbl}(signal_id,symbol,direction,entry_price,stop_price,target_price,quantity,leverage,"
                            "risk_usdt,status,opened_ms,updated_ms,closed_ms,exit_price,pnl_usdt,mark_price,instrument_kind) "
                            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(signal_id) DO NOTHING",
                            (
                                t["signal_id"], t["symbol"], t["direction"], t["entry_price"], t["stop_price"],
                                t["target_price"], t["quantity"], t["leverage"], t["risk_usdt"], t["status"],
                                t["opened_ms"], t["updated_ms"], t.get("closed_ms"), t.get("exit_price"),
                                t.get("pnl_usdt", 0.0), t["mark_price"], t["instrument_kind"],
                            ),
                        )
                for r in (payload.get("runs") or []):
                    conn.execute(
                        "INSERT INTO simple_scan_runs(run_id,at_ms,provider,instrument_kind,scanned,signals,failed,status,note) "
                        "VALUES(?,?,?,?,?,?,?,?,?) ON CONFLICT(run_id) DO NOTHING",
                        (
                            r["run_id"], r["at_ms"], r["provider"], r["instrument_kind"],
                            r["scanned"], r["signals"], r["failed"], r["status"], r.get("note", ""),
                        ),
                    )
                for b in (payload.get("bans") or []):
                    conn.execute(
                        "INSERT INTO simple_banned_symbols(symbol,reason,detail,banned_ms,until_ms,permanent) "
                        "VALUES(?,?,?,?,?,?) ON CONFLICT(symbol) DO NOTHING",
                        (b["symbol"], b["reason"], b.get("detail", ""), b["banned_ms"], b["until_ms"], int(b.get("permanent", 0))),
                    )
                for p in (payload.get("coin_profiles") or []):
                    conn.execute(
                        "INSERT INTO simple_coin_profiles(symbol,total_trades,wins,losses,quick_sl_count,win_rate,"
                        "avg_pnl_usdt,avg_wick_ratio,avg_range_pct,avg_max_r,learned_tp_r,learned_trail_be_r,"
                        "behavior_tag,ai_notes,updated_ms) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(symbol) DO NOTHING",
                        (p["symbol"], int(p.get("total_trades", 0)), int(p.get("wins", 0)), int(p.get("losses", 0)),
                         int(p.get("quick_sl_count", 0)), float(p.get("win_rate", 0.0)), float(p.get("avg_pnl_usdt", 0.0)),
                         float(p.get("avg_wick_ratio", 0.0)), float(p.get("avg_range_pct", 0.0)),
                         float(p.get("avg_max_r", 0.0)), float(p.get("learned_tp_r", 0.0)), float(p.get("learned_trail_be_r", 0.0)),
                         p.get("behavior_tag", "NEW_UNRATED"), p.get("ai_notes", ""), int(p.get("updated_ms", 0))),
                    )
                for r in (payload.get("ai_trade_reviews") or []):
                    conn.execute(
                        "INSERT INTO simple_ai_trade_reviews(review_id,signal_id,bot_id,symbol,direction,status,"
                        "entry_price,exit_price,pnl_usdt,realized_r,peak_price_in_trade,max_r_in_trade,"
                        "post_exit_peak_price,post_exit_max_r,overall_peak_price,overall_max_r,left_on_table_r,"
                        "outcome_tag,recommended_tp_r,recommended_trail_be_r,lesson,improvement_tip,provider,model,"
                        "opened_ms,closed_ms,reviewed_ms) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(review_id) DO NOTHING",
                        (r["review_id"], r["signal_id"], r.get("bot_id", BOT_A_ID), r["symbol"], r["direction"], r["status"],
                         float(r.get("entry_price", 0)), float(r.get("exit_price", 0)), float(r.get("pnl_usdt", 0)),
                         float(r.get("realized_r", 0)), float(r.get("peak_price_in_trade", 0)), float(r.get("max_r_in_trade", 0)),
                         float(r.get("post_exit_peak_price", 0)), float(r.get("post_exit_max_r", 0)),
                         float(r.get("overall_peak_price", 0)), float(r.get("overall_max_r", 0)),
                         float(r.get("left_on_table_r", 0)), r.get("outcome_tag", ""),
                         float(r.get("recommended_tp_r", 2.5)), float(r.get("recommended_trail_be_r", 1.3)),
                         r.get("lesson", ""), r.get("improvement_tip", ""), r.get("provider", ""), r.get("model", ""),
                         int(r.get("opened_ms", 0)), int(r.get("closed_ms", 0)), int(r.get("reviewed_ms", 0))),
                    )
        self.restored_from_supabase = True
        total_trades = len(payload.get("trades") or []) + len(payload.get("trades_b") or [])
        total_sigs = len(payload.get("signals") or []) + len(payload.get("signals_b") or [])
        self.last_supabase_sync_note = f"Data dipulihkan dari Supabase REST ({total_trades} trade, {total_sigs} sinyal)"
        return True

    def verify_persistence_health(self) -> dict:
        if self.pg_url:
            health = verify_postgres_health(pg_url=self.pg_url, get_secret=self.secret_getter, db_path=self.db_path)
            return {
                "mode": self.storage_mode,
                "label": self.storage_label,
                "persistent": bool(health.get("ok")),
                "ok": bool(health.get("ok")),
                "detail": "Koneksi & read/write Supabase PostgreSQL terverifikasi (BOT A & BOT B aktif)."
                if health.get("ok")
                else str(health.get("error") or "Gagal memverifikasi Supabase PostgreSQL."),
            }
        if self.supabase_sync and self.supabase_sync.enabled:
            ok = self._sync_to_supabase_rest(force=True)
            return {
                "mode": self.storage_mode,
                "label": self.storage_label,
                "persistent": ok,
                "ok": ok,
                "detail": self.last_supabase_sync_note or ("Sinkronisasi Supabase REST aktif." if ok else "Gagal sinkronisasi Supabase REST."),
            }
        return {
            "mode": self.storage_mode,
            "label": self.storage_label,
            "persistent": False,
            "ok": False,
            "detail": (
                "DATABASE_URL maupun SUPABASE_URL belum terdeteksi di Secrets. "
                "Data saat ini disimpan di SQLite lokal dan akan hilang saat Streamlit Cloud reboot/update."
            ),
        }

    def save_btc_trend(self, btc_trend: dict):
        try:
            raw = json.dumps(btc_trend, ensure_ascii=False)
            with closing(self.connect()) as conn:
                conn.execute(
                    "INSERT INTO simple_meta(key,value) VALUES('last_btc_trend',?) "
                    "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                    (raw,),
                )
                conn.commit()
        except Exception:
            pass

    def get_initial_equity(self, bot_id: str = BOT_A_ID):
        _, _, meta_key = self._tables_for_bot(bot_id)
        with closing(self.connect()) as conn:
            row = conn.execute("SELECT value FROM simple_meta WHERE key=?", (meta_key,)).fetchone()
            if not row and meta_key != "initial_equity":
                row = conn.execute("SELECT value FROM simple_meta WHERE key='initial_equity'").fetchone()
        return float(row[0]) if row else None

    def set_initial_equity_if_missing(self, value: float, bot_id: str = BOT_A_ID) -> float:
        chosen = max(50.0, float(value))
        _, _, meta_key = self._tables_for_bot(bot_id)
        inserted = False
        with closing(self.connect()) as conn:
            with atomic_transaction(conn):
                row = conn.execute("SELECT value FROM simple_meta WHERE key=?", (meta_key,)).fetchone()
                if row:
                    return float(row[0])
                conn.execute(
                    "INSERT INTO simple_meta(key,value) VALUES(?,?) ON CONFLICT(key) DO NOTHING",
                    (meta_key, str(chosen)),
                )
                inserted = True
                saved = conn.execute("SELECT value FROM simple_meta WHERE key=?", (meta_key,)).fetchone()
                result = float(saved[0]) if saved else chosen
        if inserted:
            self._sync_to_supabase_rest()
        return result

    def acquire_lock(self, owner: str, now_ms: int, lease_ms: int = 120_000) -> bool:
        with closing(self.connect()) as conn:
            with atomic_transaction(conn):
                row = conn.execute("SELECT owner_id, expires_ms FROM simple_scan_lock WHERE lock_key='scan'").fetchone()
                if row and int(row[1]) > now_ms and str(row[0]) != owner:
                    return False
                conn.execute(
                    "INSERT INTO simple_scan_lock(lock_key,owner_id,expires_ms) VALUES('scan',?,?) "
                    "ON CONFLICT(lock_key) DO UPDATE SET owner_id=excluded.owner_id, expires_ms=excluded.expires_ms",
                    (owner, now_ms + lease_ms),
                )
            return True


    def _static_blacklist(self) -> tuple[str, ...]:
        raw = ""
        try:
            raw = str((self.secret_getter("BLACKLIST_SYMBOLS") if self.secret_getter else "") or os.getenv("BLACKLIST_SYMBOLS", ""))
        except Exception:
            raw = str(os.getenv("BLACKLIST_SYMBOLS", ""))
        return tuple(s.strip().upper().replace("-", "") for s in raw.split(",") if s.strip())

    def ban_symbol(self, symbol: str, reason: str, detail: str = "", *, ban_days: int = 30, now_ms: int | None = None, permanent: bool = False) -> dict:
        sym = str(symbol).strip().upper().replace("-", "")
        ts = int(now_ms if now_ms is not None else time.time() * 1000)
        until_ms = 0 if permanent else (ts + max(1, int(ban_days)) * 86_400_000)
        with closing(self.connect()) as conn:
            conn.execute(
                "INSERT INTO simple_banned_symbols(symbol,reason,detail,banned_ms,until_ms,permanent) VALUES(?,?,?,?,?,?) "
                "ON CONFLICT(symbol) DO UPDATE SET reason=excluded.reason, detail=excluded.detail, "
                "banned_ms=excluded.banned_ms, until_ms=CASE WHEN excluded.permanent=1 THEN 0 WHEN simple_banned_symbols.until_ms > excluded.until_ms THEN simple_banned_symbols.until_ms ELSE excluded.until_ms END, "
                "permanent=CASE WHEN simple_banned_symbols.permanent=1 OR excluded.permanent=1 THEN 1 ELSE 0 END",
                (sym, str(reason), str(detail)[:260], ts, until_ms, 1 if permanent else 0),
            )
            conn.commit()
        self._sync_to_supabase_rest()
        return {"symbol": sym, "reason": str(reason), "detail": str(detail), "banned_ms": ts, "until_ms": until_ms, "remaining_ms": max(0, until_ms - ts) if not permanent else 0, "permanent": bool(permanent), "source": "DATABASE"}

    def unban_symbol(self, symbol: str) -> bool:
        sym = str(symbol).strip().upper().replace("-", "")
        with closing(self.connect()) as conn:
            cur = conn.execute("DELETE FROM simple_banned_symbols WHERE symbol=?", (sym,))
            conn.commit()
            removed = getattr(cur, "rowcount", 0) > 0
        if removed:
            self._sync_to_supabase_rest()
        return removed

    def active_bans_map(self, now_ms: int | None = None) -> dict[str, dict]:
        ts = int(now_ms if now_ms is not None else time.time() * 1000)
        with closing(self.connect()) as conn:
            rows = conn.execute(
                "SELECT symbol,reason,detail,banned_ms,until_ms,permanent FROM simple_banned_symbols "
                "WHERE permanent=1 OR until_ms > ? ORDER BY banned_ms DESC", (ts,)
            ).fetchall()
        out = {}
        for sym, reason, detail, banned_ms, until_ms, perm in rows:
            s = str(sym).upper()
            out[s] = {
                "symbol": s, "reason": str(reason), "detail": str(detail),
                "banned_ms": int(banned_ms), "until_ms": int(until_ms),
                "remaining_ms": max(0, int(until_ms) - ts) if not perm else 0,
                "permanent": bool(perm), "source": "DATABASE",
            }
        for s in self._static_blacklist():
            if s and s not in out:
                out[s] = {
                    "symbol": s, "reason": "SECRET_BLACKLIST", "detail": "Blacklist permanen di Secrets/ENV",
                    "banned_ms": ts, "until_ms": 0, "remaining_ms": 0, "permanent": True, "source": "SECRETS",
                }
        return out


    _PROFILE_KEYS = (
        "symbol", "total_trades", "wins", "losses", "quick_sl_count", "win_rate",
        "avg_pnl_usdt", "avg_wick_ratio", "avg_range_pct", "avg_max_r",
        "learned_tp_r", "learned_trail_be_r", "behavior_tag", "ai_notes", "updated_ms",
    )
    _REVIEW_KEYS = (
        "review_id", "signal_id", "bot_id", "symbol", "direction", "status",
        "entry_price", "exit_price", "pnl_usdt", "realized_r",
        "peak_price_in_trade", "max_r_in_trade", "post_exit_peak_price", "post_exit_max_r",
        "overall_peak_price", "overall_max_r", "left_on_table_r",
        "outcome_tag", "recommended_tp_r", "recommended_trail_be_r",
        "lesson", "improvement_tip", "provider", "model",
        "opened_ms", "closed_ms", "reviewed_ms",
    )

    def upsert_coin_profile(
        self,
        symbol: str,
        closed_trades_for_symbol: list[dict],
        microstructure: dict | None = None,
        *,
        latest_peak_r: float | None = None,
        learned_tp_r: float | None = None,
        learned_trail_be_r: float | None = None,
        ai_notes: str = "",
        now_ms: int | None = None,
    ) -> dict:
        """Update a coin's learned behavioral profile & AI-recommended exit parameters."""
        sym = str(symbol).strip().upper()
        ts = int(now_ms if now_ms is not None else time.time() * 1000)
        seen_slots = set()
        uniq_closed = []
        for t in (closed_trades_for_symbol or []):
            if str(t.get("status") or "").upper() == "OPEN":
                continue
            slot = (int(t.get("opened_ms") or 0), str(t.get("direction") or "").upper())
            if slot in seen_slots:
                continue
            seen_slots.add(slot)
            uniq_closed.append(t)

        total = len(uniq_closed)
        wins = sum(1 for t in uniq_closed if float(t.get("pnl_usdt") or 0.0) > 1e-9)
        losses = sum(1 for t in uniq_closed if is_loss_trade(t))
        quick_sl = 0
        for t in uniq_closed:
            if is_loss_trade(t):
                dur_ms = int(t.get("closed_ms") or 0) - int(t.get("opened_ms") or 0)
                if 0 < dur_ms <= 30 * 60_000:
                    quick_sl += 1
        win_rate = (wins / total * 100.0) if total > 0 else 0.0
        avg_pnl = (sum(float(t.get("pnl_usdt") or 0.0) for t in uniq_closed) / total) if total > 0 else 0.0
        quick_sl_rate = (quick_sl / losses * 100.0) if losses > 0 else 0.0

        prev_wick, prev_rng, prev_max_r, prev_tp_r, prev_be_r, prev_notes = 0.0, 0.0, 0.0, 0.0, 0.0, ""
        with closing(self.connect()) as conn:
            row = conn.execute(
                "SELECT avg_wick_ratio, avg_range_pct, avg_max_r, learned_tp_r, learned_trail_be_r, ai_notes "
                "FROM simple_coin_profiles WHERE symbol=?",
                (sym,),
            ).fetchone()
            if row:
                prev_wick = float(row[0] or 0.0)
                prev_rng = float(row[1] or 0.0)
                prev_max_r = float(row[2] or 0.0)
                prev_tp_r = float(row[3] or 0.0)
                prev_be_r = float(row[4] or 0.0)
                prev_notes = str(row[5] or "")

            wick = float((microstructure or {}).get("avg_wick_ratio") or 0.0)
            rng_pct = float((microstructure or {}).get("avg_range_pct") or 0.0)
            if wick <= 0:
                wick = prev_wick
            elif prev_wick > 0:
                wick = round(0.6 * wick + 0.4 * prev_wick, 4)
            if rng_pct <= 0:
                rng_pct = prev_rng
            elif prev_rng > 0:
                rng_pct = round(0.6 * rng_pct + 0.4 * prev_rng, 4)

            avg_max_r = prev_max_r
            if latest_peak_r is not None and math.isfinite(float(latest_peak_r)) and float(latest_peak_r) > 0:
                pk = float(latest_peak_r)
                avg_max_r = round(0.6 * pk + 0.4 * prev_max_r, 2) if prev_max_r > 0 else round(pk, 2)

            new_tp_r = prev_tp_r
            if learned_tp_r is not None and float(learned_tp_r) > 0:
                ltp = float(learned_tp_r)
                new_tp_r = round(0.65 * ltp + 0.35 * prev_tp_r, 1) if prev_tp_r > 0 else round(ltp, 1)

            new_be_r = prev_be_r
            if learned_trail_be_r is not None and float(learned_trail_be_r) > 0:
                lbe = float(learned_trail_be_r)
                new_be_r = round(0.65 * lbe + 0.35 * prev_be_r, 1) if prev_be_r > 0 else round(lbe, 1)

            tag = classify_coin_behavior(
                total_trades=total,
                win_rate=win_rate,
                quick_sl_rate=quick_sl_rate,
                avg_wick_ratio=wick,
                avg_range_pct=rng_pct,
            )
            notes = str(ai_notes or prev_notes)[:220]
            conn.execute(
                "INSERT INTO simple_coin_profiles(symbol,total_trades,wins,losses,quick_sl_count,win_rate,"
                "avg_pnl_usdt,avg_wick_ratio,avg_range_pct,avg_max_r,learned_tp_r,learned_trail_be_r,"
                "behavior_tag,ai_notes,updated_ms) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(symbol) DO UPDATE SET "
                "total_trades=excluded.total_trades, wins=excluded.wins, losses=excluded.losses, "
                "quick_sl_count=excluded.quick_sl_count, win_rate=excluded.win_rate, avg_pnl_usdt=excluded.avg_pnl_usdt, "
                "avg_wick_ratio=excluded.avg_wick_ratio, avg_range_pct=excluded.avg_range_pct, "
                "avg_max_r=excluded.avg_max_r, learned_tp_r=excluded.learned_tp_r, learned_trail_be_r=excluded.learned_trail_be_r, "
                "behavior_tag=excluded.behavior_tag, ai_notes=excluded.ai_notes, updated_ms=excluded.updated_ms",
                (sym, total, wins, losses, quick_sl, round(win_rate, 2), round(avg_pnl, 4),
                 round(wick, 4), round(rng_pct, 4), avg_max_r, new_tp_r, new_be_r, tag, notes, ts),
            )
            conn.commit()
        return {
            "symbol": sym, "total_trades": total, "wins": wins, "losses": losses,
            "quick_sl_count": quick_sl, "quick_sl_rate": round(quick_sl_rate, 1),
            "win_rate": round(win_rate, 2), "avg_pnl_usdt": round(avg_pnl, 4),
            "avg_wick_ratio": round(wick, 4), "avg_range_pct": round(rng_pct, 4),
            "avg_max_r": avg_max_r, "learned_tp_r": new_tp_r, "learned_trail_be_r": new_be_r,
            "behavior_tag": tag, "ai_notes": notes, "updated_ms": ts,
        }

    def get_coin_profile(self, symbol: str) -> dict | None:
        sym = str(symbol).strip().upper()
        with closing(self.connect()) as conn:
            row = conn.execute(
                "SELECT symbol,total_trades,wins,losses,quick_sl_count,win_rate,avg_pnl_usdt,"
                "avg_wick_ratio,avg_range_pct,avg_max_r,learned_tp_r,learned_trail_be_r,"
                "behavior_tag,ai_notes,updated_ms FROM simple_coin_profiles WHERE symbol=?",
                (sym,),
            ).fetchone()
        if not row:
            return None
        item = dict(zip(self._PROFILE_KEYS, row))
        losses = int(item["losses"] or 0)
        item["quick_sl_rate"] = round((int(item["quick_sl_count"] or 0) / losses * 100.0), 1) if losses > 0 else 0.0
        return item

    def has_ai_trade_review(self, review_id: str) -> bool:
        with closing(self.connect()) as conn:
            row = conn.execute("SELECT 1 FROM simple_ai_trade_reviews WHERE review_id=?", (str(review_id),)).fetchone()
        return row is not None

    def record_ai_trade_review(self, review_id: str, trade: dict, rev: dict) -> bool:
        now_ms = int(time.time() * 1000)
        with closing(self.connect()) as conn:
            cur = conn.execute(
                "INSERT INTO simple_ai_trade_reviews(review_id,signal_id,bot_id,symbol,direction,status,"
                "entry_price,exit_price,pnl_usdt,realized_r,peak_price_in_trade,max_r_in_trade,"
                "post_exit_peak_price,post_exit_max_r,overall_peak_price,overall_max_r,left_on_table_r,"
                "outcome_tag,recommended_tp_r,recommended_trail_be_r,lesson,improvement_tip,provider,model,"
                "opened_ms,closed_ms,reviewed_ms) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(review_id) DO NOTHING",
                (
                    str(review_id), str(trade.get("signal_id") or ""), normalize_bot_id(trade.get("bot_id")),
                    str(trade.get("symbol") or "").upper(), str(trade.get("direction") or "").upper(),
                    str(trade.get("status") or ""), float(rev.get("entry_price") or trade.get("entry") or 0.0),
                    float(rev.get("exit_price") or trade.get("exit_price") or 0.0),
                    float(rev.get("pnl_usdt") or trade.get("pnl_usdt") or 0.0),
                    float(rev.get("realized_r") or 0.0), float(rev.get("peak_price_in_trade") or 0.0),
                    float(rev.get("max_r_in_trade") or 0.0), float(rev.get("post_exit_peak_price") or 0.0),
                    float(rev.get("post_exit_max_r") or 0.0), float(rev.get("overall_peak_price") or 0.0),
                    float(rev.get("overall_max_r") or 0.0), float(rev.get("left_on_table_r") or 0.0),
                    str(rev.get("outcome_tag") or ""), float(rev.get("recommended_tp_r") or 2.5),
                    float(rev.get("recommended_trail_be_r") or 1.3), str(rev.get("lesson") or "")[:240],
                    str(rev.get("improvement_tip") or "")[:240], str(rev.get("provider") or ""),
                    str(rev.get("model") or ""), int(trade.get("opened_ms") or 0),
                    int(trade.get("closed_ms") or now_ms), now_ms,
                ),
            )
            conn.commit()
            return getattr(cur, "rowcount", 0) > 0

    def recent_reviews_for_symbol(self, symbol: str, cutoff_ms: int) -> list[dict]:
        with closing(self.connect()) as conn:
            rows = conn.execute(
                "SELECT review_id,signal_id,bot_id,symbol,direction,status,entry_price,exit_price,pnl_usdt,realized_r,"
                "peak_price_in_trade,max_r_in_trade,post_exit_peak_price,post_exit_max_r,overall_peak_price,overall_max_r,"
                "left_on_table_r,outcome_tag,recommended_tp_r,recommended_trail_be_r,lesson,improvement_tip,provider,model,"
                "opened_ms,closed_ms,reviewed_ms FROM simple_ai_trade_reviews WHERE symbol=? AND closed_ms >= ?",
                (str(symbol).upper(), int(cutoff_ms)),
            ).fetchall()
        return [dict(zip(self._REVIEW_KEYS, r)) for r in rows]

    def update_post_exit_excursion(
        self,
        review_id: str,
        post_exit_peak_price: float,
        post_exit_max_r: float,
        overall_peak_price: float,
        overall_max_r: float,
        left_on_table_r: float,
    ) -> None:
        with closing(self.connect()) as conn:
            conn.execute(
                "UPDATE simple_ai_trade_reviews SET post_exit_peak_price=?, post_exit_max_r=?, "
                "overall_peak_price=?, overall_max_r=?, left_on_table_r=? WHERE review_id=?",
                (
                    float(post_exit_peak_price), float(post_exit_max_r),
                    float(overall_peak_price), float(overall_max_r), float(left_on_table_r), str(review_id),
                ),
            )
            conn.commit()

    def release_lock(self, owner: str):
        with closing(self.connect()) as conn:
            conn.execute("DELETE FROM simple_scan_lock WHERE lock_key='scan' AND owner_id=?", (owner,))
            conn.commit()

    def load_scan_state(self, fallback_initial: float) -> dict:
        """Load open trades, recent closed trades (for Level 1+2 guardrails), and realized equity for BOTH bots in ONE DB connection."""
        active_by_bot = {BOT_A_ID: {}, BOT_B_ID: {}}
        closed_by_bot = {BOT_A_ID: [], BOT_B_ID: []}
        equity_by_bot = {BOT_A_ID: float(fallback_initial), BOT_B_ID: float(fallback_initial)}
        with closing(self.connect()) as conn:
            meta_rows = conn.execute("SELECT key, value FROM simple_meta").fetchall()
            meta = {str(k): str(v) for k, v in meta_rows}
            base_a = float(meta.get("initial_equity") or fallback_initial)
            base_b = float(meta.get("initial_equity_bot_b") or base_a)
            bases = {BOT_A_ID: base_a, BOT_B_ID: base_b}

            for bid, trade_tbl in ((BOT_A_ID, "simple_paper_trades"), (BOT_B_ID, "simple_paper_trades_b")):
                row_pnl = conn.execute(
                    f"SELECT COALESCE(SUM(pnl_usdt), 0) FROM {trade_tbl} WHERE status != 'OPEN'"
                ).fetchone()
                realized = float(row_pnl[0] or 0.0) if row_pnl else 0.0
                equity_by_bot[bid] = max(10.0, bases[bid] + realized)

                open_rows = conn.execute(
                    "SELECT signal_id,symbol,direction,entry_price,stop_price,target_price,quantity,leverage,risk_usdt,status,"
                    "opened_ms,updated_ms,closed_ms,exit_price,pnl_usdt,mark_price,instrument_kind "
                    f"FROM {trade_tbl} WHERE status='OPEN' ORDER BY opened_ms"
                ).fetchall()
                for row in open_rows:
                    item = dict(zip(self._TRADE_KEYS, row))
                    item["bot_id"] = bid
                    active_by_bot[bid][item["symbol"]] = item

                closed_rows = conn.execute(
                    "SELECT signal_id,symbol,direction,entry_price,stop_price,target_price,quantity,leverage,risk_usdt,status,"
                    "opened_ms,updated_ms,closed_ms,exit_price,pnl_usdt,mark_price,instrument_kind "
                    f"FROM {trade_tbl} WHERE status != 'OPEN' ORDER BY updated_ms DESC LIMIT 500"
                ).fetchall()
                closed_by_bot[bid] = [dict(zip(self._TRADE_KEYS, row), bot_id=bid) for row in closed_rows]

        now_ts = int(time.time() * 1000)
        with closing(self.connect()) as conn_b:
            ban_rows = conn_b.execute(
                "SELECT symbol,reason,detail,banned_ms,until_ms,permanent FROM simple_banned_symbols "
                "WHERE permanent=1 OR until_ms > ?", (now_ts,)
            ).fetchall()
        active_bans = {}
        for sym, reason, detail, banned_ms, until_ms, perm in ban_rows:
            s = str(sym).upper()
            active_bans[s] = {
                "symbol": s, "reason": str(reason), "detail": str(detail),
                "banned_ms": int(banned_ms), "until_ms": int(until_ms),
                "remaining_ms": max(0, int(until_ms) - now_ts) if not perm else 0,
                "permanent": bool(perm), "source": "DATABASE",
            }
        for s in self._static_blacklist():
            if s and s not in active_bans:
                active_bans[s] = {
                    "symbol": s, "reason": "SECRET_BLACKLIST", "detail": "Blacklist permanen di Secrets/ENV",
                    "banned_ms": now_ts, "until_ms": 0, "remaining_ms": 0, "permanent": True, "source": "SECRETS",
                }
        return {
            "active_by_bot": active_by_bot,
            "closed_by_bot": closed_by_bot,
            "equity_by_bot": equity_by_bot,
            "active_bans": active_bans,
        }

    def active_trades_by_bot(self) -> dict[str, dict[str, dict]]:
        return self.load_scan_state(1000.0)["active_by_bot"]

    def active_trades(self, bot_id: str = BOT_A_ID) -> list[dict]:
        by_bot = self.active_trades_by_bot()
        if str(bot_id).upper() == "ALL":
            rows = list(by_bot[BOT_A_ID].values()) + list(by_bot[BOT_B_ID].values())
            rows.sort(key=lambda r: int(r["opened_ms"]))
            return rows
        return list(by_bot[normalize_bot_id(bot_id)].values())

    def add_signal(
        self,
        signal: dict,
        provider: str,
        instrument_kind: str,
        settings: ScanSettings,
        bot_id: str | None = None,
        current_equity: float | None = None,
    ) -> tuple[bool, str, dict]:
        bid = normalize_bot_id(bot_id or signal.get("bot_id"))
        sig_tbl, trade_tbl, _ = self._tables_for_bot(bid)
        created_ms = int(time.time() * 1000)
        sid_prefix = "" if bid == BOT_A_ID else f"{bid}|"
        sid_src = f"{sid_prefix}{signal['symbol']}|{signal['direction']}|{signal['m15_touch_close_ms']}|{signal['m5_close_ms']}"
        signal_id = sha256(sid_src.encode()).hexdigest()[:24]
        entry, stop, target = signal["entry"], signal["stop"], signal["target"]
        avail_eq = (
            float(current_equity)
            if current_equity is not None
            else self.set_initial_equity_if_missing(settings.initial_equity, bot_id=bid)
        )
        sizing = calculate_position_sizing(entry, stop, avail_eq, settings)
        if sizing["qty"] <= 0:
            return False, "Invalid stop distance or quantity", sizing
        with closing(self.connect()) as conn:
            with atomic_transaction(conn):
                existing = conn.execute(f"SELECT signal_id FROM {sig_tbl} WHERE signal_id=?", (signal_id,)).fetchone()
                if existing:
                    return False, signal_id, sizing
                conn.execute(
                    f"INSERT INTO {sig_tbl}(signal_id,symbol,direction,m15_touch_close_ms,m5_close_ms,entry_price,stop_price,target_price,"
                    "rsi_previous,rsi_current,touch_band,provider,instrument_kind,created_ms,alert_status,paper_status) "
                    "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (signal_id, signal["symbol"], signal["direction"], signal["m15_touch_close_ms"], signal["m5_close_ms"],
                     entry, stop, target, signal["rsi_previous"], signal["rsi_current"], signal["m15_touch_band"],
                     provider, instrument_kind, created_ms, "NOT_SENT", "SIGNAL_RECORDED"),
                )
                active = conn.execute(
                    f"SELECT signal_id FROM {trade_tbl} WHERE symbol=? AND status='OPEN'", (signal["symbol"],)
                ).fetchone()
                if not active:
                    conn.execute(
                        f"INSERT INTO {trade_tbl}(signal_id,symbol,direction,entry_price,stop_price,target_price,quantity,leverage,"
                        "risk_usdt,status,opened_ms,updated_ms,closed_ms,exit_price,pnl_usdt,mark_price,instrument_kind) "
                        "VALUES(?,?,?,?,?,?,?,?,?,'OPEN',?,?,NULL,NULL,0,?,?)",
                        (signal_id, signal["symbol"], signal["direction"], entry, stop, target, sizing["qty"],
                         sizing["leverage"], sizing["risk_usdt"], signal["m5_close_ms"], signal["m5_close_ms"],
                         entry, instrument_kind),
                    )
                    conn.execute(f"UPDATE {sig_tbl} SET paper_status='PAPER_OPEN' WHERE signal_id=?", (signal_id,))
                else:
                    conn.execute(f"UPDATE {sig_tbl} SET paper_status='SKIPPED_PAIR_ALREADY_OPEN' WHERE signal_id=?", (signal_id,))
        self._sync_to_supabase_rest()
        return True, signal_id, sizing

    def update_alert_status(self, signal_id: str, status: str, bot_id: str = BOT_A_ID):
        sig_tbl, _, _ = self._tables_for_bot(bot_id)
        with closing(self.connect()) as conn:
            conn.execute(f"UPDATE {sig_tbl} SET alert_status=? WHERE signal_id=?", (str(status)[:220], signal_id))
            conn.commit()
        self._sync_to_supabase_rest()

    def update_trade(self, trade: dict, bot_id: str | None = None):
        bid = normalize_bot_id(bot_id or trade.get("bot_id"))
        _, trade_tbl, _ = self._tables_for_bot(bid)
        with closing(self.connect()) as conn:
            conn.execute(
                f"UPDATE {trade_tbl} SET stop_price=?,status=?,updated_ms=?,closed_ms=?,exit_price=?,pnl_usdt=?,mark_price=? WHERE signal_id=?",
                (trade["stop"], trade["status"], trade["updated_ms"], trade.get("closed_ms"), trade.get("exit_price"),
                 trade.get("pnl_usdt", 0.0), trade["mark_price"], trade["signal_id"]),
            )
            conn.commit()
        self._sync_to_supabase_rest()

    def latest_signals(self, limit: int = 100, bot_id: str = BOT_A_ID) -> list[dict]:
        if str(bot_id).upper() == "ALL":
            with closing(self.connect()) as conn:
                out = []
                for bid, sig_tbl in ((BOT_A_ID, "simple_signals"), (BOT_B_ID, "simple_signals_b")):
                    rows = conn.execute(
                        "SELECT signal_id,symbol,direction,m15_touch_close_ms,m5_close_ms,entry_price,stop_price,target_price,"
                        "rsi_previous,rsi_current,touch_band,provider,instrument_kind,created_ms,alert_status,paper_status "
                        f"FROM {sig_tbl} ORDER BY created_ms DESC LIMIT ?", (int(limit),)
                    ).fetchall()
                    out.extend(dict(zip(self._SIG_KEYS, row), bot_id=bid) for row in rows)
            out.sort(key=lambda r: (int(r["created_ms"]), r["bot_id"]), reverse=True)
            return out[:int(limit)]
        bid = normalize_bot_id(bot_id)
        sig_tbl, _, _ = self._tables_for_bot(bid)
        with closing(self.connect()) as conn:
            rows = conn.execute(
                "SELECT signal_id,symbol,direction,m15_touch_close_ms,m5_close_ms,entry_price,stop_price,target_price,"
                "rsi_previous,rsi_current,touch_band,provider,instrument_kind,created_ms,alert_status,paper_status "
                f"FROM {sig_tbl} ORDER BY created_ms DESC LIMIT ?", (int(limit),)
            ).fetchall()
        return [dict(zip(self._SIG_KEYS, row), bot_id=bid) for row in rows]

    def latest_telegram_signals(self, limit: int = 100, sent_only: bool = False, bot_id: str = "ALL") -> list[dict]:
        return _enrich_telegram_signals(self.latest_signals(limit=max(int(limit), 1), bot_id=bot_id), sent_only=sent_only)

    def paper_trades(self, limit: int = 100, bot_id: str = BOT_A_ID) -> list[dict]:
        if str(bot_id).upper() == "ALL":
            with closing(self.connect()) as conn:
                out = []
                for bid, trade_tbl in ((BOT_A_ID, "simple_paper_trades"), (BOT_B_ID, "simple_paper_trades_b")):
                    rows = conn.execute(
                        "SELECT signal_id,symbol,direction,entry_price,stop_price,target_price,quantity,leverage,risk_usdt,status,"
                        "opened_ms,updated_ms,closed_ms,exit_price,pnl_usdt,mark_price,instrument_kind "
                        f"FROM {trade_tbl} ORDER BY opened_ms DESC LIMIT ?", (int(limit),)
                    ).fetchall()
                    out.extend(dict(zip(self._TRADE_KEYS, row), bot_id=bid) for row in rows)
            out.sort(key=lambda r: (int(r["opened_ms"]), r["bot_id"]), reverse=True)
            return out[:int(limit)]
        bid = normalize_bot_id(bot_id)
        _, trade_tbl, _ = self._tables_for_bot(bid)
        with closing(self.connect()) as conn:
            rows = conn.execute(
                "SELECT signal_id,symbol,direction,entry_price,stop_price,target_price,quantity,leverage,risk_usdt,status,"
                "opened_ms,updated_ms,closed_ms,exit_price,pnl_usdt,mark_price,instrument_kind "
                f"FROM {trade_tbl} ORDER BY opened_ms DESC LIMIT ?", (int(limit),)
            ).fetchall()
        return [dict(zip(self._TRADE_KEYS, row), bot_id=bid) for row in rows]

    def record_run(self, provider, instrument_kind, scanned, signals, failed, status, note=""):
        with closing(self.connect()) as conn:
            conn.execute(
                "INSERT INTO simple_scan_runs(run_id,at_ms,provider,instrument_kind,scanned,signals,failed,status,note) VALUES(?,?,?,?,?,?,?,?,?)",
                (uuid.uuid4().hex, int(time.time() * 1000), str(provider), str(instrument_kind), int(scanned), int(signals),
                 int(failed), str(status), str(note)[:500]),
            )
            conn.commit()
        self._sync_to_supabase_rest(force=True)

    def latest_run(self):
        with closing(self.connect()) as conn:
            row = conn.execute(
                "SELECT at_ms,provider,instrument_kind,scanned,signals,failed,status,note FROM simple_scan_runs ORDER BY at_ms DESC LIMIT 1"
            ).fetchone()
        if not row:
            return None
        return dict(zip(["at_ms", "provider", "instrument_kind", "scanned", "signals", "failed", "status", "note"], row))

    def dashboard_snapshot(self, initial_equity: float, signal_limit: int = 250) -> dict:
        """Fetch ALL data needed by Streamlit UI for BOT A & BOT B in ONE single database connection."""
        with closing(self.connect()) as conn:
            meta_rows = conn.execute("SELECT key, value FROM simple_meta").fetchall()
            meta = {str(k): str(v) for k, v in meta_rows}
            run_row = conn.execute(
                "SELECT at_ms,provider,instrument_kind,scanned,signals,failed,status,note "
                "FROM simple_scan_runs ORDER BY at_ms DESC LIMIT 1"
            ).fetchone()
            sig_a_rows = conn.execute(
                "SELECT signal_id,symbol,direction,m15_touch_close_ms,m5_close_ms,entry_price,stop_price,target_price,"
                "rsi_previous,rsi_current,touch_band,provider,instrument_kind,created_ms,alert_status,paper_status "
                "FROM simple_signals ORDER BY created_ms DESC LIMIT ?", (int(signal_limit),)
            ).fetchall()
            sig_b_rows = conn.execute(
                "SELECT signal_id,symbol,direction,m15_touch_close_ms,m5_close_ms,entry_price,stop_price,target_price,"
                "rsi_previous,rsi_current,touch_band,provider,instrument_kind,created_ms,alert_status,paper_status "
                "FROM simple_signals_b ORDER BY created_ms DESC LIMIT ?", (int(signal_limit),)
            ).fetchall()
            sig_a_cnt = int(conn.execute("SELECT COUNT(*) FROM simple_signals").fetchone()[0])
            sig_b_cnt = int(conn.execute("SELECT COUNT(*) FROM simple_signals_b").fetchone()[0])
            tr_a_rows = conn.execute(
                "SELECT signal_id,symbol,direction,entry_price,stop_price,target_price,quantity,leverage,risk_usdt,status,"
                "opened_ms,updated_ms,closed_ms,exit_price,pnl_usdt,mark_price,instrument_kind "
                "FROM simple_paper_trades ORDER BY opened_ms DESC LIMIT 5000"
            ).fetchall()
            tr_b_rows = conn.execute(
                "SELECT signal_id,symbol,direction,entry_price,stop_price,target_price,quantity,leverage,risk_usdt,status,"
                "opened_ms,updated_ms,closed_ms,exit_price,pnl_usdt,mark_price,instrument_kind "
                "FROM simple_paper_trades_b ORDER BY opened_ms DESC LIMIT 5000"
            ).fetchall()
            now_ts = int(time.time() * 1000)
            ban_rows = conn.execute(
                "SELECT symbol,reason,detail,banned_ms,until_ms,permanent FROM simple_banned_symbols "
                "WHERE permanent=1 OR until_ms > ? ORDER BY banned_ms DESC", (now_ts,)
            ).fetchall()
            prof_rows = conn.execute(
                "SELECT symbol,total_trades,wins,losses,quick_sl_count,win_rate,avg_pnl_usdt,"
                "avg_wick_ratio,avg_range_pct,avg_max_r,learned_tp_r,learned_trail_be_r,behavior_tag,ai_notes,updated_ms "
                "FROM simple_coin_profiles ORDER BY total_trades DESC, updated_ms DESC LIMIT 120"
            ).fetchall()
            rev_rows = conn.execute(
                "SELECT review_id,signal_id,bot_id,symbol,direction,status,entry_price,exit_price,pnl_usdt,realized_r,"
                "peak_price_in_trade,max_r_in_trade,post_exit_peak_price,post_exit_max_r,overall_peak_price,overall_max_r,"
                "left_on_table_r,outcome_tag,recommended_tp_r,recommended_trail_be_r,lesson,improvement_tip,provider,model,"
                "opened_ms,closed_ms,reviewed_ms FROM simple_ai_trade_reviews ORDER BY closed_ms DESC LIMIT 150"
            ).fetchall()

        eq_a = float(meta.get("initial_equity") or initial_equity)
        eq_b = float(meta.get("initial_equity_bot_b") or eq_a)
        signals_a = [dict(zip(self._SIG_KEYS, r), bot_id=BOT_A_ID) for r in sig_a_rows]
        signals_b = [dict(zip(self._SIG_KEYS, r), bot_id=BOT_B_ID) for r in sig_b_rows]
        all_signals = sorted(signals_a + signals_b, key=lambda r: (int(r["created_ms"]), r["bot_id"]), reverse=True)[:int(signal_limit)]
        trades_a = [dict(zip(self._TRADE_KEYS, r), bot_id=BOT_A_ID) for r in tr_a_rows]
        trades_b = [dict(zip(self._TRADE_KEYS, r), bot_id=BOT_B_ID) for r in tr_b_rows]
        all_trades = sorted(trades_a + trades_b, key=lambda r: (int(r["opened_ms"]), r["bot_id"]), reverse=True)

        sum_a = _compute_bot_summary_from_rows(BOT_A_ID, eq_a, trades_a, sig_a_cnt)
        sum_b = _compute_bot_summary_from_rows(BOT_B_ID, eq_b, trades_b, sig_b_cnt)
        diff_usdt = sum_a["total_pnl"] - sum_b["total_pnl"]
        leader = "TIE" if abs(diff_usdt) < 1e-6 else (BOT_A_ID if diff_usdt > 0 else BOT_B_ID)
        arena = {
            "bot_a": sum_a,
            "bot_b": sum_b,
            "leader": leader,
            "lead_usdt": abs(diff_usdt),
            "lead_pct": abs(sum_a["roi_pct"] - sum_b["roi_pct"]),
            "filtered_by_adx": max(0, sig_a_cnt - sig_b_cnt),
        }
        latest_run = (
            dict(zip(["at_ms", "provider", "instrument_kind", "scanned", "signals", "failed", "status", "note"], run_row))
            if run_row
            else None
        )
        last_btc_trend = {}
        if meta.get("last_btc_trend"):
            try:
                last_btc_trend = json.loads(meta["last_btc_trend"])
            except Exception:
                last_btc_trend = {}
        return {
            "latest_run": latest_run,
            "btc_trend": last_btc_trend,
            "saved_equity_a": float(meta["initial_equity"]) if "initial_equity" in meta else None,
            "arena": arena,
            "telegram_signals": _enrich_telegram_signals(all_signals, sent_only=False),
            "active_trades": [t for t in all_trades if t["status"] == "OPEN"],
            "closed_trades": [t for t in all_trades if t["status"] != "OPEN"],
            "trades_a": trades_a,
            "trades_b": trades_b,
            "coin_profiles": [
                {
                    **dict(zip(self._PROFILE_KEYS, r)),
                    "quick_sl_rate": round((int(r[4] or 0) / int(r[3]) * 100.0), 1) if int(r[3] or 0) > 0 else 0.0,
                }
                for r in prof_rows
            ],
            "ai_trade_reviews": [dict(zip(self._REVIEW_KEYS, r)) for r in rev_rows],
            "active_bans": {
                **{
                    str(s).upper(): {
                        "symbol": str(s).upper(), "reason": "SECRET_BLACKLIST", "detail": "Blacklist permanen di Secrets/ENV",
                        "banned_ms": now_ts, "until_ms": 0, "remaining_ms": 0, "permanent": True, "source": "SECRETS",
                    }
                    for s in self._static_blacklist()
                },
                **{
                    str(sym).upper(): {
                        "symbol": str(sym).upper(), "reason": str(reason), "detail": str(detail),
                        "banned_ms": int(banned_ms), "until_ms": int(until_ms),
                        "remaining_ms": max(0, int(until_ms) - now_ts) if not perm else 0,
                        "permanent": bool(perm), "source": "DATABASE",
                    }
                    for sym, reason, detail, banned_ms, until_ms, perm in ban_rows
                },
            },
        }

    def paper_summary(self, initial_equity: float, bot_id: str = BOT_A_ID) -> dict:
        snap = self.dashboard_snapshot(initial_equity, signal_limit=1)
        return snap["arena"]["bot_a"] if normalize_bot_id(bot_id) == BOT_A_ID else snap["arena"]["bot_b"]

    def arena_comparison(self, initial_equity: float) -> dict:
        return self.dashboard_snapshot(initial_equity, signal_limit=1)["arena"]


class SimpleTradingEngine:
    def __init__(self, market=None, store=None, root: str | Path | None = None, secret_getter=None):
        self.root = Path(root or Path(__file__).resolve().parent)
        self.secret_getter = secret_getter or os.environ.get
        self.market = market or FuturesProviderRouter()
        db_path = Path(os.getenv("COINAGENT_DB_PATH", str(self.root / "data" / "simple_coinagent.sqlite3")))
        self.store = store or SimpleStore(db_path, secret_getter=self.secret_getter)
        self.ai_learner = PostTradeAILearner(secret_getter=self.secret_getter)
        self.owner_id = f"simple-{uuid.uuid4().hex[:10]}"
        self.last_report: dict | None = None
        self.telegram_session = requests.Session()

    def _secret(self, key: str) -> str:
        try:
            return str(self.secret_getter(key) or "").strip()
        except Exception:
            return str(os.getenv(key, "")).strip()

    @property
    def telegram_configured(self) -> bool:
        return bool(self._secret("TELEGRAM_BOT_TOKEN") and self._secret("TELEGRAM_CHAT_ID"))

    @staticmethod
    def _should_notify_bot(settings: ScanSettings, bot_id: str) -> bool:
        if not settings.send_telegram:
            return False
        scope = str(getattr(settings, "telegram_bot_scope", "BOTH") or "BOTH").upper()
        if scope == "BOTH":
            return True
        return scope == normalize_bot_id(bot_id)

    def _post_telegram_message(self, text: str) -> str:
        token, chat_id = self._secret("TELEGRAM_BOT_TOKEN"), self._secret("TELEGRAM_CHAT_ID")
        if not token or not chat_id:
            return "Telegram belum dikonfigurasi"
        try:
            response = self.telegram_session.post(
                f"https://api.telegram.org/bot{token}/sendMessage",
                json={"chat_id": chat_id, "text": text, "link_preview_options": {"is_disabled": True}},
                timeout=(5, 10), allow_redirects=False,
            )
            payload = response.json() if response.headers.get("content-type", "").startswith("application/json") else {}
            return "Alert Telegram terkirim" if response.status_code == 200 and payload.get("ok") is True else f"Telegram gagal HTTP {response.status_code}"
        except requests.RequestException as exc:
            return f"Telegram error: {type(exc).__name__}"

    def _send_telegram(
        self,
        signal_id: str,
        signal: dict,
        provider: str,
        settings: ScanSettings | None = None,
        bot_id: str = BOT_A_ID,
        sizing: dict | None = None,
    ) -> str:
        bid = normalize_bot_id(bot_id or signal.get("bot_id"))
        adx_thr = int(round(float(getattr(settings, "adx_max_threshold", DEFAULT_ADX_MAX)))) if settings else int(DEFAULT_ADX_MAX)
        bot_tag = "[BOT A · BB(20, 2) + RSI(14)]" if bid == BOT_A_ID else "[BOT B · BOT A + AI]"
        arrow = "🟢 BUY / LONG" if signal["direction"] == "LONG" else "🔴 SELL / SHORT"
        tp_mult = float(signal.get("tp_multiple", 2.0))
        tp_line = f"TP ({tp_mult:g}R): {signal['target']:.8g}" if signal.get("target", 0) > 0 else "TP: Open (Trailing Stop)"
        trailing_on = True if settings is None else bool(settings.trailing_stop_enabled)
        trail_line = (
            "Trailing Stop (Step R): +1.2R→BE(+0.10R) | +1.8R→+0.70R"
            + (" | +2.5R→+1.50R" if (tp_mult == 0.0 or tp_mult > 2.5) else "")
            if trailing_on
            else "Trailing Stop: Nonaktif (SL Tetap)"
        )
        adx_line = ""
        if signal.get("adx_m15") is not None:
            adx_line = f"ADX(14) M15: {float(signal['adx_m15']):.1f}\n"
        ai_line = ""
        if bid == BOT_B_ID and signal.get("ai_reason"):
            ai_line = (
                f"AI Gatekeeper: APPROVE ({int(signal.get('ai_confidence') or 0)}%) · Sifat: {signal.get('ai_coin_trait') or '-'}\n"
                f"Alasan AI: {signal.get('ai_reason')}\n"
            )
        sl_pct = abs(float(signal["entry"]) - float(signal["stop"])) / float(signal["entry"]) * 100.0 if float(signal["entry"]) > 0 else 0.0
        size_line = ""
        if sizing and sizing.get("margin_usdt", 0) > 0:
            lev_txt = (
                f"{sizing['leverage']}x (Auto dari {sizing['requested_leverage']}x)"
                if sizing.get("leverage_adjusted")
                else f"{sizing['leverage']}x"
            )
            size_line = (
                f"Posisi Paper: Margin {sizing['margin_usdt']:.2f} USDT × {lev_txt} = "
                f"{sizing['notional_usdt']:.2f} USDT\n"
            )
        strategy_note = (
            "Strategi BOT A: BB(20, 2) + RSI(14) M15 (Tren BTC & H1, tanpa ADX)."
            if bid == BOT_A_ID
            else f"Strategi BOT B (BOT A + AI): Sinyal BB+RSI + Pembelajaran Chart AI & Exit Adaptif ({tp_mult:g}R)."
        )
        text = (
            f"COINAGENT ARENA SIGNAL\n{bot_tag}\n{arrow}\nPair: {signal['symbol']}\n"
            f"Market: {provider} · Futures · PAPER ONLY\n"
            f"M15: menyentuh Bollinger {signal['m15_touch_band']}\n"
            f"{adx_line}{ai_line}"
            f"Konfirmasi: Candle M15 + Tren BTC & H1\n"
            f"RSI(14) M15: {signal['rsi_previous']:.2f} → {signal['rsi_current']:.2f}\n"
            f"Entry: {signal['entry']:.8g}\nSL Awal: {signal['stop']:.8g} ({sl_pct:.2f}%)\n{tp_line}\n"
            f"{size_line}"
            f"{trail_line}\n"
            f"Waktu sinyal: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}\n"
            f"{strategy_note}"
        )
        status = self._post_telegram_message(text)
        self.store.update_alert_status(signal_id, status, bot_id=bid)
        return status

    def _send_trailing_update_telegram(self, trade: dict, old_stop: float, new_stop: float, locked_r: float):
        if not self.telegram_configured:
            return
        bid = normalize_bot_id(trade.get("bot_id"))
        arrow = "🟢 LONG" if trade["direction"] == "LONG" else "🔴 SHORT"
        label = f"Break-Even (+{locked_r:.2f}R)" if locked_r < 0.45 else f"Kunci Profit +{locked_r:.2f}R"
        text = (
            f"COINAGENT TRAILING STOP UPDATE\n[{BOT_LABELS[bid]}]\n{arrow} · {trade['symbol']}\n"
            f"Tahap: {label}\n"
            f"Entry: {float(trade['entry']):.8g}\n"
            f"SL Lama: {old_stop:.8g} → SL Baru: {new_stop:.8g}\n"
            f"Mark: {float(trade['mark_price']):.8g}\n"
            f"Waktu: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}"
        )
        self._post_telegram_message(text)

    def _universe_symbols(self, universe: dict, limit: int, active_by_bot: dict[str, dict[str, dict]]) -> list[str]:
        info = universe.get("info") or {}
        allowed = set()
        for item in info.get("symbols", []):
            symbol = str(item.get("symbol") or "").upper()
            status = str(item.get("status") or "TRADING").upper()
            contract = str(item.get("contractType") or "PERPETUAL").upper()
            quote = str(item.get("quoteAsset") or "USDT").upper()
            if symbol.endswith("USDT") and status == "TRADING" and quote == "USDT" and contract in ("PERPETUAL", "LINEARPERPETUAL"):
                allowed.add(symbol)
        tickers = []
        for row in universe.get("tickers", []):
            symbol = str(row.get("symbol") or "").upper()
            if symbol not in allowed:
                continue
            try:
                volume = float(row.get("quoteVolume") or row.get("turnover24h") or 0.0)
            except (TypeError, ValueError):
                volume = 0.0
            tickers.append((volume, symbol))
        tickers.sort(reverse=True)
        picked = [symbol for _, symbol in tickers[:max(1, min(int(limit), 200))]]
        for bid in BOT_IDS:
            for sym in active_by_bot.get(bid, {}):
                if sym not in picked:
                    picked.append(sym)
        return picked

    def _monitor_trade(
        self,
        trade: dict,
        m5: pd.DataFrame,
        trailing_stop_enabled: bool = True,
        notify_trailing_telegram: bool = False,
        be_trigger_r: float = 1.2,
    ):
        """Process every newly closed M5 candle with isolated liquidation guard + Step R-Multiple Trailing Stop."""
        if m5 is None or m5.empty:
            return
        last_seen_ms = int(trade.get("updated_ms") or trade["opened_ms"])
        new_bars = m5[pd.to_numeric(m5["close_time"], errors="coerce") > last_seen_ms]
        if new_bars.empty:
            return
        bid = normalize_bot_id(trade.get("bot_id"))
        direction = trade["direction"]
        sign = 1 if direction == "LONG" else -1
        entry = float(trade["entry"])
        qty = float(trade["quantity"])
        lev = max(1, int(trade.get("leverage") or 1))
        margin = (entry * qty) / lev
        liq_price = isolated_liquidation_price(entry, direction, lev)
        current_stop = float(trade["stop"])
        initial_stop = current_stop
        target = float(trade["target"] or 0.0)
        r_dist = initial_risk_distance(trade)
        mark = float(trade["mark_price"])
        exit_price = None
        status = "OPEN"
        updated_ms = last_seen_ms
        last_locked_r = None

        for _, candle in new_bars.iterrows():
            candle_close_ms = int(candle.close_time)
            if candle_close_ms <= int(trade["opened_ms"]):
                continue

            candle_high = float(candle.high)
            candle_low = float(candle.low)
            candle_close = float(candle.close)

            liq_before_stop = (liq_price > current_stop) if direction == "LONG" else (liq_price < current_stop)
            liq_hit = ((candle_low <= liq_price) if direction == "LONG" else (candle_high >= liq_price)) if liq_before_stop else False
            stop_hit = (candle_low <= current_stop) if direction == "LONG" else (candle_high >= current_stop)
            target_hit = ((candle_high >= target) if direction == "LONG" else (candle_low <= target)) if target > 0 else False

            mark = candle_close
            updated_ms = candle_close_ms

            if liq_hit:
                exit_price = liq_price
                status = "CLOSED_LIQ"
                break

            if stop_hit:
                exit_price = current_stop
                profit_offset = (current_stop - entry) * sign
                if profit_offset > 1e-12:
                    status = "CLOSED_TRAIL_TP"
                elif abs(profit_offset) <= 1e-12:
                    status = "CLOSED_BE"
                else:
                    status = "CLOSED_SL"
                break

            if target_hit:
                exit_price = target
                status = "CLOSED_TP"
                break

            if trailing_stop_enabled and r_dist > 0:
                favorable_price = candle_high if direction == "LONG" else candle_low
                favorable_r = (favorable_price - entry) * sign / r_dist
                lock_r = compute_step_trailing_lock_r(favorable_r, be_trigger_r=be_trigger_r)
                if lock_r is not None:
                    candidate_stop = entry + sign * lock_r * r_dist
                    if direction == "LONG" and candidate_stop > current_stop:
                        current_stop = candidate_stop
                        last_locked_r = lock_r
                    elif direction == "SHORT" and candidate_stop < current_stop:
                        current_stop = candidate_stop
                        last_locked_r = lock_r

        trade["stop"] = current_stop
        if exit_price is not None:
            if status == "CLOSED_LIQ":
                pnl = -margin
            else:
                pnl = (exit_price - entry) * qty * sign
                if lev > 1 and pnl < -margin:
                    pnl = -margin
            trade.update(status=status, closed_ms=updated_ms, exit_price=exit_price, pnl_usdt=pnl, mark_price=exit_price)
        else:
            trade.update(status="OPEN", pnl_usdt=0.0, mark_price=mark)
        trade["updated_ms"] = updated_ms
        self.store.update_trade(trade, bot_id=bid)

        if (
            notify_trailing_telegram
            and status == "OPEN"
            and last_locked_r is not None
            and abs(current_stop - initial_stop) > 1e-12
        ):
            self._send_trailing_update_telegram(trade, initial_stop, current_stop, last_locked_r)

    def _record_bot_signal(
        self,
        bot_id: str,
        signal: dict,
        provider: str,
        kind: str,
        settings: ScanSettings,
        current_equity: float,
    ) -> dict | None:
        created, signal_id, sizing = self.store.add_signal(
            signal, provider, kind, settings, bot_id=bot_id, current_equity=current_equity
        )
        if not created:
            return None
        if self._should_notify_bot(settings, bot_id):
            alert_status = self._send_telegram(signal_id, signal, provider, settings=settings, bot_id=bot_id, sizing=sizing)
        else:
            alert_status = "Telegram dinonaktifkan"
            self.store.update_alert_status(signal_id, alert_status, bot_id=bot_id)
        out = dict(signal)
        out.update(
            bot_id=bot_id,
            signal_id=signal_id,
            alert_status=alert_status,
            margin_usdt=sizing["margin_usdt"],
            notional_usdt=sizing["notional_usdt"],
            leverage=sizing["leverage"],
            requested_leverage=sizing.get("requested_leverage", sizing["leverage"]),
            leverage_adjusted=bool(sizing.get("leverage_adjusted", False)),
            sl_pct=float(sizing.get("sl_pct", 0.0)),
        )
        return out

    def _send_ban_telegram(self, symbol: str, reason: str, detail: str, ban_days: int):
        if not self.telegram_configured:
            return
        self._post_telegram_message(
            f"🚫 COINAGENT ARENA · AUTO-BAN {int(ban_days)} HARI\n"
            f"Pair: {symbol}\nAlasan: {reason}\nDetail: {detail}\n"
            f"Pair diblokir dari entry baru selama {int(ban_days)} hari."
        )

    def _send_ai_review_telegram(self, trade: dict, rev: dict):
        if not self.telegram_configured:
            return
        bid = normalize_bot_id(trade.get("bot_id"))
        sym = str(trade.get("symbol") or "").upper()
        pnl = float(rev.get("pnl_usdt") or 0.0)
        real_r = float(rev.get("realized_r") or 0.0)
        peak_px = float(rev.get("overall_peak_price") or 0.0)
        peak_r = float(rev.get("overall_max_r") or 0.0)
        rec_tp = float(rev.get("recommended_tp_r") or 2.5)
        rec_be = float(rev.get("recommended_trail_be_r") or 1.3)
        status = str(trade.get("status") or "")
        badge = "✅ PROFIT" if pnl > 0 else ("🛡️ BE" if abs(pnl) <= 1e-9 else "❌ SL")
        self._post_telegram_message(
            f"📚 AI POST-TRADE LEARNING · {badge}\n"
            f"Bot: {BOT_SHORT_LABELS.get(bid, bid)} | Pair: {sym} ({trade.get('direction')})\n"
            f"Hasil ({status}): {pnl:+.2f} USDT ({real_r:+.2f}R)\n"
            f"Chart Tertinggi: {peak_px:.8g} (+{peak_r:.2f}R)\n"
            f"Adaptasi Berikutnya: TP {rec_tp:.1f}R | BE +{rec_be:.1f}R\n"
            f"Pelajaran AI: {rev.get('lesson') or '-'}\n"
            f"Saran: {rev.get('improvement_tip') or '-'}"
        )

    def _learn_from_closed_trade(
        self,
        trade: dict,
        m15: pd.DataFrame | None,
        all_sym_closed: list[dict],
        settings: ScanSettings,
        server_ms: int,
    ) -> dict | None:
        """Analyze a newly closed trade's PnL + M15 chart peak and update Coin Memory & Adaptive Exit."""
        bid = normalize_bot_id(trade.get("bot_id"))
        sym = str(trade.get("symbol") or "").upper()
        review_id = f"{bid}:{trade.get('signal_id')}"
        if self.store.has_ai_trade_review(review_id):
            return None
        coin_prof = self.store.get_coin_profile(sym)
        if getattr(settings, "ai_gatekeeper_enabled", True):
            rev = self.ai_learner.review_closed_trade(
                trade, m15, coin_profile=coin_prof, preferred_provider=getattr(settings, "ai_provider", "GROQ")
            )
        else:
            from futures.ai_gatekeeper import _deterministic_chart_lesson
            exc = compute_trade_chart_excursion(trade, m15)
            rev = {**exc, **_deterministic_chart_lesson(trade, exc, coin_prof)}

        self.store.record_ai_trade_review(review_id, trade, rev)
        self.store.upsert_coin_profile(
            sym,
            all_sym_closed,
            compute_coin_microstructure(m15),
            latest_peak_r=float(rev.get("overall_max_r") or 0.0),
            learned_tp_r=float(rev.get("recommended_tp_r") or 0.0),
            learned_trail_be_r=float(rev.get("recommended_trail_be_r") or 0.0),
            ai_notes=f"[{rev.get('outcome_tag','')}] {rev.get('lesson','')}",
            now_ms=server_ms,
        )
        if settings.send_telegram and getattr(settings, "ai_notify_telegram", True):
            self._send_ai_review_telegram(trade, rev)
        return rev

    def _get_btc_trend(self, server_ms: int, kind: str) -> dict:
        try:
            btc_h1 = self.market.closed_candles("BTCUSDT", "1h", server_ms, limit=CANDLE_FETCH_LIMIT)
            btc_m15 = self.market.closed_candles("BTCUSDT", "15m", server_ms, limit=CANDLE_FETCH_LIMIT)
            if str(getattr(self.market, "instrument_kind", kind)) != kind:
                raise MarketError("Provider berubah saat cek BTC trend.")
            return evaluate_btc_trend(btc_h1, btc_m15)
        except Exception as exc:
            return {
                "regime": "NEUTRAL", "allowed_direction": None,
                "btc_close_m15": 0.0, "btc_ema20_m15": 0.0, "btc_ema20_h1": 0.0, "btc_ema50_h1": 0.0,
                "summary": f"⚠️ Gagal baca tren BTCUSDT ({type(exc).__name__})",
            }

    def _fetch_symbol_data(
        self,
        symbol: str,
        server_ms: int,
        kind: str,
        has_active: bool,
        *,
        allowed_direction: str | None = None,
        tp_multiple: float = 2.0,
        pair_h1_trend_enabled: bool = True,
        spike_ban_enabled: bool = True,
        max_m15_spike_pct: float = 8.0,
    ) -> dict:
        """Fetch M15 only (no M5!). Fetch pair H1 ONLY when M15 pullback confirmation passes."""
        try:
            m15 = self.market.closed_candles(symbol, "15m", server_ms, limit=CANDLE_FETCH_LIMIT)
            if str(getattr(self.market, "instrument_kind", kind)) != kind:
                raise MarketError("Provider berubah saat scan; siklus dihentikan agar data tidak tercampur.")
            ban_trigger = None
            if spike_ban_enabled:
                is_gor, g_reason, g_detail = detect_gorengan_spike(m15, max_m15_spike_pct=max_m15_spike_pct)
                if is_gor:
                    ban_trigger = (g_reason, g_detail)
                    if not has_active:
                        return {"symbol": symbol, "m15": m15, "signal_a": None, "h1_checked": False, "ban_trigger": ban_trigger, "error": None}

            sig_cand = None
            h1 = None
            h1_checked = False
            if ban_trigger is None:
                cand = evaluate_reversal(m15, None, symbol=symbol, tp_multiple=tp_multiple, allowed_direction=allowed_direction)
                if cand is not None:
                    h1_checked = True
                    h1 = self.market.closed_candles(symbol, "1h", server_ms, limit=CANDLE_FETCH_LIMIT)
                    if str(getattr(self.market, "instrument_kind", kind)) != kind:
                        raise MarketError("Provider berubah saat scan; siklus dihentikan agar data tidak tercampur.")
                    if pair_h1_trend_enabled:
                        h1_ok, _, _ = check_pair_h1_trend(h1, cand["direction"])
                        if h1_ok:
                            sig_cand = cand
                    else:
                        sig_cand = cand
            return {"symbol": symbol, "m15": m15, "h1": h1, "signal_a": sig_cand, "h1_checked": h1_checked, "ban_trigger": ban_trigger, "error": None}
        except Exception as exc:
            return {"symbol": symbol, "m15": None, "h1": None, "signal_a": None, "h1_checked": False, "ban_trigger": None, "error": exc}

    def scan(self, settings: ScanSettings | None = None, force: bool = False) -> dict:
        started_mono = time.monotonic()
        settings = settings or ScanSettings()
        saved_equity_a = self.store.set_initial_equity_if_missing(settings.initial_equity, bot_id=BOT_A_ID)
        if settings.dual_bot_enabled:
            self.store.set_initial_equity_if_missing(saved_equity_a, bot_id=BOT_B_ID)
        settings = replace(settings, initial_equity=saved_equity_a)
        now_ms = int(time.time() * 1000)
        if not self.store.acquire_lock(self.owner_id, now_ms):
            return {
                "status": "BUSY", "note": "Scanner lain sedang berjalan pada database ini.",
                "scanned": 0, "h1_checked": 0, "m5_fetched": 0, "m5_skipped": 0,
                "guardrail_skipped": 0, "ban_skipped": 0, "newly_banned": [], "sl_filtered": 0, "ai_reviews_created": 0,
                "duration_seconds": 0.0, "signals": [], "signals_bot_a": [], "signals_bot_b": [],
            }

        report = {
            "status": "RUNNING", "scanned": 0, "h1_checked": 0, "m5_fetched": 0, "m5_skipped": 0,
            "guardrail_skipped": 0, "ban_skipped": 0, "newly_banned": [], "sl_filtered": 0, "ai_reviews_created": 0,
            "failed": 0, "duration_seconds": 0.0, "btc_trend": {},
            "signals": [], "signals_bot_a": [], "signals_bot_b": [], "errors": [], "started_ms": now_ms,
        }
        self.store._defer_rest_sync = True
        try:
            universe = self.market.universe()
            kind = str(getattr(self.market, "instrument_kind", "USD_M_PERPETUAL"))
            provider = str(getattr(self.market, "market_label", "Futures provider"))
            if kind not in ("USD_M_PERPETUAL", "BYBIT_LINEAR_PERPETUAL", "BITGET_USDT_PERPETUAL") or not getattr(self.market, "futures_available", True):
                raise MarketError("Data Futures Perpetual tidak tersedia. Scanner tidak menggunakan Spot sebagai pengganti.")
            server_ms = int(universe.get("now_ms") or int(time.time() * 1000))

            # Evaluate global BTC trend (H1 EMA20/50 + M15 EMA20) ONCE per scan
            btc_trend = self._get_btc_trend(server_ms, kind)
            report["btc_trend"] = btc_trend
            self.store.save_btc_trend(btc_trend)
            allowed_direction = btc_trend["allowed_direction"] if settings.btc_trend_filter_enabled else None

            scan_state = self.store.load_scan_state(settings.initial_equity)
            active_by_bot = scan_state["active_by_bot"]
            closed_by_bot = scan_state["closed_by_bot"]
            equity_by_bot = scan_state["equity_by_bot"]
            active_bans = dict(scan_state.get("active_bans") or {})
            active_bots = (BOT_A_ID, BOT_B_ID) if settings.dual_bot_enabled else (BOT_A_ID,)

            # Level 3 Auto-Ban 30d from SL history
            if settings.guardrails_enabled:
                for bid in active_bots:
                    sl_bans = evaluate_sl_ban_candidates(
                        closed_by_bot[bid], server_ms,
                        max_sl_7d=settings.max_sl_7d_for_ban, lookback_days=settings.guardrail_lookback_days,
                    )
                    for b_sym, (b_reason, b_detail) in sl_bans.items():
                        if b_sym not in active_bans:
                            active_bans[b_sym] = self.store.ban_symbol(
                                b_sym, b_reason, f"[{bid}] {b_detail}", ban_days=settings.ban_days, now_ms=server_ms
                            )
                            report["newly_banned"].append(b_sym)
                            if settings.send_telegram:
                                self._send_ban_telegram(b_sym, b_reason, f"[{bid}] {b_detail}", settings.ban_days)

            blocked_by_bot = {
                bid: (evaluate_pair_guardrails(closed_by_bot[bid], server_ms, settings, bot_id=bid) if settings.guardrails_enabled else {})
                for bid in active_bots
            }
            symbols = self._universe_symbols(universe, settings.symbols, active_by_bot)
            change_24h_map: dict[str, float] = {}
            for row in (universe.get("tickers") or []):
                s_row = str(row.get("symbol") or "").upper()
                raw_chg = str(row.get("priceChangePercent") or "").replace("%", "").strip()
                if s_row and raw_chg:
                    try:
                        change_24h_map[s_row] = float(raw_chg)
                    except ValueError:
                        pass

            def _has_active(sym: str) -> bool:
                return any(sym in active_by_bot.get(bid, {}) for bid in active_bots)

            def _blocked_for_all(sym: str) -> bool:
                return all(sym in blocked_by_bot.get(bid, {}) for bid in active_bots)

            btc_blocks_new = bool(settings.btc_trend_filter_enabled and allowed_direction is None)

            fetch_symbols = []
            for sym in symbols:
                if settings.spike_ban_enabled and sym not in active_bans and sym in change_24h_map:
                    is_gor, g_reason, g_detail = detect_gorengan_spike(
                        None, change_24h_pct=change_24h_map[sym], max_24h_change_pct=settings.max_24h_change_pct
                    )
                    if is_gor:
                        active_bans[sym] = self.store.ban_symbol(
                            sym, g_reason, g_detail, ban_days=settings.ban_days, now_ms=server_ms
                        )
                        report["newly_banned"].append(sym)
                        if settings.send_telegram:
                            self._send_ban_telegram(sym, g_reason, g_detail, settings.ban_days)

                # If BTC is NEUTRAL, only fetch M15 for symbols with OPEN trades so monitoring still works!
                if btc_blocks_new and not _has_active(sym):
                    continue
                if sym in active_bans and not _has_active(sym):
                    report["ban_skipped"] += 1
                elif not _has_active(sym) and _blocked_for_all(sym):
                    report["guardrail_skipped"] += 1
                else:
                    fetch_symbols.append(sym)

            if len(fetch_symbols) <= 2:
                fetched_items = [
                    self._fetch_symbol_data(
                        sym, server_ms, kind, _has_active(sym),
                        allowed_direction=allowed_direction, tp_multiple=settings.tp_multiple,
                        pair_h1_trend_enabled=settings.pair_h1_trend_enabled,
                        spike_ban_enabled=settings.spike_ban_enabled, max_m15_spike_pct=settings.max_m15_spike_pct,
                    )
                    for sym in fetch_symbols
                ]
            else:
                workers = min(SCAN_MAX_WORKERS, len(fetch_symbols))
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    futures_list = [
                        pool.submit(
                            self._fetch_symbol_data, sym, server_ms, kind, _has_active(sym),
                            allowed_direction=allowed_direction, tp_multiple=settings.tp_multiple,
                            pair_h1_trend_enabled=settings.pair_h1_trend_enabled,
                            spike_ban_enabled=settings.spike_ban_enabled, max_m15_spike_pct=settings.max_m15_spike_pct,
                        )
                        for sym in fetch_symbols
                    ]
                    fetched_items = [fut.result() for fut in futures_list]

            for item in fetched_items:
                sym = item["symbol"]
                err = item["error"]
                if err is not None:
                    report["failed"] += 1
                    report["errors"].append(f"{sym}: {type(err).__name__}: {str(err)[:150]}")
                    if "Provider berubah saat scan" in str(err):
                        break
                    continue

                report["scanned"] += 1
                if item.get("h1_checked"):
                    report["h1_checked"] += 1
                if item.get("ban_trigger"):
                    b_reason, b_detail = item["ban_trigger"]
                    if sym not in active_bans:
                        active_bans[sym] = self.store.ban_symbol(
                            sym, b_reason, b_detail, ban_days=settings.ban_days, now_ms=server_ms
                        )
                        report["newly_banned"].append(sym)
                        if settings.send_telegram:
                            self._send_ban_telegram(sym, b_reason, b_detail, settings.ban_days)

                m15 = item["m15"]
                coin_prof = self.store.get_coin_profile(sym)
                bot_b_be_trig = (
                    float(coin_prof["learned_trail_be_r"])
                    if (coin_prof and float(coin_prof.get("learned_trail_be_r") or 0.0) > 0)
                    else 1.5
                )

                newly_closed_trades: list[dict] = []
                for bid in active_bots:
                    active = active_by_bot.get(bid, {}).get(sym)
                    if active:
                        be_trig = (bot_b_be_trig if (bid == BOT_B_ID and getattr(settings, "bot_b_adaptive_exit", True)) else 1.2)
                        self._monitor_trade(
                            active, m15,
                            trailing_stop_enabled=settings.trailing_stop_enabled,
                            notify_trailing_telegram=self._should_notify_bot(settings, bid),
                            be_trigger_r=be_trig,
                        )
                        if active["status"] != "OPEN":
                            equity_by_bot[bid] = max(10.0, equity_by_bot[bid] + float(active.get("pnl_usdt") or 0.0))
                            closed_snapshot = dict(active)
                            closed_by_bot[bid].insert(0, closed_snapshot)
                            newly_closed_trades.append(closed_snapshot)
                            if settings.guardrails_enabled:
                                blocked_by_bot[bid] = evaluate_pair_guardrails(closed_by_bot[bid], server_ms, settings, bot_id=bid)

                if newly_closed_trades:
                    all_sym_closed = [
                        t for bid in active_bots for t in closed_by_bot.get(bid, [])
                        if str(t.get("symbol") or "").upper() == sym
                    ]
                    for cl_tr in newly_closed_trades:
                        rev = self._learn_from_closed_trade(cl_tr, m15, all_sym_closed, settings, server_ms)
                        if rev is not None:
                            report["ai_reviews_created"] += 1

                # Refresh 2-hour post-exit chart peak (0 AI tokens) for recent closed trades on this symbol
                for old_rev in self.store.recent_reviews_for_symbol(sym, server_ms - 3 * 3_600_000):
                    pseudo_tr = {
                        "direction": old_rev["direction"],
                        "entry": old_rev["entry_price"],
                        "exit_price": old_rev["exit_price"],
                        "stop": old_rev["entry_price"],
                        "quantity": 0.0,
                        "risk_usdt": 0.0,
                        "status": old_rev["status"],
                        "opened_ms": old_rev["opened_ms"],
                        "closed_ms": old_rev["closed_ms"],
                    }
                    # Reconstruct r_dist from realized_r if non-zero
                    rr = float(old_rev.get("realized_r") or 0.0)
                    sign = 1.0 if old_rev["direction"] == "LONG" else -1.0
                    if abs(rr) > 1e-6:
                        r_d = abs((float(old_rev["exit_price"]) - float(old_rev["entry_price"])) / rr)
                        pseudo_tr["stop"] = float(old_rev["entry_price"]) - sign * r_d
                        exc_upd = compute_trade_chart_excursion(pseudo_tr, m15)
                        if exc_upd["overall_max_r"] > float(old_rev.get("overall_max_r") or 0.0) + 0.05:
                            self.store.update_post_exit_excursion(
                                old_rev["review_id"],
                                exc_upd["post_exit_peak_price"],
                                exc_upd["post_exit_max_r"],
                                exc_upd["overall_peak_price"],
                                exc_upd["overall_max_r"],
                                exc_upd["left_on_table_r"],
                            )

                if btc_blocks_new:
                    continue
                if sym in active_bans:
                    report["ban_skipped"] += 1
                    continue

                base_sig = item.get("signal_a")
                if not base_sig:
                    continue

                sl_ok, _sl_pct, _sl_reason = check_sl_range(base_sig["entry"], base_sig["stop"], settings)
                if not sl_ok:
                    report["sl_filtered"] += 1
                    continue

                # Refresh Coin Memory Profile (0 API tokens)
                all_sym_closed = [
                    t for bid in active_bots for t in closed_by_bot.get(bid, [])
                    if str(t.get("symbol") or "").upper() == sym
                ]
                coin_prof = self.store.upsert_coin_profile(
                    sym, all_sym_closed, compute_coin_microstructure(m15), now_ms=server_ms
                )

                # --- BOT A: Hanya BB(20, 2) + RSI(14) (Tanpa ADX, Baseline Exit) ---
                if sym in blocked_by_bot.get(BOT_A_ID, {}):
                    report["guardrail_skipped"] += 1
                else:
                    sig_a_eval = dict(base_sig, bot_id=BOT_A_ID)
                    rec_a = self._record_bot_signal(BOT_A_ID, sig_a_eval, provider, kind, settings, equity_by_bot[BOT_A_ID])
                    if rec_a:
                        report["signals_bot_a"].append(rec_a)
                        report["signals"].append(rec_a)

                # --- BOT B: BOT A (BB+RSI) + AI (Post-Trade Chart Learner Adaptive Exit + Opsional AI Entry Filter) ---
                if settings.dual_bot_enabled:
                    if sym in blocked_by_bot.get(BOT_B_ID, {}):
                        report["guardrail_skipped"] += 1
                    else:
                        sig_b_eval = dict(base_sig, bot_id=BOT_B_ID)
                        ai_entry_ok = True
                        if getattr(settings, "ai_entry_filter_enabled", False):
                            verdict = self.ai_learner.evaluate_entry_candidate(
                                sig_b_eval, m15, coin_profile=coin_prof, btc_trend=btc_trend,
                                preferred_provider=getattr(settings, "ai_provider", "GROQ"),
                                min_confidence=int(getattr(settings, "ai_min_confidence", 60)),
                            )
                            ai_entry_ok = bool(verdict.get("approved", True))
                        if ai_entry_ok:
                            if getattr(settings, "bot_b_adaptive_exit", True) and settings.tp_multiple > 0:
                                learned_tp = float(coin_prof.get("learned_tp_r") or 0.0)
                                target_tp_r = learned_tp if learned_tp > 0 else max(float(settings.tp_multiple), 3.0)
                                entry_px = float(sig_b_eval["entry"])
                                stop_px = float(sig_b_eval["stop"])
                                r_dist = abs(entry_px - stop_px)
                                b_sign = 1.0 if sig_b_eval["direction"] == "LONG" else -1.0
                                sig_b_eval["tp_multiple"] = target_tp_r
                                sig_b_eval["target"] = entry_px + b_sign * target_tp_r * r_dist
                            rec_b = self._record_bot_signal(BOT_B_ID, sig_b_eval, provider, kind, settings, equity_by_bot[BOT_B_ID])
                            if rec_b:
                                report["signals_bot_b"].append(rec_b)
                                report["signals"].append(rec_b)

            duration = round(time.monotonic() - started_mono, 2)
            report.update(
                status="COMPLETED" if report["failed"] == 0 else "COMPLETED_WITH_ERRORS",
                provider=provider, instrument_kind=kind, universe_count=len(symbols),
                duration_seconds=duration, completed_ms=int(time.time() * 1000),
            )
            run_note = (
                f"{duration:.1f}s | BTC={btc_trend.get('regime','?')} | H1={report['h1_checked']}/{report['scanned']} | "
                f"BOT_A={len(report['signals_bot_a'])} | BOT_B={len(report['signals_bot_b'])}"
                + (f" | GuardSkip={report['guardrail_skipped']}" if report["guardrail_skipped"] else "")
                + (f" | SLSkip={report['sl_filtered']}" if report["sl_filtered"] else "")
                + (f" | BanSkip={report['ban_skipped']}" if report["ban_skipped"] else "")
                + (f" | AILearned={report['ai_reviews_created']}" if report["ai_reviews_created"] else "")
            )
            if report["errors"]:
                run_note += " | " + " | ".join(report["errors"][:3])
            self.store._defer_rest_sync = False
            self.store.record_run(
                provider, kind, report["scanned"], len(report["signals"]), report["failed"], report["status"], run_note
            )
        except Exception as exc:
            duration = round(time.monotonic() - started_mono, 2)
            report.update(status="FAILED", duration_seconds=duration, error=f"{type(exc).__name__}: {str(exc)[:250]}")
            self.store._defer_rest_sync = False
            try:
                self.store.record_run(
                    str(getattr(self.market, "market_label", "Unknown")),
                    str(getattr(self.market, "instrument_kind", "UNKNOWN")),
                    report["scanned"], len(report["signals"]), report["failed"], "FAILED", report["error"],
                )
            except Exception:
                pass
        finally:
            self.store._defer_rest_sync = False
            self.store.release_lock(self.owner_id)
            self.last_report = report
        return report
