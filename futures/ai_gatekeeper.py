"""Post-Trade AI Chart Learner & Coin Memory Profiler for CoinAgentX Dual-Bot Arena (v7.3.0).

AI NEVER blocks pre-trade signals. Instead:
1. Computes exact M15 chart excursion (Peak Price / Max R in trade, Post-Exit 2h Peak Price / Max R, MAE R)
   for every closed trade (0 API tokens).
2. Calls Groq (Llama 3.3 70B) or OpenRouter (Gemini 2.5 Flash) AFTER a trade closes to analyze:
   - Profit / SL outcome & ROE%
   - Highest/lowest chart price reached during and 2 hours after the trade
   - Coin microstructure (wick ratio, volatility, quick-SL rate)
   and outputs concrete TP R & Trailing BE R recommendations that feed back into BOT B's adaptive exit.
3. Provides a deterministic chart-based fallback lesson if API keys are missing or rate-limited,
   so every single closed trade still produces a valid learning record.
"""
from __future__ import annotations

import json
import math
import os
import re
from typing import Any

import numpy as np
import pandas as pd
import requests

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"

DEFAULT_OPENROUTER_MODEL = "google/gemini-2.5-flash"
DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"


def compute_coin_microstructure(m15: pd.DataFrame | None, lookback: int = 24) -> dict:
    """Compute M15 candle microstructure (wick behavior & volatility) with 0 API tokens."""
    base = {
        "avg_wick_ratio": 0.0,
        "upper_wick_ratio": 0.0,
        "lower_wick_ratio": 0.0,
        "avg_range_pct": 0.0,
        "max_spike_pct": 0.0,
        "bars": 0,
    }
    if m15 is None or len(m15) == 0 or not {"open", "high", "low", "close"}.issubset(m15.columns):
        return base

    recent = m15.tail(max(1, int(lookback))).copy()
    o = pd.to_numeric(recent["open"], errors="coerce")
    h = pd.to_numeric(recent["high"], errors="coerce")
    l = pd.to_numeric(recent["low"], errors="coerce")
    c = pd.to_numeric(recent["close"], errors="coerce")
    valid = (o > 0) & (h > 0) & (l > 0) & (c > 0) & (h >= l)
    if not valid.any():
        return base

    o, h, l, c = o[valid], h[valid], l[valid], c[valid]
    rng = (h - l).replace(0.0, np.nan)
    body = (c - o).abs()
    top_wick = (h - np.maximum(o, c)).clip(lower=0.0)
    bot_wick = (np.minimum(o, c) - l).clip(lower=0.0)

    wick_ratio = ((rng - body) / rng).clip(0.0, 1.0).dropna()
    up_ratio = (top_wick / rng).clip(0.0, 1.0).dropna()
    low_ratio = (bot_wick / rng).clip(0.0, 1.0).dropna()
    range_pct = ((h - l) / l * 100.0).dropna()

    return {
        "avg_wick_ratio": round(float(wick_ratio.mean()), 4) if len(wick_ratio) else 0.0,
        "upper_wick_ratio": round(float(up_ratio.mean()), 4) if len(up_ratio) else 0.0,
        "lower_wick_ratio": round(float(low_ratio.mean()), 4) if len(low_ratio) else 0.0,
        "avg_range_pct": round(float(range_pct.mean()), 4) if len(range_pct) else 0.0,
        "max_spike_pct": round(float(range_pct.max()), 4) if len(range_pct) else 0.0,
        "bars": int(len(o)),
    }


def classify_coin_behavior(
    *,
    total_trades: int,
    win_rate: float,
    quick_sl_rate: float,
    avg_wick_ratio: float,
    avg_range_pct: float,
) -> str:
    """Classify a coin's empirical trading personality."""
    if avg_range_pct >= 1.8:
        return "VOLATILE_WILD"
    if total_trades >= 3 and (quick_sl_rate >= 45.0 or (avg_wick_ratio >= 0.58 and win_rate < 45.0)):
        return "WICK_HUNTER"
    if total_trades >= 4 and win_rate < 35.0:
        return "CHOPPY_LOSER"
    if total_trades >= 3 and win_rate >= 55.0 and avg_wick_ratio < 0.58:
        return "STABLE_TRENDER"
    if avg_wick_ratio >= 0.62:
        return "WICK_HUNTER"
    if total_trades >= 3:
        return "NEUTRAL_OBSERVED"
    return "NEW_UNRATED"


def compute_trade_chart_excursion(
    trade: dict,
    m15: pd.DataFrame | None,
    *,
    post_exit_window_ms: int = 2 * 3_600_000,
) -> dict:
    """Measure exact chart peak/trough (MFE & MAE) during a trade AND up to 2h after exit."""
    direction = str(trade.get("direction") or "LONG").upper()
    sign = 1.0 if direction == "LONG" else -1.0
    entry = float(trade.get("entry") or 0.0)
    exit_px = float(trade.get("exit_price") or trade.get("mark_price") or entry)
    qty = float(trade.get("quantity") or 0.0)
    pnl_usdt = float(trade.get("pnl_usdt") or 0.0)
    status = str(trade.get("status") or "CLOSED")

    # Reconstruct initial risk distance R
    risk_usdt = float(trade.get("risk_usdt") or 0.0)
    r_dist = (risk_usdt / qty) if (risk_usdt > 0 and qty > 0) else abs(entry - float(trade.get("stop") or entry))
    if r_dist <= 0:
        r_dist = max(entry * 0.005, 1e-8)

    realized_r = -1.0 if status == "CLOSED_LIQ" else ((exit_px - entry) * sign / r_dist)

    peak_in_trade = max(entry, exit_px) if direction == "LONG" else min(entry, exit_px)
    mae_in_trade = min(entry, exit_px) if direction == "LONG" else max(entry, exit_px)
    post_exit_peak = peak_in_trade
    in_trade_bars = 0
    post_exit_bars = 0
    compact_bars: list[dict] = []

    opened_ms = int(trade.get("opened_ms") or 0)
    closed_ms = int(trade.get("closed_ms") or opened_ms)

    if m15 is not None and len(m15) > 0 and {"open_time", "close_time", "open", "high", "low", "close"}.issubset(m15.columns):
        df = m15.copy()
        for col in ("open_time", "close_time", "open", "high", "low", "close"):
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.dropna(subset=["open_time", "close_time", "open", "high", "low", "close"])

        # Bars active during the trade (from opened_ms up to closed_ms)
        active_df = df[(df["close_time"] > opened_ms) & (df["open_time"] <= closed_ms)]
        if not active_df.empty:
            in_trade_bars = int(len(active_df))
            if direction == "LONG":
                peak_in_trade = max(peak_in_trade, float(active_df["high"].max()))
                mae_in_trade = min(mae_in_trade, float(active_df["low"].min()))
            else:
                peak_in_trade = min(peak_in_trade, float(active_df["low"].min()))
                mae_in_trade = max(mae_in_trade, float(active_df["high"].max()))

        # Bars AFTER trade closed (up to post_exit_window_ms, e.g. 2 hours)
        post_df = df[(df["close_time"] > closed_ms) & (df["close_time"] <= closed_ms + int(post_exit_window_ms))]
        post_exit_peak = peak_in_trade
        if not post_df.empty:
            post_exit_bars = int(len(post_df))
            if direction == "LONG":
                post_exit_peak = max(peak_in_trade, float(post_df["high"].max()))
            else:
                post_exit_peak = min(peak_in_trade, float(post_df["low"].min()))

        # Up to 14 bars around the trade for LLM chart reading
        ctx_df = df[(df["close_time"] >= opened_ms - 2 * 900_000) & (df["close_time"] <= closed_ms + int(post_exit_window_ms))].tail(14)
        for _, row in ctx_df.iterrows():
            phase = "PRE" if int(row["close_time"]) <= opened_ms else ("IN_TRADE" if int(row["open_time"]) <= closed_ms else "POST_EXIT")
            compact_bars.append({
                "phase": phase,
                "o": round(float(row["open"]), 6),
                "h": round(float(row["high"]), 6),
                "l": round(float(row["low"]), 6),
                "c": round(float(row["close"]), 6),
            })

    max_r_in_trade = max(0.0, (peak_in_trade - entry) * sign / r_dist)
    post_exit_max_r = max(max_r_in_trade, (post_exit_peak - entry) * sign / r_dist)
    mae_r = max(0.0, (entry - mae_in_trade) * sign / r_dist)

    overall_peak = post_exit_peak if post_exit_max_r >= max_r_in_trade else peak_in_trade
    overall_max_r = max(max_r_in_trade, post_exit_max_r)
    peak_potential_pnl = max_r_in_trade * r_dist * qty if qty > 0 else max(0.0, pnl_usdt)
    left_on_table_r = max(0.0, overall_max_r - max(0.0, realized_r))

    return {
        "direction": direction,
        "entry_price": round(entry, 6),
        "exit_price": round(exit_px, 6),
        "r_dist": r_dist,
        "realized_r": round(realized_r, 2),
        "pnl_usdt": round(pnl_usdt, 4),
        "peak_price_in_trade": round(peak_in_trade, 6),
        "max_r_in_trade": round(max_r_in_trade, 2),
        "peak_potential_pnl_usdt": round(peak_potential_pnl, 4),
        "post_exit_peak_price": round(post_exit_peak, 6),
        "post_exit_max_r": round(post_exit_max_r, 2),
        "overall_peak_price": round(overall_peak, 6),
        "overall_max_r": round(overall_max_r, 2),
        "mae_price": round(mae_in_trade, 6),
        "mae_r": round(mae_r, 2),
        "left_on_table_r": round(left_on_table_r, 2),
        "in_trade_bars": in_trade_bars,
        "post_exit_bars": post_exit_bars,
        "chart_bars": compact_bars,
    }


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    txt = str(raw_text or "").strip()
    if not txt:
        raise ValueError("Respons AI kosong")
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", txt, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        txt = fenced.group(1).strip()
    else:
        start = txt.find("{")
        end = txt.rfind("}")
        if start != -1 and end != -1 and end > start:
            txt = txt[start : end + 1]
    obj = json.loads(txt)
    if not isinstance(obj, dict):
        raise ValueError("JSON AI bukan object")
    return obj


def _deterministic_chart_lesson(trade: dict, exc: dict, coin_profile: dict | None) -> dict:
    """Zero-API fallback analyzer so every closed trade still gets exact chart-peak learning."""
    status = str(trade.get("status") or "CLOSED")
    pnl = float(exc["pnl_usdt"])
    realized_r = float(exc["realized_r"])
    max_in_r = float(exc["max_r_in_trade"])
    overall_r = float(exc["overall_max_r"])
    peak_px = exc["overall_peak_price"]
    prev_tp = float((coin_profile or {}).get("learned_tp_r") or 2.5)
    prev_be = float((coin_profile or {}).get("learned_trail_be_r") or 1.3)

    if status in ("CLOSED_SL", "CLOSED_LIQ"):
        if overall_r >= 1.5:
            tag = "SL_WICK_SWEEP"
            rec_tp = round(min(4.0, max(2.0, overall_r * 0.85)), 1)
            rec_be = round(min(1.8, max(1.2, prev_be)), 1)
            lesson = (
                f"Kena SL ({pnl:+.2f} USDT / {realized_r:+.2f}R), tapi chart lanjut berbalik hingga puncak "
                f"{peak_px:g} (+{overall_r:.2f}R). Indikasi wick sweep sebelum tren jalan."
            )
            tip = f"Hindari entry saat wick M15 panjang; potensi koin ini mencapai +{overall_r:.1f}R jika tidak tersapu awal."
        elif max_in_r >= 0.8:
            tag = "SL_WICK_SWEEP"
            rec_tp = round(max(1.8, prev_tp), 1)
            rec_be = 1.2
            lesson = (
                f"Sempat profit hingga {peak_px:g} (+{max_in_r:.2f}R) sebelum berbalik kena SL ({pnl:+.2f} USDT)."
            )
            tip = "Pantau resistance/support M15 terdekat saat profit mendekati +1.0R."
        else:
            tag = "WRONG_MOMENTUM"
            rec_tp = round(max(2.0, prev_tp), 1)
            rec_be = round(max(1.3, prev_be), 1)
            lesson = (
                f"Langsung kena SL ({pnl:+.2f} USDT / {realized_r:+.2f}R) dengan puncak chart cuma +{overall_r:.2f}R ({peak_px:g})."
            )
            tip = "Momentum pullback lemah; perketat filter ADX/volume pada pair ini."
    elif status in ("CLOSED_TRAIL_TP", "CLOSED_BE") and overall_r - realized_r >= 0.8:
        tag = "EARLY_BE_EXIT"
        rec_tp = round(min(4.5, max(2.5, overall_r * 0.85)), 1)
        rec_be = round(min(1.8, max(1.4, prev_be + 0.2)), 1)
        lesson = (
            f"Keluar trailing/BE di {realized_r:+.2f}R ({pnl:+.2f} USDT), padahal chart tertinggi menyentuh "
            f"{peak_px:g} (+{overall_r:.2f}R). Profit tertinggal +{overall_r - realized_r:.2f}R."
        )
        tip = f"Tunda geser BE ke +{rec_be:.1f}R dan perluas target TP koin ini ke {rec_tp:.1f}R."
    elif status == "CLOSED_TP" and overall_r - realized_r >= 1.0:
        tag = "TP_TOO_EARLY"
        rec_tp = round(min(4.5, max(2.5, overall_r * 0.85)), 1)
        rec_be = round(max(1.3, prev_be), 1)
        lesson = (
            f"TP tercapai di +{realized_r:.2f}R ({pnl:+.2f} USDT), lalu chart masih naik sampai {peak_px:g} (+{overall_r:.2f}R)."
        )
        tip = f"Koin ini tipe runner; naikkan TP adaptif ke {rec_tp:.1f}R agar profit lebih maksimal."
    else:
        tag = "OPTIMAL_WIN"
        rec_tp = round(min(4.0, max(2.0, max(prev_tp, overall_r * 0.9))), 1)
        rec_be = round(max(1.2, prev_be), 1)
        lesson = (
            f"Profit optimal {pnl:+.2f} USDT ({realized_r:+.2f}R) mendekati puncak chart {peak_px:g} (+{overall_r:.2f}R)."
        )
        tip = f"Pertahankan target TP {rec_tp:.1f}R dan trailing BE +{rec_be:.1f}R untuk koin ini."

    return {
        "outcome_tag": tag,
        "recommended_tp_r": rec_tp,
        "recommended_trail_be_r": rec_be,
        "lesson": lesson[:220],
        "improvement_tip": tip[:220],
        "provider": "CHART_ENGINE",
        "model": "mfe-mae-analyzer",
    }


class PostTradeAILearner:
    """Post-Trade AI Chart & PnL Learner (Groq Llama 3.3 70B / OpenRouter Gemini 2.5 Flash)."""

    def __init__(self, secret_getter=None, session: requests.Session | None = None):
        self.secret_getter = secret_getter
        self.session = session or requests.Session()

    def _get_secret(self, name: str, default: str = "") -> str:
        val = ""
        if self.secret_getter:
            try:
                val = str(self.secret_getter(name) or "").strip()
            except Exception:
                val = ""
        if not val:
            val = str(os.getenv(name, "") or "").strip()
        return val or default

    def available_providers(self) -> dict[str, bool]:
        return {
            "GROQ": bool(self._get_secret("GROQ_API_KEY")),
            "OPENROUTER": bool(self._get_secret("OPENROUTER_API_KEY")),
        }

    def _provider_chain(self, preferred: str = "GROQ") -> list[tuple[str, str, str, str]]:
        gr_key = self._get_secret("GROQ_API_KEY")
        or_key = self._get_secret("OPENROUTER_API_KEY")
        gr_model = self._get_secret("GROQ_MODEL", DEFAULT_GROQ_MODEL)
        or_model = self._get_secret("OPENROUTER_MODEL", DEFAULT_OPENROUTER_MODEL)

        pref = str(preferred or "GROQ").upper()
        chain: list[tuple[str, str, str, str]] = []
        if pref == "OPENROUTER":
            if or_key:
                chain.append(("OPENROUTER", OPENROUTER_URL, or_key, or_model))
            if gr_key:
                chain.append(("GROQ", GROQ_URL, gr_key, gr_model))
        else:
            if gr_key:
                chain.append(("GROQ", GROQ_URL, gr_key, gr_model))
            if or_key:
                chain.append(("OPENROUTER", OPENROUTER_URL, or_key, or_model))
        return chain

    def _call_chat_completion(
        self,
        provider: str,
        url: str,
        api_key: str,
        model: str,
        system_prompt: str,
        user_prompt: str,
        *,
        max_tokens: int = 280,
        json_mode: bool = True,
    ) -> str:
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        if provider == "OPENROUTER":
            headers["HTTP-Referer"] = "https://coinagentx.local"
            headers["X-Title"] = "CoinAgentX Post-Trade AI Learner"

        payload: dict[str, Any] = {
            "model": model,
            "temperature": 0.15,
            "max_tokens": int(max_tokens),
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        resp = self.session.post(url, headers=headers, json=payload, timeout=(4, 10), allow_redirects=False)
        if resp.status_code != 200:
            raise RuntimeError(f"{provider} HTTP {resp.status_code}: {(resp.text or '')[:160]}")
        data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError(f"{provider} mengembalikan choices kosong")
        return str((choices[0].get("message") or {}).get("content") or "").strip()

    def review_closed_trade(
        self,
        trade: dict,
        m15: pd.DataFrame | None,
        coin_profile: dict | None = None,
        *,
        preferred_provider: str = "GROQ",
    ) -> dict:
        """Analyze a closed trade's PnL, SL/TP, and M15 chart peak price/R to extract actionable lessons."""
        exc = compute_trade_chart_excursion(trade, m15)
        fallback_lesson = _deterministic_chart_lesson(trade, exc, coin_profile)

        chain = self._provider_chain(preferred_provider)
        if not chain:
            return {**exc, **fallback_lesson}

        entry = float(trade.get("entry") or 0.0)
        qty = float(trade.get("quantity") or 0.0)
        lev = max(1, int(trade.get("leverage") or 1))
        margin = (entry * qty / lev) if (entry > 0 and qty > 0) else 0.0
        roe_pct = (exc["pnl_usdt"] / margin * 100.0) if margin > 0 else 0.0
        dur_min = max(0.0, (int(trade.get("closed_ms") or 0) - int(trade.get("opened_ms") or 0)) / 60_000.0)

        prompt_payload = {
            "trade_result": {
                "bot": trade.get("bot_id", "BOT_A"),
                "symbol": trade.get("symbol"),
                "direction": exc["direction"],
                "status": trade.get("status"),
                "entry": exc["entry_price"],
                "exit": exc["exit_price"],
                "pnl_usdt": exc["pnl_usdt"],
                "roe_pct": round(roe_pct, 2),
                "realized_r": exc["realized_r"],
                "duration_minutes": round(dur_min, 1),
            },
            "chart_excursion_m15": {
                "peak_price_in_trade": exc["peak_price_in_trade"],
                "max_r_in_trade": exc["max_r_in_trade"],
                "peak_potential_pnl_usdt": exc["peak_potential_pnl_usdt"],
                "post_exit_peak_price_2h": exc["post_exit_peak_price"],
                "post_exit_max_r_2h": exc["post_exit_max_r"],
                "overall_peak_price": exc["overall_peak_price"],
                "overall_max_r": exc["overall_max_r"],
                "mae_r": exc["mae_r"],
                "profit_left_on_table_r": exc["left_on_table_r"],
            },
            "coin_history": {
                "behavior_tag": (coin_profile or {}).get("behavior_tag", "NEW_UNRATED"),
                "total_trades": int((coin_profile or {}).get("total_trades") or 0),
                "win_rate_pct": round(float((coin_profile or {}).get("win_rate") or 0.0), 1),
                "avg_wick_ratio": round(float((coin_profile or {}).get("avg_wick_ratio") or 0.0), 2),
                "avg_max_r": round(float((coin_profile or {}).get("avg_max_r") or 0.0), 2),
            },
            "m15_chart_candles": exc["chart_bars"],
        }

        sys_prompt = (
            "Anda adalah AI Trading Coach & Chart Analyst untuk bot Crypto Perpetual Futures. "
            "Tugas Anda menganalisis hasil trade yang BARU SELESAI: berapa profit atau SL-nya, "
            "berapa harga tertinggi/terendah chart koin saat dan 2 jam setelah trade (`overall_peak_price` & `overall_max_r`), "
            "dan bagaimana mengoptimalkan TP serta Trailing BE agar profit lebih maksimal. "
            "Balas HANYA JSON valid dengan format persis: "
            '{"outcome_tag":"OPTIMAL_WIN|EARLY_BE_EXIT|TP_TOO_EARLY|SL_WICK_SWEEP|WRONG_MOMENTUM",'
            '"recommended_tp_r":1.5-5.0,'
            '"recommended_trail_be_r":1.0-2.2,'
            '"lesson":"analisis singkat hasil profit/SL & chart tertinggi bahasa Indonesia maks 180 karakter",'
            '"improvement_tip":"saran optimasi TP/trailing/filter agar profit maksimal maks 180 karakter"}'
        )
        usr_prompt = json.dumps(prompt_payload, ensure_ascii=False)

        for provider, url, api_key, model in chain:
            try:
                raw = self._call_chat_completion(provider, url, api_key, model, sys_prompt, usr_prompt)
                parsed = _extract_json_object(raw)
                tag = str(parsed.get("outcome_tag") or fallback_lesson["outcome_tag"]).strip().upper()
                if tag not in ("OPTIMAL_WIN", "EARLY_BE_EXIT", "TP_TOO_EARLY", "SL_WICK_SWEEP", "WRONG_MOMENTUM"):
                    tag = fallback_lesson["outcome_tag"]
                rec_tp = round(max(1.5, min(5.0, float(parsed.get("recommended_tp_r") or fallback_lesson["recommended_tp_r"]))), 1)
                rec_be = round(max(1.0, min(2.2, float(parsed.get("recommended_trail_be_r") or fallback_lesson["recommended_trail_be_r"]))), 1)
                lesson = str(parsed.get("lesson") or fallback_lesson["lesson"]).strip()[:220]
                tip = str(parsed.get("improvement_tip") or fallback_lesson["improvement_tip"]).strip()[:220]
                return {
                    **exc,
                    "outcome_tag": tag,
                    "recommended_tp_r": rec_tp,
                    "recommended_trail_be_r": rec_be,
                    "lesson": lesson,
                    "improvement_tip": tip,
                    "provider": provider,
                    "model": model,
                }
            except Exception:
                continue

        return {**exc, **fallback_lesson}

    def synthesize_strategy_lessons(
        self,
        reviews: list[dict],
        profiles: list[dict],
        preferred_provider: str = "GROQ",
    ) -> dict:
        """On-demand AI Strategy Optimizer summarizing closed trade reviews & chart peaks."""
        if not reviews:
            return {
                "ok": False,
                "report": "Belum ada trade yang selesai untuk dianalisis AI. Tunggu minimal 1 posisi ditutup.",
                "provider": "NONE",
            }

        # Compute exact aggregate numbers first
        avg_realized_r = float(np.mean([float(r.get("realized_r") or 0.0) for r in reviews]))
        avg_peak_r = float(np.mean([float(r.get("overall_max_r") or 0.0) for r in reviews]))
        avg_left_r = float(np.mean([float(r.get("left_on_table_r") or 0.0) for r in reviews]))
        med_rec_tp = float(np.median([float(r.get("recommended_tp_r") or 2.5) for r in reviews]))
        med_rec_be = float(np.median([float(r.get("recommended_trail_be_r") or 1.3) for r in reviews]))

        chain = self._provider_chain(preferred_provider)
        if not chain:
            summary = (
                f"**Ringkasan Statistik Chart ({len(reviews)} trade tertutup):**\n"
                f"- Rata-rata Realized R: **{avg_realized_r:+.2f}R** vs Rata-rata Puncak Chart: **+{avg_peak_r:.2f}R** "
                f"(rata-rata **+{avg_left_r:.2f}R** tertinggal di chart).\n"
                f"- Rekomendasi Target TP Optimal: **{med_rec_tp:.1f}R** | Trigger Trailing BE: **+{med_rec_be:.1f}R**.\n"
                f"*(Isi `GROQ_API_KEY` atau `OPENROUTER_API_KEY` di Streamlit Secrets untuk narasi analisis mendalam dari LLM.)*"
            )
            return {"ok": True, "report": summary, "provider": "CHART_ENGINE"}

        compact_reviews = [
            {
                "symbol": r["symbol"],
                "bot": r.get("bot_id", "BOT_A"),
                "dir": r["direction"],
                "status": r["status"],
                "pnl": round(float(r["pnl_usdt"]), 2),
                "realized_r": round(float(r["realized_r"]), 2),
                "chart_peak_r": round(float(r["overall_max_r"]), 2),
                "tag": r.get("outcome_tag", ""),
                "lesson": r.get("lesson", ""),
            }
            for r in reviews[:25]
        ]
        compact_profs = [
            {
                "symbol": p["symbol"],
                "tag": p["behavior_tag"],
                "trades": p["total_trades"],
                "wr_pct": round(float(p["win_rate"]), 1),
                "avg_max_r": round(float(p.get("avg_max_r") or 0.0), 2),
                "learned_tp_r": round(float(p.get("learned_tp_r") or 0.0), 1),
            }
            for p in profiles[:20]
        ]
        sys_p = (
            "Anda adalah Quant Strategy Coach. Bedah riwayat hasil paper trading & data puncak chart M15 pengguna. "
            "Buat rekomendasi konkret bahasa Indonesia (maks 200 kata) dalam 3 poin: "
            "1) Evaluasi Profit/SL vs Potensi Puncak Chart (apakah TP/Trailing terlalu cepat), "
            "2) Settingan Parameter Optimal (Target TP R & Trailing BE R), "
            "3) Koin Terbaik vs Koin yang Sebaiknya Di-Ban."
        )
        usr_p = json.dumps({
            "aggregate": {
                "total_reviewed": len(reviews),
                "avg_realized_r": round(avg_realized_r, 2),
                "avg_chart_peak_r": round(avg_peak_r, 2),
                "avg_left_on_table_r": round(avg_left_r, 2),
                "suggested_tp_r": round(med_rec_tp, 1),
                "suggested_trail_be_r": round(med_rec_be, 1),
            },
            "recent_trade_reviews": compact_reviews,
            "coin_profiles": compact_profs,
        }, ensure_ascii=False)

        for provider, url, api_key, model in chain:
            try:
                text = self._call_chat_completion(
                    provider, url, api_key, model, sys_p, usr_p, max_tokens=500, json_mode=False
                )
                return {"ok": True, "report": text, "provider": f"{provider} ({model})"}
            except Exception:
                continue

        fallback_txt = (
            f"Rata-rata Realized R: **{avg_realized_r:+.2f}R** vs Puncak Chart: **+{avg_peak_r:.2f}R** "
            f"(tertinggal **+{avg_left_r:.2f}R**). Rekomendasi TP: **{med_rec_tp:.1f}R**, Trailing BE: **+{med_rec_be:.1f}R**."
        )
        return {"ok": True, "report": fallback_txt, "provider": "CHART_ENGINE"}

    def evaluate_entry_candidate(
        self,
        signal: dict,
        m15: pd.DataFrame | None,
        coin_profile: dict | None = None,
        btc_trend: dict | None = None,
        *,
        preferred_provider: str = "GROQ",
        min_confidence: int = 60,
    ) -> dict:
        """Optional pre-entry AI filter for BOT B (BOT A BB+RSI + AI). Never blocks if API key is missing."""
        chain = self._provider_chain(preferred_provider)
        if not chain:
            return {
                "approved": True,
                "decision": "NO_KEY_PASS",
                "confidence": 0,
                "reason": "API Key AI belum diisi; lanjut sinyal BOT A (BB+RSI).",
                "provider": "NONE",
            }
        micro = compute_coin_microstructure(m15, lookback=16)
        bars = []
        if m15 is not None and len(m15) > 0:
            for _, row in m15.tail(8).iterrows():
                bars.append({
                    "o": round(float(row["open"]), 6),
                    "h": round(float(row["high"]), 6),
                    "l": round(float(row["low"]), 6),
                    "c": round(float(row["close"]), 6),
                })
        payload = {
            "setup": {
                "symbol": signal.get("symbol"),
                "direction": signal.get("direction"),
                "entry": round(float(signal.get("entry") or 0), 6),
                "stop": round(float(signal.get("stop") or 0), 6),
                "touch_band": signal.get("m15_touch_band"),
                "rsi_prev": round(float(signal.get("rsi_previous") or 0), 2),
                "rsi_now": round(float(signal.get("rsi_current") or 0), 2),
                "adx_m15": round(float(signal.get("adx_m15") or 0), 1),
            },
            "btc_regime": (btc_trend or {}).get("regime", "UNKNOWN"),
            "microstructure": micro,
            "learned_profile": {
                "tag": (coin_profile or {}).get("behavior_tag", "NEW_UNRATED"),
                "trades": int((coin_profile or {}).get("total_trades") or 0),
                "win_rate": round(float((coin_profile or {}).get("win_rate") or 0), 1),
                "avg_max_r": round(float((coin_profile or {}).get("avg_max_r") or 0), 2),
            },
            "last_8_m15": bars,
        }
        sys_p = (
            "Anda adalah AI Filter untuk sinyal BB+RSI M15 Perpetual Futures. "
            "Setujui (APPROVE) jika struktur candle M15 mendukung pantulan/pullback bersih. "
            "Tolak (REJECT) hanya jika candle jelas jebakan wick panjang ekstrem atau koin terbukti CHOPPY_LOSER/WICK_HUNTER dengan win rate < 30%. "
            'Balas HANYA JSON: {"decision":"APPROVE atau REJECT","confidence":0-100,"reason":"alasan singkat max 140 karakter"}'
        )
        for provider, url, api_key, model in chain:
            try:
                raw = self._call_chat_completion(provider, url, api_key, model, sys_p, json.dumps(payload, ensure_ascii=False), max_tokens=180)
                parsed = _extract_json_object(raw)
                dec = str(parsed.get("decision") or "APPROVE").strip().upper()
                conf = max(0, min(100, int(round(float(parsed.get("confidence") or 75)))))
                reason = str(parsed.get("reason") or "Evaluasi AI")[:200]
                ok = (dec == "APPROVE") and (conf >= int(min_confidence))
                return {
                    "approved": ok,
                    "decision": "APPROVE" if ok else "REJECT",
                    "confidence": conf,
                    "reason": reason,
                    "provider": provider,
                }
            except Exception:
                continue
        return {
            "approved": True,
            "decision": "ERROR_PASS",
            "confidence": 0,
            "reason": "API AI timeout/error; otomatis lanjut sinyal BOT A.",
            "provider": "ERROR",
        }
