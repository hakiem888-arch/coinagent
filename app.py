"""CoinAgentX Dual-Bot Arena v7.4.0 — BOT A (BB+RSI) vs BOT B (BOT A + AI)."""
from __future__ import annotations

from contextlib import closing
from datetime import datetime
from hashlib import sha256
from zoneinfo import ZoneInfo
import json
import os
import time

import pandas as pd
import streamlit as st

# Read optional endpoint & proxy overrides before simple_engine imports market adapters.
for _env_key in (
    "COINAGENT_BYBIT_BASE",
    "COINAGENT_BYBIT_PROXY",
    "COINAGENT_BITGET_BASE",
    "COINAGENT_BITGET_PROXY",
    "COINAGENT_MARKET_PROXY",
):
    try:
        _val = st.secrets.get(_env_key, "")
    except Exception:
        _val = os.getenv(_env_key, "")
    if _val:
        os.environ[_env_key] = str(_val).strip()

from simple_engine import (
    APP_VERSION,
    BOT_A_ID,
    BOT_B_ID,
    BOT_LABELS,
    BOT_SHORT_LABELS,
    SIZING_MARGIN_PCT,
    SIZING_MARGIN_USD,
    SIZING_RISK_PCT,
    ScanSettings,
    SimpleTradingEngine,
    describe_trailing_state,
    evaluate_pair_guardrails,
    trade_financials,
)

WIB = ZoneInfo("Asia/Jakarta")
UI_ENGINE_KEY = f"{APP_VERSION}-instant-ui-v742"
UI_META_KEY = "ui_sidebar_settings_v740"


def secret_getter(name: str):
    try:
        return st.secrets.get(name, os.getenv(name, ""))
    except Exception:
        return os.getenv(name, "")


@st.cache_resource(show_spinner=False)
def get_engine(cache_key: str):
    _ = cache_key
    return SimpleTradingEngine(secret_getter=secret_getter)


def _safe_index(options: list, target, default_idx: int = 0) -> int:
    if not options:
        return 0
    if target in options:
        return options.index(target)
    try:
        t_float = float(target)
        for idx, item in enumerate(options):
            try:
                if abs(float(item) - t_float) < 1e-9:
                    return idx
            except (TypeError, ValueError):
                continue
    except (TypeError, ValueError):
        pass
    return max(0, min(int(default_idx), len(options) - 1))


def load_persisted_ui_settings(store) -> dict:
    """Load saved sidebar settings from Supabase/SQLite so page refresh (F5) never resets them."""
    if "persisted_ui_settings" in st.session_state:
        return dict(st.session_state["persisted_ui_settings"])
    loaded: dict = {}
    try:
        with closing(store.connect()) as conn:
            row = conn.execute("SELECT value FROM simple_meta WHERE key=?", (UI_META_KEY,)).fetchone()
        if row and row[0]:
            parsed = json.loads(str(row[0]))
            if isinstance(parsed, dict):
                loaded = parsed
    except Exception:
        loaded = {}
    st.session_state["persisted_ui_settings"] = loaded
    st.session_state["last_saved_ui_json"] = json.dumps(loaded, sort_keys=True) if loaded else ""
    return dict(loaded)


def save_persisted_ui_settings(store, settings_dict: dict) -> bool:
    """Automatically save sidebar settings to Supabase/SQLite whenever changed."""
    serialized = json.dumps(settings_dict, sort_keys=True, ensure_ascii=False)
    if serialized == st.session_state.get("last_saved_ui_json", ""):
        return False
    try:
        with closing(store.connect()) as conn:
            conn.execute(
                "INSERT INTO simple_meta(key,value) VALUES(?,?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (UI_META_KEY, serialized),
            )
            conn.commit()
        if hasattr(store, "_sync_to_supabase_rest"):
            try:
                store._sync_to_supabase_rest()
            except Exception:
                pass
        st.session_state["persisted_ui_settings"] = dict(settings_dict)
        st.session_state["last_saved_ui_json"] = serialized
        return True
    except Exception:
        return False


def reset_persisted_ui_settings(store) -> None:
    try:
        with closing(store.connect()) as conn:
            conn.execute("DELETE FROM simple_meta WHERE key=?", (UI_META_KEY,))
            conn.commit()
        if hasattr(store, "_sync_to_supabase_rest"):
            try:
                store._sync_to_supabase_rest()
            except Exception:
                pass
    except Exception:
        pass
    st.session_state.pop("persisted_ui_settings", None)
    st.session_state.pop("last_saved_ui_json", None)


def fmt_time(ms):
    if not ms:
        return "—"
    return datetime.fromtimestamp(int(ms) / 1000, WIB).strftime("%d-%m-%Y %H:%M:%S WIB")


def fmt_pf(pf: float) -> str:
    return "∞" if pf == float("inf") else f"{pf:.2f}"


def fmt_price(val):
    if val is None:
        return "—"
    v = float(val)
    av = abs(v)
    if av == 0:
        return 0.0
    if av < 0.001:
        return round(v, 8)
    if av < 0.1:
        return round(v, 6)
    if av < 100:
        return round(v, 4)
    return round(v, 2)


def fmt_remaining(ms: int) -> str:
    total_min = max(1, int(round(int(ms) / 60_000)))
    if total_min >= 60:
        hrs, mins = divmod(total_min, 60)
        return f"{hrs} jam {mins} mnt" if mins else f"{hrs} jam"
    return f"{total_min} menit"


def fmt_bot_badge(bot_id: str, adx_thr: float = 30.0) -> str:
    _ = adx_thr
    return "🤖 BOT A · BB+RSI" if bot_id == BOT_A_ID else "🧠 BOT B · BOT A + AI"


def build_equity_curve_df(snap: dict, settings: ScanSettings) -> pd.DataFrame:
    trades_a = [t for t in snap["trades_a"] if t["status"] != "OPEN"]
    trades_b = [t for t in snap["trades_b"] if t["status"] != "OPEN"]
    if not trades_a and not trades_b:
        return pd.DataFrame()

    adx_i = int(round(settings.adx_max_threshold))
    eq_a = float(snap["arena"]["bot_a"]["initial_equity"])
    eq_b = float(snap["arena"]["bot_b"]["initial_equity"])
    col_a = "BOT A (BB+RSI)"
    col_b = "BOT B (BOT A + AI)"

    events = []
    for t in trades_a:
        ts = int(t.get("closed_ms") or t.get("updated_ms") or t.get("opened_ms") or 0)
        events.append((ts, BOT_A_ID, float(t.get("pnl_usdt") or 0.0)))
    for t in trades_b:
        ts = int(t.get("closed_ms") or t.get("updated_ms") or t.get("opened_ms") or 0)
        events.append((ts, BOT_B_ID, float(t.get("pnl_usdt") or 0.0)))
    events.sort(key=lambda x: x[0])

    cur_a, cur_b = eq_a, eq_b
    start_ts = events[0][0] - 60_000
    points = [{"Waktu": datetime.fromtimestamp(start_ts / 1000, WIB), col_a: cur_a, col_b: cur_b}]
    for ts, bid, pnl in events:
        if bid == BOT_A_ID:
            cur_a += pnl
        else:
            cur_b += pnl
        points.append({"Waktu": datetime.fromtimestamp(ts / 1000, WIB), col_a: round(cur_a, 4), col_b: round(cur_b, 4)})
    return pd.DataFrame(points).set_index("Waktu")


def render_arena_scoreboard(snap: dict, settings: ScanSettings):
    adx_int = int(round(settings.adx_max_threshold))
    lbl_a = "BOT A · BB(20, 2) + RSI(14)"
    lbl_b = "BOT B · BOT A + AI"
    st.subheader(f"⚔️ Papan Skor Duel: {lbl_a} vs {lbl_b}")
    arena = snap["arena"]
    a = arena["bot_a"]
    b = arena["bot_b"]
    revs = snap.get("ai_trade_reviews") or []

    if arena["leader"] == "TIE":
        st.info(
            f"🤝 **Skor Sementara Seri** · Kedua bot masuk pada sinyal BB(20, 2) + RSI(14) yang sama "
            f"(Total sinyal: BOT A = {a['signals_count']} | BOT B = {b['signals_count']} · "
            f"Pelajaran AI Post-Trade: **{len(revs)}** trade dianalisis)."
        )
    else:
        win_label = lbl_a if arena["leader"] == BOT_A_ID else lbl_b
        st.success(
            f"🏆 **Pemimpin Sementara: {win_label}** · Unggul **+{arena['lead_usdt']:,.2f} USDT "
            f"(+{arena['lead_pct']:.2f}%)** · Pelajaran AI Post-Trade: **{len(revs)}** trade dianalisis."
        )

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown(f"#### 🤖 {lbl_a}")
        a1, a2, a3 = st.columns(3)
        a1.metric("Ekuitas BOT A", f"{a['equity']:,.2f} USDT", f"{a['total_pnl']:+,.2f} ({a['roi_pct']:+.2f}%)")
        a2.metric("Win Rate", f"{a['win_rate']:.1f}%", f"{a['wins']}W / {a['losses']}L / {a['breakevens']}BE")
        a3.metric("Aktif / Selesai", f"{a['active']} / {a['closed']}", f"PF {fmt_pf(a['profit_factor'])}")

    with col_b:
        st.markdown(f"#### 🧠 {lbl_b}")
        b1, b2, b3 = st.columns(3)
        b1.metric("Ekuitas BOT B", f"{b['equity']:,.2f} USDT", f"{b['total_pnl']:+,.2f} ({b['roi_pct']:+.2f}%)")
        b2.metric("Win Rate", f"{b['win_rate']:.1f}%", f"{b['wins']}W / {b['losses']}L / {b['breakevens']}BE")
        b3.metric("Aktif / Selesai", f"{b['active']} / {b['closed']}", f"PF {fmt_pf(b['profit_factor'])}")

    strat_a = f"BB(20, 2) + RSI(14) M15 (Tanpa ADX) · TP {settings.tp_multiple:g}R & BE +1.2R"
    strat_b = "BOT A (BB+RSI) + Pembelajaran Chart AI & Exit Adaptif (TP & BE per koin)"
    comp_rows = [
        {"Metrik": "Strategi", lbl_a: strat_a, lbl_b: strat_b},
        {"Metrik": "Modal Awal (USDT)", lbl_a: f"{a['initial_equity']:,.2f}", lbl_b: f"{b['initial_equity']:,.2f}"},
        {"Metrik": "Ekuitas Saat Ini (USDT)", lbl_a: f"{a['equity']:,.2f}", lbl_b: f"{b['equity']:,.2f}"},
        {"Metrik": "Total PnL (USDT / %)", lbl_a: f"{a['total_pnl']:+,.2f} ({a['roi_pct']:+.2f}%)", lbl_b: f"{b['total_pnl']:+,.2f} ({b['roi_pct']:+.2f}%)"},
        {"Metrik": "Realized / Unrealized (USDT)", lbl_a: f"{a['realized']:+,.2f} / {a['unrealized']:+,.2f}", lbl_b: f"{b['realized']:+,.2f} / {b['unrealized']:+,.2f}"},
        {"Metrik": "Total Sinyal Lolos", lbl_a: str(a["signals_count"]), lbl_b: str(b["signals_count"])},
        {"Metrik": "Posisi Aktif / Trade Selesai", lbl_a: f"{a['active']} / {a['closed']}", lbl_b: f"{b['active']} / {b['closed']}"},
        {"Metrik": "Win / Loss / BE", lbl_a: f"{a['wins']} / {a['losses']} / {a['breakevens']}", lbl_b: f"{b['wins']} / {b['losses']} / {b['breakevens']}"},
        {"Metrik": "Win Rate (%)", lbl_a: f"{a['win_rate']:.1f}%", lbl_b: f"{b['win_rate']:.1f}%"},
        {"Metrik": "Rata-rata Win / Loss (USDT)", lbl_a: f"{a['avg_win']:+,.2f} / {a['avg_loss']:+,.2f}", lbl_b: f"{b['avg_win']:+,.2f} / {b['avg_loss']:+,.2f}"},
        {"Metrik": "Profit Factor", lbl_a: fmt_pf(a["profit_factor"]), lbl_b: fmt_pf(b["profit_factor"])},
        {"Metrik": "Max Drawdown Realized (%)", lbl_a: f"{a['max_drawdown_pct']:.2f}%", lbl_b: f"{b['max_drawdown_pct']:.2f}%"},
    ]
    st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

    curve_df = build_equity_curve_df(snap, settings)
    if not curve_df.empty:
        st.caption("Kurva Ekuitas Realized (BOT A vs BOT B)")
        st.line_chart(curve_df)


def render_guardrails_panel(snap: dict, settings: ScanSettings):
    if not settings.guardrails_enabled:
        return
    now_ms = int(time.time() * 1000)
    blocked_a = evaluate_pair_guardrails(snap["trades_a"], now_ms, settings, bot_id=BOT_A_ID)
    blocked_b = evaluate_pair_guardrails(snap["trades_b"], now_ms, settings, bot_id=BOT_B_ID) if settings.dual_bot_enabled else {}
    combined = list(blocked_a.values()) + list(blocked_b.values())
    combined.sort(key=lambda x: (-x["level"], -x["remaining_ms"], x["bot_id"]))

    if not combined:
        st.caption(
            f"🛡️ Memori SL Aktif per Bot (Level 1: Cooldown {settings.sl_cooldown_minutes}m · "
            f"Level 2: Auto-Mute {settings.mute_hours}j setelah {settings.max_consecutive_sl}x SL beruntun) — "
            "saat ini belum ada pair yang ditahan."
        )
        return

    with st.expander(f"🛡️ Memori SL Aktif — {len(combined)} blokir aktif (BOT A: {len(blocked_a)} · BOT B: {len(blocked_b)})", expanded=True):
        rows = []
        for item in combined:
            rows.append({
                "Bot": fmt_bot_badge(item["bot_id"], settings.adx_max_threshold),
                "Pair": item["symbol"],
                "Tindakan Bot": item["label"],
                "SL Beruntun": f"{item['consecutive_losses']}x",
                "Sisa Waktu": fmt_remaining(item["remaining_ms"]),
                "Aktif Kembali (WIB)": fmt_time(item["until_ms"]),
                "SL Terakhir (WIB)": fmt_time(item["last_loss_ms"]),
                "Status Terakhir": item["last_status"],
                "PnL Terakhir (USDT)": round(float(item["last_pnl_usdt"]), 4),
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def render_post_trade_ai_panels(engine, snap: dict, settings: ScanSettings):
    revs = snap.get("ai_trade_reviews") or []
    profs = snap.get("coin_profiles") or []
    avail = engine.ai_learner.available_providers()

    if settings.ai_gatekeeper_enabled and not any(avail.values()):
        st.info(
            "ℹ️ **API Key LLM belum terdeteksi** (`GROQ_API_KEY` / `OPENROUTER_API_KEY`). "
            "Bot tetap menghitung **Puncak Chart Tertinggi (MFE/MAE)** dan pelajaran otomatis per trade; "
            "isi `GROQ_API_KEY` di Streamlit Secrets untuk narasi pembelajaran AI mendalam."
        )

    # 1. Post-Trade AI Chart & PnL Learning Table
    with st.expander(
        f"📚 Pembelajaran AI Post-Trade & Analisis Puncak Chart ({len(revs)} trade dipelajari)",
        expanded=True,
    ):
        opt_c1, opt_c2 = st.columns([1.4, 2.6])
        if opt_c1.button(
            "🔍 Sintesis Rekomendasi Optimasi Profit (AI)",
            use_container_width=True,
            key="ai_synth_lessons_btn",
            disabled=len(revs) == 0,
        ):
            with st.spinner("AI sedang merangkum seluruh hasil trade & puncak chart untuk rekomendasi parameter…"):
                synth = engine.ai_learner.synthesize_strategy_lessons(
                    revs, profs, preferred_provider=settings.ai_provider
                )
            st.session_state["last_ai_strategy_synth"] = synth

        opt_c2.caption(
            "Setiap kali trade BOT A atau BOT B selesai, bot membaca **profit/SL aktual**, **harga tertinggi/terendah chart M15 "
            "selama & 2 jam setelah trade (`Max R`)**, lalu menyetel target TP & Trailing BE optimal untuk BOT B."
        )

        last_synth = st.session_state.get("last_ai_strategy_synth")
        if last_synth and last_synth.get("ok"):
            st.success(f"**🧠 Rangkuman Optimasi AI ({last_synth.get('provider', '')}):**\n\n{last_synth.get('report', '')}")

        if revs:
            # Summary metrics of chart peaks vs realized
            avg_real_r = sum(float(r.get("realized_r") or 0.0) for r in revs) / len(revs)
            avg_peak_r = sum(float(r.get("overall_max_r") or 0.0) for r in revs) / len(revs)
            avg_left_r = sum(float(r.get("left_on_table_r") or 0.0) for r in revs) / len(revs)
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Total Trade Dianalisis", len(revs))
            m2.metric("Rata-rata Hasil Aktual", f"{avg_real_r:+.2f}R")
            m3.metric("Rata-rata Puncak Chart", f"+{avg_peak_r:.2f}R")
            m4.metric("Rata-rata Profit Tertinggal", f"+{avg_left_r:.2f}R")

            outcome_badges = {
                "OPTIMAL_WIN": "🏆 OPTIMAL_WIN",
                "EARLY_BE_EXIT": "⚡ EARLY_BE_EXIT",
                "TP_TOO_EARLY": "🚀 TP_TOO_EARLY",
                "SL_WICK_SWEEP": "🪝 SL_WICK_SWEEP",
                "WRONG_MOMENTUM": "📉 WRONG_MOMENTUM",
            }
            df_rev = pd.DataFrame([{
                "Waktu Tutup (WIB)": fmt_time(r.get("closed_ms")),
                "Bot": fmt_bot_badge(r.get("bot_id", BOT_A_ID), settings.adx_max_threshold),
                "Pair": r["symbol"],
                "Arah": "🟢 LONG" if r["direction"] == "LONG" else "🔴 SHORT",
                "Status": r["status"],
                "Profit / SL (USDT)": round(float(r["pnl_usdt"]), 4),
                "Hasil (R)": f"{float(r['realized_r']):+.2f}R",
                "Entry → Exit": f"{fmt_price(r['entry_price'])} → {fmt_price(r['exit_price'])}",
                "Chart Tertinggi (In-Trade)": f"{fmt_price(r['peak_price_in_trade'])} (+{float(r['max_r_in_trade']):.2f}R)",
                "Chart 2j Pasca-Exit": f"{fmt_price(r['post_exit_peak_price'])} (+{float(r['post_exit_max_r']):.2f}R)",
                "Puncak Maks Chart": f"{fmt_price(r['overall_peak_price'])} (+{float(r['overall_max_r']):.2f}R)",
                "Diagnosis AI": outcome_badges.get(r.get("outcome_tag", ""), r.get("outcome_tag", "—")),
                "Rekomendasi AI": f"TP {float(r.get('recommended_tp_r') or 2.5):.1f}R · BE +{float(r.get('recommended_trail_be_r') or 1.3):.1f}R",
                "Sumber": r.get("provider") or "—",
                "Pelajaran AI": r.get("lesson") or "—",
                "Saran Optimasi": r.get("improvement_tip") or "—",
            } for r in revs])
            st.dataframe(df_rev, use_container_width=True, hide_index=True)

            st.download_button(
                label="Download Log Pembelajaran AI & Puncak Chart (CSV)",
                data=df_rev.to_csv(index=False).encode("utf-8"),
                file_name=f"coinagentx_ai_post_trade_lessons_{datetime.now(WIB).strftime('%Y%m%d_%H%M')}.csv",
                mime="text/csv",
            )
        else:
            st.caption(
                "Belum ada trade tertutup yang dianalisis. Begitu ada posisi BOT A atau BOT B menyentuh TP, Trailing, atau SL, "
                "hasil pembelajaran AI & puncak chart tertinggi langsung muncul otomatis di sini."
            )

    # 2. Learned Coin Memory Profiles
    with st.expander(f"🧠 Memori Sifat Koin & Parameter Adaptif ({len(profs)} pair)", expanded=len(profs) > 0):
        if profs:
            tag_icons = {
                "STABLE_TRENDER": "🟢 STABLE_TRENDER",
                "WICK_HUNTER": "🟠 WICK_HUNTER",
                "CHOPPY_LOSER": "🔴 CHOPPY_LOSER",
                "VOLATILE_WILD": "🟣 VOLATILE_WILD",
                "NEUTRAL_OBSERVED": "⚪ NEUTRAL",
                "NEW_UNRATED": "🆕 NEW_UNRATED",
            }
            df_prof = pd.DataFrame([{
                "Pair": p["symbol"],
                "Sifat Koin": tag_icons.get(p["behavior_tag"], p["behavior_tag"]),
                "Trade": int(p["total_trades"]),
                "Win Rate": f"{float(p['win_rate']):.1f}%",
                "Avg PnL": round(float(p["avg_pnl_usdt"]), 2),
                "Avg Puncak Chart": f"+{float(p.get('avg_max_r') or 0.0):.2f}R",
                "TP Adaptif BOT B": f"{float(p.get('learned_tp_r') or 0.0):.1f}R" if float(p.get("learned_tp_r") or 0) > 0 else "3.0R (Default)",
                "BE Adaptif BOT B": f"+{float(p.get('learned_trail_be_r') or 0.0):.1f}R" if float(p.get("learned_trail_be_r") or 0) > 0 else "+1.5R (Default)",
                "Quick-SL ≤30m": f"{int(p['quick_sl_count'])} ({float(p.get('quick_sl_rate') or 0):.0f}%)",
                "Rasio Wick M15": f"{float(p['avg_wick_ratio']) * 100:.0f}%",
                "Vol M15 (%)": f"{float(p['avg_range_pct']):.2f}%",
                "Catatan AI Terakhir": p.get("ai_notes") or "—",
                "Update (WIB)": fmt_time(p.get("updated_ms")),
            } for p in profs])
            st.dataframe(df_prof, use_container_width=True, hide_index=True)
        else:
            st.caption("Profil sifat koin otomatis terisi saat bot menemukan sinyal atau menutup posisi.")


def render_ban_30d_panel(engine, snap: dict, settings: ScanSettings):
    active_bans = snap.get("active_bans") or {}
    with st.expander(
        f"🚫 Daftar Ban 30 Hari & Anti-Gorengan ({len(active_bans)} pair diblokir)",
        expanded=len(active_bans) > 0,
    ):
        bc1, bc2, bc3 = st.columns([1.4, 1.8, 0.8])
        ban_sym_in = bc1.text_input("Ban Pair Manual (30 Hari)", placeholder="Contoh: WLFIUSDT", key="ar_ban_sym").strip().upper().replace("-", "")
        ban_note_in = bc2.text_input("Alasan (opsional)", value="Koin gorengan / spike liar", key="ar_ban_note").strip()
        if bc3.button("🚫 Ban 30 Hari", use_container_width=True, key="ar_ban_btn") and ban_sym_in:
            norm_sym = ban_sym_in if ban_sym_in.endswith("USDT") else f"{ban_sym_in}USDT"
            engine.store.ban_symbol(norm_sym, "MANUAL_BAN", ban_note_in or "Ban manual 30 hari", ban_days=settings.ban_days)
            st.success(f"{norm_sym} diban selama {settings.ban_days} hari.")
            st.rerun()

        if active_bans:
            ban_rows = []
            for b in active_bans.values():
                sisa = "Permanen (Secrets)" if b["permanent"] else f"{max(1, int(round(b['remaining_ms'] / 86_400_000)))} hari"
                ban_rows.append({
                    "Pair": b["symbol"],
                    "Pemicu": b["reason"],
                    "Detail": b["detail"],
                    "Sisa Ban": sisa,
                    "Bebas Pada (WIB)": "Permanen" if b["permanent"] else fmt_time(b["until_ms"]),
                    "Sumber": b["source"],
                })
            st.dataframe(pd.DataFrame(ban_rows), use_container_width=True, hide_index=True)

            db_bannable = [b["symbol"] for b in active_bans.values() if b["source"] == "DATABASE"]
            if db_bannable:
                uc1, uc2 = st.columns([2, 1])
                unban_pick = uc1.selectbox("Cabut ban pair:", db_bannable, key="ar_unban_pick")
                if uc2.button("✅ Unban Pair", use_container_width=True, key="ar_unban_btn"):
                    engine.store.unban_symbol(unban_pick)
                    st.rerun()
        else:
            st.caption(
                f"Belum ada pair diban. Auto-Ban {settings.ban_days} hari aktif untuk "
                f"Spike M15 ≥ {settings.max_m15_spike_pct:g}%, Perubahan 24j ≥ ±{settings.max_24h_change_pct:g}%, "
                f"atau {settings.max_sl_7d_for_ban}x total SL dalam 7 hari."
            )


def render_telegram_analysis_table(all_passed: list[dict], adx_thr: float):
    st.subheader("Tabel Hasil Analisis — Lolos Alert Telegram")

    sent_only_list = [s for s in all_passed if s["telegram_sent"]]
    cnt_a = sum(1 for s in all_passed if s.get("bot_id", BOT_A_ID) == BOT_A_ID)
    cnt_b = sum(1 for s in all_passed if s.get("bot_id") == BOT_B_ID)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Sinyal Lolos", len(all_passed))
    m2.metric("Terkirim ke Telegram", len(sent_only_list))
    m3.metric("Sinyal BOT A (BB+RSI)", cnt_a)
    m4.metric("Sinyal BOT B (BOT A + AI)", cnt_b)

    f1, f2, f3, f4 = st.columns([1.2, 1.2, 0.9, 1.1])
    bot_filter = f1.selectbox("Filter Bot", ["Semua Bot", BOT_SHORT_LABELS[BOT_A_ID], BOT_SHORT_LABELS[BOT_B_ID]], index=0)
    only_sent = f2.toggle("Hanya berstatus 'Terkirim'", value=False)
    dir_filter = f3.selectbox("Filter Arah", ["Semua", "LONG", "SHORT"], index=0)
    pair_query = f4.text_input("Cari Pair", placeholder="Contoh: BTCUSDT").strip().upper()

    filtered = []
    for s in all_passed:
        bid = s.get("bot_id", BOT_A_ID)
        if bot_filter == BOT_SHORT_LABELS[BOT_A_ID] and bid != BOT_A_ID:
            continue
        if bot_filter == BOT_SHORT_LABELS[BOT_B_ID] and bid != BOT_B_ID:
            continue
        if only_sent and not s["telegram_sent"]:
            continue
        if dir_filter != "Semua" and s["direction"] != dir_filter:
            continue
        if pair_query and pair_query not in str(s["symbol"]).upper():
            continue
        filtered.append(s)

    if not filtered:
        st.info("Belum ada data analisis yang cocok dengan filter alert Telegram.")
        return

    rows = []
    for s in filtered:
        target_val = float(s["target"])
        bid = s.get("bot_id", BOT_A_ID)
        rows.append({
            "Waktu Alert (WIB)": fmt_time(s["created_ms"]),
            "Bot": fmt_bot_badge(bid, adx_thr),
            "Pair": s["symbol"],
            "Arah": "🟢 BUY / LONG" if s["direction"] == "LONG" else "🔴 SELL / SHORT",
            "Setup M15": f"Touch {s['touch_band']}",
            "RSI(14) M15": f"{s['rsi_previous']:.2f} → {s['rsi_current']:.2f}",
            "Delta RSI": f"{s['delta_rsi']:+.2f}",
            "Entry": fmt_price(s["entry"]),
            "SL Awal": fmt_price(s["stop"]),
            "Take Profit": fmt_price(target_val) if target_val > 0 else "Open (Trail)",
            "Risiko SL (%)": round(float(s["sl_pct"]), 3),
            "Target TP (%)": round(float(s["tp_pct"]), 3) if target_val > 0 else "Trailing",
            "R:R": f"1 : {s['rr_ratio']:.2f}" if target_val > 0 else "Trailing",
            "Candle M15 (WIB)": fmt_time(s["m5_close_ms"]),
            "Sumber Market": s["provider"],
            "Status Paper": s["paper_status"],
            "Status Alert Tele": "✅ Terkirim" if s["telegram_sent"] else s["alert_status"],
        })

    df_tele = pd.DataFrame(rows)
    st.dataframe(df_tele, use_container_width=True, hide_index=True)

    st.download_button(
        label="Download Tabel Analisis (CSV)",
        data=df_tele.to_csv(index=False).encode("utf-8"),
        file_name=f"coinagentx_arena_alert_telegram_{datetime.now(WIB).strftime('%Y%m%d_%H%M')}.csv",
        mime="text/csv",
    )


def render_dashboard(engine, settings: ScanSettings, auto_scan: bool):
    adx_int = int(round(settings.adx_max_threshold))
    st.title("CoinAgentX · BOT A (BB+RSI) vs BOT B (BOT A + AI)")
    trail_badge = "Step R-Multiple Trailing ON" if settings.trailing_stop_enabled else "Fixed SL"
    tp_badge = f"TP {settings.tp_multiple:g}R" if settings.tp_multiple > 0 else "TP Open (Trailing)"
    if settings.sizing_mode == SIZING_MARGIN_USD:
        size_badge = f"Margin {settings.margin_usd:g} USDT × {settings.leverage}x"
    elif settings.sizing_mode == SIZING_MARGIN_PCT:
        size_badge = f"Margin {settings.margin_pct:g}% Modal × {settings.leverage}x"
    else:
        size_badge = f"Risk {settings.risk_pct:g}% (Max {settings.leverage}x)"
    mode_badge = "BOT A (BB+RSI) vs BOT B (BOT A + AI)" if settings.dual_bot_enabled else "Mode Tunggal BOT A (BB+RSI)"
    sl_badge = f"SL {settings.min_sl_pct:g}%–{settings.max_sl_pct:g}%" if settings.sl_filter_enabled else "SL Bebas"
    lev_badge = f"Auto-Lev ≤{int(settings.max_sl_roe_pct)}% ROE" if settings.auto_leverage_enabled else "Lev Tetap"
    st.caption(f"Versi {APP_VERSION} · {mode_badge} · {size_badge} · {sl_badge} · {lev_badge} · {trail_badge} · {tp_badge}")
    st.warning("Mode simulasi saja. Aplikasi tidak mengirim order ke Binance, Bybit, atau Bitget.")

    if not getattr(engine.store, "is_persistent_cloud", bool(engine.store.pg_url)):
        st.error(
            "⚠️ Penyimpanan masih memakai SQLite lokal (sementara). Catatan paper trading akan hilang saat "
            "update/reboot Streamlit Cloud. Isi `DATABASE_URL` (Supabase Transaction Pooler) atau "
            "`SUPABASE_URL` + `SUPABASE_SERVICE_ROLE_KEY` di Streamlit Secrets."
        )
    elif getattr(engine.store, "restored_from_supabase", False):
        st.info(f"☁️ {engine.store.last_supabase_sync_note}")

    manual_scan = st.button("Scan sekarang (BOT A & BOT B)", type="primary", use_container_width=False)
    last_tick = float(st.session_state.get("simple_last_scan_monotonic", 0.0))

    # On initial page open (last_tick == 0), render the full dashboard FIRST so UI never freezes on loading!
    # The background auto-scan fragment will automatically run the first scan ~3 seconds after UI appears.
    if last_tick == 0.0 and not manual_scan:
        st.session_state["simple_last_scan_monotonic"] = time.monotonic() - max(0.0, float(settings.interval_seconds) - 3.0)
        due = False
    else:
        due = auto_scan and (time.monotonic() - last_tick >= max(10.0, float(settings.interval_seconds) - 5.0))

    if manual_scan or due:
        with st.spinner("Memindai market Futures untuk BOT A (BB+RSI) vs BOT B (BOT A + AI)…"):
            report = engine.scan(settings, force=manual_scan)
        st.session_state["simple_last_scan_monotonic"] = time.monotonic()
        st.session_state["simple_last_report"] = report
        if report.get("status") == "FAILED":
            st.error(report.get("error", "Scan gagal"))
        elif report.get("status") == "BUSY":
            st.info(report.get("note", "Scanner sedang berjalan."))
        else:
            cnt_a = len(report.get("signals_bot_a") or [])
            cnt_b = len(report.get("signals_bot_b") or [])
            dur = float(report.get("duration_seconds") or 0.0)
            scn = int(report.get("scanned") or 0)
            g_skip = int(report.get("guardrail_skipped") or 0)
            sl_skip = int(report.get("sl_filtered") or 0)
            extra_txt = ""
            if g_skip:
                extra_txt += f" · {g_skip} ditahan memori SL"
            if sl_skip:
                extra_txt += f" · {sl_skip} disaring SL%"
            b_skip = int(report.get("ban_skipped") or 0)
            if b_skip:
                extra_txt += f" · {b_skip} diblokir ban 30h"
            ai_rev = int(report.get("ai_reviews_created") or 0)
            if ai_rev:
                extra_txt += f" · 📚 {ai_rev} trade dipelajari AI"
            btc_reg = (report.get("btc_trend") or {}).get("regime", "—")
            h1_c = int(report.get("h1_checked") or 0)
            st.success(
                f"Scan selesai dalam {dur:.1f} detik · BTC: {btc_reg} · {scn} pair M15 (H1: {h1_c}){extra_txt} · "
                f"Sinyal baru: BOT A = {cnt_a} | BOT B = {cnt_b}."
            )

    if auto_scan and "simple_last_report" not in st.session_state:
        st.info("⚡ Dashboard dimuat instan. Scan market pertama berjalan otomatis dalam ~3 detik…")

    snap = engine.store.dashboard_snapshot(settings.initial_equity, signal_limit=250)
    report = st.session_state.get("simple_last_report") or {}
    last_run = snap["latest_run"] or {}
    provider = report.get("provider") or last_run.get("provider") or "Belum terhubung"
    kind = report.get("instrument_kind") or last_run.get("instrument_kind") or "—"
    storage_short = "Supabase PostgreSQL" if engine.store.pg_url else ("Supabase REST" if engine.store.is_persistent_cloud else "SQLite Lokal")

    c1, c2, c3 = st.columns(3)
    c1.metric("Sumber market", provider)
    c2.metric("Instrumen", kind.replace("_", " "))
    c3.metric("Database", storage_short)

    btc_t = (report.get("btc_trend") or snap.get("btc_trend") or {})
    if btc_t.get("summary"):
        if btc_t.get("regime") == "BULLISH":
            st.success(f"🧭 Filter Tren BTC: **{btc_t['summary']}**")
        elif btc_t.get("regime") == "BEARISH":
            st.warning(f"🧭 Filter Tren BTC: **{btc_t['summary']}**")
        else:
            st.info(f"🧭 Filter Tren BTC: **{btc_t['summary']}**")

    render_arena_scoreboard(snap, settings)
    render_post_trade_ai_panels(engine, snap, settings)
    render_guardrails_panel(snap, settings)
    render_ban_30d_panel(engine, snap, settings)

    st.divider()
    render_telegram_analysis_table(snap["telegram_signals"], settings.adx_max_threshold)

    st.divider()
    st.subheader("Paper trading aktif (Perpetual · Step R-Multiple Trailing Stop)")
    active_all = snap["active_trades"]
    active_filter = st.radio(
        "Tampilkan posisi aktif:",
        ["Semua Bot", BOT_SHORT_LABELS[BOT_A_ID], BOT_SHORT_LABELS[BOT_B_ID]],
        horizontal=True,
        key="active_bot_filter",
    )
    active_filtered = [
        t for t in active_all
        if active_filter == "Semua Bot"
        or (active_filter == BOT_SHORT_LABELS[BOT_A_ID] and t.get("bot_id", BOT_A_ID) == BOT_A_ID)
        or (active_filter == BOT_SHORT_LABELS[BOT_B_ID] and t.get("bot_id") == BOT_B_ID)
    ]
    if active_filtered:
        active_rows = []
        for t in active_filtered:
            tstate = describe_trailing_state(t)
            fin = trade_financials(t)
            active_rows.append({
                "Bot": fmt_bot_badge(t.get("bot_id", BOT_A_ID), settings.adx_max_threshold),
                "Pair": t["symbol"],
                "Arah": "🟢 LONG" if t["direction"] == "LONG" else "🔴 SHORT",
                "Entry": fmt_price(t["entry"]),
                "Margin (USDT)": round(fin["margin_usdt"], 2),
                "Nilai Posisi (USDT)": round(fin["notional_usdt"], 2),
                "Leverage": f"{t['leverage']}x",
                "SL Awal": fmt_price(tstate["initial_stop"]),
                "SL Aktif (Trail)": fmt_price(t["stop"]),
                "Status Trailing": tstate["trail_stage"],
                "TP": fmt_price(t["target"]) if float(t["target"] or 0) > 0 else "Open (Trail)",
                "Mark": fmt_price(t["mark_price"]),
                "Profit (R)": f"{tstate['current_r']:+.2f}R",
                "Unrealized PnL (USDT)": round(fin["pnl_usdt"], 4),
                "ROE (%)": f"{fin['roe_pct']:+.2f}%",
            })
        st.dataframe(pd.DataFrame(active_rows), use_container_width=True, hide_index=True)
    else:
        st.caption("Tidak ada posisi paper yang sedang terbuka untuk filter ini.")

    with st.expander("Riwayat paper trading (BOT A & BOT B)"):
        closed = snap["closed_trades"][:250]
        hist_filter = st.radio(
            "Filter riwayat:",
            ["Semua Bot", BOT_SHORT_LABELS[BOT_A_ID], BOT_SHORT_LABELS[BOT_B_ID]],
            horizontal=True,
            key="history_bot_filter",
        )
        closed_filtered = [
            t for t in closed
            if hist_filter == "Semua Bot"
            or (hist_filter == BOT_SHORT_LABELS[BOT_A_ID] and t.get("bot_id", BOT_A_ID) == BOT_A_ID)
            or (hist_filter == BOT_SHORT_LABELS[BOT_B_ID] and t.get("bot_id") == BOT_B_ID)
        ]
        if closed_filtered:
            hist_rows = []
            for t in closed_filtered:
                fin = trade_financials(t)
                hist_rows.append({
                    "Bot": fmt_bot_badge(t.get("bot_id", BOT_A_ID), settings.adx_max_threshold),
                    "Pair": t["symbol"],
                    "Arah": t["direction"],
                    "Entry": fmt_price(t["entry"]),
                    "Margin (USDT)": round(fin["margin_usdt"], 2),
                    "Nilai Posisi (USDT)": round(fin["notional_usdt"], 2),
                    "Leverage": f"{t['leverage']}x",
                    "SL Terakhir": fmt_price(t["stop"]),
                    "Exit": fmt_price(t["exit_price"]) if t["exit_price"] is not None else "—",
                    "Status": t["status"],
                    "PnL (USDT)": round(fin["pnl_usdt"], 4),
                    "ROE (%)": f"{fin['roe_pct']:+.2f}%",
                    "Waktu buka": fmt_time(t["opened_ms"]),
                    "Waktu tutup": fmt_time(t["closed_ms"]),
                })
            df_closed = pd.DataFrame(hist_rows)
            st.dataframe(df_closed, use_container_width=True, hide_index=True)
            st.download_button(
                label="Download Riwayat Trade (CSV)",
                data=df_closed.to_csv(index=False).encode("utf-8"),
                file_name=f"coinagentx_arena_trades_{datetime.now(WIB).strftime('%Y%m%d_%H%M')}.csv",
                mime="text/csv",
            )
        else:
            st.caption("Belum ada posisi yang ditutup.")

    with st.expander("Status scanner & diagnosa provider"):
        st.write({
            "Status scan terakhir": last_run.get("status", "Belum ada scan"),
            "Waktu scan terakhir": fmt_time(last_run.get("at_ms")),
            "Pair diperiksa": last_run.get("scanned", 0),
            "Total sinyal baru (A+B)": last_run.get("signals", 0),
            "Pair gagal dibaca": last_run.get("failed", 0),
            "Catatan": last_run.get("note", ""),
            "Failover aktif": getattr(engine.market, "failover_reason", None) or "Tidak ada",
            "Mode Arena": mode_badge,
            "Mode Ukuran Posisi": size_badge,
            "Filter Rentang SL%": f"{settings.min_sl_pct:g}% – {settings.max_sl_pct:g}%" if settings.sl_filter_enabled else "Nonaktif",
            "Auto-Leverage Anti-Liq": f"Aktif (Maks SL ROE {int(settings.max_sl_roe_pct)}%)" if settings.auto_leverage_enabled else "Nonaktif",
            "Trailing Stop": "Step R-Multiple (Aktif)" if settings.trailing_stop_enabled else "Nonaktif",
            "Target TP BOT A": f"{settings.tp_multiple:g}R" if settings.tp_multiple > 0 else "Open (Trailing Only)",
            "BOT B Adaptive Exit": "Aktif (TP & BE menyesuaikan pelajaran AI per koin)" if settings.bot_b_adaptive_exit else "Nonaktif",
            "Telegram": "Terkonfigurasi" if engine.telegram_configured else "Belum dikonfigurasi",
            "Database": getattr(engine.store, "storage_label", "PostgreSQL" if engine.store.pg_url else "SQLite"),
            "Settingan Sidebar": "Tersimpan otomatis di Supabase (anti-reset saat F5)",
        })
        b1, b2 = st.columns(2)
        check_prov = b1.button("Cek koneksi provider (Binance / Bybit / Bitget)")
        check_db = b2.button("Cek koneksi & simpan Supabase")
        if check_db:
            db_health = engine.store.verify_persistence_health()
            if db_health.get("ok"):
                st.success(f"✅ {db_health['label']} — {db_health['detail']}")
            else:
                st.error(f"❌ {db_health['label']} — {db_health['detail']}")
        if check_prov:
            diag = engine.market.verify_futures_providers()
            diag_rows = []
            for tier_key in ("primary", "fallback", "tertiary"):
                if tier_key in diag:
                    d = diag[tier_key]
                    diag_rows.append({
                        "Tier": tier_key.upper(),
                        "Provider": d["provider"],
                        "Instrumen": d["instrument_kind"],
                        "Status": "✅ OK" if d["ok"] else "❌ Gagal",
                        "HTTP": d["http_status"] or "—",
                        "Kelas Error": d["error_class"] or "—",
                        "Detail": d["error_detail"] or "Normal",
                    })
            st.dataframe(pd.DataFrame(diag_rows), use_container_width=True, hide_index=True)
        if report.get("errors"):
            st.write("Kesalahan pair terakhir:")
            for error in report["errors"][:8]:
                st.caption(error)

    with st.expander("Logika Duel BOT A (BB+RSI) vs BOT B (BOT A + AI)"):
        st.markdown(
            "**🤖 BOT A — BB(20, 2) + RSI(14) M15 (Tanpa ADX):**\n"
            "- Masuk saat pullback M15 menyentuh Lower/Upper BB(20, 2) atau EMA 20 dengan RSI(14) M15 ≤ 40 (LONG) / ≥ 60 (SHORT), dikonfirmasi candle M15 berikutnya searah (tanpa filter ADX).\n\n"
            "**🧠 BOT B — BOT A + AI:**\n"
            "- Mengambil dasar sinyal **BB(20, 2) + RSI(14)** yang sama seperti BOT A, ditambah kecerdasan AI:\n"
            "  1. **Post-Trade Chart & PnL Learner:** Setelah setiap posisi ditutup, AI membaca hasil profit/SL dan harga tertinggi/terendah chart M15 selama & 2 jam pasca-exit (`Max R`), lalu menyetel **Target TP (`learned_tp_r`)** dan **Trailing BE (`learned_trail_be_r`)** optimal per koin.\n"
            "  2. **Opsional AI Saring Entry:** Bisa diaktifkan dari sidebar bila ingin AI ikut menyaring candle jebakan sebelum BOT B masuk."
        )


def inject_anti_blank_watchdog() -> None:
    """Prevent blank/white screen after idle tab or mobile screen sleep and recover WebSocket disconnects."""
    st.components.v1.html(
        """
        <script>
        (function() {
            const parentWin = window.parent;
            if (!parentWin || parentWin.__coinagentWatchdogInstalled) return;
            parentWin.__coinagentWatchdogInstalled = true;

            let hiddenAt = null;
            parentWin.document.addEventListener("visibilitychange", function() {
                if (parentWin.document.hidden) {
                    hiddenAt = Date.now();
                } else if (hiddenAt && (Date.now() - hiddenAt > 75000)) {
                    // Reload cleanly if tab/phone slept > 75s so Streamlit WebSocket never hangs blank
                    parentWin.location.reload();
                }
            });

            // Check every 15s: if Streamlit root container is empty/blank or disconnected overlay stuck, reload
            setInterval(function() {
                try {
                    const doc = parentWin.document;
                    const appRoot = doc.querySelector('[data-testid="stAppViewContainer"]');
                    const txtLen = appRoot ? (appRoot.innerText || "").trim().length : 0;
                    const connStatus = doc.querySelector('[data-testid="stConnectionStatus"]');
                    const isDisconnected = connStatus && /connecting|disconnect|error/i.test(connStatus.innerText || "");
                    if (!appRoot || txtLen < 20 || isDisconnected) {
                        parentWin.location.reload();
                    }
                } catch (e) {}
            }, 15000);
        })();
        </script>
        """,
        height=0,
        width=0,
    )


def main():
    st.set_page_config(page_title="CoinAgentX BOT A (BB+RSI) vs BOT B (BOT A + AI)", page_icon="⚔️", layout="wide")
    inject_anti_blank_watchdog()
    st.markdown(
        "<style>.block-container{max-width:1380px;padding-top:1.3rem}"
        "[data-testid=stMetric]{border:1px solid rgba(128,128,128,.25);border-radius:10px;padding:10px}</style>",
        unsafe_allow_html=True,
    )
    db_sig_src = "|".join(
        str(secret_getter(k) or "")
        for k in ("DATABASE_URL", "SUPABASE_DB_URL", "POSTGRES_URL", "COINAGENT_DATABASE_URL", "SUPABASE_URL")
    )
    db_sig = sha256(db_sig_src.encode("utf-8")).hexdigest()[:12]
    engine = get_engine(f"{UI_ENGINE_KEY}:{db_sig}")

    # Load saved sidebar settings from Supabase/SQLite so page refresh (F5) keeps your changes
    saved_ui = load_persisted_ui_settings(engine.store)

    st.sidebar.title("Pengaturan Arena")
    dual_bot_enabled = st.sidebar.toggle("Aktifkan Duel BOT A vs BOT B (BOT A + AI)", value=bool(saved_ui.get("dual_bot_enabled", True)))
    bot_b_adaptive_exit = st.sidebar.toggle(
        "🧠 BOT B · Exit Adaptif dari AI (TP & BE)",
        value=bool(saved_ui.get("bot_b_adaptive_exit", True)),
        disabled=not dual_bot_enabled,
    )
    ai_entry_filter_enabled = st.sidebar.toggle(
        "🧠 BOT B · Saring Entry via AI (Opsional)",
        value=bool(saved_ui.get("ai_entry_filter_enabled", False)),
        disabled=not dual_bot_enabled,
    )
    btc_trend_filter_enabled = st.sidebar.toggle("🧭 Ikut Tren BTC (H1+M15)", value=bool(saved_ui.get("btc_trend_filter_enabled", True)))
    pair_h1_trend_enabled = st.sidebar.toggle("📈 Struktur H1 Pair (EMA 50)", value=bool(saved_ui.get("pair_h1_trend_enabled", True)))
    adx_max_threshold = 30.0

    st.sidebar.divider()
    st.sidebar.markdown("**📚 AI Post-Trade Learner (Non-Blokir)**")
    ai_avail = engine.ai_learner.available_providers()
    ai_status_txt = ", ".join(k for k, v in ai_avail.items() if v) or "Chart Engine (Isi GROQ_API_KEY)"
    st.sidebar.caption(f"Engine AI: **{ai_status_txt}**")
    ai_post_trade_enabled = st.sidebar.toggle(
        "Aktifkan Analisis AI Setelah Trade Tutup",
        value=bool(saved_ui.get("ai_post_trade_enabled", True)),
    )
    ai_prov_opts = ["GROQ", "OPENROUTER"]
    ai_provider = st.sidebar.selectbox(
        "Provider AI",
        ai_prov_opts,
        index=_safe_index(ai_prov_opts, saved_ui.get("ai_provider", "GROQ"), 0),
        format_func=lambda x: {"GROQ": "Groq (Llama 3.3 70B)", "OPENROUTER": "OpenRouter (Gemini 2.5 Flash)"}[x],
        disabled=not ai_post_trade_enabled,
    )
    ai_notify_telegram = st.sidebar.toggle(
        "Kirim Pelajaran AI ke Telegram",
        value=bool(saved_ui.get("ai_notify_telegram", True)),
        disabled=not ai_post_trade_enabled,
    )

    auto_scan = st.sidebar.toggle("Auto scan", value=bool(saved_ui.get("auto_scan", True)))
    interval_opts = [60, 120, 300]
    scan_interval = st.sidebar.selectbox(
        "Interval scan",
        interval_opts,
        index=_safe_index(interval_opts, saved_ui.get("scan_interval", 60), 0),
        format_func=lambda x: f"{x // 60} menit" if x >= 60 else f"{x} detik",
    )
    symbols = st.sidebar.selectbox("Jumlah pair", [100], index=0)

    saved_equity = st.session_state.get("cached_saved_equity_a")
    if saved_equity is None:
        saved_equity = engine.store.get_initial_equity(BOT_A_ID)
        if saved_equity is not None:
            st.session_state["cached_saved_equity_a"] = saved_equity
    initial_equity = st.sidebar.number_input(
        "Modal awal per bot (USDT)",
        min_value=50.0,
        max_value=1_000_000.0,
        value=float(saved_equity or saved_ui.get("initial_equity", 1000.0)),
        step=50.0,
        disabled=saved_equity is not None,
    )
    if saved_equity is not None:
        st.sidebar.caption("Modal awal sudah tersimpan di database agar duel BOT A vs BOT B adil.")

    st.sidebar.divider()
    st.sidebar.markdown("**Ukuran Entry & Leverage (Perpetual)**")
    sizing_labels = {
        "% dari Modal (Margin × Leverage)": SIZING_MARGIN_PCT,
    }
    sizing_choice = st.sidebar.selectbox("Mode Ukuran Posisi", list(sizing_labels.keys()), index=0)
    sizing_mode = sizing_labels[sizing_choice]

    margin_pct = st.sidebar.slider(
        "Margin per Entry (% dari modal)",
        min_value=1.0,
        max_value=50.0,
        value=float(saved_ui.get("margin_pct", 5.0)),
        step=0.5,
    )
    margin_usd = 50.0
    risk_pct = 0.5

    lev_opts = [10, 20]
    leverage = st.sidebar.selectbox(
        "Leverage Perpetual",
        lev_opts,
        index=_safe_index(lev_opts, saved_ui.get("leverage", 20), 1),
    )

    ref_eq = float(saved_equity or initial_equity)
    est_margin = ref_eq * margin_pct / 100.0
    st.sidebar.caption(f"Estimasi entry: Margin **{est_margin:,.2f} USDT** × **{leverage}x** = **{est_margin * leverage:,.2f} USDT** posisi")

    st.sidebar.divider()
    st.sidebar.markdown("**🛡️ Filter SL% & Auto-Leverage Anti-Liq**")
    sl_filter_enabled = st.sidebar.toggle("Aktifkan Filter Rentang SL%", value=bool(saved_ui.get("sl_filter_enabled", True)))
    sl_c1, sl_c2 = st.sidebar.columns(2)
    min_sl_pct = sl_c1.number_input("Min SL (%)", min_value=0.05, max_value=2.0, value=float(saved_ui.get("min_sl_pct", 0.25)), step=0.05, disabled=not sl_filter_enabled)
    max_sl_pct = sl_c2.number_input("Max SL (%)", min_value=0.5, max_value=10.0, value=float(saved_ui.get("max_sl_pct", 2.0)), step=0.25, disabled=not sl_filter_enabled)
    if sl_filter_enabled and max_sl_pct <= min_sl_pct:
        st.sidebar.warning("Max SL% harus lebih besar dari Min SL%; otomatis disesuaikan.")
        max_sl_pct = round(min_sl_pct + 0.5, 2)
    auto_leverage_enabled = st.sidebar.toggle("Turunkan Leverage Otomatis saat SL Lebar", value=bool(saved_ui.get("auto_leverage_enabled", True)))
    roe_opts = [10.0]
    max_sl_roe_pct = st.sidebar.selectbox(
        "Batas Maks Loss SL (% dari Margin)",
        roe_opts,
        index=0,
        format_func=lambda x: f"Maks -{int(x)}% ROE margin",
        disabled=not auto_leverage_enabled,
    )
    if auto_leverage_enabled:
        ex_lev = max(1, min(int(leverage), int(max_sl_roe_pct // max(0.01, float(max_sl_pct)))))
        st.sidebar.caption(
            f"Jika SL selebar **{max_sl_pct:g}%**, leverage **{leverage}x** otomatis diturunkan ke **{ex_lev}x** "
            f"(loss SL maks ~-{int(max_sl_roe_pct)}% margin, jauh di atas harga likuidasi)."
        )

    st.sidebar.divider()
    st.sidebar.markdown("**Trailing Stop (Opsi 1)**")
    trailing_enabled = st.sidebar.toggle("Step R-Multiple Trailing Stop", value=bool(saved_ui.get("trailing_enabled", True)))
    tp_vals = [2.0, 3.0, 4.0, 0.0]
    tp_names = {
        2.0: "2R (Standar BOT A)",
        3.0: "3R (Diperluas)",
        4.0: "4R (Trend)",
        0.0: "Open (Trailing Only)",
    }
    tp_multiple = st.sidebar.selectbox(
        "Target Take Profit (BOT A)",
        tp_vals,
        index=_safe_index(tp_vals, saved_ui.get("tp_multiple", 2.0), 0),
        format_func=lambda x: tp_names[x],
    )
    if not trailing_enabled and tp_multiple == 0.0:
        st.sidebar.warning("Mode Open memerlukan Trailing Stop aktif; otomatis menggunakan TP 2R.")
        tp_multiple = 2.0

    st.sidebar.divider()
    st.sidebar.markdown("**🧠 Belajar dari SL (Level 1 + 2)**")
    guardrails_enabled = st.sidebar.toggle("Aktifkan Cooldown & Auto-Mute", value=bool(saved_ui.get("guardrails_enabled", True)))
    cd_opts = [30, 60, 90, 120, 180]
    sl_cooldown_minutes = st.sidebar.selectbox(
        "Level 1 · Cooldown pasca-1x SL",
        cd_opts,
        index=_safe_index(cd_opts, saved_ui.get("sl_cooldown_minutes", 60), 1),
        format_func=lambda x: f"{x} menit",
        disabled=not guardrails_enabled,
    )
    streak_opts = [2, 3]
    max_consecutive_sl = st.sidebar.selectbox(
        "Level 2 · Batas SL beruntun",
        streak_opts,
        index=_safe_index(streak_opts, saved_ui.get("max_consecutive_sl", 2), 0),
        format_func=lambda x: f"{x}x SL beruntun",
        disabled=not guardrails_enabled,
    )
    mute_opts = [12, 24, 48]
    mute_hours = st.sidebar.selectbox(
        "Level 2 · Durasi Auto-Mute",
        mute_opts,
        index=_safe_index(mute_opts, saved_ui.get("mute_hours", 24), 1),
        format_func=lambda x: f"{x} jam",
        disabled=not guardrails_enabled,
    )
    st.sidebar.markdown("**🚫 Auto-Ban 30 Hari (Koin Gorengan)**")
    spike_ban_enabled = st.sidebar.toggle("Deteksi Spike & Pump/Dump → Ban", value=bool(saved_ui.get("spike_ban_enabled", True)))
    sp1, sp2 = st.sidebar.columns(2)
    max_m15_spike_pct = sp1.number_input("Spike M15 (%)", min_value=3.0, max_value=30.0, value=float(saved_ui.get("max_m15_spike_pct", 8.0)), step=1.0, disabled=not spike_ban_enabled)
    max_24h_change_pct = sp2.number_input("24j Pump (%)", min_value=10.0, max_value=100.0, value=float(saved_ui.get("max_24h_change_pct", 25.0)), step=5.0, disabled=not spike_ban_enabled)
    sp3, sp4 = st.sidebar.columns(2)
    sl7_opts = [2, 3, 4]
    max_sl_7d_for_ban = sp3.selectbox(
        "Level 3 · SL/7h",
        sl7_opts,
        index=_safe_index(sl7_opts, saved_ui.get("max_sl_7d_for_ban", 3), 1),
        format_func=lambda x: f"{x}x SL",
        disabled=not guardrails_enabled,
    )
    ban_opts = [7, 14, 30, 60]
    ban_days = sp4.selectbox(
        "Durasi Ban",
        ban_opts,
        index=_safe_index(ban_opts, saved_ui.get("ban_days", 30), 2),
        format_func=lambda x: f"{x} hari",
    )

    st.sidebar.divider()
    send_telegram = st.sidebar.toggle("Kirim alert Telegram", value=bool(saved_ui.get("send_telegram", True)))
    scope_codes = ["BOTH", BOT_A_ID, BOT_B_ID]
    scope_names = {
        "BOTH": "Kedua Bot (A & B)",
        BOT_A_ID: "Hanya BOT A (BB+RSI)",
        BOT_B_ID: "Hanya BOT B (BOT A + AI)",
    }
    telegram_bot_scope = st.sidebar.selectbox(
        "Cakupan Alert Telegram",
        scope_codes,
        index=_safe_index(scope_codes, saved_ui.get("telegram_bot_scope", "BOTH"), 0),
        format_func=lambda x: scope_names[x],
        disabled=not send_telegram,
    )

    save_persisted_ui_settings(engine.store, {
        "dual_bot_enabled": bool(dual_bot_enabled),
        "bot_b_adaptive_exit": bool(bot_b_adaptive_exit),
        "ai_entry_filter_enabled": bool(ai_entry_filter_enabled),
        "btc_trend_filter_enabled": bool(btc_trend_filter_enabled),
        "pair_h1_trend_enabled": bool(pair_h1_trend_enabled),
        "adx_max_threshold": float(adx_max_threshold),
        "ai_post_trade_enabled": bool(ai_post_trade_enabled),
        "ai_provider": ai_provider,
        "ai_notify_telegram": bool(ai_notify_telegram),
        "auto_scan": bool(auto_scan),
        "scan_interval": int(scan_interval),
        "initial_equity": float(initial_equity),
        "margin_pct": float(margin_pct),
        "leverage": int(leverage),
        "sl_filter_enabled": bool(sl_filter_enabled),
        "min_sl_pct": float(min_sl_pct),
        "max_sl_pct": float(max_sl_pct),
        "auto_leverage_enabled": bool(auto_leverage_enabled),
        "trailing_enabled": bool(trailing_enabled),
        "tp_multiple": float(tp_multiple),
        "guardrails_enabled": bool(guardrails_enabled),
        "sl_cooldown_minutes": int(sl_cooldown_minutes),
        "max_consecutive_sl": int(max_consecutive_sl),
        "mute_hours": int(mute_hours),
        "spike_ban_enabled": bool(spike_ban_enabled),
        "max_m15_spike_pct": float(max_m15_spike_pct),
        "max_24h_change_pct": float(max_24h_change_pct),
        "max_sl_7d_for_ban": int(max_sl_7d_for_ban),
        "ban_days": int(ban_days),
        "send_telegram": bool(send_telegram),
        "telegram_bot_scope": telegram_bot_scope,
    })

    st.sidebar.caption("💾 Settingan dikunci & tersimpan otomatis di Supabase (aman saat F5).")
    if st.sidebar.button("↺ Reset Settingan ke Default", use_container_width=True):
        reset_persisted_ui_settings(engine.store)
        st.rerun()

    settings = ScanSettings(
        symbols=int(symbols),
        interval_seconds=int(scan_interval),
        initial_equity=float(initial_equity),
        sizing_mode=sizing_mode,
        margin_pct=float(margin_pct),
        margin_usd=float(margin_usd),
        risk_pct=float(risk_pct),
        leverage=int(leverage),
        send_telegram=bool(send_telegram),
        trailing_stop_enabled=bool(trailing_enabled),
        tp_multiple=float(tp_multiple),
        dual_bot_enabled=bool(dual_bot_enabled),
        adx_max_threshold=float(adx_max_threshold),
        telegram_bot_scope=telegram_bot_scope,
        guardrails_enabled=bool(guardrails_enabled),
        sl_cooldown_minutes=int(sl_cooldown_minutes),
        max_consecutive_sl=int(max_consecutive_sl),
        mute_hours=int(mute_hours),
        sl_filter_enabled=bool(sl_filter_enabled),
        min_sl_pct=float(min_sl_pct),
        max_sl_pct=float(max_sl_pct),
        auto_leverage_enabled=bool(auto_leverage_enabled),
        max_sl_roe_pct=float(max_sl_roe_pct),
        spike_ban_enabled=bool(spike_ban_enabled),
        max_m15_spike_pct=float(max_m15_spike_pct),
        max_24h_change_pct=float(max_24h_change_pct),
        max_sl_7d_for_ban=int(max_sl_7d_for_ban),
        ban_days=int(ban_days),
        btc_trend_filter_enabled=bool(btc_trend_filter_enabled),
        pair_h1_trend_enabled=bool(pair_h1_trend_enabled),
        ai_gatekeeper_enabled=bool(ai_post_trade_enabled),
        ai_provider=ai_provider,
        bot_b_adaptive_exit=bool(bot_b_adaptive_exit),
        ai_entry_filter_enabled=bool(ai_entry_filter_enabled),
        ai_notify_telegram=bool(ai_notify_telegram),
    )
    _tick_every = min(15, max(5, int(scan_interval)))
    fragment = st.fragment(run_every=f"{_tick_every}s" if auto_scan else None)
    fragment(render_dashboard)(engine, settings, auto_scan)


if __name__ == "__main__":
    main()
