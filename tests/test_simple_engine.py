import numpy as np
import pandas as pd

from futures.ai_gatekeeper import (
    PostTradeAILearner,
    classify_coin_behavior,
    compute_coin_microstructure,
    compute_trade_chart_excursion,
)
from simple_engine import (
    BOT_A_ID,
    BOT_B_ID,
    SIZING_MARGIN_PCT,
    ScanSettings,
    SimpleStore,
    SimpleTradingEngine,
    check_pair_h1_trend,
    check_sl_range,
    compute_safe_leverage,
    compute_step_trailing_lock_r,
    evaluate_btc_trend,
)


def make_frame(closes, start_ms, step_ms):
    rows = []
    for i, close in enumerate(closes):
        open_price = close + (0.05 if i % 2 == 0 else -0.05)
        rows.append({
            "open_time": start_ms + i * step_ms,
            "close_time": start_ms + (i + 1) * step_ms - 1,
            "open": open_price,
            "high": max(open_price, close) + 0.15,
            "low": min(open_price, close) - 0.15,
            "close": close,
            "volume": 200.0,
        })
    return pd.DataFrame(rows)


def build_bullish_h1():
    return make_frame(list(np.linspace(80.0, 120.0, 65)), 0, 3_600_000)


def build_bearish_h1():
    return make_frame(list(np.linspace(120.0, 80.0, 65)), 0, 3_600_000)


def build_btc_m15(bullish=True):
    closes = list(np.linspace(59000.0, 61000.0, 65)) if bullish else list(np.linspace(61000.0, 59000.0, 65))
    return make_frame(closes, 0, 900_000)


def build_m15_pullback_long(sl_pct_target: float = 1.0):
    closes = [100.0 + 0.8 * np.sin(i * 0.7) for i in range(55)]
    pullback = [99.6, 99.1, 98.5, 98.0, 97.4, 96.8, 96.2, 95.6]
    entry = 96.6
    m15 = make_frame(closes + pullback + [entry], 0, 900_000)
    stop = round(entry * (1.0 - sl_pct_target / 100.0), 4)
    m15.loc[m15.index[-2], ["open", "high", "low", "close"]] = [96.1, 96.2, stop, 95.6]
    m15.loc[m15.index[-1], ["open", "high", "low", "close"]] = [95.7, 96.8, stop + 0.05, entry]
    return m15


class FakeFuturesMarket:
    instrument_kind = "USD_M_PERPETUAL"
    market_label = "Fake Binance Futures"
    futures_available = True

    def __init__(self, m15, h1=None, *, btc_h1=None, btc_m15=None, now_ms=70_000_000, chg_24h="2.5"):
        self.m15 = m15
        self.h1 = h1 if h1 is not None else build_bullish_h1()
        self.btc_h1 = btc_h1 if btc_h1 is not None else build_bullish_h1()
        self.btc_m15 = btc_m15 if btc_m15 is not None else build_btc_m15(True)
        self._now_ms = now_ms
        self._chg_24h = chg_24h

    def universe(self):
        return {
            "now_ms": self._now_ms,
            "info": {"symbols": [{"symbol": "TESTUSDT", "status": "TRADING", "contractType": "PERPETUAL", "quoteAsset": "USDT"}]},
            "tickers": [{"symbol": "TESTUSDT", "quoteVolume": "1000000", "priceChangePercent": self._chg_24h}],
        }

    def closed_candles(self, symbol, timeframe, server_ms, limit=70):
        if symbol == "BTCUSDT":
            return self.btc_h1.copy() if timeframe == "1h" else self.btc_m15.copy()
        return self.h1.copy() if timeframe == "1h" else self.m15.copy()


class StubPostTradeLearner(PostTradeAILearner):
    def __init__(self):
        super().__init__(secret_getter=lambda _k: "")
        self.calls = 0

    def available_providers(self):
        return {"GROQ": True, "OPENROUTER": False}

    def review_closed_trade(self, trade, m15, coin_profile=None, **kwargs):
        self.calls += 1
        exc = compute_trade_chart_excursion(trade, m15)
        return {
            **exc,
            "outcome_tag": "TP_TOO_EARLY",
            "recommended_tp_r": 3.5,
            "recommended_trail_be_r": 1.6,
            "lesson": f"Profit {exc['pnl_usdt']:+.2f} USDT, puncak chart mencapai +{exc['overall_max_r']:.2f}R.",
            "improvement_tip": "Perluas target TP ke 3.5R dan BE ke +1.6R untuk koin ini.",
            "provider": "GROQ",
            "model": "llama-3.3-70b-versatile",
        }


def test_chart_excursion_and_post_trade_ai_learning_loop(tmp_path):
    # 1. Verify compute_trade_chart_excursion measures both in-trade peak and 2h post-exit peak!
    # Entry = 100, Stop = 99 (1R = 1.0), Exit = 102 (+2.0R)
    m15 = make_frame([100.0] * 10, 0, 900_000)
    # Bar 1 (during trade): reaches high 102.5 (+2.5R)
    m15.loc[1, ["open", "high", "low", "close"]] = [100.2, 102.5, 99.7, 102.0]
    # Bar 2 (after exit): surges even higher to 104.2 (+4.2R)!
    m15.loc[2, ["open", "high", "low", "close"]] = [102.0, 104.2, 101.8, 103.8]

    trade_sample = {
        "signal_id": "sig1",
        "bot_id": BOT_A_ID,
        "symbol": "TESTUSDT",
        "direction": "LONG",
        "status": "CLOSED_TP",
        "entry": 100.0,
        "stop": 99.0,
        "exit_price": 102.0,
        "quantity": 10.0,
        "risk_usdt": 10.0,
        "pnl_usdt": 20.0,
        "opened_ms": int(m15.loc[0, "close_time"]),
        "closed_ms": int(m15.loc[1, "close_time"]),
    }
    exc = compute_trade_chart_excursion(trade_sample, m15)
    assert exc["realized_r"] == 2.0
    assert exc["peak_price_in_trade"] == 102.5 and exc["max_r_in_trade"] == 2.5
    assert exc["post_exit_peak_price"] == 104.2 and exc["post_exit_max_r"] == 4.2
    assert exc["overall_peak_price"] == 104.2 and exc["overall_max_r"] == 4.2
    assert exc["left_on_table_r"] == 2.2

    # 2. Full end-to-end scan: BOT A & BOT B BOTH enter (no AI pre-trade block!), then close & AI learns!
    m15_entry = build_m15_pullback_long(1.0)
    mkt = FakeFuturesMarket(m15_entry)
    st = SimpleStore(tmp_path / "learner.sqlite3", secret_getter=lambda _k: "")
    eng = SimpleTradingEngine(market=mkt, store=st, root=tmp_path, secret_getter=lambda _k: "")
    stub_ai = StubPostTradeLearner()
    eng.ai_learner = stub_ai

    settings = ScanSettings(
        symbols=100, sizing_mode=SIZING_MARGIN_PCT, margin_pct=5.0, leverage=20,
        max_sl_roe_pct=10.0, tp_multiple=2.0, dual_bot_enabled=True, send_telegram=False,
    )
    rep1 = eng.scan(settings)
    # BOTH BOT A and BOT B enter simultaneously (BOT B is NEVER blocked to 0 signals!)
    assert len(rep1["signals_bot_a"]) == 1
    assert len(rep1["signals_bot_b"]) == 1
    # BOT B uses runner exit (3.0R) while BOT A uses 2.0R
    assert rep1["signals_bot_a"][0]["tp_multiple"] == 2.0
    assert rep1["signals_bot_b"][0]["tp_multiple"] == 3.0

    # Append a strong bullish M15 candle that hits BOTH BOT A (2R) and BOT B (3R) targets!
    entry_px = rep1["signals_bot_a"][0]["entry"]
    r_dist = abs(entry_px - rep1["signals_bot_a"][0]["stop"])
    last_open = int(m15_entry["open_time"].iloc[-1]) + 900_000
    last_close = last_open + 899_999
    tp_bar = pd.DataFrame([{
        "open_time": last_open,
        "close_time": last_close,
        "open": entry_px,
        "high": entry_px + 4.5 * r_dist,
        "low": entry_px - 0.1 * r_dist,
        "close": entry_px + 4.0 * r_dist,
        "volume": 900.0,
    }])
    mkt.m15 = pd.concat([m15_entry, tp_bar], ignore_index=True)

    rep2 = eng.scan(settings)
    assert rep2["ai_reviews_created"] == 2
    assert stub_ai.calls == 2

    snap = st.dashboard_snapshot(1000.0)
    assert len(snap["ai_trade_reviews"]) == 2
    assert snap["ai_trade_reviews"][0]["overall_max_r"] >= 4.0
    # Coin profile updated with AI-learned TP (3.5R) & Trail BE (+1.6R)!
    prof = st.get_coin_profile("TESTUSDT")
    assert prof is not None and prof["learned_tp_r"] == 3.5 and prof["learned_trail_be_r"] == 1.6


def test_trailing_be_trigger_and_risk_guards():
    assert compute_step_trailing_lock_r(1.15, be_trigger_r=1.2) is None
    assert compute_step_trailing_lock_r(1.25, be_trigger_r=1.2) == 0.10
    assert compute_step_trailing_lock_r(1.35, be_trigger_r=1.5) is None
    assert compute_step_trailing_lock_r(1.55, be_trigger_r=1.5) == 0.10
    assert compute_safe_leverage(100.0, 99.0, 20, True, 10.0) == (10, True)
    assert check_sl_range(100.0, 99.85, ScanSettings(sl_filter_enabled=True))[2] == "SL_TOO_TIGHT"
    assert evaluate_btc_trend(build_bullish_h1(), build_btc_m15(True))["allowed_direction"] == "LONG"
    assert check_pair_h1_trend(build_bearish_h1(), "LONG")[0] is False
