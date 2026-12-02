import numpy as np
import pandas as pd

from futures.ai_gatekeeper import (
    PostTradeAILearner,
    compute_trade_chart_excursion,
)
from simple_engine import (
    BOT_A_ID,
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


def build_high_adx_bbrsi_long():
    """Strong trend M15 pullback (ADX >= 30) that still triggers pure BB+RSI (BOT A) because ADX is NOT used!"""
    closes = list(np.linspace(200.0, 95.0, 63)) + [96.6]
    m15 = make_frame(closes, 0, 900_000)
    m15.loc[m15.index[-2], ["open", "high", "low", "close"]] = [96.1, 96.2, 95.3, 95.6]
    m15.loc[m15.index[-1], ["open", "high", "low", "close"]] = [95.7, 96.8, 95.4, 96.6]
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


def test_bbrsi_bot_a_vs_bot_b_plus_ai_and_post_trade_learning(tmp_path):
    # High-ADX M15 frame: proves BOT A is pure BB+RSI (no ADX gate!) and BOT B = BOT A + AI!
    m15_entry = build_high_adx_bbrsi_long()
    mkt = FakeFuturesMarket(m15_entry)
    st = SimpleStore(tmp_path / "bbrsi_ai.sqlite3", secret_getter=lambda _k: "")
    eng = SimpleTradingEngine(market=mkt, store=st, root=tmp_path, secret_getter=lambda _k: "")
    stub_ai = StubPostTradeLearner()
    eng.ai_learner = stub_ai

    settings = ScanSettings(
        symbols=100, sizing_mode=SIZING_MARGIN_PCT, margin_pct=5.0, leverage=20,
        max_sl_roe_pct=10.0, tp_multiple=2.0, dual_bot_enabled=True, send_telegram=False,
    )
    rep1 = eng.scan(settings)
    assert len(rep1["signals_bot_a"]) == 1
    assert len(rep1["signals_bot_b"]) == 1
    assert rep1["signals_bot_a"][0]["tp_multiple"] == 2.0
    assert rep1["signals_bot_b"][0]["tp_multiple"] == 3.0

    # Close both trades via strong upward candle and verify AI learns chart peak & updates Coin Profile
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
    assert rep2["ai_reviews_created"] == 2 and stub_ai.calls == 2
    prof = st.get_coin_profile("TESTUSDT")
    assert prof is not None and prof["learned_tp_r"] == 3.5 and prof["learned_trail_be_r"] == 1.6


def test_trailing_and_risk_guards():
    assert compute_step_trailing_lock_r(1.15, be_trigger_r=1.2) is None
    assert compute_step_trailing_lock_r(1.25, be_trigger_r=1.2) == 0.10
    assert compute_safe_leverage(100.0, 99.0, 20, True, 10.0) == (10, True)
    assert check_sl_range(100.0, 99.85, ScanSettings(sl_filter_enabled=True))[2] == "SL_TOO_TIGHT"
    assert evaluate_btc_trend(build_bullish_h1(), build_btc_m15(True))["allowed_direction"] == "LONG"
    assert check_pair_h1_trend(build_bearish_h1(), "LONG")[0] is False


def test_postgres_style_init_schema_never_aborts_transaction(tmp_path):
    """Simulate strict PostgreSQL transaction semantics where failed ALTER TABLE aborts txn unless rolled back."""
    import sqlite3
    from simple_engine import SimpleStore

    class StrictPgSimConn:
        is_postgres = True
        backend_kind = "POSTGRESQL"

        def __init__(self, raw):
            self._raw = raw
            self.aborted = False
            self.executed_sql = []

        def execute(self, sql, params=()):
            if self.aborted:
                raise RuntimeError("InFailedSqlTransaction: current transaction is aborted")
            self.executed_sql.append(sql)
            if "information_schema.columns" in sql:
                return self._raw.execute("SELECT 'paper_status'")
            s = sql.strip().replace("DOUBLE PRECISION", "REAL")
            # SQLite doesn't support ADD COLUMN IF NOT EXISTS; translate for test execution
            s = s.replace("ADD COLUMN IF NOT EXISTS ", "ADD COLUMN ")
            try:
                return self._raw.execute(s, tuple(params) if params else ())
            except Exception:
                self.aborted = True
                raise

        def commit(self):
            if self.aborted:
                raise RuntimeError("InFailedSqlTransaction on commit")
            self._raw.commit()

        def rollback(self):
            self.aborted = False
            self._raw.rollback()

        def close(self):
            self._raw.close()

    db_file = tmp_path / "pg_sim.sqlite3"
    # First init creates all tables & columns
    st = SimpleStore(db_file, secret_getter=lambda _k: "")
    # Monkeypatch _raw_connect to return strict PostgreSQL simulator and re-run _init_schema()
    st._raw_connect = lambda: StrictPgSimConn(sqlite3.connect(db_file))
    st._init_schema()
    # Verify simple_ai_trade_reviews table exists and works cleanly
    assert st.has_ai_trade_review("nonexistent") is False
