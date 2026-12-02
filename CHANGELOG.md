## v7.4.2-fast-ui
- **Fix UI Stuck Loading (`app.py`):** Menunda scan pertama 3 detik setelah halaman dibuka sehingga seluruh dashboard (Scoreboard, Panel AI, Tabel Trade) langsung tampil instan (< 1 detik) tanpa tertahan proses failover provider & scan 100 pair.
- **Percepatan Parallel Scan (`SCAN_MAX_WORKERS = 14`):** Mempercepat pemindaian 100 pair M15 hingga >2x lebih ringan dan mencegah penumpukan siklus auto-scan.

## v7.4.1-bbrsi-vs-ai
- **Fix PostgreSQL `InFailedSqlTransaction` saat inisialisasi skema (`_init_schema`):** Menggunakan `ALTER TABLE ... ADD COLUMN IF NOT EXISTS` pada PostgreSQL serta `conn.commit()` / `conn.rollback()` eksplisit di setiap migrasi kolom sehingga transaksi tidak pernah terputus saat kolom sudah ada di Supabase.

## v7.4.0-bbrsi-vs-ai
- **Duel BOT A (hanya BB+RSI) vs BOT B (BOT A + AI):** BOT A menjalankan BB(20, 2) + RSI(14) M15 murni tanpa ADX, sementara BOT B menjalankan BOT A + AI (Post-Trade Chart & PnL Learner Adaptive Exit + opsi AI Entry Filter).
- Tetap mempertahankan seluruh fitur keamanan: Filter Tren BTC (H1+M15), Struktur H1 Pair (`EMA 50`), Filter SL% `0.25%–2%`, Auto-Leverage Anti-Likuidasi, Anti-Gorengan 30 Hari, dan Auto-Save Settingan Sidebar ke Supabase.

## v7.3.0-ai-learner
- **Menghapus pemblokiran sinyal pra-entry oleh AI:** BOT A dan BOT B sama-sama mengeksekusi seluruh sinyal valid `ADX(14) M15 < 30` tanpa terhambat filter AI.
- **Post-Trade AI Chart & PnL Learner (`simple_ai_trade_reviews`):** Setelah setiap trade ditutup, bot membaca profit/SL aktual serta harga tertinggi/terendah chart M15 selama dan 2 jam pasca-exit (`Max R`), lalu meminta AI (Groq / OpenRouter) merumuskan pelajaran dan menyetel target TP & Trailing BE adaptif untuk BOT B.
- **Auto-Save Settingan Sidebar ke Supabase (`simple_meta`):** Mengunci settingan kustom pengguna (Groq, 100 pair, 20x, Maks Loss SL -10% ROE) dan mencegah reset saat halaman di-refresh (`F5`).

## v7.2.0-ai-arena
- Default **Mode 2 (`ADX_VS_AI`)**: BOT A (Teknikal + ADX<30) vs BOT B (Teknikal + AI Gatekeeper & Memori Sifat Koin).
- Menambahkan **Coin Memory Profiler** (`simple_coin_profiles`, 0 token API): merekam rasio *wick*, volatilitas M15, *Quick-SL ≤30m*, dan klasifikasi sifat koin (`STABLE_TRENDER`, `WICK_HUNTER`, `CHOPPY_LOSER`, `VOLATILE_WILD`).
- Menambahkan **AI Signal Gatekeeper** (`futures/ai_gatekeeper.py`) mendukung OpenRouter (`google/gemini-2.5-flash`) & Groq (`llama-3.3-70b-versatile`) dengan *auto-failover*, *dedup* keputusan di DB (`simple_ai_decisions`), dan tombol *on-demand* Analisis Sifat Koin.

# Changelog

## 7.0.0-simple

- Replaced the active Hybrid Adaptive strategy path with one deterministic reversal engine.
- Entry rules now use only M15 Bollinger Bands (20, 2), M5 RSI (14), and M5 candle reversal confirmation.
- Simplified the Streamlit dashboard to signals, paper positions, history, and a small settings panel.
- Replaced the old worker arguments and deploy service with the lightweight paper-only scanner.
- Kept the previous v6.0.6 source under `legacy/hybrid_v606/` as reference; it is not loaded by the active app.

## v7.0.1 — Bybit endpoint and 403 diagnostics
- Removed outdated/incorrect regional fallback hosts; retained official Indonesia and global mainnet endpoints.
- Generic HTTP 403 is classified as UNKNOWN_403 unless the response explicitly indicates regional restriction or returns HTTP 451.
- Added per-host status summary when all official endpoints fail.
- Added Streamlit Secrets override for `COINAGENT_BYBIT_BASE` and updated market-access probe to use the app's fallback behavior.
