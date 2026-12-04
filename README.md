# CoinAgentX · Dual-Bot AI Learner Arena (`v7.3.0-ai-learner`)

Versi Versus Paper-Trading dengan **AI Post-Trade Chart & PnL Learner**:
- **AI tidak pernah memblokir sinyal masuk.** Baik BOT A maupun BOT B langsung mengeksekusi setiap sinyal valid dari aturan **Tren BTC (H1+M15) + Struktur H1 (`EMA 50`) + Pullback & Konfirmasi M15 + `ADX(14) M15 < 30`**.
- **BOT A (`🤖 BOT A · Teknikal + ADX<30`):** Menggunakan target TP & Trailing BE standar (`+1.2R → BE +0.10R`).
- **BOT B (`🧠 BOT B · ADX<30 + AI Adaptive Exit`):** Masuk di entry yang persis sama dengan BOT A, lalu otomatis menyesuaikan **Target TP (`learned_tp_r`)** dan **Trigger Trailing BE (`learned_trail_be_r`)** berdasarkan analisis AI atas puncak chart historis tiap koin.
- **Pembelajaran Otomatis Setelah Trade Tutup (`simple_ai_trade_reviews`):** Setiap kali posisi selesai (TP, Trailing, BE, atau SL), bot menghitung harga tertinggi/terendah chart M15 selama dan 2 jam setelah trade (`Max R`), lalu mengirimkannya ke **Groq (`llama-3.3-70b-versatile`)** / OpenRouter untuk menghasilkan pelajaran & rekomendasi TP/Trailing optimal.
