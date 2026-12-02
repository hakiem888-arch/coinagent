# CoinAgentX · BOT A (BB+RSI) vs BOT B (BOT A + AI) (`v7.4.0-bbrsi-vs-ai`)

Versi Versus Paper-Trading khusus mengadu:
- **🤖 BOT A (`BOT A · BB(20, 2) + RSI(14)`):** Murni sinyal **BB(20, 2) + RSI(14) M15** (tanpa ADX) dengan target TP & Trailing BE standar (`+1.2R`).
- **🧠 BOT B (`BOT B · BOT A + AI`):** Dasar sinyal **BB(20, 2) + RSI(14)** yang sama seperti BOT A + **AI Post-Trade Chart & PnL Learner** (menyesuaikan target TP & Trailing BE dari analisis AI atas profit/SL dan puncak chart tertinggi M15) + opsi **AI Saring Entry** di sidebar.
