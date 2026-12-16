AI Trading Bot V5.0 (Paper Trading only)

1. Keep your existing trading_bot.db in the same folder as trading_bot.py if you want to keep V3/V4 balance and trade history.
2. Install dependencies:
   python -m pip install streamlit streamlit-autorefresh yfinance pandas numpy plotly
3. Run:
   python -m streamlit run trading_bot.py

Important:
- This app does not connect to a broker and cannot place real orders.
- The automatic toggle only performs simulated trades.
- Yahoo Finance data can be delayed, missing, or unavailable.
- The indicator strategy is experimental and not a prediction of returns.
- Backtests are simplified and do not guarantee future performance.
