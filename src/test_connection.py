import ccxt
import os
from dotenv import load_dotenv
load_dotenv()

exchange = ccxt.binance({
    'apiKey':          os.getenv("OKX_API_KEY"),
    'secret':          os.getenv("OKX_SECRET"),
    'enableRateLimit': True,
})

balance = exchange.fetch_balance()
print(f"✅ Connected!")
print(f"💵 USDT Balance: {balance['USDT']['free']}")

ticker = exchange.fetch_ticker('BTC/USDT')
print(f"📈 BTC Price: ${ticker['last']:,.2f}")
