import requests
import os
from dotenv import load_dotenv
load_dotenv()

TOKEN   = os.getenv("TELEGRAM_TOKEN")
CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")

def send_message(text: str):
    url  = f"https://api.telegram.org/bot{TOKEN}/sendMessage"
    data = {"chat_id": CHAT_ID, "text": text, "parse_mode": "Markdown"}
    try:
        r = requests.post(url, data=data, timeout=10)
        if r.status_code == 200:
            print("📨 Telegram alert sent!")
        else:
            print(f"⚠️ Telegram error: {r.text}")
    except Exception as e:
        print(f"⚠️ Telegram failed: {e}")

def send_signal_alert(signal, confidence, entry, sl, tp, size):
    emoji = "🟢" if "BUY" in signal else "🔴" if "SELL" in signal else "🟡"
    msg = f"""
{emoji} *AI Trading Bot Signal*
━━━━━━━━━━━━━━━━━━
📍 *Signal:*      {signal}
🎯 *Confidence:*  {confidence:.2%}
💰 *Entry:*       ${entry:,.2f}
🛑 *Stop Loss:*   ${sl:,.2f}
✅ *Take Profit:* ${tp:,.2f}
📦 *Size:*        {size:.6f} BTC
━━━━━━━━━━━━━━━━━━
⏰ BTC/USDT · 1H
"""
    send_message(msg)

def send_error_alert(error: str):
    send_message(f"⚠️ *Bot Error*\n`{error}`")

def send_startup_alert():
    send_message("🤖 *AI Trading Bot started!*\nMonitoring BTC/USDT on 1H...")

if __name__ == "__main__":
    send_startup_alert()
    print("✅ Test message sent — check your Telegram!")
