import time
import yaml
from src.predict import predict_latest, load_config
from src.telegram_alerts import send_signal_alert, send_startup_alert, send_error_alert

config = load_config()
send_startup_alert()

print("🤖 Bot running — checking every hour...")

while True:
    try:
        result = predict_latest(config)
        if result['signal'] != "HOLD":
            send_signal_alert(
                signal     = result['signal'],
                confidence = result['confidence'],
                entry      = result['entry'],
                sl         = result['sl'],
                tp         = result['tp'],
                size       = result['size']
            )
        time.sleep(3600)   # wait 1 hour

    except Exception as e:
        send_error_alert(str(e))
        time.sleep(60)
