content = "OKX_API_KEY=your_binance_api_key\nOKX_SECRET=your_binance_secret\nTELEGRAM_TOKEN=8255412688:AAE8V3PGz4NA7IYBWlEGX7TR4PVAFIxu2i4\nTELEGRAM_CHAT_ID=1346559451\n"

with open(".env", "w") as f:
    f.write(content)

print("Done!")

# Verify immediately
from dotenv import load_dotenv
import os
load_dotenv()
print("TOKEN  :", os.getenv("TELEGRAM_TOKEN"))
print("CHAT_ID:", os.getenv("TELEGRAM_CHAT_ID"))
