import os

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:  # python-dotenv is optional
    pass

API_KEY  = os.getenv("OPENALGO_API_KEY", "API_KEY")
API_HOST = os.getenv("OPENALGO_API_HOST", "http://127.0.0.1:5000")

# Underlying; the nearest futures contract is resolved at startup.
# Set FUT_SYMBOL (e.g. NIFTY29DEC26FUT) to skip the lookup.
UNDERLYING = os.getenv("SYMBOL", "NIFTY")
FUT_SYMBOL = os.getenv("FUT_SYMBOL", "").strip()
