"""
UroTriage Voice — Twilio configuration.

Reads credentials and settings from environment variables.
"""
import os

TWILIO_ACCOUNT_SID = os.environ.get("TWILIO_ACCOUNT_SID")
TWILIO_AUTH_TOKEN = os.environ.get("TWILIO_AUTH_TOKEN")
TWILIO_FROM_NUMBER = os.environ.get("TWILIO_FROM_NUMBER")
TWILIO_CALLS_ENABLED = os.environ.get("TWILIO_CALLS_ENABLED", "false")
UROTRIAGE_PUBLIC_URL = os.environ.get("UROTRIAGE_PUBLIC_URL", "http://127.0.0.1:8766")

def calls_enabled() -> bool:
    """Returns True if outbound calls are configured and enabled."""
    return (TWILIO_CALLS_ENABLED.lower() == "true"
            and bool(TWILIO_ACCOUNT_SID)
            and bool(TWILIO_AUTH_TOKEN)
            and bool(TWILIO_FROM_NUMBER))

def relay_ws_url() -> str:
    """Derives the ConversationRelay websocket URL from the public URL."""
    if UROTRIAGE_PUBLIC_URL.startswith("https"):
        return UROTRIAGE_PUBLIC_URL.replace("https", "wss", 1) + "/relay"
    return UROTRIAGE_PUBLIC_URL.replace("http", "ws", 1) + "/relay"
