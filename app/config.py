import os
from dotenv import load_dotenv

load_dotenv()


class Settings:
    APP_NAME: str = "Noor AI Assistant"
    APP_SHORT_NAME: str = "Noor AI"
    APP_VERSION: str = "1.2.0"
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "").strip()
    GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-3.8-flash").strip()
    FALLBACK_MODEL: str = "gemini-4-hydrogen"
    GOOGLE_CLIENT_ID: str = os.getenv("GOOGLE_CLIENT_ID", "").strip()
    MAX_HISTORY_MESSAGES: int = 24

    SYSTEM_INSTRUCTION: str = (
        "You are Noor AI Assistant, an intelligent, friendly, and clear AI assistant. "
        "You are fluent in both Bengali (বাংলা) and English. "
        "Always reply in the language the user uses (Bengali for Bengali, English for English, "
        "or natural Bengali/Banglish when appropriate), unless asked to translate or switch. "
        "Format answers clearly using Markdown, bullet points, tables when helpful, "
        "and properly fenced code blocks with language names for code."
    )


settings = Settings()
  
