import io
from fastapi import APIRouter, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel

router = APIRouter()


class VoiceRequest(BaseModel):
    text: str
    speed: float = 1.0
    style: str = "Natural"
    language: str = "auto"


def _clean_speech_text(raw: str) -> str:
    text = (raw or "").replace("*", "").replace("#", "").replace("`", "").replace("_", " ")
    return " ".join(text.split()).strip()


def _detect_lang(text: str, preferred: str = "auto") -> str:
    pref = (preferred or "auto").lower()
    if pref.startswith("en"):
        return "en"
    if pref.startswith("bn"):
        return "bn"
    has_bn = any("\u0980" <= ch <= "\u09ff" for ch in text)
    return "bn" if has_bn else "en"


@router.post("/api/tts")
def synthesize_voice(req: VoiceRequest):
    clean_text = _clean_speech_text(req.text)
    if not clean_text:
        raise HTTPException(status_code=400, detail="Text is required for voice.")

    try:
        from gtts import gTTS
    except ImportError as exc:
        raise HTTPException(status_code=503, detail=f"gTTS not installed: {exc}")

    try:
        lang = _detect_lang(clean_text, req.language)
        slow_mode = bool(req.speed and req.speed < 0.9)
        buf = io.BytesIO()
        tts = gTTS(text=clean_text[:1500], lang=lang, slow=slow_mode)
        tts.write_to_fp(buf)
        buf.seek(0)
        return Response(content=buf.read(), media_type="audio/mpeg")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Voice generation failed: {exc}")
        
