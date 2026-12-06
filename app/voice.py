import io
from fastapi import APIRouter, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel

router = APIRouter()


class VoiceRequest(BaseModel):
    text: str


def _clean_for_speech(raw: str) -> str:
    cleaned = (raw or "").replace("*", "").replace("#", "").replace("`", "").replace("_", " ")
    return " ".join(cleaned.split()).strip()


@router.post("/api/tts")
def synthesize_voice(req: VoiceRequest):
    clean_text = _clean_for_speech(req.text)
    if not clean_text:
        raise HTTPException(status_code=400, detail="Text is required for voice.")

    try:
        from gtts import gTTS
    except ImportError as exc:
        raise HTTPException(status_code=503, detail=f"gTTS package missing: {exc}")

    try:
        has_bengali = any("\u0980" <= ch <= "\u09ff" for ch in clean_text)
        lang = "bn" if has_bengali else "en"
        audio_buffer = io.BytesIO()
        tts = gTTS(text=clean_text[:1500], lang=lang, slow=False)
        tts.write_to_fp(audio_buffer)
        audio_buffer.seek(0)
        return Response(content=audio_buffer.read(), media_type="audio/mpeg")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Voice synthesis failed: {exc}")
                                                                    
