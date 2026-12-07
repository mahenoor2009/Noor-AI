import asyncio
import io
import json
import os
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from app.ai_service import format_sse_token, stream_noor_reply

try:
    from app import voice as voice_module
except Exception:
    voice_module = None

app = FastAPI(title="NOOR AI")

if os.path.isdir("static"):
    app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
async def home():
    if os.path.isfile("static/index.html"):
        return FileResponse("static/index.html")
    return JSONResponse({"status": "ok", "app": "NOOR AI"})


@app.get("/api/config")
async def get_config() -> Dict[str, Any]:
    return {
        "style": "Warm",
        "speed": 1.0,
        "language": "auto",
        "stt_lang": "en-US",
        "web_search": True,
        "female_voice": True,
    }


@app.post("/api/chat/stream")
async def chat_stream(request: Request) -> StreamingResponse:
    payload: Dict[str, Any] = await request.json()
    message: str = payload.get("message", "")
    history: Optional[List[Dict[str, str]]] = payload.get("history")
    memories: Optional[List[str]] = payload.get("memories")
    enable_web_search: bool = bool(payload.get("enable_web_search", True))

    async def event_generator():
        try:
            async for token in stream_noor_reply(
                message=message,
                history=history,
                memories=memories,
                enable_web_search=enable_web_search,
            ):
                yield format_sse_token(token)
        except Exception as exc:
            yield format_sse_token(f"\n[Error: {exc}]")
        finally:
            yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


async def _synthesize_female_voice(
    text: str,
    speed: float = 1.0,
    style: str = "Warm",
    language: str = "auto",
) -> Optional[bytes]:
    if voice_module is not None:
        for fn_name in (
            "synthesize_speech",
            "text_to_speech",
            "generate_tts_audio",
            "generate_voice",
            "tts_bytes",
        ):
            fn = getattr(voice_module, fn_name, None)
            if callable(fn):
                res = fn(text=text, speed=speed, style=style, language=language)
                if asyncio.iscoroutine(res):
                    res = await res
                if isinstance(res, (bytes, bytearray)) and len(res) > 0:
                    return bytes(res)
                if isinstance(res, io.BytesIO):
                    val = res.getvalue()
                    if val:
                        return val

    try:
        import edge_tts

        has_bangla = any("\u0980" <= ch <= "\u09ff" for ch in text)
        use_bn = language == "bn" or (language == "auto" and has_bangla)
        voice_name = "bn-BD-NabanitaNeural" if use_bn else "en-US-AriaNeural"

        pct = int(round((float(speed) - 1.0) * 100))
        rate_str = f"{pct:+d}%"

        communicate = edge_tts.Communicate(text=text, voice=voice_name, rate=rate_str)
        buf = bytearray()
        async for chunk in communicate.stream():
            if chunk.get("type") == "audio" and chunk.get("data"):
                buf.extend(chunk["data"])
        if buf:
            return bytes(buf)
    except Exception:
        pass

    return None


@app.post("/api/tts")
async def tts_endpoint(request: Request):
    payload: Dict[str, Any] = await request.json()
    text = (payload.get("text") or "").strip()
    if not text:
        return JSONResponse({"error": "No text provided"}, status_code=400)

    speed = float(payload.get("speed") or 1.0)
    style = str(payload.get("style") or "Warm")
    language = str(payload.get("language") or "auto")

    audio_bytes = await _synthesize_female_voice(
        text=text[:900],
        speed=speed,
        style=style,
        language=language,
    )
    if audio_bytes:
        return Response(content=audio_bytes, media_type="audio/mpeg")

    return JSONResponse({"status": "fallback_browser_tts"}, status_code=204)
