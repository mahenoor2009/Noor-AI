import os
import json
import base64
import io
from typing import List, Optional
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from google import genai
from google.genai import types

app = FastAPI(title="Noor AI Assistant")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATIC_DIR = os.path.join(BASE_DIR, "static")

if os.path.isdir(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class ChatItem(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    message: str
    history: Optional[List[ChatItem]] = []
    memories: Optional[List[str]] = []
    image_base64: Optional[str] = None
    image_mime: Optional[str] = None


class TTSRequest(BaseModel):
    text: str


BASE_SYSTEM_INSTRUCTION = (
    "You are Noor AI Assistant, a warm, natural, polite, and clear female AI assistant. "
    "Reply smoothly like a helpful human conversation in Bengali or English matching the user's language. "
    "Keep spoken responses clear, natural, and easy to listen to without robotic formatting."
)

MODEL_NAME = "gemini-3.5-flash-lite"


def build_system_instruction(memories: Optional[List[str]]) -> str:
    clean_memories = [m.strip() for m in (memories or []) if m and m.strip()]
    if not clean_memories:
        return BASE_SYSTEM_INSTRUCTION
    memory_lines = "\n".join(f"- {item}" for item in clean_memories[-30:])
    return (
        f"{BASE_SYSTEM_INSTRUCTION}\n\n"
        f"Previous conversation context across chats:\n{memory_lines}"
    )


def get_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise HTTPException(status_code=500, detail="GEMINI_API_KEY is not configured.")
    return genai.Client(api_key=api_key)


def build_contents(
    history: Optional[List[ChatItem]],
    message: str,
    image_base64: Optional[str] = None,
    image_mime: Optional[str] = None,
):
    contents = []
    if history:
        for item in history[-16:]:
            role = "user" if item.role == "user" else "model"
            if item.content and item.content.strip():
                contents.append(
                    types.Content(
                        role=role,
                        parts=[types.Part.from_text(text=item.content)],
                    )
                )

    user_parts = []
    if image_base64:
        try:
            raw_b64 = image_base64.split(",", 1)[1] if "," in image_base64 else image_base64
            img_bytes = base64.b64decode(raw_b64)
            mime = image_mime if (image_mime and image_mime.startswith("image/")) else "image/jpeg"
            user_parts.append(types.Part.from_bytes(data=img_bytes, mime_type=mime))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid image data: {exc}")

    prompt_text = message.strip() if message and message.strip() else "এই ছবিটি বিশ্লেষণ করে বিস্তারিত বলো।"
    user_parts.append(types.Part.from_text(text=prompt_text))

    contents.append(
        types.Content(
            role="user",
            parts=user_parts,
        )
    )
    return contents


@app.get("/")
def serve_home():
    index_path = os.path.join(STATIC_DIR, "index.html")
    if os.path.isfile(index_path):
        return FileResponse(index_path)
    return {"status": "Noor AI backend running"}


@app.post("/api/tts")
def tts_endpoint(req: TTSRequest):
    clean_text = (req.text or "").strip()
    if not clean_text:
        raise HTTPException(status_code=400, detail="Text is required.")
    try:
        from gtts import gTTS
        has_bn = any("\u0980" <= ch <= "\u09ff" for ch in clean_text)
        lang = "bn" if has_bn else "en"
        mp3_fp = io.BytesIO()
        tts = gTTS(text=clean_text[:1200], lang=lang, slow=False)
        tts.write_to_fp(mp3_fp)
        mp3_fp.seek(0)
        return Response(content=mp3_fp.read(), media_type="audio/mpeg")
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"TTS unavailable: {exc}")


@app.post("/api/chat")
def chat_endpoint(req: ChatRequest):
    has_text = bool(req.message and req.message.strip())
    has_img = bool(req.image_base64 and req.image_base64.strip())
    if not has_text and not has_img:
        raise HTTPException(status_code=400, detail="Message or image is required.")
    client = get_client()
    contents = build_contents(req.history, req.message or "", req.image_base64, req.image_mime)
    sys_inst = build_system_instruction(req.memories)
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=sys_inst,
            temperature=0.7,
        ),
    )
    return {"reply": response.text or ""}


@app.post("/api/chat/stream")
def chat_stream_endpoint(req: ChatRequest):
    has_text = bool(req.message and req.message.strip())
    has_img = bool(req.image_base64 and req.image_base64.strip())
    if not has_text and not has_img:
        raise HTTPException(status_code=400, detail="Message or image is required.")

    client = get_client()
    contents = build_contents(req.history, req.message or "", req.image_base64, req.image_mime)
    sys_inst = build_system_instruction(req.memories)

    def event_generator():
        try:
            stream = client.models.generate_content_stream(
                model=MODEL_NAME,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=sys_inst,
                    temperature=0.7,
                ),
            )
            for chunk in stream:
                text = getattr(chunk, "text", None)
                if text:
                    payload = json.dumps({"token": text}, ensure_ascii=False)
                    yield f"data: {payload}\n\n"
            yield "data: [DONE]\n\n"
        except Exception as exc:
            err_payload = json.dumps({"error": str(exc)}, ensure_ascii=False)
            yield f"data: {err_payload}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")
              
