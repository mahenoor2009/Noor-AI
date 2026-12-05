import os
import json
from typing import List, Optional
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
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


BASE_SYSTEM_INSTRUCTION = (
    "You are Noor AI Assistant, a helpful, fast, clear, and polite bilingual assistant "
    "that replies naturally in Bengali or English matching the user's language. "
    "Use any saved user memories naturally to give personalized, context-aware suggestions "
    "without sounding robotic or repeating memory lists unnecessarily."
)

MODEL_NAME = "gemini-3.5-flash-lite"


def build_system_instruction(memories: Optional[List[str]]) -> str:
    clean_memories = [m.strip() for m in (memories or []) if m and m.strip()]
    if not clean_memories:
        return BASE_SYSTEM_INSTRUCTION
    memory_lines = "\n".join(f"- {item}" for item in clean_memories[-30:])
    return (
        f"{BASE_SYSTEM_INSTRUCTION}\n\n"
        f"Saved memories about the user across chats:\n{memory_lines}"
    )


def get_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise HTTPException(status_code=500, detail="GEMINI_API_KEY is not configured.")
    return genai.Client(api_key=api_key)


def build_contents(history: Optional[List[ChatItem]], message: str):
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
    contents.append(
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=message)],
        )
    )
    return contents


@app.get("/")
def serve_home():
    index_path = os.path.join(STATIC_DIR, "index.html")
    if os.path.isfile(index_path):
        return FileResponse(index_path)
    return {"status": "Noor AI backend running"}


@app.post("/api/chat")
def chat_endpoint(req: ChatRequest):
    if not req.message or not req.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty.")
    client = get_client()
    contents = build_contents(req.history, req.message.strip())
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
    if not req.message or not req.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    client = get_client()
    contents = build_contents(req.history, req.message.strip())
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


