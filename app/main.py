import json
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from app.ai_service import stream_noor_reply

app = FastAPI(title="NOOR AI")
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
async def home() -> FileResponse:
    return FileResponse("static/index.html")


@app.get("/api/config")
async def get_config() -> Dict[str, Any]:
    return {
        "style": "Natural",
        "speed": 1.0,
        "language": "auto",
        "stt_lang": "en-US",
        "web_search": True,
    }


@app.post("/api/chat/stream")
async def chat_stream(request: Request) -> StreamingResponse:
    payload: Dict[str, Any] = await request.json()
    message: str = payload.get("message", "")
    history: Optional[List[Dict[str, str]]] = payload.get("history")
    memories: Optional[List[str]]] = payload.get("memories")
    enable_web_search: bool = bool(payload.get("enable_web_search", True))

    async def event_generator():
        try:
            async for token in stream_noor_reply(
                message=message,
                history=history,
                memories=memories,
                enable_web_search=enable_web_search,
            ):
                yield f"data: {json.dumps({'token': token}, ensure_ascii=False)}\n\n"
        except Exception as exc:
            err_msg = f"\n[Error: {exc}]"
            yield f"data: {json.dumps({'token': err_msg}, ensure_ascii=False)}\n\n"
        finally:
            yield "data: [DONE]\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")
