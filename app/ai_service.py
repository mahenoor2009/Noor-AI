import asyncio
import json
import os
import re
from typing import AsyncGenerator, Dict, List, Optional
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup
from google import genai
from google.genai import types

MODELS_PRIORITY = [
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-3.5-flash-lite",
]

SMALL_TALK = {
    "hi", "hello", "hey", "hi noor", "hello noor", "what's up", "whats up",
    "how are you", "thanks", "thank you", "ok", "okay", "bye",
    "হাই", "হ্যালো", "কেমন আছ", "কেমন আছো", "ধন্যবাদ", "ঠিক আছে", "বাই"
}


def get_api_keys() -> List[str]:
    keys: List[str] = []
    for env_name in (
        "GEMINI_API_KEY",
        "GEMINI_API_KEY_1",
        "GEMINI_API_KEY_2",
        "GEMINI_API_KEY_3",
        "GOOGLE_API_KEY",
    ):
        val = (os.getenv(env_name) or "").strip()
        if val and val not in keys:
            keys.append(val)
    return keys


def extract_urls(text: str) -> List[str]:
    if not text:
        return []
    urls = re.findall(r"https?://[^\s<>'\"]+", text)
    cleaned: List[str] = []
    for u in urls:
        u = u.rstrip(").,!?]")
        parsed = urlparse(u)
        if parsed.scheme in ("http", "https") and parsed.netloc and u not in cleaned:
            cleaned.append(u)
    return cleaned[:2]


async def read_webpage_clean(url: str, max_chars: int = 4500) -> str:
    try:
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/125.0.0.0 Safari/537.36"
            )
        }
        async with httpx.AsyncClient(timeout=3.5, follow_redirects=True, headers=headers) as http:
            resp = await http.get(url)
            resp.raise_for_status()
            soup = BeautifulSoup(resp.text, "html.parser")
            for tag in soup(["script", "style", "noscript", "svg", "nav", "footer", "header", "aside"]):
                tag.decompose()
            title = soup.title.string.strip() if soup.title and soup.title.string else url
            container = soup.find("article") or soup.find("main") or soup.body or soup
            lines = [re.sub(r"\s+", " ", ln).strip() for ln in container.get_text("\n").splitlines()]
            body = " ".join([ln for ln in lines if len(ln) > 15])[:max_chars]
            if not body:
                return ""
            return f"URL: {url}\nTitle: {title}\nContent:\n{body}"
    except Exception:
        return ""


def _normalize_history(history: Optional[List[Dict[str, str]]], current_msg: str) -> List[Dict[str, str]]:
    if not history or not isinstance(history, list):
        return []
    cleaned: List[Dict[str, str]] = []
    for item in history[-14:]:
        if not isinstance(item, dict):
            continue
        raw_role = (item.get("role") or item.get("sender") or "user").strip().lower()
        role = "Assistant" if raw_role in ("assistant", "model", "bot", "ai", "noor") else "User"
        content = (item.get("content") or item.get("text") or item.get("message") or "").strip()
        if not content or content in ("Thinking...", "..."):
            continue
        if cleaned and cleaned[-1]["role"] == role and cleaned[-1]["content"] == content:
            continue
        cleaned.append({"role": role, "content": content[:550]})

    if cleaned and cleaned[-1]["role"] == "User" and cleaned[-1]["content"] == current_msg:
        cleaned.pop()

    return cleaned[-10:]


def build_prompt(
    message: str,
    history: Optional[List[Dict[str, str]]] = None,
    memories: Optional[List[str]] = None,
    url_context: str = "",
) -> str:
    parts: List[str] = ["Current Date: December 9, 2026"]

    if memories:
        clean_mem = [m.strip() for m in memories if isinstance(m, str) and m.strip()]
        if clean_mem:
            parts.append("Saved Memory:\n" + "\n".join(f"- {m[:220]}" for m in clean_mem[:5]))

    norm_hist = _normalize_history(history, message)
    if norm_hist:
        hist_lines = [f"{m['role']}: {m['content']}" for m in norm_hist]
        parts.append("Conversation History:\n" + "\n".join(hist_lines))

    if url_context:
        parts.append("Webpage Data:\n" + url_context)

    parts.append(f"Current User Message:\n{message}")
    return "\n\n".join(parts)


async def stream_noor_reply(
    message: str,
    history: Optional[List[Dict[str, str]]] = None,
    memories: Optional[List[str]] = None,
    enable_web_search: bool = True,
    model_name: str = "gemini-2.5-flash",
) -> AsyncGenerator[str, None]:
    clean_msg = (message or "").strip()
    if not clean_msg:
        return

    urls = extract_urls(clean_msg)
    url_texts: List[str] = []
    if urls:
        results = await asyncio.gather(*(read_webpage_clean(u) for u in urls), return_exceptions=True)
        for r in results:
            if isinstance(r, str) and r.strip():
                url_texts.append(r)

    url_context = "\n\n".join(url_texts)
    prompt = build_prompt(
        message=clean_msg,
        history=history,
        memories=memories,
        url_context=url_context,
    )

    system_instruction = (
        "You are NOOR, a smart, sharp, helpful, and natural AI assistant (Current Date: December 9, 2026). "
        "Strict rules:\n"
        "1. Reply strictly in the same language as the user's latest message (Bangla for Bangla, English for English, etc.).\n"
        "2. Use Conversation History and Saved Memory accurately so context and follow-up questions never break.\n"
        "3. Never repeat or quote the user's question back to them.\n"
        "4. Never output weak excuses, meta-apologies, or filler disclaimers.\n"
        "5. When links or webpage texts are provided, extract and explain the accurate details directly. "
        "Use Google Search when current or factual verification is needed."
    )

    is_small_talk = clean_msg.lower() in SMALL_TALK and not urls
    use_search = enable_web_search and not is_small_talk

    queue: asyncio.Queue[Optional[str]] = asyncio.Queue()

    def _producer() -> None:
        keys = get_api_keys()
        clients_to_try: List[Optional[str]] = keys if keys else [None]
        models_to_try = [model_name] + [m for m in MODELS_PRIORITY if m != model_name]

        for key in clients_to_try:
            client = genai.Client(api_key=key) if key else genai.Client()
            for mdl in models_to_try:
                for attempt_search in ([True, False] if use_search else [False]):
                    try:
                        tools = [types.Tool(google_search=types.GoogleSearch())] if attempt_search else None
                        config = types.GenerateContentConfig(
                            system_instruction=system_instruction,
                            tools=tools,
                        )
                        got_any = False
                        for chunk in client.models.generate_content_stream(
                            model=mdl,
                            contents=prompt,
                            config=config,
                        ):
                            txt = getattr(chunk, "text", None) or ""
                            if txt:
                                got_any = True
                                queue.put_nowait(txt)
                        if got_any:
                            queue.put_nowait(None)
                            return
                    except Exception as exc:
                        print(f"[NOOR STREAM ERROR] key_present={bool(key)} model={mdl}: {exc}", flush=True)
                        continue

        queue.put_nowait(None)

    producer_task = asyncio.create_task(asyncio.to_thread(_producer))

    while True:
        token = await queue.get()
        if token is None:
            break
        yield token

    await producer_task


def format_sse_token(token: str) -> str:
    return f"data: {json.dumps({'token': token}, ensure_ascii=False)}\n\n"
