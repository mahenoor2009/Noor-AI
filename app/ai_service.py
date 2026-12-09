import asyncio
import json
import os
import re
from datetime import datetime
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
    "হাই", "হ্যালো", "কেমন আছ", "কেমন আছো", "ধন্যবাদ", "ঠিক আছে", "বাই",
}

NO_SEARCH_NOTICE = "⚠️ সার্চ করা সম্ভব হয়নি, তাই এই উত্তর নিশ্চিত তথ্য নয়।\n\n"
CUT_OFF_NOTICE = "\n\n⚠️ উত্তরটি মাঝপথে থেমে গেছে। আবার চেষ্টা করো।"


def get_today() -> str:
    try:
        from zoneinfo import ZoneInfo
        now = datetime.now(ZoneInfo("Asia/Dhaka"))
    except Exception:
        now = datetime.now()
    return f"{now.strftime('%B')} {now.day}, {now.year}"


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
        async with httpx.AsyncClient(timeout=5, follow_redirects=True, headers=headers) as http:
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
    parts: List[str] = [f"Current Date: {get_today()}"]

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


def build_system_instruction(search_enabled: bool) -> str:
    base = (
        f"You are NOOR, a smart, helpful and natural AI assistant. Current Date: {get_today()}.\n"
        "Rules:\n"
        "1. Reply in the same language as the user's latest message "
        "(Bangla for Bangla, English for English).\n"
        "2. Use Conversation History and Saved Memory so follow-up questions keep their context.\n"
        "3. Never repeat or quote the user's question back to them.\n"
        "4. When webpage text is provided, base your answer on it.\n"
    )
    if search_enabled:
        base += (
            "5. For any factual question (government services, laws, fees, deadlines, "
            "documents, offices, news, prices, people), you MUST use Google Search first "
            "and answer ONLY from what the search results say. "
            "Prefer official government websites (for example .gov.bd) over other sources.\n"
            "6. NEVER guess or answer from general knowledge for such questions. "
            "If you cannot find reliable information, clearly say that you could not find it.\n"
            "7. Mention which website each key fact comes from.\n"
        )
    else:
        base += (
            "5. You cannot search the web right now. For factual questions about "
            "government services, laws, fees, deadlines or news, do not guess. "
            "Say you cannot verify it, and share only what you are sure about.\n"
        )
    return base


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

    prompt = build_prompt(
        message=clean_msg,
        history=history,
        memories=memories,
        url_context="\n\n".join(url_texts),
    )

    is_small_talk = clean_msg.lower() in SMALL_TALK and not urls
    use_search = enable_web_search and not is_small_talk

    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()

    def put(item: Optional[str]) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, item)

    def _producer() -> None:
        try:
            keys = get_api_keys()
            clients_to_try: List[Optional[str]] = keys if keys else [None]
            models_to_try = [model_name] + [m for m in MODELS_PRIORITY if m != model_name]
            search_modes = [True, False] if use_search else [False]

            for key in clients_to_try:
                client = genai.Client(api_key=key) if key else genai.Client()
                for mdl in models_to_try:
                    for with_search in search_modes:
                        got_any = False
                        sources: Dict[str, str] = {}
                        try:
                            config = types.GenerateContentConfig(
                                system_instruction=build_system_instruction(with_search),
                                tools=[types.Tool(google_search=types.GoogleSearch())] if with_search else None,
                            )
                            for chunk in client.models.generate_content_stream(
                                model=mdl,
                                contents=prompt,
                                config=config,
                            ):
                                for cand in (getattr(chunk, "candidates", None) or []):
                                    gm = getattr(cand, "grounding_metadata", None)
                                    for gc in (getattr(gm, "grounding_chunks", None) or []):
                                        web = getattr(gc, "web", None)
                                        if web and getattr(web, "uri", None):
                                            sources[web.uri] = getattr(web, "title", None) or web.uri

                                txt = getattr(chunk, "text", None) or ""
                                if txt:
                                    if not got_any and use_search and not with_search:
                                        put(NO_SEARCH_NOTICE)
                                    got_any = True
                                    put(txt)
                        except Exception as exc:
                            print(f"[NOOR STREAM ERROR] key_present={bool(key)} model={mdl}: {exc}", flush=True)
                            if got_any:
                                put(CUT_OFF_NOTICE)
                                return
                            continue

                        if got_any:
                            if sources:
                                lines = [
                                    f"{i}. {title} - {uri}"
                                    for i, (uri, title) in enumerate(sources.items(), 1)
                                ]
                                put("\n\nSources / সোর্স:\n" + "\n".join(lines))
                            return
        finally:
            put(None)

    producer_task = asyncio.create_task(asyncio.to_thread(_producer))

    while True:
        token = await queue.get()
        if token is None:
            break
        yield token

    await producer_task


def format_sse_token(token: str) -> str:
    return f"data: {json.dumps({'token': token}, ensure_ascii=False)}\n\n"
