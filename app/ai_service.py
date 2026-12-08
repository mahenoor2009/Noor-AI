import asyncio
import json
import os
import re
import time
from typing import AsyncGenerator, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup
from google import genai
from google.genai import types

try:
    from ddgs import DDGS
except Exception:
    try:
        from duckduckgo_search import DDGS
    except Exception:
        DDGS = None

MODEL_NAME = "gemini-3.5-flash-lite"

# সাধারণ প্রশ্নের উত্তর ২ ঘণ্টার জন্য ক্যাশে রাখবে (দ্রুত উত্তর + কোটা সাশ্রয়)
_RESPONSE_CACHE: Dict[str, Tuple[float, str]] = {}
CACHE_TTL_SECONDS = 7200

SEARCH_KEYWORDS = (
    "খোঁজ", "খুঁজে", "সার্চ", "লিংক", "link", "search", "latest", "news",
    "আজকে", "আজকের", "সর্বশেষ", "বর্তমান", "উপবৃত্তি", "রেজাল্ট", "result",
    "দাম", "price", "weather", "আবহাওয়া", "ফেসবুক", "facebook", "ইউটিউব", "youtube",
    "গুগল", "google", "ওয়েবসাইট", "website", "তথ্য", "বিজ্ঞপ্তি", "আবেদন",
    "পরীক্ষা", "ভর্তি", "কোর্স", "ঘেঁটে", "উৎস"
)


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


def get_gemini_client(api_key: Optional[str] = None) -> genai.Client:
    if api_key:
        return genai.Client(api_key=api_key)
    return genai.Client()


def extract_urls(text: str) -> List[str]:
    if not text:
        return []
    urls = re.findall(r"https?://[^\s<>'\"]+", text)
    cleaned: List[str] = []
    for u in urls:
        u = u.rstrip(").,!?]")
        parsed = urlparse(u)
        if parsed.scheme in ("http", "https") and parsed.netloc:
            cleaned.append(u)
    return cleaned[:2]


def should_search_web(message: str, enable_web_search: bool) -> bool:
    if not enable_web_search:
        return False
    msg = (message or "").strip().lower()
    if not msg:
        return False
    if extract_urls(msg):
        return True
    if len(msg) <= 10:
        return False
    return any(k in msg for k in SEARCH_KEYWORDS)


async def fetch_url_summary(url: str, max_chars: int = 1800) -> Dict[str, str]:
    try:
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/124.0.0.0 Safari/537.36"
            )
        }
        async with httpx.AsyncClient(timeout=1.6, follow_redirects=True, headers=headers) as http:
            resp = await http.get(url)
            resp.raise_for_status()
            soup = BeautifulSoup(resp.text, "html.parser")
            for tag in soup(["script", "style", "noscript", "svg", "nav", "footer"]):
                tag.decompose()
            title = soup.title.string.strip() if soup.title and soup.title.string else url
            lines = [line.strip() for line in soup.get_text("\n").splitlines() if line.strip()]
            body = " ".join(lines)[:max_chars]
            return {"url": url, "title": title, "body": body}
    except Exception:
        return {}


def _ddgs_sync(query: str, max_results: int = 4) -> List[Dict[str, str]]:
    if DDGS is None or not query.strip():
        return []
    out: List[Dict[str, str]] = []
    try:
        with DDGS(timeout=1.6) as ddgs:
            for item in ddgs.text(query, max_results=max_results):
                out.append({
                    "title": item.get("title", ""),
                    "href": item.get("href", ""),
                    "body": item.get("body", ""),
                })
    except Exception:
        pass
    return out


async def gather_web_data_fast(message: str) -> Dict[str, List[Dict[str, str]]]:
    urls = extract_urls(message)
    clean_query = re.sub(r"https?://\S+", "", message).strip() or message

    url_tasks = [fetch_url_summary(u) for u in urls]
    ddgs_task = asyncio.to_thread(_ddgs_sync, clean_query[:160], 4)

    try:
        gathered = await asyncio.wait_for(
            asyncio.gather(*url_tasks, ddgs_task, return_exceptions=True),
            timeout=1.8,
        )
    except Exception:
        return {"urls": [], "hits": []}

    url_items: List[Dict[str, str]] = []
    for item in gathered[:-1]:
        if isinstance(item, dict) and item.get("body"):
            url_items.append(item)

    hits: List[Dict[str, str]] = []
    if isinstance(gathered[-1], list):
        hits = gathered[-1]

    return {"urls": url_items, "hits": hits}


def format_web_context(web_data: Dict[str, List[Dict[str, str]]]) -> str:
    sections: List[str] = []
    for u in web_data.get("urls", []):
        sections.append(f"URL: {u['url']}\nTitle: {u['title']}\nContent: {u['body']}")

    hits = web_data.get("hits", [])
    if hits:
        lines = [
            f"{idx}. {h.get('title', '')} | Link: {h.get('href', '')} | Summary: {h.get('body', '')}"
            for idx, h in enumerate(hits, start=1)
        ]
        sections.append("Web Search Results:\n" + "\n".join(lines))

    return "\n\n".join(sections)


def build_direct_fallback_reply(message: str, web_data: Dict[str, List[Dict[str, str]]]) -> str:
    parts: List[str] = []
    for u in web_data.get("urls", []):
        parts.append(f"**{u['title']}**\n{u['body'][:550]}\nলিংক: {u['url']}")

    hits = web_data.get("hits", [])
    if hits:
        lines = []
        for idx, h in enumerate(hits[:4], start=1):
            title = h.get("title", "").strip()
            body = h.get("body", "").strip()
            href = h.get("href", "").strip()
            lines.append(f"{idx}. **{title}**\n{body}\nউৎস: {href}")
        parts.append("\n\n".join(lines))

    if parts:
        return "\n\n".join(parts)

    msg_clean = message.strip()
    if any(g in msg_clean.lower() for g in ("hi", "hello", "হাই", "হ্যালো")):
        return "হ্যালো! বলো, কীভাবে সাহায্য করতে পারি?"
    return f"'{msg_clean}' বিষয়ে আরেকটু নির্দিষ্ট করে প্রশ্ন করলে আমি সাথে সাথে খুঁজে দিচ্ছি।"


def build_prompt(
    message: str,
    history: Optional[List[Dict[str, str]]] = None,
    memories: Optional[List[str]] = None,
    web_context: str = "",
) -> str:
    parts: List[str] = []

    if memories:
        parts.append("Past Context:\n" + "\n".join(memories[:2]))

    if history:
        hist_lines = []
        for m in history[-4:]:
            role = m.get("role", "user")
            content = (m.get("content") or "").strip()
            if content and content != "Thinking...":
                hist_lines.append(f"{role.capitalize()}: {content[:280]}")
        if hist_lines:
            parts.append("Recent Chat:\n" + "\n".join(hist_lines))

    if web_context:
        parts.append("Web Info:\n" + web_context)

    parts.append(f"Question:\n{message}")
    return "\n\n".join(parts)


def _get_cached(key: str) -> Optional[str]:
    item = _RESPONSE_CACHE.get(key)
    if not item:
        return None
    ts, val = item
    if time.time() - ts > CACHE_TTL_SECONDS:
        _RESPONSE_CACHE.pop(key, None)
        return None
    return val


def _set_cached(key: str, val: str) -> None:
    if len(_RESPONSE_CACHE) > 300:
        oldest_key = next(iter(_RESPONSE_CACHE))
        _RESPONSE_CACHE.pop(oldest_key, None)
    _RESPONSE_CACHE[key] = (time.time(), val)


def _stream_sync_chunks(prompt: str, config: types.GenerateContentConfig) -> List[str]:
    """সিঙ্ক্রোনাস স্ট্রিম থেকে চাংক সংগ্রহ করে"""
    keys = get_api_keys()
    clients_to_try: List[Optional[str]] = keys if keys else [None]

    last_exc: Optional[Exception] = None
    for key in clients_to_try:
        try:
            client = get_gemini_client(key)
            chunks: List[str] = []
            for chunk in client.models.generate_content_stream(
                model=MODEL_NAME,
                contents=prompt,
                config=config,
            ):
                txt = getattr(chunk, "text", None) or ""
                if txt:
                    chunks.append(txt)
            if chunks:
                return chunks
        except Exception as exc:
            last_exc = exc
            err_s = str(exc)
            if "429" in err_s or "RESOURCE_EXHAUSTED" in err_s or "quota" in err_s.lower():
                continue
            raise

    if last_exc:
        raise last_exc
    return []


async def stream_noor_reply(
    message: str,
    history: Optional[List[Dict[str, str]]] = None,
    memories: Optional[List[str]] = None,
    enable_web_search: bool = True,
    model_name: str = MODEL_NAME,
) -> AsyncGenerator[str, None]:
    clean_msg = (message or "").strip()
    cache_key = clean_msg.lower()

    # ১. ক্যাশে থাকলে ০.০১ সেকেন্ডেই উত্তর পাঠাবে ("Thinking..." একদমই থাকবে না)
    cached = _get_cached(cache_key)
    if cached:
        for i in range(0, len(cached), 80):
            yield cached[i : i + 80]
        return

    do_search = should_search_web(clean_msg, enable_web_search)
    web_data = await gather_web_data_fast(clean_msg) if do_search else {"urls": [], "hits": []}
    web_context = format_web_context(web_data)

    prompt = build_prompt(
        message=clean_msg,
        history=history,
        memories=memories,
        web_context=web_context,
    )

    system_instruction = (
        "You are NOOR, a fast, friendly, and clear AI assistant. "
        "Answer directly and naturally in the user's language without filler or meta comments. "
        "When web results or links are available, present clear facts and direct links."
    )

    tools = [types.Tool(google_search=types.GoogleSearch())] if do_search else None
    config = types.GenerateContentConfig(
        system_instruction=system_instruction,
        tools=tools,
    )

    # ২. রিয়েল-টাইম স্ট্রিমিং কিউ দিয়ে প্রথম শব্দ তৈরি হওয়া মাত্রই স্ক্রিনে পাঠানো
    queue: asyncio.Queue[Optional[str]] = asyncio.Queue()
    collected: List[str] = []
    error_holder: List[Exception] = []

    def _producer() -> None:
        keys = get_api_keys()
        clients_to_try: List[Optional[str]] = keys if keys else [None]
        for key in clients_to_try:
            try:
                client = get_gemini_client(key)
                got_any = False
                for chunk in client.models.generate_content_stream(
                    model=MODEL_NAME,
                    contents=prompt,
                    config=config,
                ):
                    txt = getattr(chunk, "text", None) or ""
                    if txt:
                        got_any = True
                        collected.append(txt)
                        queue.put_nowait(txt)
                if got_any:
                    queue.put_nowait(None)
                    return
            except Exception as exc:
                error_holder.append(exc)
                err_s = str(exc)
                if "429" in err_s or "RESOURCE_EXHAUSTED" in err_s or "quota" in err_s.lower():
                    continue
                break
        queue.put_nowait(None)

    producer_task = asyncio.create_task(asyncio.to_thread(_producer))

    while True:
        token = await queue.get()
        if token is None:
            break
        yield token

    await producer_task

    full_text = "".join(collected).strip()
    if full_text:
        _set_cached(cache_key, full_text)
        return

    # ৩. যদি API কোটা আটকে থাকে, তবে দ্রুত ফলব্যাক উত্তর
    if not web_data.get("urls") and not web_data.get("hits") and len(clean_msg) > 8:
        web_data = await gather_web_data_fast(clean_msg)
    fallback_text = build_direct_fallback_reply(clean_msg, web_data)
    for i in range(0, len(fallback_text), 80):
        yield fallback_text[i : i + 80]


def format_sse_token(token: str) -> str:
    return f"data: {json.dumps({'token': token}, ensure_ascii=False)}\n\n"
    
