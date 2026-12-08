import asyncio
import json
import os
import re
import time
from typing import AsyncGenerator, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, unquote, urlparse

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

_RESPONSE_CACHE: Dict[str, Tuple[float, str]] = {}
CACHE_TTL_SECONDS = 3600

SMALL_TALK = {
    "hi", "hello", "hey", "hi noor", "hello noor", "what's up", "whats up",
    "how are you", "thanks", "thank you", "ok", "okay", "bye",
    "হাই", "হ্যালো", "কেমন আছ", "কেমন আছো", "ধন্যবাদ", "ঠিক আছে", "বাই"
}


def is_mostly_english(text: str) -> bool:
    if not text:
        return False
    ascii_letters = sum(1 for ch in text if "a" <= ch.lower() <= "z")
    bn_letters = sum(1 for ch in text if "\u0980" <= ch <= "\u09ff")
    return ascii_letters > 0 and ascii_letters >= bn_letters


def clean_url(raw_url: str) -> str:
    if not raw_url:
        return ""
    u = raw_url.strip()
    if u.startswith("/go/") or "/go/v1/" in u:
        return ""
    parsed = urlparse(u)
    if "duckduckgo.com" in parsed.netloc and parsed.path.startswith("/l/"):
        qs = parse_qs(parsed.query)
        uddg = qs.get("uddg", [""])[0]
        if uddg:
            u = unquote(uddg)
            parsed = urlparse(u)
    if parsed.scheme in ("http", "https") and parsed.netloc:
        return u
    return ""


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
        u = clean_url(u.rstrip(").,!?]"))
        if u and u not in cleaned:
            cleaned.append(u)
    return cleaned[:3]


def should_search_web(message: str, enable_web_search: bool) -> bool:
    if not enable_web_search:
        return False
    msg = (message or "").strip().lower()
    if not msg:
        return False
    if extract_urls(msg):
        return True
    if msg in SMALL_TALK or len(msg) <= 5:
        return False
    return True


async def fetch_url_details(url: str, max_chars: int = 4500) -> Dict[str, str]:
    valid_url = clean_url(url)
    if not valid_url:
        return {}
    try:
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/125.0.0.0 Safari/537.36"
            ),
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9,bn;q=0.8",
        }
        async with httpx.AsyncClient(timeout=2.5, follow_redirects=True, headers=headers) as http:
            resp = await http.get(valid_url)
            resp.raise_for_status()
            soup = BeautifulSoup(resp.text, "html.parser")
            for tag in soup(["script", "style", "noscript", "svg", "nav", "footer", "header", "aside"]):
                tag.decompose()

            title = ""
            if soup.title and soup.title.string:
                title = soup.title.string.strip()
            if not title:
                h1 = soup.find("h1")
                title = h1.get_text(" ", strip=True) if h1 else valid_url

            container = soup.find("article") or soup.find("main") or soup.body or soup
            blocks = []
            for el in container.find_all(["h1", "h2", "h3", "p", "li"]):
                txt = re.sub(r"\s+", " ", el.get_text(" ", strip=True)).strip()
                if len(txt) >= 20 and txt not in blocks:
                    blocks.append(txt)

            if blocks:
                body = "\n".join(blocks)[:max_chars]
            else:
                lines = [re.sub(r"\s+", " ", ln).strip() for ln in container.get_text("\n").splitlines()]
                body = " ".join([ln for ln in lines if ln])[:max_chars]

            if not body:
                return {}
            return {"url": valid_url, "title": title, "body": body}
    except Exception:
        return {}


def _ddgs_sync(query: str, max_results: int = 5) -> List[Dict[str, str]]:
    if DDGS is None or not query.strip():
        return []
    out: List[Dict[str, str]] = []
    try:
        with DDGS(timeout=2.0) as ddgs:
            for item in ddgs.text(query, max_results=max_results):
                href = clean_url(item.get("href", ""))
                title = (item.get("title") or "").strip()
                body = (item.get("body") or "").strip()
                if title or body:
                    out.append({
                        "title": title,
                        "href": href,
                        "body": body,
                    })
    except Exception:
        pass
    return out


async def gather_web_data_fast(message: str) -> Dict[str, List[Dict[str, str]]]:
    urls = extract_urls(message)
    clean_query = re.sub(r"https?://\S+", "", message).strip()

    url_tasks = [fetch_url_details(u) for u in urls]
    # লিংক না থাকলে বা লিংকের সাথে প্রশ্ন থাকলে সার্চও চালাবে
    search_query = clean_query if clean_query else (urls[0] if urls else "")
    ddgs_task = asyncio.to_thread(_ddgs_sync, search_query[:160], 5) if search_query else None

    tasks = list(url_tasks)
    if ddgs_task is not None:
        tasks.append(ddgs_task)

    if not tasks:
        return {"urls": [], "hits": []}

    try:
        gathered = await asyncio.wait_for(
            asyncio.gather(*tasks, return_exceptions=True),
            timeout=2.8,
        )
    except Exception:
        return {"urls": [], "hits": []}

    url_items: List[Dict[str, str]] = []
    hits: List[Dict[str, str]] = []

    if ddgs_task is not None:
        raw_urls = gathered[:-1]
        raw_hits = gathered[-1]
        if isinstance(raw_hits, list):
            hits = raw_hits
    else:
        raw_urls = gathered

    for item in raw_urls:
        if isinstance(item, dict) and item.get("body"):
            url_items.append(item)

    return {"urls": url_items, "hits": hits}


def format_web_context(web_data: Dict[str, List[Dict[str, str]]]) -> str:
    sections: List[str] = []
    for u in web_data.get("urls", []):
        sections.append(f"Opened Page URL: {u['url']}\nPage Title: {u['title']}\nDetailed Page Content:\n{u['body']}")

    hits = web_data.get("hits", [])
    if hits:
        lines = []
        for idx, h in enumerate(hits, start=1):
            src_part = f" | URL: {h['href']}" if h.get("href") else ""
            lines.append(f"{idx}. {h.get('title', '')}{src_part} | Summary: {h.get('body', '')}")
        sections.append("Web Search Results:\n" + "\n".join(lines))

    return "\n\n".join(sections)


def build_clean_data_reply(message: str, web_data: Dict[str, List[Dict[str, str]]]) -> str:
    """অজুহাত ছাড়া সরাসরি সংগৃহীত তথ্য বা সহায়ক উত্তর দেয়"""
    eng = is_mostly_english(message)
    parts: List[str] = []

    for u in web_data.get("urls", []):
        block = f"**{u['title']}**\n{u['body'][:1500]}"
        if u.get("url"):
            block += f"\n\n{'Source Link' if eng else 'উৎস লিংক'}: {u['url']}"
        parts.append(block)

    hits = web_data.get("hits", [])
    if hits:
        lines = []
        for idx, h in enumerate(hits[:4], start=1):
            title = h.get("title", "").strip()
            body = h.get("body", "").strip()
            href = h.get("href", "").strip()
            entry = f"{idx}. **{title}**\n{body}".strip()
            if href:
                entry += f"\n{'Link' if eng else 'লিংক'}: {href}"
            lines.append(entry)
        parts.append("\n\n".join(lines))

    if parts:
        return "\n\n".join(parts)

    low = (message or "").strip().lower()
    if any(g in low for g in ("hi", "hello", "hey", "what's up", "whats up", "how are you")):
        return "Hey! I'm ready—ask me anything, share a link, or tell me what you want to look up."
    if any(g in low for g in ("হাই", "হ্যালো", "কেমন আছ", "কেমন আছো")):
        return "হ্যালো! বলো, কী জানতে চাও বা কোন লিংক/বিষয় নিয়ে কাজ করতে চাও?"

    if eng:
        return "Share a link, key terms, or the exact topic you want covered, and I will pull the details right away."
    return "কোনো লিংক, নির্দিষ্ট কীওয়ার্ড বা বিষয়টা আরেকটু পরিষ্কার করে বলো—আমি বিস্তারিত তথ্য বের করে দিচ্ছি।"


def build_prompt(
    message: str,
    history: Optional[List[Dict[str, str]]] = None,
    memories: Optional[List[str]] = None,
    web_context: str = "",
) -> str:
    parts: List[str] = ["Current Date: December 8, 2026"]

    if memories:
        parts.append("Past Context:\n" + "\n".join(memories[:2]))

    if history:
        hist_lines = []
        for m in history[-4:]:
            role = m.get("role", "user")
            content = (m.get("content") or "").strip()
            if content and content != "Thinking...":
                hist_lines.append(f"{role.capitalize()}: {content[:260]}")
        if hist_lines:
            parts.append("Recent Chat:\n" + "\n".join(hist_lines))

    if web_context:
        parts.append("Extracted Web & Link Information:\n" + web_context)

    parts.append(f"User Message:\n{message}")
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
    if len(_RESPONSE_CACHE) > 250:
        oldest_key = next(iter(_RESPONSE_CACHE))
        _RESPONSE_CACHE.pop(oldest_key, None)
    _RESPONSE_CACHE[key] = (time.time(), val)


async def stream_noor_reply(
    message: str,
    history: Optional[List[Dict[str, str]]] = None,
    memories: Optional[List[str]] = None,
    enable_web_search: bool = True,
    model_name: str = MODEL_NAME,
) -> AsyncGenerator[str, None]:
    clean_msg = (message or "").strip()
    cache_key = clean_msg.lower()

    cached = _get_cached(cache_key)
    if cached:
        for i in range(0, len(cached), 100):
            yield cached[i : i + 100]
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
        "You are NOOR, a smart, helpful, and direct AI assistant in December 2026. "
        "STRICT RULES:\n"
        "1. Always respond in the exact language of the user's latest message (English for English, Bangla for Bangla, or the requested language).\n"
        "2. Never repeat or quote the user's message back.\n"
        "3. Never mention API quotas, rate limits, or technical excuses.\n"
        "4. When a link or web data is provided, read it carefully and explain the details clearly with direct source links.\n"
        "5. Keep responses well-structured, accurate, and easy to read."
    )

    tools = [types.Tool(google_search=types.GoogleSearch())] if do_search else None
    config = types.GenerateContentConfig(
        system_instruction=system_instruction,
        tools=tools,
    )

    queue: asyncio.Queue[Optional[str]] = asyncio.Queue()
    collected: List[str] = []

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
            except Exception:
                continue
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

    fallback_text = build_clean_data_reply(clean_msg, web_data)
    for i in range(0, len(fallback_text), 100):
        yield fallback_text[i : i + 100]


def format_sse_token(token: str) -> str:
    return f"data: {json.dumps({'token': token}, ensure_ascii=False)}\n\n"
