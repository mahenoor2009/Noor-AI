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

try:
    from ddgs import DDGS
except Exception:
    try:
        from duckduckgo_search import DDGS
    except Exception:
        DDGS = None

MODEL_NAME = "gemini-3.5-flash-lite"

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
    return cleaned[:3]


def should_search_web(message: str, enable_web_search: bool) -> bool:
    if not enable_web_search:
        return False
    msg = (message or "").strip().lower()
    if not msg:
        return False
    if extract_urls(msg):
        return True
    if len(msg) <= 4 and msg in {"hi", "hello", "হাই", "হ্যালো", "কেমন আছ", "কেমন আছো"}:
        return False
    return any(k in msg for k in SEARCH_KEYWORDS) or len(msg) > 12


async def fetch_url_summary(url: str, max_chars: int = 2400) -> str:
    try:
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/124.0.0.0 Safari/537.36"
            )
        }
        async with httpx.AsyncClient(timeout=4.0, follow_redirects=True, headers=headers) as http:
            resp = await http.get(url)
            resp.raise_for_status()
            soup = BeautifulSoup(resp.text, "html.parser")
            for tag in soup(["script", "style", "noscript", "svg", "nav", "footer"]):
                tag.decompose()
            title = soup.title.string.strip() if soup.title and soup.title.string else url
            lines = [line.strip() for line in soup.get_text("\n").splitlines() if line.strip()]
            body = " ".join(lines)[:max_chars]
            return f"URL: {url}\nTitle: {title}\nContent: {body}"
    except Exception as exc:
        return f"URL: {url}\nNote: Direct fetch limited ({str(exc)[:80]})."


def _ddgs_sync(query: str, max_results: int = 5) -> List[Dict[str, str]]:
    if DDGS is None or not query.strip():
        return []
    out: List[Dict[str, str]] = []
    try:
        with DDGS(timeout=4) as ddgs:
            for item in ddgs.text(query, max_results=max_results):
                out.append({
                    "title": item.get("title", ""),
                    "href": item.get("href", ""),
                    "body": item.get("body", ""),
                })
    except Exception:
        pass
    return out


async def build_search_context(message: str) -> str:
    sections: List[str] = []
    urls = extract_urls(message)

    url_tasks = [fetch_url_summary(u) for u in urls]
    clean_query = re.sub(r"https?://\S+", "", message).strip() or message
    ddgs_task = asyncio.to_thread(_ddgs_sync, clean_query[:180], 5)

    try:
        gathered = await asyncio.wait_for(
            asyncio.gather(*url_tasks, ddgs_task, return_exceptions=True),
            timeout=4.5,
        )
    except Exception:
        return ""

    if not gathered:
        return ""

    ddgs_hits = gathered[-1]
    url_texts = gathered[:-1]

    for ut in url_texts:
        if isinstance(ut, str) and ut.strip():
            sections.append(ut)

    if isinstance(ddgs_hits, list) and ddgs_hits:
        lines = []
        for idx, h in enumerate(ddgs_hits, start=1):
            lines.append(
                f"{idx}. {h.get('title', '')} | Link: {h.get('href', '')} | Summary: {h.get('body', '')}"
            )
        sections.append("Web Search Results:\n" + "\n".join(lines))

    return "\n\n".join(sections)


def build_prompt(
    message: str,
    history: Optional[List[Dict[str, str]]] = None,
    memories: Optional[List[str]] = None,
    web_context: str = "",
) -> str:
    parts: List[str] = []

    if memories:
        parts.append("Past Context:\n" + "\n".join(memories[:3]))

    if history:
        hist_lines = []
        for m in history[-6:]:
            role = m.get("role", "user")
            content = (m.get("content") or "").strip()
            if content and content != "Thinking...":
                hist_lines.append(f"{role.capitalize()}: {content[:350]}")
        if hist_lines:
            parts.append("Recent Chat:\n" + "\n".join(hist_lines))

    if web_context:
        parts.append(
            "Collected Web & Link Data (use these facts and include links when available):\n"
            + web_context
        )

    parts.append(f"User Request:\n{message}")
    return "\n\n".join(parts)


def _generate_fast(prompt: str, config: types.GenerateContentConfig) -> str:
    keys = get_api_keys()
    clients_to_try: List[Optional[str]] = keys if keys else [None]

    last_exc: Optional[Exception] = None
    for key in clients_to_try:
        try:
            client = get_gemini_client(key)
            resp = client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt,
                config=config,
            )
            txt = (getattr(resp, "text", None) or "").strip()
            if txt:
                return txt
        except Exception as exc:
            last_exc = exc
            err_s = str(exc)
            if "429" in err_s or "RESOURCE_EXHAUSTED" in err_s or "quota" in err_s.lower():
                continue
            raise

    if last_exc:
        raise last_exc
    return ""


async def stream_noor_reply(
    message: str,
    history: Optional[List[Dict[str, str]]] = None,
    memories: Optional[List[str]] = None,
    enable_web_search: bool = True,
    model_name: str = MODEL_NAME,
) -> AsyncGenerator[str, None]:
    do_search = should_search_web(message, enable_web_search)
    web_context = await build_search_context(message) if do_search else ""
    prompt = build_prompt(
        message=message,
        history=history,
        memories=memories,
        web_context=web_context,
    )

    system_instruction = (
        "You are NOOR, a smart, helpful AI assistant. "
        "Reply clearly in the user's language (Bangla, English, or any other language). "
        "Use provided web/link data and Google Search when available, organize answers clearly, "
        "include direct links when available, and clearly state if any detail cannot be confirmed."
    )

    tools = [types.Tool(google_search=types.GoogleSearch())] if do_search else None
    config = types.GenerateContentConfig(
        system_instruction=system_instruction,
        tools=tools,
    )

    try:
        full_text = await asyncio.to_thread(_generate_fast, prompt, config)
    except Exception as exc:
        err_str = str(exc)
        if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str or "quota" in err_str.lower():
            full_text = (
                "এই মুহূর্তে Gemini API-এর ফ্রি ব্যবহারের কোটা/লিমিট পূর্ণ হয়ে গেছে। "
                "একটু সময় অপেক্ষা করে আবার চেষ্টা করো, অথবা Google AI Studio থেকে নতুন/সচল API Key বসিয়ে Render-এ আপডেট করে নাও।"
            )
        else:
            full_text = f"দুঃখিত, এই মুহূর্তে উত্তর আনতে সমস্যা হয়েছে ({err_str[:160]})।"

    if not full_text:
        full_text = "এই মুহূর্তে উত্তর তৈরি করা যায়নি, দয়া করে আরেকবার চেষ্টা করো।"

    step = 60
    for i in range(0, len(full_text), step):
        yield full_text[i : i + step]


def format_sse_token(token: str) -> str:
    return f"data: {json.dumps({'token': token}, ensure_ascii=False)}\n\n"
        
