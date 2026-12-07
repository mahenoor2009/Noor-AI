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

DEFAULT_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3-flash-preview",
    "gemini-2.5-flash-lite",
]


def get_gemini_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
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


async def fetch_url_summary(url: str, max_chars: int = 2000) -> str:
    try:
        headers = {"User-Agent": "Mozilla/5.0 (compatible; NOOR-AI/1.0)"}
        async with httpx.AsyncClient(timeout=2.5, follow_redirects=True, headers=headers) as http:
            resp = await http.get(url)
            resp.raise_for_status()
            soup = BeautifulSoup(resp.text, "html.parser")
            for tag in soup(["script", "style", "noscript", "svg"]):
                tag.decompose()
            title = soup.title.string.strip() if soup.title and soup.title.string else url
            lines = [line.strip() for line in soup.get_text("\n").splitlines() if line.strip()]
            body = " ".join(lines)[:max_chars]
            return f"URL: {url}\nTitle: {title}\nContent: {body}"
    except Exception:
        return ""


def _ddgs_sync(query: str, max_results: int = 3) -> List[Dict[str, str]]:
    if DDGS is None or not query.strip():
        return []
    out: List[Dict[str, str]] = []
    try:
        with DDGS(timeout=3) as ddgs:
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
    ddgs_task = asyncio.to_thread(_ddgs_sync, message[:180], 3)

    try:
        gathered = await asyncio.wait_for(
            asyncio.gather(*url_tasks, ddgs_task, return_exceptions=True),
            timeout=2.8,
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
                f"{idx}. {h.get('title', '')} | {h.get('href', '')} | {h.get('body', '')}"
            )
        sections.append("Web Snippets:\n" + "\n".join(lines))

    return "\n\n".join(sections)


def build_prompt(
    message: str,
    history: Optional[List[Dict[str, str]]] = None,
    memories: Optional[List[str]] = None,
    web_context: str = "",
) -> str:
    parts: List[str] = []

    if memories:
        parts.append("Past Context:\n" + "\n".join(memories[:4]))

    if history:
        hist_lines = []
        for m in history[-8:]:
            role = m.get("role", "user")
            content = (m.get("content") or "").strip()
            if content and content != "Thinking...":
                hist_lines.append(f"{role.capitalize()}: {content[:500]}")
        if hist_lines:
            parts.append("Recent Chat:\n" + "\n".join(hist_lines))

    if web_context:
        parts.append("Live Web Info:\n" + web_context)

    parts.append(f"Question:\n{message}")
    return "\n\n".join(parts)


def _generate_with_fallback(
    model_name: str,
    prompt: str,
    config: types.GenerateContentConfig,
) -> str:
    client = get_gemini_client()
    candidates = []
    if model_name and model_name != "gemini-2.5-flash":
        candidates.append(model_name)
    for m in DEFAULT_MODELS:
        if m not in candidates:
            candidates.append(m)

    last_err: Optional[Exception] = None
    for cand in candidates:
        try:
            resp = client.models.generate_content(
                model=cand,
                contents=prompt,
                config=config,
            )
            txt = getattr(resp, "text", None)
            if txt and txt.strip():
                return txt.strip()
        except Exception as exc:
            last_err = exc
            continue

    if last_err:
        raise last_err
    return ""


async def stream_noor_reply(
    message: str,
    history: Optional[List[Dict[str, str]]] = None,
    memories: Optional[List[str]] = None,
    enable_web_search: bool = True,
    model_name: str = "gemini-3.5-flash-lite",
) -> AsyncGenerator[str, None]:
    web_context = await build_search_context(message) if enable_web_search else ""
    prompt = build_prompt(
        message=message,
        history=history,
        memories=memories,
        web_context=web_context,
    )

    system_instruction = (
        "You are NOOR, a fast, helpful AI assistant. "
        "Reply clearly in the user's language (Bangla, English, or any other language). "
        "Use live web info or Google Search when available, include links when helpful, "
        "and be concise and well-organized."
    )

    tools = [types.Tool(google_search=types.GoogleSearch())] if enable_web_search else None
    config = types.GenerateContentConfig(
        system_instruction=system_instruction,
        tools=tools,
    )

    full_text = await asyncio.to_thread(_generate_with_fallback, model_name, prompt, config)
    if not full_text:
        full_text = "এই মুহূর্তে উত্তর তৈরি করা যায়নি, দয়া করে আরেকবার চেষ্টা করো।"

    step = 40
    for i in range(0, len(full_text), step):
        yield full_text[i : i + step]
        await asyncio.sleep(0.005)


def format_sse_token(token: str) -> str:
    return f"data: {json.dumps({'token': token}, ensure_ascii=False)}\n\n"
    
