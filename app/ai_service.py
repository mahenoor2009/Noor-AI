import os
import re
from typing import AsyncGenerator, Dict, List, Optional
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup
from ddgs import DDGS
from google import genai
from google.genai import types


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
    return cleaned[:3]


async def fetch_url_summary(url: str, max_chars: int = 3500) -> str:
    try:
        headers = {"User-Agent": "Mozilla/5.0 (compatible; NOOR-AI/1.0)"}
        async with httpx.AsyncClient(timeout=10.0, follow_redirects=True, headers=headers) as http:
            resp = await http.get(url)
            resp.raise_for_status()
            soup = BeautifulSoup(resp.text, "html.parser")
            for tag in soup(["script", "style", "noscript", "svg"]):
                tag.decompose()
            title = soup.title.string.strip() if soup.title and soup.title.string else url
            lines = [line.strip() for line in soup.get_text("\n").splitlines() if line.strip()]
            body = " ".join(lines)[:max_chars]
            return f"Source URL: {url}\nTitle: {title}\nExtracted Content: {body}"
    except Exception as exc:
        return f"Source URL: {url}\nNote: Could not read full page directly ({exc})."


def search_web_snippets(query: str, max_results: int = 6) -> List[Dict[str, str]]:
    if not query.strip():
        return []
    results: List[Dict[str, str]] = []
    try:
        with DDGS() as ddgs:
            for item in ddgs.text(query, max_results=max_results):
                results.append({
                    "title": item.get("title", ""),
                    "href": item.get("href", ""),
                    "body": item.get("body", ""),
                })
    except Exception:
        pass
    return results


async def build_search_context(message: str) -> str:
    sections: List[str] = []
    urls = extract_urls(message)
    for u in urls:
        sections.append(await fetch_url_summary(u))

    hits = search_web_snippets(message, max_results=6)
    if hits:
        formatted = []
        for idx, h in enumerate(hits, start=1):
            formatted.append(
                f"{idx}. {h.get('title')}\n   Link: {h.get('href')}\n   Summary: {h.get('body')}"
            )
        sections.append("Web Search Results:\n" + "\n".join(formatted))

    return "\n\n".join(sections)


def build_prompt_with_context(
    message: str,
    history: Optional[List[Dict[str, str]]] = None,
    memories: Optional[List[str]] = None,
    web_context: str = "",
) -> str:
    parts: List[str] = []

    if memories:
        parts.append("Relevant Past Context:\n" + "\n".join(memories[:10]))

    if history:
        hist_lines = []
        for m in history[-20:]:
            role = m.get("role", "user")
            content = m.get("content", "")
            if content:
                hist_lines.append(f"{role.capitalize()}: {content}")
        if hist_lines:
            parts.append("Conversation History:\n" + "\n".join(hist_lines))

    if web_context:
        parts.append(
            "Live Internet Research Data (use this to answer accurately and include source links):\n"
            + web_context
        )

    parts.append(f"Current User Question:\n{message}")
    return "\n\n---\n\n".join(parts)


async def stream_noor_reply(
    message: str,
    history: Optional[List[Dict[str, str]]] = None,
    memories: Optional[List[str]] = None,
    enable_web_search: bool = True,
    model_name: str = "gemini-2.5-flash",
) -> AsyncGenerator[str, None]:
    client = get_gemini_client()
    web_context = ""
    if enable_web_search:
        web_context = await build_search_context(message)

    final_prompt = build_prompt_with_context(
        message=message,
        history=history,
        memories=memories,
        web_context=web_context,
    )

    system_instruction = (
        "You are NOOR, a helpful, intelligent AI assistant. "
        "Understand and reply in the language the user uses (Bangla, English, or any other language). "
        "When live web search results or webpage contents are provided, organize the facts clearly, "
        "include direct source links when available, and clearly state if any detail is unverified."
    )

    tools = [types.Tool(google_search=types.GoogleSearch())] if enable_web_search else None
    config = types.GenerateContentConfig(
        system_instruction=system_instruction,
        tools=tools,
    )

    response = client.models.generate_content_stream(
        model=model_name,
        contents=final_prompt,
        config=config,
    )

    for chunk in response:
        text = getattr(chunk, "text", None)
        if text:
            yield text
