import asyncio
import io
import json
import os
import re
from datetime import datetime
from typing import AsyncGenerator, Dict, List, Optional
from urllib.parse import parse_qs, unquote, urlparse

import httpx
from bs4 import BeautifulSoup
from google import genai
from google.genai import types

MODELS_PRIORITY = [
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
]

SMALL_TALK = {
    "hi", "hello", "hey", "hi noor", "hello noor", "what's up", "whats up",
    "how are you", "thanks", "thank you", "ok", "okay", "bye",
    "হাই", "হ্যালো", "কেমন আছ", "কেমন আছো", "ধন্যবাদ", "ঠিক আছে", "বাই",
}

REFER_HINTS = (
    "উপরের", "ওই", "ঐ", "এই লিংক", "এই লিঙ্ক", "পিডিএফ", "pdf",
    "above", "that link", "this link", "that page", "this page",
)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/125.0.0.0 Safari/537.36"
    )
}

# সমস্যা ধরা পড়ার পর Render-এ NOOR_DEBUG=0 সেট করে দিও,
# তখন ইউজার আর ভেতরের এরর দেখবে না
NOOR_DEBUG = os.getenv("NOOR_DEBUG", "1") == "1"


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


def find_url_in_history(history: Optional[List[Dict[str, str]]]) -> List[str]:
    """আগের মেসেজে দেওয়া লিঙ্ক খুঁজে বের করে (নতুন থেকে পুরোনো দিকে)।"""
    if not history or not isinstance(history, list):
        return []
    for item in reversed(history[-14:]):
        if not isinstance(item, dict):
            continue
        content = item.get("content") or item.get("text") or item.get("message") or ""
        found = extract_urls(content)
        if found:
            return found[:1]
    return []


def _pdf_to_text(data: bytes, max_pages: int = 8) -> str:
    try:
        from pypdf import PdfReader  # requirements.txt এ pypdf লাগবে
        reader = PdfReader(io.BytesIO(data))
        pages = [(p.extract_text() or "") for p in reader.pages[:max_pages]]
        return re.sub(r"\s+", " ", " ".join(pages)).strip()
    except Exception:
        return ""


def _fetch_page_sync(url: str, max_chars: int = 4500) -> str:
    try:
        with httpx.Client(timeout=8, follow_redirects=True, headers=HEADERS) as http:
            resp = http.get(url)
            resp.raise_for_status()

        ctype = resp.headers.get("content-type", "").lower()
        if "pdf" in ctype or urlparse(url).path.lower().endswith(".pdf"):
            body = _pdf_to_text(resp.content)[:max_chars]
            if not body:
                return ""
            return f"URL: {url}\nTitle: PDF document\nContent:\n{body}"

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


async def read_webpage_clean(url: str, max_chars: int = 4500) -> str:
    return await asyncio.to_thread(_fetch_page_sync, url, max_chars)


def _ddg_search(query: str, limit: int = 5) -> List[Dict[str, str]]:
    """Gemini-র সার্চ ফেইল করলে নিজের সার্চ (DuckDuckGo)।"""
    out: List[Dict[str, str]] = []
    try:
        with httpx.Client(timeout=8, follow_redirects=True, headers=HEADERS) as http:
            resp = http.post("https://html.duckduckgo.com/html/", data={"q": query})
            resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        for r in soup.select("div.result"):
            a = r.select_one("a.result__a")
            if not a:
                continue
            href = a.get("href", "")
            if "uddg=" in href:
                href = unquote(parse_qs(urlparse(href).query).get("uddg", [""])[0])
            if href.startswith("//"):
                href = "https:" + href
            if not href.startswith("http"):
                continue
            snip = r.select_one(".result__snippet")
            out.append({
                "title": a.get_text(" ", strip=True),
                "url": href,
                "snippet": snip.get_text(" ", strip=True) if snip else "",
            })
            if len(out) >= limit:
                break
    except Exception as exc:
        print(f"[NOOR DDG ERROR] {type(exc).__name__}: {exc}", flush=True)
    return out


def fallback_search_context(query: str) -> tuple:
    """যেকোনো ওয়েবসাইট থেকে সার্চ করে (context, sources) ফেরত দেয়।"""
    results = _ddg_search(query[:200], 8)

    seen = set()
    unique: List[Dict[str, str]] = []
    for r in results:
        if r["url"] not in seen:
            seen.add(r["url"])
            unique.append(r)
    unique = unique[:6]
    if not unique:
        return "", {}

    blocks: List[str] = []
    sources: Dict[str, str] = {}
    for i, r in enumerate(unique):
        sources[r["url"]] = r["title"] or r["url"]
        text = _fetch_page_sync(r["url"], 3000) if i < 4 else ""
        if text:
            blocks.append(text)
        else:
            blocks.append(f"URL: {r['url']}\nTitle: {r['title']}\nSnippet: {r['snippet']}")
    return "\n\n---\n\n".join(blocks), sources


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


def build_system_instruction(mode: str) -> str:
    """mode: 'google' (Gemini সার্চ), 'provided' (আমরা রেজাল্ট দিয়েছি), 'none'"""
    base = (
        f"You are NOOR, a smart, helpful and natural AI assistant. Current Date: {get_today()}.\n"
        "Rules:\n"
        "1. Reply in the same language as the user's latest message "
        "(Bangla for Bangla, English for English).\n"
        "2. Use Conversation History and Saved Memory so follow-up questions keep their context.\n"
        "3. Never repeat or quote the user's question back to them.\n"
        "4. When Webpage Data is provided, read it and base your answer on it.\n"
    )
    if mode == "google":
        base += (
            "5. For any factual or current question (news, prices, laws, services, "
            "documents, offices, people, products, anything that can change), you MUST "
            "use Google Search first and answer ONLY from what the search results say. "
            "Search widely across many websites and compare them. If the question is about "
            "a government matter, also check the official government site.\n"
            "6. Never guess. If you cannot find reliable information, clearly say you could not find it.\n"
            "7. Mention which websites the key facts come from.\n"
        )
    elif mode == "provided":
        base += (
            "5. Search Results from many websites are provided in the prompt. "
            "Answer ONLY from them and compare the sources. For government matters, "
            "trust official government sites most.\n"
            "6. Never guess. If the results do not contain the answer, clearly say you could not find it.\n"
            "7. Mention which websites the key facts come from.\n"
        )
    else:
        base += (
            "5. No search results are available for this reply. For factual questions about "
            "government services, laws, fees, deadlines or news, do not guess. "
            "Say you could not verify it right now and share only what you are sure about.\n"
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
    if not urls and any(h in clean_msg.lower() for h in REFER_HINTS):
        urls = find_url_in_history(history)

    url_texts: List[str] = []
    if urls:
        results = await asyncio.gather(*(read_webpage_clean(u) for u in urls), return_exceptions=True)
        for r in results:
            if isinstance(r, str) and r.strip():
                url_texts.append(r)

    base_prompt = build_prompt(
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
        errors: List[str] = []

        def attempt(client, mdl: str, mode: str, prompt_text: str,
                    extra_sources: Optional[Dict[str, str]] = None, notice: str = "") -> bool:
            got_any = False
            sources: Dict[str, str] = dict(extra_sources or {})
            try:
                config = types.GenerateContentConfig(
                    system_instruction=build_system_instruction(mode),
                    tools=[types.Tool(google_search=types.GoogleSearch())] if mode == "google" else None,
                )
                for chunk in client.models.generate_content_stream(
                    model=mdl, contents=prompt_text, config=config,
                ):
                    for cand in (getattr(chunk, "candidates", None) or []):
                        gm = getattr(cand, "grounding_metadata", None)
                        for gc in (getattr(gm, "grounding_chunks", None) or []):
                            web = getattr(gc, "web", None)
                            if web and getattr(web, "uri", None):
                                sources[web.uri] = getattr(web, "title", None) or web.uri
                    txt = getattr(chunk, "text", None) or ""
                    if txt:
                        if not got_any and notice:
                            put(notice)
                        got_any = True
                        put(txt)
            except Exception as exc:
                err = f"{mdl}/{mode}: {type(exc).__name__}: {str(exc)[:150]}"
                errors.append(err)
                print(f"[NOOR STREAM ERROR] {err}", flush=True)
                if got_any:
                    put("\n\n⚠️ উত্তরটি মাঝপথে থেমে গেছে। আবার চেষ্টা করো।")
                    return True
                return False

            if not got_any:
                err = f"{mdl}/{mode}: empty response"
                errors.append(err)
                print(f"[NOOR STREAM ERROR] {err}", flush=True)
                return False

            if sources:
                lines = [f"{i}. {t} - {u}" for i, (u, t) in enumerate(sources.items(), 1)]
                put("\n\nSources / সোর্স:\n" + "\n".join(lines))
            return True

        try:
            keys = get_api_keys()
            clients = [genai.Client(api_key=k) for k in keys] if keys else [genai.Client()]
            models = [model_name] + [m for m in MODELS_PRIORITY if m != model_name]

            # ধাপ ১: Gemini-র নিজের Google Search
            if use_search:
                for client in clients:
                    for mdl in models:
                        if attempt(client, mdl, "google", base_prompt):
                            return

                # ধাপ ২: নিজের সার্চ করে রেজাল্ট Gemini-কে দেওয়া
                ctx, found_sources = fallback_search_context(clean_msg)
                if ctx:
                    prompt2 = base_prompt + "\n\nSearch Results:\n" + ctx
                    for client in clients:
                        for mdl in models:
                            if attempt(client, mdl, "provided", prompt2, found_sources):
                                return

            # ধাপ ৩: শেষ উপায়, সার্চ ছাড়া (সতর্কতাসহ)
            reason = f" (কারণ: {errors[-1]})" if (NOOR_DEBUG and errors) else ""
            notice = (
                f"⚠️ ইন্টারনেট থেকে তথ্য আনা সম্ভব হয়নি{reason}, তাই এই উত্তর নিশ্চিত তথ্য নয়।\n\n"
                if use_search else ""
            )
            for client in clients:
                for mdl in models:
                    if attempt(client, mdl, "none", base_prompt, notice=notice):
                        return

            put("দুঃখিত, এই মুহূর্তে উত্তর দিতে পারছি না। একটু পরে আবার চেষ্টা করো।")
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
