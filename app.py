# File: app.py
"""
Personalized News Hub - Flagship Edition
Features:
1. Secure Member Login, Registration & Forgot Password via Email OTP (bcrypt + 3-try / 15-min lockout).
2. Upper-Right Profile Dashboard Popover across all authenticated views (no page numbers).
3. Live Market & Tech Ticker Bar (NIFTY 50, SENSEX, GOLD, NVIDIA, USD/INR, APPLE) with SVG sparklines.
4. Circular Topic Ratio Chart showing Higher vs Lower shares directly in the News Hub.
5. Persistent Like Button & Comment Section on every story (Neon PostgreSQL + JSON fallback via st.fragment).
6. Vector Embeddings & Semantic Story Clustering + Executive Briefing Bento Grid.
7. Interactive AI Co-Pilot, In-Place Highlighted Voice Briefing (TTS), & Markdown Exporter.
8. Ultra-Fast Fragment Reruns, Zero Black-Shadow Overlay & Non-Blocking Background Persistence.
"""

import datetime
import hashlib
import html
import json
import math
import re
import threading
from typing import List, Dict, Any, Tuple

import streamlit as st
import streamlit.components.v1 as components

from src.fetcher import (
    fetch_all_feeds,
    fetch_article_study_details,
    build_dynamic_timeframe_feeds,
    ask_article_copilot,
)
from src.filter_engine import (
    CATEGORY_KEYWORDS,
    load_preferences,
    save_preferences,
    deduplicate_articles,
    compute_bento_briefing_metrics,
    filter_and_score_articles,
    filter_by_timeframe,
    filter_by_category_and_query,
)
from src.auth import (
    MAX_LOGIN_ATTEMPTS,
    LOCKOUT_MINUTES,
    register_student_account,
    authenticate_student,
    save_user_profile,
    toggle_bookmark,
    request_password_reset_otp,
    reset_password_with_otp,
)
from src.semantic_engine import semantic_cluster_articles
from src.market_ticker import fetch_live_market_tickers, build_sparkline_svg
from src.database import (
    is_postgres_available,
    is_postgres_available_fast,
    make_article_hash,
    load_engagements_batch,
    toggle_article_like,
    add_article_comment,
    delete_article_comment,
)

CONFIG_PATH = "config/preferences.json"

TOPIC_OPTIONS: Dict[str, List[str]] = {
    "AI & Machine Learning": [
        "AI", "Artificial Intelligence", "Machine Learning", "OpenAI", "LLM", "ChatGPT", "Gemini"
    ],
    "Tech & Software": [
        "Python", "Software", "Tech", "Technology", "Cloud", "Chip", "Data", "Cyber", "Code"
    ],
    "Stock Market": [
        "Stock", "Stocks", "Market", "Markets", "Sensex", "Nifty", "Invest", "Shares", "IPO"
    ],
    "Business & Economy": [
        "Business", "Economy", "Company", "Corporate", "Revenue", "Profit", "Trade", "Finance", "Bank"
    ],
    "Startups & Funding": [
        "Startup", "Startups", "Founder", "Venture", "Funding", "Unicorn", "Seed", "SaaS", "Fintech"
    ],
    "Gold & Commodities": [
        "Gold", "Silver", "Commodity", "Rupee", "Oil", "Crude"
    ],
    "Science & Space": [
        "Space", "ISRO", "NASA", "Science", "Satellite", "Rocket", "Research"
    ],
    "India & Global": [
        "India", "Indian", "Global", "World", "Policy", "Economy"
    ],
}

TOPIC_ICONS: Dict[str, str] = {
    "AI & Machine Learning": "🤖",
    "Tech & Software": "💻",
    "Stock Market": "📈",
    "Business & Economy": "💼",
    "Startups & Funding": "🚀",
    "Gold & Commodities": "🪙",
    "Science & Space": "🔬",
    "India & Global": "🇮🇳",
}

RATIO_PALETTE: List[str] = [
    "#f59e0b",  # Amber
    "#10b981",  # Emerald
    "#38bdf8",  # Sky
    "#a855f7",  # Violet
    "#f43f5e",  # Rose
    "#14b8a6",  # Teal
    "#fb923c",  # Orange
    "#84cc16",  # Lime
]

PAGE_LABELS: Dict[str, str] = {
    "login_modal": "Sign In",
    "onboard_name": "Your Name",
    "onboard_topics": "Choose News Topics",
    "welcome_page": "Welcome Showcase",
    "news_hub": "Personalized News Hub",
    "study_page": "Reader & AI Co-Pilot",
}

st.set_page_config(
    page_title="Personalized News Hub — AI News Aggregator",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Use Streamlit fragment for instant partial reruns without full-page reloads
_ui_fragment = getattr(st, "fragment", lambda fn: fn)


def _rerun_full_app() -> None:
    """Triggers a full-app rerun when switching pages from inside a fragment."""
    try:
        st.rerun(scope="app")
    except TypeError:
        st.rerun()


def _rerun_fragment() -> None:
    """Triggers a fast local fragment rerun without redrawing the entire page."""
    try:
        st.rerun(scope="fragment")
    except TypeError:
        st.rerun()


def _run_bg(fn, *args, **kwargs) -> None:
    """Runs non-blocking database persistence in a background daemon thread."""
    def _worker() -> None:
        try:
            fn(*args, **kwargs)
        except Exception:
            pass

    threading.Thread(target=_worker, daemon=True).start()


@st.cache_resource
def start_db_warmup_thread() -> bool:
    """Warms up the Neon PostgreSQL connection pool in the background on server startup."""
    _run_bg(is_postgres_available)
    return True


def stable_key(prefix: str, value: str) -> str:
    """Deterministic widget key safe across Python restarts."""
    digest = hashlib.sha256((value or "").encode("utf-8")).hexdigest()[:12]
    return f"{prefix}_{digest}"


def render_html(raw_html: str) -> None:
    """Renders multi-line HTML safely without 4-space markdown code blocks."""
    lines = [line.strip() for line in raw_html.splitlines() if line.strip()]
    st.markdown("\n".join(lines), unsafe_allow_html=True)


def get_session_preferences() -> Dict[str, Any]:
    """Caches preferences in session_state to avoid disk reads on every click."""
    if "cached_prefs" not in st.session_state:
        st.session_state["cached_prefs"] = load_preferences(CONFIG_PATH)
    return st.session_state["cached_prefs"]


def persist_session_preferences(new_prefs: Dict[str, Any]) -> None:
    """Updates session_state immediately and saves to disk in the background."""
    st.session_state["cached_prefs"] = new_prefs
    _run_bg(save_preferences, new_prefs, CONFIG_PATH)


def toggle_bookmark_instant(user_id: str, article: Dict[str, Any]) -> None:
    """Updates bookmark state instantly in UI and persists to Neon/JSON in background."""
    user = st.session_state.get("authenticated_user")
    if not user:
        return
    current_bms = list(user.get("bookmarks", []))
    target_link = article.get("link")
    if any(b.get("link") == target_link for b in current_bms):
        updated_bms = [b for b in current_bms if b.get("link") != target_link]
    else:
        updated_bms = [
            {
                "title": article.get("title", "Untitled"),
                "link": target_link,
                "source": article.get("source", "News"),
                "published": article.get("published", "Recent"),
                "summary": article.get("summary", ""),
            }
        ] + current_bms
    user["bookmarks"] = updated_bms
    _run_bg(toggle_bookmark, user_id, article)


# =============================================================================
# MARKDOWN EXPORTER & IN-PLACE HIGHLIGHTED VOICE BRIEFING COMPONENT
# =============================================================================
def build_study_markdown_file(article: Dict[str, Any], study_data: Dict[str, Any]) -> str:
    """Builds a clean, downloadable Markdown (.md) reading sheet for an article."""
    title = article.get("title", "Untitled Story")
    source = article.get("source", "Verified Publisher")
    published = article.get("published", "Recent")
    link = article.get("link", "")
    sentiment = study_data.get("sentiment", "🔵 Core Update")
    read_time = study_data.get("read_time", "1 min read")
    exec_sum = study_data.get("executive_summary", "")
    highlights = study_data.get("important_highlights", [])
    paragraphs = study_data.get("detailed_paragraphs", [])
    key_terms = study_data.get("key_terms", [])

    md_lines = [
        f"# 📖 Reading Notes: {title}",
        "",
        f"- **Publisher:** {source}",
        f"- **Published:** {published}",
        f"- **Sentiment Signal:** {sentiment}",
        f"- **Estimated Read Time:** {read_time}",
        f"- **Original Source Link:** {link}",
        "",
        "---",
        "",
        "## 📌 Executive Summary",
        exec_sum,
        "",
        "## ⚡ Important Highlights & Key Takeaways",
    ]
    for h in highlights:
        md_lines.append(f"- {h}")

    md_lines.extend(["", "## 📚 Detailed Context & Breakdown"])
    for p in paragraphs:
        md_lines.append(f"{p}\n")

    md_lines.extend([
        "## 🏷️ Key Concepts & Entities",
        ", ".join([f"`#{t}`" for t in key_terms]),
        "",
        "## 🧠 Key Questions to Consider",
        f"1. **Core Takeaway:** What is the primary development reported in *\"{title}\"*?",
        f"2. **Sector Impact:** Why does this carry a **{sentiment}** signal for {', '.join(key_terms[:3])}?",
        "3. **Next Steps:** How does this update connect to your tracked technology or market themes?",
        "",
        f"*Generated by Personalized News Hub on {datetime.date.today().isoformat()}*",
    ])
    return "\n".join(md_lines)


def build_bookmarks_digest_markdown(bookmarks: List[Dict[str, Any]]) -> str:
    """Builds a combined Markdown digest for all saved bookmarks."""
    lines = [
        "# 🔖 Saved Bookmarks Digest",
        f"*Exported on {datetime.date.today().isoformat()} • Total Saved Stories: {len(bookmarks)}*",
        "",
        "---",
        "",
    ]
    for idx, bm in enumerate(bookmarks, 1):
        lines.extend([
            f"## {idx}. {bm.get('title', 'Untitled')}",
            f"- **Source:** {bm.get('source', 'Unknown')} | **Published:** {bm.get('published', 'Recent')}",
            f"- **Summary:** {bm.get('summary', '')}",
            f"- **Link:** {bm.get('link', '')}",
            "",
        ])
    return "\n".join(lines)


def _normalize_tts_text(text: str) -> str:
    """Normalizes whitespace so DOM word spans and SpeechSynthesis charIndex align 1:1."""
    return re.sub(r"\s+", " ", (text or "").strip())


def wrap_text_for_tts(text: str, seg_id: str) -> str:
    """Wraps each word in a span with exact character offsets for live audio highlighting."""
    clean = _normalize_tts_text(text)
    if not clean:
        return ""
    parts: List[str] = []
    for m in re.finditer(r"(\S+|\s+)", clean):
        tok = m.group(0)
        if tok.isspace():
            parts.append(" ")
        else:
            parts.append(
                f'<span class="tts-word" data-seg="{seg_id}" '
                f'data-start="{m.start()}" data-end="{m.end()}">'
                f"{html.escape(tok)}</span>"
            )
    return "".join(parts)


def render_voice_briefing_player(title: str, exec_summary: str, highlights: List[str]) -> None:
    """Compact Voice Reader bar that highlights the actual Headline, Summary & Highlights below."""
    segments: List[Dict[str, str]] = []
    clean_title = _normalize_tts_text(title)
    if clean_title:
        segments.append({"id": "tts-seg-0", "label": "Headline", "text": clean_title})

    clean_summary = _normalize_tts_text(exec_summary)
    if clean_summary:
        segments.append({"id": "tts-seg-1", "label": "Executive Summary", "text": clean_summary})

    for idx, h in enumerate(highlights or []):
        clean_h = _normalize_tts_text(h)
        if clean_h:
            segments.append({
                "id": f"tts-seg-{idx + 2}",
                "label": f"Highlight {idx + 1}",
                "text": clean_h,
            })

    safe_segments_json = json.dumps(segments).replace("</", "<\\/")

    tts_html = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <meta charset="utf-8">
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');
        * {{ box-sizing: border-box; margin: 0; padding: 0; font-family: 'Plus Jakarta Sans', sans-serif; }}
        body {{ background: transparent; color: #f5f5f4; }}
        .tts-bar {{
            display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 10px;
            background: linear-gradient(135deg, rgba(28, 25, 23, 0.96) 0%, rgba(20, 18, 16, 0.98) 100%);
            border: 1px solid rgba(245, 158, 11, 0.45); border-radius: 16px; padding: 12px 18px;
            box-shadow: 0 10px 25px rgba(0, 0, 0, 0.5);
        }}
        .tts-left {{ display: flex; align-items: center; gap: 10px; }}
        .tts-badge {{
            background: rgba(245, 158, 11, 0.2); color: #fbbf24; border: 1px solid rgba(245, 158, 11, 0.5);
            padding: 5px 12px; border-radius: 999px; font-size: 12px; font-weight: 800;
        }}
        .tts-status {{ font-size: 12.5px; color: #d6d3d1; font-weight: 600; }}
        .tts-controls {{ display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }}
        .tts-btn {{
            background: #292524; color: #f5f5f4; border: 1px solid #57534e; border-radius: 999px;
            padding: 7px 14px; font-size: 12px; font-weight: 700; cursor: pointer; transition: all 0.18s ease;
        }}
        .tts-btn:hover {{ border-color: #f59e0b; background: #44403c; }}
        .tts-btn-primary {{
            background: linear-gradient(135deg, #f59e0b 0%, #ea580c 100%); color: #0c0a09;
            border: 1px solid #fbbf24; font-weight: 800;
        }}
        .tts-select {{
            background: #141210; color: #fbbf24; border: 1px solid rgba(245, 158, 11, 0.45);
            border-radius: 999px; padding: 6px 12px; font-size: 12px; font-weight: 700; cursor: pointer;
        }}
    </style>
    </head>
    <body>
    <div class="tts-bar">
        <div class="tts-left">
            <span class="tts-badge">🔊 VOICE BRIEFING</span>
            <span class="tts-status" id="ttsStatus">Ready to read summary &amp; highlights aloud</span>
        </div>
        <div class="tts-controls">
            <button class="tts-btn tts-btn-primary" onclick="playBriefing()">▶️ Play Audio</button>
            <button class="tts-btn" onclick="pauseBriefing()">⏸️ Pause</button>
            <button class="tts-btn" onclick="resumeBriefing()">▶️ Resume</button>
            <button class="tts-btn" onclick="stopBriefing()">⏹️ Stop</button>
            <select class="tts-select" id="ttsRate" onchange="changeSpeed()">
                <option value="1.0">Speed: 1.0x</option>
                <option value="1.15">Speed: 1.15x</option>
                <option value="1.3">Speed: 1.3x</option>
                <option value="0.9">Speed: 0.9x</option>
            </select>
        </div>
    </div>
    <script>
        const segments = {safe_segments_json};
        const statusEl = document.getElementById('ttsStatus');
        const rateEl = document.getElementById('ttsRate');

        let playbackToken = 0;
        let currentSegIdx = 0;
        let isPlaying = false;
        let isPaused = false;
        let fallbackTimer = null;
        let boundarySupported = false;

        if ('speechSynthesis' in window) {{
            window.speechSynthesis.getVoices();
            window.speechSynthesis.onvoiceschanged = () => window.speechSynthesis.getVoices();
        }}

        function getParentDoc() {{
            try {{
                return window.parent && window.parent.document ? window.parent.document : null;
            }} catch (e) {{
                return null;
            }}
        }}

        function pickLocalEnglishVoice() {{
            const voices = window.speechSynthesis.getVoices() || [];
            return (
                voices.find((v) => v.localService && /^en[-_]/i.test(v.lang)) ||
                voices.find((v) => /^en[-_]/i.test(v.lang)) ||
                null
            );
        }}

        function clearFallbackTimer() {{
            if (fallbackTimer) {{
                clearInterval(fallbackTimer);
                fallbackTimer = null;
            }}
        }}

        function clearAllHighlights() {{
            clearFallbackTimer();
            const pDoc = getParentDoc();
            if (!pDoc) return;
            segments.forEach((seg) => {{
                const el = pDoc.getElementById(seg.id);
                if (!el) return;
                el.classList.remove('tts-seg-active');
                el.querySelectorAll('.tts-word').forEach((w) => {{
                    w.classList.remove('tts-word-active', 'tts-word-read');
                }});
            }});
        }}

        function activateSegment(segIdx) {{
            clearFallbackTimer();
            const pDoc = getParentDoc();
            if (!pDoc) return;
            segments.forEach((seg, i) => {{
                const el = pDoc.getElementById(seg.id);
                if (!el) return;
                el.classList.toggle('tts-seg-active', i === segIdx);
                el.querySelectorAll('.tts-word').forEach((w) => {{
                    w.classList.remove('tts-word-active', 'tts-word-read');
                }});
                if (i === segIdx) {{
                    el.scrollIntoView({{ behavior: 'smooth', block: 'center' }});
                }}
            }});
        }}

        function highlightWord(segIdx, charIndex) {{
            const pDoc = getParentDoc();
            if (!pDoc) return;
            const segEl = pDoc.getElementById(segments[segIdx].id);
            if (!segEl) return;

            const words = segEl.querySelectorAll('.tts-word');
            let matchedEl = null;

            words.forEach((w) => {{
                const start = parseInt(w.dataset.start, 10);
                const end = parseInt(w.dataset.end, 10);
                w.classList.remove('tts-word-active');
                if (charIndex >= start && charIndex < end) {{
                    w.classList.add('tts-word-active');
                    w.classList.remove('tts-word-read');
                    matchedEl = w;
                }} else if (end <= charIndex) {{
                    w.classList.add('tts-word-read');
                }} else {{
                    w.classList.remove('tts-word-read');
                }}
            }});

            if (!matchedEl) {{
                for (let i = 0; i < words.length; i++) {{
                    const start = parseInt(words[i].dataset.start, 10);
                    if (start >= charIndex) {{
                        words[i].classList.add('tts-word-active');
                        break;
                    }}
                }}
            }}
        }}

        function startFallbackWordStepper(segIdx, rate, token) {{
            clearFallbackTimer();
            const pDoc = getParentDoc();
            if (!pDoc) return;
            const segEl = pDoc.getElementById(segments[segIdx].id);
            if (!segEl) return;
            const words = Array.from(segEl.querySelectorAll('.tts-word'));
            if (!words.length) return;

            let idx = 0;
            const msPerWord = Math.max(150, Math.round(360 / (rate || 1.0)));
            highlightWord(segIdx, parseInt(words[0].dataset.start, 10));

            fallbackTimer = setInterval(() => {{
                if (token !== playbackToken || boundarySupported) {{
                    clearFallbackTimer();
                    return;
                }}
                if (isPaused) return;
                idx += 1;
                if (idx >= words.length) {{
                    clearFallbackTimer();
                    return;
                }}
                highlightWord(segIdx, parseInt(words[idx].dataset.start, 10));
            }}, msPerWord);
        }}

        function speakSegment(segIdx, token) {{
            if (token !== playbackToken) return;
            if (segIdx >= segments.length) {{
                isPlaying = false;
                isPaused = false;
                clearAllHighlights();
                statusEl.innerText = '✅ Audio Briefing Finished';
                return;
            }}

            currentSegIdx = segIdx;
            boundarySupported = false;
            activateSegment(segIdx);

            const rate = parseFloat(rateEl.value || '1.0');
            const utter = new SpeechSynthesisUtterance(segments[segIdx].text);
            const preferredVoice = pickLocalEnglishVoice();
            if (preferredVoice) utter.voice = preferredVoice;
            utter.rate = rate;
            utter.pitch = 1.0;

            utter.onstart = () => {{
                if (token !== playbackToken) return;
                statusEl.innerText = '🟢 Reading ' + segments[segIdx].label + '...';
                highlightWord(segIdx, 0);
                setTimeout(() => {{
                    if (token === playbackToken && !boundarySupported && isPlaying) {{
                        startFallbackWordStepper(segIdx, rate, token);
                    }}
                }}, 450);
            }};

            utter.onboundary = (event) => {{
                if (token !== playbackToken) return;
                if (typeof event.charIndex === 'number') {{
                    boundarySupported = true;
                    clearFallbackTimer();
                    highlightWord(segIdx, event.charIndex);
                }}
            }};

            utter.onend = () => {{
                if (token !== playbackToken) return;
                clearFallbackTimer();
                speakSegment(segIdx + 1, token);
            }};

            utter.onerror = (event) => {{
                if (token !== playbackToken) return;
                if (event && (event.error === 'interrupted' || event.error === 'canceled')) return;
                isPlaying = false;
                isPaused = false;
                clearAllHighlights();
                statusEl.innerText = '⏹️ Audio Stopped';
            }};

            window.speechSynthesis.speak(utter);
        }}

        function playFromSegment(startIdx) {{
            if (!('speechSynthesis' in window)) {{
                statusEl.innerText = '⚠️ Speech synthesis not supported in this browser.';
                return;
            }}
            if (!segments.length) return;
            playbackToken += 1;
            const myToken = playbackToken;
            isPlaying = true;
            isPaused = false;
            window.speechSynthesis.cancel();
            setTimeout(() => speakSegment(startIdx, myToken), 60);
        }}

        function playBriefing() {{ playFromSegment(0); }}

        function pauseBriefing() {{
            if ('speechSynthesis' in window && window.speechSynthesis.speaking) {{
                isPaused = true;
                window.speechSynthesis.pause();
                statusEl.innerText = '⏸️ Audio Paused';
            }}
        }}

        function resumeBriefing() {{
            if ('speechSynthesis' in window && window.speechSynthesis.paused) {{
                isPaused = false;
                window.speechSynthesis.resume();
                statusEl.innerText = '🟢 Resumed Reading...';
            }}
        }}

        function stopBriefing() {{
            playbackToken += 1;
            isPlaying = false;
            isPaused = false;
            currentSegIdx = 0;
            if ('speechSynthesis' in window) {{
                window.speechSynthesis.cancel();
            }}
            clearAllHighlights();
            statusEl.innerText = '⏹️ Audio Stopped';
        }}

        function changeSpeed() {{
            if (isPlaying && 'speechSynthesis' in window) {{
                playFromSegment(currentSegIdx);
            }}
        }}
    </script>
    </body>
    </html>
    """
    components.html(tts_html, height=74, scrolling=False)


# =============================================================================
# PAGE HISTORY, UPPER-RIGHT PROFILE DASHBOARD & TOP BAR (NO PAGE NUMBERS)
# =============================================================================
def init_navigation_state() -> None:
    if "nav_history" not in st.session_state:
        st.session_state["nav_history"] = ["login_modal"]
    if "nav_index" not in st.session_state:
        st.session_state["nav_index"] = 0


def get_current_page() -> str:
    init_navigation_state()
    history = st.session_state["nav_history"]
    idx = max(0, min(st.session_state["nav_index"], len(history) - 1))
    st.session_state["nav_index"] = idx
    return history[idx]


def navigate_to(page_id: str) -> None:
    init_navigation_state()
    history = st.session_state["nav_history"]
    idx = st.session_state["nav_index"]
    if history[idx] == page_id:
        return
    new_history = history[: idx + 1] + [page_id]
    st.session_state["nav_history"] = new_history
    st.session_state["nav_index"] = len(new_history) - 1
    try:
        st.query_params["view"] = page_id
    except Exception:
        pass


def go_back_callback() -> None:
    init_navigation_state()
    if st.session_state["nav_index"] > 0:
        st.session_state["nav_index"] -= 1
        target = st.session_state["nav_history"][st.session_state["nav_index"]]
        try:
            st.query_params["view"] = target
        except Exception:
            pass


def go_forward_callback() -> None:
    init_navigation_state()
    history = st.session_state["nav_history"]
    if st.session_state["nav_index"] < len(history) - 1:
        st.session_state["nav_index"] += 1
        target = history[st.session_state["nav_index"]]
        try:
            st.query_params["view"] = target
        except Exception:
            pass


def render_upper_right_profile_dashboard(user_profile: Dict[str, Any]) -> None:
    """Renders the interactive Profile Dashboard in the upper-right area."""
    prefs = get_session_preferences()
    chosen_topics = prefs.get("selected_topics", st.session_state.get("selected_topics", []))
    chosen_summary = ", ".join(chosen_topics) if chosen_topics else "All Topics"
    bookmarks = user_profile.get("bookmarks", [])
    full_name = user_profile.get("full_name", "Reader")
    initials = user_profile.get("initials", "RD")
    email_id = user_profile.get("identifier", "")
    short_name = full_name.split()[0][:14] if full_name else "Profile"
    db_badge = "🐘 PostgreSQL + pgvector" if is_postgres_available_fast() else "📁 Local JSON Fallback"

    with st.popover(f"👤 {short_name} • Dashboard", use_container_width=True):
        render_html(
            f"""
            <div style="display:flex; align-items:center; gap:12px; padding-bottom:12px; border-bottom:1px solid rgba(245,158,11,0.25); margin-bottom:10px;">
                <div style="width:46px; height:46px; border-radius:50%; background:linear-gradient(135deg, #f59e0b 0%, #ea580c 100%); color:#0c0a09; display:flex; align-items:center; justify-content:center; font-weight:800; font-size:17px; flex-shrink:0;">
                    {html.escape(initials)}
                </div>
                <div style="overflow:hidden;">
                    <div style="font-weight:800; font-size:15px; color:#ffffff;">{html.escape(full_name)}</div>
                    <div style="font-size:11.5px; color:#a8a29e; word-break:break-all;">{html.escape(email_id)}</div>
                    <div style="font-size:11px; color:#fbbf24; font-weight:700; margin-top:2px;">{db_badge}</div>
                </div>
            </div>
            <div style="font-size:12px; color:#d6d3d1; margin-bottom:10px;">
                <b>Selected Topics:</b><br/>
                <span style="color:#fbbf24;">{html.escape(chosen_summary)}</span>
            </div>
            """
        )

        p_nav1, p_nav2 = st.columns(2, gap="small")
        with p_nav1:
            if st.button("📰 News Hub", key="prof_go_hub", type="secondary", use_container_width=True):
                navigate_to("news_hub")
                _rerun_full_app()
        with p_nav2:
            if st.button("✨ Edit Topics", key="prof_go_topics", type="secondary", use_container_width=True):
                sync_topic_fill_box()
                navigate_to("onboard_topics")
                _rerun_full_app()

        with st.expander(f"🔖 Saved Bookmarks ({len(bookmarks)})", expanded=False):
            if not bookmarks:
                st.caption("Click '🔖 Bookmark' on any story to save it here.")
            else:
                digest_md = build_bookmarks_digest_markdown(bookmarks)
                st.download_button(
                    label="📥 Export All Bookmarks (.md)",
                    data=digest_md,
                    file_name="saved_bookmarks_digest.md",
                    mime="text/markdown",
                    use_container_width=True,
                    key="prof_dl_all_bms_btn",
                )
                for bm_idx, bm in enumerate(bookmarks):
                    if st.button(
                        f"📖 {bm['title'][:36]}...",
                        key=f"prof_open_bm_{bm_idx}",
                        use_container_width=True,
                    ):
                        st.session_state["study_article"] = bm
                        navigate_to("study_page")
                        _rerun_full_app()

        with st.expander("🤖 Gemini AI Key", expanded=False):
            st.caption("Optional key for Gemini Neural Embeddings + LLM Q&A:")
            api_in = st.text_input(
                "Gemini API Key",
                value=st.session_state.get("gemini_api_key", ""),
                type="password",
                placeholder="AIzaSy...",
                key="prof_gemini_key_input",
            )
            st.session_state["gemini_api_key"] = api_in.strip()

        with st.expander("➕ Add Custom RSS Feed", expanded=False):
            with st.form("prof_add_rss_form", clear_on_submit=True):
                new_name = st.text_input("Feed Name", placeholder="Moneycontrol")
                new_url = st.text_input("RSS URL", placeholder="https://...")
                add_rss_btn = st.form_submit_button("➕ Register Feed", use_container_width=True)
            if add_rss_btn and new_name and new_url.startswith(("http://", "https://")):
                feeds_list = list(st.session_state.get("feeds", prefs.get("feeds", [])))
                feeds_list.append({"name": new_name.strip(), "url": new_url.strip()})
                st.session_state["feeds"] = feeds_list
                persist_session_preferences(
                    {
                        "keywords": prefs.get("keywords", []),
                        "selected_topics": chosen_topics,
                        "feeds": feeds_list,
                        "articles_per_feed": int(prefs.get("articles_per_feed", 22)),
                    }
                )
                st.cache_data.clear()
                st.success(f"Added {new_name.strip()}!")
                _rerun_full_app()

        b1, b2 = st.columns(2, gap="small")
        with b1:
            if st.button("🔄 Refresh News", key="prof_refresh_btn", use_container_width=True):
                st.cache_data.clear()
                st.session_state.pop("engagements_cache", None)
                _rerun_full_app()
        with b2:
            if st.button("🚪 Logout", key="prof_logout_btn", type="primary", use_container_width=True):
                st.session_state.pop("authenticated_user", None)
                st.session_state.pop("engagements_cache", None)
                st.session_state["onboarding_complete"] = False
                st.session_state["saved_user_name"] = ""
                st.session_state["study_article"] = None
                st.session_state["nav_history"] = ["login_modal"]
                st.session_state["nav_index"] = 0
                _rerun_full_app()


def render_top_navigation_bar() -> None:
    """Persistent top bar with Back/Forward, breadcrumb (zero page numbers), and Upper-Right Profile Dashboard."""
    init_navigation_state()
    history = st.session_state["nav_history"]
    idx = st.session_state["nav_index"]
    current_page = history[idx]
    user_profile = st.session_state.get("authenticated_user")

    if current_page == "login_modal" and len(history) == 1:
        st.session_state["_last_rendered_page"] = current_page
        return

    can_go_back = idx > 0
    can_go_forward = idx < len(history) - 1

    prev_label = PAGE_LABELS.get(history[idx - 1], "Previous") if can_go_back else ""
    cur_label = PAGE_LABELS.get(current_page, "Home")

    if user_profile:
        nav_c1, nav_c2, nav_c3, nav_c4 = st.columns([0.9, 0.85, 3.1, 1.35], gap="small")
    else:
        nav_c1, nav_c2, nav_c3 = st.columns([0.9, 0.85, 4.45], gap="small")
        nav_c4 = None

    with nav_c1:
        st.button(
            "◀ Back" + (f" ({prev_label[:12]})" if prev_label else ""),
            key="global_btn_back",
            type="secondary",
            disabled=not can_go_back,
            use_container_width=True,
            on_click=go_back_callback,
        )
    with nav_c2:
        st.button(
            "Forward ▶",
            key="global_btn_forward",
            type="secondary",
            disabled=not can_go_forward,
            use_container_width=True,
            on_click=go_forward_callback,
        )
    with nav_c3:
        render_html(
            f"""
            <div style="display:flex; align-items:center; justify-content:space-between;
                        background:rgba(28, 25, 23, 0.85); border:1px solid rgba(245, 158, 11, 0.25);
                        border-radius:999px; padding:7px 18px; min-height:46px;">
                <div style="font-size:13.5px; color:#d6d3d1; font-weight:600;">
                    📰 <b style="color:#ffffff;">Personalized News Hub</b>
                    &nbsp;›&nbsp; <span style="color:#fbbf24; font-weight:700;">{html.escape(cur_label)}</span>
                </div>
            </div>
            """
        )
    if nav_c4 is not None and user_profile:
        with nav_c4:
            render_upper_right_profile_dashboard(user_profile)

    render_html("<div style='height: 6px;'></div>")

    prev_rendered = st.session_state.get("_last_rendered_page")
    if prev_rendered == "study_page" and current_page != "study_page":
        components.html(
            "<script>if('speechSynthesis' in window){window.speechSynthesis.cancel();}</script>",
            height=0,
        )
    st.session_state["_last_rendered_page"] = current_page


# =============================================================================
# TOPIC & SEARCH CALLBACK HELPERS
# =============================================================================
def sync_topic_fill_box() -> None:
    picked = st.session_state.get("selected_topics", [])
    st.session_state["topics_fill_box"] = ", ".join(picked)


def toggle_topic_callback(topic_name: str) -> None:
    picked = list(st.session_state.get("selected_topics", []))
    if topic_name in picked:
        picked.remove(topic_name)
    else:
        picked.append(topic_name)
    st.session_state["selected_topics"] = picked
    st.session_state["topics_fill_box"] = ", ".join(picked)


def select_all_topics_callback() -> None:
    all_t = list(TOPIC_OPTIONS.keys())
    st.session_state["selected_topics"] = all_t
    st.session_state["topics_fill_box"] = ", ".join(all_t)


def clear_all_topics_callback() -> None:
    st.session_state["selected_topics"] = []
    st.session_state["topics_fill_box"] = ""


def clear_search_callback() -> None:
    st.session_state["search_box_val"] = ""
    st.session_state["hub_search_input_widget"] = ""


def switch_topic_view_callback(target_view: str) -> None:
    st.session_state["active_topic_view"] = target_view
    st.session_state["search_box_val"] = ""
    st.session_state["hub_search_input_widget"] = ""


def parse_all_chosen_topics(selected_tiles: List[str], fill_box_text: str) -> List[str]:
    combined: List[str] = []
    if fill_box_text and fill_box_text.strip():
        for raw_item in fill_box_text.split(","):
            clean_item = raw_item.strip()
            if clean_item and clean_item not in combined:
                combined.append(clean_item)
    else:
        for t in selected_tiles:
            if t not in combined:
                combined.append(t)
    return combined


def build_keywords_from_topics(chosen_topics: List[str]) -> List[str]:
    final_kws: List[str] = []
    for t_name in chosen_topics:
        if t_name not in final_kws:
            final_kws.append(t_name)
        for kw in TOPIC_OPTIONS.get(t_name, []):
            if kw not in final_kws:
                final_kws.append(kw)
        for cat_kw in CATEGORY_KEYWORDS.get(t_name, []):
            if cat_kw not in final_kws:
                final_kws.append(cat_kw)
    return final_kws


# =============================================================================
# UNIFIED DARK OBSIDIAN & AMBER THEME + ZERO BLACK-SHADOW OVERLAY
# =============================================================================
def inject_unified_theme_css() -> None:
    render_html(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

        header[data-testid="stHeader"],
        div[data-testid="stToolbar"],
        #MainMenu,
        footer {
            display: none !important;
            visibility: hidden !important;
            height: 0px !important;
        }

        /* Permanently eliminate Streamlit's dark/dim stale overlay on clicks */
        [data-stale="true"],
        .stApp [data-stale="true"],
        div[data-testid="stVerticalBlock"],
        div[data-testid="element-container"] {
            opacity: 1 !important;
            transition: none !important;
        }
        div[data-testid="stStatusWidget"] {
            opacity: 0.85 !important;
        }

        @keyframes floatBob {
            0%, 100% { transform: translateY(0px); }
            50% { transform: translateY(-6px); }
        }
        @keyframes pulseGold {
            0%, 100% { box-shadow: 0 0 0 0 rgba(245, 158, 11, 0.7); }
            50% { box-shadow: 0 0 0 10px rgba(245, 158, 11, 0); }
        }

        .anim-icon { display: inline-block; animation: floatBob 3.2s ease-in-out infinite; }
        .live-pulse-dot {
            display: inline-block; width: 9px; height: 9px; border-radius: 50%;
            background-color: #f59e0b; margin-right: 6px; animation: pulseGold 2s infinite;
        }

        .stApp {
            background: radial-gradient(circle at 50% 0%, #1c1917 0%, #0c0a09 55%, #050505 100%) !important;
            font-family: 'Plus Jakarta Sans', sans-serif !important;
            color: #f5f5f4 !important;
        }
        .block-container {
            padding-top: 0.7rem !important;
            padding-bottom: 3rem !important;
            max-width: 1320px !important;
        }
        .serif-display { font-family: 'Instrument Serif', Georgia, serif !important; }

        .bento-card {
            background: linear-gradient(145deg, rgba(28, 25, 23, 0.96) 0%, rgba(15, 13, 12, 0.98) 100%);
            border: 1px solid rgba(245, 158, 11, 0.28);
            border-radius: 20px;
            padding: 16px 20px;
            min-height: 156px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            box-shadow: 0 16px 36px rgba(0, 0, 0, 0.55);
            transition: transform 0.18s ease, border-color 0.18s ease;
        }
        .bento-card:hover {
            transform: translateY(-2px);
            border-color: rgba(245, 158, 11, 0.65);
        }

        /* Circular Topic Ratio Card */
        .ratio-panel {
            background: linear-gradient(145deg, rgba(28, 25, 23, 0.96) 0%, rgba(14, 12, 11, 0.98) 100%);
            border: 1px solid rgba(245, 158, 11, 0.32);
            border-radius: 20px;
            padding: 18px 22px;
            margin-bottom: 14px;
            box-shadow: 0 16px 36px rgba(0, 0, 0, 0.55);
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 24px;
        }
        .ratio-badge-high {
            display: inline-flex; align-items: center; gap: 5px;
            background: rgba(16, 185, 129, 0.16); color: #6ee7b7;
            border: 1px solid rgba(16, 185, 129, 0.42);
            padding: 4px 11px; border-radius: 999px; font-size: 12px; font-weight: 800;
        }
        .ratio-badge-low {
            display: inline-flex; align-items: center; gap: 5px;
            background: rgba(244, 63, 94, 0.15); color: #fda4af;
            border: 1px solid rgba(244, 63, 94, 0.42);
            padding: 4px 11px; border-radius: 999px; font-size: 12px; font-weight: 800;
        }
        .ratio-badge-sel {
            display: inline-flex; align-items: center; gap: 5px;
            background: rgba(245, 158, 11, 0.18); color: #fde68a;
            border: 1px solid rgba(245, 158, 11, 0.48);
            padding: 4px 11px; border-radius: 999px; font-size: 12px; font-weight: 800;
        }

        /* Comment Bubble */
        .comment-item {
            background: rgba(255, 255, 255, 0.03);
            border: 1px solid rgba(245, 158, 11, 0.18);
            border-left: 3px solid #f59e0b;
            border-radius: 12px;
            padding: 10px 14px;
            margin-bottom: 8px;
        }

        /* Dark Inputs + Password Eye Button + Browser Autofill Override */
        div[data-baseweb="input"],
        div[data-baseweb="input"] > div,
        div[data-baseweb="base-input"],
        div[data-baseweb="select"] > div,
        textarea {
            background-color: #141210 !important;
            color: #ffffff !important;
            border-radius: 16px !important;
        }
        div[data-baseweb="input"] > div,
        div[data-baseweb="select"] > div,
        textarea {
            border: 1.5px solid #57534e !important;
            min-height: 48px !important;
            box-shadow: 0 6px 20px rgba(0, 0, 0, 0.45) !important;
        }
        div[data-baseweb="input"] > div:focus-within {
            border-color: #f59e0b !important;
            box-shadow: 0 0 0 3px rgba(245, 158, 11, 0.25) !important;
        }
        div[data-baseweb="input"] button,
        div[data-baseweb="base-input"] button {
            background-color: #141210 !important;
            color: #fbbf24 !important;
            border: none !important;
            min-height: auto !important;
            padding: 0 10px !important;
        }
        div[data-baseweb="input"] button svg {
            fill: #fbbf24 !important;
        }
        input,
        input[type="text"],
        input[type="password"],
        input[type="email"],
        textarea {
            background-color: #141210 !important;
            color: #ffffff !important;
            -webkit-text-fill-color: #ffffff !important;
            caret-color: #fbbf24 !important;
            font-weight: 600 !important;
            font-size: 15.5px !important;
        }
        input:-webkit-autofill,
        input:-webkit-autofill:hover,
        input:-webkit-autofill:focus,
        input:-webkit-autofill:active {
            -webkit-box-shadow: 0 0 0 1000px #141210 inset !important;
            box-shadow: 0 0 0 1000px #141210 inset !important;
            -webkit-text-fill-color: #ffffff !important;
            caret-color: #fbbf24 !important;
            transition: background-color 9999s ease-in-out 0s !important;
        }
        input::placeholder, textarea::placeholder {
            color: #a8a29e !important;
            -webkit-text-fill-color: #a8a29e !important;
        }
        label p { color: #fde68a !important; font-weight: 700 !important; font-size: 14px !important; }

        div[data-testid="stForm"] {
            border: none !important;
            padding: 0 !important;
            background: transparent !important;
        }
        div[data-testid="stExpander"] {
            background-color: #141210 !important;
            border-radius: 14px !important;
            border: 1px solid #292524 !important;
        }
        div[data-testid="stExpander"] summary p {
            color: #fbbf24 !important;
            font-weight: 700 !important;
        }
        div[data-testid="stPopoverBody"] {
            background: #141210 !important;
            border: 1.5px solid rgba(245, 158, 11, 0.45) !important;
            border-radius: 18px !important;
            box-shadow: 0 24px 55px rgba(0, 0, 0, 0.85) !important;
            min-width: 320px !important;
        }
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background: linear-gradient(145deg, rgba(28, 25, 23, 0.95) 0%, rgba(15, 13, 12, 0.98) 100%) !important;
            border-radius: 22px !important;
            border: 1px solid rgba(245, 158, 11, 0.24) !important;
            box-shadow: 0 20px 45px rgba(0, 0, 0, 0.65) !important;
            padding: 20px !important;
            margin-bottom: 14px !important;
            transition: border-color 0.18s ease !important;
        }
        div[data-testid="stVerticalBlockBorderWrapper"]:hover {
            border-color: rgba(245, 158, 11, 0.55) !important;
        }

        button[kind="secondary"],
        button[kind="secondaryFormSubmit"],
        button[data-testid="stBaseButton-secondary"],
        button[data-testid="stBaseButton-secondaryFormSubmit"],
        div[data-testid="stPopover"] > button,
        div[data-testid="stDownloadButton"] button {
            background: #1c1917 !important;
            color: #fbbf24 !important;
            border-radius: 999px !important;
            font-weight: 700 !important;
            border: 1.5px solid rgba(245, 158, 11, 0.45) !important;
            padding: 10px 18px !important;
            min-height: 46px !important;
            transition: background 0.14s ease, border-color 0.14s ease !important;
        }
        button[kind="secondary"]:hover:not(:disabled),
        button[kind="secondaryFormSubmit"]:hover:not(:disabled),
        div[data-testid="stPopover"] > button:hover,
        div[data-testid="stDownloadButton"] button:hover {
            background: #292524 !important;
            border-color: #f59e0b !important;
            color: #ffffff !important;
        }
        button[kind="secondary"]:disabled,
        button[kind="primary"]:disabled,
        button[kind="primaryFormSubmit"]:disabled {
            opacity: 0.42 !important;
            border-color: #292524 !important;
            box-shadow: none !important;
        }

        button[kind="primary"],
        button[kind="primaryFormSubmit"],
        button[data-testid="stBaseButton-primary"],
        button[data-testid="stBaseButton-primaryFormSubmit"] {
            background: linear-gradient(135deg, #f59e0b 0%, #ea580c 100%) !important;
            color: #0c0a09 !important;
            border-radius: 999px !important;
            font-weight: 800 !important;
            border: 1.5px solid #fbbf24 !important;
            padding: 10px 18px !important;
            min-height: 46px !important;
            box-shadow: 0 8px 24px rgba(245, 158, 11, 0.38) !important;
            transition: box-shadow 0.14s ease !important;
        }
        button[kind="primary"] p,
        button[kind="primaryFormSubmit"] p,
        button[data-testid="stBaseButton-primary"] p,
        button[data-testid="stBaseButton-primaryFormSubmit"] p {
            color: #0c0a09 !important;
            font-weight: 800 !important;
        }
        button[kind="primary"]:hover:not(:disabled),
        button[kind="primaryFormSubmit"]:hover:not(:disabled) {
            box-shadow: 0 12px 28px rgba(245, 158, 11, 0.55) !important;
        }

        .portal-login-shell { max-width: 440px; margin: 0 auto; }
        .attempt-pill {
            display: flex; align-items: center; justify-content: space-between;
            padding: 10px 14px; border-radius: 14px; font-size: 13px; font-weight: 700;
            margin: 10px 0 12px 0; gap: 8px; flex-wrap: wrap;
        }
        .attempt-safe {
            background: rgba(16, 185, 129, 0.12);
            border: 1px solid rgba(16, 185, 129, 0.35);
            color: #6ee7b7;
        }
        button[data-baseweb="tab"] { flex: 1 1 33% !important; justify-content: center !important; }
        button[data-baseweb="tab"] p { color: #a8a29e !important; font-weight: 700 !important; font-size: 13.5px !important; }
        button[data-baseweb="tab"][aria-selected="true"] p { color: #fbbf24 !important; }

        /* In-Place Voice Briefing Highlighting on Headline, Summary & Highlights */
        .tts-word {
            border-radius: 5px;
            transition: background 0.08s ease, color 0.08s ease;
        }
        .tts-word-read { color: #fde68a !important; }
        .tts-word-active {
            background: linear-gradient(135deg, #fbbf24 0%, #f59e0b 100%) !important;
            color: #0c0a09 !important;
            font-weight: 800 !important;
            padding: 0 5px !important;
            box-shadow: 0 0 12px rgba(245, 158, 11, 0.72) !important;
        }
        .tts-seg-active {
            border-radius: 10px;
            background: rgba(245, 158, 11, 0.11) !important;
            transition: background 0.2s ease;
        }

        @media (max-width: 768px) {
            .block-container { padding-left: 0.75rem !important; padding-right: 0.75rem !important; padding-top: 0.45rem !important; }
            div[data-testid="stVerticalBlockBorderWrapper"] { padding: 16px 14px !important; border-radius: 18px !important; }
            input, textarea { font-size: 16px !important; }
            div[data-baseweb="input"] > div { min-height: 50px !important; }
            button[kind="primary"], button[kind="secondary"], button[kind="primaryFormSubmit"] { min-height: 48px !important; font-size: 15px !important; }
            .portal-title { font-size: 32px !important; }
            div[data-testid="stHorizontalBlock"] > div[data-testid="column"]:empty { display: none !important; }
        }
        </style>
        """
    )


# =============================================================================
# HIGH-SPEED CACHING LAYER (INSTANT TOPIC / TIMEFRAME SWITCHING)
# =============================================================================
@st.cache_data(ttl=600, show_spinner=False)
def get_master_articles_cached(
    feeds_key: Tuple[Tuple[str, str], ...],
    topics_key: Tuple[str, ...],
    limit_per_feed: int,
) -> List[Dict[str, str]]:
    """Fetches the master pool of RSS dispatches once every 10 minutes."""
    base_feeds = [{"name": n, "url": u} for n, u in feeds_key]
    dynamic_feeds = build_dynamic_timeframe_feeds(
        base_feeds=base_feeds,
        selected_topics=list(topics_key),
        timeframe="All Time",
        search_query="",
    )
    raw_articles = fetch_all_feeds(dynamic_feeds, limit_per_feed=limit_per_feed)
    return deduplicate_articles(raw_articles)


@st.cache_data(ttl=300, show_spinner=False)
def get_live_search_articles_cached(
    feeds_key: Tuple[Tuple[str, str], ...],
    search_query: str,
    timeframe: str,
    limit_per_feed: int,
) -> List[Dict[str, str]]:
    base_feeds = [{"name": n, "url": u} for n, u in feeds_key]
    dynamic_feeds = build_dynamic_timeframe_feeds(
        base_feeds=base_feeds,
        selected_topics=[],
        timeframe=timeframe,
        search_query=search_query,
    )
    raw_articles = fetch_all_feeds(dynamic_feeds, limit_per_feed=limit_per_feed)
    return deduplicate_articles(raw_articles)


@st.cache_data(ttl=600, show_spinner=False)
def get_cached_study_guide(article_link: str, article: Dict) -> Dict:
    return fetch_article_study_details(article)


@st.cache_data(ttl=600, show_spinner=False)
def get_cached_market_tickers() -> List[Dict[str, Any]]:
    return fetch_live_market_tickers()


@st.cache_data(ttl=600, show_spinner=False)
def _cluster_articles_by_signature(
    signature: str,
    _articles: List[Dict[str, Any]],
    api_key: str,
) -> Tuple[List[Dict[str, Any]], str]:
    return semantic_cluster_articles(_articles, api_key=api_key)


def get_fast_semantic_clusters(
    articles: List[Dict[str, Any]], api_key: str
) -> Tuple[List[Dict[str, Any]], str]:
    if not articles:
        return [], "Local TF-IDF Vectors"
    raw_sig = "|".join(a.get("link", "") for a in articles)
    sig = hashlib.sha256(raw_sig.encode("utf-8")).hexdigest()[:16]
    return _cluster_articles_by_signature(sig, articles, api_key)


# =============================================================================
# CIRCULAR TOPIC RATIO CHART (HIGHER VS LOWER SHARE IN NEWS HUB)
# =============================================================================
def _article_matches_topic(article: Dict[str, Any], topic_name: str) -> bool:
    haystack = f"{article.get('title', '')} {article.get('summary', '')}".lower()
    kws = set(TOPIC_OPTIONS.get(topic_name, [])) | set(CATEGORY_KEYWORDS.get(topic_name, []))
    kws.add(topic_name)
    for kw in kws:
        clean_kw = kw.strip().lower()
        if not clean_kw:
            continue
        if len(clean_kw) <= 3:
            if re.search(rf"\b{re.escape(clean_kw)}\b", haystack):
                return True
        elif clean_kw in haystack:
            return True
    return False


def render_topic_ratio_circle_widget(
    pool_articles: List[Dict[str, Any]],
    chosen_topics: List[str],
    active_topic_view: str,
) -> None:
    """
    Renders an inline SVG Circular Ratio Chart directly in the News Hub showing:
    - Exact percentage share of each selected topic in a color-coded circle
    - Which selected topic is Higher vs Lower
    - Whether the currently selected filter is Higher or Lower than average
    """
    if not pool_articles:
        return

    topics_to_measure = list(chosen_topics) if chosen_topics else list(TOPIC_OPTIONS.keys())[:4]
    if (
        active_topic_view not in ("My Chosen Topics", "All News (Unfiltered)")
        and active_topic_view not in topics_to_measure
    ):
        topics_to_measure.append(active_topic_view)

    entries: List[Dict[str, Any]] = []
    if len(topics_to_measure) == 1:
        t_only = topics_to_measure[0]
        matched_cnt = sum(1 for a in pool_articles if _article_matches_topic(a, t_only))
        other_cnt = max(0, len(pool_articles) - matched_cnt)
        total = max(1, matched_cnt + other_cnt)
        entries.append({
            "name": t_only,
            "count": matched_cnt,
            "pct": round((matched_cnt / total) * 100, 1),
            "color": RATIO_PALETTE[0],
        })
        entries.append({
            "name": "Other News",
            "count": other_cnt,
            "pct": round((other_cnt / total) * 100, 1),
            "color": "#57534e",
        })
    else:
        raw_counts = []
        for idx, t_name in enumerate(topics_to_measure):
            cnt = sum(1 for a in pool_articles if _article_matches_topic(a, t_name))
            raw_counts.append((t_name, cnt, RATIO_PALETTE[idx % len(RATIO_PALETTE)]))
        total = sum(c for _, c, _ in raw_counts)
        if total == 0:
            total = len(raw_counts)
            for t_name, _, col in raw_counts:
                entries.append({
                    "name": t_name,
                    "count": 0,
                    "pct": round(100.0 / total, 1),
                    "color": col,
                })
        else:
            for t_name, cnt, col in raw_counts:
                entries.append({
                    "name": t_name,
                    "count": cnt,
                    "pct": round((cnt / total) * 100, 1),
                    "color": col,
                })

    ranked = sorted(entries, key=lambda x: x["pct"], reverse=True)
    highest = ranked[0]
    lowest = ranked[-1]
    avg_pct = round(100.0 / max(1, len(ranked)), 1)

    focus_entry = highest
    focus_status_html = ""
    if active_topic_view not in ("My Chosen Topics", "All News (Unfiltered)"):
        for item in ranked:
            if item["name"] == active_topic_view:
                focus_entry = item
                break
        if focus_entry["pct"] >= avg_pct:
            focus_status_html = (
                f"<span class='ratio-badge-sel'>🎯 Selected: {html.escape(focus_entry['name'])} "
                f"({focus_entry['pct']}%) — ▲ HIGHER than avg ({avg_pct}%)</span>"
            )
        else:
            focus_status_html = (
                f"<span class='ratio-badge-low'>🎯 Selected: {html.escape(focus_entry['name'])} "
                f"({focus_entry['pct']}%) — ▼ LOWER than avg ({avg_pct}%)</span>"
            )

    radius = 56
    circumference = 2 * math.pi * radius
    svg_segments: List[str] = []
    offset_acc = 0.0
    total_pct_sum = sum(item["pct"] for item in ranked) or 100.0

    for item in ranked:
        frac = item["pct"] / total_pct_sum
        seg_len = frac * circumference
        if seg_len <= 0.2:
            continue
        is_focused = item["name"] == focus_entry["name"]
        stroke_w = "18" if is_focused else "15"
        svg_segments.append(
            f'<circle cx="75" cy="75" r="{radius}" fill="transparent" '
            f'stroke="{item["color"]}" stroke-width="{stroke_w}" '
            f'stroke-dasharray="{seg_len:.2f} {circumference:.2f}" '
            f'stroke-dashoffset="{-offset_acc:.2f}" '
            f'transform="rotate(-90 75 75)" />'
        )
        offset_acc += seg_len

    legend_rows: List[str] = []
    for item in ranked:
        if item["pct"] >= avg_pct:
            tier_tag = "<span style='color:#6ee7b7; font-weight:800; font-size:11px;'>▲ Higher</span>"
        else:
            tier_tag = "<span style='color:#fda4af; font-weight:800; font-size:11px;'>▼ Lower</span>"
        is_sel = item["name"] == active_topic_view
        border_hl = (
            "border:1px solid rgba(245,158,11,0.65); background:rgba(245,158,11,0.12);"
            if is_sel
            else "border:1px solid rgba(255,255,255,0.06); background:rgba(255,255,255,0.02);"
        )
        icon = TOPIC_ICONS.get(item["name"], "📌")
        legend_rows.append(
            f"""
            <div style="display:flex; align-items:center; justify-content:space-between; gap:10px;
                        padding:6px 11px; border-radius:10px; {border_hl}">
                <div style="display:flex; align-items:center; gap:8px; font-size:12.5px; color:#f5f5f4; font-weight:700;">
                    <span style="width:10px; height:10px; border-radius:50%; background:{item['color']}; display:inline-block; flex-shrink:0;"></span>
                    <span>{icon} {html.escape(item['name'])}</span>
                </div>
                <div style="display:flex; align-items:center; gap:10px; font-size:12px;">
                    <span style="color:#a8a29e;">{item['count']} stories</span>
                    <span style="color:#ffffff; font-weight:800; min-width:44px; text-align:right;">{item['pct']}%</span>
                    {tier_tag}
                </div>
            </div>
            """
        )

    center_label = focus_entry["name"][:14] + ("…" if len(focus_entry["name"]) > 14 else "")
    render_html(
        f"""
        <div class="ratio-panel">
            <div style="position:relative; width:150px; height:150px; flex-shrink:0; margin:0 auto;">
                <svg width="150" height="150" viewBox="0 0 150 150">
                    <circle cx="75" cy="75" r="{radius}" fill="transparent" stroke="#292524" stroke-width="15" />
                    {''.join(svg_segments)}
                </svg>
                <div style="position:absolute; inset:0; display:flex; flex-direction:column; align-items:center; justify-content:center; text-align:center; pointer-events:none;">
                    <div style="font-size:24px; font-weight:800; color:#ffffff; line-height:1;">{focus_entry['pct']}%</div>
                    <div style="font-size:10.5px; font-weight:700; color:#fbbf24; margin-top:4px; max-width:96px;">
                        {html.escape(center_label)}
                    </div>
                </div>
            </div>
            <div style="flex:1 1 320px; min-width:260px;">
                <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:10px;">
                    <div style="font-size:13px; font-weight:800; color:#fbbf24; letter-spacing:0.8px; text-transform:uppercase;">
                        🍩 Selected Topic Coverage Ratio (Higher vs Lower)
                    </div>
                    <div style="display:flex; flex-wrap:wrap; gap:6px;">
                        <span class="ratio-badge-high">▲ Higher: {html.escape(highest['name'])} ({highest['pct']}%)</span>
                        <span class="ratio-badge-low">▼ Lower: {html.escape(lowest['name'])} ({lowest['pct']}%)</span>
                        {focus_status_html}
                    </div>
                </div>
                <div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(245px, 1fr)); gap:7px;">
                    {''.join(legend_rows)}
                </div>
            </div>
        </div>
        """
    )


# =============================================================================
# LIVE MARKET TICKER & BENTO GRID
# =============================================================================
def render_live_market_ticker_bar() -> None:
    tickers = get_cached_market_tickers()
    if not tickers:
        return

    cards_html = []
    for t in tickers:
        is_up = t["pct"] >= 0
        arrow = "▲" if is_up else "▼"
        delta_color = "#10b981" if is_up else "#ef4444"
        price_str = f"{t['prefix']}{t['price']:,.2f}"
        spark_svg = build_sparkline_svg(t["points"], is_up)
        cards_html.append(
            f"""
            <div style="flex:1 1 165px; min-width:155px; background:rgba(20,18,16,0.92);
                        border:1px solid rgba(245,158,11,0.22); border-radius:14px;
                        padding:9px 13px; display:flex; justify-content:space-between; align-items:center; gap:8px;">
                <div>
                    <div style="font-size:10.5px; font-weight:800; color:#fbbf24; letter-spacing:0.6px;">
                        {html.escape(t['label'])}
                    </div>
                    <div style="font-size:14px; font-weight:800; color:#ffffff; margin-top:1px;">
                        {html.escape(price_str)}
                    </div>
                    <div style="font-size:11px; font-weight:700; color:{delta_color};">
                        {arrow} {abs(t['pct']):.2f}%
                    </div>
                </div>
                <div>{spark_svg}</div>
            </div>
            """
        )

    render_html(
        f"""
        <div style="display:flex; flex-wrap:wrap; gap:10px; margin-bottom:12px;">
            {''.join(cards_html)}
        </div>
        """
    )


def render_executive_bento_grid(articles: List[Dict[str, Any]], current_tf: str) -> None:
    metrics = compute_bento_briefing_metrics(articles)
    top_story = metrics["top_story"]
    lead_title = (
        top_story["title"][:78] + ("..." if len(top_story["title"]) > 78 else "")
        if top_story
        else "Scanning live streams..."
    )
    lead_source = top_story.get("source", "Verified Publisher") if top_story else "Live RSS"

    bull_pct = metrics["bullish_pct"]
    neut_pct = metrics["neutral_pct"]
    alrt_pct = metrics["alert_pct"]
    multi_cnt = metrics["multi_source_count"]
    entities_html = " ".join(
        [
            f"<span style='background:rgba(245,158,11,0.16); color:#fde68a; border:1px solid rgba(245,158,11,0.35); padding:2px 9px; border-radius:999px; font-size:11px; font-weight:700;'>#{html.escape(e)}</span>"
            for e in metrics["top_entities"][:5]
        ]
    )

    b1, b2, b3 = st.columns([1.35, 1.15, 1.15], gap="medium")
    with b1:
        render_html(
            f"""
            <div class="bento-card">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <span style="font-size:11px; font-weight:800; color:#fbbf24; letter-spacing:1px; text-transform:uppercase;">
                        🔥 TOP EXECUTIVE LEAD ({html.escape(current_tf)})
                    </span>
                    <span style="background:rgba(245,158,11,0.2); color:#fde68a; padding:2px 8px; border-radius:999px; font-size:10.5px; font-weight:700;">
                        📡 {html.escape(lead_source[:24])}
                    </span>
                </div>
                <div style="font-size:15px; font-weight:800; color:#ffffff; line-height:1.35; margin:6px 0;">
                    {html.escape(lead_title)}
                </div>
                <div style="font-size:11.5px; color:#a8a29e;">
                    Click <b>📖 Read &amp; Summarize</b> below for Voice Briefing &amp; AI Q&amp;A
                </div>
            </div>
            """
        )
    with b2:
        render_html(
            f"""
            <div class="bento-card">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <span style="font-size:11px; font-weight:800; color:#fbbf24; letter-spacing:1px; text-transform:uppercase;">
                        📊 LIVE SENTIMENT PULSE
                    </span>
                    <span style="font-size:12px; font-weight:800; color:#10b981;">
                        🟢 {bull_pct}% Positive
                    </span>
                </div>
                <div>
                    <div style="display:flex; height:10px; width:100%; border-radius:999px; overflow:hidden; background:#292524; margin:8px 0;">
                        <div style="width:{bull_pct}%; background:#10b981;"></div>
                        <div style="width:{neut_pct}%; background:#38bdf8;"></div>
                        <div style="width:{alrt_pct}%; background:#ef4444;"></div>
                    </div>
                    <div style="display:flex; justify-content:space-between; font-size:11px; color:#d6d3d1; font-weight:600;">
                        <span>🟢 Bullish: {metrics['bullish_count']}</span>
                        <span>🔵 Update: {neut_pct}%</span>
                        <span>🔴 Alert: {metrics['alert_count']}</span>
                    </div>
                </div>
                <div style="font-size:11px; color:#a8a29e;">
                    Real-time NLP classification across {len(articles)} stories
                </div>
            </div>
            """
        )
    with b3:
        render_html(
            f"""
            <div class="bento-card">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <span style="font-size:11px; font-weight:800; color:#fbbf24; letter-spacing:1px; text-transform:uppercase;">
                        🧭 TRENDING ENTITIES &amp; CLUSTERS
                    </span>
                    <span style="background:rgba(245,158,11,0.2); color:#fbbf24; padding:2px 8px; border-radius:999px; font-size:10.5px; font-weight:800;">
                        📌 {multi_cnt} Multi-Source
                    </span>
                </div>
                <div style="display:flex; flex-wrap:wrap; gap:5px; margin:6px 0;">
                    {entities_html}
                </div>
                <div style="font-size:11px; color:#a8a29e;">
                    Vector-clustered across global publishers
                </div>
            </div>
            """
        )
    render_html("<div style='height: 10px;'></div>")


# =============================================================================
# LIKES & COMMENTS INTERACTIVE FRAGMENT (INSTANT PER-ARTICLE UPDATES)
# =============================================================================
def _get_or_init_engagement(article_hash: str) -> Dict[str, Any]:
    cache = st.session_state.setdefault("engagements_cache", {})
    if article_hash not in cache:
        loaded = load_engagements_batch([article_hash])
        cache[article_hash] = loaded.get(article_hash, {"likes": [], "comments": []})
    return cache[article_hash]


@_ui_fragment
def render_article_engagement_section(
    article_hash: str,
    user_email: str,
    user_name: str,
    key_prefix: str,
    expanded_comments: bool = False,
) -> None:
    """Renders Like button + Comment section with instant partial reruns via @st.fragment."""
    eng = _get_or_init_engagement(article_hash)
    likes_list: List[str] = list(eng.get("likes", []))
    comments_list: List[Dict[str, Any]] = list(eng.get("comments", []))
    clean_email = (user_email or "").strip().lower()
    is_liked = clean_email in likes_list
    like_count = len(likes_list)
    comment_count = len(comments_list)

    like_col, comm_col = st.columns([1.15, 4.85], gap="small")
    with like_col:
        like_label = f"❤️ Liked ({like_count})" if is_liked else f"🤍 Like ({like_count})"
        if st.button(
            like_label,
            key=f"{key_prefix}_like_{article_hash}",
            type="primary" if is_liked else "secondary",
            use_container_width=True,
        ):
            # Optimistic instant update in UI + background DB persistence
            if is_liked:
                likes_list = [u for u in likes_list if u != clean_email]
            else:
                likes_list.append(clean_email)
            eng["likes"] = likes_list
            st.session_state["engagements_cache"][article_hash] = eng
            _run_bg(toggle_article_like, article_hash, clean_email)
            _rerun_fragment()

    with comm_col:
        with st.expander(f"💬 Comments ({comment_count})", expanded=expanded_comments):
            with st.form(key=f"{key_prefix}_cform_{article_hash}", clear_on_submit=True):
                c_in, c_btn = st.columns([3.8, 1.1], gap="small")
                with c_in:
                    new_comment = st.text_input(
                        "Write a comment",
                        placeholder="Share your thoughts on this story...",
                        label_visibility="collapsed",
                    )
                with c_btn:
                    post_clicked = st.form_submit_button(
                        "💬 Post",
                        type="primary",
                        use_container_width=True,
                    )

            if post_clicked:
                if not new_comment or not new_comment.strip():
                    st.warning("Please type a comment before posting.")
                else:
                    saved_rec = add_article_comment(
                        article_hash=article_hash,
                        user_email=clean_email,
                        user_name=user_name,
                        comment_text=new_comment.strip(),
                    )
                    eng["comments"] = [saved_rec] + comments_list
                    st.session_state["engagements_cache"][article_hash] = eng
                    _rerun_fragment()

            if not comments_list:
                st.caption("No comments yet. Be the first to share your view!")
            else:
                for c_item in comments_list:
                    author = c_item.get("user_name", "Reader")
                    c_text = c_item.get("comment_text", "")
                    c_time = c_item.get("created_at", "")
                    is_mine = c_item.get("user_email", "") == clean_email
                    c_id = c_item.get("id")

                    if is_mine and c_id is not None:
                        cm_txt_col, cm_del_col = st.columns([5.2, 0.7], gap="small")
                        with cm_txt_col:
                            render_html(
                                f"""
                                <div class="comment-item">
                                    <div style="display:flex; justify-content:space-between; font-size:11.5px; margin-bottom:4px;">
                                        <span style="color:#fbbf24; font-weight:800;">{html.escape(author)}</span>
                                        <span style="color:#a8a29e;">{html.escape(c_time)}</span>
                                    </div>
                                    <div style="font-size:13.5px; color:#f5f5f4; line-height:1.5;">{html.escape(c_text)}</div>
                                </div>
                                """
                            )
                        with cm_del_col:
                            if st.button(
                                "🗑️",
                                key=f"{key_prefix}_delc_{article_hash}_{c_id}",
                                type="secondary",
                                help="Delete your comment",
                                use_container_width=True,
                            ):
                                eng["comments"] = [c for c in comments_list if c.get("id") != c_id]
                                st.session_state["engagements_cache"][article_hash] = eng
                                _run_bg(delete_article_comment, article_hash, int(c_id), clean_email)
                                _rerun_fragment()
                    else:
                        render_html(
                            f"""
                            <div class="comment-item">
                                <div style="display:flex; justify-content:space-between; font-size:11.5px; margin-bottom:4px;">
                                    <span style="color:#fbbf24; font-weight:800;">{html.escape(author)}</span>
                                    <span style="color:#a8a29e;">{html.escape(c_time)}</span>
                                </div>
                                <div style="font-size:13.5px; color:#f5f5f4; line-height:1.5;">{html.escape(c_text)}</div>
                            </div>
                            """
                        )


# =============================================================================
# ONBOARDING PAGES (FRAGMENT-POWERED INSTANT TOPIC CLICKS, ZERO PAGE NUMBERS)
# =============================================================================
def build_bottom_wave_html(active_step: int) -> str:
    s1_dim = "78px" if active_step == 1 else "46px"
    s2_dim = "78px" if active_step == 2 else "46px"
    s1_border = "#f59e0b" if active_step == 1 else "#57534e"
    s2_border = "#f59e0b" if active_step == 2 else "#57534e"
    return f"""
    <div style="position:relative; width:100%; height:120px; margin-top:14px;">
        <svg viewBox="0 0 1200 110" preserveAspectRatio="none" style="width:100%; height:100px; overflow:visible;">
            <path d="M -40 85 Q 340 15, 640 60 T 1240 30"
                  fill="none" stroke="rgba(245, 158, 11, 0.55)" stroke-width="2.5"/>
        </svg>
        <div class="anim-icon" style="position:absolute; top:14px; left:28%; width:{s1_dim}; height:{s1_dim};
                    border-radius:50%; background:rgba(28, 25, 23, 0.95); border:2.5px solid {s1_border};
                    box-shadow:0 8px 25px rgba(245, 158, 11, 0.25);
                    display:flex; align-items:center; justify-content:center; font-size:26px;">
            🧑‍💻
        </div>
        <div class="anim-icon" style="position:absolute; top:8px; left:68%; width:{s2_dim}; height:{s2_dim};
                    border-radius:50%; background:rgba(28, 25, 23, 0.95); border:2.5px solid {s2_border};
                    box-shadow:0 8px 25px rgba(245, 158, 11, 0.25);
                    display:flex; align-items:center; justify-content:center; font-size:26px;">
            🚀
        </div>
    </div>
    """


def render_onboard_name_page() -> None:
    if "saved_user_name" not in st.session_state:
        st.session_state["saved_user_name"] = ""

    _, center_col, _ = st.columns([0.6, 2.2, 0.6])
    with center_col:
        with st.container(border=True):
            render_html(
                """
                <div style="text-align:center; padding: 14px 10px 10px 10px;">
                    <span style="background:rgba(245,158,11,0.16); color:#fbbf24; border:1px solid rgba(245,158,11,0.4);
                                 padding:4px 14px; border-radius:999px; font-size:12px; font-weight:700;">
                        ● PROFILE SETUP
                    </span>
                    <h1 class="serif-display" style="color:#ffffff; font-size:56px; font-weight:400; margin:14px 0 6px 0;">
                        What's your name?
                    </h1>
                    <p style="color:#a8a29e; font-size:14.5px; margin:0 0 18px 0;">
                        Fill in your name below to unlock your personalized topic selector.
                    </p>
                </div>
                """
            )

            _, mid_col, _ = st.columns([0.3, 1.8, 0.3])
            with mid_col:
                with st.form("onboard_name_form"):
                    typed_name = st.text_input(
                        "Your Full Name",
                        value=st.session_state["saved_user_name"],
                        placeholder="Type your full name here...",
                        label_visibility="collapsed",
                    )
                    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
                    submitted = st.form_submit_button("Continue to Topics ➔", type="primary", use_container_width=True)

                if submitted:
                    if not typed_name or not typed_name.strip():
                        st.error("⚠️ Please enter your name before continuing.")
                    else:
                        clean_n = typed_name.strip()
                        st.session_state["saved_user_name"] = clean_n
                        st.session_state["authenticated_user"]["full_name"] = clean_n
                        name_parts = [w for w in clean_n.split() if w]
                        st.session_state["authenticated_user"]["initials"] = (
                            "".join([w[0] for w in name_parts[:2]]).upper() or "RD"
                        )
                        sync_topic_fill_box()
                        navigate_to("onboard_topics")
                        _rerun_full_app()

                if st.button("◀ Back to Sign In", type="secondary", use_container_width=True):
                    navigate_to("login_modal")
                    _rerun_full_app()

            render_html(build_bottom_wave_html(1))


@_ui_fragment
def _render_topic_picker_fragment() -> None:
    """Handles all topic tile clicks locally in <50ms without redrawing the whole page."""
    if "selected_topics" not in st.session_state:
        st.session_state["selected_topics"] = ["AI & Machine Learning", "Stock Market"]
        sync_topic_fill_box()
    if "topics_fill_box" not in st.session_state:
        sync_topic_fill_box()

    picked = st.session_state["selected_topics"]
    user_name = st.session_state.get("authenticated_user", {}).get("full_name", "Reader")

    with st.container(border=True):
        render_html(
            f"""
            <div style="text-align:center; padding: 6px 10px 14px 10px;">
                <span style="background:rgba(245,158,11,0.16); color:#fbbf24; border:1px solid rgba(245,158,11,0.4);
                             padding:4px 14px; border-radius:999px; font-size:12px; font-weight:700;">
                    ● PERSONALIZE YOUR NEWS STREAM
                </span>
                <h1 class="serif-display" style="color:#ffffff; font-size:48px; font-weight:400; margin:10px 0 6px 0;">
                    Hi {html.escape(user_name)}, which topics do you follow?
                </h1>
                <p style="color:#a8a29e; font-size:14.5px; margin:0;">
                    Click 1, 2, or all topics below ({len(picked)} selected) — selected topics glow orange &amp; fill your box automatically.
                </p>
            </div>
            """
        )

        top_c1, top_c2 = st.columns(2, gap="medium")
        all_selected = len(picked) == len(TOPIC_OPTIONS)
        with top_c1:
            st.button(
                "✓ All News Topics Selected" if all_selected else "✅ Select All News Topics",
                type="primary" if all_selected else "secondary",
                use_container_width=True,
                on_click=select_all_topics_callback,
            )
        with top_c2:
            st.button(
                "🔄 Clear All Selections",
                type="secondary",
                use_container_width=True,
                on_click=clear_all_topics_callback,
            )

        st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
        topic_keys = list(TOPIC_OPTIONS.keys())
        for row_i in range(2):
            cols = st.columns(4, gap="small")
            for col_i in range(4):
                idx = row_i * 4 + col_i
                t_name = topic_keys[idx]
                icon = TOPIC_ICONS[t_name]
                is_on = t_name in picked
                with cols[col_i]:
                    st.button(
                        f"✓ {icon} {t_name}" if is_on else f"{icon} {t_name}",
                        key=f"tp_tile_{idx}",
                        type="primary" if is_on else "secondary",
                        use_container_width=True,
                        on_click=toggle_topic_callback,
                        args=(t_name,),
                    )

        st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)

        fill_box_text = st.text_input(
            "✨ Chosen News Topics (auto-fills as you click above — you can also type custom topics):",
            key="topics_fill_box",
            placeholder="Click any news option above (e.g., AI & Machine Learning, Stock Market)...",
        )

        st.markdown("<div style='height:6px;'></div>", unsafe_allow_html=True)
        b_back, b_launch = st.columns([1, 2.2], gap="medium")
        with b_back:
            if st.button("◀ Edit Name", type="secondary", use_container_width=True):
                navigate_to("onboard_name")
                _rerun_full_app()
        with b_launch:
            if st.button(
                "📰 Launch My Personalized News Hub ➔",
                type="primary",
                use_container_width=True,
            ):
                chosen_topics = parse_all_chosen_topics(
                    st.session_state["selected_topics"], fill_box_text
                )
                if not chosen_topics:
                    st.error("⚠️ Please select at least 1 news topic (or type one in the box).")
                else:
                    st.session_state["selected_topics"] = chosen_topics
                    final_kws = build_keywords_from_topics(chosen_topics)

                    prefs = get_session_preferences()
                    persist_session_preferences(
                        {
                            "keywords": final_kws,
                            "selected_topics": chosen_topics,
                            "feeds": prefs["feeds"],
                            "articles_per_feed": prefs.get("articles_per_feed", 22),
                        }
                    )
                    user = st.session_state["authenticated_user"]
                    user["role"] = "Member"
                    user["organization"] = "Personalized News Hub"
                    _run_bg(
                        save_user_profile,
                        identifier=user["identifier"],
                        full_name=user["full_name"],
                        role="Member",
                        organization="Personalized News Hub",
                        auth_method="Email & Password (bcrypt)",
                    )
                    st.session_state["onboarding_complete"] = True
                    st.session_state["active_timeframe"] = "Today"
                    st.session_state["active_topic_view"] = "My Chosen Topics"
                    navigate_to("news_hub")
                    _rerun_full_app()

        render_html(build_bottom_wave_html(2))


def render_onboard_topics_page() -> None:
    _render_topic_picker_fragment()


# =============================================================================
# STANDALONE 3D WELCOME SHOWCASE PAGE
# =============================================================================
def render_welcome_showcase_page(user_profile: Dict) -> None:
    prefs = get_session_preferences()
    active_feeds = prefs.get("feeds", [])
    active_keywords = prefs.get("keywords", [])
    chosen_topics = prefs.get("selected_topics", st.session_state.get("selected_topics", []))

    wel_left, wel_back, wel_right = st.columns([2.2, 0.85, 1.05], gap="small")
    with wel_left:
        topics_summary = ", ".join(chosen_topics) if chosen_topics else "All Selected Topics"
        render_html(
            f"""
            <div style="display:flex; align-items:center; gap:12px; padding-top:2px;">
                <div class="anim-icon" style="width:44px; height:44px; border-radius:12px; background:linear-gradient(135deg, #f59e0b, #ea580c); display:flex; align-items:center; justify-content:center; font-size:22px;">
                    🏛️
                </div>
                <div>
                    <div style="font-size:21px; font-weight:800; color:#ffffff;">
                        Welcome, {html.escape(user_profile['full_name'])}!
                    </div>
                    <div style="font-size:12.5px; color:#fbbf24; font-weight:600;">
                        Your Chosen News Streams Ready: {html.escape(topics_summary)}
                    </div>
                </div>
            </div>
            """
        )
    with wel_back:
        if st.button("◀ Edit Topics", type="secondary", use_container_width=True):
            navigate_to("onboard_topics")
            _rerun_full_app()
    with wel_right:
        if st.button(
            "📰 Go to News Hub ➔",
            type="primary",
            use_container_width=True,
            key="btn_next_for_news_top",
        ):
            st.session_state["active_timeframe"] = "Today"
            st.session_state["active_topic_view"] = "My Chosen Topics"
            st.session_state["study_article"] = None
            navigate_to("news_hub")
            _rerun_full_app()

    safe_user = html.escape(user_profile["full_name"])
    kw_tags_js = ", ".join(chosen_topics) if chosen_topics else ", ".join(active_keywords[:5])

    showcase_html = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <meta charset="utf-8">
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        body {{ background: #0c0a09; color: #f5f5f4; font-family: 'Plus Jakarta Sans', sans-serif; overflow-x: hidden; }}
        .scrolly-viewport {{
            height: 575px; overflow-y: scroll; scroll-behavior: smooth; border-radius: 24px;
            border: 1px solid rgba(245, 158, 11, 0.35); box-shadow: 0 30px 70px rgba(0,0,0,0.85);
            position: relative; background: #0c0a09;
        }}
        .editions-nav {{
            position: sticky; top: 0; z-index: 50; display: flex; justify-content: space-between;
            align-items: center; padding: 14px 28px; background: rgba(12, 10, 9, 0.85);
            backdrop-filter: blur(14px); border-bottom: 1px solid rgba(245, 158, 11, 0.2); font-size: 13px;
        }}
        .scene-fresco {{
            min-height: 525px; position: relative; display: flex; flex-direction: column;
            justify-content: center; align-items: center; text-align: center; padding: 36px 24px 70px 24px;
            background: radial-gradient(circle at 50% 35%, rgba(245, 158, 11, 0.16) 0%, rgba(12, 10, 9, 0.92) 72%),
                        linear-gradient(135deg, #1c1917 0%, #271c15 50%, #0c0a09 100%);
        }}
        .giant-renaissance-title {{
            font-family: 'Instrument Serif', Georgia, serif; font-size: clamp(4.2rem, 9vw, 7.2rem);
            font-weight: 400; line-height: 0.94; color: #ffffff; text-shadow: 0 20px 50px rgba(0,0,0,0.75);
        }}
        .script-dropcap {{ font-family: 'Instrument Serif', serif; font-style: italic; font-size: 1.25em; color: #fbbf24; margin-right: 4px; }}
        .floating-angel-card {{
            position: absolute; background: rgba(24, 21, 18, 0.88); backdrop-filter: blur(12px);
            border: 1px solid rgba(251, 191, 36, 0.42); border-radius: 18px; padding: 14px 18px;
            box-shadow: 0 20px 45px rgba(0,0,0,0.65);
        }}
        .card-left {{ left: 5%; top: 20%; transform: rotate(-6deg); }}
        .card-right {{ right: 5%; bottom: 20%; transform: rotate(5deg); }}
    </style>
    </head>
    <body>
    <div class="scrolly-viewport">
        <div class="editions-nav">
            <span style="color:#fbbf24; font-weight:800;">🏛️ WELCOME SHOWCASE</span>
            <div style="color:#fbbf24; font-weight:700;">Click "Go to News Hub ➔" above to read live stories</div>
        </div>
        <div class="scene-fresco">
            <div class="floating-angel-card card-left">
                <div style="font-size:11px; color:#fbbf24; font-weight:800;">🎨 PERSONALIZED FOR</div>
                <div style="font-size:15px; font-weight:800; color:#fff; margin-top:4px;">{safe_user}</div>
                <div style="font-size:11.5px; color:#a8a29e; margin-top:2px;">{len(active_feeds)}+ Live Publishers</div>
            </div>
            <div style="font-size:12px; text-transform:uppercase; letter-spacing:3px; color:#fbbf24; font-weight:700; margin-bottom:10px;">
                Welcome to Your Personalized Edition
            </div>
            <div class="giant-renaissance-title">
                <span class="script-dropcap">P</span>ersonalized<br/>News Hub.
            </div>
            <p style="max-width:540px; color:#d6d3d1; font-size:15px; line-height:1.6; margin-top:16px;">
                Your selected topics (<b>{html.escape(kw_tags_js)}</b>) are ready with Live Market Tickers, Vector Semantic Clustering &amp; AI Co-Pilot Q&amp;A.
            </p>
            <div class="floating-angel-card card-right">
                <div style="font-size:11px; color:#fbbf24; font-weight:800;">⚡ VECTORS + LIVE MARKETS</div>
                <div style="font-size:13px; font-weight:700; color:#fff; margin-top:4px;">Semantic AI &amp; Sparklines</div>
            </div>
        </div>
    </div>
    </body>
    </html>
    """
    components.html(showcase_html, height=590, scrolling=False)


# =============================================================================
# IN-APP READER, VOICE BRIEFING, AI CO-PILOT & LIKES/COMMENTS PAGE
# =============================================================================
def render_article_study_page(user_profile: Dict) -> None:
    article = st.session_state.get("study_article")
    if not article:
        navigate_to("news_hub")
        _rerun_full_app()
        return

    user_id = user_profile["identifier"]
    user_name = user_profile.get("full_name", "Reader")
    bookmarks = user_profile.get("bookmarks", [])
    bookmarked_links = {b.get("link") for b in bookmarks}
    art_hash = make_article_hash(article.get("link") or article.get("title", ""))

    with st.spinner("Extracting article summary & key highlights..."):
        study_data = get_cached_study_guide(article.get("link", ""), article)

    md_content = build_study_markdown_file(article, study_data)
    safe_filename = re.sub(r"[^a-zA-Z0-9_-]+", "_", article.get("title", "reading_note")[:40]).strip("_") + ".md"

    top_back_col, top_dl_col, top_bm_col = st.columns([2.2, 1.2, 1.1], gap="small")
    with top_back_col:
        if st.button("◀ Back to News Hub", type="primary", key="study_back_top", use_container_width=True):
            navigate_to("news_hub")
            _rerun_full_app()
    with top_dl_col:
        st.download_button(
            label="📥 Download Notes (.md)",
            data=md_content,
            file_name=safe_filename,
            mime="text/markdown",
            use_container_width=True,
            key="study_dl_md_btn",
        )
    with top_bm_col:
        is_saved = article["link"] in bookmarked_links
        if st.button(
            "✓ Saved in Bookmarks" if is_saved else "🔖 Save to Bookmarks",
            type="primary" if is_saved else "secondary",
            use_container_width=True,
            key="study_bm_btn",
        ):
            toggle_bookmark_instant(user_id, article)
            _rerun_full_app()

    render_voice_briefing_player(
        title=article.get("title", ""),
        exec_summary=study_data.get("executive_summary", ""),
        highlights=study_data.get("important_highlights", []),
    )

    with st.container(border=True):
        cluster_size = article.get("cluster_size", 1)
        match_pct = article.get("semantic_match_pct", 0)
        sim_note = f" • {match_pct}% Vector Match" if match_pct else ""
        cluster_badge = (
            f"<span style='background:rgba(16,185,129,0.18); color:#6ee7b7; border:1px solid rgba(16,185,129,0.45); padding:4px 12px; border-radius:999px; font-size:12px; font-weight:800;'>📌 Covered by {cluster_size} Publishers{sim_note}</span>"
            if cluster_size > 1
            else ""
        )
        render_html(
            f"""
            <div style="border-bottom:1px solid rgba(245,158,11,0.3); padding-bottom:16px; margin-bottom:20px;">
                <div style="display:flex; gap:10px; align-items:center; margin-bottom:10px; flex-wrap:wrap;">
                    <span style="background:rgba(245,158,11,0.2); color:#fbbf24; border:1px solid rgba(245,158,11,0.5); padding:4px 12px; border-radius:999px; font-size:12px; font-weight:800;">
                        📖 SMART READER &amp; AI CO-PILOT
                    </span>
                    {cluster_badge}
                    <span style="background:rgba(255,255,255,0.08); color:#e7e5e4; padding:4px 12px; border-radius:999px; font-size:12px; font-weight:600;">
                        📡 {html.escape(article['source'])}
                    </span>
                    <span style="background:rgba(255,255,255,0.08); color:#d6d3d1; padding:4px 12px; border-radius:999px; font-size:12px;">
                        ⏱️ {html.escape(study_data['read_time'])}
                    </span>
                    <span style="background:rgba(245,158,11,0.15); color:#fde68a; padding:4px 12px; border-radius:999px; font-size:12px; font-weight:700;">
                        {html.escape(study_data['sentiment'])}
                    </span>
                </div>
                <h1 id="tts-seg-0" class="serif-display" style="font-size:40px; color:#ffffff; font-weight:400; line-height:1.15; margin:0 0 8px 0; padding:4px 8px;">
                    {wrap_text_for_tts(article['title'], '0')}
                </h1>
                <div style="font-size:12.5px; color:#a8a29e;">
                    🕒 Published: {html.escape(article.get('published', 'Recent'))}
                </div>
            </div>
            """
        )

        render_html(
            f"""
            <div style="background:rgba(245,158,11,0.1); border-left:4px solid #f59e0b; border-radius:12px; padding:18px 22px; margin-bottom:22px;">
                <div style="font-size:13px; font-weight:800; color:#fbbf24; text-transform:uppercase; letter-spacing:1px; margin-bottom:8px;">
                    📌 Executive Summary
                </div>
                <div id="tts-seg-1" style="font-size:16px; color:#fafaf9; line-height:1.7; font-weight:500; padding:4px 8px;">
                    {wrap_text_for_tts(study_data['executive_summary'], '1')}
                </div>
            </div>
            """
        )

        highlights_li = "".join(
            [
                f"<li id='tts-seg-{idx + 2}' style='margin-bottom:10px; padding:4px 8px; font-size:15px; color:#e7e5e4; line-height:1.6;'>"
                f"<span style='color:#fbbf24; font-weight:800;'>✦</span> {wrap_text_for_tts(h, str(idx + 2))}</li>"
                for idx, h in enumerate(study_data["important_highlights"])
            ]
        )
        render_html(
            f"""
            <div style="background:rgba(255,255,255,0.03); border:1px solid rgba(245,158,11,0.22); border-radius:16px; padding:20px 24px; margin-bottom:22px;">
                <div style="font-size:14px; font-weight:800; color:#fbbf24; text-transform:uppercase; letter-spacing:1px; margin-bottom:12px;">
                    ⚡ Important Highlights &amp; Key Takeaways
                </div>
                <ul style="list-style:none; padding-left:0; margin:0;">
                    {highlights_li}
                </ul>
            </div>
            """
        )

        related_sources = article.get("related_sources", [])
        if len(related_sources) > 1:
            with st.expander(f"📰 Compare All {len(related_sources)} Publisher Angles on This Story", expanded=True):
                for rel in related_sources:
                    rel_sim = rel.get("similarity_pct")
                    sim_badge = f" &nbsp;•&nbsp; <span style='color:#6ee7b7;'>🧠 {rel_sim}% Match</span>" if rel_sim else ""
                    render_html(
                        f"""
                        <div style="padding:8px 12px; margin-bottom:6px; background:rgba(255,255,255,0.03); border-left:3px solid #fbbf24; border-radius:8px;">
                            <div style="font-size:13.5px; font-weight:700; color:#ffffff;">{html.escape(rel.get('title', ''))}</div>
                            <div style="font-size:11.5px; color:#fbbf24;">📡 {html.escape(rel.get('source', ''))} &nbsp;•&nbsp; <span style="color:#a8a29e;">{html.escape(rel.get('published', '')[:22])}</span>{sim_badge}</div>
                        </div>
                        """
                    )

        paragraphs_html = "".join(
            [
                f"<p style='font-size:15px; color:#d6d3d1; line-height:1.75; margin-bottom:14px;'>{html.escape(p)}</p>"
                for p in study_data["detailed_paragraphs"]
            ]
        )
        terms_badges = " ".join(
            [
                f"<span style='background:rgba(245,158,11,0.16); color:#fde68a; border:1px solid rgba(245,158,11,0.35); padding:4px 12px; border-radius:999px; font-size:12px; font-weight:700; display:inline-block; margin:4px;'>#{html.escape(t)}</span>"
                for t in study_data["key_terms"]
            ]
        )
        render_html(
            f"""
            <div style="margin-bottom:18px;">
                <div style="font-size:13.5px; font-weight:800; color:#fbbf24; text-transform:uppercase; letter-spacing:1px; margin-bottom:10px;">
                    📚 Detailed Context &amp; Full Breakdown
                </div>
                {paragraphs_html}
            </div>
            <div style="border-top:1px solid rgba(245,158,11,0.2); padding-top:14px; margin-top:14px; margin-bottom:18px;">
                <div style="font-size:12px; font-weight:700; color:#a8a29e; margin-bottom:6px;">
                    🏷️ KEY CONCEPTS &amp; ENTITIES IN THIS STORY:
                </div>
                <div>{terms_badges}</div>
            </div>
            """
        )

        # Like & Community Comment Section inside Smart Reader
        render_html(
            """
            <div style="border-top:1px solid rgba(245,158,11,0.3); padding-top:16px; margin-top:10px; margin-bottom:10px;">
                <div style="font-size:15px; font-weight:800; color:#fbbf24; letter-spacing:0.5px;">
                    ❤️ Likes &amp; Community Discussion
                </div>
            </div>
            """
        )
        render_article_engagement_section(
            article_hash=art_hash,
            user_email=user_id,
            user_name=user_name,
            key_prefix="study_eng",
            expanded_comments=True,
        )

        # Interactive AI Co-Pilot
        render_html(
            """
            <div style="border-top:1px solid rgba(245,158,11,0.3); padding-top:18px; margin-top:14px; margin-bottom:10px;">
                <div style="font-size:15px; font-weight:800; color:#fbbf24; letter-spacing:0.5px;">
                    🤖 Ask This Article — Interactive AI Co-Pilot
                </div>
                <div style="font-size:12.5px; color:#a8a29e; margin-top:2px;">
                    Click a quick prompt below or ask any custom question about this story:
                </div>
            </div>
            """
        )

        ans_key = stable_key("copilot_answer", article.get("link", ""))
        qp1, qp2, qp3 = st.columns(3, gap="small")
        with qp1:
            if st.button("🎯 3 Key Takeaways", use_container_width=True, key="qp_takeaways"):
                st.session_state[ans_key] = ask_article_copilot(
                    "Summarize in 3 crisp key takeaways",
                    article,
                    study_data,
                    st.session_state.get("gemini_api_key", ""),
                )
        with qp2:
            if st.button("📈 Market & Sector Impact", use_container_width=True, key="qp_mkt"):
                st.session_state[ans_key] = ask_article_copilot(
                    "What is the market, stock, and business impact?",
                    article,
                    study_data,
                    st.session_state.get("gemini_api_key", ""),
                )
        with qp3:
            if st.button("💡 Explain Simply (ELI5)", use_container_width=True, key="qp_simple"):
                st.session_state[ans_key] = ask_article_copilot(
                    "Explain the core concepts simply for a general reader",
                    article,
                    study_data,
                    st.session_state.get("gemini_api_key", ""),
                )

        with st.form(key="copilot_custom_form", clear_on_submit=False):
            q_in_col, q_btn_col = st.columns([3.2, 1.0], gap="small")
            with q_in_col:
                custom_q = st.text_input(
                    "Ask a custom question",
                    placeholder="Ask anything about this story (e.g., 'What are the key risks or implications?')...",
                    label_visibility="collapsed",
                )
            with q_btn_col:
                ask_submitted = st.form_submit_button("✨ Ask Co-Pilot", type="primary", use_container_width=True)
            if ask_submitted and custom_q.strip():
                st.session_state[ans_key] = ask_article_copilot(
                    custom_q.strip(),
                    article,
                    study_data,
                    st.session_state.get("gemini_api_key", ""),
                )

        if st.session_state.get(ans_key):
            st.info(st.session_state[ans_key])


def render_article_card(
    article: Dict,
    user_id: str,
    user_name: str,
    bookmarked_links: set,
    card_prefix: str,
    index: int,
) -> None:
    art_hash = make_article_hash(article.get("link") or article.get("title", ""))
    with st.container(border=True):
        c_av, c_body, c_meta, c_actions = st.columns([0.55, 4.1, 1.65, 1.5])

        initials = "".join([w[0] for w in article["source"].split()[:2]]).upper() or "NW"
        is_saved = article["link"] in bookmarked_links
        cluster_size = article.get("cluster_size", 1)
        related_sources = article.get("related_sources", [])

        with c_av:
            render_html(
                f"""
                <div style="background:rgba(245, 158, 11, 0.14); border:1px solid rgba(245, 158, 11, 0.45); color:#fbbf24; font-family:'Instrument Serif',serif; font-size:22px; width:46px; height:46px; border-radius:12px; display:flex; align-items:center; justify-content:center; margin-top:4px;">
                    {html.escape(initials)}
                </div>
                """
            )

        with c_body:
            summary_txt = article["summary"][:170] + ("..." if len(article["summary"]) > 170 else "")
            render_html(
                f"""
                <div style="font-weight:700; font-size:16px; color:#fafaf9; margin-bottom:4px;">
                    {html.escape(article['title'])}
                </div>
                <div style="font-size:12.5px; color:#a8a29e; line-height:1.5;">
                    {html.escape(summary_txt)}
                </div>
                """
            )
            if cluster_size > 1:
                other_names = ", ".join([r.get("source", "") for r in related_sources[1:4]])
                match_pct = article.get("semantic_match_pct", 0)
                sim_tag = f" • 🧠 {match_pct}% Vector Match" if match_pct else ""
                render_html(
                    f"""
                    <div style="margin-top:6px; font-size:11.5px; color:#6ee7b7; font-weight:700;">
                        📌 Semantic Cluster: Covered by {cluster_size} publishers{sim_tag} ({html.escape(other_names)})
                    </div>
                    """
                )

        with c_meta:
            matched_kws = article.get("matched_keywords", [])
            if matched_kws:
                tags = ", ".join(matched_kws[:3])
                badge_html = f"""
                <div style="margin-top:6px;">
                    <span style="background:rgba(245,158,11,0.16); color:#fbbf24; border:1px solid rgba(245,158,11,0.4); padding:3px 9px; border-radius:10px; font-size:11px; font-weight:700;">
                        🎯 Matched ({html.escape(tags)})
                    </span>
                </div>
                """
            else:
                badge_html = """
                <div style="margin-top:6px;">
                    <span style="background:rgba(168,162,158,0.16); color:#d6d3d1; padding:3px 9px; border-radius:10px; font-size:11px; font-weight:600;">
                        ⚡ Latest Dispatch
                    </span>
                </div>
                """

            render_html(
                f"""
                <div style="font-size:12px; font-weight:700; color:#f5f5f4;">
                    📡 {html.escape(article['source'])}
                </div>
                <div style="font-size:11px; color:#a8a29e; margin-top:2px;">
                    🕒 {html.escape(article['published'][:22])}
                </div>
                {badge_html}
                """
            )

        with c_actions:
            study_key = stable_key(f"{card_prefix}_study_{index}", article["link"])
            if st.button(
                "📖 Read & Summarize",
                key=study_key,
                type="primary",
                use_container_width=True,
            ):
                st.session_state["study_article"] = article
                navigate_to("study_page")
                _rerun_full_app()

            save_label = "✓ Saved" if is_saved else "🔖 Bookmark"
            btn_key = stable_key(f"{card_prefix}_bm_{index}", article["link"])
            if st.button(
                save_label,
                key=btn_key,
                type="secondary",
                use_container_width=True,
            ):
                toggle_bookmark_instant(user_id, article)
                _rerun_fragment()

        render_html("<div style='border-top:1px solid rgba(255,255,255,0.06); margin:10px 0 8px 0;'></div>")
        render_article_engagement_section(
            article_hash=art_hash,
            user_email=user_id,
            user_name=user_name,
            key_prefix=f"{card_prefix}_{index}",
            expanded_comments=False,
        )


# =============================================================================
# PERSONALIZED NEWS HUB PAGE (FRAGMENT-ISOLATED INSTANT FILTERING)
# =============================================================================
@_ui_fragment
def _render_news_hub_fragment() -> None:
    user_profile = st.session_state.get("authenticated_user")
    if not user_profile:
        navigate_to("login_modal")
        _rerun_full_app()
        return

    prefs = get_session_preferences()

    if "feeds" not in st.session_state:
        st.session_state["feeds"] = prefs["feeds"]
    if "active_timeframe" not in st.session_state:
        st.session_state["active_timeframe"] = "Today"
    if "active_topic_view" not in st.session_state:
        st.session_state["active_topic_view"] = "My Chosen Topics"
    if "search_box_val" not in st.session_state:
        st.session_state["search_box_val"] = ""

    active_feeds = st.session_state["feeds"]
    active_keywords = prefs.get("keywords", [])
    chosen_topics = prefs.get("selected_topics", st.session_state.get("selected_topics", []))
    limit_per_feed = int(prefs.get("articles_per_feed", 22))

    bookmarks = user_profile.get("bookmarks", [])
    bookmarked_links = {b.get("link") for b in bookmarks}
    chosen_summary = ", ".join(chosen_topics) if chosen_topics else "All Topics"

    render_html(
        f"""
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:10px;">
            <div style="display:flex; align-items:center; gap:10px; flex-wrap:wrap;">
                <span style="font-size:24px;">📰</span>
                <span style="font-size:22px; font-weight:800; color:#ffffff;">Personalized News Hub</span>
                <span style="background:rgba(245,158,11,0.18); color:#fbbf24; border:1px solid rgba(245,158,11,0.4); padding:3px 10px; border-radius:999px; font-size:11.5px; font-weight:700;">
                    <span class="live-pulse-dot"></span> Topics: {html.escape(chosen_summary)}
                </span>
            </div>
        </div>
        """
    )

    s_in_col, s_btn_col, s_clr_col, top_topic_col, top_wiz_col, top_wel_col = st.columns(
        [1.8, 0.65, 0.5, 1.35, 0.9, 0.85], gap="small"
    )
    with s_in_col:
        typed_search = st.text_input(
            "Search News",
            placeholder="🔍 Type 'ai', 'stock', 'tech', 'space' & press Enter...",
            label_visibility="collapsed",
            key="hub_search_input_widget",
        )
    with s_btn_col:
        if st.button("🔍 Search", type="primary", use_container_width=True):
            st.session_state["search_box_val"] = typed_search.strip()
            _rerun_fragment()
    with s_clr_col:
        st.button(
            "✖ Clear",
            type="secondary",
            use_container_width=True,
            on_click=clear_search_callback,
        )

    active_search_query = typed_search.strip()
    st.session_state["search_box_val"] = active_search_query

    with top_topic_col:
        topic_dropdown_options = (
            ["My Chosen Topics"]
            + chosen_topics
            + [t for t in TOPIC_OPTIONS.keys() if t not in chosen_topics]
            + ["All News (Unfiltered)"]
        )
        if st.session_state["active_topic_view"] not in topic_dropdown_options:
            st.session_state["active_topic_view"] = "My Chosen Topics"

        selected_view = st.selectbox(
            "Choose News Category",
            options=topic_dropdown_options,
            index=topic_dropdown_options.index(st.session_state["active_topic_view"]),
            label_visibility="collapsed",
        )
        if selected_view != st.session_state["active_topic_view"]:
            st.session_state["active_topic_view"] = selected_view
            _rerun_fragment()

    with top_wiz_col:
        if st.button("✨ Change Topics", use_container_width=True):
            sync_topic_fill_box()
            navigate_to("onboard_topics")
            _rerun_full_app()

    with top_wel_col:
        if st.button("🏛️ Welcome", use_container_width=True):
            navigate_to("welcome_page")
            _rerun_full_app()

    tf_cols = st.columns(5, gap="small")
    timeframes = [
        ("Today", "🔥 Today's News"),
        ("This Week", "📅 This Week"),
        ("This Month", "🗓️ This Month"),
        ("Trending", "📈 Trending Now"),
        ("All Time", "⚡ All Latest"),
    ]
    for idx, (tf_key, tf_label) in enumerate(timeframes):
        with tf_cols[idx]:
            is_active_tf = st.session_state["active_timeframe"] == tf_key
            if st.button(
                f"✓ {tf_label}" if is_active_tf else tf_label,
                key=f"top_tf_btn_{tf_key}",
                type="primary" if is_active_tf else "secondary",
                use_container_width=True,
            ):
                st.session_state["active_timeframe"] = tf_key
                _rerun_fragment()

    current_view_mode = st.session_state["active_topic_view"]
    if chosen_topics:
        quick_items = ["My Chosen Topics"] + chosen_topics[:5]
        q_cols = st.columns(len(quick_items), gap="small")
        for q_idx, q_name in enumerate(quick_items):
            with q_cols[q_idx]:
                q_label = "🎯 All Chosen" if q_name == "My Chosen Topics" else f"{TOPIC_ICONS.get(q_name, '📌')} {q_name}"
                st.button(
                    q_label,
                    key=f"quick_pill_{q_idx}_{q_name}",
                    type="primary" if current_view_mode == q_name and not active_search_query else "secondary",
                    use_container_width=True,
                    on_click=switch_topic_view_callback,
                    args=(q_name,),
                )

    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)

    current_tf = st.session_state["active_timeframe"]
    feeds_key = tuple((f["name"], f["url"]) for f in active_feeds)
    master_topics = tuple(chosen_topics if chosen_topics else list(TOPIC_OPTIONS.keys())[:4])

    with st.spinner("Loading live news streams..."):
        unique_articles = get_master_articles_cached(
            feeds_key=feeds_key,
            topics_key=master_topics,
            limit_per_feed=limit_per_feed,
        )

    scored_personal = filter_and_score_articles(unique_articles, active_keywords)
    scored_map = {a["link"]: a for a in scored_personal}
    enriched_all = [
        scored_map.get(a["link"], {**a, "matched_keywords": [], "score": 0})
        for a in unique_articles
    ]

    ratio_pool = filter_by_timeframe(enriched_all, current_tf) or enriched_all

    if active_search_query:
        search_matches = filter_by_category_and_query(
            enriched_all, category="All", search_query=active_search_query
        )
        if len(search_matches) < 3:
            extra_articles = get_live_search_articles_cached(
                feeds_key=feeds_key,
                search_query=active_search_query,
                timeframe=current_tf,
                limit_per_feed=12,
            )
            combined = deduplicate_articles(enriched_all + extra_articles)
            search_matches = filter_by_category_and_query(
                combined, category="All", search_query=active_search_query
            )
        time_sliced = filter_by_timeframe(search_matches, current_tf)
        if not time_sliced and search_matches:
            time_sliced = search_matches
        active_filter_banner = f"🔍 Search Results for '{active_search_query}' in {current_tf}"
    else:
        if current_view_mode == "My Chosen Topics":
            base_articles = scored_personal if scored_personal else enriched_all
        elif current_view_mode == "All News (Unfiltered)":
            base_articles = enriched_all
        elif current_view_mode in CATEGORY_KEYWORDS:
            base_articles = filter_by_category_and_query(
                enriched_all, category=current_view_mode, search_query=""
            )
        else:
            base_articles = filter_by_category_and_query(
                enriched_all, category="All", search_query=current_view_mode
            )

        time_sliced = filter_by_timeframe(base_articles, current_tf)
        active_filter_banner = f"📌 Viewing: {current_tf}  •  Topic: {current_view_mode}"

    render_live_market_ticker_bar()

    final_articles, embedding_mode = get_fast_semantic_clusters(
        time_sliced, st.session_state.get("gemini_api_key", "")
    )
    active_filter_banner = f"{active_filter_banner}  •  🧠 {embedding_mode}"

    render_executive_bento_grid(final_articles, current_tf)

    # Circular Topic Ratio (Higher vs Lower) directly where you read news
    render_topic_ratio_circle_widget(ratio_pool, chosen_topics, current_view_mode)

    # Batch-preload Likes & Comments for all visible stories in ONE query
    visible_hashes = [make_article_hash(a.get("link") or a.get("title", "")) for a in final_articles]
    eng_cache = st.session_state.setdefault("engagements_cache", {})
    missing_hashes = [h for h in visible_hashes if h not in eng_cache]
    if missing_hashes:
        eng_cache.update(load_engagements_batch(missing_hashes))

    render_html(
        f"""
        <div style="display:flex; justify-content:space-between; align-items:center;
                    background:rgba(245,158,11,0.1); border:1px solid rgba(245,158,11,0.3);
                    border-radius:14px; padding:10px 16px; margin-bottom:14px; flex-wrap:wrap; gap:6px;">
            <span style="font-size:13.5px; font-weight:700; color:#fde68a;">
                {html.escape(active_filter_banner)}
            </span>
            <span style="font-size:13px; font-weight:800; color:#ffffff;">
                {len(final_articles)} Stories
            </span>
        </div>
        """
    )

    if not final_articles:
        st.info(
            "No stories matched that exact filter. Click '✖ Clear' or switch to 'All Latest' above."
        )
    else:
        for i, art in enumerate(final_articles):
            render_article_card(
                art,
                user_profile["identifier"],
                user_profile.get("full_name", "Reader"),
                bookmarked_links,
                "hub",
                i,
            )


def render_news_hub_page(user_profile: Dict) -> None:
    _render_news_hub_fragment()


# =============================================================================
# PUBLIC MEMBER SIGN IN, REGISTRATION & EMAIL OTP PASSWORD RESET
# =============================================================================
def render_login_page(current_page: str) -> None:
    render_html("<div style='height: 6px;'></div>")
    _, portal_col, _ = st.columns([0.9, 1.65, 0.9])

    with portal_col:
        with st.container(border=True):
            render_html(
                """
                <div class="portal-login-shell" style="text-align:center; padding: 6px 4px 12px 4px;">
                    <div class="anim-icon" style="display:inline-flex; align-items:center; justify-content:center; width:56px; height:56px; border-radius:16px; background:linear-gradient(135deg, #f59e0b, #ea580c); font-size:28px; margin-bottom:10px; box-shadow:0 10px 26px rgba(245,158,11,0.35);">
                        📰
                    </div>
                    <div style="font-size:11.5px; font-weight:800; letter-spacing:1.6px; color:#fbbf24; text-transform:uppercase; margin-bottom:4px;">
                        Personalized News Hub
                    </div>
                    <h2 class="serif-display portal-title" style="margin:0 0 6px 0; color:#ffffff; font-size:40px; font-weight:400; line-height:1.05;">
                        Welcome Back
                    </h2>
                    <p style="margin:0; color:#a8a29e; font-size:13.5px; line-height:1.45;">
                        AI-curated news, live market pulse, and voice briefings for everyone.
                    </p>
                </div>
                """
            )

            tab_signin, tab_register, tab_forgot = st.tabs(
                ["🔐 Sign In", "📝 Register", "🔑 Forgot Password"]
            )

            with tab_signin:
                with st.form("signin_form", clear_on_submit=False):
                    login_email = st.text_input("Email Address", placeholder="you@gmail.com")
                    login_password = st.text_input("Password", type="password", placeholder="Enter your password")
                    render_html(
                        f"""
                        <div class="attempt-pill attempt-safe">
                            <span>🛡️ Encrypted with bcrypt</span>
                            <span>{MAX_LOGIN_ATTEMPTS} tries allowed</span>
                        </div>
                        """
                    )
                    signin_clicked = st.form_submit_button("Sign In ➔", type="primary", use_container_width=True)

                if signin_clicked:
                    with st.spinner("Signing in..."):
                        result = authenticate_student(login_email, login_password)
                    if result["success"]:
                        user_prof = result["user"]
                        st.session_state["authenticated_user"] = user_prof
                        st.session_state["saved_user_name"] = user_prof.get("full_name", "")
                        sync_topic_fill_box()
                        navigate_to("onboard_topics")
                        _rerun_full_app()
                    elif result["locked"]:
                        st.error(f"🔒 {result['message']} Use the '🔑 Forgot Password' tab to reset.")
                    else:
                        st.error(f"⚠️ {result['message']}")

            with tab_register:
                with st.form("register_form", clear_on_submit=False):
                    reg_name = st.text_input("Full Name", placeholder="e.g., Alex Sharma")
                    reg_email = st.text_input("Email Address", placeholder="you@gmail.com")
                    reg_pass = st.text_input("Create Password (min 8 characters)", type="password", placeholder="••••••••")
                    reg_pass_confirm = st.text_input("Confirm Password", type="password", placeholder="••••••••")
                    register_clicked = st.form_submit_button("Create Account ➔", type="primary", use_container_width=True)

                if register_clicked:
                    if reg_pass != reg_pass_confirm:
                        st.error("⚠️ Passwords do not match.")
                    else:
                        with st.spinner("Creating your account..."):
                            ok, msg, new_prof = register_student_account(
                                email=reg_email,
                                password=reg_pass,
                                full_name=reg_name,
                                roll_number="",
                            )
                        if ok and new_prof:
                            st.success("✅ Account created! Password encrypted with bcrypt.")
                            st.session_state["authenticated_user"] = new_prof
                            st.session_state["saved_user_name"] = new_prof.get("full_name", "")
                            sync_topic_fill_box()
                            navigate_to("onboard_topics")
                            _rerun_full_app()
                        else:
                            st.error(f"⚠️ {msg}")

            with tab_forgot:
                st.caption("Enter your registered email to receive a 6-digit OTP.")
                with st.form("otp_request_form", clear_on_submit=False):
                    fp_email = st.text_input(
                        "Registered Email Address",
                        value=st.session_state.get("fp_target_email", ""),
                        placeholder="you@gmail.com",
                    )
                    send_otp_clicked = st.form_submit_button("📧 Send 6-Digit OTP", type="primary", use_container_width=True)

                if send_otp_clicked:
                    with st.spinner("Sending OTP to your email..."):
                        ok_send, send_msg = request_password_reset_otp(fp_email)
                    if ok_send:
                        st.session_state["fp_target_email"] = fp_email.strip().lower()
                        st.session_state["fp_otp_sent"] = True
                        st.success(f"✅ {send_msg}")
                    else:
                        st.error(f"⚠️ {send_msg}")

                if st.session_state.get("fp_otp_sent"):
                    st.markdown("---")
                    st.caption("Enter the 6-digit OTP from your email and choose a new password.")
                    with st.form("otp_verify_form", clear_on_submit=True):
                        otp_input = st.text_input("6-Digit OTP", placeholder="123456", max_chars=6)
                        new_pw = st.text_input("New Password (min 8 characters)", type="password", placeholder="••••••••")
                        new_pw_confirm = st.text_input("Confirm New Password", type="password", placeholder="••••••••")
                        verify_clicked = st.form_submit_button("🔑 Verify OTP & Reset Password", type="primary", use_container_width=True)

                    if verify_clicked:
                        if new_pw != new_pw_confirm:
                            st.error("⚠️ New passwords do not match.")
                        else:
                            with st.spinner("Verifying OTP and updating password..."):
                                ok_reset, reset_msg = reset_password_with_otp(
                                    email=st.session_state.get("fp_target_email", ""),
                                    otp_code=otp_input,
                                    new_password=new_pw,
                                )
                            if ok_reset:
                                st.session_state["fp_otp_sent"] = False
                                st.success(f"✅ {reset_msg}")
                            else:
                                st.error(f"⚠️ {reset_msg}")

            render_html(
                f"""
                <div style="text-align:center; margin-top:14px; padding-top:10px; border-top:1px solid rgba(255,255,255,0.08); font-size:11.5px; color:#78716c;">
                    Passwords are hashed with <b>bcrypt</b> • Auto-locks for <b>{LOCKOUT_MINUTES} min</b> after <b>{MAX_LOGIN_ATTEMPTS}</b> failed tries
                </div>
                """
            )


def main() -> None:
    start_db_warmup_thread()
    inject_unified_theme_css()
    init_navigation_state()
    render_top_navigation_bar()

    current_page = get_current_page()

    if "authenticated_user" not in st.session_state and current_page != "login_modal":
        navigate_to("login_modal")
        current_page = "login_modal"

    if current_page == "login_modal":
        render_login_page(current_page)
    elif current_page == "onboard_name":
        render_onboard_name_page()
    elif current_page == "onboard_topics":
        render_onboard_topics_page()
    elif current_page == "welcome_page":
        render_welcome_showcase_page(st.session_state["authenticated_user"])
    elif current_page == "study_page":
        render_article_study_page(st.session_state["authenticated_user"])
    else:
        render_news_hub_page(st.session_state["authenticated_user"])


if __name__ == "__main__":
    main()