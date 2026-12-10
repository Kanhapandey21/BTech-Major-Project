# File: src/fetcher.py
"""
Multi-threaded RSS feed fetcher, trafilatura full-article text extractor,
in-app Study & Summary generator, and Interactive 'Ask This Article' AI Co-Pilot.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
import datetime
import html
import os
import re
import ssl
from typing import List, Dict, Any
import urllib.parse
import urllib.request
import feedparser

try:
    import trafilatura
except ImportError:
    trafilatura = None

try:
    from google import genai
except ImportError:
    genai = None

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)

TOPIC_SEARCH_QUERIES: Dict[str, str] = {
    "AI & Machine Learning": '(AI OR "Artificial Intelligence" OR OpenAI OR Gemini OR "Machine Learning" OR LLM)',
    "Tech & Software": '(Technology OR Software OR Python OR Cloud OR Nvidia OR Apple OR Google OR Microsoft)',
    "Stock Market": '("Stock Market" OR Sensex OR Nifty OR Shares OR IPO OR Trading OR Wall Street)',
    "Business & Economy": '(Business OR Economy OR Corporate OR Revenue OR Banking OR RBI OR Finance)',
    "Startups & Funding": '(Startup OR Startups OR Venture OR Funding OR Unicorn OR Fintech OR SaaS)',
    "Gold & Commodities": '(Gold OR Silver OR Commodities OR Crude Oil OR Bullion OR Rupee)',
    "Science & Space": '(ISRO OR NASA OR Space OR Science OR Satellite OR Quantum OR Discovery)',
    "India & Global": '(India OR Global Economy OR Geopolitics OR World News OR Policy)',
}


def fetch_url_bytes(url: str, timeout: int = 7) -> bytes:
    """Fetches raw bytes from a URL with SSL fallback protection."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            return response.read()
    except Exception:
        unverified_ctx = ssl._create_unverified_context()
        with urllib.request.urlopen(req, timeout=timeout, context=unverified_ctx) as response:
             return response.read()


def clean_html(raw_html: str) -> str:
    """Strips HTML tags, script/style blocks, and normalizes whitespace."""
    if not raw_html:
        return ""
    clean_text = re.sub(
        r"<(script|style)[^>]*>.*?</\1>", " ", raw_html, flags=re.DOTALL | re.IGNORECASE
    )
    clean_text = re.sub(r"<[^>]+>", " ", clean_text)
    clean_text = html.unescape(clean_text)
    return " ".join(clean_text.split())


def estimate_reading_time(text: str) -> str:
    """Estimates reading time based on word count."""
    words = len(text.split()) if text else 0
    minutes = max(1, round(words / 180))
    return f"{minutes} min read"


def detect_headline_sentiment(text: str) -> str:
    """Lightweight keyword sentiment tagger for news cards."""
    lower = text.lower() if text else ""
    positive_words = (
        "surge", "rally", "gain", "launch", "breakthrough", "growth",
        "profit", "record", "high", "boost", "win", "upgrade", "bull", "innovation"
    )
    negative_words = (
        "crash", "drop", "fall", "loss", "ban", "hack", "arrest",
        "lawsuit", "crisis", "cut", "layoff", "warn", "bear", "risk", "vulnerability"
    )
    if any(w in lower for w in positive_words):
        return "🟢 Bullish / Positive Impact"
    if any(w in lower for w in negative_words):
        return "🔴 Alert / Risk Signal"
    return "🔵 Core Industry & Tech Update"


def compute_viral_trend_score(text: str) -> int:
    """Calculates a viral impact score so 'Trending Now' ranks high-velocity stories."""
    lower = text.lower() if text else ""
    viral_terms = (
        "breakthrough", "record", "surge", "crash", "launch", "billion",
        "million", "ipo", "exclusive", "breaking", "first", "major",
        "ai", "openai", "gold", "sensex", "nifty", "india", "global", "new"
    )
    score = 0
    for term in viral_terms:
        if term in lower:
            score += 2
    return score


def build_dynamic_timeframe_feeds(
    base_feeds: List[Dict[str, Any]],
    selected_topics: List[str],
    timeframe: str = "Today",
    search_query: str = "",
) -> List[Dict[str, str]]:
    """
    Builds a rich list of RSS feeds tailored to the active timeframe
    ('Today', 'This Week', 'This Month', 'Trending', 'All Time') and user's topics.
    """
    today = datetime.date.today()
    yesterday = (today - datetime.timedelta(days=1)).strftime("%Y-%m-%d")
    seven_days_ago = (today - datetime.timedelta(days=7)).strftime("%Y-%m-%d")
    eight_days_ago = (today - datetime.timedelta(days=8)).strftime("%Y-%m-%d")
    thirty_days_ago = (today - datetime.timedelta(days=30)).strftime("%Y-%m-%d")

    topics_to_use = (
        selected_topics
        if selected_topics
        else ["AI & Machine Learning", "Stock Market", "Business & Economy"]
    )
    dynamic_feeds: List[Dict[str, str]] = []

    if search_query and search_query.strip():
        q_raw = search_query.strip()
        if timeframe == "Today":
            time_op = "when:1d"
        elif timeframe == "This Week":
            time_op = f"after:{seven_days_ago} before:{yesterday}"
        elif timeframe == "This Month":
            time_op = f"after:{thirty_days_ago} before:{eight_days_ago}"
        elif timeframe == "Trending":
            time_op = "(surge OR record OR launch OR breaking OR major) when:3d"
        else:
            time_op = "when:7d"

        encoded_q = urllib.parse.quote(f"{q_raw} {time_op}")
        dynamic_feeds.append(
            {
                "name": f"Global Search: {q_raw.title()} ({timeframe})",
                "url": f"https://news.google.com/rss/search?q={encoded_q}&hl=en-IN&gl=IN&ceid=IN:en",
            }
        )

    for topic in topics_to_use[:5]:
        base_q = TOPIC_SEARCH_QUERIES.get(topic, f'"{topic}"')
        if timeframe == "Today":
            full_q = f"{base_q} when:1d"
            feed_label = f"{topic} • Today"
        elif timeframe == "This Week":
            full_q = f"{base_q} after:{seven_days_ago} before:{yesterday}"
            feed_label = f"{topic} • This Week"
        elif timeframe == "This Month":
            full_q = f"{base_q} after:{thirty_days_ago} before:{eight_days_ago}"
            feed_label = f"{topic} • This Month"
        elif timeframe == "Trending":
            full_q = f"{base_q} (breakthrough OR surge OR record OR launch OR billion OR rally) when:3d"
            feed_label = f"🔥 Trending: {topic}"
        else:
            full_q = f"{base_q} when:14d"
            feed_label = f"{topic} • Latest"

        encoded = urllib.parse.quote(full_q)
        dynamic_feeds.append(
            {
                "name": feed_label,
                "url": f"https://news.google.com/rss/search?q={encoded}&hl=en-IN&gl=IN&ceid=IN:en",
            }
        )

    if timeframe == "Trending":
        dynamic_feeds.extend(
            [
                {
                    "name": "Google News • Top Trending India & World",
                    "url": "https://news.google.com/rss?hl=en-IN&gl=IN&ceid=IN:en",
                },
                {
                    "name": "Trending Tech & AI Headlines",
                    "url": "https://news.google.com/rss/headlines/section/topic/TECHNOLOGY?hl=en-IN&gl=IN&ceid=IN:en",
                },
                {
                    "name": "Trending Business & Markets",
                    "url": "https://news.google.com/rss/headlines/section/topic/BUSINESS?hl=en-IN&gl=IN&ceid=IN:en",
                },
            ]
        )
    elif timeframe in ("Today", "All Time"):
        for bf in base_feeds:
            dynamic_feeds.append(bf)

    return dynamic_feeds


def split_into_sentences(text: str) -> List[str]:
    """Splits clean text into meaningful sentences for summarization and highlights."""
    if not text:
        return []
    raw_parts = re.split(r"(?<=[.!?])\s+", text.strip())
    sentences = []
    for part in raw_parts:
        cleaned = part.strip()
        if len(cleaned) >= 25 and cleaned not in sentences:
            sentences.append(cleaned)
    return sentences


def build_article_study_guide(
    article: Dict[str, Any], extra_paragraphs: List[str] = None
) -> Dict[str, Any]:
    """Generates a comprehensive in-app Study & Summary package for an article."""
    title = article.get("title", "Untitled Story").strip()
    rss_summary = article.get("summary", "").strip()
    source = article.get("source", "Verified Publisher")
    related_sources = article.get("related_sources", [])

    combined_paragraphs = []
    if rss_summary and rss_summary != "No summary available.":
        combined_paragraphs.append(rss_summary)
    if extra_paragraphs:
        for p in extra_paragraphs:
            if p not in combined_paragraphs:
                combined_paragraphs.append(p)

    # Synthesize multi-source perspectives if clustered
    if len(related_sources) > 1:
        other_pubs = ", ".join([r.get("source", "") for r in related_sources[1:4]])
        cluster_note = (
            f"Multi-Source Verification: This event is actively covered across {len(related_sources)} "
            f"sources including {source} and {other_pubs}."
        )
        combined_paragraphs.append(cluster_note)

    full_text = " ".join(combined_paragraphs).strip()
    sentences = split_into_sentences(full_text)

    if len(sentences) >= 3:
        exec_summary = " ".join(sentences[:3])
    elif full_text and rss_summary != "No summary available.":
        exec_summary = (
            f"{title}. {full_text} This dispatch from {source} outlines key developments "
            f"and operational updates impacting the sector."
        )
    else:
        exec_summary = (
            f"{title} — Reported by {source}. This dispatch highlights a significant development "
            f"in {source}'s coverage. Review the important highlights and key concepts below for quick study."
        )

    highlights: List[str] = [f"Core Headline Focus: {title}"]

    for sent in sentences[:5]:
        if sent.lower() not in title.lower() and len(highlights) < 5:
            highlights.append(sent)

    if len(highlights) == 1 and rss_summary and rss_summary != "No summary available.":
        highlights.append(rss_summary)

    matched_kws = article.get("matched_keywords", [])
    if matched_kws:
        highlights.append(
            f"Domain Relevance: Directly intersects with your tracked topics ({', '.join(matched_kws)})."
        )
    if len(related_sources) > 1:
        highlights.append(
            f"Cross-Publisher Consensus: Corroborated by {len(related_sources)} independent news outlets."
        )
    highlights.append(
        f"Source & Verification: Published by {source} ({article.get('published', 'Recent')}) "
        f"with a {article.get('sentiment', '🔵 Core Update')} signal."
    )

    words = re.findall(r"\b[A-Z][A-Za-z0-9+-]{2,}\b", f"{title} {full_text}")
    stop_caps = {
        "The", "This", "That", "With", "From", "After", "Before",
        "Under", "Over", "Into", "What", "When", "Where", "Why", "How", "For", "And", "But", "Click", "Study"
    }
    key_terms: List[str] = []
    for kw in matched_kws:
        if kw not in key_terms:
            key_terms.append(kw)
    for w in words:
        if w not in stop_caps and w not in key_terms and len(key_terms) < 8:
            key_terms.append(w)

    return {
        "executive_summary": exec_summary,
        "important_highlights": highlights,
        "detailed_paragraphs": combined_paragraphs[:7] if combined_paragraphs else [exec_summary],
        "key_terms": key_terms if key_terms else ["Technology", "Market Intelligence", "Industry Update"],
        "sentiment": article.get("sentiment", detect_headline_sentiment(f"{title} {full_text}")),
        "read_time": estimate_reading_time(full_text or title),
    }


def fetch_article_study_details(article: Dict[str, Any], timeout: int = 6) -> Dict[str, Any]:
    """
    Uses `trafilatura` (when installed) to extract 100% clean, ad-free full article
    paragraphs in the background, falling back to regex <p> extraction.
    """
    url = article.get("link", "").strip()
    extracted_paragraphs: List[str] = []

    if url.startswith(("http://", "https://")):
        # 1. Try trafilatura clean extraction first
        if trafilatura is not None:
            try:
                downloaded = trafilatura.fetch_url(url)
                if downloaded:
                    clean_body = trafilatura.extract(
                        downloaded,
                        include_comments=False,
                        include_tables=False,
                        no_fallback=False,
                    )
                    if clean_body:
                        for para in clean_body.splitlines():
                            p_clean = para.strip()
                            if len(p_clean) > 75:
                                extracted_paragraphs.append(p_clean)
                                if len(extracted_paragraphs) >= 7:
                                    break
            except Exception:
                pass

        # 2. Fallback to raw HTML <p> extraction if trafilatura returned nothing
        if not extracted_paragraphs:
            try:
                raw_bytes = fetch_url_bytes(url, timeout=timeout)
                raw_html = raw_bytes.decode("utf-8", errors="ignore")
                p_matches = re.findall(
                    r"<p[^>]*>(.*?)</p>", raw_html, flags=re.DOTALL | re.IGNORECASE
                )
                for raw_p in p_matches:
                    cleaned_p = clean_html(raw_p)
                    if len(cleaned_p) > 80 and not any(
                        skip in cleaned_p.lower()
                        for skip in (
                            "cookie", "privacy policy", "all rights reserved",
                            "subscribe to", "sign up for", "terms of use"
                        )
                    ):
                        extracted_paragraphs.append(cleaned_p)
                        if len(extracted_paragraphs) >= 6:
                            break
            except Exception:
                pass

    return build_article_study_guide(article, extra_paragraphs=extracted_paragraphs)


def ask_article_copilot(
    question: str,
    article: Dict[str, Any],
    study_data: Dict[str, Any],
    api_key: str = "",
) -> str:
    """
    Phase 3 Upgrade: Interactive 'Ask This Article' AI Co-Pilot.
    If a Gemini API key is configured (via UI or GEMINI_API_KEY env var), queries
    gemini-2.5-flash for a tailored answer. Otherwise, uses a built-in Local
    Analytical Co-Pilot so the feature works 100% free & offline out of the box!
    """
    clean_q = (question or "").strip()
    if not clean_q:
        return "Please enter a question about this article."

    title = article.get("title", "Untitled Story")
    source = article.get("source", "Verified Publisher")
    exec_sum = study_data.get("executive_summary", "")
    highlights = study_data.get("important_highlights", [])
    paragraphs = study_data.get("detailed_paragraphs", [])
    key_terms = study_data.get("key_terms", [])
    sentiment = study_data.get("sentiment", "🔵 Core Update")

    context_blob = (
        f"Title: {title}\nPublisher: {source}\nSentiment: {sentiment}\n"
        f"Executive Summary: {exec_sum}\n"
        f"Highlights:\n- " + "\n- ".join(highlights) + "\n"
        f"Details:\n" + "\n".join(paragraphs)
    )

    active_key = (api_key or os.environ.get("GEMINI_API_KEY", "")).strip()
    if active_key and genai is not None:
        try:
            client = genai.Client(api_key=active_key)
            prompt = (
                "You are an expert AI, Software Engineering, and Financial Market tutor. "
                "Answer the user's question concisely and clearly using bullet points based "
                "on the following news article context:\n\n"
                f"{context_blob}\n\nUser Question: {clean_q}"
            )
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
            )
            if response and getattr(response, "text", None):
                return response.text.strip()
        except Exception as exc:
            print(f"[INFO] Falling back to Local Analytical Co-Pilot: {exc}")

    # Built-in Local Analytical Co-Pilot (Zero API Key Required)
    q_low = clean_q.lower()
    entities_str = ", ".join(key_terms[:5])

    if any(w in q_low for w in ("exam", "interview", "point", "takeaway", "summary", "summarize", "bullet")):
        return (
            f"**🎯 3-Point Exam & Interview Breakdown for:** *\"{title}\"*\n\n"
            f"1. **Core Thesis:** {exec_sum}\n"
            f"2. **Key Technical / Market Entities:** Focus on **{entities_str}** and how they drive this development reported by *{source}*.\n"
            f"3. **Strategic Signal ({sentiment}):** {highlights[1] if len(highlights) > 1 else highlights[0]}"
        )

    if any(w in q_low for w in ("market", "stock", "invest", "financial", "risk", "impact", "business")):
        return (
            f"**📈 Market & Sector Impact Analysis:**\n\n"
            f"- **Sentiment Classification:** `{sentiment}`\n"
            f"- **Primary Catalyst:** *{title}* ({source}) signals active movement around **{entities_str}**.\n"
            f"- **Risk vs. Opportunity:** {exec_sum}\n"
            f"- **What to Watch Next:** Track follow-up announcements or quarterly disclosures involving **{key_terms[0] if key_terms else 'the sector'}**."
        )

    if any(w in q_low for w in ("simple", "explain", "eli5", "beginner", "easy", "how", "what")):
        return (
            f"**💡 Simple Conceptual Explanation:**\n\n"
            f"- **In Plain English:** This story from *{source}* is about **{title}**.\n"
            f"- **Why It Matters:** {exec_sum}\n"
            f"- **Core Building Blocks:** The main concepts involved are **{entities_str}**. "
            f"In short, it represents a **{sentiment}** development for anyone following this space."
        )

    return (
        f"**🤖 Co-Pilot Analysis on *\"{clean_q}\"*:**\n\n"
        f"- **Direct Context from {source}:** {exec_sum}\n"
        f"- **Key Highlight:** {highlights[1] if len(highlights) > 1 else highlights[0]}\n"
        f"- **Connected Entities:** `{entities_str}` ({sentiment})"
    )


def fetch_single_feed(
    feed_name: str, feed_url: str, limit: int = 22, timeout: int = 7
) -> List[Dict[str, Any]]:
    """Fetches and parses a single RSS feed URL with publisher attribution cleanup."""
    parsed_feed = None
    if feed_url.startswith(("http://", "https://")):
        try:
            raw_bytes = fetch_url_bytes(feed_url, timeout=timeout)
            parsed_feed = feedparser.parse(raw_bytes)
        except Exception as exc:
            print(f"[WARNING] Network fetch failed for '{feed_name}': {exc}")
            return []
    else:
        try:
            parsed_feed = feedparser.parse(feed_url)
        except Exception:
            return []

    entries = getattr(parsed_feed, "entries", [])
    if not entries:
        return []

    articles: List[Dict[str, Any]] = []
    for entry in entries[:limit]:
        raw_title = clean_html(entry.get("title", "Untitled Article"))
        link = entry.get("link", "").strip()
        published = entry.get("published", entry.get("updated", "Recent"))

        publisher = feed_name
        title = raw_title
        if " - " in raw_title:
            parts = raw_title.rsplit(" - ", 1)
            if len(parts[1]) < 35:
                title = parts[0].strip()
                publisher = f"{parts[1].strip()} ({feed_name.split('•')[0].strip()})"

        content_list = entry.get("content", [])
        raw_content = content_list[0].get("value", "") if content_list else ""
        raw_summary = raw_content or entry.get("summary", entry.get("description", ""))
        summary = clean_html(raw_summary)

        if not link:
            continue

        if not summary or summary.lower() == "comments" or summary.startswith(title[:30]):
            summary = (
                f"Verified dispatch reported by {publisher}: '{title}'. "
                f"Click '📖 Study & Summarize' for the executive breakdown, key entities, and AI Q&A."
            )

        combined_text = f"{title} {summary}"
        articles.append(
            {
                "title": title,
                "link": link,
                "published": published,
                "summary": summary,
                "source": publisher,
                "read_time": estimate_reading_time(combined_text),
                "sentiment": detect_headline_sentiment(combined_text),
                "trend_score": compute_viral_trend_score(combined_text),
            }
        )

    return articles


def fetch_all_feeds(
    feeds: List[Dict[str, Any]], limit_per_feed: int = 22
) -> List[Dict[str, Any]]:
    """Fetches all RSS feeds concurrently using a thread pool."""
    if not feeds:
        return []

    valid_feeds = [
        (idx, f.get("name", "Unknown Source"), f.get("url", "").strip())
        for idx, f in enumerate(feeds)
        if f.get("url", "").strip()
    ]
    if not valid_feeds:
        return []

    results_by_index: Dict[int, List[Dict[str, Any]]] = {}
    max_workers = min(12, len(valid_feeds))

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_idx = {
            executor.submit(
                fetch_single_feed, name, url, limit_per_feed
            ): idx
            for idx, name, url in valid_feeds
        }
        for future in as_completed(future_to_idx):
            idx = future_to_idx[future]
            try:
                results_by_index[idx] = future.result()
            except Exception:
                results_by_index[idx] = []

    all_articles: List[Dict[str, Any]] = []
    for idx in sorted(results_by_index.keys()):
        all_articles.extend(results_by_index[idx])

    return all_articles