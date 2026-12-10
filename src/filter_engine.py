# File: src/filter_engine.py
"""
Personalization engine with Distinct Timeframe Bucketing, Smart Field Search,
Multi-Source Story Clustering, and Apple Bento Executive Briefing Metrics.
"""

from collections import Counter
import datetime
from email.utils import parsedate_to_datetime
import json
import os
import re
from typing import List, Dict, Any

CATEGORY_KEYWORDS: Dict[str, List[str]] = {
    "All": [],
    "AI & Machine Learning": [
        "ai", "artificial intelligence", "machine learning", "openai", "llm",
        "neural", "deepmind", "chatgpt", "gemini", "model", "agent", "gpu",
        "anthropic", "claude", "mistral", "copilot", "automation", "robotics", "nvidia"
    ],
    "Tech & Software": [
        "python", "software", "tech", "technology", "cloud", "chip", "data",
        "cyber", "robot", "code", "developer", "openbsd", "linux", "apple",
        "google", "microsoft", "nvidia", "semiconductor", "app", "browser"
    ],
    "Stock Market": [
        "market", "markets", "stock", "stocks", "sensex", "nifty",
        "trading", "shares", "invest", "investor", "fund", "ipo", "wall street",
        "nasdaq", "dividend", "bull", "bear", "equity", "portfolio", "bse", "nse"
    ],
    "Business & Economy": [
        "business", "economy", "company", "corporate", "revenue", "profit",
        "industry", "trade", "ceo", "retail", "tax", "finance", "deal", "export",
        "bank", "gdp", "inflation", "rbi", "enterprise"
    ],
    "Startups & Funding": [
        "startup", "startups", "founder", "venture", "funding", "unicorn",
        "seed", "launch", "entrepreneur", "saas", "fintech", "yc", "valuation", "series"
    ],
    "Gold & Commodities": [
        "gold", "silver", "commodity", "commodities", "rupee", "oil", "crude",
        "metal", "bullion", "mcx", "jewellery"
    ],
    "Science & Space": [
        "space", "isro", "nasa", "science", "satellite", "rocket", "cern",
        "physics", "research", "astronomy", "quantum", "biology", "discovery"
    ],
    "India & Global": [
        "india", "indian", "global", "world", "policy", "government", "delhi",
        "mumbai", "ministry", "geopolitics", "international"
    ],
}

SEARCH_FIELD_ALIASES: Dict[str, List[str]] = {
    "ai": CATEGORY_KEYWORDS["AI & Machine Learning"],
    "artificial intelligence": CATEGORY_KEYWORDS["AI & Machine Learning"],
    "ml": CATEGORY_KEYWORDS["AI & Machine Learning"],
    "machine learning": CATEGORY_KEYWORDS["AI & Machine Learning"],
    "tech": CATEGORY_KEYWORDS["Tech & Software"],
    "technology": CATEGORY_KEYWORDS["Tech & Software"],
    "software": CATEGORY_KEYWORDS["Tech & Software"],
    "stock": CATEGORY_KEYWORDS["Stock Market"],
    "stocks": CATEGORY_KEYWORDS["Stock Market"],
    "market": CATEGORY_KEYWORDS["Stock Market"],
    "share": CATEGORY_KEYWORDS["Stock Market"],
    "business": CATEGORY_KEYWORDS["Business & Economy"],
    "economy": CATEGORY_KEYWORDS["Business & Economy"],
    "startup": CATEGORY_KEYWORDS["Startups & Funding"],
    "startups": CATEGORY_KEYWORDS["Startups & Funding"],
    "gold": CATEGORY_KEYWORDS["Gold & Commodities"],
    "silver": CATEGORY_KEYWORDS["Gold & Commodities"],
    "space": CATEGORY_KEYWORDS["Science & Space"],
    "science": CATEGORY_KEYWORDS["Science & Space"],
    "india": CATEGORY_KEYWORDS["India & Global"],
}

STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "into", "over",
    "after", "before", "under", "about", "amid", "says", "said", "will",
    "new", "how", "why", "what", "when", "where", "who", "are", "was",
    "were", "has", "have", "had", "not", "but", "you", "your", "can",
    "its", "out", "more", "than", "top", "news", "report", "update", "today"
}


def load_preferences(filepath: str = "config/preferences.json") -> Dict[str, Any]:
    """Loads user keywords, selected topics, and RSS feed URLs from JSON."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Configuration file not found at: {filepath}")

    with open(filepath, "r", encoding="utf-8") as file:
        data = json.load(file)

    return {
        "keywords": data.get("keywords", []),
        "selected_topics": data.get("selected_topics", []),
        "feeds": data.get("feeds", []),
        "articles_per_feed": data.get("articles_per_feed", 22),
    }


def save_preferences(
    preferences: Dict[str, Any], filepath: str = "config/preferences.json"
) -> None:
    """Saves updated user preferences and selected topics back to JSON."""
    directory = os.path.dirname(filepath)
    if directory:
        os.makedirs(directory, exist_ok=True)

    clean_data = {
        "keywords": [
            str(k).strip() for k in preferences.get("keywords", []) if str(k).strip()
        ],
        "selected_topics": [
            str(t).strip()
            for t in preferences.get("selected_topics", [])
            if str(t).strip()
        ],
        "feeds": preferences.get("feeds", []),
        "articles_per_feed": int(preferences.get("articles_per_feed", 22)),
    }

    with open(filepath, "w", encoding="utf-8") as file:
        json.dump(clean_data, file, indent=2)


def deduplicate_articles(articles: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Removes exact duplicate articles based on their URL link and normalized title."""
    seen_links = set()
    seen_titles = set()
    unique_articles = []

    for article in articles:
        link = article.get("link", "").strip()
        norm_title = re.sub(r"\W+", "", article.get("title", "").lower())[:60]
        if link and link not in seen_links and norm_title not in seen_titles:
            seen_links.add(link)
            if norm_title:
                seen_titles.add(norm_title)
            unique_articles.append(article)

    return unique_articles


def _extract_title_tokens(title: str) -> set:
    """Extracts significant content words from a headline for story clustering."""
    words = re.findall(r"[a-z0-9]+", (title or "").lower())
    return {w for w in words if len(w) >= 3 and w not in STOPWORDS}


def cluster_similar_articles(articles: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Phase 2 Upgrade: Multi-Source Story Clustering (Google News 'Full Coverage' style).
    Groups articles covering the same breaking event into a single lead card with
    `cluster_size` and `related_sources` attached.
    """
    if not articles:
        return []

    clusters: List[Dict[str, Any]] = []
    cluster_token_sets: List[set] = []

    for art in articles:
        tokens = _extract_title_tokens(art.get("title", ""))
        matched_idx = -1

        if len(tokens) >= 2:
            for idx, existing_tokens in enumerate(cluster_token_sets):
                overlap = len(tokens & existing_tokens)
                min_len = min(len(tokens), len(existing_tokens))
                if overlap >= 3 or (min_len >= 3 and (overlap / min_len) >= 0.55):
                    matched_idx = idx
                    break

        source_entry = {
            "title": art.get("title", ""),
            "source": art.get("source", "Publisher"),
            "link": art.get("link", ""),
            "published": art.get("published", "Recent"),
        }

        if matched_idx >= 0:
            lead = clusters[matched_idx]
            existing_sources = {r["source"] for r in lead["related_sources"]}
            if source_entry["source"] not in existing_sources:
                lead["related_sources"].append(source_entry)
                lead["cluster_size"] = len(lead["related_sources"])
                lead["trend_score"] = lead.get("trend_score", 0) + 2
            cluster_token_sets[matched_idx] |= tokens
        else:
            cloned = dict(art)
            cloned["related_sources"] = [source_entry]
            cloned["cluster_size"] = 1
            clusters.append(cloned)
            cluster_token_sets.append(tokens)

    return clusters


def compute_bento_briefing_metrics(articles: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Phase 1 Upgrade: Computes real-time metrics for the Apple-style Morning
    Executive Briefing Bento Grid (Top Lead Story, Sentiment Meter %, Top Entities).
    """
    if not articles:
        return {
            "top_story": None,
            "bullish_pct": 50,
            "neutral_pct": 40,
            "alert_pct": 10,
            "bullish_count": 0,
            "alert_count": 0,
            "multi_source_count": 0,
            "top_entities": ["AI", "Markets", "Technology"],
        }

    total = len(articles)
    bullish = sum(1 for a in articles if "Bullish" in a.get("sentiment", ""))
    alert = sum(1 for a in articles if "Alert" in a.get("sentiment", ""))
    neutral = max(0, total - bullish - alert)

    bullish_pct = round((bullish / total) * 100)
    alert_pct = round((alert / total) * 100)
    neutral_pct = max(0, 100 - bullish_pct - alert_pct)

    ranked = sorted(
        articles,
        key=lambda x: (x.get("cluster_size", 1) * 3 + x.get("score", 0) * 2 + x.get("trend_score", 0)),
        reverse=True,
    )
    top_story = ranked[0] if ranked else articles[0]
    multi_source_count = sum(1 for a in articles if a.get("cluster_size", 1) > 1)

    entity_counter: Counter = Counter()
    stop_caps = {
        "The", "This", "That", "With", "From", "After", "Before", "Under",
        "Over", "Into", "What", "When", "Where", "Why", "How", "For", "And",
        "But", "New", "Top", "India", "News", "Says", "Will"
    }
    for art in articles[:40]:
        for kw in art.get("matched_keywords", []):
            entity_counter[kw] += 2
        caps = re.findall(r"\b[A-Z][A-Za-z0-9]{2,}\b", art.get("title", ""))
        for c in caps:
            if c not in stop_caps:
                entity_counter[c] += 1

    top_entities = [item[0] for item in entity_counter.most_common(6)] or [
        "AI", "Markets", "Startups", "Gold"
    ]

    return {
        "top_story": top_story,
        "bullish_pct": bullish_pct,
        "neutral_pct": neutral_pct,
        "alert_pct": alert_pct,
        "bullish_count": bullish,
        "alert_count": alert,
        "multi_source_count": multi_source_count,
        "top_entities": top_entities,
    }


def find_matching_keywords(text: str, keywords: List[str]) -> List[str]:
    """Returns a list of keywords that appear as whole words/phrases in the text."""
    if not text or not keywords:
        return []

    matched = []
    for keyword in keywords:
        clean_kw = keyword.strip()
        if not clean_kw:
            continue
        pattern = rf"\b{re.escape(clean_kw)}\b"
        if re.search(pattern, text, flags=re.IGNORECASE):
            matched.append(clean_kw)

    return matched


def filter_and_score_articles(
    articles: List[Dict[str, Any]], keywords: List[str]
) -> List[Dict[str, Any]]:
    """
    Deduplicates articles, checks titles/summaries/sources for keyword matches,
    attaches matched_keywords and score, and sorts by relevance score.
    """
    unique_articles = deduplicate_articles(articles)

    clean_keywords = [k.strip() for k in keywords if k.strip()]
    if not clean_keywords:
        results = []
        for article in unique_articles:
            copied = dict(article)
            copied["matched_keywords"] = []
            copied["score"] = 0
            results.append(copied)
        return results

    personalized_articles = []
    for article in unique_articles:
        searchable_text = (
            f"{article.get('title', '')} {article.get('summary', '')} {article.get('source', '')}"
        )
        matches = find_matching_keywords(searchable_text, clean_keywords)

        if matches:
            enriched_article = dict(article)
            enriched_article["matched_keywords"] = matches
            enriched_article["score"] = len(matches)
            personalized_articles.append(enriched_article)

    personalized_articles.sort(key=lambda item: item["score"], reverse=True)
    return personalized_articles


def _get_article_age_days(article: Dict[str, Any], now: datetime.datetime) -> float:
    """Parses the article's publication date and returns its age in days."""
    pub_str = article.get("published", "")
    try:
        pub_dt = parsedate_to_datetime(pub_str)
        if pub_dt.tzinfo is None:
            pub_dt = pub_dt.replace(tzinfo=datetime.timezone.utc)
        return max(0.0, (now - pub_dt).total_seconds() / 86400.0)
    except Exception:
        return -1.0


def filter_by_timeframe(
    articles: List[Dict[str, Any]], timeframe: str
) -> List[Dict[str, Any]]:
    """Separates articles into distinct timeframe views."""
    if not articles:
        return []

    now = datetime.datetime.now(datetime.timezone.utc)

    if timeframe == "Trending":
        return sorted(
            articles,
            key=lambda a: (
                a.get("cluster_size", 1) * 3
                + a.get("trend_score", 0) * 2
                + a.get("score", 0),
                -_get_article_age_days(a, now) if _get_article_age_days(a, now) >= 0 else 0,
            ),
            reverse=True,
        )

    if timeframe == "All Time":
        return articles

    today_bucket = []
    week_bucket = []
    month_bucket = []

    for art in articles:
        age = _get_article_age_days(art, now)
        if age < 0:
            today_bucket.append((0.5, art))
            week_bucket.append((3.0, art))
            month_bucket.append((15.0, art))
        else:
            if age <= 1.6:
                today_bucket.append((age, art))
            if 1.0 <= age <= 8.5:
                week_bucket.append((age, art))
            if 6.5 <= age <= 35.0:
                month_bucket.append((age, art))

    if timeframe == "Today":
        today_bucket.sort(key=lambda x: x[0])
        res = [item[1] for item in today_bucket]
        return res if res else articles

    if timeframe == "This Week":
        week_bucket.sort(key=lambda x: x[0])
        res = [item[1] for item in week_bucket]
        return res if res else articles

    if timeframe == "This Month":
        month_bucket.sort(key=lambda x: x[0])
        res = [item[1] for item in month_bucket]
        return res if res else articles

    return articles


def _article_matches_term(blob: str, term: str) -> bool:
    """Word-boundary match for short terms ('ai') and substring match for longer terms."""
    clean_t = term.strip().lower()
    if not clean_t:
        return False
    if len(clean_t) <= 2:
        return bool(re.search(rf"\b{re.escape(clean_t)}\b", blob, flags=re.IGNORECASE))
    return clean_t in blob


def filter_by_category_and_query(
    articles: List[Dict[str, Any]],
    category: str = "All",
    search_query: str = "",
) -> List[Dict[str, Any]]:
    """Filters articles by topic category and/or smart field search query."""
    results = articles

    cat_terms = CATEGORY_KEYWORDS.get(category, [])
    if cat_terms:
        cat_filtered = []
        for art in results:
            blob = (
                f"{art.get('title', '')} {art.get('summary', '')} {art.get('source', '')}".lower()
            )
            if any(_article_matches_term(blob, term) for term in cat_terms):
                cat_filtered.append(art)
        results = cat_filtered

    if search_query and search_query.strip():
        q = search_query.strip().lower()
        expanded_terms = SEARCH_FIELD_ALIASES.get(q, [q])

        matched_search = []
        for art in results:
            blob = (
                f"{art.get('title', '')} {art.get('summary', '')} {art.get('source', '')}".lower()
            )
            if any(_article_matches_term(blob, term) for term in expanded_terms):
                matched_search.append(art)
        results = matched_search

    return results