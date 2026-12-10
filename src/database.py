# File: src/database.py
"""
Enterprise PostgreSQL + pgvector Data Access Layer:
- Pooled ACID transactions via psycopg_pool.ConnectionPool.
- Row-locked authentication & lockout checks (SELECT ... FOR UPDATE).
- Per-student preferences, deduplicated bookmarks, and transactional Reading Streaks.
- Hybrid Search combining PostgreSQL full-text (ts_rank) + pgvector HNSW cosine similarity.
"""
import atexit
from contextlib import contextmanager
import datetime
import hashlib
import json
import math
import os
import re
from typing import Any, Dict, Generator, List, Optional, Tuple

import threading
import time

_PG_HEALTH_CACHE = {"ts": 0.0, "ok": False, "checking": False}
_PG_POOL_LOCK = threading.Lock()


def get_pool():
    """Returns a fast-failing psycopg ConnectionPool so Neon never freezes UI clicks."""
    global _POOL
    if _POOL is not None:
        return _POOL
    if ConnectionPool is None:
        return None
    url = get_database_url()
    if not url:
        return None
    with _PG_POOL_LOCK:
        if _POOL is None:
            try:
                _POOL = ConnectionPool(
                    conninfo=url,
                    min_size=0,
                    max_size=5,
                    timeout=3.0,
                    max_idle=120.0,
                    reconnect_timeout=5.0,
                    kwargs={
                        "row_factory": dict_row,
                        "autocommit": True,
                        "connect_timeout": 3,
                    },
                    open=True,
                )
            except Exception:
                _POOL = None
    return _POOL


def _refresh_pg_health_bg() -> None:
    try:
        is_postgres_available(force_check=True)
    finally:
        _PG_HEALTH_CACHE["checking"] = False


def is_postgres_available(force_check: bool = False) -> bool:
    """Checks PostgreSQL availability with a 5-minute cache and strict 3-second timeout."""
    now = time.monotonic()
    if not force_check and _PG_HEALTH_CACHE["ts"] > 0 and (now - _PG_HEALTH_CACHE["ts"]) < 300.0:
        return _PG_HEALTH_CACHE["ok"]

    ok = False
    try:
        pool = get_pool()
        if pool is not None:
            with pool.connection(timeout=3.0) as conn:
                conn.execute("SELECT 1;")
            ok = True
    except Exception:
        ok = False

    _PG_HEALTH_CACHE["ts"] = now
    _PG_HEALTH_CACHE["ok"] = ok
    return ok


def is_postgres_available_fast() -> bool:
    """Instant (0ms) status check for UI widgets; refreshes Neon health in the background."""
    now = time.monotonic()
    stale = (_PG_HEALTH_CACHE["ts"] == 0.0) or ((now - _PG_HEALTH_CACHE["ts"]) >= 300.0)
    if stale and not _PG_HEALTH_CACHE["checking"]:
        _PG_HEALTH_CACHE["checking"] = True
        threading.Thread(target=_refresh_pg_health_bg, daemon=True).start()
    return _PG_HEALTH_CACHE["ok"]

from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

# Automatically load project-root .env regardless of which script or folder starts Python
_PROJECT_ROOT_ENV = Path(__file__).resolve().parent.parent / ".env"
if load_dotenv is not None and _PROJECT_ROOT_ENV.exists():
    load_dotenv(dotenv_path=_PROJECT_ROOT_ENV, override=False)
try:
    import psycopg
    from psycopg.rows import dict_row
    from psycopg_pool import ConnectionPool
except ImportError:
    psycopg = None
    dict_row = None
    ConnectionPool = None

try:
    from google import genai
except ImportError:
    genai = None

DEFAULT_DATABASE_URL = (
    "postgresql://portal_user:portal_secure_password@localhost:5432/news_portal"
)
VECTOR_DIM = 768

_POOL: Optional[Any] = None
_SCHEMA_READY: bool = False

_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "into", "over",
    "after", "before", "under", "about", "amid", "says", "said", "will",
    "new", "how", "why", "what", "when", "where", "who", "are", "was",
    "were", "has", "have", "had", "not", "but", "you", "your", "can",
}


def get_database_url() -> str:
    return os.environ.get("DATABASE_URL", DEFAULT_DATABASE_URL).strip()


def is_postgres_available() -> bool:
    """Returns True if psycopg is installed and PostgreSQL responds to SELECT 1."""
    if psycopg is None or ConnectionPool is None:
        return False
    try:
        pool = get_pool()
        with pool.connection(timeout=15.0) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1;")
                return cur.fetchone() is not None
    except Exception:
        return False


def get_pool() -> Any:
    """Lazily initializes and returns the singleton PostgreSQL connection pool."""
    global _POOL
    if _POOL is None:
        if ConnectionPool is None:
            raise RuntimeError("psycopg / psycopg-pool is not installed.")
        _POOL = ConnectionPool(
            conninfo=get_database_url(),
            min_size=1,
            max_size=10,
            timeout=15.0,
            kwargs={"row_factory": dict_row},
        )
    return _POOL

def close_pool() -> None:
    """Closes the psycopg ConnectionPool cleanly before Python 3.14 interpreter shutdown."""
    global _POOL
    if _POOL is not None:
        try:
            _POOL.close()
        except Exception:
            pass
        finally:
            _POOL = None


atexit.register(close_pool)


@contextmanager
def get_db_connection() -> Generator[Any, None, None]:
    """Yields a pooled connection wrapped in an automatic ACID transaction."""
    ensure_schema_initialized()
    pool = get_pool()
    with pool.connection() as conn:
        with conn.transaction():
            yield conn


def ensure_schema_initialized(schema_path: str = "config/schema.sql") -> None:
    """Applies config/schema.sql once per process so pgvector and tables always exist."""
    global _SCHEMA_READY
    if _SCHEMA_READY:
        return
    pool = get_pool()
    with open(schema_path, "r", encoding="utf-8") as f:
        schema_sql = f.read()
    with pool.connection() as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute(schema_sql)
    _SCHEMA_READY = True


# =============================================================================
# 768-DIM VECTOR EMBEDDING HELPERS (GEMINI NEURAL + DETERMINISTIC OFFLINE HASH)
# =============================================================================
def _normalize_vec(vec: List[float], dim: int = VECTOR_DIM) -> List[float]:
    """Pads or slices a vector to exact `dim` and L2-normalizes it."""
    fixed = (vec[:dim]) + ([0.0] * max(0, dim - len(vec)))
    norm = math.sqrt(sum(v * v for v in fixed))
    if norm <= 1e-12:
        return fixed
    return [v / norm for v in fixed]


def hash_text_to_768_vector(text: str) -> List[float]:
    """
    Deterministic signed feature-hashing vector (768 dims) using unigrams + bigrams.
    Guarantees pgvector HNSW cosine search works cleanly even offline without an API key.
    """
    words = [
        w for w in re.findall(r"[a-z0-9]+", (text or "").lower())
        if len(w) >= 2 and w not in _STOPWORDS
    ]
    tokens = words + [f"{words[i]}_{words[i + 1]}" for i in range(len(words) - 1)]
    vec = [0.0] * VECTOR_DIM
    for tok in tokens:
        digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(digest, "big")
        bucket = val % VECTOR_DIM
        sign = 1.0 if ((val >> 16) & 1) == 0 else -1.0
        weight = 1.35 if "_" in tok else 1.0
        vec[bucket] += sign * weight
    return _normalize_vec(vec, VECTOR_DIM)


def compute_text_embedding_768(text: str, api_key: str = "") -> List[float]:
    """Generates a 768-dim Gemini neural embedding when keyed, else offline hash vector."""
    active_key = (api_key or os.environ.get("GEMINI_API_KEY", "")).strip()
    if active_key and genai is not None and text.strip():
        try:
            client = genai.Client(api_key=active_key)
            resp = client.models.embed_content(
                model="gemini-embedding-001",
                contents=text[:2500],
                config={"output_dimensionality": VECTOR_DIM},
            )
            if resp and getattr(resp, "embeddings", None):
                return _normalize_vec(list(resp.embeddings[0].values), VECTOR_DIM)
        except Exception:
            pass
    return hash_text_to_768_vector(text)


def vector_to_pg_literal(vec: List[float]) -> str:
    """Formats a float list into a pgvector literal string '[0.123456,...]'."""
    fixed = _normalize_vec(vec, VECTOR_DIM)
    return "[" + ",".join(f"{x:.6f}" for x in fixed) + "]"


# =============================================================================
# READING STREAKS, PER-USER PREFERENCES & HYBRID PGVECTOR SEARCH
# =============================================================================
def record_article_read_and_update_streak(
    email: str, article_link: str, article_title: str
) -> Dict[str, int]:
    """
    Atomically logs an article study event and updates the student's consecutive
    daily reading streak (`current_streak`, `longest_streak`).
    """
    today = datetime.date.today()
    yesterday = today - datetime.timedelta(days=1)

    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, current_streak, longest_streak, last_active_date
                FROM users
                WHERE email = %s
                FOR UPDATE;
                """,
                (email.strip().lower(),),
            )
            row = cur.fetchone()
            if not row:
                return {"current_streak": 0, "longest_streak": 0}

            user_id = row["id"]
            cur.execute(
                """
                INSERT INTO reading_activity (user_id, article_link, article_title, read_date)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (user_id, article_link, read_date) DO NOTHING;
                """,
                (user_id, article_link.strip(), article_title.strip(), today),
            )

            last_date = row["last_active_date"]
            curr_streak = int(row["current_streak"] or 0)
            best_streak = int(row["longest_streak"] or 0)

            if last_date is None:
                curr_streak = 1
            elif last_date == today:
                curr_streak = max(1, curr_streak)
            elif last_date == yesterday:
                curr_streak += 1
            else:
                curr_streak = 1

            best_streak = max(best_streak, curr_streak)
            cur.execute(
                """
                UPDATE users
                SET current_streak = %s,
                    longest_streak = %s,
                    last_active_date = %s
                WHERE id = %s;
                """,
                (curr_streak, best_streak, today, user_id),
            )
            return {"current_streak": curr_streak, "longest_streak": best_streak}


def load_user_preferences_pg(email: str) -> Optional[Dict[str, Any]]:
    """Loads per-student preferences from PostgreSQL (isolating each student's feed)."""
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT p.selected_topics, p.keywords, p.feeds, p.articles_per_feed
                FROM user_preferences p
                JOIN users u ON u.id = p.user_id
                WHERE u.email = %s;
                """,
                (email.strip().lower(),),
            )
            row = cur.fetchone()
            if not row:
                return None
            return {
                "selected_topics": list(row["selected_topics"] or []),
                "keywords": list(row["keywords"] or []),
                "feeds": list(row["feeds"] or []),
                "articles_per_feed": int(row["articles_per_feed"] or 22),
            }


def save_user_preferences_pg(email: str, prefs: Dict[str, Any]) -> None:
    """Upserts per-student topics, keywords, and custom feeds into PostgreSQL."""
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT id FROM users WHERE email = %s;", (email.strip().lower(),))
            row = cur.fetchone()
            if not row:
                return
            cur.execute(
                """
                INSERT INTO user_preferences (
                    user_id, selected_topics, keywords, feeds, articles_per_feed, updated_at
                )
                VALUES (%s, %s::jsonb, %s::jsonb, %s::jsonb, %s, NOW())
                ON CONFLICT (user_id) DO UPDATE SET
                    selected_topics = EXCLUDED.selected_topics,
                    keywords = EXCLUDED.keywords,
                    feeds = EXCLUDED.feeds,
                    articles_per_feed = EXCLUDED.articles_per_feed,
                    updated_at = NOW();
                """,
                (
                    row["id"],
                    json.dumps(prefs.get("selected_topics", [])),
                    json.dumps(prefs.get("keywords", [])),
                    json.dumps(prefs.get("feeds", [])),
                    int(prefs.get("articles_per_feed", 22)),
                ),
            )


def upsert_articles_with_vectors(
    articles: List[Dict[str, Any]], api_key: str = ""
) -> int:
    """Persists fetched articles and their 768-dim vectors into PostgreSQL pgvector."""
    if not articles:
        return 0
    saved = 0
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            for art in articles:
                link = (art.get("link") or "").strip()
                title = (art.get("title") or "").strip()
                if not link or not title:
                    continue
                summary = (art.get("summary") or "").strip()
                embed_text = f"{title}. {summary[:300]}"
                vec_lit = vector_to_pg_literal(
                    compute_text_embedding_768(embed_text, api_key=api_key)
                )
                cur.execute(
                    """
                    INSERT INTO articles (
                        link, title, summary, source, published, sentiment,
                        read_time, trend_score, embedding
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::vector)
                    ON CONFLICT (link) DO UPDATE SET
                        summary = EXCLUDED.summary,
                        sentiment = EXCLUDED.sentiment,
                        trend_score = GREATEST(articles.trend_score, EXCLUDED.trend_score),
                        embedding = COALESCE(articles.embedding, EXCLUDED.embedding);
                    """,
                    (
                        link,
                        title,
                        summary,
                        art.get("source", "Publisher"),
                        art.get("published", "Recent"),
                        art.get("sentiment", "🔵 Core Industry & Tech Update"),
                        art.get("read_time", "1 min read"),
                        int(art.get("trend_score", 0)),
                        vec_lit,
                    ),
                )
                saved += 1
    return saved


def hybrid_search_articles_pg(
    query: str,
    api_key: str = "",
    limit: int = 25,
    vector_weight: float = 0.65,
    text_weight: float = 0.35,
) -> List[Dict[str, Any]]:
    """
    Executes Hybrid Search in PostgreSQL + pgvector:
    Blends 65% HNSW Cosine Vector Similarity + 35% Full-Text ts_rank score.
    """
    clean_q = (query or "").strip()
    if not clean_q:
        return []

    q_vec_lit = vector_to_pg_literal(
        compute_text_embedding_768(clean_q, api_key=api_key)
    )

    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                WITH scored AS (
                    SELECT
                        title,
                        link,
                        summary,
                        source,
                        published,
                        sentiment,
                        read_time,
                        trend_score,
                        GREATEST(0.0, 1.0 - (embedding <=> %s::vector)) AS vec_sim,
                        ts_rank_cd(search_tsv, plainto_tsquery('english', %s)) AS kw_rank
                    FROM articles
                    WHERE embedding IS NOT NULL
                )
                SELECT
                    title, link, summary, source, published, sentiment, read_time, trend_score,
                    ROUND((vec_sim * 100)::numeric, 1) AS vector_match_pct,
                    ((%s * vec_sim) + (%s * LEAST(1.0, kw_rank))) AS hybrid_score
                FROM scored
                WHERE vec_sim > 0.12 OR kw_rank > 0.0
                ORDER BY hybrid_score DESC
                LIMIT %s;
                """,
                (q_vec_lit, clean_q, vector_weight, text_weight, int(limit)),
            )
            rows = cur.fetchall()
            results: List[Dict[str, Any]] = []
            for r in rows:
                item = dict(r)
                item["matched_keywords"] = [f"Hybrid {float(r['vector_match_pct']):.0f}%"]
                item["score"] = round(float(r["hybrid_score"]) * 10, 2)
                results.append(item)
            return results

            # =============================================================================
# ARTICLE LIKES & COMMENTS STORAGE (NEON POSTGRESQL + LOCAL JSON FALLBACK)
# =============================================================================
import hashlib as _hashlib
import json as _eng_json
import os as _eng_os
from datetime import datetime as _eng_dt, timezone as _eng_tz

_ENGAGEMENT_TABLES_READY = False
_ENGAGEMENT_FALLBACK_FILE = "config/engagements.json"


def make_article_hash(link_or_title: str) -> str:
    """Returns a stable 24-char identifier for an article."""
    return _hashlib.sha256((link_or_title or "").encode("utf-8")).hexdigest()[:24]


def _ensure_engagement_tables_pg() -> None:
    global _ENGAGEMENT_TABLES_READY
    if _ENGAGEMENT_TABLES_READY:
        return
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS article_likes (
                    article_hash TEXT NOT NULL,
                    user_email TEXT NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    PRIMARY KEY (article_hash, user_email)
                );
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS article_comments (
                    id SERIAL PRIMARY KEY,
                    article_hash TEXT NOT NULL,
                    user_email TEXT NOT NULL,
                    user_name TEXT NOT NULL,
                    comment_text TEXT NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """
            )
            cur.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_article_comments_hash
                ON article_comments (article_hash, created_at DESC);
                """
            )
    _ENGAGEMENT_TABLES_READY = True


def _load_fallback_engagements() -> dict:
    if _eng_os.path.exists(_ENGAGEMENT_FALLBACK_FILE):
        try:
            with open(_ENGAGEMENT_FALLBACK_FILE, "r", encoding="utf-8") as f:
                return _eng_json.load(f)
        except Exception:
            pass
    return {"likes": {}, "comments": {}}


def _save_fallback_engagements(store: dict) -> None:
    _eng_os.makedirs(_eng_os.path.dirname(_ENGAGEMENT_FALLBACK_FILE), exist_ok=True)
    with open(_ENGAGEMENT_FALLBACK_FILE, "w", encoding="utf-8") as f:
        _eng_json.dump(store, f, indent=2)


def load_engagements_batch(article_hashes: list) -> dict:
    """Loads likes and comments for a batch of articles in one fast query."""
    result = {h: {"likes": [], "comments": []} for h in article_hashes}
    if not article_hashes:
        return result

    if is_postgres_available():
        try:
            _ensure_engagement_tables_pg()
            with get_db_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT article_hash, user_email
                        FROM article_likes
                        WHERE article_hash = ANY(%s);
                        """,
                        (list(article_hashes),),
                    )
                    for row in cur.fetchall():
                        ah = row["article_hash"]
                        if ah in result:
                            result[ah]["likes"].append(row["user_email"])

                    cur.execute(
                        """
                        SELECT id, article_hash, user_email, user_name, comment_text, created_at
                        FROM article_comments
                        WHERE article_hash = ANY(%s)
                        ORDER BY created_at DESC;
                        """,
                        (list(article_hashes),),
                    )
                    for row in cur.fetchall():
                        ah = row["article_hash"]
                        if ah in result:
                            ts = row["created_at"]
                            ts_str = ts.strftime("%b %d, %I:%M %p") if hasattr(ts, "strftime") else str(ts)[:16]
                            result[ah]["comments"].append(
                                {
                                    "id": row["id"],
                                    "user_email": row["user_email"],
                                    "user_name": row["user_name"],
                                    "comment_text": row["comment_text"],
                                    "created_at": ts_str,
                                }
                            )
            return result
        except Exception:
            pass

    store = _load_fallback_engagements()
    for ah in article_hashes:
        result[ah]["likes"] = list(store.get("likes", {}).get(ah, []))
        result[ah]["comments"] = list(store.get("comments", {}).get(ah, []))
    return result


def toggle_article_like(article_hash: str, user_email: str) -> tuple:
    """Toggles a user's like on an article and returns (updated_likes_list, is_now_liked)."""
    clean_email = (user_email or "").strip().lower()
    if is_postgres_available():
        try:
            _ensure_engagement_tables_pg()
            with get_db_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        "SELECT 1 FROM article_likes WHERE article_hash = %s AND user_email = %s;",
                        (article_hash, clean_email),
                    )
                    exists = cur.fetchone() is not None
                    if exists:
                        cur.execute(
                            "DELETE FROM article_likes WHERE article_hash = %s AND user_email = %s;",
                            (article_hash, clean_email),
                        )
                        now_liked = False
                    else:
                        cur.execute(
                            """
                            INSERT INTO article_likes (article_hash, user_email)
                            VALUES (%s, %s)
                            ON CONFLICT DO NOTHING;
                            """,
                            (article_hash, clean_email),
                        )
                        now_liked = True
                    cur.execute(
                        "SELECT user_email FROM article_likes WHERE article_hash = %s;",
                        (article_hash,),
                    )
                    all_likes = [r["user_email"] for r in cur.fetchall()]
            return all_likes, now_liked
        except Exception:
            pass

    store = _load_fallback_engagements()
    likes_map = store.setdefault("likes", {})
    cur_likes = list(likes_map.get(article_hash, []))
    if clean_email in cur_likes:
        cur_likes.remove(clean_email)
        now_liked = False
    else:
        cur_likes.append(clean_email)
        now_liked = True
    likes_map[article_hash] = cur_likes
    _save_fallback_engagements(store)
    return cur_likes, now_liked


def add_article_comment(article_hash: str, user_email: str, user_name: str, comment_text: str) -> dict:
    """Persists a new comment on an article and returns the created comment dictionary."""
    clean_email = (user_email or "").strip().lower()
    clean_name = (user_name or "Reader").strip()
    clean_text = (comment_text or "").strip()
    now_str = _eng_dt.now(_eng_tz.utc).strftime("%b %d, %I:%M %p")

    if is_postgres_available():
        try:
            _ensure_engagement_tables_pg()
            with get_db_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO article_comments (article_hash, user_email, user_name, comment_text)
                        VALUES (%s, %s, %s, %s)
                        RETURNING id, created_at;
                        """,
                        (article_hash, clean_email, clean_name, clean_text),
                    )
                    row = cur.fetchone()
                    ts = row["created_at"]
                    return {
                        "id": row["id"],
                        "user_email": clean_email,
                        "user_name": clean_name,
                        "comment_text": clean_text,
                        "created_at": ts.strftime("%b %d, %I:%M %p") if hasattr(ts, "strftime") else now_str,
                    }
        except Exception:
            pass

    store = _load_fallback_engagements()
    comments_map = store.setdefault("comments", {})
    cur_comments = list(comments_map.get(article_hash, []))
    next_id = max((c.get("id", 0) for c in cur_comments), default=0) + 1
    new_rec = {
        "id": next_id,
        "user_email": clean_email,
        "user_name": clean_name,
        "comment_text": clean_text,
        "created_at": now_str,
    }
    cur_comments.insert(0, new_rec)
    comments_map[article_hash] = cur_comments
    _save_fallback_engagements(store)
    return new_rec


def delete_article_comment(article_hash: str, comment_id: int, user_email: str) -> bool:
    """Deletes a user's own comment from an article."""
    clean_email = (user_email or "").strip().lower()
    if is_postgres_available():
        try:
            _ensure_engagement_tables_pg()
            with get_db_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        "DELETE FROM article_comments WHERE id = %s AND user_email = %s;",
                        (comment_id, clean_email),
                    )
                    return cur.rowcount > 0
        except Exception:
            pass

    store = _load_fallback_engagements()
    comments_map = store.setdefault("comments", {})
    before = comments_map.get(article_hash, [])
    after = [c for c in before if not (c.get("id") == comment_id and c.get("user_email") == clean_email)]
    if len(after) != len(before):
        comments_map[article_hash] = after
        _save_fallback_engagements(store)
        return True
    return False