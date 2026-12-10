# File: src/semantic_engine.py
"""
Vector Embeddings & Semantic Story Clustering Engine:
- Primary Mode: Uses Gemini Neural Embeddings (gemini-embedding-001 / text-embedding-004)
  via `google-genai` when a Gemini API key is provided.
- Offline Fallback Mode: Computes L2-normalized TF-IDF + Bigram Semantic Vectors
  in pure Python math so cosine-similarity clustering works 100% free & offline.
"""

from collections import Counter
import math
import os
import re
from typing import List, Dict, Any, Tuple

try:
    from google import genai
except ImportError:
    genai = None

STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "into", "over",
    "after", "before", "under", "about", "amid", "says", "said", "will",
    "new", "how", "why", "what", "when", "where", "who", "are", "was",
    "were", "has", "have", "had", "not", "but", "you", "your", "can",
    "its", "out", "more", "than", "top", "news", "report", "update",
    "today", "their", "they", "been", "being", "also", "just", "click",
    "study", "summarize", "verified", "dispatch", "reported",
}


def cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
    """Computes cosine similarity between two dense float vectors."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return max(0.0, min(1.0, dot / (norm_a * norm_b)))


def sparse_cosine_similarity(vec_a: Dict[str, float], vec_b: Dict[str, float]) -> float:
    """Computes cosine similarity between two L2-normalized sparse TF-IDF vectors."""
    if not vec_a or not vec_b:
        return 0.0
    if len(vec_a) > len(vec_b):
        vec_a, vec_b = vec_b, vec_a
    dot = sum(val * vec_b[k] for k, val in vec_a.items() if k in vec_b)
    return max(0.0, min(1.0, dot))


def _tokenize_with_bigrams(text: str) -> List[str]:
    """Extracts cleaned unigrams and bigrams to capture semantic phrases."""
    words = [
        w for w in re.findall(r"[a-z0-9]+", (text or "").lower())
        if len(w) >= 2 and w not in STOPWORDS
    ]
    bigrams = [f"{words[i]}_{words[i + 1]}" for i in range(len(words) - 1)]
    return words + bigrams


def build_local_tfidf_vectors(texts: List[str]) -> List[Dict[str, float]]:
    """
    Computes L2-normalized TF-IDF + Bigram sparse vectors for every document.
    Runs in milliseconds in pure Python with zero external ML dependencies.
    """
    doc_count = len(texts)
    if doc_count == 0:
        return []

    tokenized_docs = [_tokenize_with_bigrams(t) for t in texts]
    doc_freq: Counter = Counter()
    for tokens in tokenized_docs:
        for unique_tok in set(tokens):
            doc_freq[unique_tok] += 1

    vectors: List[Dict[str, float]] = []
    for tokens in tokenized_docs:
        if not tokens:
            vectors.append({})
            continue
        tf = Counter(tokens)
        total_toks = float(len(tokens))
        raw_vec: Dict[str, float] = {}
        for tok, count in tf.items():
            idf = math.log((doc_count + 1.0) / (doc_freq[tok] + 1.0)) + 1.0
            weight = (count / total_toks) * idf
            # Boost phrase bigrams slightly for sharper topic matching
            if "_" in tok:
                weight *= 1.25
            raw_vec[tok] = weight

        norm = math.sqrt(sum(v * v for v in raw_vec.values()))
        if norm > 0.0:
            vectors.append({k: v / norm for k, v in raw_vec.items()})
        else:
            vectors.append({})

    return vectors


def get_gemini_embeddings(
    texts: List[str], api_key: str = ""
) -> Tuple[List[List[float]], str]:
    """
    Generates dense neural embeddings via Google Gemini API when a key is available.
    Tries `gemini-embedding-001` first, then `text-embedding-004`.
    Returns (vectors, model_label) or ([], "") if unavailable.
    """
    active_key = (api_key or os.environ.get("GEMINI_API_KEY", "")).strip()
    if not active_key or genai is None or not texts:
        return [], ""

    try:
        client = genai.Client(api_key=active_key)
        for model_name in ("gemini-embedding-001", "text-embedding-004"):
            try:
                all_vectors: List[List[float]] = []
                batch_size = 40
                for start in range(0, len(texts), batch_size):
                    batch = texts[start : start + batch_size]
                    resp = client.models.embed_content(
                        model=model_name,
                        contents=batch,
                    )
                    if resp and getattr(resp, "embeddings", None):
                        for emb in resp.embeddings:
                            all_vectors.append(list(emb.values))
                if len(all_vectors) == len(texts):
                    return all_vectors, f"Gemini Neural Vectors ({model_name})"
            except Exception:
                continue
    except Exception:
        pass

    return [], ""


def semantic_cluster_articles(
    articles: List[Dict[str, Any]],
    api_key: str = "",
) -> Tuple[List[Dict[str, Any]], str]:
    """
    Clusters semantically related news articles using vector embeddings + cosine similarity.
    - Uses Gemini dense neural vectors (threshold 0.78) when API key is configured.
    - Falls back cleanly to Local TF-IDF + Bigram cosine vectors (threshold 0.30).
    Returns: (clustered_articles, engine_mode_label)
    """
    if not articles:
        return [], "No Stories"

    # Build rich text representations for embedding (title weighted twice + summary snippet)
    doc_texts = [
        f"{a.get('title', '')}. {a.get('title', '')}. {a.get('summary', '')[:220]}"
        for a in articles
    ]

    dense_vecs, mode_label = get_gemini_embeddings(doc_texts, api_key=api_key)
    use_dense = len(dense_vecs) == len(articles)

    if use_dense:
        vectors: Any = dense_vecs
        threshold = 0.78
    else:
        vectors = build_local_tfidf_vectors(doc_texts)
        mode_label = "Local TF-IDF Cosine Vectors"
        threshold = 0.30

    clusters: List[Dict[str, Any]] = []
    cluster_lead_vecs: List[Any] = []

    for idx, art in enumerate(articles):
        vec = vectors[idx]
        best_cluster_idx = -1
        best_sim = 0.0

        for c_idx, lead_vec in enumerate(cluster_lead_vecs):
            sim = (
                cosine_similarity(vec, lead_vec)
                if use_dense
                else sparse_cosine_similarity(vec, lead_vec)
            )
            if sim >= threshold and sim > best_sim:
                best_sim = sim
                best_cluster_idx = c_idx

        source_entry = {
            "title": art.get("title", ""),
            "source": art.get("source", "Publisher"),
            "link": art.get("link", ""),
            "published": art.get("published", "Recent"),
            "similarity_pct": round(best_sim * 100) if best_cluster_idx >= 0 else 100,
        }

        if best_cluster_idx >= 0:
            lead = clusters[best_cluster_idx]
            existing_sources = {r["source"] for r in lead["related_sources"]}
            if source_entry["source"] not in existing_sources:
                lead["related_sources"].append(source_entry)
                lead["cluster_size"] = len(lead["related_sources"])
                lead["trend_score"] = lead.get("trend_score", 0) + 3
                lead["semantic_match_pct"] = max(
                    lead.get("semantic_match_pct", 0), round(best_sim * 100)
                )
        else:
            cloned = dict(art)
            cloned["related_sources"] = [source_entry]
            cloned["cluster_size"] = 1
            cloned["semantic_match_pct"] = 100
            cloned["embedding_mode"] = mode_label
            clusters.append(cloned)
            cluster_lead_vecs.append(vec)

    return clusters, mode_label