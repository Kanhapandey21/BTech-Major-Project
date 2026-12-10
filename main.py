# File: main.py
"""
Command-Line Interface (CLI) runner for the Personalized News Aggregator.
Loads user preferences, fetches articles across all configured RSS feeds,
and displays a ranked digest of personalized news.
"""

from src.fetcher import fetch_all_feeds
from src.filter_engine import (
    load_preferences,
    deduplicate_articles,
    filter_and_score_articles,
)


def print_divider(char: str = "=", width: int = 72) -> None:
    print(char * width)


def run_cli_aggregator() -> None:
    """Runs the full end-to-end aggregation and personalization pipeline."""
    print_divider()
    print("  PERSONALIZED NEWS AGGREGATOR (CLI EDITION)")
    print_divider()

    # 1. Load configuration
    prefs = load_preferences("config/preferences.json")
    feeds = prefs["feeds"]
    keywords = prefs["keywords"]
    limit_per_feed = prefs["articles_per_feed"]

    print(f"Active Sources ({len(feeds)}): {[f['name'] for f in feeds]}")
    print(f"Target Keywords ({len(keywords)}): {keywords}\n")
    print("Fetching live feeds... Please wait.\n")

    # 2. Fetch from all sources
    raw_articles = fetch_all_feeds(feeds, limit_per_feed=limit_per_feed)
    unique_articles = deduplicate_articles(raw_articles)

    if not unique_articles:
        print("No articles could be fetched. Please check your internet connection.")
        return

    # 3. Filter and rank by personal keywords
    matched_articles = filter_and_score_articles(unique_articles, keywords)

    print_divider("-")
    print(
        f"SUMMARY: Scanned {len(unique_articles)} unique articles across {len(feeds)} sources."
    )
    print(f"MATCHED: Found {len(matched_articles)} articles matching your keywords.")
    print_divider("-")

    # 4. Display results (or fallback to top 5 general headlines if 0 matches)
    if matched_articles:
        for index, article in enumerate(matched_articles, start=1):
            tags = ", ".join(article["matched_keywords"])
            print(f"\n{index}. [{article['source']}] {article['title']}")
            print(f"   Relevance Score: {article['score']} (Matched: {tags})")
            print(f"   Published:       {article['published']}")
            # Truncate summary to 160 characters so terminal stays clean
            short_summary = article["summary"][:160]
            if len(article["summary"]) > 160:
                short_summary += "..."
            print(f"   Summary:         {short_summary}")
            print(f"   Read Full Story: {article['link']}")
    else:
        print("\nNo exact keyword matches right now. Showing latest 5 general headlines:\n")
        for index, article in enumerate(unique_articles[:5], start=1):
            print(f"{index}. [{article['source']}] {article['title']}")
            print(f"   Read Full Story: {article['link']}\n")

    print()
    print_divider()


if __name__ == "__main__":
    run_cli_aggregator()