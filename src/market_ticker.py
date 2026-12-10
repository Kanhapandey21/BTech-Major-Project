# File: src/market_ticker.py
"""
Live Market & Tech Ticker Engine:
Fetches live prices, % changes, and mini sparkline series concurrently for
NIFTY 50, SENSEX, GOLD, NVIDIA, USD/INR, and BITCOIN via yfinance with a
lightweight Yahoo Finance JSON fallback.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import ssl
from typing import List, Dict, Any, Optional
import urllib.parse
import urllib.request

try:
    import yfinance as yf
except ImportError:
    yf = None

TICKER_WATCHLIST: List[Dict[str, str]] = [
    {"label": "NIFTY 50", "symbol": "^NSEI", "prefix": "₹", "tag": "INDIA"},
    {"label": "SENSEX", "symbol": "^BSESN", "prefix": "₹", "tag": "INDIA"},
    {"label": "GOLD", "symbol": "GC=F", "prefix": "$", "tag": "COMMODITY"},
    {"label": "NVIDIA", "symbol": "NVDA", "prefix": "$", "tag": "AI TECH"},
    {"label": "USD / INR", "symbol": "INR=X", "prefix": "₹", "tag": "FOREX"},
    {"label": "APPLE", "symbol": "AAPL", "prefix": "$", "tag": "BIG TECH"},
]

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)


def _fetch_via_yahoo_chart_json(symbol: str, timeout: int = 5) -> List[float]:
    """Lightweight fallback to Yahoo Finance v8 chart JSON if yfinance fails."""
    encoded = urllib.parse.quote(symbol)
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{encoded}?range=5d&interval=1d"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8", errors="ignore"))
    except Exception:
        ctx = ssl._create_unverified_context()
        with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
            payload = json.loads(resp.read().decode("utf-8", errors="ignore"))

    result = payload.get("chart", {}).get("result", [])
    if not result:
        return []
    closes = result[0].get("indicators", {}).get("quote", [{}])[0].get("close", [])
    return [float(c) for c in closes if c is not None]


def _fetch_single_ticker(item: Dict[str, str]) -> Optional[Dict[str, Any]]:
    """Fetches price, daily % delta, and recent closing points for one symbol."""
    symbol = item["symbol"]
    closes: List[float] = []

    if yf is not None:
        try:
            hist = yf.Ticker(symbol).history(period="5d", interval="1d")
            if hist is not None and not hist.empty and "Close" in hist:
                closes = [float(v) for v in hist["Close"].dropna().tolist()]
        except Exception:
            closes = []

    if len(closes) < 2:
        try:
            closes = _fetch_via_yahoo_chart_json(symbol)
        except Exception:
            closes = []

    if not closes:
        return None

    latest = closes[-1]
    prev = closes[-2] if len(closes) >= 2 else latest
    change = latest - prev
    pct = (change / prev * 100.0) if prev else 0.0

    return {
        "label": item["label"],
        "symbol": symbol,
        "prefix": item["prefix"],
        "tag": item["tag"],
        "price": latest,
        "change": change,
        "pct": pct,
        "points": closes[-7:],
    }


def fetch_live_market_tickers() -> List[Dict[str, Any]]:
    """Fetches all configured market & tech tickers concurrently."""
    results_by_idx: Dict[int, Optional[Dict[str, Any]]] = {}
    with ThreadPoolExecutor(max_workers=len(TICKER_WATCHLIST)) as executor:
        futures = {
            executor.submit(_fetch_single_ticker, item): idx
            for idx, item in enumerate(TICKER_WATCHLIST)
        }
        for future in as_completed(futures):
            idx = futures[future]
            try:
                results_by_idx[idx] = future.result()
            except Exception:
                results_by_idx[idx] = None

    return [
        results_by_idx[i]
        for i in sorted(results_by_idx.keys())
        if results_by_idx[i] is not None
    ]


def build_sparkline_svg(points: List[float], is_positive: bool) -> str:
    """Generates a crisp inline SVG sparkline for a ticker card."""
    if not points or len(points) < 2:
        return ""
    min_p = min(points)
    max_p = max(points)
    span = max(max_p - min_p, 1e-6)
    width = 64.0
    height = 22.0
    step_x = width / (len(points) - 1)

    coords = []
    for idx, val in enumerate(points):
        x = round(idx * step_x, 1)
        y = round(height - ((val - min_p) / span) * (height - 4.0) - 2.0, 1)
        coords.append(f"{x},{y}")

    stroke = "#10b981" if is_positive else "#ef4444"
    poly_points = " ".join(coords)
    return (
        f'<svg width="64" height="22" viewBox="0 0 64 22" style="overflow:visible;">'
        f'<polyline fill="none" stroke="{stroke}" stroke-width="2" '
        f'stroke-linecap="round" stroke-linejoin="round" points="{poly_points}" />'
        f"</svg>"
    )