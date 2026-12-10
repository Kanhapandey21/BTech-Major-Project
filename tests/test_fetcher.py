import unittest
from src.fetcher import (
    clean_html,
    estimate_reading_time,
    detect_headline_sentiment,
    compute_viral_trend_score,
    build_dynamic_timeframe_feeds,
)


class TestFetcherModule(unittest.TestCase):

    def test_clean_html_strips_tags(self):
        dirty = "<p>OpenAI releases <b>new AI models</b> today.</p>"
        self.assertEqual(clean_html(dirty), "OpenAI releases new AI models today.")

    def test_estimate_reading_time(self):
        short_text = "Word " * 50
        self.assertEqual(estimate_reading_time(short_text), "1 min read")

    def test_detect_headline_sentiment(self):
        self.assertIn("Bullish", detect_headline_sentiment("Markets rally to record high"))
        self.assertIn("Alert", detect_headline_sentiment("Major data breach and server crash"))
        self.assertIn("Update", detect_headline_sentiment("Standard weekly software update"))

    def test_compute_viral_trend_score(self):
        self.assertGreater(compute_viral_trend_score("Major AI breakthrough and record IPO"), 0)

    def test_build_dynamic_timeframe_feeds(self):
        feeds = build_dynamic_timeframe_feeds([], ["AI & Machine Learning"], timeframe="This Week")
        self.assertTrue(len(feeds) >= 1)


if __name__ == "__main__":
    unittest.main()