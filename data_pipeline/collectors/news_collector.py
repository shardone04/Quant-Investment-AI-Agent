"""
News Sentiment Collector
Collects financial news from NewsAPI and scores sentiment using VADER + FinBERT
"""
from __future__ import annotations

import re
import time
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

import pandas as pd

def safe_concat(objs, **kwargs):
    """pd.concat that returns empty DataFrame when objs is empty/None."""
    if objs is None:
        return pd.DataFrame()
    try:
        if len(objs) == 0:
            return pd.DataFrame()
    except TypeError:
        pass  # objs may not support len(); proceed to pd.concat anyway
    return safe_concat(objs, **kwargs)

import numpy as np
import requests
from newsapi import NewsApiClient
from loguru import logger

from config.settings import CONFIG, NEWS_API_KEY, RAW_DIR


# ── VADER Wrapper (no-dependency fallback) ────────────────────────────────────

def _get_vader():
    """Lazy-load VADER sentiment analyzer."""
    try:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        return SentimentIntensityAnalyzer()
    except ImportError:
        try:
            import nltk
            nltk.download("vader_lexicon", quiet=True)
            from nltk.sentiment import SentimentIntensityAnalyzer
            return SentimentIntensityAnalyzer()
        except Exception as e:
            logger.warning(f"VADER not available: {e}")
            return None


def _get_finbert():
    """Lazy-load FinBERT sentiment pipeline."""
    try:
        from transformers import pipeline
        return pipeline(
            "text-classification",
            model="ProsusAI/finbert",
            tokenizer="ProsusAI/finbert",
        )
    except Exception as e:
        logger.warning(f"FinBERT not available: {e}. Falling back to VADER.")
        return None


class NewsSentimentCollector:
    """
    Collects news articles from NewsAPI and assigns sentiment scores.

    Sentiment Models:
        - VADER: Fast rule-based, good for short texts
        - FinBERT (optional): Finance-domain fine-tuned BERT model

    Output schema per article:
        title, description, url, source, published_at,
        sentiment_compound, sentiment_label, sentiment_positive,
        sentiment_negative, sentiment_neutral, query_keyword, ticker_match
    """

    TICKER_KEYWORDS = {
        "AAPL": ["Apple", "AAPL", "iPhone", "Tim Cook"],
        "MSFT": ["Microsoft", "MSFT", "Azure", "Satya Nadella"],
        "GOOGL": ["Google", "Alphabet", "GOOGL", "YouTube"],
        "AMZN": ["Amazon", "AMZN", "AWS", "Jeff Bezos"],
        "NVDA": ["NVIDIA", "NVDA", "Jensen Huang", "GPU"],
        "META": ["Meta", "Facebook", "Instagram", "Zuckerberg"],
        "JPM": ["JPMorgan", "JPM", "Jamie Dimon"],
        "GS": ["Goldman Sachs", "GS"],
        "SPY": ["S&P 500", "SPY", "stock market", "equities"],
        "TLT": ["Treasury", "TLT", "bonds", "yield"],
        "GLD": ["gold", "GLD", "precious metals"],
    }

    def __init__(self, api_key: str = None, config=None):
        self.cfg = config or CONFIG.news
        self.api_key = api_key or NEWS_API_KEY
        self._newsapi: Optional[NewsApiClient] = None
        self._vader = None
        self._finbert = None

    # ── Lazy init ─────────────────────────────────────────────────────────────

    def _get_newsapi(self) -> NewsApiClient:
        if self._newsapi is None:
            self._newsapi = NewsApiClient(api_key=self.api_key)
        return self._newsapi

    def _get_sentiment_analyzer(self):
        if self.cfg.sentiment_model == "finbert":
            if self._finbert is None:
                self._finbert = _get_finbert()
            return self._finbert, "finbert"
        if self._vader is None:
            self._vader = _get_vader()
        return self._vader, "vader"

    # ── Score Sentiment ───────────────────────────────────────────────────────

    def _score_text_vader(self, analyzer, text: str) -> Dict:
        """Score a text snippet using VADER."""
        if analyzer is None or not text:
            return {"compound": 0.0, "pos": 0.0, "neu": 0.0, "neg": 0.0, "label": "neutral"}
        scores = analyzer.polarity_scores(text)
        compound = scores["compound"]
        label = "positive" if compound >= 0.05 else "negative" if compound <= -0.05 else "neutral"
        return {
            "compound": compound,
            "pos": scores["pos"],
            "neu": scores["neu"],
            "neg": scores["neg"],
            "label": label,
        }

    def _score_text_finbert(self, pipeline, text: str) -> Dict:
        """Score a text snippet using FinBERT."""
        if pipeline is None or not text:
            return {"compound": 0.0, "pos": 0.0, "neu": 0.0, "neg": 0.0, "label": "neutral"}
        try:
            text_trunc = text[:512]  # FinBERT max tokens
            result = pipeline(text_trunc)[0]
            label = result["label"].lower()
            score = result["score"]
            compound = score if label == "positive" else -score if label == "negative" else 0.0
            return {
                "compound": compound,
                "pos": score if label == "positive" else 0.0,
                "neu": score if label == "neutral" else 0.0,
                "neg": score if label == "negative" else 0.0,
                "label": label,
            }
        except Exception as e:
            logger.debug(f"FinBERT scoring error: {e}")
            return {"compound": 0.0, "pos": 0.0, "neu": 0.0, "neg": 0.0, "label": "neutral"}

    def score_text(self, text: str) -> Dict:
        analyzer, model_type = self._get_sentiment_analyzer()
        if model_type == "finbert":
            return self._score_text_finbert(analyzer, text)
        return self._score_text_vader(analyzer, text)

    # ── Ticker Matching ───────────────────────────────────────────────────────

    def _match_tickers(self, text: str) -> List[str]:
        """Find which tickers are mentioned in the article text."""
        if not text:
            return []
        matched = []
        for ticker, keywords in self.TICKER_KEYWORDS.items():
            if any(kw.lower() in text.lower() for kw in keywords):
                matched.append(ticker)
        return matched

    # ── Article Cleaning ──────────────────────────────────────────────────────

    @staticmethod
    def _clean_text(text: str) -> str:
        if not text:
            return ""
        text = re.sub(r"\s+", " ", text).strip()
        text = re.sub(r"[^\x00-\x7F]+", "", text)  # Remove non-ASCII
        return text[:1000]  # Cap length for model efficiency

    # ── NewsAPI Fetch ─────────────────────────────────────────────────────────

    def fetch_by_keyword(
        self,
        keyword: str,
        from_date: Optional[str] = None,
        to_date: Optional[str] = None,
        page_size: int = None,
    ) -> List[Dict]:
        """Fetch articles matching a keyword from NewsAPI."""
        newsapi = self._get_newsapi()
        page_size = page_size or self.cfg.page_size

        if from_date is None:
            from_dt = datetime.now() - timedelta(days=self.cfg.lookback_days)
            from_date = from_dt.strftime("%Y-%m-%d")
        to_date = to_date or datetime.now().strftime("%Y-%m-%d")

        try:
            response = newsapi.get_everything(
                q=keyword,
                language=self.cfg.language,
                from_param=from_date,
                to=to_date,
                page_size=min(page_size, 100),
                sort_by="publishedAt",
            )
            articles = response.get("articles", [])
            logger.debug(f"  '{keyword}': {len(articles)} articles")
            return articles
        except Exception as e:
            logger.warning(f"  NewsAPI error for '{keyword}': {e}")
            return []

    def fetch_by_sources(
        self,
        from_date: Optional[str] = None,
        page_size: int = None,
    ) -> List[Dict]:
        """Fetch top headlines from configured financial sources."""
        newsapi = self._get_newsapi()
        sources_str = ",".join(self.cfg.sources[:20])  # API limit: 20 sources

        try:
            response = newsapi.get_top_headlines(
                sources=sources_str,
                page_size=min(page_size or self.cfg.page_size, 100),
                language=self.cfg.language,
            )
            return response.get("articles", [])
        except Exception as e:
            logger.warning(f"  NewsAPI sources error: {e}")
            return []

    # ── Process Articles ──────────────────────────────────────────────────────

    def process_articles(
        self, articles: List[Dict], keyword: str = ""
    ) -> pd.DataFrame:
        """
        Score sentiment for a list of raw NewsAPI article dicts.

        Returns:
            DataFrame with sentiment scores and metadata
        """
        records = []
        for article in articles:
            title = self._clean_text(article.get("title", ""))
            desc = self._clean_text(article.get("description", ""))
            content = self._clean_text(article.get("content", ""))

            # Score on title + description (most reliable signal)
            combined_text = f"{title}. {desc}"
            scores = self.score_text(combined_text)

            # Also score title alone (stronger for headlines)
            title_scores = self.score_text(title)

            published_at = article.get("publishedAt", "")
            try:
                pub_date = pd.to_datetime(published_at)
            except Exception:
                pub_date = pd.NaT

            source_name = ""
            if isinstance(article.get("source"), dict):
                source_name = article["source"].get("name", "")

            tickers_mentioned = self._match_tickers(combined_text)

            record = {
                "published_at": pub_date,
                "title": title,
                "description": desc[:300],
                "url": article.get("url", ""),
                "source": source_name,
                "query_keyword": keyword,
                "tickers_mentioned": ",".join(tickers_mentioned),
                # Combined sentiment
                "sentiment_compound": scores["compound"],
                "sentiment_label": scores["label"],
                "sentiment_positive": scores["pos"],
                "sentiment_neutral": scores["neu"],
                "sentiment_negative": scores["neg"],
                # Title-only sentiment (leading indicator)
                "title_sentiment": title_scores["compound"],
                "title_label": title_scores["label"],
            }
            records.append(record)

        df = pd.DataFrame(records)
        if not df.empty:
            df = df.sort_values("published_at", ascending=False)
        return df

    # ── Aggregate to Daily Signal ─────────────────────────────────────────────

    def aggregate_daily_sentiment(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Aggregate article-level scores to daily sentiment signals.

        Returns:
            DataFrame indexed by date with aggregated signals per source/keyword
        """
        if df.empty:
            return pd.DataFrame()

        df = df.copy()
        df["date"] = pd.to_datetime(df["published_at"]).dt.normalize()

        agg = df.groupby("date").agg(
            article_count=("sentiment_compound", "count"),
            sentiment_mean=("sentiment_compound", "mean"),
            sentiment_median=("sentiment_compound", "median"),
            sentiment_std=("sentiment_compound", "std"),
            positive_pct=("sentiment_label", lambda x: (x == "positive").mean()),
            negative_pct=("sentiment_label", lambda x: (x == "negative").mean()),
            neutral_pct=("sentiment_label", lambda x: (x == "neutral").mean()),
            title_sentiment_mean=("title_sentiment", "mean"),
        ).reset_index()

        # Sentiment momentum (rolling 5-day vs 20-day)
        agg = agg.set_index("date").sort_index()
        agg["sentiment_5d_ma"] = agg["sentiment_mean"].rolling(5).mean()
        agg["sentiment_20d_ma"] = agg["sentiment_mean"].rolling(20).mean()
        agg["sentiment_momentum"] = agg["sentiment_5d_ma"] - agg["sentiment_20d_ma"]

        # Bull-bear spread
        agg["bull_bear_spread"] = agg["positive_pct"] - agg["negative_pct"]

        return agg

    # ── Full Collection Run ───────────────────────────────────────────────────

    def collect_all(self, save: bool = True) -> Dict[str, pd.DataFrame]:
        """Collect all news, score sentiment, aggregate to daily signals."""
        logger.info("=" * 60)
        logger.info("News Sentiment: Full Collection Run")
        logger.info("=" * 60)

        all_articles = []

        # Fetch by keyword
        for kw in self.cfg.keywords:
            articles = self.fetch_by_keyword(kw)
            processed = self.process_articles(articles, keyword=kw)
            all_articles.append(processed)
            time.sleep(0.5)  # Rate limiting

        # Fetch from premium sources
        source_articles = self.fetch_by_sources()
        processed_sources = self.process_articles(source_articles, keyword="top_headlines")
        all_articles.append(processed_sources)

        # Combine
        combined = safe_concat([df for df in all_articles if not df.empty], ignore_index=True)
        combined = combined.drop_duplicates(subset=["url"])

        # Aggregate
        daily_sentiment = self.aggregate_daily_sentiment(combined)

        results = {
            "articles": combined,
            "daily_sentiment": daily_sentiment,
        }

        if save and not combined.empty:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            save_dir = RAW_DIR / "news" / timestamp
            save_dir.mkdir(parents=True, exist_ok=True)

            combined.to_parquet(save_dir / "articles.parquet", compression="snappy")
            if not daily_sentiment.empty:
                daily_sentiment.to_parquet(save_dir / "daily_sentiment.parquet", compression="snappy")
            logger.info(f"News data saved → {save_dir}")

        logger.success(f"News collection complete: {len(combined)} articles, {len(daily_sentiment)} daily records")
        return results
