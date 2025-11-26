"""Analytics engine for processing sentiment results and generating insights."""

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Optional
from datetime import datetime
import pandas as pd

from ml.sentiment import SentimentLabel, Language, SentimentResult
from scrapers.base import Comment, ScrapeResult


@dataclass
class LanguageStats:
    """Statistics for a specific language."""
    language: Language
    count: int
    percentage: float
    positive_count: int = 0
    negative_count: int = 0
    neutral_count: int = 0


@dataclass
class SentimentStats:
    """Overall sentiment statistics."""
    total_comments: int
    positive_count: int
    positive_percentage: float
    negative_count: int
    negative_percentage: float
    neutral_count: int
    neutral_percentage: float
    average_confidence: float


@dataclass
class KeywordInfo:
    """Information about a keyword."""
    word: str
    count: int
    sentiment_breakdown: dict[str, int]  # {positive: X, negative: Y, neutral: Z}


@dataclass
class AnalyticsResult:
    """Complete analytics result for a scraped post."""
    url: str
    platform: str
    post_title: str
    post_author: str
    scraped_at: datetime
    total_comments: int

    # Sentiment stats
    sentiment_stats: SentimentStats

    # Language breakdown
    language_stats: list[LanguageStats]

    # Top keywords
    top_keywords: list[KeywordInfo]

    # Top positive comments
    top_positive_comments: list[dict]

    # Top negative comments
    top_negative_comments: list[dict]

    # Raw data for export
    comments_with_sentiment: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "url": self.url,
            "platform": self.platform,
            "post_title": self.post_title,
            "post_author": self.post_author,
            "scraped_at": self.scraped_at.isoformat(),
            "total_comments": self.total_comments,
            "sentiment_stats": {
                "total_comments": self.sentiment_stats.total_comments,
                "positive": {
                    "count": self.sentiment_stats.positive_count,
                    "percentage": round(self.sentiment_stats.positive_percentage, 2),
                },
                "negative": {
                    "count": self.sentiment_stats.negative_count,
                    "percentage": round(self.sentiment_stats.negative_percentage, 2),
                },
                "neutral": {
                    "count": self.sentiment_stats.neutral_count,
                    "percentage": round(self.sentiment_stats.neutral_percentage, 2),
                },
                "average_confidence": round(self.sentiment_stats.average_confidence, 4),
            },
            "language_breakdown": [
                {
                    "language": ls.language.value,
                    "count": ls.count,
                    "percentage": round(ls.percentage, 2),
                    "sentiment": {
                        "positive": ls.positive_count,
                        "negative": ls.negative_count,
                        "neutral": ls.neutral_count,
                    },
                }
                for ls in self.language_stats
            ],
            "top_keywords": [
                {
                    "word": kw.word,
                    "count": kw.count,
                    "sentiment_breakdown": kw.sentiment_breakdown,
                }
                for kw in self.top_keywords
            ],
            "top_positive_comments": self.top_positive_comments,
            "top_negative_comments": self.top_negative_comments,
        }


class AnalyticsEngine:
    """Engine for analyzing sentiment results and generating insights."""

    # Common stopwords for multiple languages
    STOPWORDS = {
        # English
        "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "do", "does", "did", "will", "would", "could",
        "should", "may", "might", "must", "shall", "can", "need", "dare",
        "to", "of", "in", "for", "on", "with", "at", "by", "from", "up",
        "about", "into", "over", "after", "this", "that", "these", "those",
        "i", "you", "he", "she", "it", "we", "they", "me", "him", "her",
        "us", "them", "my", "your", "his", "its", "our", "their", "and",
        "but", "or", "nor", "so", "yet", "both", "either", "neither", "not",
        "only", "own", "same", "than", "too", "very", "just", "also",
        # French
        "le", "la", "les", "un", "une", "des", "du", "de", "et", "est",
        "en", "que", "qui", "dans", "ce", "il", "je", "ne", "pas", "plus",
        "son", "se", "au", "sur", "pour", "par", "avec", "tout", "faire",
        "comme", "mais", "ou", "si", "leur", "cette", "bien", "sans",
        "aussi", "elle", "deux", "ces", "fait", "peut", "dont", "encore",
        # Arabic common words (transliterated patterns often seen)
        "في", "من", "على", "إلى", "عن", "مع", "هذا", "هذه", "التي", "الذي",
        "كان", "كانت", "يكون", "أن", "ما", "لا", "هو", "هي", "نحن", "هم",
        "أنا", "أنت", "كل", "بعض", "غير", "بين", "حتى", "إذا", "لكن",
        # Darija common
        "ديال", "هاد", "فين", "كيفاش", "علاش", "واش", "شي", "غير", "بزاف",
    }

    # Common emojis to track
    EMOJI_PATTERN = re.compile(
        "["
        "\U0001F600-\U0001F64F"  # emoticons
        "\U0001F300-\U0001F5FF"  # symbols & pictographs
        "\U0001F680-\U0001F6FF"  # transport & map symbols
        "\U0001F1E0-\U0001F1FF"  # flags
        "\U00002702-\U000027B0"
        "\U000024C2-\U0001F251"
        "]+",
        flags=re.UNICODE,
    )

    def __init__(self, min_keyword_length: int = 2, top_n_keywords: int = 20):
        self.min_keyword_length = min_keyword_length
        self.top_n_keywords = top_n_keywords

    def _extract_words(self, text: str) -> list[str]:
        """Extract meaningful words from text."""
        # Remove emojis for word extraction
        text = self.EMOJI_PATTERN.sub("", text)

        # Split on non-word characters (but keep Arabic)
        words = re.findall(r"[\w\u0600-\u06FF]+", text.lower())

        # Filter stopwords and short words
        words = [
            w for w in words
            if w not in self.STOPWORDS
            and len(w) >= self.min_keyword_length
            and not w.isdigit()
        ]

        return words

    def _calculate_keyword_sentiments(
        self,
        comments_data: list[tuple[str, SentimentResult]],
    ) -> list[KeywordInfo]:
        """Calculate keyword frequencies with sentiment breakdown."""
        keyword_data: dict[str, dict] = {}

        for text, sentiment_result in comments_data:
            words = self._extract_words(text)
            sentiment = sentiment_result.sentiment.value

            for word in set(words):  # Use set to count each word once per comment
                if word not in keyword_data:
                    keyword_data[word] = {
                        "count": 0,
                        "positive": 0,
                        "negative": 0,
                        "neutral": 0,
                    }
                keyword_data[word]["count"] += 1
                keyword_data[word][sentiment] += 1

        # Sort by count and get top N
        sorted_keywords = sorted(
            keyword_data.items(),
            key=lambda x: x[1]["count"],
            reverse=True,
        )[: self.top_n_keywords]

        return [
            KeywordInfo(
                word=word,
                count=data["count"],
                sentiment_breakdown={
                    "positive": data["positive"],
                    "negative": data["negative"],
                    "neutral": data["neutral"],
                },
            )
            for word, data in sorted_keywords
        ]

    def analyze(
        self,
        scrape_result: ScrapeResult,
        sentiment_results: list[SentimentResult],
    ) -> AnalyticsResult:
        """
        Generate complete analytics from scrape results and sentiment analysis.

        Args:
            scrape_result: The scraped comments data
            sentiment_results: Sentiment analysis results for each comment

        Returns:
            AnalyticsResult with full analytics breakdown
        """
        if len(scrape_result.comments) != len(sentiment_results):
            raise ValueError("Number of comments and sentiment results must match")

        total = len(sentiment_results)
        if total == 0:
            return self._empty_result(scrape_result)

        # Calculate sentiment stats
        positive_count = sum(1 for r in sentiment_results if r.sentiment == SentimentLabel.POSITIVE)
        negative_count = sum(1 for r in sentiment_results if r.sentiment == SentimentLabel.NEGATIVE)
        neutral_count = sum(1 for r in sentiment_results if r.sentiment == SentimentLabel.NEUTRAL)
        avg_confidence = sum(r.confidence for r in sentiment_results) / total

        sentiment_stats = SentimentStats(
            total_comments=total,
            positive_count=positive_count,
            positive_percentage=(positive_count / total) * 100,
            negative_count=negative_count,
            negative_percentage=(negative_count / total) * 100,
            neutral_count=neutral_count,
            neutral_percentage=(neutral_count / total) * 100,
            average_confidence=avg_confidence,
        )

        # Calculate language breakdown
        language_counts: Counter[Language] = Counter()
        language_sentiments: dict[Language, dict[str, int]] = {}

        for result in sentiment_results:
            language_counts[result.language] += 1
            if result.language not in language_sentiments:
                language_sentiments[result.language] = {"positive": 0, "negative": 0, "neutral": 0}
            language_sentiments[result.language][result.sentiment.value] += 1

        language_stats = [
            LanguageStats(
                language=lang,
                count=count,
                percentage=(count / total) * 100,
                positive_count=language_sentiments[lang]["positive"],
                negative_count=language_sentiments[lang]["negative"],
                neutral_count=language_sentiments[lang]["neutral"],
            )
            for lang, count in language_counts.most_common()
        ]

        # Calculate keywords
        comments_data = [
            (comment.text, sentiment)
            for comment, sentiment in zip(scrape_result.comments, sentiment_results)
        ]
        top_keywords = self._calculate_keyword_sentiments(comments_data)

        # Get top positive and negative comments
        comments_with_scores = [
            {
                "text": comment.text,
                "author": comment.author,
                "likes": comment.likes,
                "sentiment": sentiment.sentiment.value,
                "confidence": sentiment.confidence,
                "language": sentiment.language.value,
            }
            for comment, sentiment in zip(scrape_result.comments, sentiment_results)
        ]

        # Sort by confidence for most confident predictions
        positive_comments = [
            c for c in comments_with_scores if c["sentiment"] == "positive"
        ]
        negative_comments = [
            c for c in comments_with_scores if c["sentiment"] == "negative"
        ]

        # Sort by likes first, then confidence
        positive_comments.sort(key=lambda x: (x["likes"], x["confidence"]), reverse=True)
        negative_comments.sort(key=lambda x: (x["likes"], x["confidence"]), reverse=True)

        return AnalyticsResult(
            url=scrape_result.url,
            platform=scrape_result.platform.value,
            post_title=scrape_result.post_title,
            post_author=scrape_result.post_author,
            scraped_at=scrape_result.scraped_at,
            total_comments=total,
            sentiment_stats=sentiment_stats,
            language_stats=language_stats,
            top_keywords=top_keywords,
            top_positive_comments=positive_comments[:10],
            top_negative_comments=negative_comments[:10],
            comments_with_sentiment=comments_with_scores,
        )

    def _empty_result(self, scrape_result: ScrapeResult) -> AnalyticsResult:
        """Return an empty analytics result."""
        return AnalyticsResult(
            url=scrape_result.url,
            platform=scrape_result.platform.value,
            post_title=scrape_result.post_title,
            post_author=scrape_result.post_author,
            scraped_at=scrape_result.scraped_at,
            total_comments=0,
            sentiment_stats=SentimentStats(
                total_comments=0,
                positive_count=0,
                positive_percentage=0,
                negative_count=0,
                negative_percentage=0,
                neutral_count=0,
                neutral_percentage=0,
                average_confidence=0,
            ),
            language_stats=[],
            top_keywords=[],
            top_positive_comments=[],
            top_negative_comments=[],
            comments_with_sentiment=[],
        )

    def to_dataframe(self, analytics_result: AnalyticsResult) -> pd.DataFrame:
        """Convert comments with sentiment to a pandas DataFrame."""
        return pd.DataFrame(analytics_result.comments_with_sentiment)
