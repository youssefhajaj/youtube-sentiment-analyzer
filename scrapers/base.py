"""Base scraper class and common utilities."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional
from enum import Enum


class Platform(str, Enum):
    TIKTOK = "tiktok"
    YOUTUBE = "youtube"
    INSTAGRAM = "instagram"
    TWITTER = "twitter"
    FACEBOOK = "facebook"


@dataclass
class Comment:
    """Represents a single comment from any platform."""
    text: str
    author: str
    platform: Platform
    likes: int = 0
    timestamp: Optional[datetime] = None
    reply_count: int = 0
    comment_id: str = ""

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "author": self.author,
            "platform": self.platform.value,
            "likes": self.likes,
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
            "reply_count": self.reply_count,
            "comment_id": self.comment_id,
        }


@dataclass
class ScrapeResult:
    """Result of scraping a post/video."""
    url: str
    platform: Platform
    post_title: str
    post_author: str
    comments: list[Comment] = field(default_factory=list)
    total_comments: int = 0
    scraped_at: datetime = field(default_factory=datetime.now)
    success: bool = True
    error_message: str = ""

    def to_dict(self) -> dict:
        return {
            "url": self.url,
            "platform": self.platform.value,
            "post_title": self.post_title,
            "post_author": self.post_author,
            "comments": [c.to_dict() for c in self.comments],
            "total_comments": self.total_comments,
            "scraped_at": self.scraped_at.isoformat(),
            "success": self.success,
            "error_message": self.error_message,
        }


class BaseScraper(ABC):
    """Abstract base class for all platform scrapers."""

    platform: Platform

    @abstractmethod
    async def scrape(self, url: str, max_comments: int = 500) -> ScrapeResult:
        """Scrape comments from a given URL."""
        pass

    @abstractmethod
    def validate_url(self, url: str) -> bool:
        """Check if URL is valid for this platform."""
        pass

    @staticmethod
    def extract_id_from_url(url: str) -> str:
        """Extract the post/video ID from URL."""
        pass
