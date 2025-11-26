"""Social media scrapers for comment extraction."""

from .base import Platform, Comment, ScrapeResult, BaseScraper
from .youtube import YouTubeScraper


def get_scraper(url: str) -> BaseScraper:
    """Get the appropriate scraper for a given URL."""
    url_lower = url.lower()

    if "youtube.com" in url_lower or "youtu.be" in url_lower:
        return YouTubeScraper()
    else:
        raise ValueError(f"Unsupported platform. Currently only YouTube is supported.")


def validate_url(url: str) -> tuple[bool, str, str]:
    """
    Validate if URL is supported and return platform info.
    Returns: (is_valid, platform_name, error_message)
    """
    url_lower = url.lower()

    if "youtube.com" in url_lower or "youtu.be" in url_lower:
        return True, "YouTube", ""
    else:
        return False, "", "Unsupported platform. Currently only YouTube is supported."


__all__ = [
    "Platform",
    "Comment",
    "ScrapeResult",
    "BaseScraper",
    "YouTubeScraper",
    "get_scraper",
    "validate_url",
]
