"""YouTube comment scraper - uses yt-dlp (no API key required)."""

import os
import re
import json
import asyncio
from datetime import datetime
from typing import Optional
from dotenv import load_dotenv
from .base import BaseScraper, Comment, ScrapeResult, Platform

load_dotenv()


class YouTubeScraper(BaseScraper):
    """Scraper for YouTube video comments using yt-dlp - no API key required."""

    platform = Platform.YOUTUBE

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv("YOUTUBE_API_KEY")

    def validate_url(self, url: str) -> bool:
        """Check if URL is a valid YouTube video URL."""
        patterns = [
            r"youtube\.com/watch\?v=[\w-]+",
            r"youtu\.be/[\w-]+",
            r"youtube\.com/shorts/[\w-]+",
        ]
        return any(re.search(p, url) for p in patterns)

    @staticmethod
    def extract_id_from_url(url: str) -> Optional[str]:
        """Extract video ID from YouTube URL."""
        patterns = [
            r"youtube\.com/watch\?v=([\w-]+)",
            r"youtu\.be/([\w-]+)",
            r"youtube\.com/shorts/([\w-]+)",
            r"[?&]v=([\w-]+)",
        ]
        for pattern in patterns:
            match = re.search(pattern, url)
            if match:
                return match.group(1)
        return None

    def _scrape_with_ytdlp(self, video_id: str, max_comments: int) -> tuple[str, str, list[Comment]]:
        """Scrape comments using yt-dlp."""
        try:
            import yt_dlp

            comments = []
            title = "YouTube Video"
            author = "Unknown"

            ydl_opts = {
                'quiet': True,
                'no_warnings': True,
                'extract_flat': False,
                'getcomments': True,
                'extractor_args': {
                    'youtube': {
                        'max_comments': [str(max_comments), 'all', '100', '100'],
                    }
                },
            }

            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                url = f"https://www.youtube.com/watch?v={video_id}"
                info = ydl.extract_info(url, download=False)

                if info:
                    title = info.get('title', 'YouTube Video')
                    author = info.get('uploader', 'Unknown')

                    # Extract comments
                    raw_comments = info.get('comments', [])
                    for c in raw_comments[:max_comments]:
                        timestamp = None
                        if c.get('timestamp'):
                            try:
                                timestamp = datetime.fromtimestamp(c['timestamp'])
                            except Exception:
                                pass

                        comments.append(Comment(
                            text=c.get('text', ''),
                            author=c.get('author', 'Unknown'),
                            platform=self.platform,
                            likes=c.get('like_count', 0) or 0,
                            timestamp=timestamp,
                            reply_count=0,
                            comment_id=c.get('id', ''),
                        ))

            return title, author, comments

        except ImportError:
            raise Exception("yt-dlp not installed. Run: pip install yt-dlp")
        except Exception as e:
            raise Exception(f"yt-dlp error: {str(e)}")

    async def scrape(self, url: str, max_comments: int = 500) -> ScrapeResult:
        """Scrape comments from a YouTube video."""
        video_id = self.extract_id_from_url(url)

        if not video_id:
            return ScrapeResult(
                url=url,
                platform=self.platform,
                post_title="",
                post_author="",
                success=False,
                error_message="Could not extract video ID from URL",
            )

        try:
            # Run yt-dlp in a thread to not block async
            loop = asyncio.get_event_loop()
            title, author, comments = await loop.run_in_executor(
                None,
                self._scrape_with_ytdlp,
                video_id,
                max_comments
            )

            return ScrapeResult(
                url=url,
                platform=self.platform,
                post_title=title,
                post_author=author,
                comments=comments,
                total_comments=len(comments),
                success=len(comments) > 0,
                error_message="" if comments else "No comments found (video may have comments disabled)",
            )

        except Exception as e:
            return ScrapeResult(
                url=url,
                platform=self.platform,
                post_title="",
                post_author="",
                success=False,
                error_message=str(e),
            )
