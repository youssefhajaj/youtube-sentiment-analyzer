"""TikTok comment scraper using yt-dlp."""

import re
import asyncio
from datetime import datetime
from typing import Optional
from .base import BaseScraper, Comment, ScrapeResult, Platform


class TikTokScraper(BaseScraper):
    """Scraper for TikTok video comments using yt-dlp."""

    platform = Platform.TIKTOK

    def validate_url(self, url: str) -> bool:
        """Check if URL is a valid TikTok video URL."""
        patterns = [
            r"tiktok\.com/@[\w.-]+/video/(\d+)",
            r"tiktok\.com/t/(\w+)",
            r"vm\.tiktok\.com/(\w+)",
        ]
        return any(re.search(p, url) for p in patterns)

    @staticmethod
    def extract_id_from_url(url: str) -> Optional[str]:
        """Extract video ID from TikTok URL."""
        match = re.search(r"/video/(\d+)", url)
        if match:
            return match.group(1)
        return None

    def _scrape_with_ytdlp(self, url: str, max_comments: int) -> tuple[str, str, list[Comment]]:
        """Scrape comments using yt-dlp."""
        try:
            import yt_dlp

            comments = []
            title = "TikTok Video"
            author = "Unknown"

            ydl_opts = {
                'quiet': True,
                'no_warnings': True,
                'extract_flat': False,
                'getcomments': True,
                'extractor_args': {
                    'tiktok': {
                        'max_comments': [str(max_comments)],
                    }
                },
            }

            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=False)

                if info:
                    title = info.get('title', info.get('description', 'TikTok Video'))[:100]
                    author = info.get('uploader', info.get('creator', 'Unknown'))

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
            error_msg = str(e)
            if "HTTP Error 403" in error_msg or "blocked" in error_msg.lower():
                raise Exception("TikTok is blocking requests from this server. Try a different video or use a VPN.")
            raise Exception(f"TikTok scraping error: {error_msg}")

    async def scrape(self, url: str, max_comments: int = 500) -> ScrapeResult:
        """Scrape comments from a TikTok video."""
        if not self.validate_url(url):
            return ScrapeResult(
                url=url,
                platform=self.platform,
                post_title="",
                post_author="",
                success=False,
                error_message="Invalid TikTok URL",
            )

        try:
            loop = asyncio.get_event_loop()
            title, author, comments = await loop.run_in_executor(
                None,
                self._scrape_with_ytdlp,
                url,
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
                error_message="" if comments else "No comments found (video may have comments disabled or TikTok is blocking)",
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
