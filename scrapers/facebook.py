"""Facebook comment scraper using yt-dlp."""

import re
import asyncio
import requests
from datetime import datetime
from typing import Optional
from .base import BaseScraper, Comment, ScrapeResult, Platform


class FacebookScraper(BaseScraper):
    """Scraper for Facebook video comments using yt-dlp."""

    platform = Platform.FACEBOOK

    def validate_url(self, url: str) -> bool:
        """Check if URL is a valid Facebook video/post URL."""
        patterns = [
            r"facebook\.com/.+/videos/",
            r"facebook\.com/watch",
            r"facebook\.com/.+/posts/",
            r"fb\.watch/",
            r"facebook\.com/reel/",
            r"facebook\.com/share/",
        ]
        return any(re.search(p, url) for p in patterns)

    def _resolve_share_url(self, url: str) -> str:
        """Resolve Facebook share URLs to their actual destination."""
        if "facebook.com/share/" in url:
            try:
                response = requests.head(url, allow_redirects=True, timeout=10)
                return response.url
            except Exception:
                return url
        return url

    def _is_video_url(self, url: str) -> bool:
        """Check if URL points to a video (not a text/image post)."""
        video_patterns = [
            r"facebook\.com/.+/videos/",
            r"facebook\.com/watch",
            r"fb\.watch/",
            r"facebook\.com/reel/",
        ]
        return any(re.search(p, url) for p in video_patterns)

    @staticmethod
    def extract_id_from_url(url: str) -> Optional[str]:
        """Extract video/post ID from Facebook URL."""
        patterns = [
            r"videos/(\d+)",
            r"posts/(\d+)",
            r"reel/(\d+)",
            r"v=(\d+)",
        ]
        for pattern in patterns:
            match = re.search(pattern, url)
            if match:
                return match.group(1)
        # Return the full URL as ID if no pattern matches
        return url

    def _scrape_with_ytdlp(self, url: str, max_comments: int) -> tuple[str, str, list[Comment]]:
        """Scrape comments using yt-dlp."""
        try:
            import yt_dlp

            comments = []
            title = "Facebook Video"
            author = "Unknown"

            ydl_opts = {
                'quiet': True,
                'no_warnings': True,
                'extract_flat': False,
                'getcomments': True,
                'extractor_args': {
                    'facebook': {
                        'max_comments': [str(max_comments)],
                    }
                },
            }

            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=False)

                if info:
                    title = info.get('title', 'Facebook Video')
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
            raise Exception(f"Facebook scraping error: {str(e)}")

    async def scrape(self, url: str, max_comments: int = 500) -> ScrapeResult:
        """Scrape comments from a Facebook video."""
        if not self.validate_url(url):
            return ScrapeResult(
                url=url,
                platform=self.platform,
                post_title="",
                post_author="",
                success=False,
                error_message="Invalid Facebook URL. Supported: videos, reels, watch",
            )

        # Resolve share URLs to actual destination
        resolved_url = self._resolve_share_url(url)

        # Check if it's a video URL (yt-dlp only works with videos)
        if not self._is_video_url(resolved_url):
            return ScrapeResult(
                url=url,
                platform=self.platform,
                post_title="",
                post_author="",
                success=False,
                error_message="Facebook text/image posts are not supported. Only VIDEO posts (videos, reels, watch) can be analyzed.",
            )

        try:
            loop = asyncio.get_event_loop()
            title, author, comments = await loop.run_in_executor(
                None,
                self._scrape_with_ytdlp,
                resolved_url,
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
                error_message="" if comments else "No comments found (video may be private or have comments disabled)",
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
