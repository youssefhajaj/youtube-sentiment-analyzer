"""Instagram comment scraper using instaloader."""

import re
import os
from datetime import datetime
from typing import Optional
import asyncio
from dotenv import load_dotenv
from .base import BaseScraper, Comment, ScrapeResult, Platform

load_dotenv()


class InstagramScraper(BaseScraper):
    """Scraper for Instagram post comments using instaloader."""

    platform = Platform.INSTAGRAM

    def __init__(self, username: Optional[str] = None, password: Optional[str] = None):
        self.username = username or os.getenv("INSTAGRAM_USERNAME")
        self.password = password or os.getenv("INSTAGRAM_PASSWORD")
        self._loader = None

    @property
    def loader(self):
        """Lazy initialization of instaloader."""
        if self._loader is None:
            import instaloader
            self._loader = instaloader.Instaloader()

            # Try to login if credentials provided
            if self.username and self.password:
                try:
                    # Try to load existing session
                    self._loader.load_session_from_file(self.username)
                except FileNotFoundError:
                    try:
                        self._loader.login(self.username, self.password)
                        self._loader.save_session_to_file()
                    except Exception as e:
                        print(f"Instagram login failed: {e}")

        return self._loader

    def validate_url(self, url: str) -> bool:
        """Check if URL is a valid Instagram post URL."""
        patterns = [
            r"instagram\.com/p/([\w-]+)",
            r"instagram\.com/reel/([\w-]+)",
        ]
        return any(re.search(p, url) for p in patterns)

    @staticmethod
    def extract_id_from_url(url: str) -> Optional[str]:
        """Extract shortcode from Instagram URL."""
        patterns = [
            r"instagram\.com/p/([\w-]+)",
            r"instagram\.com/reel/([\w-]+)",
        ]
        for pattern in patterns:
            match = re.search(pattern, url)
            if match:
                return match.group(1)
        return None

    async def scrape(self, url: str, max_comments: int = 500) -> ScrapeResult:
        """Scrape comments from an Instagram post."""
        shortcode = self.extract_id_from_url(url)

        if not shortcode:
            return ScrapeResult(
                url=url,
                platform=self.platform,
                post_title="",
                post_author="",
                success=False,
                error_message="Could not extract post shortcode from URL",
            )

        try:
            import instaloader
            from instaloader import Post

            # Run the synchronous instaloader code in a thread
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(
                None,
                self._scrape_sync,
                shortcode,
                max_comments
            )
            return result

        except ImportError:
            return ScrapeResult(
                url=url,
                platform=self.platform,
                post_title="",
                post_author="",
                success=False,
                error_message="instaloader not installed. Run: pip install instaloader",
            )

    def _scrape_sync(self, shortcode: str, max_comments: int) -> ScrapeResult:
        """Synchronous scraping logic for instaloader."""
        import instaloader
        from instaloader import Post

        try:
            post = Post.from_shortcode(self.loader.context, shortcode)

            title = post.caption[:100] + "..." if post.caption and len(post.caption) > 100 else (post.caption or "Instagram Post")
            author = post.owner_username

            comments = []
            comment_count = 0

            for comment in post.get_comments():
                if comment_count >= max_comments:
                    break

                timestamp = None
                if comment.created_at_utc:
                    timestamp = comment.created_at_utc

                comments.append(
                    Comment(
                        text=comment.text,
                        author=comment.owner.username if comment.owner else "Unknown",
                        platform=self.platform,
                        likes=comment.likes_count if hasattr(comment, 'likes_count') else 0,
                        timestamp=timestamp,
                        reply_count=comment.answers.count if hasattr(comment, 'answers') else 0,
                        comment_id=str(comment.id),
                    )
                )
                comment_count += 1

            return ScrapeResult(
                url=f"https://instagram.com/p/{shortcode}",
                platform=self.platform,
                post_title=title,
                post_author=author,
                comments=comments,
                total_comments=len(comments),
                success=len(comments) > 0 or comment_count == 0,  # Success even if no comments
                error_message="" if comments else "No comments found (post may have comments disabled)",
            )

        except instaloader.exceptions.QueryReturnedNotFoundException:
            return ScrapeResult(
                url=f"https://instagram.com/p/{shortcode}",
                platform=self.platform,
                post_title="",
                post_author="",
                success=False,
                error_message="Post not found. It may be private or deleted.",
            )
        except instaloader.exceptions.LoginRequiredException:
            return ScrapeResult(
                url=f"https://instagram.com/p/{shortcode}",
                platform=self.platform,
                post_title="",
                post_author="",
                success=False,
                error_message="Login required. Set INSTAGRAM_USERNAME and INSTAGRAM_PASSWORD in .env file.",
            )
        except instaloader.exceptions.ConnectionException as e:
            return ScrapeResult(
                url=f"https://instagram.com/p/{shortcode}",
                platform=self.platform,
                post_title="",
                post_author="",
                success=False,
                error_message=f"Connection error: {str(e)}. You may be rate-limited.",
            )
        except Exception as e:
            return ScrapeResult(
                url=f"https://instagram.com/p/{shortcode}",
                platform=self.platform,
                post_title="",
                post_author="",
                success=False,
                error_message=f"Error scraping Instagram: {str(e)}",
            )
