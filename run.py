#!/usr/bin/env python3
"""Run the Social Media Sentiment Analyzer server."""

import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import uvicorn

if __name__ == "__main__":
    print("=" * 60)
    print("  Social Media Sentiment Analyzer")
    print("  Starting server at http://localhost:8000")
    print("=" * 60)
    print()

    uvicorn.run(
        "api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info",
    )
