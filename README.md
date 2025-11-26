# YouTube Sentiment Analyzer

<div align="center">

<img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
<img src="https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI">
<img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch">
<img src="https://img.shields.io/badge/Transformers-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" alt="Transformers">
<img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge" alt="License">

<br><br>

**AI-powered sentiment analysis for YouTube video comments**

**Supports Arabic, Darija (Moroccan Arabic), French & English**

<br>

[Features](#-features) | [Demo](#-demo) | [Installation](#-installation) | [Usage](#-usage) | [API](#-api-documentation)

<br>

---

**Developed by [Youssef Hajaj](https://github.com/youssefhajaj)**

---

</div>

## Overview

YouTube Sentiment Analyzer is a full-stack web application that analyzes the sentiment of YouTube video comments using state-of-the-art NLP models. Simply paste a YouTube URL and get instant insights into how viewers feel about the content.

The application is specifically designed to handle **multilingual comments**, with special support for **Arabic and Darija (Moroccan Arabic)** - making it perfect for analyzing content from the MENA region.

## Features

- **YouTube Video Analysis** - Analyze comments from any public YouTube video or Short
- **Multilingual Support** - Handles Arabic, Darija, French, and English seamlessly
- **Real-Time Dashboard** - Beautiful, responsive web interface with live progress updates
- **GPU Accelerated** - Leverages NVIDIA GPUs for fast inference (with CPU fallback)
- **Comprehensive Analytics**:
  - Sentiment distribution (positive/neutral/negative percentages)
  - Language breakdown with automatic detection
  - Top keywords with sentiment correlation
  - Top positive and negative comments
  - Interactive charts and visualizations
- **Export Options** - Download results as CSV or JSON for further analysis
- **REST API** - Full API access for integration with other applications

## Screenshots

### URL Input & Platform Detection
Paste any YouTube video URL and the app automatically detects the platform and validates the URL in real-time.

<p align="center">
  <img src="images/1.png" alt="URL Input" width="800">
</p>

### Real-Time Analysis Progress
Watch the progress as comments are scraped and analyzed with live status updates.

<p align="center">
  <img src="images/2.png" alt="Analysis Progress" width="800">
</p>

### Complete Analytics Dashboard
Get comprehensive insights including sentiment percentages, language breakdown, top keywords, and detailed comment analysis.

<p align="center">
  <img src="images/3.png" alt="Full Dashboard" width="800">
</p>

### Interactive Charts
Beautiful donut and pie charts showing sentiment distribution and language breakdown with Darija detection.

<p align="center">
  <img src="images/4.png" alt="Charts" width="800">
</p>

### Top Comments & Export
View the most positive and negative comments with confidence scores, and export all data to CSV or JSON.

<p align="center">
  <img src="images/5.png" alt="Top Comments" width="800">
</p>

## Tech Stack

| Component | Technology |
|-----------|------------|
| **Backend** | FastAPI, Python 3.10+ |
| **ML Framework** | PyTorch, Transformers |
| **Arabic NLP** | CAMeL-Lab BERT Models |
| **Multilingual NLP** | nlptown Multilingual BERT |
| **Scraping** | yt-dlp |
| **Frontend** | HTML5, TailwindCSS, Chart.js |

## Architecture

```
                                    +-------------------+
                                    |   Web Frontend    |
                                    |   (HTML/JS/CSS)   |
                                    +--------+----------+
                                             |
                                             v
+------------------+              +-------------------+              +------------------+
|    YouTube       |  Comments   |    FastAPI        |  Analysis   |   ML Pipeline    |
|    yt-dlp        | ---------> |    Backend        | ---------> |   (PyTorch)      |
|    Scraper       |             |    REST API       |             |   BERT Models    |
+------------------+              +-------------------+              +------------------+
                                             |
                                             v
                                  +-------------------+
                                  | Analytics Engine  |
                                  | Charts & Stats    |
                                  +-------------------+
```

## Installation

### Prerequisites

- Python 3.10 or higher
- NVIDIA GPU with CUDA 12.x (recommended) or CPU
- 8GB+ RAM (16GB recommended)
- Internet connection for scraping

### Quick Start

1. **Clone the repository**
```bash
git clone https://github.com/youssefhajaj/youtube-sentiment-analyzer.git
cd youtube-sentiment-analyzer
```

2. **Create virtual environment**
```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
venv\Scripts\activate     # Windows
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Run the application**
```bash
python -m uvicorn api.main:app --host 0.0.0.0 --port 8000
```

5. **Open in browser**
```
http://localhost:8000
```

That's it! No API keys required.

### Requirements

```
fastapi>=0.100.0
uvicorn>=0.22.0
torch>=2.0.0
transformers>=4.30.0
yt-dlp>=2023.7.6
pandas>=2.0.0
pydantic>=2.0.0
requests>=2.31.0
aiohttp>=3.8.0
```

## Usage

### Web Interface

1. Open `http://localhost:8000` in your browser
2. Paste a YouTube video URL (supports regular videos and Shorts)
3. Click "Analyze"
4. Wait for the analysis to complete (progress bar shows status)
5. View the sentiment breakdown, charts, and top comments
6. Export results as CSV or JSON

### Supported URL Formats

```
https://www.youtube.com/watch?v=VIDEO_ID
https://youtu.be/VIDEO_ID
https://www.youtube.com/shorts/VIDEO_ID
```

### Python API

```python
import asyncio
from scrapers import get_scraper
from ml.sentiment import get_analyzer
from analytics.engine import AnalyticsEngine

async def analyze_video(url: str):
    # Get YouTube scraper
    scraper = get_scraper(url)

    # Scrape comments
    result = await scraper.scrape(url, max_comments=500)

    if not result.success:
        print(f"Error: {result.error_message}")
        return

    # Analyze sentiment
    analyzer = get_analyzer()
    sentiments = analyzer.analyze_batch([c.text for c in result.comments])

    # Generate analytics
    engine = AnalyticsEngine()
    analytics = engine.analyze(result, sentiments)

    # Print results
    print(f"Total comments: {analytics.total_comments}")
    print(f"Positive: {analytics.sentiment_stats['positive']['percentage']}%")
    print(f"Neutral: {analytics.sentiment_stats['neutral']['percentage']}%")
    print(f"Negative: {analytics.sentiment_stats['negative']['percentage']}%")

    return analytics

# Run analysis
asyncio.run(analyze_video("https://www.youtube.com/watch?v=dQw4w9WgXcQ"))
```

### REST API

```bash
# Start async analysis (recommended for videos with many comments)
curl -X POST http://localhost:8000/api/analyze \
  -H "Content-Type: application/json" \
  -d '{"url": "https://www.youtube.com/watch?v=VIDEO_ID", "max_comments": 500}'

# Response: {"success": true, "job_id": "job_123"}

# Check job status
curl http://localhost:8000/api/jobs/job_123

# Synchronous analysis (for quick tests)
curl -X POST http://localhost:8000/api/analyze/sync \
  -H "Content-Type: application/json" \
  -d '{"url": "https://www.youtube.com/watch?v=VIDEO_ID", "max_comments": 100}'

# Analyze single text
curl -X POST http://localhost:8000/api/analyze/text \
  -H "Content-Type: application/json" \
  -d '{"text": "This video is amazing!"}'
```

## API Documentation

### Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Web dashboard |
| `GET` | `/health` | Health check |
| `GET` | `/api/platforms` | List supported platforms |
| `GET` | `/api/validate?url=...` | Validate URL |
| `POST` | `/api/analyze` | Start async analysis |
| `POST` | `/api/analyze/sync` | Synchronous analysis |
| `GET` | `/api/jobs/{id}` | Get job status |
| `POST` | `/api/analyze/text` | Analyze single text |
| `GET` | `/api/export/{id}/csv` | Export as CSV |
| `GET` | `/api/export/{id}/json` | Export as JSON |

### Response Format

```json
{
  "success": true,
  "message": "Analyzed 500 comments",
  "data": {
    "platform": "youtube",
    "post_title": "Video Title",
    "post_author": "Channel Name",
    "total_comments": 500,
    "sentiment_stats": {
      "positive": {"count": 225, "percentage": 45.0},
      "neutral": {"count": 160, "percentage": 32.0},
      "negative": {"count": 115, "percentage": 23.0}
    },
    "language_breakdown": [
      {"language": "en", "count": 300, "percentage": 60.0},
      {"language": "ar", "count": 120, "percentage": 24.0},
      {"language": "fr", "count": 80, "percentage": 16.0}
    ],
    "top_keywords": [
      {"word": "amazing", "count": 45, "sentiment_breakdown": {...}},
      {"word": "love", "count": 38, "sentiment_breakdown": {...}}
    ],
    "top_positive_comments": [...],
    "top_negative_comments": [...]
  }
}
```

## ML Models

| Language | Model | Description |
|----------|-------|-------------|
| Arabic/Darija | `CAMeL-Lab/bert-base-arabic-camelbert-mix-sentiment` | State-of-the-art Arabic sentiment model trained on mixed Arabic dialects |
| French/English | `nlptown/bert-base-multilingual-uncased-sentiment` | Multilingual model supporting 6 languages |

### Language Detection

The system automatically detects the language of each comment:
- **Arabic (ar)** - Modern Standard Arabic
- **Darija (ary)** - Moroccan Arabic dialect
- **French (fr)** - French language
- **English (en)** - English language

## Project Structure

```
youtube-sentiment-analyzer/
├── api/
│   └── main.py              # FastAPI application & routes
├── scrapers/
│   ├── __init__.py          # Scraper factory
│   ├── base.py              # Base scraper class & data models
│   └── youtube.py           # YouTube scraper using yt-dlp
├── ml/
│   └── sentiment.py         # Sentiment analysis with BERT models
├── analytics/
│   └── engine.py            # Analytics generation & statistics
├── frontend/
│   └── index.html           # Web dashboard (single-page app)
├── requirements.txt         # Python dependencies
└── README.md               # This file
```

## Troubleshooting

### Common Issues

**1. "No comments found"**
- The video might have comments disabled
- Try a different video with active comments

**2. CUDA out of memory**
- The system will automatically fall back to CPU
- Or reduce `max_comments` parameter

**3. Slow analysis**
- First run downloads ML models (~1GB)
- Subsequent runs are much faster
- Use GPU for best performance

**4. yt-dlp errors**
- Update yt-dlp: `pip install -U yt-dlp`
- Some videos may be region-restricted

## Performance

| Hardware | Comments | Time |
|----------|----------|------|
| RTX 4090 | 500 | ~15s |
| RTX 3080 | 500 | ~25s |
| CPU (i7) | 500 | ~60s |

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- [CAMeL Lab](https://github.com/CAMeL-Lab) - Arabic NLP research and models
- [Hugging Face](https://huggingface.co/) - Transformers library and model hub
- [FastAPI](https://fastapi.tiangolo.com/) - Modern Python web framework
- [yt-dlp](https://github.com/yt-dlp/yt-dlp) - YouTube content extraction

---

<div align="center">

**Developed with passion by [Youssef Hajaj](https://github.com/youssefhajaj)**

Made in Morocco

<br>

If you find this project useful, please consider giving it a star!

<br>

[Report Bug](https://github.com/youssefhajaj/youtube-sentiment-analyzer/issues) | [Request Feature](https://github.com/youssefhajaj/youtube-sentiment-analyzer/issues)

</div>
