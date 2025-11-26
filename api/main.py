"""FastAPI backend for Social Media Sentiment Analyzer."""

import asyncio
from contextlib import asynccontextmanager
from typing import Optional
from datetime import datetime

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, HttpUrl
import uvicorn

from scrapers import get_scraper, Platform
from ml.sentiment import get_analyzer, MultilingualSentimentAnalyzer
from analytics.engine import AnalyticsEngine, AnalyticsResult


# Global instances
analyzer: Optional[MultilingualSentimentAnalyzer] = None
analytics_engine: Optional[AnalyticsEngine] = None

# Cache for results
results_cache: dict[str, AnalyticsResult] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize models on startup."""
    global analyzer, analytics_engine
    print("Loading ML models...")
    analyzer = get_analyzer()
    analytics_engine = AnalyticsEngine()
    print("Models loaded successfully!")
    yield
    print("Shutting down...")


app = FastAPI(
    title="Social Media Sentiment Analyzer",
    description="Analyze sentiment of comments from TikTok, YouTube, Instagram, and more",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Request/Response models
class AnalyzeRequest(BaseModel):
    url: str
    max_comments: int = 500

    class Config:
        json_schema_extra = {
            "example": {
                "url": "https://www.tiktok.com/@user/video/1234567890",
                "max_comments": 500,
            }
        }


class AnalyzeResponse(BaseModel):
    success: bool
    message: str
    data: Optional[dict] = None
    job_id: Optional[str] = None


class JobStatus(BaseModel):
    job_id: str
    status: str  # "pending", "processing", "completed", "failed"
    progress: int  # 0-100
    result: Optional[dict] = None
    error: Optional[str] = None


# In-memory job storage (use Redis in production)
jobs: dict[str, JobStatus] = {}


@app.get("/")
async def root():
    """Serve the frontend."""
    return FileResponse("frontend/index.html")


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "models_loaded": analyzer is not None,
    }


@app.get("/api/platforms")
async def get_supported_platforms():
    """Get list of supported platforms."""
    return {
        "platforms": [
            {
                "id": "youtube",
                "name": "YouTube",
                "url_patterns": ["youtube.com/watch?v=*", "youtu.be/*", "youtube.com/shorts/*"],
                "status": "supported",
            },
        ]
    }


@app.get("/api/validate")
async def validate_url_endpoint(url: str):
    """Validate if a URL is supported."""
    from scrapers import validate_url
    is_valid, platform, error = validate_url(url)
    return {
        "valid": is_valid,
        "platform": platform,
        "error": error,
    }


async def process_analysis(job_id: str, url: str, max_comments: int):
    """Background task to process sentiment analysis."""
    global analyzer, analytics_engine

    try:
        jobs[job_id].status = "processing"
        jobs[job_id].progress = 10

        # Get appropriate scraper
        try:
            scraper = get_scraper(url)
        except ValueError as e:
            jobs[job_id].status = "failed"
            jobs[job_id].error = str(e)
            return

        jobs[job_id].progress = 20

        # Scrape comments
        scrape_result = await scraper.scrape(url, max_comments=max_comments)

        if not scrape_result.success:
            jobs[job_id].status = "failed"
            jobs[job_id].error = scrape_result.error_message
            return

        jobs[job_id].progress = 50

        # Analyze sentiment
        texts = [c.text for c in scrape_result.comments]
        sentiment_results = analyzer.analyze_batch(texts)

        jobs[job_id].progress = 80

        # Generate analytics
        analytics = analytics_engine.analyze(scrape_result, sentiment_results)

        jobs[job_id].progress = 100
        jobs[job_id].status = "completed"
        jobs[job_id].result = analytics.to_dict()

        # Cache the result
        results_cache[job_id] = analytics

    except Exception as e:
        jobs[job_id].status = "failed"
        jobs[job_id].error = str(e)


@app.post("/api/analyze", response_model=AnalyzeResponse)
async def analyze_url(request: AnalyzeRequest, background_tasks: BackgroundTasks):
    """
    Start sentiment analysis for a social media URL.

    Returns a job ID to track progress.
    """
    # Validate URL
    url = request.url.strip()
    if not url:
        raise HTTPException(status_code=400, detail="URL is required")

    # Check if URL is supported
    try:
        scraper = get_scraper(url)
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail="Unsupported URL. Currently only YouTube is supported.",
        )

    # Create job
    job_id = f"job_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{hash(url) % 10000}"
    jobs[job_id] = JobStatus(
        job_id=job_id,
        status="pending",
        progress=0,
    )

    # Start background processing
    background_tasks.add_task(process_analysis, job_id, url, request.max_comments)

    return AnalyzeResponse(
        success=True,
        message="Analysis started",
        job_id=job_id,
    )


@app.post("/api/analyze/sync", response_model=AnalyzeResponse)
async def analyze_url_sync(request: AnalyzeRequest):
    """
    Synchronous sentiment analysis (waits for completion).

    Use this for small analyses or testing.
    """
    global analyzer, analytics_engine

    url = request.url.strip()
    if not url:
        raise HTTPException(status_code=400, detail="URL is required")

    try:
        scraper = get_scraper(url)
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail="Unsupported URL. Currently only YouTube is supported.",
        )

    # Scrape comments
    scrape_result = await scraper.scrape(url, max_comments=request.max_comments)

    if not scrape_result.success:
        return AnalyzeResponse(
            success=False,
            message=scrape_result.error_message,
        )

    # Analyze sentiment
    texts = [c.text for c in scrape_result.comments]
    sentiment_results = analyzer.analyze_batch(texts)

    # Generate analytics
    analytics = analytics_engine.analyze(scrape_result, sentiment_results)

    return AnalyzeResponse(
        success=True,
        message=f"Analyzed {analytics.total_comments} comments",
        data=analytics.to_dict(),
    )


@app.get("/api/jobs/{job_id}", response_model=JobStatus)
async def get_job_status(job_id: str):
    """Get the status of an analysis job."""
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    return jobs[job_id]


@app.get("/api/export/{job_id}/csv")
async def export_csv(job_id: str):
    """Export analysis results as CSV."""
    if job_id not in results_cache:
        raise HTTPException(status_code=404, detail="Results not found")

    analytics = results_cache[job_id]
    df = AnalyticsEngine().to_dataframe(analytics)

    # Create CSV response
    csv_content = df.to_csv(index=False)

    return JSONResponse(
        content={"csv": csv_content, "filename": f"sentiment_analysis_{job_id}.csv"},
    )


@app.get("/api/export/{job_id}/json")
async def export_json(job_id: str):
    """Export analysis results as JSON."""
    if job_id not in results_cache:
        raise HTTPException(status_code=404, detail="Results not found")

    analytics = results_cache[job_id]
    return analytics.to_dict()


# Text analysis endpoint for testing
class TextAnalyzeRequest(BaseModel):
    text: str

    class Config:
        json_schema_extra = {
            "example": {
                "text": "هاد الفيديو زوين بزاف! I love it!",
            }
        }


@app.post("/api/analyze/text")
async def analyze_text(request: TextAnalyzeRequest):
    """
    Analyze sentiment of a single text.

    Useful for testing the model.
    """
    global analyzer

    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Text is required")

    result = analyzer.analyze_text(request.text)

    return {
        "text": result.text,
        "sentiment": result.sentiment.value,
        "confidence": round(result.confidence, 4),
        "language": result.language.value,
    }


# Mount static files (frontend)
try:
    app.mount("/static", StaticFiles(directory="frontend"), name="static")
except Exception:
    pass  # Frontend directory may not exist yet


if __name__ == "__main__":
    uvicorn.run(
        "api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
    )
