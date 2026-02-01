"""
FastAPI Backend
REST API for the dashboard and real-time predictions.
"""

import json
from pathlib import Path
from typing import Optional, Dict, Any
import sys

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = DATA_DIR / "models"
WEB_DIR = PROJECT_ROOT / "web"

# Initialize FastAPI app
app = FastAPI(
    title="Customer Support Ticket API",
    description="API for ticket classification, clustering, and analytics",
    version="1.0.0"
)

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global model instances (lazy loaded)
_classifier = None
_clusterer = None
_sentiment = None


# Pydantic models
class TicketInput(BaseModel):
    text: str


class ClassificationResult(BaseModel):
    priority: Dict[str, Any]
    queue: Dict[str, Any]
    type: Dict[str, Any]


class ClusterResult(BaseModel):
    cluster: int
    keywords: list
    position: Dict[str, float]


class SentimentResult(BaseModel):
    score: float
    label: str
    confidence: float


# Helper functions
def get_classifier():
    """Lazy load classifier."""
    global _classifier
    if _classifier is None:
        try:
            from models.classifier import TicketClassifier
            _classifier = TicketClassifier()
            _classifier.load_models()
        except Exception as e:
            print(f"Warning: Could not load classifier: {e}")
            _classifier = "error"
    return _classifier if _classifier != "error" else None


def get_clusterer():
    """Lazy load clusterer."""
    global _clusterer
    if _clusterer is None:
        try:
            from models.clustering import TicketClusterer
            _clusterer = TicketClusterer()
            _clusterer.load()
        except Exception as e:
            print(f"Warning: Could not load clusterer: {e}")
            _clusterer = "error"
    return _clusterer if _clusterer != "error" else None


def get_sentiment_analyzer():
    """Lazy load sentiment analyzer."""
    global _sentiment
    if _sentiment is None:
        try:
            from analysis.sentiment import SentimentAnalyzer
            _sentiment = SentimentAnalyzer()
        except Exception as e:
            print(f"Warning: Could not load sentiment analyzer: {e}")
            _sentiment = "error"
    return _sentiment if _sentiment != "error" else None


# API Routes
@app.get("/")
async def root():
    """Serve the main dashboard."""
    index_path = WEB_DIR / "index.html"
    if index_path.exists():
        return FileResponse(index_path)
    return {"message": "Customer Support Ticket API", "docs": "/docs"}


@app.get("/api/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "classifier_loaded": get_classifier() is not None,
        "clusterer_loaded": get_clusterer() is not None
    }


@app.post("/api/classify")
async def classify_ticket(ticket: TicketInput):
    """Classify a ticket by priority, department, and type."""
    classifier = get_classifier()
    
    if classifier is None:
        # Return mock data if classifier not available
        return {
            "priority": {"label": "Medium", "confidence": 0.75},
            "queue": {"label": "Technical Support", "confidence": 0.68},
            "type": {"label": "Request", "confidence": 0.82},
            "note": "Using mock predictions (model not loaded)"
        }
    
    try:
        predictions = classifier.predict(ticket.text)
        return predictions
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/cluster")
async def cluster_ticket(ticket: TicketInput):
    """Get cluster assignment for a ticket."""
    clusterer = get_clusterer()
    
    if clusterer is None:
        # Return mock data
        return {
            "cluster": 0,
            "keywords": ["technical", "support", "issue"],
            "position": {"x": 0.5, "y": -0.3},
            "note": "Using mock data (model not loaded)"
        }
    
    try:
        result = clusterer.predict(ticket.text)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/sentiment")
async def analyze_sentiment(ticket: TicketInput):
    """Analyze sentiment of a ticket."""
    analyzer = get_sentiment_analyzer()
    
    if analyzer is None:
        return {
            "score": 0.0,
            "label": "neutral",
            "confidence": 0.5,
            "note": "Using mock data"
        }
    
    try:
        result = analyzer.analyze(ticket.text)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/analyze")
async def full_analysis(ticket: TicketInput):
    """Perform full analysis: classification, clustering, and sentiment."""
    results = {}
    
    # Classification
    classifier = get_classifier()
    if classifier:
        try:
            results["classification"] = classifier.predict(ticket.text)
        except:
            results["classification"] = None
    
    # Clustering
    clusterer = get_clusterer()
    if clusterer:
        try:
            results["cluster"] = clusterer.predict(ticket.text)
        except:
            results["cluster"] = None
    
    # Sentiment
    analyzer = get_sentiment_analyzer()
    if analyzer:
        try:
            results["sentiment"] = analyzer.analyze(ticket.text)
        except:
            results["sentiment"] = None
    
    return results


@app.get("/api/analytics")
async def get_analytics():
    """Get dashboard analytics data."""
    analytics_path = PROCESSED_DIR / "analytics.json"
    
    if analytics_path.exists():
        with open(analytics_path, 'r') as f:
            return json.load(f)
    
    # Return sample analytics if file doesn't exist
    return {
        "overview": {
            "total_tickets": 1000,
            "priority_distribution": {"Low": 400, "Medium": 450, "Critical": 150},
            "queue_distribution": {
                "Technical Support": 250,
                "Customer Service": 200,
                "Billing and Payments": 150,
                "Product Support": 150,
                "IT Support": 100,
                "Other": 150
            },
            "type_distribution": {
                "Request": 400,
                "Incident": 300,
                "Problem": 200,
                "Change": 100
            }
        },
        "note": "Sample data - run analytics.py for real data"
    }


@app.get("/api/clusters")
async def get_cluster_data():
    """Get cluster visualization data."""
    viz_path = PROCESSED_DIR / "cluster_viz_data.csv"
    
    if viz_path.exists():
        import pandas as pd
        df = pd.read_csv(viz_path)
        return {
            "data": df.to_dict(orient='records'),
            "total": len(df)
        }
    
    # Return sample data
    return {
        "data": [],
        "note": "Run clustering.py to generate visualization data"
    }


@app.get("/api/sentiment-stats")
async def get_sentiment_stats():
    """Get sentiment statistics."""
    stats_path = PROCESSED_DIR / "sentiment_stats.json"
    
    if stats_path.exists():
        with open(stats_path, 'r') as f:
            return json.load(f)
    
    return {
        "overall": {
            "distribution": {"positive": 30, "neutral": 50, "negative": 20},
            "average_score": 0.1
        },
        "note": "Sample data - run sentiment.py for real data"
    }


# Mount static files
if WEB_DIR.exists():
    app.mount("/css", StaticFiles(directory=str(WEB_DIR / "css")), name="css")
    app.mount("/js", StaticFiles(directory=str(WEB_DIR / "js")), name="js")


def main():
    """Run the API server."""
    print("🚀 Starting Customer Support Ticket API")
    print("=" * 50)
    print(f"📂 Project root: {PROJECT_ROOT}")
    print(f"🌐 Dashboard: http://localhost:8000")
    print(f"📚 API Docs: http://localhost:8000/docs")
    print("=" * 50)
    
    uvicorn.run(app, host="0.0.0.0", port=8000)


if __name__ == "__main__":
    main()
