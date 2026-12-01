from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
import sys
from typing import List, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.predict import Recommender

recommender = Recommender()


def _get_recommender() -> Recommender:
    if recommender.model is None:
        recommender.load()
    return recommender


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    _get_recommender()
    yield


app = FastAPI(
    title="E-Commerce Recommendation API",
    version="1.0.0",
    description="Simple FastAPI server for a Keras Dense Neural Network recommender.",
    lifespan=lifespan,
)

# Allow any frontend, mobile app, or backend server to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class RecommendRequest(BaseModel):
    user_id: Optional[int] = Field(None, description="Target user ID")
    top_k: int = Field(10, ge=1, le=100, description="Number of items to return")
    filter_out_of_stock: bool = Field(True, description="Exclude out-of-stock items")
    city: Optional[str] = None
    device: Optional[str] = None
    language: Optional[str] = None


class PredictRequest(BaseModel):
    user_id: int = Field(..., ge=1)
    candidate_item_ids: List[int] = Field(..., min_length=1)


class RecommendedItem(BaseModel):
    item_id: int
    title: str
    category_id: int
    category_name: str
    brand: str
    price: float
    stock: int
    score: float


class RecommendResponse(BaseModel):
    user_id: Optional[int]
    is_known_user: bool
    count: int
    recommendations: List[RecommendedItem]


@app.get("/")
def root() -> dict:
    return {
        "message": "E-Commerce Recommendation API is running",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health")
def health_check() -> dict:
    svc = _get_recommender()
    total_items = len(svc.items_df) if svc.items_df is not None else 0
    return {
        "status": "healthy",
        "model_loaded": svc.model is not None,
        "total_items": total_items,
        "known_users": len(svc.users_map),
    }


@app.post("/recommend", response_model=RecommendResponse)
def recommend_post(payload: RecommendRequest) -> RecommendResponse:
    svc = _get_recommender()
    recs = svc.recommend(
        user_id=payload.user_id,
        top_k=payload.top_k,
        filter_out_of_stock=payload.filter_out_of_stock,
        city=payload.city,
        device=payload.device,
        language=payload.language,
    )
    return RecommendResponse(
        user_id=payload.user_id,
        is_known_user=svc.is_known_user(payload.user_id),
        count=len(recs),
        recommendations=[RecommendedItem(**item) for item in recs],
    )


@app.get("/recommend/{user_id}", response_model=RecommendResponse)
def recommend_get(
    user_id: int,
    top_k: int = Query(10, ge=1, le=100),
    filter_out_of_stock: bool = Query(True),
) -> RecommendResponse:
    return recommend_post(
        RecommendRequest(
            user_id=user_id,
            top_k=top_k,
            filter_out_of_stock=filter_out_of_stock,
        )
    )


@app.post("/predict", response_model=List[RecommendedItem])
def predict_items(payload: PredictRequest) -> List[RecommendedItem]:
    svc = _get_recommender()
    ranked = svc.predict_items(
        user_id=payload.user_id,
        candidate_item_ids=payload.candidate_item_ids,
    )
    if not ranked:
        raise HTTPException(
            status_code=400,
            detail="None of the candidate_item_ids exist in the catalog.",
        )
    return [RecommendedItem(**item) for item in ranked]


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api.main:app", host="127.0.0.1", port=8000, reload=False)
