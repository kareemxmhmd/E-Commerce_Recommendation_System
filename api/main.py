from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import List

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from api.schemas import (
    HealthResponse,
    PredictRequest,
    RecommendedItemResponse,
    RecommendRequest,
    RecommendResponse,
)
from src.config import PathsConfig
from src.inference.predictor import RecommenderPredictor

predictor = RecommenderPredictor(paths=PathsConfig())


def _ensure_loaded() -> RecommenderPredictor:
    if predictor.model is None:
        predictor.load()
    return predictor


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    _ensure_loaded()
    yield


app = FastAPI(
    title="E-Commerce Recommendation API",
    version="1.0.0",
    description="Simple FastAPI server wrapping a Keras Dense Neural Network recommender.",
    lifespan=lifespan,
)

# Open CORS so any web/mobile frontend or backend server can call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check() -> HealthResponse:
    svc = _ensure_loaded()
    in_stock = len(svc.baseline.in_stock_items) if svc.baseline else 0
    return HealthResponse(
        status="healthy",
        model_loaded=svc.model is not None,
        catalog_size=len(svc.catalog_map),
        in_stock_items=in_stock,
        known_users=len(svc.user_profiles),
    )


@app.post("/recommend", response_model=RecommendResponse, tags=["Recommendations"])
def recommend_post(payload: RecommendRequest) -> RecommendResponse:
    svc = _ensure_loaded()
    is_cold = svc.is_cold_start_user(payload.user_id)
    recs = svc.recommend(
        user_id=payload.user_id,
        top_k=payload.top_k,
        exclude_seen=payload.exclude_seen,
        filter_out_of_stock=payload.filter_out_of_stock,
        city=payload.city,
        device=payload.device,
        language=payload.language,
    )
    return RecommendResponse(
        user_id=payload.user_id,
        is_cold_start=is_cold,
        count=len(recs),
        recommendations=[RecommendedItemResponse(**r.to_dict()) for r in recs],
    )


@app.get(
    "/recommend/{user_id}",
    response_model=RecommendResponse,
    tags=["Recommendations"],
)
def recommend_get(
    user_id: int,
    top_k: int = Query(10, ge=1, le=100),
    exclude_seen: bool = Query(True),
    filter_out_of_stock: bool = Query(True),
) -> RecommendResponse:
    req = RecommendRequest(
        user_id=user_id,
        top_k=top_k,
        exclude_seen=exclude_seen,
        filter_out_of_stock=filter_out_of_stock,
    )
    return recommend_post(req)


@app.post(
    "/predict",
    response_model=List[RecommendedItemResponse],
    tags=["Recommendations"],
)
def predict_candidates(payload: PredictRequest) -> List[RecommendedItemResponse]:
    svc = _ensure_loaded()
    ranked = svc.predict_for_items(
        user_id=payload.user_id,
        candidate_item_ids=payload.candidate_item_ids,
    )
    if not ranked:
        raise HTTPException(
            status_code=400,
            detail="None of the candidate_item_ids exist in the catalog.",
        )
    return [RecommendedItemResponse(**r.to_dict()) for r in ranked]
