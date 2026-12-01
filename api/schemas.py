from typing import List, Optional
from pydantic import BaseModel, Field


class RecommendRequest(BaseModel):
    user_id: Optional[int] = Field(
        None, description="Target user ID (omit or pass unknown ID for cold-start fallback)"
    )
    top_k: int = Field(10, ge=1, le=100, description="Number of items to return")
    exclude_seen: bool = Field(
        True, description="Exclude items the user already interacted with"
    )
    filter_out_of_stock: bool = Field(
        True, description="Exclude out-of-stock items"
    )
    city: Optional[str] = Field(None, description="Optional city for cold-start users")
    device: Optional[str] = Field(None, description="Optional device override")
    language: Optional[str] = Field(None, description="Optional language for cold-start users")


class PredictRequest(BaseModel):
    user_id: int = Field(..., ge=1, description="Target user ID")
    candidate_item_ids: List[int] = Field(
        ..., min_length=1, description="List of item IDs to score and rank"
    )


class RecommendedItemResponse(BaseModel):
    item_id: int
    title: str
    category_id: int
    category_name: str
    brand: str
    price: float
    seller_id: int
    seller_name: str
    stock: int
    score: float
    source: str


class RecommendResponse(BaseModel):
    user_id: Optional[int]
    is_cold_start: bool
    count: int
    recommendations: List[RecommendedItemResponse]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    catalog_size: int
    in_stock_items: int
    known_users: int
