from typing import Any, Literal, Optional, Union

from pydantic import BaseModel, Field


class ProductStockInput(BaseModel):
    product_id: Optional[Union[int, str]] = Field(None, examples=["PRD-001"])
    jumlah_stok: Optional[float] = Field(None, ge=0, description="Stok fisik saat ini (wajib untuk produk fisik)")
    batas_minimum: Optional[float] = Field(None, gt=0, description="Batas minimum stok (wajib untuk produk fisik)")
    jenis_pengelolaan: Literal["fisik", "non_fisik"] = "fisik"


class BatchInput(BaseModel):
    products: list[ProductStockInput] = Field(..., min_length=1, max_length=1000)


class PredictionData(BaseModel):
    product_id: Optional[Union[int, str]] = None
    cluster_id: Optional[int] = None
    risk_category: str
    recommendation: str
    features: Optional[dict[str, float]] = None
    distance_to_centroid: Optional[float] = None
    outside_training_range: Optional[bool] = None
    model_version: str


class PredictionResponse(BaseModel):
    success: bool = True
    data: PredictionData


class BatchPredictionResponse(BaseModel):
    success: bool = True
    count: int
    summary: dict[str, int]
    data: list[PredictionData]


class ErrorResponse(BaseModel):
    success: bool = False
    error: Any
