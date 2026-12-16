from collections import Counter

from fastapi import APIRouter, Depends, HTTPException, Request

from stock_clustering.inference import InputValidationError, StockClusteringPredictor

from ..schemas import (BatchInput, BatchPredictionResponse, ProductStockInput,
                       PredictionResponse)
from ..security import verify_api_key

router = APIRouter(
    prefix="/predict",
    tags=["clustering"],
    dependencies=[Depends(verify_api_key)],
)


def _predictor(request: Request) -> StockClusteringPredictor:
    return request.app.state.predictor  # loaded once at startup


@router.post("/clustering", response_model=PredictionResponse)
def predict_stock_clustering(payload: ProductStockInput, request: Request):
    """Predict stock-risk cluster for one product."""
    try:
        result = _predictor(request).predict_one(payload.model_dump())
    except InputValidationError as e:
        raise HTTPException(status_code=422, detail=str(e))
    return {"success": True, "data": result}


@router.post("/clustering/batch", response_model=BatchPredictionResponse)
def predict_stock_clustering_batch(payload: BatchInput, request: Request):
    """Predict stock-risk clusters for many products in one call."""
    records = [p.model_dump() for p in payload.products]
    try:
        results = _predictor(request).predict_many(records)
    except InputValidationError as e:
        raise HTTPException(status_code=422, detail=str(e))
    return {"success": True, "count": len(results),
            "summary": dict(Counter(r["risk_category"] for r in results)), "data": results}
