"""FastAPI entry point.  Run from ml-service/:  uvicorn app.main:app --reload"""
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from stock_clustering.config import MODEL_PATH
from stock_clustering.inference import StockClusteringPredictor

from .routers import clustering


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_path = Path(os.getenv("CLUSTERING_MODEL_PATH", MODEL_PATH))
    app.state.predictor = StockClusteringPredictor(model_path)  # load .pkl once
    yield


app = FastAPI(title="App Warung Sembako - ML Service", version="1.0.0", lifespan=lifespan)
app.include_router(clustering.router)


@app.exception_handler(HTTPException)
async def http_error(request: Request, exc: HTTPException):
    return JSONResponse(status_code=exc.status_code, content={"success": False, "error": exc.detail})


@app.get("/health")
def health(request: Request):
    p = request.app.state.predictor
    return {"status": "ok", "model_version": p.version,
            "input_features": p.feature_names, "cluster_mapping": p.cluster_mapping}
