"""FastAPI entry point.  Run from ml-service/:  uvicorn app.main:app --reload"""
import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from stock_clustering.config import MODEL_PATH
from stock_clustering.inference import StockClusteringPredictor

from .routers import clustering
from .security import get_configured_api_key, is_production

logger = logging.getLogger("ml_service")


def _docs_enabled() -> bool:
    raw = os.getenv("ENABLE_DOCS")
    if raw is not None:
        return raw.strip().lower() in {"1", "true", "yes", "on"}
    return not is_production()


def _cors_origins() -> list[str]:
    raw = os.getenv("CORS_ALLOW_ORIGINS", "")
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


@asynccontextmanager
async def lifespan(app: FastAPI):
    if is_production() and not get_configured_api_key():
        raise RuntimeError("ML_API_KEY must be set when APP_ENV=production")
    model_path = Path(os.getenv("CLUSTERING_MODEL_PATH", MODEL_PATH))
    app.state.predictor = StockClusteringPredictor(model_path)  # load .pkl once
    logger.info(
        "Loaded clustering model version=%s from %s (env=%s, auth=%s)",
        app.state.predictor.version,
        model_path,
        "production" if is_production() else "development",
        "enabled" if get_configured_api_key() else "disabled",
    )
    yield


def create_app() -> FastAPI:
    docs_on = _docs_enabled()
    application = FastAPI(
        title="App Warung Sembako - ML Service",
        version="1.0.0",
        lifespan=lifespan,
        docs_url="/docs" if docs_on else None,
        redoc_url="/redoc" if docs_on else None,
        openapi_url="/openapi.json" if docs_on else None,
    )

    origins = _cors_origins()
    if origins:
        application.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_credentials=False,
            allow_methods=["GET", "POST"],
            allow_headers=["Content-Type", "X-API-Key"],
        )

    @application.middleware("http")
    async def add_process_time_header(request: Request, call_next):
        start = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - start) * 1000
        response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"
        return response

    application.include_router(clustering.router)

    @application.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException):
        return JSONResponse(
            status_code=exc.status_code,
            content={"success": False, "error": exc.detail},
        )

    @application.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        return JSONResponse(
            status_code=422,
            content={"success": False, "error": jsonable_encoder(exc.errors())},
        )

    @application.exception_handler(Exception)
    async def unhandled_error(request: Request, exc: Exception):
        logger.exception("Unhandled error on %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=500,
            content={"success": False, "error": "Internal server error"},
        )

    @application.get("/health")
    def health(request: Request):
        p = request.app.state.predictor
        return {
            "status": "ok",
            "model_version": p.version,
            "input_features": p.feature_names,
            "cluster_mapping": p.cluster_mapping,
        }

    return application


app = create_app()
