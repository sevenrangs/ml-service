"""API key authentication for server-to-server backend integration."""
import os
import secrets

from fastapi import HTTPException, Security, status
from fastapi.security import APIKeyHeader

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def get_configured_api_key() -> str:
    return os.getenv("ML_API_KEY", "").strip()


def is_production() -> bool:
    return os.getenv("APP_ENV", "development").strip().lower() == "production"


def verify_api_key(api_key: str | None = Security(api_key_header)) -> None:
    """Validate X-API-Key header when ML_API_KEY is configured."""
    expected = get_configured_api_key()
    if not expected:
        if is_production():
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Service authentication is not configured",
            )
        return
    if not api_key or not secrets.compare_digest(api_key, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key",
        )
