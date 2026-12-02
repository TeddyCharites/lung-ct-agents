"""FastAPI backend service and SQLite persistence package."""

from api.database import init_db
from api.main import app

__all__ = ["app", "init_db"]
