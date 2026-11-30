"""HTTP API for the web frontend: ``python -m backend_core.api`` (see server.py for the endpoints)."""
from .server import create_app

__all__ = ["create_app"]
