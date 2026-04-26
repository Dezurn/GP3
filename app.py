"""Compatibility entrypoint for the n8n/FastAPI agent service.

The implementation lives in src.app. Keeping this file preserves existing
commands such as:

    uvicorn app:app --reload
"""

from src.app import app

