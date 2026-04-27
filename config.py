from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable


try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional dependency
    load_dotenv = None


if load_dotenv is not None:
    load_dotenv()


def _resolve_base_dir() -> Path:
    env_base_dir = os.getenv("PROJECT_BASE_DIR")
    if env_base_dir:
        return Path(env_base_dir).expanduser().resolve()
    return Path(__file__).resolve().parent


BASE_DIR = _resolve_base_dir()


def _resolve_dir(env_name: str, default_name: str) -> Path:
    raw_value = os.getenv(env_name, default_name)
    path = Path(raw_value).expanduser()
    if path.is_absolute():
        return path.resolve()
    return (BASE_DIR / path).resolve()


def _default_data_dir_name() -> str:
    if os.getenv("DATA_DIR"):
        return os.getenv("DATA_DIR", "datasets")
    return "datasets"


DATA_DIR = _resolve_dir("DATA_DIR", _default_data_dir_name())
GENERATED_CODE_DIR = _resolve_dir("GENERATED_CODE_DIR", "generated_code")
ARTIFACTS_DIR = _resolve_dir("ARTIFACTS_DIR", "artifacts")
LOGS_DIR = _resolve_dir("LOGS_DIR", "logs")
MEMORY_DIR = _resolve_dir("MEMORY_DIR", "memory")
SCRIPTS_DIR = _resolve_dir("SCRIPTS_DIR", "scripts")

SCHEMA_OUTPUT_PATH = ARTIFACTS_DIR / "schema.json"


def iter_project_directories() -> Iterable[Path]:
    return (
        DATA_DIR,
        GENERATED_CODE_DIR,
        ARTIFACTS_DIR,
        LOGS_DIR,
        MEMORY_DIR,
        SCRIPTS_DIR,
    )


def ensure_directories() -> None:
    for path in iter_project_directories():
        path.mkdir(parents=True, exist_ok=True)
