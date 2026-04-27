from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from fastapi import Body, FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from config import (
    ARTIFACTS_DIR,
    BASE_DIR,
    DATA_DIR,
    GENERATED_CODE_DIR,
    LOGS_DIR,
    MEMORY_DIR,
    SCHEMA_OUTPUT_PATH,
    SCRIPTS_DIR,
    ensure_directories,
)

REQUIRED_CSV_FILES = [
    "olist_orders_dataset.csv",
    "olist_order_reviews_dataset.csv",
    "olist_order_items_dataset.csv",
    "olist_order_payments_dataset.csv",
    "olist_customers_dataset.csv",
    "olist_products_dataset.csv",
    "olist_sellers_dataset.csv",
    "product_category_name_translation.csv",
]

ensure_directories()

app = FastAPI(title="n8n Code Runner")


class GeneratedCodeRequest(BaseModel):
    code: str
    filename: str


class RunScriptRequest(BaseModel):
    filename: str
    args: list[str] = Field(default_factory=list)
    timeout_seconds: int = 300


class SchemaRequest(BaseModel):
    source_dir: Optional[str] = None
    files: Optional[list[str]] = None
    output_filename: str = "schema.json"
    timeout_seconds: int = 300


class JsonFileRequest(BaseModel):
    filename: str
    content: Any
    target_dir: str = "artifacts"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def save_log(payload: dict, name: str) -> Path:
    path = LOGS_DIR / name
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def safe_name(filename: str, suffix: Optional[str] = None) -> str:
    name = Path(filename).name
    if name != filename or not name:
        raise ValueError(f"Unsafe filename: {filename}")
    return name if suffix is None or name.endswith(suffix) else f"{name}{suffix}"


def project_dir(dirname: Optional[str], default: Path = DATA_DIR) -> Path:
    if not dirname:
        return default
    path = Path(dirname)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Unsafe directory: {dirname}")
    resolved = (BASE_DIR / path).resolve()
    if not resolved.is_dir() or not resolved.is_relative_to(BASE_DIR.resolve()):
        raise FileNotFoundError(f"Directory not found inside project: {dirname}")
    return resolved


def mapped_dir(name: str, mapping: dict[str, Path]) -> Path:
    if name not in mapping:
        raise ValueError(f"target_dir must be one of: {', '.join(mapping)}")
    return mapping[name]


def run_python(command: list[str], timeout_seconds: int, log_prefix: str) -> dict:
    started_at = utc_now()
    result = subprocess.run(
        command,
        cwd=BASE_DIR,
        capture_output=True,
        text=True,
        timeout=timeout_seconds,
    )
    payload = {
        "script_path": command[1],
        "args": command[2:],
        "returncode": result.returncode,
        "success": result.returncode == 0,
        "stdout": result.stdout,
        "stderr": result.stderr,
        "started_at_utc": started_at,
        "finished_at_utc": utc_now(),
    }
    payload["log_path"] = str(save_log(payload, f"{log_prefix}_{int(datetime.now().timestamp())}.json"))
    return payload


@app.get("/")
def root() -> dict:
    return {"status": "ok", "service": "n8n-code-runner"}


@app.get("/config")
def get_config() -> dict:
    return {
        "base_dir": str(BASE_DIR),
        "raw_dataset_dir": str(DATA_DIR),
        "data_dir": str(DATA_DIR),
        "generated_code_dir": str(GENERATED_CODE_DIR),
        "artifacts_dir": str(ARTIFACTS_DIR),
        "logs_dir": str(LOGS_DIR),
        "memory_dir": str(MEMORY_DIR),
        "scripts_dir": str(SCRIPTS_DIR),
        "schema_output_path": str(SCHEMA_OUTPUT_PATH),
        "required_csv_files": REQUIRED_CSV_FILES,
    }


@app.get("/health/datasets")
def dataset_health() -> dict:
    missing = [name for name in REQUIRED_CSV_FILES if not (DATA_DIR / name).exists()]
    return {
        "ok": not missing,
        "raw_dataset_dir": str(DATA_DIR),
        "data_dir": str(DATA_DIR),
        "required_files": REQUIRED_CSV_FILES,
        "missing_files": missing,
    }


@app.post("/schema/generate")
def generate_schema(request: Optional[SchemaRequest] = Body(default=None)) -> dict:
    request = request or SchemaRequest()
    try:
        source_dir = project_dir(request.source_dir)
        files = [safe_name(filename, ".csv") for filename in request.files or []]
        output_path = ARTIFACTS_DIR / safe_name(request.output_filename, ".json")
        command = [
            "python3",
            str(SCRIPTS_DIR / "schema_extractor.py"),
            "--data-dir",
            str(source_dir),
            "--output",
            str(output_path),
        ]
        if files:
            command.extend(["--files", *files])

        payload = run_python(command, request.timeout_seconds, "schema_generation")
        payload.update(
            {
                "source_dir": str(source_dir),
                "selected_files": files or sorted(path.name for path in source_dir.glob("*.csv")),
                "output_path": str(output_path),
                "success": payload["success"] and output_path.exists(),
            }
        )
        return payload
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except subprocess.TimeoutExpired as exc:
        raise HTTPException(status_code=408, detail=f"Schema generation timed out: {exc}") from exc


@app.get("/schema")
def get_schema() -> dict:
    if not SCHEMA_OUTPUT_PATH.exists():
        raise HTTPException(status_code=404, detail=f"Schema file not found: {SCHEMA_OUTPUT_PATH}")
    return {"schemas": json.loads(SCHEMA_OUTPUT_PATH.read_text(encoding="utf-8"))}


@app.post("/generated-code")
def save_generated_code(request: GeneratedCodeRequest) -> dict:
    path = GENERATED_CODE_DIR / safe_name(request.filename, ".py")
    path.write_text(request.code, encoding="utf-8")
    return {"status": "saved", "path": str(path)}


@app.post("/json-file")
def save_json_file(
    body: Any = Body(...),
    filename: Optional[str] = Query(default=None),
    target_dir: str = Query(default="artifacts"),
) -> dict:
    try:
        request = JsonFileRequest(**body) if isinstance(body, dict) and {"filename", "content"} <= body.keys() else None
        content = request.content if request else body
        name = request.filename if request else filename
        directory = request.target_dir if request else target_dir
        if name is None:
            raise ValueError("filename is required when sending a raw JSON body")

        path = mapped_dir(directory, {"artifacts": ARTIFACTS_DIR, "memory": MEMORY_DIR, "logs": LOGS_DIR}) / safe_name(
            name, ".json"
        )
        path.write_text(json.dumps(content, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"status": "saved", "path": str(path)}
    except TypeError as exc:
        raise HTTPException(status_code=400, detail=f"Content is not JSON serializable: {exc}") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/json-file")
def get_json_file(filename: str, target_dir: str = "artifacts") -> dict:
    try:
        name = safe_name(filename, ".json")
        path = mapped_dir(target_dir, {"artifacts": ARTIFACTS_DIR, "memory": MEMORY_DIR, "logs": LOGS_DIR}) / name
        if not path.exists():
            raise FileNotFoundError(f"JSON file not found: {path}")
        return {
            "path": str(path),
            "target_dir": target_dir,
            "filename": name,
            "content": json.loads(path.read_text(encoding="utf-8")),
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/python-file")
def get_python_file(filename: str, target_dir: str = "generated_code") -> dict:
    try:
        name = safe_name(filename, ".py")
        path = mapped_dir(target_dir, {"generated_code": GENERATED_CODE_DIR, "scripts": SCRIPTS_DIR}) / name
        if not path.exists():
            raise FileNotFoundError(f"Python file not found: {path}")
        return {"path": str(path), "target_dir": target_dir, "filename": name, "content": path.read_text(encoding="utf-8")}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/run-script")
def run_script(request: RunScriptRequest) -> dict:
    script_path = GENERATED_CODE_DIR / safe_name(request.filename, ".py")
    if not script_path.exists():
        raise HTTPException(status_code=404, detail=f"Script not found: {script_path}")

    try:
        return run_python(["python3", str(script_path), *request.args], request.timeout_seconds, script_path.stem)
    except subprocess.TimeoutExpired as exc:
        raise HTTPException(status_code=408, detail=f"Script timed out: {exc}") from exc


@app.get("/files/generated")
def list_generated_files() -> dict:
    return {"files": sorted(path.name for path in GENERATED_CODE_DIR.glob("*.py"))}


@app.get("/files/artifacts")
def list_artifact_files() -> dict:
    return {"files": sorted(path.name for path in ARTIFACTS_DIR.iterdir() if path.is_file())}


@app.get("/files/logs")
def list_log_files() -> dict:
    return {"files": sorted(path.name for path in LOGS_DIR.iterdir() if path.is_file())}
