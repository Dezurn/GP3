from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import Body, FastAPI, HTTPException, Query
from pydantic import BaseModel, Field


BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DATASET_DIR = BASE_DIR / "датасеты"
GENERATED_CODE_DIR = BASE_DIR / "generated_code"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
LOGS_DIR = BASE_DIR / "logs"
MEMORY_DIR = BASE_DIR / "memory"
SCRIPTS_DIR = BASE_DIR / "scripts"
SCHEMA_OUTPUT_PATH = ARTIFACTS_DIR / "schema.json"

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

for directory in (
    RAW_DATASET_DIR,
    GENERATED_CODE_DIR,
    ARTIFACTS_DIR,
    LOGS_DIR,
    MEMORY_DIR,
):
    directory.mkdir(parents=True, exist_ok=True)


class GeneratedCodeRequest(BaseModel):
    code: str = Field(..., description="Python code to save.")
    filename: str = Field(..., description="Filename inside generated_code.")


class RunScriptRequest(BaseModel):
    filename: str = Field(..., description="Script filename inside generated_code.")
    args: List[str] = Field(default_factory=list, description="Optional CLI args.")
    timeout_seconds: int = Field(default=300, ge=1, le=3600)


class SchemaGenerationRequest(BaseModel):
    source_dir: Optional[str] = Field(
        default=None,
        description="Optional project-relative directory containing CSV files. Defaults to the raw dataset directory.",
    )
    files: Optional[List[str]] = Field(
        default=None,
        description="Optional CSV filenames inside the selected source directory.",
    )
    output_filename: str = Field(
        default="schema.json",
        description="Output JSON filename inside artifacts.",
    )
    timeout_seconds: int = Field(default=300, ge=1, le=3600)


class SaveJsonRequest(BaseModel):
    filename: str = Field(..., description="JSON filename to save.")
    content: Any = Field(..., description="JSON-serializable payload.")
    target_dir: str = Field(
        default="artifacts",
        description="One of: artifacts, memory, logs.",
    )


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_generated_code(code: str, filename: str) -> Path:
    path = GENERATED_CODE_DIR / filename
    path.write_text(code, encoding="utf-8")
    return path


def resolve_json_target_dir(target_dir: str) -> Path:
    allowed_dirs = {
        "artifacts": ARTIFACTS_DIR,
        "memory": MEMORY_DIR,
        "logs": LOGS_DIR,
    }
    if target_dir not in allowed_dirs:
        raise ValueError("target_dir must be one of: artifacts, memory, logs")
    return allowed_dirs[target_dir]


def write_json_file(content: Any, filename: str, target_dir: str = "artifacts") -> Path:
    directory = resolve_json_target_dir(target_dir)
    safe_name = Path(filename).name
    if not safe_name.endswith(".json"):
        safe_name = f"{safe_name}.json"

    path = directory / safe_name
    path.write_text(
        json.dumps(content, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return path


def read_json_file(filename: str, target_dir: str = "artifacts") -> Dict[str, Any]:
    directory = resolve_json_target_dir(target_dir)
    safe_name = Path(filename).name
    if not safe_name.endswith(".json"):
        safe_name = f"{safe_name}.json"

    path = directory / safe_name
    if not path.exists():
        raise FileNotFoundError(f"JSON file not found: {path}")

    return {
        "path": str(path),
        "target_dir": target_dir,
        "filename": safe_name,
        "content": json.loads(path.read_text(encoding="utf-8")),
    }


def resolve_python_target_dir(target_dir: str) -> Path:
    allowed_dirs = {
        "generated_code": GENERATED_CODE_DIR,
        "scripts": SCRIPTS_DIR,
    }
    if target_dir not in allowed_dirs:
        raise ValueError("target_dir must be one of: generated_code, scripts")
    return allowed_dirs[target_dir]


def read_python_file(filename: str, target_dir: str = "generated_code") -> Dict[str, Any]:
    directory = resolve_python_target_dir(target_dir)
    safe_name = Path(filename).name
    if not safe_name.endswith(".py"):
        safe_name = f"{safe_name}.py"

    path = directory / safe_name
    if not path.exists():
        raise FileNotFoundError(f"Python file not found: {path}")

    return {
        "path": str(path),
        "target_dir": target_dir,
        "filename": safe_name,
        "content": path.read_text(encoding="utf-8"),
    }


def list_required_files_status() -> Dict[str, Any]:
    missing = [name for name in REQUIRED_CSV_FILES if not (RAW_DATASET_DIR / name).exists()]
    return {
        "ok": not missing,
        "raw_dataset_dir": str(RAW_DATASET_DIR),
        "required_files": REQUIRED_CSV_FILES,
        "missing_files": missing,
    }


def save_run_log(payload: Dict[str, Any], log_name: str) -> Path:
    path = LOGS_DIR / log_name
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def resolve_schema_source_dir(source_dir: Optional[str] = None) -> Path:
    if not source_dir:
        return RAW_DATASET_DIR

    requested_path = Path(source_dir)
    if requested_path.is_absolute() or ".." in requested_path.parts:
        raise ValueError(f"Unsafe schema source directory: {source_dir}")

    resolved_path = (BASE_DIR / requested_path).resolve()
    try:
        resolved_path.relative_to(BASE_DIR.resolve())
    except ValueError as exc:
        raise ValueError(f"Schema source directory must be inside project root: {source_dir}") from exc

    if not resolved_path.exists() or not resolved_path.is_dir():
        raise FileNotFoundError(f"Schema source directory not found: {resolved_path}")

    return resolved_path


def validate_csv_filenames(files: Optional[List[str]], source_dir: Path) -> List[str]:
    if not files:
        return []

    selected_files: List[str] = []
    for filename in files:
        path = Path(filename)
        if (
            path.name != filename
            or path.is_absolute()
            or ".." in path.parts
            or path.suffix.lower() != ".csv"
        ):
            raise ValueError(f"Unsafe CSV filename: {filename}")

        file_path = source_dir / filename
        if not file_path.exists() or not file_path.is_file():
            raise FileNotFoundError(f"CSV file not found: {file_path}")

        selected_files.append(filename)

    return selected_files


def resolve_schema_output_path(output_filename: str) -> Path:
    output_path = Path(output_filename)
    if (
        output_path.name != output_filename
        or output_path.is_absolute()
        or ".." in output_path.parts
    ):
        raise ValueError(f"Unsafe schema output filename: {output_filename}")

    safe_name = output_path.name
    if not safe_name.endswith(".json"):
        safe_name = f"{safe_name}.json"

    return ARTIFACTS_DIR / safe_name


def execute_script(filename: str, args: Optional[List[str]] = None, timeout_seconds: int = 300) -> Dict[str, Any]:
    script_path = GENERATED_CODE_DIR / filename
    if not script_path.exists():
        raise FileNotFoundError(f"Script not found: {script_path}")

    started_at = utc_now()
    result = subprocess.run(
        ["python3", str(script_path), *(args or [])],
        cwd=BASE_DIR,
        capture_output=True,
        text=True,
        timeout=timeout_seconds,
    )
    finished_at = utc_now()

    payload = {
        "script_path": str(script_path),
        "args": args or [],
        "returncode": result.returncode,
        "success": result.returncode == 0,
        "stdout": result.stdout,
        "stderr": result.stderr,
        "started_at_utc": started_at,
        "finished_at_utc": finished_at,
    }
    log_path = save_run_log(payload, f"{script_path.stem}_{int(datetime.now().timestamp())}.json")
    payload["log_path"] = str(log_path)
    return payload


def generate_csv_schema(
    source_dir: Optional[str] = None,
    files: Optional[List[str]] = None,
    output_filename: str = "schema.json",
    timeout_seconds: int = 300,
) -> Dict[str, Any]:
    script_path = SCRIPTS_DIR / "schema_extractor.py"
    if not script_path.exists():
        raise FileNotFoundError(f"Schema extractor not found: {script_path}")

    schema_source_dir = resolve_schema_source_dir(source_dir)
    requested_files = validate_csv_filenames(files, schema_source_dir)
    selected_files = requested_files or sorted(path.name for path in schema_source_dir.glob("*.csv"))
    output_path = resolve_schema_output_path(output_filename)

    command = [
        "python3",
        str(script_path),
        "--data-dir",
        str(schema_source_dir),
        "--output",
        str(output_path),
    ]
    if requested_files:
        command.extend(["--files", *requested_files])

    started_at = utc_now()
    result = subprocess.run(
        command,
        cwd=BASE_DIR,
        capture_output=True,
        text=True,
        timeout=timeout_seconds,
    )
    finished_at = utc_now()

    payload = {
        "script_path": str(script_path),
        "source_dir": str(schema_source_dir),
        "selected_files": selected_files,
        "output_path": str(output_path),
        "returncode": result.returncode,
        "success": result.returncode == 0 and output_path.exists(),
        "stdout": result.stdout,
        "stderr": result.stderr,
        "started_at_utc": started_at,
        "finished_at_utc": finished_at,
    }
    log_path = save_run_log(payload, f"schema_generation_{int(datetime.now().timestamp())}.json")
    payload["log_path"] = str(log_path)
    return payload


def load_schema_json() -> Any:
    if not SCHEMA_OUTPUT_PATH.exists():
        raise FileNotFoundError(f"Schema file not found: {SCHEMA_OUTPUT_PATH}")
    return json.loads(SCHEMA_OUTPUT_PATH.read_text(encoding="utf-8"))


app = FastAPI(title="n8n Code Runner")


@app.get("/")
def root() -> Dict[str, str]:
    return {"status": "ok", "service": "n8n-code-runner"}


@app.get("/config")
def get_config() -> Dict[str, Any]:
    return {
        "base_dir": str(BASE_DIR),
        "raw_dataset_dir": str(RAW_DATASET_DIR),
        "generated_code_dir": str(GENERATED_CODE_DIR),
        "artifacts_dir": str(ARTIFACTS_DIR),
        "logs_dir": str(LOGS_DIR),
        "memory_dir": str(MEMORY_DIR),
        "scripts_dir": str(SCRIPTS_DIR),
        "schema_output_path": str(SCHEMA_OUTPUT_PATH),
        "required_csv_files": REQUIRED_CSV_FILES,
    }


@app.get("/health/datasets")
def dataset_health() -> Dict[str, Any]:
    return list_required_files_status()


@app.post("/schema/generate")
def generate_schema(request: Optional[SchemaGenerationRequest] = Body(default=None)) -> Dict[str, Any]:
    schema_request = request or SchemaGenerationRequest()
    try:
        return generate_csv_schema(
            source_dir=schema_request.source_dir,
            files=schema_request.files,
            output_filename=schema_request.output_filename,
            timeout_seconds=schema_request.timeout_seconds,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except subprocess.TimeoutExpired as exc:
        raise HTTPException(status_code=408, detail=f"Schema generation timed out: {exc}") from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/schema")
def get_schema() -> Dict[str, Any]:
    try:
        schema = load_schema_json()
        return {"schemas": schema}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/generated-code")
def save_generated_code(request: GeneratedCodeRequest) -> Dict[str, str]:
    path = write_generated_code(request.code, request.filename)
    return {"status": "saved", "path": str(path)}


@app.post("/json-file")
def save_json_file(
    body: Any = Body(...),
    filename: Optional[str] = Query(default=None),
    target_dir: str = Query(default="artifacts"),
) -> Dict[str, str]:
    try:
        if isinstance(body, dict) and "filename" in body and "content" in body:
            request = SaveJsonRequest(**body)
            content = request.content
            target_filename = request.filename
            target_directory = request.target_dir
        else:
            if filename is None:
                raise HTTPException(
                    status_code=400,
                    detail="filename is required when sending raw JSON body",
                )
            content = body
            target_filename = filename
            target_directory = target_dir

        path = write_json_file(
            content=content,
            filename=target_filename,
            target_dir=target_directory,
        )
        return {"status": "saved", "path": str(path)}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except TypeError as exc:
        raise HTTPException(status_code=400, detail=f"Content is not JSON serializable: {exc}") from exc


@app.get("/json-file")
def get_json_file(
    filename: str = Query(..., description="JSON filename to read."),
    target_dir: str = Query(default="artifacts", description="One of: artifacts, memory, logs."),
) -> Dict[str, Any]:
    try:
        return read_json_file(filename=filename, target_dir=target_dir)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/python-file")
def get_python_file(
    filename: str = Query(..., description="Python filename to read."),
    target_dir: str = Query(
        default="generated_code",
        description="One of: generated_code, scripts.",
    ),
) -> Dict[str, Any]:
    try:
        return read_python_file(filename=filename, target_dir=target_dir)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/run-script")
def run_script(request: RunScriptRequest) -> Dict[str, Any]:
    try:
        return execute_script(
            filename=request.filename,
            args=request.args,
            timeout_seconds=request.timeout_seconds,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except subprocess.TimeoutExpired as exc:
        raise HTTPException(status_code=408, detail=f"Script timed out: {exc}") from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/files/generated")
def list_generated_files() -> Dict[str, List[str]]:
    files = sorted(path.name for path in GENERATED_CODE_DIR.glob("*.py"))
    return {"files": files}


@app.get("/files/artifacts")
def list_artifact_files() -> Dict[str, List[str]]:
    files = sorted(path.name for path in ARTIFACTS_DIR.iterdir() if path.is_file())
    return {"files": files}


@app.get("/files/logs")
def list_log_files() -> Dict[str, List[str]]:
    files = sorted(path.name for path in LOGS_DIR.iterdir() if path.is_file())
    return {"files": files}
