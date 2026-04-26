from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd


MAX_EXAMPLES = 5
SAMPLE_ROWS = 1000


def collect_examples(series: pd.Series, limit: int = MAX_EXAMPLES) -> List[Any]:
    """Collect a small set of non-null example values for a column."""
    examples: List[Any] = []
    seen: set[str] = set()

    for value in series.dropna():
        normalized = _normalize_json_value(value)
        marker = json.dumps(normalized, ensure_ascii=False, sort_keys=True)
        if marker in seen:
            continue
        seen.add(marker)
        examples.append(normalized)
        if len(examples) >= limit:
            break

    return examples


def extract_column_schema(series: pd.Series) -> Dict[str, Any]:
    return {
        "name": series.name,
        "examples": collect_examples(series),
    }


def extract_table_schema(file_path: Path, sample_rows: int = SAMPLE_ROWS) -> Dict[str, Any]:
    dataframe = pd.read_csv(file_path, nrows=sample_rows)
    return {
        "table_name": file_path.name,
        "columns": [extract_column_schema(dataframe[column]) for column in dataframe.columns],
    }


def validate_csv_filename(filename: str) -> str:
    path = Path(filename)
    if (
        path.name != filename
        or path.is_absolute()
        or ".." in path.parts
        or path.suffix.lower() != ".csv"
    ):
        raise ValueError(f"Unsafe CSV filename: {filename}")
    return filename


def resolve_csv_files(data_dir: Path, files: Optional[List[str]] = None) -> List[Path]:
    if not files:
        return sorted(data_dir.glob("*.csv"))

    resolved_files: List[Path] = []
    for filename in files:
        safe_name = validate_csv_filename(filename)
        file_path = data_dir / safe_name
        if not file_path.exists() or not file_path.is_file():
            raise FileNotFoundError(f"CSV file not found: {file_path}")
        resolved_files.append(file_path)

    return resolved_files


def extract_schemas_from_directory(data_dir: Path, files: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    schemas: List[Dict[str, Any]] = []
    for file_path in resolve_csv_files(data_dir, files):
        schemas.append(extract_table_schema(file_path))
    return schemas


def _normalize_json_value(value: Any) -> Any:
    if pd.isna(value):
        return None

    if isinstance(value, pd.Timestamp):
        return value.isoformat()

    if hasattr(value, "item"):
        try:
            value = value.item()
        except Exception:
            pass

    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Extract minimal JSON schema from CSV files.")
    parser.add_argument("--data-dir", required=True, help="Directory with CSV files.")
    parser.add_argument("--output", required=True, help="Path to output JSON file.")
    parser.add_argument(
        "--sample-rows",
        type=int,
        default=SAMPLE_ROWS,
        help="How many rows to sample from each CSV for inference.",
    )
    parser.add_argument(
        "--files",
        nargs="*",
        default=None,
        help="Optional CSV filenames inside --data-dir. If omitted, all CSV files are processed.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    output_path = Path(args.output)

    schemas = []
    for file_path in resolve_csv_files(data_dir, args.files):
        schemas.append(extract_table_schema(file_path, sample_rows=args.sample_rows))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(schemas, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    selected_files = [schema["table_name"] for schema in schemas]
    print(f"Processed files: {', '.join(selected_files)}")
    print(f"Saved schema to {output_path}")


if __name__ == "__main__":
    main()
