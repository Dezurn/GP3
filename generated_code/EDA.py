from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from config import ARTIFACTS_DIR

import json
from typing import Any

import numpy as np
import pandas as pd


def to_json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_json_safe(v) for v in obj]
    if isinstance(obj, tuple):
        return [to_json_safe(v) for v in obj]
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and np.isnan(obj):
        return None
    if pd.isna(obj):
        return None
    return obj


def main() -> None:
    input_path = ARTIFACTS_DIR / "final_dataset.csv"
    output_path = ARTIFACTS_DIR / "eda_result.json"
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path)

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

    # Candidate datetime columns by name
    datetime_candidates = [
        c for c in df.columns
        if any(token in c.lower() for token in ["date", "timestamp", "_at"])
    ]

    datetime_summary = {}
    for col in datetime_candidates:
        parsed = pd.to_datetime(df[col], errors="coerce")
        valid = parsed.notna().sum()
        if valid > 0:
            datetime_summary[col] = {
                "parsed_ratio": valid / len(df) if len(df) else 0.0,
                "min": parsed.min(),
                "max": parsed.max(),
                "missing_count": int(parsed.isna().sum()),
            }

    missing_count = df.isna().sum()
    missing_pct = (missing_count / len(df) * 100) if len(df) else missing_count.astype(float)

    numeric_summary = {}
    if numeric_cols:
        numeric_summary = (
            df[numeric_cols]
            .describe(percentiles=[0.25, 0.5, 0.75])
            .T
            .to_dict(orient="index")
        )

    categorical_summary = {}
    for col in categorical_cols:
        vc = df[col].value_counts(dropna=False).head(5)
        top_values = []
        for idx, cnt in vc.items():
            val = None if pd.isna(idx) else str(idx)
            top_values.append({"value": val, "count": int(cnt)})
        categorical_summary[col] = {
            "unique_count": int(df[col].nunique(dropna=True)),
            "missing_count": int(df[col].isna().sum()),
            "top_values": top_values,
        }

    correlation = {}
    if len(numeric_cols) > 1:
        corr_df = df[numeric_cols].corr(method="pearson")
        correlation = corr_df.round(4).to_dict()

    eda_result = {
        "dataset_path": str(input_path),
        "shape": {"rows": int(df.shape[0]), "columns": int(df.shape[1])},
        "duplicate_rows": int(df.duplicated().sum()),
        "columns": df.columns.tolist(),
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "missing": {
            "count_by_column": missing_count.to_dict(),
            "percent_by_column": missing_pct.round(4).to_dict(),
        },
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
        "datetime_columns_detected": datetime_candidates,
        "datetime_summary": datetime_summary,
        "numeric_summary": numeric_summary,
        "categorical_summary": categorical_summary,
        "numeric_correlation": correlation,
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(to_json_safe(eda_result), f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()