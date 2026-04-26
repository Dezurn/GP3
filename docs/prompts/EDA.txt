import json
import os
import numpy as np
import pandas as pd

DATA_PATH = "/Users/dezurn/Desktop/СМАДиМО/ГП3/artifacts/final_dataset.csv"
OUTPUT_PATH = "/Users/dezurn/Desktop/СМАДиМО/ГП3/artifacts/eda_result.json"
TARGET_COL = "low_score"


def is_datetime_like(series: pd.Series, threshold: float = 0.8) -> bool:
    if pd.api.types.is_datetime64_any_dtype(series):
        return True
    if not pd.api.types.is_object_dtype(series):
        return False

    non_null = series.dropna()
    if non_null.empty:
        return False

    parsed = pd.to_datetime(non_null, errors="coerce", infer_datetime_format=True)
    ratio = parsed.notna().mean()
    return ratio >= threshold


def detect_column_type(col_name: str, series: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(series):
        return "categorical"

    if pd.api.types.is_numeric_dtype(series):
        return "numeric"

    if is_datetime_like(series):
        return "datetime"

    if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
        name_lower = col_name.lower()
        if name_lower.endswith("_id") or name_lower == "id" or "_id_" in name_lower:
            return "categorical"

        non_null = series.dropna().astype(str)
        if non_null.empty:
            return "categorical"

        avg_len = non_null.str.len().mean()
        max_len = non_null.str.len().max()
        nunique = non_null.nunique(dropna=True)
        unique_ratio = nunique / len(non_null) if len(non_null) > 0 else 0.0

        if (avg_len >= 20 and unique_ratio >= 0.5) or (max_len >= 100):
            return "text"

        return "categorical"

    return "categorical"


def safe_number(x):
    if pd.isna(x):
        return None
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    return x


def main():
    df = pd.read_csv(DATA_PATH, low_memory=False)

    # Column type detection
    col_types = {}
    type_groups = {"numeric": [], "categorical": [], "datetime": [], "text": []}

    for col in df.columns:
        ctype = detect_column_type(col, df[col])
        col_types[col] = ctype
        type_groups[ctype].append(col)

    # Convert detected datetime columns
    for col in type_groups["datetime"]:
        if not pd.api.types.is_datetime64_any_dtype(df[col]):
            df[col] = pd.to_datetime(df[col], errors="coerce", infer_datetime_format=True)

    # Overview
    overview = {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
    }

    # Missing values
    missing = {}
    total_rows = len(df)
    for col in df.columns:
        miss_count = int(df[col].isna().sum())
        miss_pct = float((miss_count / total_rows) * 100.0) if total_rows > 0 else 0.0
        missing[col] = {
            "missing_count": miss_count,
            "missing_percentage": miss_pct,
        }

    # Numeric features
    numeric = {}
    numeric_cols = [c for c in type_groups["numeric"] if c != TARGET_COL]
    for col in numeric_cols:
        s = df[col]
        numeric[col] = {
            "mean": safe_number(s.mean()),
            "std": safe_number(s.std()),
            "min": safe_number(s.min()),
            "max": safe_number(s.max()),
            "median": safe_number(s.median()),
        }

    # Categorical features
    categorical = {}
    for col in type_groups["categorical"]:
        s = df[col]
        vc = s.value_counts(dropna=False).head(5)
        top_values = []
        for val, cnt in vc.items():
            if pd.isna(val):
                val_out = "NaN"
            else:
                val_out = str(val)
            top_values.append({"value": val_out, "count": int(cnt)})

        categorical[col] = {
            "unique_values_count": int(s.nunique(dropna=True)),
            "top_5_values": top_values,
        }

    # Target analysis
    target = {}
    if TARGET_COL in df.columns:
        t = df[TARGET_COL]
        dist = t.value_counts(dropna=False)
        percentages = (dist / len(t) * 100.0) if len(t) > 0 else dist * 0.0

        class_distribution = {}
        class_percentages = {}
        for idx, cnt in dist.items():
            key = "NaN" if pd.isna(idx) else str(idx)
            class_distribution[key] = int(cnt)
            class_percentages[key] = float(percentages.loc[idx])

        target = {
            "column": TARGET_COL,
            "class_distribution": class_distribution,
            "class_percentages": class_percentages,
        }

    # Correlations with target
    correlations = {}
    if TARGET_COL in df.columns:
        t = df[TARGET_COL]
        target_numeric = None

        if pd.api.types.is_bool_dtype(t):
            target_numeric = t.astype(float)
        elif pd.api.types.is_numeric_dtype(t):
            target_numeric = pd.to_numeric(t, errors="coerce")
        else:
            unique_non_null = t.dropna().unique()
            if len(unique_non_null) == 2:
                mapping = {unique_non_null[0]: 0, unique_non_null[1]: 1}
                target_numeric = t.map(mapping).astype(float)

        if target_numeric is not None:
            for col in numeric_cols:
                pair = pd.concat([pd.to_numeric(df[col], errors="coerce"), target_numeric], axis=1).dropna()
                corr_val = pair.iloc[:, 0].corr(pair.iloc[:, 1]) if len(pair) > 1 else np.nan
                correlations[col] = None if pd.isna(corr_val) else float(corr_val)

    result = {
        "overview": overview,
        "columns": {
            "by_column": col_types,
            "numeric": type_groups["numeric"],
            "categorical": type_groups["categorical"],
            "datetime": type_groups["datetime"],
            "text": type_groups["text"],
        },
        "missing": missing,
        "numeric": numeric,
        "categorical": categorical,
        "target": target,
        "correlations": correlations,
    }

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()