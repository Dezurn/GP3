from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from config import ARTIFACTS_DIR

import numpy as np
import pandas as pd


def impute_datetime_with_median(df: pd.DataFrame, col: str) -> None:
    if col not in df.columns:
        return
    s = pd.to_datetime(df[col], errors="coerce")
    if s.notna().any():
        median_ns = s.dropna().astype("int64").median()
        median_ts = pd.to_datetime(int(median_ns))
        s = s.fillna(median_ts)
    df[col] = s


def clip_outliers(df: pd.DataFrame, col: str, low_q: float = 0.01, high_q: float = 0.99) -> None:
    if col not in df.columns:
        return
    s = pd.to_numeric(df[col], errors="coerce")
    if s.notna().sum() == 0:
        df[col] = s
        return
    low = s.quantile(low_q)
    high = s.quantile(high_q)
    if pd.notna(low) and pd.notna(high) and low <= high:
        s = s.clip(lower=low, upper=high)
    df[col] = s


def main() -> None:
    input_path = ARTIFACTS_DIR / "final_dataset.csv"
    output_path = ARTIFACTS_DIR / "features_dataset.csv"

    df = pd.read_csv(input_path)

    # Datetime parsing + missing value imputation
    datetime_cols = [
        "order_purchase_timestamp",
        "order_approved_at",
        "order_delivered_carrier_date",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ]
    for c in datetime_cols:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors="coerce")

    for c in ["order_approved_at", "order_delivered_carrier_date", "order_delivered_customer_date"]:
        impute_datetime_with_median(df, c)

    # Missing values in high-missing columns
    if "product_category_name" in df.columns:
        df["product_category_name"] = df["product_category_name"].fillna("Unknown")

    if "product_description_lenght" in df.columns:
        if pd.api.types.is_numeric_dtype(df["product_description_lenght"]):
            med = pd.to_numeric(df["product_description_lenght"], errors="coerce").median()
            df["product_description_lenght"] = pd.to_numeric(
                df["product_description_lenght"], errors="coerce"
            ).fillna(med)
        else:
            df["product_description_lenght"] = df["product_description_lenght"].fillna("Unknown")

    # Outlier handling for selected numeric columns
    for c in ["total_price", "total_freight", "product_weight_g"]:
        clip_outliers(df, c)

    # Feature engineering
    if {"order_delivered_customer_date", "order_purchase_timestamp"}.issubset(df.columns):
        delivered = pd.to_datetime(df["order_delivered_customer_date"], errors="coerce")
        purchased = pd.to_datetime(df["order_purchase_timestamp"], errors="coerce")
        df["days_to_delivery"] = (delivered - purchased).dt.total_seconds() / 86400.0

    if {"product_weight_g", "product_count"}.issubset(df.columns):
        weight = pd.to_numeric(df["product_weight_g"], errors="coerce")
        count = pd.to_numeric(df["product_count"], errors="coerce")
        df["total_weight_per_product"] = np.where(count != 0, weight / count, np.nan)

    if {"total_freight", "total_price"}.issubset(df.columns):
        freight = pd.to_numeric(df["total_freight"], errors="coerce")
        price = pd.to_numeric(df["total_price"], errors="coerce")
        df["freight_to_price_ratio"] = np.where(price != 0, freight / price, np.nan)

    if "order_purchase_timestamp" in df.columns:
        purchase_ts = pd.to_datetime(df["order_purchase_timestamp"], errors="coerce")
        df["order_purchase_hour"] = purchase_ts.dt.hour

    if "product_name_lenght" in df.columns:
        name_len = pd.to_numeric(df["product_name_lenght"], errors="coerce")
        mean_val = name_len.mean()
        std_val = name_len.std()
        if pd.notna(std_val) and std_val > 0:
            df["product_name_length_normalized"] = (name_len - mean_val) / std_val
        else:
            df["product_name_length_normalized"] = 0.0

    # Drop only requested columns to avoid leakage/high-cardinality IDs
    cols_to_drop = ["review_score", "order_id", "customer_id", "product_id", "main_product_id", "main_seller_id"]
    existing_drop = [c for c in cols_to_drop if c in df.columns]
    if existing_drop:
        df = df.drop(columns=existing_drop)

    df.to_csv(output_path, index=False)
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()