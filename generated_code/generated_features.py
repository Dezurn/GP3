import json
import numpy as np
import pandas as pd

PLAN_PATH = "/Users/dezurn/Desktop/СМАДиМО/ГП3/artifacts/eda_analysis.json"
DATASET_PATH = "/Users/dezurn/Desktop/СМАДиМО/ГП3/artifacts/final_dataset.csv"
OUTPUT_PATH = "/Users/dezurn/Desktop/СМАДиМО/ГП3/artifacts/features_dataset.csv"

with open(PLAN_PATH, "r", encoding="utf-8") as f:
    plan_raw = json.load(f)

plan = plan_raw.get("content", plan_raw)
columns_to_drop = plan.get("preprocessing_recommendations", {}).get("columns_to_drop", [])
must_exclude = plan.get("instructions_for_next_llm", {}).get("must_exclude_columns", [])
target_col = plan.get("target_analysis", {}).get("target_column", "low_score")

df = pd.read_csv(DATASET_PATH)
print(f"Loaded: {df.shape[0]} rows, {df.shape[1]} columns")

# Drop columns
drop_cols = [c for c in set(columns_to_drop + must_exclude) if c in df.columns]
if drop_cols:
    df = df.drop(columns=drop_cols)

# Convert datetime columns
datetime_cols = [c for c in df.columns if ("date" in c.lower() or "timestamp" in c.lower() or "approved_at" in c.lower())]
for c in datetime_cols:
    df[c] = pd.to_datetime(df[c], errors="coerce")

# Missing values handling
if "order_delivered_customer_date" in df.columns and "order_estimated_delivery_date" in df.columns:
    df["order_delivered_customer_date"] = df["order_delivered_customer_date"].fillna(df["order_estimated_delivery_date"])

product_cols = [c for c in df.columns if c.startswith("product_")]
if product_cols:
    df["product_info_missing_flag"] = df[product_cols].isna().any(axis=1).astype(np.int8)
else:
    df["product_info_missing_flag"] = 0

# Outlier handling
for col in ["price", "freight_value"]:
    if col in df.columns:
        s = pd.to_numeric(df[col], errors="coerce")
        q_low = s.quantile(0.01)
        q_high = s.quantile(0.99)
        df[col] = s.clip(lower=max(0, q_low) if pd.notna(q_low) else 0, upper=q_high if pd.notna(q_high) else s.max())

for col in ["product_weight_g", "product_length_cm", "product_height_cm", "product_width_cm"]:
    if col in df.columns:
        s = pd.to_numeric(df[col], errors="coerce")
        s = s.where(s > 0, np.nan)
        q_high = s.quantile(0.99)
        df[col] = s.clip(upper=q_high if pd.notna(q_high) else s.max())

# Time reference column for historical features
time_candidates = [
    "order_purchase_timestamp",
    "order_approved_at",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
]
time_col = next((c for c in time_candidates if c in df.columns), None)

# Feature: delivery_delay_days
if "order_delivered_customer_date" in df.columns and "order_estimated_delivery_date" in df.columns:
    df["delivery_delay_days"] = (
        (df["order_delivered_customer_date"] - df["order_estimated_delivery_date"]).dt.total_seconds() / 86400.0
    )
else:
    df["delivery_delay_days"] = np.nan

# Feature: price_to_weight_ratio
if "price" in df.columns and "product_weight_g" in df.columns:
    price = pd.to_numeric(df["price"], errors="coerce")
    weight = pd.to_numeric(df["product_weight_g"], errors="coerce").fillna(0)
    df["price_to_weight_ratio"] = price / (weight + 1.0)
else:
    df["price_to_weight_ratio"] = np.nan

# Feature: payment_installment_ratio
if "payment_installments" in df.columns and "payment_value" in df.columns:
    inst = pd.to_numeric(df["payment_installments"], errors="coerce")
    pay = pd.to_numeric(df["payment_value"], errors="coerce")
    df["payment_installment_ratio"] = np.where(pay > 0, inst / pay, np.nan)
else:
    df["payment_installment_ratio"] = np.nan

# Feature: seller_review_frequency (historical count per seller)
df["seller_review_frequency"] = np.nan
if "seller_id" in df.columns:
    if time_col is not None:
        order_idx = df.sort_values(time_col, kind="mergesort").index
        hist_count = df.loc[order_idx].groupby("seller_id").cumcount()
        df.loc[order_idx, "seller_review_frequency"] = hist_count.values
    else:
        df["seller_review_frequency"] = df.groupby("seller_id").cumcount()

# Feature: product_category_risk (historical low_score rate by category, leakage-aware with past-only)
df["product_category_risk"] = np.nan
if "product_category_name" in df.columns and target_col in df.columns:
    y = pd.to_numeric(df[target_col], errors="coerce")
    valid_y = y.dropna()
    global_prior = valid_y.mean() if len(valid_y) else np.nan

    if time_col is not None:
        order_idx = df.sort_values(time_col, kind="mergesort").index
        tmp = df.loc[order_idx, ["product_category_name", target_col]].copy()
        tmp[target_col] = pd.to_numeric(tmp[target_col], errors="coerce").fillna(0)

        grp = tmp.groupby("product_category_name")[target_col]
        cum_sum_excl_current = grp.cumsum() - tmp[target_col]
        cum_cnt_excl_current = grp.cumcount()

        risk = cum_sum_excl_current / cum_cnt_excl_current.replace(0, np.nan)
        risk = risk.fillna(global_prior)
        df.loc[order_idx, "product_category_risk"] = risk.values
    else:
        # Safe fallback without explicit time ordering: leave-one-out rate
        cat_sum = df.groupby("product_category_name")[target_col].transform("sum")
        cat_cnt = df.groupby("product_category_name")[target_col].transform("count")
        yy = pd.to_numeric(df[target_col], errors="coerce").fillna(0)
        loo = (cat_sum - yy) / (cat_cnt - 1).replace(0, np.nan)
        df["product_category_risk"] = loo.fillna(global_prior)

# Fill engineered numeric features with safe defaults where appropriate
for c in ["price_to_weight_ratio", "payment_installment_ratio", "seller_review_frequency", "product_category_risk"]:
    if c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")

df.to_csv(OUTPUT_PATH, index=False)
print(f"Saved: {OUTPUT_PATH} ({df.shape[0]} rows, {df.shape[1]} columns)")