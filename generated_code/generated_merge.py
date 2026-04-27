from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from config import DATA_DIR, ARTIFACTS_DIR

import pandas as pd
import numpy as np


# Load only files listed in merge_plan
orders = pd.read_csv(Path(DATA_DIR) / "olist_orders_dataset.csv")
order_items = pd.read_csv(Path(DATA_DIR) / "olist_order_items_dataset.csv")
order_payments = pd.read_csv(Path(DATA_DIR) / "olist_order_payments_dataset.csv")
order_reviews = pd.read_csv(Path(DATA_DIR) / "olist_order_reviews_dataset.csv")
customers = pd.read_csv(Path(DATA_DIR) / "olist_customers_dataset.csv")
products = pd.read_csv(Path(DATA_DIR) / "olist_products_dataset.csv")
sellers = pd.read_csv(Path(DATA_DIR) / "olist_sellers_dataset.csv")
category_translation = pd.read_csv(Path(DATA_DIR) / "product_category_name_translation.csv")


def reduce_duplicate_order_id(df: pd.DataFrame) -> pd.DataFrame:
    if "order_id" in df.columns and df["order_id"].duplicated().any():
        return df.groupby("order_id").first().reset_index()
    return df


# Build aggregated tables referenced by merge_plan
order_items_aggregated = (
    order_items.groupby("order_id", as_index=False)
    .agg(
        total_price=("price", "sum"),
        total_freight=("freight_value", "sum"),
        product_count=("product_id", "count"),
        seller_count=("seller_id", "nunique"),
        main_product_id=("product_id", "first"),
        main_seller_id=("seller_id", "first"),
    )
)

order_payments_aggregated = (
    order_payments.groupby("order_id", as_index=False)
    .agg(
        total_payment=("payment_value", "sum"),
        payment_type_count=("payment_type", "nunique"),
    )
)

order_reviews_aggregated = (
    order_reviews.groupby("order_id", as_index=False)
    .agg(
        avg_review_score=("review_score", "mean"),
        review_score=("review_score", "first"),
    )
)

# Apply duplicate-order_id reduction rule where needed
orders = reduce_duplicate_order_id(orders)
order_items_aggregated = reduce_duplicate_order_id(order_items_aggregated)
order_payments_aggregated = reduce_duplicate_order_id(order_payments_aggregated)
order_reviews_aggregated = reduce_duplicate_order_id(order_reviews_aggregated)

# Merge steps from merge_plan
# 7) olist_products_dataset.csv + product_category_name_translation.csv
products_merged = products.merge(
    category_translation,
    on="product_category_name",
    how="left",
)

# 5) olist_order_items_aggregated.csv + olist_products_dataset.csv
order_items_merged = order_items_aggregated.merge(
    products_merged,
    left_on="main_product_id",
    right_on="product_id",
    how="left",
)

# 6) olist_order_items_aggregated.csv + olist_sellers_dataset.csv
order_items_merged = order_items_merged.merge(
    sellers,
    left_on="main_seller_id",
    right_on="seller_id",
    how="left",
)

# 1) olist_orders_dataset.csv + olist_customers_dataset.csv
final_df = orders.merge(
    customers,
    on="customer_id",
    how="left",
)

# 2) olist_orders_dataset.csv + olist_order_items_aggregated.csv
final_df = final_df.merge(
    order_items_merged,
    on="order_id",
    how="left",
)

# 3) olist_orders_dataset.csv + olist_order_payments_aggregated.csv
final_df = final_df.merge(
    order_payments_aggregated,
    on="order_id",
    how="left",
)

# 4) olist_orders_dataset.csv + olist_order_reviews_aggregated.csv
final_df = final_df.merge(
    order_reviews_aggregated,
    on="order_id",
    how="left",
)

# Create target if target_definition exists
if "review_score" in final_df.columns:
    low_score_mask = final_df["review_score"].le(2)
    low_score_mask = low_score_mask.where(final_df["review_score"].notna())
    final_df["low_score"] = low_score_mask.astype("Int64")

# Save final dataset
output_path = Path(ARTIFACTS_DIR) / "final_dataset.csv"
output_path.parent.mkdir(parents=True, exist_ok=True)
final_df.to_csv(output_path, index=False)