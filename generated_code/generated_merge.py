from pathlib import Path
import pandas as pd

DATA_DIR = Path("/Users/dezurn/Desktop/СМАДиМО/ГП3/датасеты")
ARTIFACTS_DIR = Path("/Users/dezurn/Desktop/СМАДиМО/ГП3/artifacts")


def load_csv(filename: str):
    path = DATA_DIR / filename
    if not path.exists():
        print(f"[WARN] File not found: {path}")
        return None
    try:
        df = pd.read_csv(path, low_memory=False)
        print(f"[OK] Loaded: {filename}, shape={df.shape}")
        return df
    except Exception as e:
        print(f"[ERROR] Failed to read {filename}: {e}")
        return None


def group_first_by_order_id(df: pd.DataFrame):
    if df is None:
        return None
    if "order_id" not in df.columns:
        print("[WARN] 'order_id' not found, skip groupby-first.")
        return df
    try:
        out = df.groupby("order_id", as_index=False).first()
        print(f"[OK] Grouped by first on order_id, shape={out.shape}")
        return out
    except Exception as e:
        print(f"[ERROR] groupby-first failed: {e}")
        return df


def safe_merge(left: pd.DataFrame, right: pd.DataFrame, left_on: str, right_on: str, how: str = "left"):
    if left is None:
        print("[WARN] Left DataFrame is None, merge skipped.")
        return None
    if right is None:
        print("[WARN] Right DataFrame is None, merge skipped.")
        return left

    if left_on not in left.columns:
        print(f"[WARN] Left key '{left_on}' missing, merge skipped.")
        return left
    if right_on not in right.columns:
        print(f"[WARN] Right key '{right_on}' missing, merge skipped.")
        return left

    try:
        merged = left.merge(
            right,
            how=how,
            left_on=left_on,
            right_on=right_on,
            suffixes=("", "_right"),
        )
        print(f"[OK] Merged on {left_on}={right_on}, shape={merged.shape}")
        return merged
    except Exception as e:
        print(f"[ERROR] Merge failed on {left_on}={right_on}: {e}")
        return left


def main():
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    orders = load_csv("olist_orders_dataset.csv")
    if orders is None:
        print("[ERROR] Base table not loaded. Saving empty final dataset.")
        empty_df = pd.DataFrame()
        empty_df.to_csv(ARTIFACTS_DIR / "final_dataset.csv", index=False)
        return

    final_df = orders.copy()

    customers = load_csv("olist_customers_dataset.csv")
    order_items = load_csv("olist_order_items_dataset.csv")
    payments = load_csv("olist_order_payments_dataset.csv")
    reviews = load_csv("olist_order_reviews_dataset.csv")
    products = load_csv("olist_products_dataset.csv")
    sellers = load_csv("olist_sellers_dataset.csv")

    # 1) orders + customers
    final_df = safe_merge(final_df, customers, "customer_id", "customer_id", how="left")

    # 2) order_items first row per order_id
    order_items_first = group_first_by_order_id(order_items)
    final_df = safe_merge(final_df, order_items_first, "order_id", "order_id", how="left")

    # 3) payments first row per order_id
    payments_first = group_first_by_order_id(payments)
    final_df = safe_merge(final_df, payments_first, "order_id", "order_id", how="left")

    # 4) reviews first row per order_id
    reviews_first = group_first_by_order_id(reviews)
    final_df = safe_merge(final_df, reviews_first, "order_id", "order_id", how="left")

    # 5) products via product_id
    final_df = safe_merge(final_df, products, "product_id", "product_id", how="left")

    # 6) sellers via seller_id
    final_df = safe_merge(final_df, sellers, "seller_id", "seller_id", how="left")

    # Target: low_score = (review_score <= 2)
    if "review_score" in final_df.columns:
        try:
            score = pd.to_numeric(final_df["review_score"], errors="coerce")
            final_df["low_score"] = score <= 2
        except Exception as e:
            print(f"[ERROR] Failed to create low_score from review_score: {e}")
            final_df["low_score"] = pd.NA
    else:
        print("[WARN] 'review_score' column missing. low_score set to NA.")
        final_df["low_score"] = pd.NA

    out_path = ARTIFACTS_DIR / "final_dataset.csv"
    try:
        final_df.to_csv(out_path, index=False)
        print(f"[OK] Saved: {out_path}, shape={final_df.shape}")
    except Exception as e:
        print(f"[ERROR] Failed to save final dataset: {e}")


if __name__ == "__main__":
    main()