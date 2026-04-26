import json
import numpy as np
import pandas as pd
from joblib import dump
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier


DATASET_PATH = "/Users/dezurn/Desktop/СМАДиМО/ГП3/artifacts/features_dataset.csv"
METRICS_PATH = "/Users/dezurn/Desktop/СМАДиМО/ГП3/artifacts/model_metrics.json"
PREDICTIONS_PATH = "/Users/dezurn/Desktop/СМАДиМО/ГП3/artifacts/predictions.csv"
BEST_MODEL_PATH = "/Users/dezurn/Desktop/СМАДиМО/ГП3/memory/best_model.pkl"
TARGET_COL = "low_score"


def _build_onehot():
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=True)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=True)


def _to_binary_target(y):
    if y.dtype == bool:
        return y.astype(int)
    if y.dtype == object:
        y_lower = y.astype(str).str.lower().str.strip()
        mapping = {"true": 1, "false": 0, "1": 1, "0": 0}
        y_mapped = y_lower.map(mapping)
        if y_mapped.isna().any():
            raise ValueError("Target column contains non-binary values.")
        return y_mapped.astype(int)
    unique_vals = pd.Series(y).dropna().unique()
    if len(unique_vals) > 2:
        raise ValueError("Target column is not binary.")
    return pd.Series(y).astype(int)


def _safe_predict_proba_or_score(fitted_pipeline, x):
    clf = fitted_pipeline.named_steps["model"]
    if hasattr(clf, "predict_proba"):
        proba = fitted_pipeline.predict_proba(x)[:, 1]
        return proba
    if hasattr(clf, "decision_function"):
        scores = fitted_pipeline.decision_function(x)
        scores = np.asarray(scores, dtype=float)
        min_s = scores.min()
        max_s = scores.max()
        if max_s - min_s == 0:
            return np.zeros_like(scores, dtype=float)
        return (scores - min_s) / (max_s - min_s)
    preds = fitted_pipeline.predict(x)
    return np.asarray(preds, dtype=float)


def main():
    print("Loading dataset...")
    df = pd.read_csv(DATASET_PATH)

    if TARGET_COL not in df.columns:
        raise ValueError(f"Target column '{TARGET_COL}' not found in dataset.")

    leakage_columns = [
        "review_score",
        "review_comment_title",
        "review_comment_message",
        "review_id",
        "review_creation_date",
        "review_answer_timestamp",
    ]
    existing_leakage = [c for c in leakage_columns if c in df.columns]
    if existing_leakage:
        df = df.drop(columns=existing_leakage)

    technical_id_columns = [
        "order_id",
        "customer_id",
        "customer_unique_id",
        "product_id",
        "seller_id",
    ]
    existing_ids = [c for c in technical_id_columns if c in df.columns]
    if existing_ids:
        df = df.drop(columns=existing_ids)

    y = _to_binary_target(df[TARGET_COL])
    X = df.drop(columns=[TARGET_COL])

    print("Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    numeric_cols = X_train.select_dtypes(include=[np.number, "bool"]).columns.tolist()
    categorical_cols = [c for c in X_train.columns if c not in numeric_cols]

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", _build_onehot()),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_cols),
            ("cat", categorical_pipeline, categorical_cols),
        ],
        remainder="drop",
    )

    models = {
        "logistic_regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=100,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
        "decision_tree": DecisionTreeClassifier(
            class_weight="balanced",
            random_state=42,
        ),
    }

    all_metrics = {}
    best_model_name = None
    best_model_pipeline = None
    best_f1 = -1.0
    best_preds = None
    best_proba = None

    print("Training models...")
    for model_name, model in models.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", model),
            ]
        )

        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        y_proba = _safe_predict_proba_or_score(pipeline, X_test)

        metrics = {
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "precision": float(precision_score(y_test, y_pred, zero_division=0)),
            "recall": float(recall_score(y_test, y_pred, zero_division=0)),
            "f1": float(f1_score(y_test, y_pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_test, y_proba)),
            "average_precision": float(average_precision_score(y_test, y_proba)),
        }
        all_metrics[model_name] = metrics

        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            best_model_name = model_name
            best_model_pipeline = pipeline
            best_preds = y_pred
            best_proba = y_proba

        print(f"Done: {model_name}")

    output_metrics = {
        "best_model": best_model_name,
        "selection_metric": "f1",
        "models": all_metrics,
    }

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(output_metrics, f, ensure_ascii=False, indent=2)

    predictions_df = pd.DataFrame(
        {
            "y_true": y_test.values,
            "y_pred": np.asarray(best_preds).astype(int),
            "y_proba": np.asarray(best_proba, dtype=float),
        }
    )
    predictions_df.to_csv(PREDICTIONS_PATH, index=False)

    dump(best_model_pipeline, BEST_MODEL_PATH)

    print(f"Best model: {best_model_name}")
    print("Saved metrics, predictions, and model.")


if __name__ == "__main__":
    main()