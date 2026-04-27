from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from config import ARTIFACTS_DIR, MEMORY_DIR

import json
import numpy as np
import pandas as pd
import joblib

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
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier


def make_onehot_encoder():
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=True)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=True)


def safe_proba(model, x):
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(x)
        classes = model.classes_
        if 1 in classes:
            pos_idx = int(np.where(classes == 1)[0][0])
        else:
            pos_idx = -1
        return proba[:, pos_idx]
    if hasattr(model, "decision_function"):
        scores = model.decision_function(x)
        return 1.0 / (1.0 + np.exp(-scores))
    return model.predict(x).astype(float)


def to_float_or_none(value):
    if value is None:
        return None
    try:
        if np.isnan(value):
            return None
    except TypeError:
        pass
    return float(value)


def evaluate_model(y_true, y_pred, y_proba):
    metrics = {
        "accuracy": to_float_or_none(accuracy_score(y_true, y_pred)),
        "precision": to_float_or_none(precision_score(y_true, y_pred, zero_division=0)),
        "recall": to_float_or_none(recall_score(y_true, y_pred, zero_division=0)),
        "f1": to_float_or_none(f1_score(y_true, y_pred, zero_division=0)),
    }

    try:
        metrics["roc_auc"] = to_float_or_none(roc_auc_score(y_true, y_proba))
    except ValueError:
        metrics["roc_auc"] = None

    try:
        metrics["average_precision"] = to_float_or_none(average_precision_score(y_true, y_proba))
    except ValueError:
        metrics["average_precision"] = None

    return metrics


def main():
    np.random.seed(42)

    dataset_path = ARTIFACTS_DIR / "features_dataset.csv"
    metrics_path = ARTIFACTS_DIR / "model_metrics.json"
    predictions_path = ARTIFACTS_DIR / "predictions.csv"
    model_path = MEMORY_DIR / "best_model.pkl"

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    MEMORY_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading dataset...")
    df = pd.read_csv(dataset_path)

    target_col = "low_score"
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataset.")

    df = df.dropna(subset=[target_col]).copy()

    y = df[target_col]
    if not np.issubdtype(y.dtype, np.number):
        y = y.astype(str)
        unique_vals = sorted(y.unique().tolist())
        if len(unique_vals) != 2:
            raise ValueError("Target must be binary.")
        mapping = {unique_vals[0]: 0, unique_vals[1]: 1}
        y = y.map(mapping).astype(int)
    else:
        y = y.astype(int)

    X = df.drop(columns=[target_col])

    leakage_columns = [
        "review_score",
        "avg_review_score",
    ]
    technical_id_columns = [
        "order_id",
        "customer_id",
        "product_id",
        "main_product_id",
        "main_seller_id",
        "customer_unique_id",
        "seller_id",
    ]

    drop_cols = [c for c in leakage_columns + technical_id_columns if c in X.columns]
    if drop_cols:
        X = X.drop(columns=drop_cols)

    print("Splitting train/test...")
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
            ("onehot", make_onehot_encoder()),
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
            solver="liblinear",
            random_state=42,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
        "gradient_boosting": GradientBoostingClassifier(
            random_state=42,
        ),
    }

    all_results = {}
    trained_pipelines = {}

    print("Training models...")
    for name, clf in models.items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", clf),
            ]
        )

        pipe.fit(X_train, y_train)

        y_pred = pipe.predict(X_test)
        y_proba = safe_proba(pipe.named_steps["model"], pipe.named_steps["preprocessor"].transform(X_test))
        metrics = evaluate_model(y_test, y_pred, y_proba)

        all_results[name] = metrics
        trained_pipelines[name] = pipe

    def rank_score(m):
        ap = m.get("average_precision")
        if ap is not None:
            return ap
        ra = m.get("roc_auc")
        if ra is not None:
            return ra
        return -np.inf

    best_model_name = max(all_results.keys(), key=lambda k: rank_score(all_results[k]))
    best_pipeline = trained_pipelines[best_model_name]

    print(f"Best model: {best_model_name}")

    best_y_pred = best_pipeline.predict(X_test)
    best_transformed = best_pipeline.named_steps["preprocessor"].transform(X_test)
    best_y_proba = safe_proba(best_pipeline.named_steps["model"], best_transformed)

    predictions_df = pd.DataFrame(
        {
            "y_true": y_test.astype(int).to_numpy(),
            "y_pred": np.asarray(best_y_pred).astype(int),
            "y_proba": np.asarray(best_y_proba).astype(float),
        }
    )
    predictions_df.to_csv(predictions_path, index=False)

    metrics_output = {
        "target": target_col,
        "n_rows": int(df.shape[0]),
        "n_features_used": int(X.shape[1]),
        "best_model": best_model_name,
        "models": all_results,
    }
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_output, f, indent=2)

    joblib.dump(best_pipeline, model_path)

    print("Done.")


if __name__ == "__main__":
    main()