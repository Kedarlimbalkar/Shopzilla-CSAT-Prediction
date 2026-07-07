"""
Train an XGBoost classifier to predict e-commerce Customer Satisfaction (CSAT)
scores from support-ticket interaction data.

Run:
    python src/train.py --data data/eCommerce_Customer_support_data.csv --out models/csat_xgb.pkl

This replaces the original notebook pipeline, which accidentally trained and
saved a model fit on `sklearn.datasets.make_classification` (synthetic,
random data) instead of the real ticket data. The bug is fixed here: the
model below is trained end-to-end on the actual Shopzilla dataset.
"""

import argparse
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV, train_test_split
import xgboost as xgb

FEATURE_COLUMNS = [
    "channel_name",
    "category",
    "Tenure Bucket",
    "Agent Shift",
    "Item_price",
    "Response_Time_Min",
    "Remark_Length",
]
TARGET_COLUMN = "CSAT Score"
CATEGORICAL_COLUMNS = ["channel_name", "category", "Tenure Bucket", "Agent Shift"]


def load_and_engineer_features(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)

    df["Issue_reported at"] = pd.to_datetime(df["Issue_reported at"], dayfirst=True)
    df["issue_responded"] = pd.to_datetime(df["issue_responded"], dayfirst=True)
    df["Response_Time_Min"] = (
        df["issue_responded"] - df["Issue_reported at"]
    ).dt.total_seconds() / 60
    df["Response_Time_Min"] = df["Response_Time_Min"].clip(lower=0)

    df["Remark_Length"] = df["Customer Remarks"].fillna("").str.len()
    df["Item_price"] = df["Item_price"].fillna(df["Item_price"].median())

    for col in CATEGORICAL_COLUMNS:
        df[col] = df[col].astype("category")

    keep = FEATURE_COLUMNS + [TARGET_COLUMN]
    return df[keep].dropna(subset=[TARGET_COLUMN])


def train(csv_path: str, out_path: str, n_iter: int = 15):
    df = load_and_engineer_features(csv_path)
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN].astype(int) - 1  # 0-indexed classes for XGBoost

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    clf = xgb.XGBClassifier(
        objective="multi:softmax",
        num_class=y.nunique(),
        eval_metric="mlogloss",
        enable_categorical=True,
        tree_method="hist",
        random_state=42,
    )

    param_distributions = {
        "n_estimators": [200, 300, 500],
        "max_depth": [3, 5, 7],
        "learning_rate": [0.01, 0.05, 0.1],
        "subsample": [0.7, 0.8, 0.9],
        "colsample_bytree": [0.7, 0.8, 0.9],
    }

    search = RandomizedSearchCV(
        estimator=clf,
        param_distributions=param_distributions,
        n_iter=n_iter,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        scoring="f1_weighted",
        n_jobs=-1,
        random_state=42,
        verbose=1,
    )
    search.fit(X_train, y_train)

    best_model = search.best_estimator_
    print("Best params:", search.best_params_)
    print("Best CV f1_weighted:", search.best_score_)

    y_pred = best_model.predict(X_test)
    print("\nHold-out classification report:")
    print(classification_report(y_test + 1, y_pred + 1))
    print("Confusion matrix:")
    print(confusion_matrix(y_test + 1, y_pred + 1))

    joblib.dump(best_model, out_path)
    print(f"\nSaved trained model to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/eCommerce_Customer_support_data.csv")
    parser.add_argument("--out", default="models/csat_xgb.pkl")
    parser.add_argument("--n_iter", type=int, default=15)
    args = parser.parse_args()
    train(args.data, args.out, args.n_iter)
