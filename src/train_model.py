"""
Model training pipeline for player churn prediction.

Trains three classifiers (Logistic Regression, Random Forest, XGBoost),
tunes RF and XGB with RandomizedSearchCV, evaluates on a held-out test set,
saves the best model, and logs all metrics to outputs/model_results.csv.

Usage:
    python src/train_model.py

Outputs:
    outputs/model.pkl          — best model (joblib)
    outputs/model_results.csv  — metrics for all three models
    outputs/confusion_matrix_<model>.png  — confusion matrix plots
"""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, RandomizedSearchCV, StratifiedKFold
from sklearn.metrics import (
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

# Allow running from project root or src/
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.data_generator import generate_player_data
from src.feature_engineering import PlayerFeatureBuilder

RANDOM_SEED = 42
OUTPUT_DIR = project_root / "outputs"
DATA_DIR = project_root / "data"


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------

def load_and_prepare(n_players: int = 50_000) -> tuple[pd.DataFrame, pd.Series]:
    """Generate or load player data and run full feature engineering pipeline."""
    data_path = DATA_DIR / "players_full.csv"

    if data_path.exists():
        print(f"Loading existing dataset from {data_path}")
        df = pd.read_csv(data_path)
    else:
        print(f"Generating {n_players:,} synthetic player records…")
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        df = generate_player_data(n_players=n_players)
        df.to_csv(data_path, index=False)

    builder = PlayerFeatureBuilder()
    df = builder.handle_missing(df)
    df = builder.build_rfm_features(df)
    df = builder.build_behavioral_features(df)
    df = builder.build_engagement_score(df)
    df = builder.encode_categoricals(df, fit=True)

    # Save fitted builder for use in predict.py
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(builder, OUTPUT_DIR / "feature_builder.pkl")

    feature_cols = builder.get_feature_columns(df)
    X = df[feature_cols]
    y = df["churned"]

    print(f"\nDataset: {len(df):,} players | {len(feature_cols)} features")
    print(f"Churn rate: {y.mean():.1%}")
    return X, y


# ---------------------------------------------------------------------------
# Model definitions
# ---------------------------------------------------------------------------

def build_models() -> dict:
    """Return a dict of model name → estimator (or pipeline)."""
    lr_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=RANDOM_SEED,
        )),
    ])

    rf = RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )

    xgb = XGBClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=4,  # ~4:1 negative:positive class ratio
        eval_metric="logloss",
        random_state=RANDOM_SEED,
        verbosity=0,
    )

    return {
        "LogisticRegression": lr_pipeline,
        "RandomForest": rf,
        "XGBoost": xgb,
    }


# ---------------------------------------------------------------------------
# Hyperparameter tuning
# ---------------------------------------------------------------------------

def tune_random_forest(rf: RandomForestClassifier, X_train, y_train) -> RandomForestClassifier:
    param_dist = {
        "n_estimators": [200, 300, 500],
        "max_depth": [None, 10, 20, 30],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
        "max_features": ["sqrt", "log2"],
    }
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_SEED)
    search = RandomizedSearchCV(
        rf, param_dist,
        n_iter=20,
        scoring="roc_auc",
        cv=cv,
        random_state=RANDOM_SEED,
        n_jobs=-1,
        verbose=1,
    )
    search.fit(X_train, y_train)
    print(f"  RF best CV AUC: {search.best_score_:.4f}")
    print(f"  RF best params: {search.best_params_}")
    return search.best_estimator_


def tune_xgboost(xgb: XGBClassifier, X_train, y_train) -> XGBClassifier:
    param_dist = {
        "n_estimators": [200, 300, 500],
        "max_depth": [4, 6, 8],
        "learning_rate": [0.01, 0.05, 0.1],
        "subsample": [0.7, 0.8, 0.9],
        "colsample_bytree": [0.7, 0.8, 0.9],
        "min_child_weight": [1, 3, 5],
        "gamma": [0, 0.1, 0.2],
    }
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_SEED)
    search = RandomizedSearchCV(
        xgb, param_dist,
        n_iter=20,
        scoring="roc_auc",
        cv=cv,
        random_state=RANDOM_SEED,
        n_jobs=-1,
        verbose=1,
    )
    search.fit(X_train, y_train)
    print(f"  XGB best CV AUC: {search.best_score_:.4f}")
    print(f"  XGB best params: {search.best_params_}")
    return search.best_estimator_


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

def evaluate(model, X_test, y_test, model_name: str) -> dict:
    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= 0.5).astype(int)

    metrics = {
        "model": model_name,
        "auc_roc": round(roc_auc_score(y_test, y_proba), 4),
        "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
        "f1": round(f1_score(y_test, y_pred, zero_division=0), 4),
    }

    print(f"\n{'='*50}")
    print(f"  {model_name}")
    print(f"{'='*50}")
    for k, v in metrics.items():
        if k != "model":
            print(f"  {k:<15} {v:.4f}")
    print("\nClassification report:")
    print(classification_report(y_test, y_pred, target_names=["Retained", "Churned"]))

    _plot_confusion_matrix(y_test, y_pred, model_name)
    return metrics


def _plot_confusion_matrix(y_test, y_pred, model_name: str) -> None:
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Retained", "Churned"],
        yticklabels=["Retained", "Churned"],
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix — {model_name}")
    fig.tight_layout()
    out_path = OUTPUT_DIR / f"confusion_matrix_{model_name.lower().replace(' ', '_')}.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Confusion matrix saved: {out_path.name}")


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

def train() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load data
    X, y = load_and_prepare()

    # 2. Split: 70% train, 15% val (unused post-tuning), 15% test
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=0.15, stratify=y, random_state=RANDOM_SEED
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=0.15 / 0.85,
        stratify=y_trainval, random_state=RANDOM_SEED
    )
    print(f"\nSplit sizes — train: {len(X_train):,} | val: {len(X_val):,} | test: {len(X_test):,}")

    models = build_models()
    all_metrics = []
    trained_models = {}

    # 3. Logistic Regression — no tuning needed
    print("\n--- Training Logistic Regression ---")
    models["LogisticRegression"].fit(X_train, y_train)
    trained_models["LogisticRegression"] = models["LogisticRegression"]
    all_metrics.append(evaluate(models["LogisticRegression"], X_test, y_test, "LogisticRegression"))

    # 4. Random Forest — tune
    print("\n--- Tuning Random Forest ---")
    best_rf = tune_random_forest(models["RandomForest"], X_train, y_train)
    trained_models["RandomForest"] = best_rf
    all_metrics.append(evaluate(best_rf, X_test, y_test, "RandomForest"))

    # 5. XGBoost — tune
    print("\n--- Tuning XGBoost ---")
    best_xgb = tune_xgboost(models["XGBoost"], X_train, y_train)
    trained_models["XGBoost"] = best_xgb
    all_metrics.append(evaluate(best_xgb, X_test, y_test, "XGBoost"))

    # 6. Pick best model by AUC-ROC
    results_df = pd.DataFrame(all_metrics).sort_values("auc_roc", ascending=False)
    results_df.to_csv(OUTPUT_DIR / "model_results.csv", index=False)
    print(f"\nAll results saved to outputs/model_results.csv")
    print(results_df.to_string(index=False))

    best_name = results_df.iloc[0]["model"]
    best_model = trained_models[best_name]
    print(f"\nBest model: {best_name} (AUC-ROC {results_df.iloc[0]['auc_roc']:.4f})")

    # 7. Save best model + feature column list
    joblib.dump(best_model, OUTPUT_DIR / "model.pkl")
    joblib.dump(list(X.columns), OUTPUT_DIR / "feature_columns.pkl")
    print(f"Model saved to outputs/model.pkl")
    print(f"Feature list saved to outputs/feature_columns.pkl")


if __name__ == "__main__":
    train()
