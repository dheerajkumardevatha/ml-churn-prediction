"""
Inference script for player churn prediction.

Loads a trained model and feature builder, scores new player records,
and returns churn probability, a risk tier, and the top 3 churn drivers
using SHAP values.

Usage:
    # From code:
    from src.predict import ChurnPredictor
    predictor = ChurnPredictor()
    results = predictor.predict(df)

    # From CLI:
    python src/predict.py --input data/players_holdout.csv --output outputs/predictions.csv
"""

import argparse
import sys
from pathlib import Path
from typing import Union

import joblib
import numpy as np
import pandas as pd
import shap

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.feature_engineering import PlayerFeatureBuilder

OUTPUT_DIR = project_root / "outputs"

RISK_TIERS = {
    "High": (0.70, 1.01),
    "Medium": (0.40, 0.70),
    "Low": (0.00, 0.40),
}


def _assign_risk_tier(prob: float) -> str:
    for tier, (low, high) in RISK_TIERS.items():
        if low <= prob < high:
            return tier
    return "Low"


class ChurnPredictor:
    """
    Load a trained churn model and score new player records.

    Attributes:
        model: Trained sklearn/XGBoost estimator.
        builder: Fitted PlayerFeatureBuilder for consistent feature transforms.
        feature_columns: Ordered list of feature names the model expects.
    """

    def __init__(
        self,
        model_path: Union[str, Path] = OUTPUT_DIR / "model.pkl",
        builder_path: Union[str, Path] = OUTPUT_DIR / "feature_builder.pkl",
        feature_columns_path: Union[str, Path] = OUTPUT_DIR / "feature_columns.pkl",
    ) -> None:
        self.model = joblib.load(model_path)
        self.builder: PlayerFeatureBuilder = joblib.load(builder_path)
        self.feature_columns: list[str] = joblib.load(feature_columns_path)
        self._explainer = None  # lazy-loaded

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Score a DataFrame of players.

        Args:
            df: Raw player DataFrame. Must contain the same raw columns
                used during training (player_id optional but preserved if present).

        Returns:
            DataFrame with columns:
            - player_id (if present in input)
            - churn_probability (float, 0–1)
            - risk_tier (str: High / Medium / Low)
            - top_churn_driver_1, top_churn_driver_2, top_churn_driver_3
              (feature name + direction, e.g. "days_since_last_bet ↑")
        """
        player_ids = df["player_id"].values if "player_id" in df.columns else None

        X = self._preprocess(df)
        proba = self.model.predict_proba(X)[:, 1]
        tiers = [_assign_risk_tier(p) for p in proba]
        drivers = self._get_shap_drivers(X, top_n=3)

        result = pd.DataFrame({
            "churn_probability": np.round(proba, 4),
            "risk_tier": tiers,
            "top_churn_driver_1": [d[0] for d in drivers],
            "top_churn_driver_2": [d[1] for d in drivers],
            "top_churn_driver_3": [d[2] for d in drivers],
        })

        if player_ids is not None:
            result.insert(0, "player_id", player_ids)

        return result

    def predict_csv(self, input_path: Union[str, Path], output_path: Union[str, Path]) -> pd.DataFrame:
        """Score a CSV file and write results to output_path."""
        df = pd.read_csv(input_path)
        result = self.predict(df)
        result.to_csv(output_path, index=False)
        print(f"Scored {len(result):,} players → {output_path}")
        _print_summary(result)
        return result

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _preprocess(self, df: pd.DataFrame) -> pd.DataFrame:
        """Run the same feature engineering pipeline used at training time."""
        out = self.builder.handle_missing(df.copy())
        out = self.builder.build_rfm_features(out)
        out = self.builder.build_behavioral_features(out)
        out = self.builder.build_engagement_score(out)
        out = self.builder.encode_categoricals(out, fit=False)

        # Align columns: add missing cols as 0, drop extra cols, preserve order
        for col in self.feature_columns:
            if col not in out.columns:
                out[col] = 0
        return out[self.feature_columns]

    def _get_explainer(self, X: pd.DataFrame):
        """Lazy-load a SHAP explainer appropriate for the model type."""
        if self._explainer is not None:
            return self._explainer

        model = self.model
        # Unwrap sklearn Pipeline if needed
        if hasattr(model, "named_steps"):
            clf = model.named_steps.get("clf", model)
            # For tree models inside a pipeline we need the transformed data
            # so we use a TreeExplainer on the classifier directly
        else:
            clf = model

        model_type = type(clf).__name__
        if model_type in ("RandomForestClassifier", "XGBClassifier", "GradientBoostingClassifier"):
            self._explainer = shap.TreeExplainer(clf)
        else:
            # Logistic Regression — use LinearExplainer with a small background sample
            background = shap.maskers.Independent(X, max_samples=200)
            self._explainer = shap.LinearExplainer(clf, background)

        return self._explainer

    def _get_shap_drivers(self, X: pd.DataFrame, top_n: int = 3) -> list[list[str]]:
        """
        Return the top_n SHAP feature drivers for each player.

        Each driver is formatted as "feature_name ↑" or "feature_name ↓"
        to indicate whether the feature pushes the prediction toward
        churn (↑) or away from it (↓).
        """
        explainer = self._get_explainer(X)

        # For pipelines, transform X through all steps except the final estimator
        X_transformed = X
        if hasattr(self.model, "named_steps"):
            steps = list(self.model.named_steps.items())
            for name, step in steps[:-1]:  # all but last (classifier)
                X_transformed = step.transform(X_transformed)
            X_transformed = pd.DataFrame(X_transformed, columns=X.columns)

        shap_values = explainer.shap_values(X_transformed)

        # For binary classifiers, shap_values may be a list [class0, class1]
        if isinstance(shap_values, list):
            sv = shap_values[1]  # class 1 = churned
        else:
            sv = shap_values

        feature_names = list(X.columns)
        drivers = []

        for row in sv:
            # Sort by absolute SHAP value descending
            top_indices = np.argsort(np.abs(row))[::-1][:top_n]
            row_drivers = []
            for idx in top_indices:
                direction = "↑" if row[idx] > 0 else "↓"
                row_drivers.append(f"{feature_names[idx]} {direction}")
            # Pad if fewer than top_n features somehow
            while len(row_drivers) < top_n:
                row_drivers.append("n/a")
            drivers.append(row_drivers)

        return drivers


def _print_summary(result: pd.DataFrame) -> None:
    tier_counts = result["risk_tier"].value_counts()
    total = len(result)
    print("\nRisk tier distribution:")
    for tier in ["High", "Medium", "Low"]:
        n = tier_counts.get(tier, 0)
        print(f"  {tier:<8} {n:>6,} ({n/total:.1%})")
    print(f"\nMedian churn probability: {result['churn_probability'].median():.3f}")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score players for churn risk.")
    parser.add_argument("--input", required=True, help="Path to input CSV.")
    parser.add_argument(
        "--output",
        default=str(OUTPUT_DIR / "predictions.csv"),
        help="Path for output CSV (default: outputs/predictions.csv).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    predictor = ChurnPredictor()
    predictor.predict_csv(args.input, args.output)
