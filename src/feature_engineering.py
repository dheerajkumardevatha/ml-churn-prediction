"""
Feature engineering for player churn prediction.

PlayerFeatureBuilder handles RFM features, behavioral features,
a composite engagement score, categorical encoding, and missing value
imputation. Each method returns a copy of the DataFrame to avoid
in-place side effects.
"""

import numpy as np
import pandas as pd
from typing import List
from sklearn.preprocessing import LabelEncoder


class PlayerFeatureBuilder:
    """
    Build and transform features for churn model training and inference.

    Typical usage::

        builder = PlayerFeatureBuilder()
        df = builder.handle_missing(raw_df)
        df = builder.build_rfm_features(df)
        df = builder.build_behavioral_features(df)
        df = builder.build_engagement_score(df)
        df = builder.encode_categoricals(df)
    """

    # Columns that should be encoded as label integers
    CATEGORICAL_COLS = ["preferred_product", "platform", "country"]

    # Numeric columns used in downstream models
    NUMERIC_COLS = [
        "account_age_days",
        "days_since_last_bet",
        "avg_weekly_bets",
        "avg_stake_eur",
        "total_ggr_eur",
        "login_count_30d",
        "deposit_count_30d",
        "sport_bet_pct",
        "casino_bet_pct",
        "is_live_bettor",
        "bonus_usage_rate",
    ]

    def __init__(self) -> None:
        self._label_encoders: dict = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def build_rfm_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add Recency, Frequency, and Monetary features.

        Recency score   — inverse of days_since_last_bet; recent players
                          score higher (1 = bet today, 0 = 180+ days ago).
        Frequency score — normalised avg_weekly_bets on a 0–1 scale.
        Monetary score  — log-normalised avg_stake_eur.
        RFM composite   — equal-weight average of the three scores.

        Returns:
            DataFrame with four new columns:
            recency_score, frequency_score, monetary_score, rfm_score.
        """
        out = df.copy()

        max_days = 180.0
        out["recency_score"] = 1.0 - (out["days_since_last_bet"] / max_days).clip(0, 1)

        max_bets = 50.0
        out["frequency_score"] = (out["avg_weekly_bets"] / max_bets).clip(0, 1)

        # Log-transform stake, then min-max to [0,1]
        log_stake = np.log1p(out["avg_stake_eur"])
        out["monetary_score"] = (log_stake - log_stake.min()) / (
            log_stake.max() - log_stake.min() + 1e-9
        )

        out["rfm_score"] = (
            out["recency_score"] + out["frequency_score"] + out["monetary_score"]
        ) / 3.0

        return out

    def build_behavioral_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Derive features capturing product mix and cross-channel behaviour.

        New columns:
        - product_diversity  : 1 − |sport_bet_pct − casino_bet_pct|
                               (1 = perfectly balanced, 0 = single-product)
        - bets_per_login     : avg_weekly_bets / login_count_30d (weekly pace)
        - stake_per_deposit  : avg_stake_eur * avg_weekly_bets / deposit_count_30d
                               (bet volume relative to funding activity)
        - high_value_flag    : 1 if avg_stake_eur > 95th-percentile threshold
        - tenure_band        : 0=new(<90d), 1=growing(90-365d), 2=mature(>365d)

        Returns:
            DataFrame with the five new columns appended.
        """
        out = df.copy()

        out["product_diversity"] = 1.0 - (
            out["sport_bet_pct"] - out["casino_bet_pct"]
        ).abs()

        # Avoid division by zero for players with no logins
        out["bets_per_login"] = out["avg_weekly_bets"] / (
            out["login_count_30d"].replace(0, np.nan)
        )
        out["bets_per_login"] = out["bets_per_login"].fillna(0.0)

        weekly_bet_volume = out["avg_stake_eur"] * out["avg_weekly_bets"]
        out["stake_per_deposit"] = weekly_bet_volume / (
            out["deposit_count_30d"].replace(0, np.nan)
        )
        out["stake_per_deposit"] = out["stake_per_deposit"].fillna(0.0)

        # Threshold set on training data; use a fixed quantile here
        stake_p95 = out["avg_stake_eur"].quantile(0.95)
        out["high_value_flag"] = (out["avg_stake_eur"] >= stake_p95).astype(int)

        out["tenure_band"] = pd.cut(
            out["account_age_days"],
            bins=[-1, 90, 365, np.inf],
            labels=[0, 1, 2],
        ).astype(int)

        return out

    def build_engagement_score(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Build a composite engagement score (0–100) from multiple signals.

        Score = weighted sum of normalised indicators:
          - 35% recency_score
          - 25% frequency_score
          - 20% login activity (login_count_30d, normalised)
          - 10% deposit activity
          - 10% bonus engagement (inverse — heavy bonus use can signal value-seekers)

        Requires build_rfm_features to have been called first.

        Returns:
            DataFrame with 'engagement_score' column (float, 0–100).
        """
        if "recency_score" not in df.columns:
            raise ValueError(
                "Call build_rfm_features() before build_engagement_score()."
            )

        out = df.copy()

        login_norm = (out["login_count_30d"] / out["login_count_30d"].quantile(0.99)).clip(0, 1)
        deposit_norm = (out["deposit_count_30d"] / 12.0).clip(0, 1)
        # Inverse bonus: players who rely heavily on bonuses churn faster
        bonus_inv = 1.0 - out["bonus_usage_rate"]

        out["engagement_score"] = (
            0.35 * out["recency_score"]
            + 0.25 * out["frequency_score"]
            + 0.20 * login_norm
            + 0.10 * deposit_norm
            + 0.10 * bonus_inv
        ) * 100.0

        return out

    def encode_categoricals(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """
        Label-encode categorical columns in-place.

        On first call (fit=True) the encoders are fitted and stored
        so the same mapping is applied at inference time.

        Args:
            df:  Input DataFrame.
            fit: If True, fit new encoders; if False, use stored ones.

        Returns:
            DataFrame with categorical columns replaced by integer codes.
        """
        out = df.copy()

        for col in self.CATEGORICAL_COLS:
            if col not in out.columns:
                continue

            if fit:
                le = LabelEncoder()
                out[col] = le.fit_transform(out[col].astype(str))
                self._label_encoders[col] = le
            else:
                le = self._label_encoders.get(col)
                if le is None:
                    raise ValueError(
                        f"No fitted encoder for '{col}'. Call encode_categoricals(fit=True) first."
                    )
                # Handle unseen categories gracefully
                known = set(le.classes_)
                out[col] = out[col].astype(str).apply(
                    lambda x: x if x in known else le.classes_[0]
                )
                out[col] = le.transform(out[col])

        return out

    def handle_missing(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Impute missing values before feature construction.

        Strategy:
        - Numeric columns: median imputation.
        - Categorical columns: mode imputation.
        - Any remaining NaN: fill with 0.

        Returns:
            DataFrame with no missing values.
        """
        out = df.copy()

        for col in self.NUMERIC_COLS:
            if col in out.columns and out[col].isna().any():
                out[col] = out[col].fillna(out[col].median())

        for col in self.CATEGORICAL_COLS:
            if col in out.columns and out[col].isna().any():
                out[col] = out[col].fillna(out[col].mode()[0])

        out = out.fillna(0)
        return out

    def get_feature_columns(self, df: pd.DataFrame) -> List[str]:
        """
        Return the list of model-ready feature columns (excludes ID and target).

        Call after all build_* and encode_categoricals steps.
        """
        exclude = {"player_id", "churned"}
        return [c for c in df.columns if c not in exclude]
