"""
Tests for src/feature_engineering.py and src/data_generator.py.

Run with:
    pytest tests/ -v
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Allow imports from project root
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data_generator import generate_player_data
from src.feature_engineering import PlayerFeatureBuilder


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def raw_df():
    """Small synthetic dataset shared across tests."""
    return generate_player_data(n_players=2_000, seed=99)


@pytest.fixture(scope="module")
def builder():
    return PlayerFeatureBuilder()


@pytest.fixture(scope="module")
def clean_df(raw_df, builder):
    """DataFrame after missing-value imputation."""
    return builder.handle_missing(raw_df)


@pytest.fixture(scope="module")
def full_df(clean_df, builder):
    """DataFrame after all feature engineering steps."""
    df = builder.build_rfm_features(clean_df)
    df = builder.build_behavioral_features(df)
    df = builder.build_engagement_score(df)
    df = builder.encode_categoricals(df, fit=True)
    return df


# ---------------------------------------------------------------------------
# Data generator tests
# ---------------------------------------------------------------------------

class TestDataGenerator:
    def test_row_count(self, raw_df):
        assert len(raw_df) == 2_000

    def test_churn_rate_in_expected_range(self, raw_df):
        churn_rate = raw_df["churned"].mean()
        assert 0.15 <= churn_rate <= 0.25, (
            f"Churn rate {churn_rate:.1%} is outside expected 15–25% range. "
            "Check the logistic coefficients in data_generator.py."
        )

    def test_churn_label_is_binary(self, raw_df):
        unique_vals = set(raw_df["churned"].unique())
        assert unique_vals <= {0, 1}

    def test_no_negative_days(self, raw_df):
        assert (raw_df["days_since_last_bet"] >= 0).all()
        assert (raw_df["account_age_days"] >= 0).all()

    def test_pct_columns_bounded(self, raw_df):
        for col in ["sport_bet_pct", "casino_bet_pct", "bonus_usage_rate"]:
            assert raw_df[col].between(0, 1).all(), f"{col} contains values outside [0, 1]"

    def test_expected_columns_present(self, raw_df):
        required = [
            "player_id", "account_age_days", "days_since_last_bet",
            "avg_weekly_bets", "avg_stake_eur", "total_ggr_eur",
            "login_count_30d", "deposit_count_30d", "sport_bet_pct",
            "casino_bet_pct", "is_live_bettor", "bonus_usage_rate",
            "preferred_product", "platform", "country", "churned",
        ]
        for col in required:
            assert col in raw_df.columns, f"Missing column: {col}"

    def test_avg_weekly_bets_positive(self, raw_df):
        assert (raw_df["avg_weekly_bets"] > 0).all()

    def test_avg_stake_positive(self, raw_df):
        assert (raw_df["avg_stake_eur"] > 0).all()

    def test_country_values(self, raw_df):
        valid_countries = {"GB", "DE", "AU", "IE", "NJ", "CO", "NV", "PA"}
        assert set(raw_df["country"].unique()).issubset(valid_countries)

    def test_platform_values(self, raw_df):
        valid_platforms = {"mobile_ios", "mobile_android", "web", "tablet"}
        assert set(raw_df["platform"].unique()).issubset(valid_platforms)

    def test_preferred_product_values(self, raw_df):
        valid_products = {"sports", "casino", "mixed"}
        assert set(raw_df["preferred_product"].unique()).issubset(valid_products)

    def test_reproducibility(self):
        df1 = generate_player_data(n_players=500, seed=42)
        df2 = generate_player_data(n_players=500, seed=42)
        pd.testing.assert_frame_equal(df1, df2)

    def test_different_seeds_differ(self):
        df1 = generate_player_data(n_players=500, seed=1)
        df2 = generate_player_data(n_players=500, seed=2)
        # Very unlikely to be identical
        assert not df1["days_since_last_bet"].equals(df2["days_since_last_bet"])


# ---------------------------------------------------------------------------
# handle_missing tests
# ---------------------------------------------------------------------------

class TestHandleMissing:
    def test_no_nulls_after_imputation(self, clean_df):
        null_counts = clean_df.isnull().sum()
        assert null_counts.sum() == 0, f"Nulls remain:\n{null_counts[null_counts > 0]}"

    def test_shape_preserved(self, raw_df, clean_df):
        assert raw_df.shape == clean_df.shape

    def test_imputes_introduced_nulls(self, raw_df, builder):
        """Inject NaNs and confirm they are filled."""
        dirty = raw_df.copy()
        dirty.loc[:10, "avg_weekly_bets"] = np.nan
        dirty.loc[5:15, "platform"] = np.nan
        result = builder.handle_missing(dirty)
        assert result["avg_weekly_bets"].isna().sum() == 0
        assert result["platform"].isna().sum() == 0


# ---------------------------------------------------------------------------
# build_rfm_features tests
# ---------------------------------------------------------------------------

class TestRFMFeatures:
    def test_new_columns_added(self, clean_df, builder):
        result = builder.build_rfm_features(clean_df)
        for col in ["recency_score", "frequency_score", "monetary_score", "rfm_score"]:
            assert col in result.columns

    def test_scores_bounded_0_1(self, clean_df, builder):
        result = builder.build_rfm_features(clean_df)
        for col in ["recency_score", "frequency_score", "monetary_score", "rfm_score"]:
            assert result[col].between(0, 1).all(), f"{col} has values outside [0, 1]"

    def test_shape_unchanged(self, clean_df, builder):
        result = builder.build_rfm_features(clean_df)
        assert result.shape[0] == clean_df.shape[0]
        assert result.shape[1] == clean_df.shape[1] + 4

    def test_recency_inversely_related_to_days(self, clean_df, builder):
        """Players who bet recently should have higher recency scores."""
        result = builder.build_rfm_features(clean_df)
        corr = result["days_since_last_bet"].corr(result["recency_score"])
        assert corr < -0.9, f"Expected strong negative correlation, got {corr:.3f}"

    def test_frequency_monotone_with_bets(self, clean_df, builder):
        result = builder.build_rfm_features(clean_df)
        corr = result["avg_weekly_bets"].corr(result["frequency_score"])
        assert corr > 0.9, f"Expected strong positive correlation, got {corr:.3f}"

    def test_rfm_score_is_mean_of_components(self, clean_df, builder):
        result = builder.build_rfm_features(clean_df)
        expected = (
            result["recency_score"]
            + result["frequency_score"]
            + result["monetary_score"]
        ) / 3.0
        pd.testing.assert_series_equal(
            result["rfm_score"].round(8),
            expected.round(8),
            check_names=False,
        )


# ---------------------------------------------------------------------------
# build_behavioral_features tests
# ---------------------------------------------------------------------------

class TestBehavioralFeatures:
    def test_new_columns_added(self, clean_df, builder):
        df_rfm = builder.build_rfm_features(clean_df)
        result = builder.build_behavioral_features(df_rfm)
        for col in ["product_diversity", "bets_per_login", "stake_per_deposit",
                    "high_value_flag", "tenure_band"]:
            assert col in result.columns

    def test_product_diversity_bounded(self, clean_df, builder):
        df_rfm = builder.build_rfm_features(clean_df)
        result = builder.build_behavioral_features(df_rfm)
        assert result["product_diversity"].between(0, 1).all()

    def test_bets_per_login_non_negative(self, clean_df, builder):
        df_rfm = builder.build_rfm_features(clean_df)
        result = builder.build_behavioral_features(df_rfm)
        assert (result["bets_per_login"] >= 0).all()

    def test_high_value_flag_binary(self, clean_df, builder):
        df_rfm = builder.build_rfm_features(clean_df)
        result = builder.build_behavioral_features(df_rfm)
        assert set(result["high_value_flag"].unique()).issubset({0, 1})

    def test_tenure_band_values(self, clean_df, builder):
        df_rfm = builder.build_rfm_features(clean_df)
        result = builder.build_behavioral_features(df_rfm)
        assert set(result["tenure_band"].unique()).issubset({0, 1, 2})


# ---------------------------------------------------------------------------
# build_engagement_score tests
# ---------------------------------------------------------------------------

class TestEngagementScore:
    def test_column_added(self, full_df):
        assert "engagement_score" in full_df.columns

    def test_score_range(self, full_df):
        assert full_df["engagement_score"].between(0, 100).all(), (
            f"engagement_score range: [{full_df['engagement_score'].min():.2f}, "
            f"{full_df['engagement_score'].max():.2f}]"
        )

    def test_requires_rfm_features(self, clean_df, builder):
        fresh_builder = PlayerFeatureBuilder()
        with pytest.raises(ValueError, match="build_rfm_features"):
            fresh_builder.build_engagement_score(clean_df)

    def test_score_correlates_with_recency(self, full_df):
        """Players with higher recency score should have higher engagement."""
        corr = full_df["recency_score"].corr(full_df["engagement_score"])
        assert corr > 0.2, f"Expected positive correlation with recency, got {corr:.3f}"


# ---------------------------------------------------------------------------
# encode_categoricals tests
# ---------------------------------------------------------------------------

class TestEncodeCategoricals:
    def test_categoricals_become_int(self, full_df):
        for col in ["preferred_product", "platform", "country"]:
            assert pd.api.types.is_integer_dtype(full_df[col]), (
                f"{col} should be integer after encoding, got {full_df[col].dtype}"
            )

    def test_no_nulls_after_encoding(self, full_df):
        for col in ["preferred_product", "platform", "country"]:
            assert full_df[col].isna().sum() == 0

    def test_inference_mode_uses_fitted_encoders(self, clean_df, builder):
        """fit=False should use the encoders fitted in the module fixture."""
        df_rfm = builder.build_rfm_features(clean_df)
        df_behav = builder.build_behavioral_features(df_rfm)
        df_eng = builder.build_engagement_score(df_behav)
        result = builder.encode_categoricals(df_eng, fit=False)
        for col in ["preferred_product", "platform", "country"]:
            assert pd.api.types.is_integer_dtype(result[col])

    def test_unfitted_encoder_raises(self, clean_df):
        fresh_builder = PlayerFeatureBuilder()
        df_rfm = fresh_builder.build_rfm_features(clean_df)
        df_behav = fresh_builder.build_behavioral_features(df_rfm)
        df_eng = fresh_builder.build_engagement_score(df_behav)
        with pytest.raises(ValueError, match="No fitted encoder"):
            fresh_builder.encode_categoricals(df_eng, fit=False)


# ---------------------------------------------------------------------------
# End-to-end pipeline test
# ---------------------------------------------------------------------------

class TestFullPipeline:
    def test_pipeline_produces_no_nulls(self, raw_df):
        b = PlayerFeatureBuilder()
        df = b.handle_missing(raw_df)
        df = b.build_rfm_features(df)
        df = b.build_behavioral_features(df)
        df = b.build_engagement_score(df)
        df = b.encode_categoricals(df, fit=True)
        assert df.isnull().sum().sum() == 0

    def test_feature_columns_excludes_id_and_target(self, full_df, builder):
        cols = builder.get_feature_columns(full_df)
        assert "player_id" not in cols
        assert "churned" not in cols

    def test_feature_columns_all_in_df(self, full_df, builder):
        cols = builder.get_feature_columns(full_df)
        for col in cols:
            assert col in full_df.columns

    def test_output_row_count_matches_input(self, raw_df):
        b = PlayerFeatureBuilder()
        df = b.handle_missing(raw_df)
        df = b.build_rfm_features(df)
        df = b.build_behavioral_features(df)
        df = b.build_engagement_score(df)
        df = b.encode_categoricals(df, fit=True)
        assert len(df) == len(raw_df)
