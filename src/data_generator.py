"""
Synthetic player data generator for churn prediction.

Generates 50,000 players with realistic feature distributions and
a churn label correlated with recency and frequency — not random.
Churn rate targets ~20% of the population.
"""

import numpy as np
import pandas as pd
from pathlib import Path

RANDOM_SEED = 42


def generate_player_data(n_players: int = 50_000, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """
    Generate a synthetic player dataset.

    Churn definition: no activity in the past 30 days.
    Label is correlated with recency (days_since_last_bet) and
    frequency (avg_weekly_bets). Players who haven't bet recently
    and bet infrequently are much more likely to be churned.

    Args:
        n_players: Number of player records to generate.
        seed: Random seed for reproducibility.

    Returns:
        DataFrame with one row per player and a binary 'churned' column.
    """
    rng = np.random.default_rng(seed)

    # --- Account characteristics ---
    account_age_days = rng.integers(30, 1825, size=n_players)  # 1 month – 5 years

    # --- Recency ---
    # Skew toward recent: most players bet within the last 60 days
    days_since_last_bet = rng.exponential(scale=25, size=n_players).clip(0, 180).astype(int)

    # --- Frequency ---
    # Roughly log-normal: a few high-volume bettors, many casual ones
    avg_weekly_bets = np.round(
        rng.lognormal(mean=1.2, sigma=0.9, size=n_players).clip(0.1, 50), 1
    )

    # --- Monetary ---
    avg_stake_eur = np.round(
        rng.lognormal(mean=2.8, sigma=0.8, size=n_players).clip(1, 2000), 2
    )
    total_ggr_eur = np.round(
        avg_stake_eur * avg_weekly_bets * rng.uniform(0.03, 0.12, size=n_players) * 52, 2
    )
    # Some players have negative GGR (they won money)
    winner_mask = rng.random(size=n_players) < 0.15
    total_ggr_eur[winner_mask] *= -rng.uniform(0.1, 0.5, size=winner_mask.sum())

    # --- Product mix ---
    sport_bet_pct = np.round(rng.beta(a=2.5, b=1.5, size=n_players).clip(0, 1), 3)
    casino_bet_pct = np.round((1 - sport_bet_pct) * rng.beta(a=1.5, b=2, size=n_players), 3)

    preferred_product = np.where(
        sport_bet_pct > 0.6, "sports",
        np.where(casino_bet_pct > 0.4, "casino", "mixed")
    )

    # --- Engagement ---
    login_count_30d = np.round(avg_weekly_bets * 4 * rng.uniform(0.8, 2.5, size=n_players)).clip(0, 200).astype(int)
    deposit_count_30d = rng.integers(0, 12, size=n_players)

    is_live_bettor = (rng.random(size=n_players) < 0.35).astype(int)
    bonus_usage_rate = np.round(rng.beta(a=1.2, b=3.5, size=n_players).clip(0, 1), 3)

    # --- Categorical ---
    countries = ["GB", "DE", "AU", "IE", "NJ", "CO", "NV", "PA"]
    country_weights = [0.28, 0.18, 0.15, 0.10, 0.10, 0.07, 0.07, 0.05]
    country = rng.choice(countries, size=n_players, p=country_weights)

    platforms = ["mobile_ios", "mobile_android", "web", "tablet"]
    platform_weights = [0.38, 0.32, 0.22, 0.08]
    platform = rng.choice(platforms, size=n_players, p=platform_weights)

    # --- Churn label ---
    # Logistic-ish probability based on recency and frequency
    # High days_since_last_bet → higher churn risk
    # Low avg_weekly_bets → higher churn risk
    recency_score = days_since_last_bet / 180.0          # 0–1, higher = more churned
    frequency_score = 1.0 - (avg_weekly_bets / 50.0).clip(0, 1)  # 0–1, higher = less active

    churn_logit = (
        -3.0                                   # intercept keeps base rate ~20%
        + 5.5 * recency_score
        + 1.0 * frequency_score
        - 0.8 * (login_count_30d / 200.0)
        - 0.3 * (deposit_count_30d / 12.0)
        + rng.normal(0, 0.4, size=n_players)   # noise
    )
    churn_prob = 1 / (1 + np.exp(-churn_logit))
    churned = (rng.random(size=n_players) < churn_prob).astype(int)

    # --- Assemble ---
    df = pd.DataFrame({
        "player_id": [f"PLY{i:06d}" for i in range(1, n_players + 1)],
        "account_age_days": account_age_days,
        "days_since_last_bet": days_since_last_bet,
        "avg_weekly_bets": avg_weekly_bets,
        "avg_stake_eur": avg_stake_eur,
        "total_ggr_eur": total_ggr_eur,
        "login_count_30d": login_count_30d,
        "deposit_count_30d": deposit_count_30d,
        "sport_bet_pct": sport_bet_pct,
        "casino_bet_pct": casino_bet_pct,
        "is_live_bettor": is_live_bettor,
        "bonus_usage_rate": bonus_usage_rate,
        "preferred_product": preferred_product,
        "platform": platform,
        "country": country,
        "churned": churned,
    })

    return df


def save_data(df: pd.DataFrame, output_dir: str = "data") -> None:
    """Save full dataset and 80/20 train/holdout split."""
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)

    df.to_csv(path / "players_full.csv", index=False)

    train = df.sample(frac=0.8, random_state=RANDOM_SEED)
    holdout = df.drop(train.index)
    train.to_csv(path / "players_train.csv", index=False)
    holdout.to_csv(path / "players_holdout.csv", index=False)

    print(f"Saved {len(df):,} players to {path}/")
    print(f"  Full dataset:  {path}/players_full.csv")
    print(f"  Train split:   {path}/players_train.csv  ({len(train):,} rows)")
    print(f"  Holdout split: {path}/players_holdout.csv ({len(holdout):,} rows)")
    churn_rate = df["churned"].mean()
    print(f"  Overall churn rate: {churn_rate:.1%}")


if __name__ == "__main__":
    df = generate_player_data(n_players=50_000)
    save_data(df, output_dir="data")
