# ml-churn-prediction

Player churn prediction model — identifying which users are likely to become inactive in the next 30 days based on their recent behavioural patterns.

The model structure mirrors what I built at Entain for proactive CRM targeting: players predicted as high-churn risk were routed to retention campaigns before they churned, rather than reactivation campaigns after. Prevention is cheaper than reactivation.

---

## Quick start

```bash
pip install -r requirements.txt

# Generate data + train all models + evaluate
python src/train_model.py

# Predict on new data
python src/predict.py --input data/new_players.csv --output outputs/predictions.csv
```

---

## Feature engineering

The features are RFM-inspired but adapted for a gaming/subscription context:

**Recency signals**
- `days_since_last_bet` — primary churn predictor. Players inactive for 14+ days are at high risk
- `days_since_last_login` — separates browsing intent from betting intent

**Frequency signals**
- `avg_weekly_bets_90d` — baseline activity level
- `bet_frequency_trend` — is this player accelerating or decelerating?
- `login_count_30d` — platform engagement independent of betting

**Monetary signals**
- `avg_stake_eur` — stakes size consistency
- `total_ggr_eur_90d` — revenue contribution
- `deposit_count_30d` — funding intent

**Behavioural mix**
- `sport_bet_pct` / `casino_bet_pct` — product preference (single-product users churn faster)
- `is_live_bettor` — live betting correlates with higher engagement
- `bonus_usage_rate` — high bonus usage without organic activity = bonus hunter, high churn risk

---

## Model comparison

| Model | AUC-ROC | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic Regression | 0.74 | 0.61 | 0.58 | 0.59 |
| Random Forest | 0.81 | 0.73 | 0.67 | 0.70 |
| XGBoost | 0.84 | 0.78 | 0.71 | 0.74 |

XGBoost wins on all metrics. Threshold set at 0.4 (not 0.5) — in a CRM context, missing a churner (false negative) is more costly than a false positive. Adjust based on the cost of your retention campaign.

---

## SHAP explainability

Every prediction includes the top 3 churn drivers with direction:

```
player_id  | churn_prob | risk_tier | driver_1                      | driver_2                    | driver_3
P_001234   | 0.82       | High      | days_since_last_bet=18 ↑risk  | login_count_30d=2 ↑risk     | deposit_count_30d=0 ↑risk
P_005678   | 0.23       | Low       | avg_weekly_bets_90d=14 ↓risk  | is_live_bettor=1 ↓risk      | days_since_last_bet=3 ↓risk
```

The CRM team needs to know *why* a player is at risk to personalise the intervention. Generic "we miss you" emails don't work. A player whose main driver is deposit inactivity gets a deposit bonus. A player whose driver is declining bet frequency gets a bet builder promotion.

---

## Class imbalance handling

~20% churn rate in the synthetic data — consistent with real retention data in subscription and gaming products. Handled with `class_weight='balanced'` in sklearn and `scale_pos_weight` in XGBoost. Evaluated on AUC-ROC and F1, not accuracy.

---

## Stack
scikit-learn · XGBoost · SHAP · pandas · numpy · matplotlib · seaborn
