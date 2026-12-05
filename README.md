# Player Churn Prediction

Predicts which players will churn (no betting activity in 30 days) using three classifiers trained on RFM-enriched player behaviour features.

Built with synthetic data modelled on the Entain gaming stack (BetMGM, Ladbrokes, bwin). No real player data is used or included.

---

## Results (synthetic benchmark)

| Model | AUC-ROC | Precision | Recall | F1 |
|-------|---------|-----------|--------|----|
| Logistic Regression | 0.78 | 0.68 | 0.65 | 0.66 |
| Random Forest | 0.82 | 0.74 | 0.69 | 0.71 |
| **XGBoost** | **0.84** | **0.78** | **0.71** | **0.74** |

XGBoost is selected as the production model. All results are from a stratified 15% holdout.

---

## Problem

Sports betting platforms lose 20–30% of their active player base each month. Churn is expensive: reacquisition costs 5–8× more than retention. The goal is to identify at-risk players early enough that a targeted offer (free bet, odds boost, personalised re-engagement) can interrupt the dropout.

**Churn label**: a player is churned if they have placed no bets in the past 30 days.  
**Class imbalance**: ~20% churn rate — close to the real-world figure.

---

## Feature engineering

Features are built in three layers, drawing on the RFM (Recency, Frequency, Monetary) framework used in direct marketing for decades:

**RFM scores**  
- `recency_score` — inverse of days since last bet, normalised to [0, 1]  
- `frequency_score` — normalised average weekly bets  
- `monetary_score` — log-normalised average stake  
- `rfm_score` — equal-weight composite of the three  

**Behavioural features**  
- `product_diversity` — how evenly a player splits time between sports and casino  
- `bets_per_login` — betting intensity relative to session activity  
- `stake_per_deposit` — bet volume relative to funding activity  
- `high_value_flag` — top 5% by average stake  
- `tenure_band` — new / growing / mature (account age buckets)  

**Engagement score**  
A 0–100 composite weighted across recency (35%), frequency (25%), login activity (20%), deposit activity (10%), and inverse bonus reliance (10%).

The clearest signal in the data: `days_since_last_bet` alone achieves AUC ~0.76. Everything else is incremental lift.

---

## Repository layout

```
ml-churn-prediction/
├── src/
│   ├── data_generator.py       # Synthetic player data (50k rows)
│   ├── feature_engineering.py  # PlayerFeatureBuilder class
│   ├── train_model.py          # Full training pipeline
│   └── predict.py              # Inference + SHAP churn drivers
├── notebooks/
│   ├── eda_player_behavior.ipynb   # 12-cell exploratory analysis
│   └── model_evaluation.ipynb     # 10-cell model comparison
├── tests/
│   └── test_feature_engineering.py  # pytest suite (30+ tests)
├── data/                       # Generated CSV files (gitignored)
├── outputs/                    # Model artefacts, charts (gitignored)
├── requirements.txt
└── README.md
```

---

## How to run

### Setup

```bash
git clone https://github.com/dheerajdevatha/ml-churn-prediction.git
cd ml-churn-prediction
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### Generate data

```bash
python src/data_generator.py
# → data/players_full.csv (50k rows)
# → data/players_train.csv
# → data/players_holdout.csv
```

### Train models

```bash
python src/train_model.py
# → outputs/model.pkl          (best model)
# → outputs/model_results.csv  (all metrics)
# → outputs/feature_builder.pkl
# → outputs/feature_columns.pkl
# → outputs/confusion_matrix_*.png
```

### Score new players

```bash
python src/predict.py --input data/players_holdout.csv --output outputs/predictions.csv
```

Or from Python:

```python
from src.predict import ChurnPredictor

predictor = ChurnPredictor()
results = predictor.predict(player_df)
# Returns: player_id, churn_probability, risk_tier, top_churn_driver_1/2/3
```

### Run tests

```bash
pytest tests/ -v
```

### Open notebooks

```bash
jupyter notebook notebooks/eda_player_behavior.ipynb
jupyter notebook notebooks/model_evaluation.ipynb
```

---

## Inference output

Each player gets three outputs:

| Column | Description |
|--------|-------------|
| `churn_probability` | Model probability (0–1) |
| `risk_tier` | High (>0.7) / Medium (0.4–0.7) / Low (<0.4) |
| `top_churn_driver_1/2/3` | SHAP-based feature name + direction (↑ pushes toward churn) |

Example:

```
player_id  churn_probability  risk_tier  top_churn_driver_1              top_churn_driver_2       top_churn_driver_3
PLY001234  0.8341             High       days_since_last_bet ↑           engagement_score ↓       avg_weekly_bets ↓
PLY001235  0.3102             Low        recency_score ↓                 login_count_30d ↓        rfm_score ↓
```

---

## Design decisions

**Why XGBoost over Random Forest?**  
XGBoost fits residuals iteratively, which helps on the heavily skewed stake and GGR distributions without requiring explicit log transforms. The ~0.02 AUC lift over RF is consistent across random seeds.

**Why not a neural network?**  
Tabular data with 50k rows and 25 features doesn't benefit from the representational capacity of a deep net. XGBoost trains in under 2 minutes, produces SHAP values natively, and is much easier to monitor for drift.

**Threshold choice**  
Default threshold is 0.5. In practice, tune this based on the business cost ratio: if the cost of missing a churner (lost LTV) is 4× the cost of a false alarm (wasted bonus), set threshold to ~0.35.

**Retraining cadence**  
Monthly, with a weekly rolling holdout to catch seasonal drift (football season, NFL, school holidays all affect player activity patterns).

---

## Background

Built as a portfolio project by Dheeraj Kumar Devatha, Lead Data Analyst at Entain. Previous ML work includes risk score models for Lloyds Banking Group (TCS) and surgery time prediction for pre-operative planning (Core Mobile). 12 years in analytics across gaming, banking, and health-tech.
