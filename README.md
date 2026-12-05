# Predictive Maintenance using Machine Learning and Explainable AI

Predicts machine failure from operating readings and explains each prediction with SHAP.

**Live app:** https://predictive-maintenance-xai-hornqxgdhwc62egtfach39.streamlit.app

## Dataset
AI4I 2020 Predictive Maintenance Dataset (synthetic), UCI Machine Learning Repository.

## Results (Gradient Boosting, 2,000 test records)
- Precision: 100%
- Recall: 79.4% (54 of 68 failures detected, 14 missed)
- F1-score: 88.5%

## Features
- Dashboard with summary cards and tabs
- SHAP explanations and similar records
- What-if simulator and lower-score suggestions
- Health score, anomaly detector and maintenance advisor
- Tool-life estimate (not a trained RUL model)
- Machine ranking and report download
- Alarm sound and rule-based help assistant

## Tools
Python, Pandas, Scikit-learn, SHAP, Streamlit

## Limitations
Synthetic data and no live sensors. For demonstration only.

## Author
Harshitha A
