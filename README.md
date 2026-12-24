# 💧 Water Quality Intelligence (WQI) Classifier

A robust, leakage-aware machine learning framework for **multi-class water quality classification**, integrating feature selection, class imbalance handling, and a novel **Accuracy-Weighted Ensemble (AWE)** for high-fidelity environmental prediction.

---

## 🚀 Overview

This project implements an end-to-end supervised learning system that classifies water samples into **five standardized quality categories** derived from the Water Quality Index (WQI):

| Class       | WQI Range |
|------------|----------|
| Excellent  | 0 – 25   |
| Good       | 26 – 50  |
| Moderate   | 51 – 75  |
| Poor       | 76 – 100 |
| Very Poor  | > 100    |

The system combines:
- Statistical preprocessing  
- Embedded feature selection  
- Leakage-free resampling (SMOTE)  
- Stratified cross-validation  
- Multi-model ensemble learning  

---

## 🧠 Core Contribution: AWE-WQI Ensemble

The proposed **Adaptive Weighted Ensemble (AWE-WQI)** aggregates predictions from multiple classifiers using a performance-driven weighting scheme.

**Weighting:**
w_i = (F1_i^2) / Σ(F1_j^2)

**Final Prediction:**
ŷ = argmax Σ (w_i · P_i(y|x))



This approach amplifies high-performing models while suppressing weaker ones, improving robustness and generalization.

---

## ⚙️ Methodology Summary

The pipeline follows a strict leakage-free sequence:

1. WQI discretization into 5 classes & label encoding
2. Stratified train-test split (80/20, `random_state=42`)
3. **In-pipeline preprocessing** (fit strictly on training data / each CV training fold):
   - Mean imputation (`SimpleImputer`)
   - Embedded feature selection (`SelectFromModel` with Random Forest, median threshold)
   - Feature standardization (`StandardScaler`)
   - Class imbalance resampling (`SMOTE`, inside training folds only)
4. Model training & validation (K-Fold & Stratified K-Fold CV):
   - Random Forest
   - Gradient Boosting
   - AdaBoost
   - XGBoost
5. Hyperparameter tuning across all 4 models (Stratified K-Fold CV)
6. AWE-WQI ensemble aggregation using **CV-derived** squared weighted-F1 weights (no test-set leakage)
7. Held-out test evaluation & artifact export (`outputs/`)

---

## 📁 Project Structure

```text
AWE-WQI-Water-Quality-Classifier/
├── water_ml.py             # Leakage-free ML pipeline (training, CV, tuning, AWE-WQI)
├── Results_MADE.csv        # Dataset (295 samples, 9 features + WQI)
├── requirements.txt        # Python dependencies
├── tests/
│   └── test_pipeline.py    # Unit & end-to-end leakage/pipeline tests
├── outputs/                # Generated plots & metrics_summary.json (gitignored)
├── .gitignore
└── README.md
```

## 📂 Code & Data

This repository contains all components required for full reproducibility:

- `water_ml.py` → Complete ML pipeline  
- `Results_MADE.csv` → Dataset (295 samples, 9 features + WQI)  

---

## ▶️ How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the pipeline (saves plots and `metrics_summary.json` to `outputs/`):

```bash
python water_ml.py
```

Run the test suite:

```bash
pytest -v
```

The script performs:
- Leakage-free base model evaluation
- K-Fold and Stratified K-Fold cross-validation
- Stratified K-Fold hyperparameter tuning for all 4 classifiers
- CV-weighted AWE-WQI ensemble evaluation on the held-out test set
- Export of confusion matrix, feature importance, ROC curves, and `metrics_summary.json`

## 📊 Evaluation Results (Leakage-Free Held-Out Test Set)

| Metric | Score |
|---|---|
| Accuracy | 0.9831 |
| Precision (weighted) | 0.9844 |
| Recall (weighted) | 0.9831 |
| F1 Score (weighted) | 0.9829 |

Stratified K-Fold CV is used for both hyperparameter tuning and AWE-WQI weight computation to prevent test-set leakage.

🧪 Model Stack
Model	Purpose
Random Forest	Feature selection + baseline
Gradient Boosting	Residual learning
AdaBoost	Adaptive reweighting
XGBoost	Regularized boosting

🔒 Reproducibility
Fixed random_state = 42
Deterministic preprocessing and splitting
SMOTE applied correctly within training folds


📄 Research Paper

The complete methodology, experimental results, and analysis are documented in the accompanying research paper.

If you use this work, cite:
Water Quality Intelligence Classifier using AWE Ensemble and Stratified Validation, 2026.


📜 License

MIT License
