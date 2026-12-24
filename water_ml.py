"""Leakage-free Water Quality Intelligence (WQI) classification pipeline with AWE-WQI ensemble."""

from __future__ import annotations

import argparse
import json
import os
import warnings
from itertools import product
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.feature_selection import SelectFromModel
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_curve,
)
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler, label_binarize
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

DEFAULT_DATA_PATH = Path(__file__).resolve().parent / "Results_MADE.csv"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
MODEL_NAMES = ["Random Forest", "Gradient Boosting", "AdaBoost", "XGBoost"]
RANDOM_STATE = 42


def classify_wqi(wqi: float) -> str:
    """Map a numeric Water Quality Index (WQI) value to its quality category."""
    if wqi <= 25:
        return "Excellent"
    if wqi <= 50:
        return "Good"
    if wqi <= 75:
        return "Moderate"
    if wqi <= 100:
        return "Poor"
    return "Very Poor"


def load_dataset(data_path: Path | str) -> tuple[pd.DataFrame, np.ndarray, LabelEncoder]:
    """Load the WQI dataset without performing global imputation or target leakage."""
    data = pd.read_csv(data_path)
    data = data.dropna(subset=["WQI"]).copy()
    data["WQI_Class"] = data["WQI"].apply(classify_wqi)

    X = data.drop(["WQI", "WQI_Class"], axis=1)
    y_raw = data["WQI_Class"]

    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    return X, y, le


def get_model(name: str, params: dict[str, Any] | None = None, random_state: int = RANDOM_STATE) -> Any:
    """Instantiate a classifier by name with optional hyperparameters."""
    params = params or {}
    if name == "Random Forest":
        return RandomForestClassifier(**params, class_weight="balanced", random_state=random_state)
    if name == "Gradient Boosting":
        return GradientBoostingClassifier(**params, random_state=random_state)
    if name == "AdaBoost":
        return AdaBoostClassifier(**params, random_state=random_state)
    if name == "XGBoost":
        return XGBClassifier(**params, eval_metric="mlogloss", random_state=random_state, n_jobs=-1)
    raise ValueError(f"Unknown model name: {name}")


def build_pipeline(
    name: str,
    params: dict[str, Any] | None = None,
    use_smote: bool = True,
    random_state: int = RANDOM_STATE,
) -> Pipeline:
    """Build a leakage-free pipeline: Imputer -> Feature Selection -> Scaler -> (SMOTE) -> Model."""
    steps: list[tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="mean")),
        (
            "selector",
            SelectFromModel(
                RandomForestClassifier(n_estimators=200, random_state=random_state),
                threshold="median",
            ),
        ),
        ("scaler", StandardScaler()),
    ]
    if use_smote:
        steps.append(("smote", SMOTE(random_state=random_state)))
    steps.append(("model", get_model(name, params=params, random_state=random_state)))
    return Pipeline(steps)


def get_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> list[float]:
    """Compute weighted classification metrics [accuracy, precision, recall, f1]."""
    return [
        float(accuracy_score(y_true, y_pred)),
        float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    ]


def print_table(title: str, results: dict[str, list[float]]) -> None:
    """Pretty-print a model comparison table."""
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)
    print(f"{'Model':<20}{'Accuracy':<12}{'Precision':<12}{'Recall':<12}{'F1 Score':<12}")
    for name, vals in results.items():
        print(f"{name:<20}{vals[0]:<12.4f}{vals[1]:<12.4f}{vals[2]:<12.4f}{vals[3]:<12.4f}")


def evaluate_cv(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    splitter: KFold | StratifiedKFold,
    models: list[str] = MODEL_NAMES,
    random_state: int = RANDOM_STATE,
) -> dict[str, list[float]]:
    """Evaluate models with full preprocessing + SMOTE inside each CV fold."""
    results: dict[str, list[float]] = {}
    for name in models:
        fold_scores = []
        for tr_idx, val_idx in splitter.split(X_train, y_train):
            pipe = build_pipeline(name, use_smote=True, random_state=random_state)
            pipe.fit(X_train.iloc[tr_idx], y_train[tr_idx])
            preds = pipe.predict(X_train.iloc[val_idx])
            fold_scores.append(get_metrics(y_train[val_idx], preds))
        results[name] = np.mean(fold_scores, axis=0).tolist()
    return results


def get_param_grid() -> dict[str, dict[str, list[Any]]]:
    """Return hyperparameter search spaces for all base models."""
    return {
        "Random Forest": {
            "n_estimators": [150, 250],
            "max_depth": [None, 10],
            "min_samples_split": [2, 5],
        },
        "Gradient Boosting": {
            "n_estimators": [100, 150],
            "learning_rate": [0.05, 0.1],
            "max_depth": [3, 4],
        },
        "AdaBoost": {
            "n_estimators": [80, 120],
            "learning_rate": [0.5, 0.7, 1.0],
        },
        "XGBoost": {
            "n_estimators": [200, 250],
            "max_depth": [3, 4],
            "learning_rate": [0.05, 0.1],
            "subsample": [0.8],
            "colsample_bytree": [0.8],
            "reg_lambda": [1],
            "reg_alpha": [0.5],
        },
    }


def tune_models(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    skf: StratifiedKFold,
    param_grid: dict[str, dict[str, list[Any]]] | None = None,
    random_state: int = RANDOM_STATE,
) -> tuple[dict[str, dict[str, Any]], dict[str, float]]:
    """Tune all models via Stratified K-Fold CV with full leakage-free pipelines."""
    param_grid = param_grid or get_param_grid()
    best_params_map: dict[str, dict[str, Any]] = {}
    best_cv_f1: dict[str, float] = {}

    for name, grid in param_grid.items():
        best_score = -1.0
        best_params: dict[str, Any] = {}
        keys = list(grid.keys())

        for combo in product(*grid.values()):
            params = dict(zip(keys, combo))
            fold_f1s = []
            for tr_idx, val_idx in skf.split(X_train, y_train):
                pipe = build_pipeline(name, params=params, use_smote=True, random_state=random_state)
                pipe.fit(X_train.iloc[tr_idx], y_train[tr_idx])
                preds = pipe.predict(X_train.iloc[val_idx])
                fold_f1s.append(f1_score(y_train[val_idx], preds, average="weighted", zero_division=0))

            mean_f1 = float(np.mean(fold_f1s))
            if mean_f1 > best_score:
                best_score = mean_f1
                best_params = params

        best_params_map[name] = best_params
        best_cv_f1[name] = best_score

    return best_params_map, best_cv_f1


def compute_awe_weights(cv_f1_scores: dict[str, float]) -> dict[str, float]:
    """Compute squared-F1 normalized Accuracy-Weighted Ensemble (AWE) weights from CV scores."""
    squared = {name: score**2 for name, score in cv_f1_scores.items()}
    total = sum(squared.values())
    if total <= 0:
        n = len(cv_f1_scores)
        return {name: 1.0 / n for name in cv_f1_scores}
    return {name: val / total for name, val in squared.items()}


def save_plots(
    output_dir: Path,
    y_test: np.ndarray,
    y_pred: np.ndarray,
    final_proba: np.ndarray,
    X_train_raw: pd.DataFrame,
    y_train: np.ndarray,
    le: LabelEncoder,
    show: bool = False,
) -> None:
    """Generate and save Confusion Matrix, Feature Importance, and ROC Curve plots."""
    if not show:
        matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=le.classes_,
        yticklabels=le.classes_,
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("AWE-WQI Confusion Matrix")
    plt.tight_layout()
    plt.savefig(output_dir / "confusion_matrix.png", dpi=150)
    if show:
        plt.show()
    plt.close()

    # 2. Feature Importance (fit strictly on training data)
    train_imputer = SimpleImputer(strategy="mean")
    X_train_imp = train_imputer.fit_transform(X_train_raw)
    rf_full = RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE)
    rf_full.fit(X_train_imp, y_train)

    importances = rf_full.feature_importances_
    indices = np.argsort(importances)[::-1]

    plt.figure(figsize=(10, 6))
    plt.bar(range(len(importances)), importances[indices])
    plt.xticks(range(len(importances)), X_train_raw.columns[indices], rotation=90)
    plt.xlabel("Features")
    plt.ylabel("Importance")
    plt.title("Feature Importance (Training Split)")
    plt.tight_layout()
    plt.savefig(output_dir / "feature_importance.png", dpi=150)
    if show:
        plt.show()
    plt.close()

    # 3. ROC Curve
    n_classes = len(le.classes_)
    y_bin = label_binarize(y_test, classes=np.arange(n_classes))

    plt.figure(figsize=(7, 5))
    for i in range(n_classes):
        fpr, tpr, _ = roc_curve(y_bin[:, i], final_proba[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"{le.classes_[i]} (AUC = {roc_auc:.3f})")

    plt.plot([0, 1], [0, 1], "--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("AWE-WQI Multi-Class ROC Curve")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(output_dir / "roc_curve.png", dpi=150)
    if show:
        plt.show()
    plt.close()


def run_pipeline(
    data_path: Path | str = DEFAULT_DATA_PATH,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    show_plots: bool = False,
) -> dict[str, Any]:
    """Run the complete leakage-free WQI training, validation, tuning, and AWE evaluation."""
    output_dir = Path(output_dir)
    X, y, le = load_dataset(data_path)

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    # 1. Base models (no SMOTE, leakage-free pipeline)
    base_results: dict[str, list[float]] = {}
    for name in MODEL_NAMES:
        pipe = build_pipeline(name, use_smote=False, random_state=RANDOM_STATE)
        pipe.fit(X_train_raw, y_train)
        preds = pipe.predict(X_test_raw)
        base_results[name] = get_metrics(y_test, preds)
    print_table("BASE MODEL COMPARISON", base_results)

    # 2. Normal K-Fold (leakage-free)
    kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    kf_results = evaluate_cv(X_train_raw, y_train, kf, MODEL_NAMES)
    print_table("NORMAL K-FOLD (LEAKAGE-FREE)", kf_results)

    # 3. Stratified K-Fold (leakage-free)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    skf_results = evaluate_cv(X_train_raw, y_train, skf, MODEL_NAMES)
    print_table("STRATIFIED K-FOLD (LEAKAGE-FREE)", skf_results)

    # 4. Hyperparameter tuning (all 4 models, leakage-free CV)
    print("\nBEST PARAMETERS (STRATIFIED K-FOLD CV)")
    print("=" * 70)
    best_params_map, best_cv_f1 = tune_models(X_train_raw, y_train, skf)
    for name in MODEL_NAMES:
        print(f"{name:<20}: {best_params_map[name]} (CV F1 = {best_cv_f1[name]:.4f})")

    # 5. Fit final tuned pipelines on full training split (with SMOTE inside pipeline)
    tuned_pipelines: dict[str, Pipeline] = {}
    tuned_results: dict[str, list[float]] = {}
    for name in MODEL_NAMES:
        pipe = build_pipeline(name, params=best_params_map[name], use_smote=True, random_state=RANDOM_STATE)
        pipe.fit(X_train_raw, y_train)
        tuned_pipelines[name] = pipe
        preds = pipe.predict(X_test_raw)
        tuned_results[name] = get_metrics(y_test, preds)
    print_table("TUNED MODEL COMPARISON", tuned_results)

    # 6. AWE-WQI Ensemble (weights derived strictly from CV F1 scores, NOT y_test)
    weights = compute_awe_weights(best_cv_f1)
    final_proba = sum(
        tuned_pipelines[name].predict_proba(X_test_raw) * weights[name]
        for name in MODEL_NAMES
    )
    y_pred = np.argmax(final_proba, axis=1)
    awe_metrics = get_metrics(y_test, y_pred)

    print("\nAWE-WQI ENSEMBLE WEIGHTS (CV-DERIVED)")
    print("=" * 70)
    for name in MODEL_NAMES:
        print(f"{name:<20}: {weights[name]:.4f}")

    print("\nAWE-WQI ENSEMBLE RESULTS")
    print("=" * 70)
    print(f"Accuracy : {awe_metrics[0]:.4f}")
    print(f"Precision: {awe_metrics[1]:.4f}")
    print(f"Recall   : {awe_metrics[2]:.4f}")
    print(f"F1 Score : {awe_metrics[3]:.4f}")

    print("\nClassification Report:\n")
    print(
        classification_report(
            le.inverse_transform(y_test),
            le.inverse_transform(y_pred),
            zero_division=0,
        )
    )

    save_plots(
        output_dir=output_dir,
        y_test=y_test,
        y_pred=y_pred,
        final_proba=final_proba,
        X_train_raw=X_train_raw,
        y_train=y_train,
        le=le,
        show=show_plots,
    )

    summary = {
        "base_results": base_results,
        "kfold_results": kf_results,
        "stratified_kfold_results": skf_results,
        "best_params": best_params_map,
        "cv_f1_scores": best_cv_f1,
        "awe_weights": weights,
        "tuned_results": tuned_results,
        "awe_results": {
            "accuracy": awe_metrics[0],
            "precision": awe_metrics[1],
            "recall": awe_metrics[2],
            "f1_weighted": awe_metrics[3],
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run leakage-free AWE-WQI Water Quality Classifier.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH, help="Path to Results_MADE.csv")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Directory for plots and metrics")
    parser.add_argument("--show", action="store_true", help="Display matplotlib plots interactively")
    args = parser.parse_args()

    if not args.show:
        os.environ.setdefault("MPLBACKEND", "Agg")

    run_pipeline(data_path=args.data, output_dir=args.output_dir, show_plots=args.show)


if __name__ == "__main__":
    main()
