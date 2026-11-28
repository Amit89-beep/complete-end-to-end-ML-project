"""
ONLINE SHOPPERS PURCHASING INTENTION — REVISED END-TO-END ML PROJECT

Dataset: UCI Online Shoppers Purchasing Intention (ID 468)
Target: Revenue (0 = no purchase, 1 = purchase)

Install:
    pip install ucimlrepo pandas numpy matplotlib scikit-learn joblib

Run:
    python online_shoppers_complete_project.py

Notes:
- This is an educational portfolio project, not a production-ready service.
- The UCI dataset is session-level. "Real-time" features must be verified as
  available at the intended prediction timestamp before deployment.
- Calibration is included using cross-validated sigmoid calibration.
- Threshold selection uses cross-fitted calibrated probabilities. Hyperparameter
  selection is performed on the development set; the held-out test set remains
  the final independent performance estimate.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ucimlrepo import fetch_ucirepo

from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_predict,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ============================================================
# CONFIGURATION
# ============================================================

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_SPLITS = 5

# "post_session": uses the full feature set in the dataset.
# "real_time": excludes session-end / potentially post-session aggregates.
#
# IMPORTANT: The real_time exclusion list is a conservative starting point,
# not proof that every remaining feature is available at a particular moment.
PREDICTION_MODE = "post_session"  # Change to "real_time" for the restricted experiment.

ARTIFACT_PATH = Path("online_shoppers_model.joblib")
OUTPUT_DIR = Path("project_outputs")
OUTPUT_DIR.mkdir(exist_ok=True)


# ============================================================
# FEATURE DEFINITIONS
# ============================================================

NUMERIC_FEATURES = [
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "PageValues",
    "SpecialDay",
]

# These columns are integer-coded identifiers, not measurements.
# They must be encoded as categorical variables.
CATEGORICAL_FEATURES = [
    "Month",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
    "VisitorType",
]

BINARY_FEATURES = ["Weekend"]

# Features that should not be used for a conservative real-time experiment
# without confirming their timestamp semantics and availability.
REAL_TIME_EXCLUDED_FEATURES = [
    "PageValues",
    "ExitRates",
    "BounceRates",
]


# ============================================================
# GENERAL HELPERS
# ============================================================

def section(title: str) -> None:
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def make_one_hot_encoder() -> OneHotEncoder:
    """Handle sklearn versions before/after the sparse_output rename."""
    try:
        return OneHotEncoder(
            drop="first",
            handle_unknown="ignore",
            sparse_output=True,
        )
    except TypeError:
        return OneHotEncoder(
            drop="first",
            handle_unknown="ignore",
            sparse=True,
        )


def get_feature_groups(
    feature_names: list[str],
    prediction_mode: str,
) -> tuple[list[str], list[str], list[str]]:
    if prediction_mode not in {"post_session", "real_time"}:
        raise ValueError(
            "PREDICTION_MODE must be 'post_session' or 'real_time'."
        )

    numeric = [
        col for col in NUMERIC_FEATURES
        if col in feature_names
    ]
    categorical = [
        col for col in CATEGORICAL_FEATURES
        if col in feature_names
    ]
    binary = [
        col for col in BINARY_FEATURES
        if col in feature_names
    ]

    if prediction_mode == "real_time":
        numeric = [
            col for col in numeric
            if col not in REAL_TIME_EXCLUDED_FEATURES
        ]

    selected = numeric + categorical + binary
    missing = [col for col in selected if col not in feature_names]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    return numeric, categorical, binary


def create_preprocessor(
    numeric_features: list[str],
    categorical_features: list[str],
    binary_features: list[str],
) -> ColumnTransformer:
    """Create a fresh preprocessing pipeline for each estimator."""
    transformers: list[tuple[str, Any, list[str]]] = []

    if numeric_features:
        transformers.append(
            ("numeric", StandardScaler(), numeric_features)
        )

    if categorical_features:
        transformers.append(
            ("categorical", make_one_hot_encoder(), categorical_features)
        )

    if binary_features:
        transformers.append(
            ("binary", "passthrough", binary_features)
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )


def make_pipeline(
    classifier: Any,
    numeric_features: list[str],
    categorical_features: list[str],
    binary_features: list[str],
) -> Pipeline:
    return Pipeline(
        steps=[
            (
                "preprocessor",
                create_preprocessor(
                    numeric_features,
                    categorical_features,
                    binary_features,
                ),
            ),
            ("classifier", classifier),
        ]
    )


def evaluate_probabilities(
    y_true: pd.Series | np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    predictions = (probabilities >= threshold).astype(int)

    return {
        "Average Precision": average_precision_score(
            y_true, probabilities
        ),
        "ROC-AUC": roc_auc_score(y_true, probabilities),
        "Brier Score": brier_score_loss(y_true, probabilities),
        "Accuracy": accuracy_score(y_true, predictions),
        "Precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "F1": f1_score(
            y_true, predictions, zero_division=0
        ),
    }


def choose_f1_threshold(
    y_true: pd.Series | np.ndarray,
    probabilities: np.ndarray,
) -> tuple[float, pd.DataFrame]:
    """
    Choose the threshold maximizing F1 from out-of-fold probabilities.

    This is a data-driven operating-point choice, not a universal business
    optimum. If false-positive and false-negative costs differ, choose a
    threshold using those costs instead.
    """
    precision, recall, thresholds = precision_recall_curve(
        y_true, probabilities
    )

    if len(thresholds) == 0:
        raise ValueError("Could not calculate any decision thresholds.")

    f1_values = (
        2 * precision[:-1] * recall[:-1]
        / (precision[:-1] + recall[:-1] + 1e-12)
    )

    best_index = int(np.nanargmax(f1_values))
    threshold = float(thresholds[best_index])

    table = pd.DataFrame(
        {
            "threshold": thresholds,
            "precision": precision[:-1],
            "recall": recall[:-1],
            "f1": f1_values,
        }
    )

    return threshold, table


# ============================================================
# PREDICTION ARTIFACT — NO MODULE-LEVEL MODEL GLOBALS
# ============================================================

@dataclass
class PurchasePredictor:
    """
    Holds the fitted estimator, decision threshold and input schema together.

    Usage:
        predictor = joblib.load("online_shoppers_model.joblib")
        predictions = predictor.predict(new_dataframe)
    """
    estimator: Any
    threshold: float
    feature_names: list[str]
    model_name: str
    prediction_mode: str

    def predict(self, new_data: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(new_data, pd.DataFrame):
            raise TypeError("new_data must be a pandas DataFrame.")

        missing = [
            col for col in self.feature_names
            if col not in new_data.columns
        ]
        if missing:
            raise ValueError(f"Missing required features: {missing}")

        # Ignore extra columns, but explicitly select and order training inputs.
        ordered_data = new_data.loc[:, self.feature_names].copy()

        probabilities = self.estimator.predict_proba(
            ordered_data
        )[:, 1]

        predictions = (probabilities >= self.threshold).astype(int)

        return pd.DataFrame(
            {
                "purchase_probability": probabilities,
                "predicted_revenue": predictions,
                "prediction_label": np.where(
                    predictions == 1,
                    "Purchaser",
                    "Non-Purchaser",
                ),
            },
            index=new_data.index,
        )


# ============================================================
# 1. LOAD DATA
# ============================================================

section("1. LOAD DATA")

dataset = fetch_ucirepo(id=468)
X_all = dataset.data.features.copy()
y = dataset.data.targets.squeeze().astype(int).rename("Revenue")

print("Feature shape:", X_all.shape)
print("Target shape:", y.shape)
print("\nFirst five rows:")
print(X_all.head())
print("\nData types:")
print(X_all.dtypes)
print("\nMissing values:")
print(X_all.isna().sum())
print("\nTarget counts:")
print(y.value_counts().sort_index())
print("\nTarget proportions:")
print((y.value_counts(normalize=True).sort_index() * 100).round(2))


# ============================================================
# 2. FEATURE SET / PREDICTION TIMING
# ============================================================

section("2. FEATURE SET AND PREDICTION TIMING")

numeric_features, categorical_features, binary_features = (
    get_feature_groups(list(X_all.columns), PREDICTION_MODE)
)

selected_features = (
    numeric_features + categorical_features + binary_features
)
X = X_all.loc[:, selected_features].copy()

print("Prediction mode:", PREDICTION_MODE)
print("Numeric features:", numeric_features)
print("Categorical features:", categorical_features)
print("Binary features:", binary_features)
print("Selected feature count:", len(selected_features))

if PREDICTION_MODE == "post_session":
    print(
        "\nWARNING: post_session mode assumes session-level aggregates "
        "are available after the session. This is not a live mid-session "
        "prediction setup."
    )
else:
    print(
        "\nWARNING: real_time mode excludes PageValues, ExitRates and "
        "BounceRates, but every remaining feature still needs timestamp "
        "and availability validation for the intended deployment moment."
    )


# ============================================================
# 3. EDA
# ============================================================

section("3. EXPLORATORY DATA ANALYSIS")

print("\nNumerical summary:")
print(X[numeric_features].describe().T)

print("\nCategorical cardinality:")
for col in categorical_features:
    print(f"{col}: {X[col].nunique()} unique values")

ax = y.value_counts().sort_index().plot(kind="bar")
ax.set_title("Purchasers vs Non-Purchasers")
ax.set_xlabel("Revenue (0 = No purchase, 1 = Purchase)")
ax.set_ylabel("Number of sessions")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "target_distribution.png", dpi=150)
plt.show()

# Correlation only for genuine numeric measurements/counts/durations.
# Integer-coded nominal IDs are deliberately excluded.
numeric_corr = X[numeric_features].corr(method="spearman")

print("\nSpearman correlations among numeric features:")
print(numeric_corr.round(2))

plt.figure(figsize=(11, 8))
plt.imshow(numeric_corr, aspect="auto", vmin=-1, vmax=1)
plt.colorbar(label="Spearman correlation")
plt.xticks(
    range(len(numeric_corr.columns)),
    numeric_corr.columns,
    rotation=90,
)
plt.yticks(
    range(len(numeric_corr.columns)),
    numeric_corr.columns,
)
plt.title("Numeric Feature Correlation (Spearman)")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "numeric_correlation.png", dpi=150)
plt.show()

# Target relationship for categorical features: purchase rate by category.
for col in categorical_features:
    category_summary = (
        pd.DataFrame({col: X[col], "Revenue": y})
        .groupby(col, observed=False)["Revenue"]
        .agg(["mean", "count"])
        .sort_values("mean", ascending=False)
    )
    print(f"\nPurchase rate by {col}:")
    print(category_summary)


# ============================================================
# 4. DEVELOPMENT / TEST SPLIT
# ============================================================

section("4. DEVELOPMENT / TEST SPLIT")

X_dev, X_test, y_dev, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    stratify=y,
    random_state=RANDOM_STATE,
)

print("Development:", X_dev.shape)
print("Final test:", X_test.shape)
print("Development positive rate:", round(float(y_dev.mean()), 4))
print("Test positive rate:", round(float(y_test.mean()), 4))

# The test set is not used for model selection, calibration, threshold
# selection, feature importance, or any other tuning decision.


# ============================================================
# 5. CROSS-VALIDATION AND MODEL SEARCH
# ============================================================

section("5. FAIR CROSS-VALIDATED MODEL SEARCH")

cv = StratifiedKFold(
    n_splits=CV_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE,
)

# All models are evaluated with the same CV folds and primary scoring metric.
# Search grids are intentionally compact, not exhaustive.
# Random Forest uses n_jobs=1 internally to avoid nested parallel oversubscription.

model_specs: dict[str, tuple[Pipeline, dict[str, list[Any]]]] = {}

# Logistic Regression
lr_pipeline = make_pipeline(
    LogisticRegression(
        max_iter=3000,
        random_state=RANDOM_STATE,
        solver="liblinear",
    ),
    numeric_features,
    categorical_features,
    binary_features,
)

lr_grid = {
    "classifier__C": [0.1, 1.0, 10.0],
    "classifier__class_weight": [None, "balanced"],
}

model_specs["Logistic Regression"] = (lr_pipeline, lr_grid)

# Random Forest
rf_pipeline = make_pipeline(
    RandomForestClassifier(
        random_state=RANDOM_STATE,
        n_jobs=1,
    ),
    numeric_features,
    categorical_features,
    binary_features,
)

rf_grid = {
    "classifier__n_estimators": [200, 400],
    "classifier__max_depth": [None, 15],
    "classifier__min_samples_leaf": [1, 3],
    "classifier__class_weight": [None, "balanced"],
}

model_specs["Random Forest"] = (rf_pipeline, rf_grid)

# Gradient Boosting
gb_pipeline = make_pipeline(
    GradientBoostingClassifier(
        random_state=RANDOM_STATE,
    ),
    numeric_features,
    categorical_features,
    binary_features,
)

gb_grid = {
    "classifier__n_estimators": [100, 200],
    "classifier__learning_rate": [0.03, 0.1],
    "classifier__max_depth": [2, 3],
    "classifier__min_samples_leaf": [2, 5],
}

model_specs["Gradient Boosting"] = (gb_pipeline, gb_grid)

searches: dict[str, GridSearchCV] = {}
search_rows: list[dict[str, Any]] = []

for model_name, (pipeline, param_grid) in model_specs.items():
    print(f"\nTuning {model_name}...")

    search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring="average_precision",
        cv=cv,
        n_jobs=-1,
        refit=True,
        verbose=1,
        return_train_score=True,
    )

    search.fit(X_dev, y_dev)
    searches[model_name] = search

    search_rows.append(
        {
            "Model": model_name,
            "Best CV Average Precision": search.best_score_,
            "Best Parameters": search.best_params_,
        }
    )

    print("Best CV AP:", round(search.best_score_, 5))
    print("Best parameters:", search.best_params_)

search_summary = pd.DataFrame(search_rows).sort_values(
    "Best CV Average Precision",
    ascending=False,
).reset_index(drop=True)

print("\nCross-validated model search summary:")
print(search_summary.to_string(index=False))

best_model_name = str(search_summary.loc[0, "Model"])
best_base_estimator = searches[best_model_name].best_estimator_

print("\nSelected model family:", best_model_name)
print(
    "Selection criterion: highest cross-validated Average Precision "
    "on development data."
)


# ============================================================
# 6. DUMMY BASELINE
# ============================================================

section("6. DUMMY BASELINE")

dummy_pipeline = make_pipeline(
    DummyClassifier(strategy="prior"),
    numeric_features,
    categorical_features,
    binary_features,
)

dummy_cv_scores = []
for train_idx, valid_idx in cv.split(X_dev, y_dev):
    fold_model = clone(dummy_pipeline)
    fold_model.fit(X_dev.iloc[train_idx], y_dev.iloc[train_idx])
    fold_probabilities = fold_model.predict_proba(
        X_dev.iloc[valid_idx]
    )[:, 1]
    dummy_cv_scores.append(
        average_precision_score(
            y_dev.iloc[valid_idx],
            fold_probabilities,
        )
    )

print(
    "Dummy baseline CV Average Precision:",
    round(float(np.mean(dummy_cv_scores)), 5),
)
print(
    "Positive-class prevalence (no-skill AP reference):",
    round(float(y_dev.mean()), 5),
)


# ============================================================
# 7. OUT-OF-FOLD CALIBRATED PROBABILITIES AND THRESHOLD
# ============================================================

section("7. OOF PROBABILITIES, CALIBRATION AND THRESHOLD")

# Cross-fitted calibration:
# For each outer fold, CalibratedClassifierCV trains fold-specific base
# estimators and sigmoid calibrators using only that outer training fold.
# cross_val_predict then predicts the held-out outer fold.
#
# This reduces the problem of selecting a threshold from predictions made
# on data used to fit the corresponding estimator/calibrator.
#
# Note: the best hyperparameters were selected using CV on all X_dev.
# Therefore these OOF scores are conditional on that selected configuration;
# they are not a fully nested estimate of the entire model-selection process.
# The final untouched test set remains the independent performance estimate.

calibration_cv = StratifiedKFold(
    n_splits=CV_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE + 1,
)

threshold_cv = StratifiedKFold(
    n_splits=CV_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE + 2,
)

oof_calibrated_estimator = CalibratedClassifierCV(
    estimator=clone(best_base_estimator),
    method="sigmoid",
    cv=calibration_cv,
)

oof_probabilities = cross_val_predict(
    estimator=oof_calibrated_estimator,
    X=X_dev,
    y=y_dev,
    cv=threshold_cv,
    method="predict_proba",
    n_jobs=-1,
)[:, 1]

oof_brier = brier_score_loss(y_dev, oof_probabilities)
oof_ap = average_precision_score(y_dev, oof_probabilities)

best_threshold, threshold_table = choose_f1_threshold(
    y_dev,
    oof_probabilities,
)

oof_metrics_at_threshold = evaluate_probabilities(
    y_dev,
    oof_probabilities,
    best_threshold,
)

print("OOF Average Precision:", round(oof_ap, 5))
print("OOF Brier score:", round(oof_brier, 5))
print("Selected threshold:", round(best_threshold, 5))
print("\nOOF metrics at selected threshold:")
for metric, value in oof_metrics_at_threshold.items():
    print(f"{metric}: {value:.5f}")

threshold_table.to_csv(
    OUTPUT_DIR / "oof_threshold_analysis.csv",
    index=False,
)

plt.figure(figsize=(9, 5))
plt.plot(
    threshold_table["threshold"],
    threshold_table["precision"],
    label="Precision",
)
plt.plot(
    threshold_table["threshold"],
    threshold_table["recall"],
    label="Recall",
)
plt.plot(
    threshold_table["threshold"],
    threshold_table["f1"],
    label="F1",
)
plt.axvline(
    best_threshold,
    linestyle="--",
    label=f"Selected threshold = {best_threshold:.3f}",
)
plt.xlabel("Decision threshold")
plt.ylabel("Score")
plt.title("Threshold Selection from Out-of-Fold Predictions")
plt.legend()
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "oof_threshold_curves.png", dpi=150)
plt.show()


# ============================================================
# 8. REFIT FINAL CALIBRATED MODEL ON ALL DEVELOPMENT DATA
# ============================================================

section("8. REFIT FINAL MODEL ON ALL DEVELOPMENT DATA")

# This final calibrated estimator is trained using all 80% development data.
# The held-out test set remains untouched.
final_estimator = CalibratedClassifierCV(
    estimator=clone(best_base_estimator),
    method="sigmoid",
    cv=calibration_cv,
)

final_estimator.fit(X_dev, y_dev)

print("Final estimator fitted on all development rows:", len(X_dev))


# ============================================================
# 9. FINAL TEST EVALUATION — USE TEST SET ONCE
# ============================================================

section("9. FINAL TEST EVALUATION")

test_probabilities = final_estimator.predict_proba(X_test)[:, 1]
test_predictions = (test_probabilities >= best_threshold).astype(int)

test_metrics = evaluate_probabilities(
    y_test,
    test_probabilities,
    best_threshold,
)

print("\nFinal test metrics:")
for metric, value in test_metrics.items():
    print(f"{metric}: {value:.5f}")

test_cm = confusion_matrix(y_test, test_predictions)
print("\nConfusion matrix:")
print(test_cm)

print("\nClassification report:")
print(
    classification_report(
        y_test,
        test_predictions,
        target_names=["Non-Purchaser", "Purchaser"],
        zero_division=0,
    )
)

print(
    "\nTest-set positive prevalence:",
    round(float(y_test.mean()), 5),
)
print(
    "Interpretation: test metrics estimate generalisation for the "
    f"'{PREDICTION_MODE}' feature set and this random split."
)

# Confusion matrix plot
plt.figure(figsize=(6, 5))
plt.imshow(test_cm)
plt.title("Final Test Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.xticks([0, 1], ["Non-Purchaser", "Purchaser"])
plt.yticks([0, 1], ["Non-Purchaser", "Purchaser"])

for row in range(2):
    for col in range(2):
        plt.text(
            col,
            row,
            str(test_cm[row, col]),
            ha="center",
            va="center",
        )

plt.colorbar()
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "test_confusion_matrix.png", dpi=150)
plt.show()

# Precision-recall curve
test_precision, test_recall, _ = precision_recall_curve(
    y_test,
    test_probabilities,
)

plt.figure(figsize=(7, 5))
plt.plot(test_recall, test_precision)
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Final Test Precision-Recall Curve")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "test_precision_recall_curve.png", dpi=150)
plt.show()

# ROC curve
test_fpr, test_tpr, _ = roc_curve(y_test, test_probabilities)

plt.figure(figsize=(7, 5))
plt.plot(test_fpr, test_tpr, label="Selected calibrated model")
plt.plot([0, 1], [0, 1], linestyle="--", label="Random baseline")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Final Test ROC Curve")
plt.legend()
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "test_roc_curve.png", dpi=150)
plt.show()

# Calibration curve on test data: diagnostic only, no further model changes.
fraction_positive, mean_predicted = calibration_curve(
    y_test,
    test_probabilities,
    n_bins=10,
    strategy="quantile",
)

plt.figure(figsize=(7, 6))
plt.plot(
    mean_predicted,
    fraction_positive,
    marker="o",
    label="Final model",
)
plt.plot([0, 1], [0, 1], linestyle="--", label="Perfect calibration")
plt.xlabel("Mean predicted probability")
plt.ylabel("Observed positive fraction")
plt.title("Final Test Calibration Curve")
plt.legend()
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "test_calibration_curve.png", dpi=150)
plt.show()


# ============================================================
# 10. PERMUTATION FEATURE IMPORTANCE
# ============================================================

section("10. PERMUTATION FEATURE IMPORTANCE")

# Test data is reserved for final evaluation. Do NOT use it for feature
# importance because that would turn the test set into another tuning set.
# Calculate importance on development data using the final estimator.
# This is descriptive model reliance, not causal effect.
permutation_result = permutation_importance(
    estimator=final_estimator,
    X=X_dev,
    y=y_dev,
    scoring="average_precision",
    n_repeats=10,
    random_state=RANDOM_STATE,
    n_jobs=-1,
)

importance_df = pd.DataFrame(
    {
        "feature": X_dev.columns,
        "importance_mean": permutation_result.importances_mean,
        "importance_std": permutation_result.importances_std,
    }
).sort_values(
    "importance_mean",
    ascending=False,
).reset_index(drop=True)

print(importance_df.to_string(index=False))
importance_df.to_csv(
    OUTPUT_DIR / "permutation_feature_importance.csv",
    index=False,
)

plt.figure(figsize=(9, 7))
plt.barh(
    importance_df["feature"],
    importance_df["importance_mean"],
    xerr=importance_df["importance_std"],
)
plt.gca().invert_yaxis()
plt.xlabel("Decrease in Average Precision")
plt.title("Permutation Feature Importance on Development Data")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "permutation_feature_importance.png", dpi=150)
plt.show()

print(
    "\nReminder: permutation importance measures how much this fitted model "
    "relies on a feature under this evaluation setup. It does not establish "
    "causation, and correlated features can mask one another."
)


# ============================================================
# 11. VALIDATION-LIKE ERROR INSPECTION ON OOF PREDICTIONS
# ============================================================

section("11. OOF ERROR ANALYSIS")

# OOF predictions allow inspection without reusing the final test set.
oof_predictions = (oof_probabilities >= best_threshold).astype(int)

oof_error_df = X_dev.copy()
oof_error_df["actual"] = y_dev
oof_error_df["predicted"] = oof_predictions
oof_error_df["purchase_probability"] = oof_probabilities

oof_error_df["error_type"] = np.select(
    [
        (oof_error_df["actual"] == 1)
        & (oof_error_df["predicted"] == 0),
        (oof_error_df["actual"] == 0)
        & (oof_error_df["predicted"] == 1),
    ],
    ["False Negative", "False Positive"],
    default="Correct",
)

print("OOF error counts:")
print(oof_error_df["error_type"].value_counts())

print("\nFalse positives (first 10):")
print(
    oof_error_df[
        oof_error_df["error_type"] == "False Positive"
    ].head(10)
)

print("\nFalse negatives (first 10):")
print(
    oof_error_df[
        oof_error_df["error_type"] == "False Negative"
    ].head(10)
)

oof_error_df.to_csv(
    OUTPUT_DIR / "oof_error_analysis.csv",
    index=False,
)


# ============================================================
# 12. SAVE FINAL MODEL ARTIFACT
# ============================================================

section("12. SAVE FINAL MODEL ARTIFACT")

predictor = PurchasePredictor(
    estimator=final_estimator,
    threshold=best_threshold,
    feature_names=list(X.columns),
    model_name=best_model_name,
    prediction_mode=PREDICTION_MODE,
)

artifact_metadata = {
    "model_name": best_model_name,
    "threshold": best_threshold,
    "prediction_mode": PREDICTION_MODE,
    "feature_names": list(X.columns),
    "test_metrics": test_metrics,
    "random_state": RANDOM_STATE,
    "dataset": "UCI Online Shoppers Purchasing Intention (ID 468)",
}

joblib.dump(
    {
        "predictor": predictor,
        "metadata": artifact_metadata,
    },
    ARTIFACT_PATH,
)

print("Saved:", ARTIFACT_PATH.resolve())


# ============================================================
# 13. LOAD AND TEST INFERENCE ARTIFACT
# ============================================================

section("13. LOAD AND TEST INFERENCE ARTIFACT")

loaded_bundle = joblib.load(ARTIFACT_PATH)
loaded_predictor: PurchasePredictor = loaded_bundle["predictor"]

sample = X_test.iloc[[0]]
sample_result = loaded_predictor.predict(sample)

print("Model:", loaded_predictor.model_name)
print("Mode:", loaded_predictor.prediction_mode)
print("Threshold:", loaded_predictor.threshold)
print("\nSample input prediction:")
print(sample_result)


# ============================================================
# 14. PROJECT SUMMARY
# ============================================================

section("14. PROJECT SUMMARY")

print("Prediction mode:", PREDICTION_MODE)
print("Selected model:", best_model_name)
print("Selected threshold:", round(best_threshold, 5))
print("Development rows used for final fit:", len(X_dev))
print("Final test rows:", len(X_test))
print("\nFinal test metrics:")
for metric, value in test_metrics.items():
    print(f"{metric}: {value:.5f}")

print("\nOutput files:")
print("-", ARTIFACT_PATH)
for path in sorted(OUTPUT_DIR.glob("*")):
    print("-", path)

