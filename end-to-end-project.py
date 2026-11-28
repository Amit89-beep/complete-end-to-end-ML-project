# ============================================================
# ONLINE SHOPPERS PURCHASING INTENTION
# Complete end-to-end supervised ML project
#
# Dataset: UCI Online Shoppers Purchasing Intention (id=468)
# Target: Revenue (0 = no purchase, 1 = purchase)
#
# Workflow:
# 1. Load data and perform basic EDA
# 2. Create fit / validation / test splits
# 3. Build preprocessing pipelines
# 4. Tune Logistic Regression with cross-validation
# 5. Compare Logistic Regression, Random Forest and
#    Gradient Boosting, including class-weight experiments
# 6. Calibrate the selected model
# 7. Select a decision threshold on validation data
# 8. Calculate permutation feature importance
# 9. Perform false-positive / false-negative analysis
# 10. Evaluate once on the held-out test set
# 11. Save and reload the model
# ============================================================


# =========================
# 0. INSTALL DEPENDENCIES
# =========================
# Run this in your terminal if needed:
# pip install ucimlrepo pandas numpy matplotlib scikit-learn joblib


# =========================
# 1. IMPORTS
# =========================

import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from ucimlrepo import fetch_ucirepo

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    GridSearchCV
)

from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier
)

from sklearn.calibration import CalibratedClassifierCV, calibration_curve

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    classification_report,
    precision_recall_curve,
    roc_curve
)

from sklearn.inspection import permutation_importance


RANDOM_STATE = 42


# =========================
# 2. LOAD DATA
# =========================

print("\n" + "=" * 60)
print("2. LOADING DATA")
print("=" * 60)

dataset = fetch_ucirepo(id=468)

X = dataset.data.features.copy()
y = dataset.data.targets.squeeze().astype(int)

print("Feature shape:", X.shape)
print("Target shape:", y.shape)
print("\nFirst five rows:")
print(X.head())

print("\nData types:")
print(X.dtypes)

print("\nMissing values:")
print(X.isnull().sum())

print("\nTarget counts:")
print(y.value_counts().sort_index())

print("\nTarget percentages:")
print((y.value_counts(normalize=True).sort_index() * 100).round(2))


# =========================
# 3. BASIC EDA
# =========================

print("\n" + "=" * 60)
print("3. EXPLORATORY DATA ANALYSIS")
print("=" * 60)

print("\nNumerical summary:")
print(X.describe())

print("\nTarget distribution:")
ax = y.value_counts().sort_index().plot(kind="bar")
ax.set_title("Purchasers vs Non-Purchasers")
ax.set_xlabel("Revenue (0 = No, 1 = Yes)")
ax.set_ylabel("Number of sessions")
plt.tight_layout()
plt.show()

numeric_corr = X.select_dtypes(include=np.number).corr()

print("\nNumerical feature correlations:")
print(numeric_corr.round(2))

plt.figure(figsize=(11, 8))
plt.imshow(numeric_corr, aspect="auto")
plt.colorbar(label="Correlation")
plt.xticks(
    range(len(numeric_corr.columns)),
    numeric_corr.columns,
    rotation=90
)
plt.yticks(
    range(len(numeric_corr.columns)),
    numeric_corr.columns
)
plt.title("Numerical Feature Correlation Matrix")
plt.tight_layout()
plt.show()


# =========================
# 4. TRAIN / VALIDATION / TEST SPLIT
# =========================
#
# 20% is held out as the final test set.
# Of the remaining 80%:
# - 80% is used for fitting / cross-validation
# - 20% is used for validation and threshold selection
#
# Approximate overall proportions:
# Fit = 64%, Validation = 16%, Test = 20%
#
# Do not use the test set to select models or thresholds.
# =========================

print("\n" + "=" * 60)
print("4. DATA SPLITTING")
print("=" * 60)

X_dev, X_test, y_dev, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    stratify=y,
    random_state=RANDOM_STATE
)

X_fit, X_val, y_fit, y_val = train_test_split(
    X_dev,
    y_dev,
    test_size=0.20,
    stratify=y_dev,
    random_state=RANDOM_STATE
)

print("Fit:", X_fit.shape, y_fit.shape)
print("Validation:", X_val.shape, y_val.shape)
print("Test:", X_test.shape, y_test.shape)

print("\nPositive class rates:")
print("Fit:", round(y_fit.mean(), 4))
print("Validation:", round(y_val.mean(), 4))
print("Test:", round(y_test.mean(), 4))


# =========================
# 5. PREPROCESSING
# =========================

print("\n" + "=" * 60)
print("5. PREPROCESSING")
print("=" * 60)

numerical_features = [
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "PageValues",
    "SpecialDay"
]

categorical_features = [
    "Month",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
    "VisitorType"
]

binary_features = ["Weekend"]

# Check that the expected columns exist.
expected_features = (
    numerical_features
    + categorical_features
    + binary_features
)

missing_columns = [
    col for col in expected_features if col not in X.columns
]

if missing_columns:
    raise ValueError(f"Missing expected columns: {missing_columns}")


def create_preprocessor():
    """Create a fresh preprocessing transformer for each model."""

    return ColumnTransformer(
        transformers=[
            (
                "num",
                StandardScaler(),
                numerical_features
            ),
            (
                "cat",
                OneHotEncoder(
                    drop="first",
                    handle_unknown="ignore"
                ),
                categorical_features
            ),
            (
                "binary",
                "passthrough",
                binary_features
            )
        ],
        remainder="drop"
    )


# =========================
# 6. CROSS-VALIDATION SETUP
# =========================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE
)


# =========================
# 7. LOGISTIC REGRESSION
# =========================

print("\n" + "=" * 60)
print("7. LOGISTIC REGRESSION + GRID SEARCH")
print("=" * 60)

logistic_pipeline = Pipeline(
    steps=[
        ("preprocessor", create_preprocessor()),
        (
            "classifier",
            LogisticRegression(
                max_iter=2000,
                random_state=RANDOM_STATE
            )
        )
    ]
)

logistic_param_grid = {
    "classifier__C": [0.01, 0.1, 1, 10, 100],
    "classifier__class_weight": [None, "balanced"]
}

logistic_search = GridSearchCV(
    estimator=logistic_pipeline,
    param_grid=logistic_param_grid,
    scoring="average_precision",
    cv=cv,
    n_jobs=-1,
    refit=True,
    verbose=1
)

logistic_search.fit(X_fit, y_fit)

best_logistic = logistic_search.best_estimator_

print("\nBest Logistic Regression parameters:")
print(logistic_search.best_params_)

print(
    "Best cross-validation Average Precision:",
    round(logistic_search.best_score_, 4)
)


# =========================
# 8. RANDOM FOREST
# =========================
#
# Compare unweighted and balanced class-weight versions.
# These are controlled experiments; all other parameters
# are kept the same.
# =========================

print("\n" + "=" * 60)
print("8. RANDOM FOREST CLASS-WEIGHT EXPERIMENT")
print("=" * 60)

forest_models = {}

for class_weight in [None, "balanced"]:

    model_name = f"Random Forest ({class_weight})"

    forest_pipeline = Pipeline(
        steps=[
            ("preprocessor", create_preprocessor()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=300,
                    max_depth=None,
                    min_samples_leaf=2,
                    class_weight=class_weight,
                    random_state=RANDOM_STATE,
                    n_jobs=-1
                )
            )
        ]
    )

    forest_pipeline.fit(X_fit, y_fit)

    forest_models[model_name] = forest_pipeline

    print(f"Fitted: {model_name}")


# =========================
# 9. GRADIENT BOOSTING
# =========================
#
# sklearn's GradientBoostingClassifier does not have
# a class_weight parameter. We use the standard version
# here as another model family for comparison.
# =========================

print("\n" + "=" * 60)
print("9. GRADIENT BOOSTING")
print("=" * 60)

boosting_pipeline = Pipeline(
    steps=[
        ("preprocessor", create_preprocessor()),
        (
            "classifier",
            GradientBoostingClassifier(
                n_estimators=150,
                learning_rate=0.05,
                max_depth=2,
                random_state=RANDOM_STATE
            )
        )
    ]
)

boosting_pipeline.fit(X_fit, y_fit)

print("Gradient Boosting fitted.")


# =========================
# 10. DUMMY BASELINE
# =========================
#
# A simple prior-probability baseline helps establish
# whether ML models are adding useful predictive value.
# =========================

dummy_pipeline = Pipeline(
    steps=[
        ("preprocessor", create_preprocessor()),
        (
            "classifier",
            DummyClassifier(strategy="prior")
        )
    ]
)

dummy_pipeline.fit(X_fit, y_fit)


# =========================
# 11. MODEL COMPARISON
# =========================

print("\n" + "=" * 60)
print("11. MODEL COMPARISON ON VALIDATION DATA")
print("=" * 60)

models = {
    "Dummy Baseline": dummy_pipeline,
    "Logistic Regression": best_logistic,
    **forest_models,
    "Gradient Boosting": boosting_pipeline
}

comparison_rows = []

for name, model in models.items():

    val_predictions = model.predict(X_val)
    val_probabilities = model.predict_proba(X_val)[:, 1]

    comparison_rows.append(
        {
            "Model": name,
            "Average Precision": average_precision_score(
                y_val, val_probabilities
            ),
            "ROC-AUC": roc_auc_score(
                y_val, val_probabilities
            ),
            "Precision": precision_score(
                y_val, val_predictions, zero_division=0
            ),
            "Recall": recall_score(
                y_val, val_predictions, zero_division=0
            ),
            "F1": f1_score(
                y_val, val_predictions, zero_division=0
            ),
            "Brier Score": brier_score_loss(
                y_val, val_probabilities
            )
        }
    )

comparison_df = pd.DataFrame(comparison_rows)

comparison_df = comparison_df.sort_values(
    by="Average Precision",
    ascending=False
).reset_index(drop=True)

print(comparison_df.to_string(index=False))


# =========================
# 12. SELECT BEST MODEL
# =========================
#
# Selection criterion: validation Average Precision.
# This is appropriate for an imbalanced binary target.
# =========================

best_model_name = comparison_df.loc[0, "Model"]
best_model = models[best_model_name]

print("\nSelected model:", best_model_name)


# =========================
# 13. PROBABILITY CALIBRATION
# =========================
#
# Fit sigmoid calibration using cross-validation on the
# fitting set. Compare Brier scores on validation data.
# The test set is not used here.
# =========================

print("\n" + "=" * 60)
print("13. PROBABILITY CALIBRATION")
print("=" * 60)

raw_val_probabilities = best_model.predict_proba(X_val)[:, 1]

calibrated_model = CalibratedClassifierCV(
    estimator=best_model,
    method="sigmoid",
    cv=cv
)

calibrated_model.fit(X_fit, y_fit)

calibrated_val_probabilities = (
    calibrated_model.predict_proba(X_val)[:, 1]
)

raw_brier = brier_score_loss(
    y_val,
    raw_val_probabilities
)

calibrated_brier = brier_score_loss(
    y_val,
    calibrated_val_probabilities
)

print("Original Brier score:", round(raw_brier, 5))
print("Calibrated Brier score:", round(calibrated_brier, 5))

if calibrated_brier < raw_brier:
    selected_model = calibrated_model
    val_probabilities = calibrated_val_probabilities
    calibration_used = True
    print("Selected calibrated model.")
else:
    selected_model = best_model
    val_probabilities = raw_val_probabilities
    calibration_used = False
    print("Selected original model.")

# Plot calibration curves for both versions.
fraction_raw, mean_predicted_raw = calibration_curve(
    y_val,
    raw_val_probabilities,
    n_bins=10,
    strategy="uniform"
)

fraction_cal, mean_predicted_cal = calibration_curve(
    y_val,
    calibrated_val_probabilities,
    n_bins=10,
    strategy="uniform"
)

plt.figure(figsize=(7, 6))
plt.plot(
    mean_predicted_raw,
    fraction_raw,
    marker="o",
    label="Original"
)
plt.plot(
    mean_predicted_cal,
    fraction_cal,
    marker="o",
    label="Sigmoid calibrated"
)
plt.plot([0, 1], [0, 1], linestyle="--", label="Perfect calibration")
plt.xlabel("Mean predicted probability")
plt.ylabel("Observed positive fraction")
plt.title("Calibration Curve")
plt.legend()
plt.tight_layout()
plt.show()


# =========================
# 14. THRESHOLD OPTIMISATION
# =========================
#
# Choose threshold by maximum validation F1.
# In a real business setting, choose a threshold based
# on the relative costs of false positives and false negatives.
# =========================

print("\n" + "=" * 60)
print("14. THRESHOLD OPTIMISATION")
print("=" * 60)

precision_values, recall_values, thresholds = (
    precision_recall_curve(y_val, val_probabilities)
)

f1_values = (
    2 * precision_values[:-1] * recall_values[:-1]
    / (
        precision_values[:-1]
        + recall_values[:-1]
        + 1e-10
    )
)

best_threshold_index = int(np.argmax(f1_values))
best_threshold = float(thresholds[best_threshold_index])

print("Selected threshold:", round(best_threshold, 4))
print(
    "Validation precision:",
    round(precision_values[best_threshold_index], 4)
)
print(
    "Validation recall:",
    round(recall_values[best_threshold_index], 4)
)
print(
    "Validation F1:",
    round(f1_values[best_threshold_index], 4)
)

# Plot threshold vs precision / recall / F1.
plt.figure(figsize=(8, 5))
plt.plot(thresholds, precision_values[:-1], label="Precision")
plt.plot(thresholds, recall_values[:-1], label="Recall")
plt.plot(thresholds, f1_values, label="F1")
plt.axvline(
    best_threshold,
    linestyle="--",
    label=f"Selected threshold = {best_threshold:.3f}"
)
plt.xlabel("Decision threshold")
plt.ylabel("Score")
plt.title("Threshold Analysis on Validation Data")
plt.legend()
plt.tight_layout()
plt.show()


# =========================
# 15. PERMUTATION FEATURE IMPORTANCE
# =========================

print("\n" + "=" * 60)
print("15. PERMUTATION FEATURE IMPORTANCE")
print("=" * 60)

permutation_result = permutation_importance(
    estimator=selected_model,
    X=X_val,
    y=y_val,
    scoring="average_precision",
    n_repeats=10,
    random_state=RANDOM_STATE,
    n_jobs=-1
)

importance_df = pd.DataFrame(
    {
        "feature": X_val.columns,
        "importance_mean": permutation_result.importances_mean,
        "importance_std": permutation_result.importances_std
    }
)

importance_df = importance_df.sort_values(
    by="importance_mean",
    ascending=False
).reset_index(drop=True)

print(importance_df.to_string(index=False))

plt.figure(figsize=(9, 7))
plt.barh(
    importance_df["feature"],
    importance_df["importance_mean"],
    xerr=importance_df["importance_std"]
)
plt.gca().invert_yaxis()
plt.xlabel("Decrease in Average Precision")
plt.title("Permutation Feature Importance")
plt.tight_layout()
plt.show()


# =========================
# 16. ERROR ANALYSIS ON VALIDATION DATA
# =========================

print("\n" + "=" * 60)
print("16. VALIDATION ERROR ANALYSIS")
print("=" * 60)

val_predictions = (
    val_probabilities >= best_threshold
).astype(int)

error_df = X_val.copy()

error_df["actual"] = y_val
error_df["predicted"] = val_predictions
error_df["purchase_probability"] = val_probabilities

error_df["error_type"] = np.select(
    [
        (error_df["actual"] == 1) &
        (error_df["predicted"] == 0),

        (error_df["actual"] == 0) &
        (error_df["predicted"] == 1)
    ],
    [
        "False Negative",
        "False Positive"
    ],
    default="Correct"
)

print("\nError counts:")
print(error_df["error_type"].value_counts())

false_positives = error_df[
    error_df["error_type"] == "False Positive"
]

false_negatives = error_df[
    error_df["error_type"] == "False Negative"
]

print("\nFalse positives (first 10):")
print(false_positives.head(10))

print("\nFalse negatives (first 10):")
print(false_negatives.head(10))

print("\nAverage predicted probability by error type:")
print(
    error_df.groupby("error_type")[
        "purchase_probability"
    ].mean()
)


# =========================
# 17. FINAL TEST EVALUATION
# =========================
#
# This is the first and only use of the held-out test set
# for final performance reporting.
# =========================

print("\n" + "=" * 60)
print("17. FINAL TEST EVALUATION")
print("=" * 60)

test_probabilities = selected_model.predict_proba(X_test)[:, 1]

test_predictions = (
    test_probabilities >= best_threshold
).astype(int)

test_results = {
    "Accuracy": accuracy_score(y_test, test_predictions),
    "Precision": precision_score(
        y_test, test_predictions, zero_division=0
    ),
    "Recall": recall_score(
        y_test, test_predictions, zero_division=0
    ),
    "F1": f1_score(
        y_test, test_predictions, zero_division=0
    ),
    "ROC-AUC": roc_auc_score(y_test, test_probabilities),
    "Average Precision": average_precision_score(
        y_test, test_probabilities
    ),
    "Brier Score": brier_score_loss(
        y_test, test_probabilities
    )
}

print("\nFinal test metrics:")
for metric, value in test_results.items():
    print(f"{metric}: {value:.4f}")

print("\nConfusion matrix:")
test_cm = confusion_matrix(y_test, test_predictions)
print(test_cm)

print("\nClassification report:")
print(
    classification_report(
        y_test,
        test_predictions,
        target_names=["Non-Purchaser", "Purchaser"],
        zero_division=0
    )
)


# =========================
# 18. FINAL TEST VISUALISATIONS
# =========================

# Confusion matrix
plt.figure(figsize=(6, 5))
plt.imshow(test_cm)
plt.title("Final Test Confusion Matrix")
plt.xlabel("Predicted label")
plt.ylabel("Actual label")
plt.xticks([0, 1], ["Non-Purchaser", "Purchaser"])
plt.yticks([0, 1], ["Non-Purchaser", "Purchaser"])

for row in range(2):
    for col in range(2):
        plt.text(
            col,
            row,
            str(test_cm[row, col]),
            ha="center",
            va="center"
        )

plt.colorbar()
plt.tight_layout()
plt.show()


# Precision-Recall curve
test_precision, test_recall, _ = precision_recall_curve(
    y_test,
    test_probabilities
)

plt.figure(figsize=(7, 5))
plt.plot(test_recall, test_precision)
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Final Test Precision-Recall Curve")
plt.tight_layout()
plt.show()


# ROC curve
test_fpr, test_tpr, _ = roc_curve(
    y_test,
    test_probabilities
)

plt.figure(figsize=(7, 5))
plt.plot(test_fpr, test_tpr, label="Selected model")
plt.plot([0, 1], [0, 1], linestyle="--", label="Random baseline")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Final Test ROC Curve")
plt.legend()
plt.tight_layout()
plt.show()


# =========================
# 19. SAVE MODEL ARTIFACT
# =========================

print("\n" + "=" * 60)
print("19. SAVING MODEL")
print("=" * 60)

model_artifact = {
    "model": selected_model,
    "threshold": best_threshold,
    "model_name": best_model_name,
    "calibration_used": calibration_used,
    "feature_names": list(X.columns),
    "test_metrics": test_results
}

joblib.dump(
    model_artifact,
    "online_shoppers_model.joblib"
)

print("Model saved as online_shoppers_model.joblib")


# =========================
# 20. LOAD MODEL AND PREDICT
# =========================

print("\n" + "=" * 60)
print("20. LOAD MODEL AND MAKE A SAMPLE PREDICTION")
print("=" * 60)

loaded_artifact = joblib.load(
    "online_shoppers_model.joblib"
)

loaded_model = loaded_artifact["model"]
loaded_threshold = loaded_artifact["threshold"]
required_features = loaded_artifact["feature_names"]


def predict_purchase(new_data):
    """
    Predict purchase probability and binary purchase decision.

    new_data must be a pandas DataFrame containing the same
    raw input columns used during training.
    """

    if not isinstance(new_data, pd.DataFrame):
        raise TypeError("new_data must be a pandas DataFrame.")

    missing = [
        col for col in required_features
        if col not in new_data.columns
    ]

    extra = [
        col for col in new_data.columns
        if col not in required_features
    ]

    if missing:
        raise ValueError(f"Missing required features: {missing}")

    if extra:
        raise ValueError(f"Unexpected features: {extra}")

    # Preserve the exact feature order used during training.
    new_data = new_data[required_features]

    probabilities = loaded_model.predict_proba(new_data)[:, 1]

    predictions = (
        probabilities >= loaded_threshold
    ).astype(int)

    return pd.DataFrame(
        {
            "purchase_probability": probabilities,
            "predicted_revenue": predictions,
            "prediction_label": np.where(
                predictions == 1,
                "Purchaser",
                "Non-Purchaser"
            )
        },
        index=new_data.index
    )


# Demonstration using one held-out test row.
sample_customer = X_test.iloc[[0]]

sample_prediction = predict_purchase(sample_customer)

print("\nSample prediction:")
print(sample_prediction)

# final
print("\n" + "=" * 60)
print("PROJECT PIPELINE COMPLETED")
print("=" * 60)
print("Selected model:", best_model_name)
print("Selected threshold:", round(best_threshold, 4))
print("Final test Average Precision:",
      round(test_results["Average Precision"], 4))
print("Final test F1:",
      round(test_results["F1"], 4))
