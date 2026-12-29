import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)

from preprocessing import (
    X_train_processed,
    X_val_processed,
    X_test_processed,
    y_train,
    y_val,
    y_test
)

# ========================================
# 1. CREATE RANDOM FOREST MODEL
# ========================================

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    min_samples_leaf=20,
    random_state=42,
    n_jobs=-1
)


# ========================================
# 2. TRAIN MODEL
# ========================================

model.fit(X_train_processed, y_train)


# ========================================
# 3. MAKE VALIDATION PREDICTIONS
# ========================================

y_pred = model.predict(X_val_processed)

y_prob = model.predict_proba(X_val_processed)[:, 1]

y_val_binary = (y_val == "yes").astype(int)


# ========================================
# 4. EVALUATE MODEL
# ========================================

print("\nRANDOM FOREST RESULTS")
print("=" * 40)

print("Accuracy: ",
      round(accuracy_score(y_val, y_pred), 4))

print("Precision:",
      round(precision_score(y_val, y_pred, pos_label="yes"), 4))

print("Recall:   ",
      round(recall_score(y_val, y_pred, pos_label="yes"), 4))

print("F1 Score: ",
      round(f1_score(y_val, y_pred, pos_label="yes"), 4))

print("ROC-AUC:  ",
      round(roc_auc_score(y_val_binary, y_prob), 4))

print("Average Precision:",
      round(average_precision_score(y_val_binary, y_prob), 4))


# ========================================
# 5. CONFUSION MATRIX
# ========================================

print("\nCONFUSION MATRIX")
print("=" * 40)

print(confusion_matrix(y_val, y_pred))


# ========================================
# 6. CLASSIFICATION REPORT
# ========================================

print("\nCLASSIFICATION REPORT")
print("=" * 40)

print(classification_report(y_val, y_pred))


# ========================================
# 7. THRESHOLD TUNING
# ========================================

print("\nTHRESHOLD COMPARISON")
print("=" * 70)

print(
    f"{'Threshold':<12}"
    f"{'Precision':<12}"
    f"{'Recall':<12}"
    f"{'F1 Score':<12}"
    f"{'FP':<8}"
    f"{'FN':<8}"
)

thresholds = np.arange(0.10, 0.51, 0.05)

for threshold in thresholds:

    y_threshold_pred = np.where(
        y_prob >= threshold,
        "yes",
        "no"
    )

    precision = precision_score(
        y_val,
        y_threshold_pred,
        pos_label="yes"
    )

    recall = recall_score(
        y_val,
        y_threshold_pred,
        pos_label="yes"
    )

    f1 = f1_score(
        y_val,
        y_threshold_pred,
        pos_label="yes"
    )

    tn, fp, fn, tp = confusion_matrix(
        y_val,
        y_threshold_pred
    ).ravel()

    print(
        f"{threshold:<12.2f}"
        f"{precision:<12.4f}"
        f"{recall:<12.4f}"
        f"{f1:<12.4f}"
        f"{fp:<8}"
        f"{fn:<8}"
    )

    # ========================================
# 8. FEATURE IMPORTANCE
# ========================================

import pandas as pd

from preprocessing import preprocessor


feature_names = preprocessor.get_feature_names_out()

importances = model.feature_importances_

feature_importance = pd.DataFrame({
    "feature": feature_names,
    "importance": importances
})

feature_importance = feature_importance.sort_values(
    by="importance",
    ascending=False
)

print("\nTOP 20 MOST IMPORTANT FEATURES")
print("=" * 60)

print(
    feature_importance.head(20).to_string(
        index=False
    )
)

# ========================================
# 9. PERMUTATION IMPORTANCE
# ========================================

from sklearn.inspection import permutation_importance
from sklearn.metrics import make_scorer


print("\nCALCULATING PERMUTATION IMPORTANCE")
print("=" * 60)


average_precision_scorer = make_scorer(
    average_precision_score,
    response_method="predict_proba",
    pos_label="yes"
)

permutation_result = permutation_importance(
    estimator=model,
    X=X_val_processed,
    y=y_val,
    scoring=average_precision_scorer,
    n_repeats=5,
    random_state=42,
    n_jobs=-1
)


permutation_importance_df = pd.DataFrame({
    "feature": feature_names,
    "importance": permutation_result.importances_mean,
    "std": permutation_result.importances_std
})


permutation_importance_df = (
    permutation_importance_df.sort_values(
        by="importance",
        ascending=False
    )
)


print("\nTOP 20 PERMUTATION IMPORTANCE FEATURES")
print("=" * 70)

print(
    permutation_importance_df.head(20).to_string(
        index=False
    )
)

# ========================================
# 10. FINAL TEST EVALUATION
# ========================================

best_threshold = 0.20

y_test_prob = model.predict_proba(
    X_test_processed
)[:, 1]

y_test_pred = np.where(
    y_test_prob >= best_threshold,
    "yes",
    "no"
)

y_test_binary = (y_test == "yes").astype(int)


print("\nFINAL RANDOM FOREST TEST RESULTS")
print("=" * 50)

print("Threshold:", best_threshold)

print(
    "Accuracy:",
    round(accuracy_score(y_test, y_test_pred), 4)
)

print(
    "Precision:",
    round(precision_score(
        y_test, y_test_pred, pos_label="yes"
    ), 4)
)

print(
    "Recall:",
    round(recall_score(
        y_test, y_test_pred, pos_label="yes"
    ), 4)
)

print(
    "F1 Score:",
    round(f1_score(
        y_test, y_test_pred, pos_label="yes"
    ), 4)
)

print(
    "ROC-AUC:",
    round(roc_auc_score(
        y_test_binary, y_test_prob
    ), 4)
)

print(
    "Average Precision:",
    round(average_precision_score(
        y_test_binary, y_test_prob
    ), 4)
)


print("\nTEST CONFUSION MATRIX")
print("=" * 50)

print(confusion_matrix(y_test, y_test_pred))


print("\nTEST CLASSIFICATION REPORT")
print("=" * 50)

print(classification_report(y_test, y_test_pred))

# ========================================
# 11. SAVE TRAINED MODEL
# ========================================

import joblib

from pathlib import Path


models_dir = Path("models")

models_dir.mkdir(
    parents=True,
    exist_ok=True
)


model_bundle = {
    "model": model,
    "preprocessor": preprocessor,
    "threshold": best_threshold
}


joblib.dump(
    model_bundle,
    models_dir / "customer_response_model.joblib"
)


print("\nMODEL SAVED SUCCESSFULLY")
print("=" * 50)

print("Saved to:")
print(
    models_dir / "customer_response_model.joblib"
)