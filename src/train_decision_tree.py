
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    average_precision_score
)

from preprocessing import (
    X_train_processed,
    X_val_processed,
    y_train,
    y_val
)


# 1. Create the Decision Tree model

model = DecisionTreeClassifier(
    max_depth=5,
    min_samples_leaf=50,
    random_state=42
)


# 2. Train the model

model.fit(
    X_train_processed,
    y_train
)


# 3. Predict validation outcomes

y_pred = model.predict(X_val_processed)

yes_index = list(model.classes_).index("yes")

y_prob = model.predict_proba(
    X_val_processed
)[:, yes_index]


# 4. Evaluate the model

print("\nDECISION TREE RESULTS")
print("=" * 40)

print(f"Accuracy:  {accuracy_score(y_val, y_pred):.4f}")

print(
    f"Precision: "
    f"{precision_score(y_val, y_pred, pos_label='yes', zero_division=0):.4f}"
)

print(
    f"Recall:    "
    f"{recall_score(y_val, y_pred, pos_label='yes', zero_division=0):.4f}"
)

print(
    f"F1 Score:  "
    f"{f1_score(y_val, y_pred, pos_label='yes', zero_division=0):.4f}"
)

print(
    f"ROC-AUC:   "
    f"{roc_auc_score(y_val == 'yes', y_prob):.4f}"
)

print(
    f"Average Precision: "
    f"{average_precision_score(y_val == 'yes', y_prob):.4f}"
)


# 5. Confusion matrix

print("\nCONFUSION MATRIX")
print("=" * 40)

print(
    confusion_matrix(
        y_val,
        y_pred,
        labels=["no", "yes"]
    )
)


# 6. Classification report

print("\nCLASSIFICATION REPORT")
print("=" * 40)

print(
    classification_report(
        y_val,
        y_pred,
        labels=["no", "yes"],
        zero_division=0
    )
)


# 7. Compare different classification thresholds

thresholds = [0.10, 0.20, 0.30, 0.40, 0.50]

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

for threshold in thresholds:

    threshold_pred = [
        "yes" if probability >= threshold else "no"
        for probability in y_prob
    ]

    precision = precision_score(
        y_val,
        threshold_pred,
        pos_label="yes",
        zero_division=0
    )

    recall = recall_score(
        y_val,
        threshold_pred,
        pos_label="yes",
        zero_division=0
    )

    f1 = f1_score(
        y_val,
        threshold_pred,
        pos_label="yes",
        zero_division=0
    )

    tn, fp, fn, tp = confusion_matrix(
        y_val,
        threshold_pred,
        labels=["no", "yes"]
    ).ravel()

    print(
        f"{threshold:<12.2f}"
        f"{precision:<12.4f}"
        f"{recall:<12.4f}"
        f"{f1:<12.4f}"
        f"{fp:<8}"
        f"{fn:<8}"
    )
