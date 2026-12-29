
from sklearn.metrics import average_precision_score 
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)

from preprocessing import (
    X_train_processed,
    X_val_processed,
    y_train,
    y_val
)


# 1. Create the Logistic Regression model

model = LogisticRegression(
    max_iter=1000,
    random_state=42
)


# 2. Train the model

model.fit(
    X_train_processed,
    y_train
)


# 3. Predict customer subscription outcomes

y_pred = model.predict(X_val_processed)


# 4. Get subscription probabilities
# Find the position of the "yes" class.

yes_index = list(model.classes_).index("yes")

y_prob = model.predict_proba(
    X_val_processed
)[:, yes_index]

# Calculate Average Precision

average_precision = average_precision_score(
    y_val == "yes",
    y_prob
)

print(
    f"Average Precision: {average_precision:.4f}"
)

# 5. Evaluate the model

print("\nLOGISTIC REGRESSION RESULTS")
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


# 6. Confusion matrix

print("\nCONFUSION MATRIX")
print("=" * 40)

print(
    confusion_matrix(
        y_val,
        y_pred,
        labels=["no", "yes"]
    )
)


# 7. Classification report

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


# 8. Display the first 10 predicted probabilities

print("\nSAMPLE SUBSCRIPTION PROBABILITIES")
print("=" * 40)

for actual, prediction, probability in zip(
    y_val.iloc[:10],
    y_pred[:10],
    y_prob[:10]
):
    print(
        f"Actual: {actual:3} | "
        f"Prediction: {prediction:3} | "
        f"Probability: {probability:.2%}"
    )

# 9. Compare different classification thresholds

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

    threshold_pred = (
        y_prob >= threshold
    ).astype(int)

    # Convert numerical predictions back to yes/no

    threshold_pred = [
        "yes" if prediction == 1 else "no"
        for prediction in threshold_pred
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