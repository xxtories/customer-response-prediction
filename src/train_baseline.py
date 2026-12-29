
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# Import the processed data from preprocessing.py
from preprocessing import (
    X_train_processed,
    X_val_processed,
    y_train,
    y_val
)


# 1. Create the baseline model
# "most_frequent" always predicts the majority class.

baseline_model = DummyClassifier(
    strategy="most_frequent"
)


# 2. Train the model

baseline_model.fit(
    X_train_processed,
    y_train
)


# 3. Make predictions on the validation dataset

y_pred = baseline_model.predict(
    X_val_processed
)


# 4. Evaluate the model

print("\nBASELINE MODEL RESULTS")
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


# 5. Display the confusion matrix

print("\nCONFUSION MATRIX")
print("=" * 40)

print(
    confusion_matrix(
        y_val,
        y_pred,
        labels=["no", "yes"]
    )
)


# 6. Detailed classification report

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
