
import pandas as pd
from sklearn.model_selection import train_test_split


# 1. Load the dataset
df = pd.read_csv(
    "data/raw/bank-additional-full.csv",
    sep=";"
)

print("DATASET LOADED")
print(f"Original dataset shape: {df.shape}")


# 2. Separate features (X) from the target (y)
# We remove:
# - y: the answer we want the model to predict
# - duration: call duration, which is unknown before contacting a customer

X = df.drop(columns=["y", "duration"])
y = df["y"]

print(f"\nFeatures shape: {X.shape}")
print(f"Target shape: {y.shape}")


# 3. Split the data into training (70%) and temporary (30%)
# Stratification preserves the proportion of yes/no labels.

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)


# 4. Split the remaining 30% equally
# This gives us 15% validation and 15% testing.

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)


# 5. Display the sizes and target distributions

splits = {
    "Training": y_train,
    "Validation": y_val,
    "Testing": y_test
}

print("\nDATASET SPLIT SUMMARY")
print("=" * 40)

for name, target in splits.items():
    print(f"\n{name}")
    print(f"Rows: {len(target)}")
    print("Target distribution (%):")
    print(
        (target.value_counts(normalize=True) * 100)
        .round(2)
    )


# 6. Confirm that the feature sets have the expected columns

print("\nFEATURE CHECK")
print("=" * 40)
print(f"Number of input features: {X_train.shape[1]}")
print(f"Duration included: {'duration' in X_train.columns}")
print(f"Target included in features: {'y' in X_train.columns}")
