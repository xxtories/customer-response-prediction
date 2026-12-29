
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split


# 1. Load the dataset
df = pd.read_csv(
    "data/raw/bank-additional-full.csv",
    sep=";"
)


# 2. Separate features and target
# Exclude y (target) and duration (unavailable before a call).

X = df.drop(columns=["y", "duration"])
y = df["y"]

# Create an indicator for previous contact
X["previously_contacted"] = (
    X["pdays"] != 999
).astype(int)

# Treat 999 as missing for the actual days-since-contact feature
X["pdays"] = X["pdays"].replace(999, float("nan"))
# 3. Split the data
# 70% training, 15% validation, 15% testing.

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)


# 4. Identify numerical and categorical columns

numerical_features = X_train.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X_train.select_dtypes(
    include=["object", "str", "category"]
).columns.tolist()

# Identify binary features
binary_features = ["previously_contacted"]

# Remove binary features from continuous numerical features
numerical_features = [
    feature for feature in numerical_features
    if feature not in binary_features
]

print("NUMERICAL FEATURES")
print(numerical_features)

print("\nCATEGORICAL FEATURES")
print(categorical_features)


# 5. Create the numerical preprocessing pipeline

numerical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]
)


# 6. Create the categorical preprocessing pipeline

categorical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]
)


# 7. Combine both pipelines

preprocessor = ColumnTransformer(
    transformers=[
        ("numerical", numerical_pipeline, numerical_features),
        ("categorical", categorical_pipeline, categorical_features),
        ("binary", "passthrough", binary_features)
    ]
)


# 8. Fit on training data and transform all three datasets

X_train_processed = preprocessor.fit_transform(X_train)

X_val_processed = preprocessor.transform(X_val)

X_test_processed = preprocessor.transform(X_test)


# 9. Display results

print("\nPREPROCESSING SUMMARY")
print("=" * 40)

print(f"Original training shape: {X_train.shape}")
print(f"Processed training shape: {X_train_processed.shape}")

print(f"\nOriginal validation shape: {X_val.shape}")
print(f"Processed validation shape: {X_val_processed.shape}")

print(f"\nOriginal testing shape: {X_test.shape}")
print(f"Processed testing shape: {X_test_processed.shape}")

print("\nPREPROCESSING COMPLETED SUCCESSFULLY")
