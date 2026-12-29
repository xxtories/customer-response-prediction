import pandas as pd
from pathlib import Path

# Locate the dataset
DATA_PATH = Path("data/raw/bank-additional-full.csv")

# Check whether the dataset exists
if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}"
    )

# Load the dataset
# Important: This CSV uses semicolons as separators.
df = pd.read_csv(DATA_PATH, sep=";")

# 1. Dataset dimensions
print("\nDATASET SHAPE")
print(df.shape)

# 2. First five records
print("\nFIRST FIVE ROWS")
print(df.head())

# 3. Column information
print("\nCOLUMN INFORMATION")
df.info()

# 4. Target distribution
print("\nTARGET DISTRIBUTION")
print(df["y"].value_counts())

# 5. Target distribution in percentages
print("\nTARGET PERCENTAGES")
print(
    (df["y"].value_counts(normalize=True) * 100)
    .round(2)
)

# 6. Missing values
print("\nMISSING VALUES")
print(
    df.isnull().sum()
    .sort_values(ascending=False)
    .head(10)
)

# 1. Complete dataset dimensions
print("\nDATASET SHAPE")
print(df.shape)

# 2. All columns
print("\nALL COLUMNS")
print(df.columns.tolist())

# 3. Data types
print("\nDATA TYPES")
print(df.dtypes)

# 4. Check every column for actual null values
print("\nALL MISSING VALUES")
print(df.isnull().sum())

# 5. Identify categorical features
categorical_cols = df.select_dtypes(
    include=["object"]
).columns.tolist()

print("\nCATEGORICAL COLUMNS")
print(categorical_cols)

# 6. Identify numerical features
numerical_cols = df.select_dtypes(
    include=["number"]
).columns.tolist()

print("\nNUMERICAL COLUMNS")
print(numerical_cols)

# 7. Check unknown values
print("\nUNKNOWN VALUE COUNTS")

for col in categorical_cols:
    count = (
        df[col].astype("string").str.strip().eq("unknown").sum()
    )

    if count > 0:
        print(f"{col}: {count}")