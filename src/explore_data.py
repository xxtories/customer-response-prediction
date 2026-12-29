
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Load dataset
DATA_PATH = Path("data/raw/bank-additional-full.csv")
REPORT_DIR = Path("reports")
REPORT_DIR.mkdir(exist_ok=True)

df = pd.read_csv(DATA_PATH, sep=";")

# Separate features and target
X = df.drop(columns=["y"])
y = df["y"]

# Identify numerical and categorical features
numerical_cols = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_cols = X.select_dtypes(
    include=["str"]
).columns.tolist()

# Exclude duration because of data leakage
numerical_cols.remove("duration")

print("\nNUMERICAL FEATURES")
print(numerical_cols)

print("\nCATEGORICAL FEATURES")
print(categorical_cols)

# 1. Numerical statistics
print("\nNUMERICAL DESCRIPTIVE STATISTICS")
print(X[numerical_cols].describe().round(2))

# 2. Categorical statistics
print("\nCATEGORICAL VALUE COUNTS")

for col in categorical_cols:
    print(f"\n{col.upper()}")
    print(X[col].value_counts().head(10))

# 3. Subscription rate by job
print("\nSUBSCRIPTION RATE BY JOB")

job_rate = (
    df.groupby("job")["y"]
    .apply(lambda values: (values == "yes").mean() * 100)
    .sort_values(ascending=False)
)

print(job_rate.round(2))

# 4. Age distribution
plt.figure(figsize=(9, 5))
sns.histplot(data=df, x="age", bins=30, kde=True)

plt.title("Customer Age Distribution")
plt.xlabel("Age")
plt.ylabel("Number of Customers")
plt.tight_layout()

plt.savefig(REPORT_DIR / "age_distribution.png")
plt.close()

# 5. Target distribution
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="y")

plt.title("Customer Subscription Distribution")
plt.xlabel("Subscription")
plt.ylabel("Number of Customers")
plt.tight_layout()

plt.savefig(REPORT_DIR / "target_distribution.png")
plt.close()

# 6. Age against subscription
plt.figure(figsize=(9, 5))
sns.boxplot(data=df, x="y", y="age")

plt.title("Age Distribution by Subscription")
plt.xlabel("Subscribed?")
plt.ylabel("Age")
plt.tight_layout()

plt.savefig(REPORT_DIR / "age_vs_subscription.png")
plt.close()

print("\nEDA COMPLETED")
print(f"Charts saved in: {REPORT_DIR}")
