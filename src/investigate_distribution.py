import pandas as pd
from pathlib import Path

df = pd.read_csv(
    "data/raw/bank-additional-full.csv",
    sep=";"
)

# Divide records into ten consecutive groups
df["data_period"] = pd.qcut(
    df.index,
    q=10,
    labels=False
)

# Calculate subscription rate in each group
period_analysis = (
    df.groupby("data_period", observed=True)
    .agg(
        total_customers=("y", "size"),
        subscriptions=("y", lambda x: (x == "yes").sum()),
        subscription_rate=("y", lambda x: (x == "yes").mean() * 100),
        first_month=("month", "first"),
        last_month=("month", "last")
    )
)

print("\nSUBSCRIPTION RATE ACROSS DATA PERIODS")
print(period_analysis.round(2))

# Inspect months in each split
train_end = int(len(df) * 0.70)
validation_end = int(len(df) * 0.85)

df["split"] = "test"
df.loc[:train_end - 1, "split"] = "train"
df.loc[train_end:validation_end - 1, "split"] = "validation"

print("\nMONTH DISTRIBUTION BY SPLIT")
print(
    pd.crosstab(
        df["split"],
        df["month"],
        normalize="index"
    ).mul(100).round(2)
)

print("\nSUBSCRIPTION RATE BY MONTH")
print(
    df.groupby("month")["y"]
    .apply(lambda x: (x == "yes").mean() * 100)
    .sort_values(ascending=False)
    .round(2)
)