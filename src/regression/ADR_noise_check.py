import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("src/data/regression_data/Milestone 2/regression_cleaned.csv")

print(df["ADR"].describe())

q1, q3 = df["ADR"].quantile([0.25, 0.75])
iqr = q3 - q1
lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr

mask = (df["ADR"] < lower) | (df["ADR"] > upper)
print(f"Q1={q1:.2f}, Q3={q3:.2f}, lower fence={lower:.2f}, upper fence={upper:.2f}")
print(f"Outlier fraction: {mask.mean():.4f}  ({mask.sum()} rows)")
print(f"ADR == 0 fraction: {(df['ADR'] == 0).mean():.4f}  ({(df['ADR'] == 0).sum()} rows)")
print(f"ADR > upper fence rows: {(df['ADR'] > upper).sum()}")
print(f"ADR < lower fence rows: {(df['ADR'] < lower).sum()}")
print(f"ADR > 300 rows: {(df['ADR'] > 300).sum()}")
print(f'ADR > 350 rows: {(df["ADR"] > 350).sum()} ')
print(f'ADR > 400 rows: {(df["ADR"] > 400).sum()} ')
print(f'ADR > 500 rows: {(df["ADR"] > 500).sum()} ')
print(f'ADR < 10 rows: {(df["ADR"] < 10).sum()} ')
low = df[df["ADR"] < 11.25]
print(low["ADR"].describe())
df.boxplot(column="ADR")
plt.show()