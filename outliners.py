import pandas as pd

# Sample data
data = {
    "Income": [20000, 22000, 25000, 27000, 1000000]
}

df = pd.DataFrame(data)

# IQR Method
Q1 = df["Income"].quantile(0.25)
Q3 = df["Income"].quantile(0.75)

IQR = Q3 - Q1

lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR

# Remove outliers
df_clean = df[(df["Income"] >= lower) & (df["Income"] <= upper)]

print(df_clean)