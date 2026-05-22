import pandas as pd
from sklearn.cluster import KMeans

data = {
    "Income": [20, 25, 80, 90, 85],
    "Spending": [30, 35, 90, 95, 85]
}

df = pd.DataFrame(data)

model = KMeans(n_clusters=2, random_state=42)
df["Cluster"] = model.fit_predict(df)

# Compare clusters
summary = df.groupby("Cluster").mean()

print(summary)