import pandas as pd
from sklearn.cluster import KMeans

# Student marks
data = {
    "Math": [90, 85, 88, 40, 45, 42, 70, 72],
    "Science": [92, 80, 85, 38, 40, 45, 68, 75]
}

df = pd.DataFrame(data)

# K-Means
kmeans = KMeans(n_clusters=3, random_state=42)
df["Group"] = kmeans.fit_predict(df)

print(df)