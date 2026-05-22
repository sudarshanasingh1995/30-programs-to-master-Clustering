import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# Sample customer data
data = {
    "Age": [22, 25, 47, 52, 46, 56, 23, 27],
    "Income": [20000, 25000, 80000, 90000, 85000, 95000, 22000, 27000]
}

df = pd.DataFrame(data)

# K-Means
kmeans = KMeans(n_clusters=2, random_state=42)
df["Cluster"] = kmeans.fit_predict(df)

# Plot
plt.scatter(df["Age"], df["Income"], c=df["Cluster"], s=100)
plt.xlabel("Age")
plt.ylabel("Income")
plt.title("Customer Segmentation")
plt.show()