import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

data = {
    "Math": [95, 92, 40, 45, 75, 78],
    "English": [90, 88, 42, 40, 72, 70]
}

df = pd.DataFrame(data)

model = KMeans(n_clusters=3, random_state=42)

df["Cluster"] = model.fit_predict(df)

plt.scatter(df["Math"], df["English"], c=df["Cluster"], s=100)

plt.xlabel("Math")
plt.ylabel("English")

plt.title("Student Performance Clustering")

plt.show()