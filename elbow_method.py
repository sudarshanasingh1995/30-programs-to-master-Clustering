import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
import numpy as np

# Random data
X = np.random.rand(100, 2)

wcss = []

# Try different K values
for k in range(1, 11):
    model = KMeans(n_clusters=k, random_state=42)
    model.fit(X)
    wcss.append(model.inertia_)

# Plot elbow graph
plt.plot(range(1, 11), wcss, marker='o')
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.title("Elbow Method")
plt.show()