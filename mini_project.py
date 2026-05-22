import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# Generate data
X = np.random.rand(100, 2)

# Elbow method
wcss = []

for k in range(1, 11):
    model = KMeans(n_clusters=k, random_state=42)
    model.fit(X)
    wcss.append(model.inertia_)

# Plot elbow graph
plt.plot(range(1, 11), wcss, marker='o')
plt.title("Elbow Method")
plt.show()

# Final clustering
model = KMeans(n_clusters=3, random_state=42)
labels = model.fit_predict(X)

# Visualize
plt.scatter(X[:, 0], X[:, 1], c=labels)
plt.title("Final Clusters")
plt.show()