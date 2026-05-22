# Load dataset
from sklearn.datasets import load_iris
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

iris = load_iris()

X = iris.data[:, :2]

# K-Means
kmeans = KMeans(n_clusters=3, random_state=42)
labels = kmeans.fit_predict(X)

# Plot
plt.scatter(X[:, 0], X[:, 1], c=labels)

plt.xlabel("Sepal Length")
plt.ylabel("Sepal Width")
plt.title("Iris Clustering")

plt.show()