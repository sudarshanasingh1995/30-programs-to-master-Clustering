import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage
import numpy as np

# Random data
X = np.random.rand(10, 2)

# Hierarchical clustering
linked = linkage(X, method='ward')

# Dendrogram
dendrogram(linked)

plt.title("Hierarchical Clustering")
plt.show()