import numpy as np
from sklearn.cluster import KMeans

X = np.random.rand(20, 2)

for k in [2, 3, 4]:
    model = KMeans(n_clusters=k, random_state=42)
    labels = model.fit_predict(X)

    print(f"\nK = {k}")
    print(labels)