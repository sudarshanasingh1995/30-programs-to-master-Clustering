"""
13_product_text_clustering.py
------------------------------
Concept: Text Clustering for E-commerce product categorization.
Algorithm: TF-IDF vectorizer + K-Means Clustering
Aesthetics: Beginner-friendly text analytics pipeline, clear console logs showing representative words.

This program:
1. Defines a list of 24 realistic e-commerce product titles (from Electronics, Footwear, and Kitchen appliances).
2. Converts raw text to numerical vectors using TF-IDF (Term Frequency-Inverse Document Frequency).
3. Fits a K-Means model to cluster the products into 3 categories.
4. Identifies and prints the top terms for each cluster.
5. Saves a 2D scatter plot using Principal Component Analysis (PCA) to project vectors to 2D space.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

# Ensure plots folder exists
os.makedirs('plots', exist_ok=True)

print("--- Step 1: Defining Product Titles ---")
# 24 products representing 3 categories (Phones/Electronics, Sports Shoes, Kitchen Appliances)
product_titles = [
    # Electronics / Phones
    "Apple iPhone 13 Pro Max 256GB Silver",
    "Samsung Galaxy S22 Ultra 5G Smartphone",
    "Google Pixel 6 Pro 128GB Android Phone",
    "OnePlus 10 Pro Dual SIM Phone Black",
    "Apple iPad Air 10.9-inch Wi-Fi Tablet",
    "Samsung Galaxy Tab S8+ Android Tablet",
    "Xiaomi Redmi Note 11 Smart Phone",
    "Motorola Edge 30 5G Phone",
    
    # Sports Shoes / Footwear
    "Nike Air Max Running Shoes Men",
    "Adidas Ultraboost 22 Training Shoes",
    "Puma Velocity Nitro Athletic Sneakers",
    "Asics Gel-Kayano Road Running Shoes",
    "Under Armour Charged Assert Sneakers",
    "New Balance Fresh Foam Running Shoes",
    "Reebok Nano X2 CrossFit Shoes",
    "Brooks Ghost 14 Cushion Running Shoes",
    
    # Kitchen Appliances
    "KitchenAid Artisan 5-Quart Stand Mixer",
    "Ninja Professional 72oz Countertop Blender",
    "Cuisinart 14-Cup Food Processor Metallic",
    "Instant Pot Duo Plus 9-in-1 Electric Cooker",
    "Keurig K-Elite Single Serve Coffee Maker",
    "Philips Airfryer XXL Digital Fat Removal",
    "Cosori Smart Air Fryer Oven Combo",
    "Breville Barista Express Espresso Machine"
]

df = pd.DataFrame({
    'ProductID': range(1, 25),
    'Title': product_titles
})

print(df.head(10))

print("\n--- Step 2: Extracting TF-IDF Features from Text ---")
# TfidfVectorizer converts text titles into matrices of token counts
# we filter out english stop words (the, a, is, in, etc.)
vectorizer = TfidfVectorizer(stop_words='english')
X = vectorizer.fit_transform(df['Title'])

print(f"TF-IDF Matrix shape: {X.shape[0]} documents (rows) x {X.shape[1]} unique vocabulary words (columns).")

print("\n--- Step 3: Clustering Product Titles using K-Means (K=3) ---")
# We specify 3 clusters because we designed the dataset with 3 main categories
kmeans = KMeans(n_clusters=3, init='k-means++', random_state=42, n_init=10)
df['Cluster'] = kmeans.fit_predict(X)

print("\n--- Step 4: Printing Representative Words for each Cluster ---")
# The terms with the highest TF-IDF centroid weights represent the cluster topic
order_centroids = kmeans.cluster_centers_.argsort()[:, ::-1]
terms = vectorizer.get_feature_names_out()

for i in range(3):
    print(f"\nCluster {i} Top Words:")
    top_words = [terms[ind] for ind in order_centroids[i, :5]]
    print(", ".join(top_words))
    print("Example products in this cluster:")
    print(df[df['Cluster'] == i]['Title'].head(3).tolist())

print("\n--- Step 5: Visualizing Text Clusters in 2D (PCA) ---")
# Since TF-IDF results in high-dimensional space, we project it down to 2D using PCA.
pca = PCA(n_components=2, random_state=42)
coords = pca.fit_transform(X.toarray())

df['PCA_x'] = coords[:, 0]
df['PCA_y'] = coords[:, 1]

plt.figure(figsize=(9, 6))
colors = ['#1abc9c', '#e67e22', '#9b59b6']
labels = ['Group 0 (Kitchen/Home)', 'Group 1 (Electronics/Phones)', 'Group 2 (Footwear/Shoes)']

# Map clusters dynamically to match the PCA plots
for i in range(3):
    cluster_pts = df[df['Cluster'] == i]
    plt.scatter(
        cluster_pts['PCA_x'],
        cluster_pts['PCA_y'],
        s=80,
        c=colors[i],
        label=f'Cluster {i}',
        alpha=0.8,
        edgecolors='k',
        linewidth=0.5
    )

# Label some points to make it informative
for index, row in df.iterrows():
    # Only label a few to avoid overlap
    if index % 4 == 0:
        plt.annotate(
            row['Title'].split()[0] + " " + row['Title'].split()[1], # first two words
            (row['PCA_x'], row['PCA_y']),
            textcoords="offset points",
            xytext=(5,5),
            ha='center',
            fontsize=8,
            alpha=0.7
        )

plt.title('PCA 2D Projection of E-commerce Product Text Clusters', fontsize=13, fontweight='bold')
plt.xlabel('PCA Component 1', fontsize=11)
plt.ylabel('PCA Component 2', fontsize=11)
plt.legend(loc='best')
plt.grid(True, alpha=0.2)

pca_plot_path = os.path.join('plots', '13_text_clustering_pca.png')
plt.savefig(pca_plot_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"\nPCA text clustering plot saved as '{pca_plot_path}'")
print("\nProgram finished successfully!")
