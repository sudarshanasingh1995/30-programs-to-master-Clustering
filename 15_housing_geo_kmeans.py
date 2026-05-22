"""
15_housing_geo_kmeans.py
-------------------------
Concept: Real Estate Submarket Identification using Geographic Coordinates.
Algorithm: K-Means Clustering
Aesthetics: Spatial scatter plot representing latitude and longitude with cluster boundaries.

This program:
1. Simulates geographic locations (Latitude & Longitude) representing houses in three major metro hubs.
2. Scales the spatial coordinate features.
3. Uses K-Means with the Elbow method to confirm the 3 major metropolitan areas (submarkets).
4. Visualizes clusters on a pseudo-map scatter plot where latitude is the Y-axis and longitude is the X-axis.
5. Saves the final map and elbow plot.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Ensure plots folder exists
os.makedirs('plots', exist_ok=True)

print("--- Step 1: Simulating Geographic Home Coordinates ---")
np.random.seed(42)

# Simulating coordinates of houses clustered around 3 major cities:
# City A (e.g. San Francisco style: Longitude ~ -122.4, Latitude ~ 37.7) - 100 homes
lon_a = np.random.normal(loc=-122.41, scale=0.15, size=100)
lat_a = np.random.normal(loc=37.77, scale=0.15, size=100)

# City B (e.g. Los Angeles style: Longitude ~ -118.2, Latitude ~ 34.0) - 120 homes
lon_b = np.random.normal(loc=-118.24, scale=0.25, size=120)
lat_b = np.random.normal(loc=34.05, scale=0.25, size=120)

# City C (e.g. Seattle style: Longitude ~ -122.3, Latitude ~ 47.6) - 80 homes
lon_c = np.random.normal(loc=-122.33, scale=0.18, size=80)
lat_c = np.random.normal(loc=47.60, scale=0.18, size=80)

# Combine datasets
longitudes = np.concatenate([lon_a, lon_b, lon_c])
latitudes = np.concatenate([lat_a, lat_b, lat_c])

df = pd.DataFrame({
    'HomeID': range(1, len(longitudes) + 1),
    'Longitude': longitudes,
    'Latitude': latitudes
})

print(df.head())
X = df[['Longitude', 'Latitude']].values

print("\n--- Step 2: Scaling Coordinates ---")
# Geographic distances can be distorted if axes scales differ significantly, scaling helps K-Means calculate uniform distance.
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("\n--- Step 3: Determining Submarkets with Elbow Method ---")
wcss = []
k_values = range(1, 9)
for k in k_values:
    kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

plt.figure(figsize=(7, 4.5))
plt.plot(k_values, wcss, marker='h', color='#e91e63')
plt.title('Elbow Plot: Geographic Housing Submarkets', fontsize=12, fontweight='bold')
plt.xlabel('Number of City Hubs (K)')
plt.ylabel('WCSS (Inertia)')
plt.grid(True, alpha=0.2)

elbow_path = os.path.join('plots', '15_housing_geo_elbow.png')
plt.savefig(elbow_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"Elbow plot saved as '{elbow_path}'")

print("\n--- Step 4: Fitting K-Means (K=3) ---")
kmeans = KMeans(n_clusters=3, init='k-means++', random_state=42, n_init=10)
df['Submarket_ID'] = kmeans.fit_predict(X_scaled)

# View geographical centers of submarkets
centroids_scaled = kmeans.cluster_centers_
centroids_original = scaler.inverse_transform(centroids_scaled)
print("\nSubmarket Geographic Centers (Longitude, Latitude):")
for i, center in enumerate(centroids_original):
    print(f"Submarket {i}: Longitude = {center[0]:.4f}, Latitude = {center[1]:.4f}")

print("\n--- Step 5: Plotting the Spatial Map ---")
plt.figure(figsize=(8, 8))
colors = ['#f39c12', '#2980b9', '#8e44ad']
labels = ['Submarket 0 (Bay Area Hub)', 'Submarket 1 (SoCal Hub)', 'Submarket 2 (Pacific NW Hub)']

for i in range(3):
    cluster_pts = df[df['Submarket_ID'] == i]
    plt.scatter(
        cluster_pts['Longitude'],
        cluster_pts['Latitude'],
        s=45,
        c=colors[i],
        label=labels[i],
        alpha=0.7,
        edgecolors='k',
        linewidth=0.5
    )

# Plot centers as large green diamonds
plt.scatter(
    centroids_original[:, 0],
    centroids_original[:, 1],
    s=180,
    c='#2ecc71',
    marker='D',
    edgecolors='black',
    linewidth=1.2,
    label='Hub Centroids'
)

plt.title('Housing Real Estate Spatial Submarkets (K-Means)', fontsize=14, fontweight='bold')
plt.xlabel('Longitude', fontsize=12)
plt.ylabel('Latitude', fontsize=12)
plt.legend(loc='best')
plt.grid(True, alpha=0.3)

spatial_map_path = os.path.join('plots', '15_housing_spatial_map.png')
plt.savefig(spatial_map_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"Spatial map plot saved as '{spatial_map_path}'")
print("\nProgram finished successfully!")
