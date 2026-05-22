"""
16_spotify_songs_kmeans.py
--------------------------
Concept: Song profiling for automated playlist creation using Spotify-like audio features.
Algorithm: K-Means Clustering
Aesthetics: Beginner-friendly explanation of music feature vectors, saving a scatter plot with playlist colors.

This program:
1. Simulates audio features (Danceability 0-1, Energy 0-1) for 150 songs.
2. Scales features.
3. Uses K-Means with Elbow analysis to identify playlist categories.
4. Segments songs into 3 playlists: "Acoustic Chill", "Dance Party", and "High-Energy Workout".
5. Prints track suggestions for each playlist.
6. Saves the Elbow plot and the Song playlist scatter plot.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Ensure plots folder exists
os.makedirs('plots', exist_ok=True)

print("--- Step 1: Simulating Song Audio Features ---")
np.random.seed(66)

# Playlist 1: Acoustic/Chill (Low energy: 0.1-0.4, Low-to-medium danceability: 0.2-0.5) - 50 tracks
dance_chill = np.random.normal(loc=0.35, scale=0.08, size=50)
energy_chill = np.random.normal(loc=0.25, scale=0.06, size=50)

# Playlist 2: Dance Pop / Party (High danceability: 0.7-0.95, Medium-high energy: 0.6-0.85) - 55 tracks
dance_party = np.random.normal(loc=0.82, scale=0.06, size=55)
energy_party = np.random.normal(loc=0.72, scale=0.07, size=55)

# Playlist 3: High Energy Rock/Metal (Medium danceability: 0.4-0.65, Extreme energy: 0.85-0.98) - 45 tracks
dance_workout = np.random.normal(loc=0.52, scale=0.07, size=45)
energy_workout = np.random.normal(loc=0.90, scale=0.04, size=45)

# Combine and clip to [0, 1] range representing Spotify API limits
danceability = np.clip(np.concatenate([dance_chill, dance_party, dance_workout]), 0, 1)
energy = np.clip(np.concatenate([energy_chill, energy_party, energy_workout]), 0, 1)

# Generate dummy track names for beginner-friendly context
track_names = [f"Track #{i}" for i in range(1, len(danceability) + 1)]

df = pd.DataFrame({
    'TrackName': track_names,
    'Danceability': danceability,
    'Energy': energy
})

print(df.head())
X = df[['Danceability', 'Energy']].values

print("\n--- Step 2: Scaling Audio Features ---")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("\n--- Step 3: Determining Number of Playlists via Elbow Curve ---")
wcss = []
k_range = range(1, 8)
for k in k_range:
    kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

plt.figure(figsize=(7, 4.5))
plt.plot(k_range, wcss, marker='p', color='#1db954', linestyle='-') # Spotify green!
plt.title('Elbow Plot: Playlist Classification', fontsize=12, fontweight='bold')
plt.xlabel('Number of Playlists (K)')
plt.ylabel('WCSS (Inertia)')
plt.grid(True, alpha=0.2)

elbow_path = os.path.join('plots', '16_spotify_elbow.png')
plt.savefig(elbow_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"Elbow plot saved as '{elbow_path}'")

print("\n--- Step 4: Fitting K-Means (K=3) ---")
kmeans = KMeans(n_clusters=3, init='k-means++', random_state=42, n_init=10)
df['Playlist_ID'] = kmeans.fit_predict(X_scaled)

# Interpretations
summary = df.groupby('Playlist_ID')[['Danceability', 'Energy']].mean()
print("\nAverage Spotify Features per Playlist Category:")
print(summary)

print("\n--- Step 5: Visualizing Auto-Generated Playlists ---")
plt.figure(figsize=(8, 6))

colors = ['#4a148c', '#1db954', '#ff8f00'] # Purple, Spotify Green, Orange
labels = ['Acoustic Chill Playlist', 'Dance Pop Party Playlist', 'High-Energy Rock/Workout Playlist']

for i in range(3):
    cluster_pts = df[df['Playlist_ID'] == i]
    plt.scatter(
        cluster_pts['Danceability'],
        cluster_pts['Energy'],
        s=60,
        c=colors[i],
        label=labels[i],
        alpha=0.8,
        edgecolors='k',
        linewidth=0.5
    )

# Plot centers
centroids_scaled = kmeans.cluster_centers_
centroids_original = scaler.inverse_transform(centroids_scaled)
plt.scatter(
    centroids_original[:, 0],
    centroids_original[:, 1],
    s=150,
    c='white',
    marker='o',
    edgecolors='black',
    linewidth=1.5,
    label='Playlist Center'
)

plt.title('Spotify Auto-Playlist Clustering (Danceability vs. Energy)', fontsize=13, fontweight='bold')
plt.xlabel('Danceability (0 to 1)', fontsize=11)
plt.ylabel('Energy (0 to 1)', fontsize=11)
plt.xlim(-0.05, 1.05)
plt.ylim(-0.05, 1.05)
plt.legend(loc='best')
plt.grid(True, alpha=0.2)

scatter_path = os.path.join('plots', '16_spotify_playlists.png')
plt.savefig(scatter_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"Spotify playlist plot saved as '{scatter_path}'")
print("\nProgram finished successfully!")
