"""
19_diabetes_patients_kmeans.py
------------------------------
Concept: Clinical Patient Segmentation (Diabetes Health Metrics).
Algorithm: K-Means Clustering + Standardization
Aesthetics: Beginner-friendly explanation of patient sub-groups, saving scatter plot.

This program:
1. Simulates medical diagnostic data (Age vs. BMI) representing patients evaluated for diabetes.
2. Normalizes features.
3. Finds the optimal K using the Elbow method.
4. Segments patients into 3 groups (e.g. Young Healthy BMI, High Risk Obese, Senior Mid-BMI).
5. Compares clusters and saves the final diagnostic group plot.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Ensure plots folder exists
os.makedirs('plots', exist_ok=True)

print("--- Step 1: Simulating Patient BMI and Age ---")
np.random.seed(44)

# 180 patients:
# Group 1: Young, lower BMI (Age: 20-35, BMI: 18-26) - 60 patients
age_1 = np.random.normal(loc=26, scale=4, size=60)
bmi_1 = np.random.normal(loc=22.5, scale=2, size=60)

# Group 2: Middle-aged/Older, obese/high-risk (Age: 40-65, BMI: 30-45) - 70 patients
age_2 = np.random.normal(loc=52, scale=6, size=70)
bmi_2 = np.random.normal(loc=35.0, scale=3.5, size=70)

# Group 3: Young/Middle-aged, high BMI (Age: 25-45, BMI: 32-42) - 50 patients
age_3 = np.random.normal(loc=34, scale=5, size=50)
bmi_3 = np.random.normal(loc=36.0, scale=3, size=50)

# Combine and clip to logical bounds
age = np.clip(np.concatenate([age_1, age_2, age_3]), 18, 85)
bmi = np.clip(np.concatenate([bmi_1, bmi_2, bmi_3]), 15, 60)

df = pd.DataFrame({
    'PatientID': range(1, len(age) + 1),
    'Age': np.round(age),
    'BMI': np.round(bmi, 1)
})

print(df.head())
X = df[['Age', 'BMI']].values

print("\n--- Step 2: Normalizing Health Metrics ---")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("\n--- Step 3: Running Elbow Method ---")
wcss = []
k_range = range(1, 8)
for k in k_range:
    kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

plt.figure(figsize=(7, 4.5))
plt.plot(k_range, wcss, marker='o', color='#e91e63')
plt.title('Elbow Plot: Patient Health Segments', fontsize=12, fontweight='bold')
plt.xlabel('Number of Clusters (K)')
plt.ylabel('WCSS (Inertia)')
plt.grid(True, alpha=0.2)

elbow_path = os.path.join('plots', '19_diabetes_elbow.png')
plt.savefig(elbow_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"Elbow plot saved as '{elbow_path}'")

print("\n--- Step 4: Fitting K-Means (K=3) ---")
kmeans = KMeans(n_clusters=3, init='k-means++', random_state=42, n_init=10)
df['Health_Cluster'] = kmeans.fit_predict(X_scaled)

# Summary
summary = df.groupby('Health_Cluster')[['Age', 'BMI']].mean()
print("\nAverage Medical Profile per Patient Cluster:")
print(summary)

print("\n--- Step 5: Visualizing Patient Clusters ---")
plt.figure(figsize=(8, 6))

colors = ['#4caf50', '#f44336', '#ffeb3b']
labels = ['Low Risk Patients (Young, Normal BMI)', 
          'High Risk Patients (Older, Obese)', 
          'Emerging Risk Patients (Young/Mid-Aged, Obese)']

# Map clusters based on centroids to correspond correctly to labels
for i in range(3):
    cluster_pts = df[df['Health_Cluster'] == i]
    plt.scatter(
        cluster_pts['Age'],
        cluster_pts['BMI'],
        s=55,
        c=colors[i],
        label=labels[i],
        alpha=0.8,
        edgecolors='k',
        linewidth=0.5
    )

# Centroids
centroids_scaled = kmeans.cluster_centers_
centroids_original = scaler.inverse_transform(centroids_scaled)
plt.scatter(
    centroids_original[:, 0],
    centroids_original[:, 1],
    s=180,
    c='cyan',
    marker='s',
    edgecolors='black',
    linewidth=1.2,
    label='Cluster Centers'
)

plt.title('Patient Health Segmentation (Age vs. BMI)', fontsize=13, fontweight='bold')
plt.xlabel('Age (Years)', fontsize=11)
plt.ylabel('Body Mass Index (BMI)', fontsize=11)
plt.legend(loc='best')
plt.grid(True, alpha=0.2)

scatter_path = os.path.join('plots', '19_diabetes_clusters.png')
plt.savefig(scatter_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"Patient clusters plot saved as '{scatter_path}'")
print("\nProgram finished successfully!")
