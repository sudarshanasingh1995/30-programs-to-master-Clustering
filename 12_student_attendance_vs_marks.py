"""
12_student_attendance_vs_marks.py
---------------------------------
Concept: Segmenting students by attendance rate vs exam marks.
Algorithm: K-Means Clustering + Outlier Removal (IQR)
Aesthetics: Clear plot showing the relationship between attending classes and grades.

This program:
1. Simulates realistic student data (Attendance % vs. Average Marks %).
2. Detects and removes outliers (e.g. students who attend 10% but get 99% - geniuses, or attend 99% but get 10%).
3. Performs standardizing and applies the K-Means Elbow method.
4. Segments students into 3 clusters: "Disengaged Learners", "Consistent Achievers", and "Struggling but Attending".
5. Saves the final classification plot to the plots directory.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Ensure plots folder exists
os.makedirs('plots', exist_ok=True)

print("--- Step 1: Simulating Attendance vs. Marks ---")
np.random.seed(5)

# Group A: Good attendance, good marks (75-98% attendance, 70-95% marks)
att_a = np.random.normal(loc=88, scale=5, size=80)
marks_a = att_a * 0.9 + np.random.normal(loc=5, scale=4, size=80)

# Group B: Poor attendance, lower marks (40-70% attendance, 35-65% marks)
att_b = np.random.normal(loc=55, scale=7, size=60)
marks_b = att_b * 0.8 + np.random.normal(loc=0, scale=6, size=60)

# Add outlier points
outlier_att = np.array([12, 18, 98, 95])
outlier_marks = np.array([92, 88, 15, 20])

# Concatenate all points and clip to [0, 100]
attendance = np.clip(np.concatenate([att_a, att_b, outlier_att]), 0, 100)
marks = np.clip(np.concatenate([marks_a, marks_b, outlier_marks]), 0, 100)

df = pd.DataFrame({
    'StudentID': range(1, len(marks) + 1),
    'Attendance_Rate': attendance,
    'Average_Marks': marks
})

print(f"Total simulated students: {len(df)}")
print(df.tail(10))

print("\n--- Step 2: Removing Outliers (IQR Method) ---")
cleaned_df = df.copy()
for col in ['Attendance_Rate', 'Average_Marks']:
    Q1 = cleaned_df[col].quantile(0.25)
    Q3 = cleaned_df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    cleaned_df = cleaned_df[(cleaned_df[col] >= lower_bound) & (cleaned_df[col] <= upper_bound)]

print(f"Cleaned dataset: {len(cleaned_df)} students (Removed {len(df) - len(cleaned_df)} outliers)")

print("\n--- Step 3: Scaling and Elbow Analysis ---")
X = cleaned_df[['Attendance_Rate', 'Average_Marks']].values
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

wcss = []
k_range = range(1, 8)
for k in k_range:
    kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

plt.figure(figsize=(7, 4.5))
plt.plot(k_range, wcss, marker='s', color='#ff5722')
plt.title('Elbow Plot: Student Attendance vs Marks', fontsize=12, fontweight='bold')
plt.xlabel('Number of Clusters (K)')
plt.ylabel('WCSS (Inertia)')
plt.grid(True, alpha=0.2)

elbow_path = os.path.join('plots', '12_student_attendance_elbow.png')
plt.savefig(elbow_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"Elbow plot saved as '{elbow_path}'")

print("\n--- Step 4: Fitting K-Means (K=3) and Visualizing ---")
kmeans = KMeans(n_clusters=3, init='k-means++', random_state=42, n_init=10)
cleaned_df['Cluster'] = kmeans.fit_predict(X_scaled)

# Profiles mapping
summary = cleaned_df.groupby('Cluster')[['Attendance_Rate', 'Average_Marks']].mean()
print("\nAverage Attendance & Marks per Cluster:")
print(summary)

plt.figure(figsize=(8, 6))
colors = ['#2980b9', '#27ae60', '#d35400']
labels = ['Consistent Achievers (Good attendance, High marks)',
          'Struggling but Present (Regular attendance, Lower marks)',
          'Disengaged Learners (Poor attendance, Low marks)']

for i in range(3):
    cluster_pts = cleaned_df[cleaned_df['Cluster'] == i]
    plt.scatter(
        cluster_pts['Attendance_Rate'],
        cluster_pts['Average_Marks'],
        s=55,
        c=colors[i],
        label=labels[i],
        alpha=0.8,
        edgecolors='k',
        linewidth=0.5
    )

plt.title('Student Groupings (Attendance vs. Average Marks)', fontsize=13, fontweight='bold')
plt.xlabel('Attendance Rate (%)', fontsize=11)
plt.ylabel('Average Marks (%)', fontsize=11)
plt.xlim(0, 105)
plt.ylim(0, 105)
plt.legend(loc='best')
plt.grid(True, alpha=0.2)

scatter_path = os.path.join('plots', '12_student_attendance_clusters.png')
plt.savefig(scatter_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"Student attendance clusters plot saved as '{scatter_path}'")
print("\nProgram finished successfully!")
