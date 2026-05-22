# 30 Programs to Master Clustering 🤖📊

Welcome to the ultimate practical guide to mastering clustering algorithms! This repository contains a curated collection of 30 Python programs and real-world projects designed to take you from a complete beginner to an expert in unsupervised machine learning.

Through these hands-on scripts, you will explore popular clustering techniques like **K-Means**, **Hierarchical Clustering**, and **DBSCAN**, applied across diverse domains including customer segmentation, finance, health, and education.

---

## 🚀 Repository Overview

This repository is structured into foundational scripts, structured algorithmic progressions, and visual output tracking to give you a holistic understanding of data grouping mechanics.

### Key Concepts Covered
* **Algorithms:** K-Means, Agglomerative Hierarchical Clustering, DBSCAN.
* **Evaluation Metrics:** Elbow Method, Silhouette Scores, Dendrogram analysis.
* **Core Workflows:** Missing value handling, outlier detection, feature scaling, and 3D data visualization.

---

## 📂 File Directory & Roadmap

### 🔧 Foundational & Utility Scripts
These scripts cover core clustering concepts, evaluation techniques, and basic dataset implementations:
* `customer_segemntayion.py` / `grouping.py` — Introduction to customer grouping strategies.
* `different_K.py` / `elbow_method.py` — Finding the optimal number of clusters ($K$).
* `hierarical_clustering.py` — Understanding linkage and tree-based structures.
* `outliners.py` — Managing and isolating anomalies within clusters.
* `perforamce_clustering.py` — Measuring cluster cohesion and separation.
* `IRISDATASET.py` / `using_mean.py` — Classic baseline data clustering walk-throughs.
* `mini_project.py` — A consolidated mid-way capstone task.

### 📈 Step-by-Step Master Projects (`01` to `20`)
A progressive series of 20 targeted implementations tackling distinct real-world datasets:

| ID | Script Name | Domain Focus / Use Case |
| :--- | :--- | :--- |
| **01** | `01_customer_rfm_kmeans.py` | Recency, Frequency, Monetary (RFM) Segmentation |
| **02** | `02_student_marks_kmeans.py` | Academic performance benchmarking via K-Means |
| **03** | `03_customer_spend_hierarchical.py`| Shopping spend pattern mapping using Hierarchical trees |
| **04** | `04_iris_kmeans_vs_hierarchical.py`| Head-to-head algorithm benchmarking |
| **05** | `05_student_performance_dbscan.py` | Density-based analysis for student behavioral tracking |
| **06** | `06_credit_card_spend_outliers.py`| Fraud & anomalous spend detection |
| **07** | `07_mall_customers_kmeans.py` | Traditional marketing and retail store analytics |
| **08** | `08_student_marks_hierarchical.py`| Nested groupings of student assessment scores |
| **09** | `09_wholesale_customers_kmeans.py` | B2B purchasing channel segmentation |
| **10** | `10_wine_quality_kmeans.py` | Chemical property groupings for quality tiering |
| **11** | `11_telecom_churn_segmentation.py` | User behavior grouping for proactive churn prevention |
| **12** | `12_student_attendance_vs_marks.py`| Correlating engagement metrics with performance |
| **13** | `13_product_text_clustering.py` | Natural Language Processing (NLP) text feature clustering |
| **14** | `14_vehicle_specs_hierarchical.py`| Structural profiling of automotive specifications |
| **15** | `15_housing_geo_kmeans.py` | Spatial and geographic real-estate clustering |
| **16** | `16_spotify_songs_kmeans.py` | Audio feature grouping for playlist generation |
| **17** | `17_employee_performance_kmeans.py`| HR analytics and talent matrix tiering |
| **18** | `18_bank_marketing_profiles.py` | Target group profiling for financial campaigns |
| **19** | `19_diabetes_patients_kmeans.py` | Clinical healthcare patient cohort identification |
| **20** | `20_online_course_engagement.py` | EdTech user interactions and drop-out profiling |

### 📊 Visualizations & Output Artifacts
The repository stores automatically generated plots to help visualize algorithmic results:
* `01_customer_segments_3d.png` & `01_elbow_rfm.png`
* `02_elbow_student_marks.png` & `02_student_clusters.png`
* `03_dendrogram.png` & `03_hierarchical_shopper_scatter.png`
* `04_kmeans_vs_hierarchical.png`
* `05_dbscan_student_performance.png`

---

## 🛠️ Getting Started

### Prerequisites
Ensure you have Python 3.8+ installed along with the following primary machine learning and visualization libraries:

```bash
pip install numpy pandas scikit-learn matplotlib seaborn
