# Sleep & Lifestyle Clustering for Student Wellness

![PCA Clustering Visualization](outputs/figures/pca_clusters.png)

> **A Data Science Project for University Health Intervention**  
> _TFB2063 – Data Science Group Assignment | May 2025_

## 🎯 Objective

Sleep quality critically impacts students' academic performance, mental health, and well-being. However, universities often lack tools to **identify at-risk students** based on lifestyle patterns.

This project applies **unsupervised machine learning (K-Means clustering)** to segment individuals into interpretable sleep-lifestyle profiles. Although the public dataset does not explicitly label any respondents as "students," it includes professionals (e.g., doctors, nurses, engineers) exhibiting **student-like stress and sleep behaviors**. We treat this cohort as a **realistic proxy** to simulate how a university wellness system could operate.

## 🔍 Key Findings

Using 6 key features (`Sleep Duration`, `Quality of Sleep`, `Physical Activity Level`, `Stress Level`, `Heart Rate`, `Daily Steps`), we identified **3 distinct clusters**:

| Cluster | Profile                          | Characteristics                                                                                                                        |
| ------- | -------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------- |
| **0**   | **Well-Rested & Active**         | High sleep quality (7–9), low stress (3–5), high activity, consistent steps. Often older nurses/doctors with disciplined routines.     |
| **1**   | **Sleep-Deprived & High Stress** | Moderate sleep (5.9–6.2), high stress (8), very high daily steps (10,000), elevated heart rate. Primarily nurses in high-demand roles. |
| **2**   | **Moderate Lifestyle**           | Mixed patterns—moderate sleep (6–6.8), medium stress (6–7), inconsistent activity. Includes teachers, salespeople, and accountants.    |

✅ **Silhouette Score**: 0.60 → **well-separated clusters**  
✅ **PCA Explained Variance**: 84.3% in 2D → reliable visualization

> 💡 **Insight**: Even without explicit "student" labels, the data reveals **high-risk profiles** (Cluster 1) that mirror known student wellness challenges—making this model directly applicable to campus health programs.

## 🛠️ Technical Approach

- **Language**: Python (modular, production-ready structure)
- **Clustering**: K-Means (k=3 via Elbow Method + Silhouette Analysis)
- **Preprocessing**: StandardScaler, missing value handling, deduplication
- **Evaluation**: Silhouette score, PCA projection, cluster profiling
- **Output**: Final dataset with cluster labels & human-readable profiles

## 📁 Project Structure

profile
Qwen3-Max
Here’s a polished, professional README.md for your GitHub portfolio that includes:

A clear project overview aligned with your assignment
Visuals (with placeholder for your PCA plot)
Final insights from your clustered data
Deployment vision
Academic integrity note about the dataset
✅ README.md
markdown

1
2
3
4
5
6
7
8
9
10
11
12
13
14
15
16
17
18
19
20
21
22
23
24
25
26
27
28
29
30
31
32
33
34
35
36
37
38
⌄
⌄
⌄
⌄
⌄
⌄
⌄

# Sleep & Lifestyle Clustering for Student Wellness

![PCA Clustering Visualization](outputs/figures/pca_clusters.png)

> **A Data Science Project for University Health Intervention**  
> _TFB2063 – Data Science Group Assignment | May 2025_

## 🎯 Objective

Sleep quality critically impacts students' academic performance, mental health, and well-being. However, universities often lack tools to **identify at-risk students** based on lifestyle patterns.

This project applies **unsupervised machine learning (K-Means clustering)** to segment individuals into interpretable sleep-lifestyle profiles. Although the public dataset does not explicitly label any respondents as "students," it includes professionals (e.g., doctors, nurses, engineers) exhibiting **student-like stress and sleep behaviors**. We treat this cohort as a **realistic proxy** to simulate how a university wellness system could operate.

## 🔍 Key Findings

Using 6 key features (`Sleep Duration`, `Quality of Sleep`, `Physical Activity Level`, `Stress Level`, `Heart Rate`, `Daily Steps`), we identified **3 distinct clusters**:

| Cluster | Profile                          | Characteristics                                                                                                                        |
| ------- | -------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------- |
| **0**   | **Well-Rested & Active**         | High sleep quality (7–9), low stress (3–5), high activity, consistent steps. Often older nurses/doctors with disciplined routines.     |
| **1**   | **Sleep-Deprived & High Stress** | Moderate sleep (5.9–6.2), high stress (8), very high daily steps (10,000), elevated heart rate. Primarily nurses in high-demand roles. |
| **2**   | **Moderate Lifestyle**           | Mixed patterns—moderate sleep (6–6.8), medium stress (6–7), inconsistent activity. Includes teachers, salespeople, and accountants.    |

✅ **Silhouette Score**: 0.60 → **well-separated clusters**  
✅ **PCA Explained Variance**: 84.3% in 2D → reliable visualization

> 💡 **Insight**: Even without explicit "student" labels, the data reveals **high-risk profiles** (Cluster 1) that mirror known student wellness challenges—making this model directly applicable to campus health programs.

## 🛠️ Technical Approach

- **Language**: Python (modular, production-ready structure)
- **Clustering**: K-Means (k=3 via Elbow Method + Silhouette Analysis)
- **Preprocessing**: StandardScaler, missing value handling, deduplication
- **Evaluation**: Silhouette score, PCA projection, cluster profiling
- **Output**: Final dataset with cluster labels & human-readable profiles

## 📁 Project Structure

sleep-lifestyle-clustering/
├── data/
│ └── Sleep_health_and_lifestyle_dataset.csv
├── src/
│ ├── load_and_clean.py
│ ├── cluster_analysis.py
│ ├── visualize.py
│ └── supervised_model.py # (Optional: Sleep Disorder Classifier)
├── outputs/
│ ├── final_clustered_dataset.csv
│ ├── cluster_summary.csv
│ └── figures/
│ ├── elbow_silhouette.png
│ └── pca_clusters.png
└── main.py

## ▶️ Run the Project

```bash
# 1. Clone & install
git clone https://github.com/your-username/sleep-lifestyle-clustering.git
cd sleep-lifestyle-clustering
pip install -r requirements.txt

# 2. Run analysis
python main.py
```
