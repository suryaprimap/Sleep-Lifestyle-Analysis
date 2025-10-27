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


We then try to find the average for each of the clusters to find matching candidates to flag

| Cluster | Profile | Strategic Insight |
|--------|--------|------------------|
| **0** | **Well-Rested & Active**<br>• Sleep: 7.97 hrs<br>• Stress: 3.45/10<br>• Steps: 6,867 | ✅ **Peer Mentor Potential**: Recruit as wellness ambassadors to lead sleep hygiene workshops. |
| **1** | **Sleep-Deprived & High Stress**<br>• Sleep: 6.06 hrs<br>• Stress: **8.0/10**<br>• Steps: **10,000** | 🚨 **High-Risk Alert**: Flag for immediate counseling—even high activity doesn’t offset extreme stress. |
| **2** | **Moderate Lifestyle**<br>• Sleep: 6.50 hrs<br>• Stress: 6.13/10<br>• Steps: 5,546 | ⚠️ **Preventive Nudges**: Largest group; needs small behavioral prompts before burnout. |

### Critical Finding:
> **Stress—not sleep duration—is the strongest predictor of poor outcomes**. Students walking 10,000 steps but under extreme stress still suffer from insomnia and sleep apnea.


| Metric | Result | Interpretation |
|-------|--------|----------------|
| **Silhouette Score** | 0.60 | Strong cluster separation (≥0.5 = good) |
| **Elbow Method** | Clear inflection at k=3 | Optimal trade-off between simplicity and fit |
| **PCA Variance** | 84.3% (PC1 + PC2) | Reliable 2D visualization |
| **Cluster Cohesion** | Highest in "Well-Rested" group | Most distinct and actionable segment |

> ✅ **Conclusion**: Clusters are **interpretable, stable, and behaviorally meaningful**.

## 🛠️ Technical Approach

- **Language**: Python (modular, production-ready structure)
- **Clustering**: K-Means (k=3 via Elbow Method + Silhouette Analysis)
- **Preprocessing**: StandardScaler, missing value handling, deduplication
- **Evaluation**: Silhouette score, PCA projection, cluster profiling
- **Output**: Final dataset with cluster labels & human-readable profiles

## 📁 Project Structure
```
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
```
## ▶️ Run the Project

```bash
# 1. Clone & install
git clone https://github.com/your-username/sleep-lifestyle-clustering.git
cd sleep-lifestyle-clustering
pip install -r requirements.txt

# 2. Run analysis
python main.py
```
