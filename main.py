import os
import pandas as pd
from src.load_and_clean import load_and_clean_data
from src.cluster_analysis import (
    select_and_scale_features,
    find_optimal_clusters,
    apply_kmeans,
    generate_cluster_summary,
    reduce_with_pca
)
from src.visualize import plot_elbow_and_silhouette, plot_pca_clusters

# NEW: Import supervised learning components
from src.supervised_model import prepare_classification_data, build_classifier_pipeline, save_model_and_report

# Configuration
DATA_PATH = "data/Sleep_health_and_lifestyle_dataset.csv"
OUTPUT_DIR = "outputs"
FEATURES = [
    'Sleep Duration', 'Quality of Sleep', 'Physical Activity Level',
    'Stress Level', 'Heart Rate', 'Daily Steps'
]

CLUSTER_NAMES = {
    0: "Well-Rested & Active",
    1: "Sleep-Deprived & High Stress",
    2: "Moderate Lifestyle"
}

def main():
    # 1. Load & Clean Data
    df = load_and_clean_data(DATA_PATH)
    print(f"✅ Cleaned dataset shape: {df.shape}")

    
    # 2. Unsupervised Clustering
    X_scaled, scaler = select_and_scale_features(df, FEATURES)

    metrics = find_optimal_clusters(X_scaled)
    plot_elbow_and_silhouette(
        metrics['k_values'],
        metrics['inertias'],
        metrics['silhouettes'],
        optimal_k=3,
        save_path=os.path.join(OUTPUT_DIR, "figures", "elbow_silhouette.png")
    )

    kmeans_model, labels, sil_score = apply_kmeans(X_scaled, k=3)
    print(f"✅ Silhouette Score (k=3): {sil_score:.3f}")

    summary = generate_cluster_summary(df, labels, FEATURES)
    summary.to_csv(os.path.join(OUTPUT_DIR, "cluster_summary.csv"))
    print("\nCluster Summary:\n", summary)

    X_pca, explained_var = reduce_with_pca(X_scaled)
    plot_pca_clusters(
        X_pca,
        labels,
        CLUSTER_NAMES,
        explained_var,
        save_path=os.path.join(OUTPUT_DIR, "figures", "pca_clusters.png")
    )

    df_final = df.copy()
    df_final['Cluster'] = labels
    df_final['Cluster_Label'] = df_final['Cluster'].map(CLUSTER_NAMES)
    df_final.to_csv(os.path.join(OUTPUT_DIR, "final_clustered_dataset.csv"), index=False)
    print(f"\n✅ Final clustered dataset saved to {OUTPUT_DIR}/final_clustered_dataset.csv")

    
    # 3. Supervised Classification: Predict Sleep Disorder (Students Only)
    print("\n" + "="*60)
    print("ADDING SUPERVISED CLASSIFICATION: Sleep Disorder Prediction")
    print("="*60)

    # Use the original cleaned df (not scaled) for classification
    df_for_clf = prepare_classification_data(df)

    if len(df_for_clf) < 10:
        print("⚠️ Not enough records for classification. Skipping supervised model.")
    else:
        try:
            pipeline, report, cm, feat_names, importances, label_enc = build_classifier_pipeline(df_for_clf)
            fi_df = save_model_and_report(pipeline, report, feat_names, importances, label_enc, OUTPUT_DIR)
            
            print("\n✅ Sleep Disorder Classifier trained and saved!")
            print("\nTop 5 Predictors of Sleep Disorder:")
            print(fi_df.head())
            
            # Optional: Print classification report summary
            avg_f1 = report['macro avg']['f1-score']
            print(f"\n📊 Macro F1-Score: {avg_f1:.3f}")
        except Exception as e:
            print(f"❌ Error during classification: {e}")

    print("\n🎉 Project complete! All outputs saved to:", OUTPUT_DIR)

if __name__ == "__main__":
    main()