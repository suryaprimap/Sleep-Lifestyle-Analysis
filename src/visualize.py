import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import os

def plot_elbow_and_silhouette(k_vals, inertias, silhouettes, optimal_k=3, save_path=None):
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(k_vals, inertias, 'bo-')
    plt.axvline(x=optimal_k, color='red', linestyle='--', label=f'k={optimal_k}')
    plt.xlabel('Number of Clusters (k)')
    plt.ylabel('WCSS (Inertia)')
    plt.title('Elbow Method')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(k_vals, silhouettes, 'go-')
    plt.axvline(x=optimal_k, color='red', linestyle='--', label=f'k={optimal_k}')
    plt.xlabel('Number of Clusters (k)')
    plt.ylabel('Silhouette Score')
    plt.title('Silhouette Analysis')
    plt.legend()
    
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150)
    plt.show()

def plot_pca_clusters(X_pca, labels, cluster_names, explained_var, save_path=None):
    pca_df = pd.DataFrame(X_pca, columns=['PC1', 'PC2'])
    pca_df['Cluster'] = labels
    pca_df['Label'] = pca_df['Cluster'].map(cluster_names)
    
    plt.figure(figsize=(10, 7))
    sns.scatterplot(
        data=pca_df,
        x='PC1', y='PC2',
        hue='Label',
        palette='Set2',
        s=100,
        alpha=0.8
    )
    plt.title(f'K-Means Clusters (k={len(cluster_names)}) – PCA Projection\n'
              f'Explained Variance: {explained_var.sum():.1%}')
    plt.xlabel(f'PC1 ({explained_var[0]:.1%})')
    plt.ylabel(f'PC2 ({explained_var[1]:.1%})')
    plt.grid(True, linestyle='--', alpha=0.5)
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150)
    plt.show()