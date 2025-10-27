import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

def select_and_scale_features(df: pd.DataFrame, feature_cols: list) -> tuple:
    """Select features and return scaled array + scaler."""
    X = df[feature_cols].copy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled, scaler

def find_optimal_clusters(X_scaled: np.ndarray, k_range=range(2, 10)) -> dict:
    """Compute inertia and silhouette scores for k in k_range."""
    inertias = []
    silhouettes = []
    for k in k_range:
        kmeans = KMeans(n_clusters=k, n_init=25, random_state=42)
        labels = kmeans.fit_predict(X_scaled)
        inertias.append(kmeans.inertia_)
        silhouettes.append(silhouette_score(X_scaled, labels))
    return {
        'k_values': list(k_range),
        'inertias': inertias,
        'silhouettes': silhouettes
    }

def apply_kmeans(X_scaled: np.ndarray, k: int = 3) -> tuple:
    """Fit KMeans and return model, labels, and silhouette score."""
    kmeans = KMeans(n_clusters=k, n_init=25, random_state=42)
    labels = kmeans.fit_predict(X_scaled)
    sil_score = silhouette_score(X_scaled, labels)
    return kmeans, labels, sil_score

def generate_cluster_summary(df: pd.DataFrame, labels: np.ndarray, feature_cols: list) -> pd.DataFrame:
    """Return mean values per cluster for interpretation."""
    df_temp = df.copy()
    df_temp['Cluster'] = labels
    summary = df_temp.groupby('Cluster')[feature_cols].mean()
    return summary

def reduce_with_pca(X_scaled: np.ndarray, n_components: int = 2) -> tuple:
    """Apply PCA and return transformed data + explained variance."""
    pca = PCA(n_components=n_components)
    X_pca = pca.fit_transform(X_scaled)
    return X_pca, pca.explained_variance_ratio_