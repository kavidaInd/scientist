import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from sklearn.decomposition import PCA
from scipy.cluster.hierarchy import dendrogram, linkage
import plotly.graph_objects as go
import plotly.express as px
import logging

from ..error_handling.exceptions import AnalysisError
from ..utils.logging import PerformanceLogger
from ..error_handling.exceptions import handle_analysis_exception

logger = logging.getLogger(__name__)


class ClusteringAnalyzer:
    """Comprehensive clustering analysis with multiple algorithms."""

    def __init__(self):
        self.clustering_models = {}
        self.analysis_history = []

    @handle_analysis_exception
    def kmeans_clustering(
            self,
            df: pd.DataFrame,
            columns: List[str],
            n_clusters: int = 3,
            **kwargs
    ) -> Dict[str, Any]:
        """
        Perform K-means clustering.

        Args:
            df: Input DataFrame
            columns: Columns to use for clustering
            n_clusters: Number of clusters
            **kwargs: Additional K-means parameters

        Returns:
            Dictionary with clustering results
        """
        with PerformanceLogger("K-means clustering", logger):
            # Prepare data
            cluster_data = df[columns].dropna()

            if len(cluster_data) < n_clusters:
                raise AnalysisError("Insufficient data points for clustering")

            # Standardize data
            scaler = StandardScaler()
            scaled_data = scaler.fit_transform(cluster_data)

            # Perform K-means clustering
            kmeans = KMeans(n_clusters=n_clusters, random_state=42, **kwargs)
            labels = kmeans.fit_predict(scaled_data)

            # Calculate cluster metrics
            silhouette_avg = silhouette_score(scaled_data, labels)
            calinski_harabasz = calinski_harabasz_score(scaled_data, labels)
            davies_bouldin = davies_bouldin_score(scaled_data, labels)

            # Create results
            results = {
                'method': 'kmeans',
                'n_clusters': n_clusters,
                'labels': labels,
                'cluster_centers': kmeans.cluster_centers_,
                'inertia': kmeans.inertia_,
                'metrics': {
                    'silhouette_score': silhouette_avg,
                    'calinski_harabasz_score': calinski_harabasz,
                    'davies_bouldin_score': davies_bouldin
                },
                'cluster_sizes': pd.Series(labels).value_counts().to_dict(),
                'model': kmeans,
                'scaler': scaler
            }

            # Store model
            model_key = f"kmeans_{n_clusters}_clusters"
            self.clustering_models[model_key] = results['model']

            logger.info(f"K-means clustering completed: {n_clusters} clusters identified")

            return results

    @handle_analysis_exception
    def dbscan_clustering(
            self,
            df: pd.DataFrame,
            columns: List[str],
            eps: float = 0.5,
            min_samples: int = 5,
            **kwargs
    ) -> Dict[str, Any]:
        """
        Perform DBSCAN clustering.

        Args:
            df: Input DataFrame
            columns: Columns to use for clustering
            eps: Maximum distance between points
            min_samples: Minimum points in a neighborhood
            **kwargs: Additional DBSCAN parameters

        Returns:
            Dictionary with clustering results
        """
        with PerformanceLogger("DBSCAN clustering", logger):
            # Prepare data
            cluster_data = df[columns].dropna()

            # Standardize data
            scaler = StandardScaler()
            scaled_data = scaler.fit_transform(cluster_data)

            # Perform DBSCAN clustering
            dbscan = DBSCAN(eps=eps, min_samples=min_samples, **kwargs)
            labels = dbscan.fit_predict(scaled_data)

            # Calculate cluster information
            n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
            n_noise = list(labels).count(-1)

            # Calculate metrics (if more than 1 cluster)
            if n_clusters > 1:
                silhouette_avg = silhouette_score(scaled_data, labels)
                calinski_harabasz = calinski_harabasz_score(scaled_data, labels)
                davies_bouldin = davies_bouldin_score(scaled_data, labels)
            else:
                silhouette_avg = calinski_harabasz = davies_bouldin = np.nan

            # Create results
            results = {
                'method': 'dbscan',
                'n_clusters': n_clusters,
                'n_noise': n_noise,
                'labels': labels,
                'core_sample_indices': dbscan.core_sample_indices_,
                'metrics': {
                    'silhouette_score': silhouette_avg,
                    'calinski_harabasz_score': calinski_harabasz,
                    'davies_bouldin_score': davies_bouldin
                },
                'cluster_sizes': pd.Series(labels).value_counts().to_dict(),
                'model': dbscan,
                'scaler': scaler
            }

            logger.info(f"DBSCAN clustering completed: {n_clusters} clusters, {n_noise} noise points")

            return results

    @handle_analysis_exception
    def hierarchical_clustering(
            self,
            df: pd.DataFrame,
            columns: List[str],
            n_clusters: int = 3,
            linkage_method: str = 'ward',
            **kwargs
    ) -> Dict[str, Any]:
        """
        Perform hierarchical clustering.

        Args:
            df: Input DataFrame
            columns: Columns to use for clustering
            n_clusters: Number of clusters
            linkage_method: Linkage method ('ward', 'complete', 'average', 'single')
            **kwargs: Additional parameters

        Returns:
            Dictionary with clustering results
        """
        with PerformanceLogger("hierarchical clustering", logger):
            # Prepare data
            cluster_data = df[columns].dropna()

            # Standardize data
            scaler = StandardScaler()
            scaled_data = scaler.fit_transform(cluster_data)

            # Perform hierarchical clustering
            hierarchical = AgglomerativeClustering(
                n_clusters=n_clusters,
                linkage=linkage_method,
                **kwargs
            )
            labels = hierarchical.fit_predict(scaled_data)

            # Calculate linkage matrix for dendrogram
            linkage_matrix = linkage(scaled_data, method=linkage_method)

            # Calculate metrics
            silhouette_avg = silhouette_score(scaled_data, labels)
            calinski_harabasz = calinski_harabasz_score(scaled_data, labels)
            davies_bouldin = davies_bouldin_score(scaled_data, labels)

            # Create results
            results = {
                'method': 'hierarchical',
                'n_clusters': n_clusters,
                'linkage_method': linkage_method,
                'labels': labels,
                'linkage_matrix': linkage_matrix,
                'metrics': {
                    'silhouette_score': silhouette_avg,
                    'calinski_harabasz_score': calinski_harabasz,
                    'davies_bouldin_score': davies_bouldin
                },
                'cluster_sizes': pd.Series(labels).value_counts().to_dict(),
                'model': hierarchical,
                'scaler': scaler
            }

            logger.info(f"Hierarchical clustering completed: {n_clusters} clusters identified")

            return results

    @handle_analysis_exception
    def gaussian_mixture(
            self,
            df: pd.DataFrame,
            columns: List[str],
            n_components: int = 3,
            covariance_type: str = 'full',
            **kwargs
    ) -> Dict[str, Any]:
        """
        Perform Gaussian Mixture Model clustering.

        Args:
            df: Input DataFrame
            columns: Columns to use for clustering
            n_components: Number of mixture components
            covariance_type: Type of covariance parameters
            **kwargs: Additional GMM parameters

        Returns:
            Dictionary with clustering results
        """
        with PerformanceLogger("Gaussian mixture clustering", logger):
            # Prepare data
            cluster_data = df[columns].dropna()

            # Standardize data
            scaler = StandardScaler()
            scaled_data = scaler.fit_transform(cluster_data)

            # Perform GMM clustering
            gmm = GaussianMixture(
                n_components=n_components,
                covariance_type=covariance_type,
                random_state=42,
                **kwargs
            )
            labels = gmm.fit_predict(scaled_data)
            probabilities = gmm.predict_proba(scaled_data)

            # Calculate metrics
            silhouette_avg = silhouette_score(scaled_data, labels)
            calinski_harabasz = calinski_harabasz_score(scaled_data, labels)
            davies_bouldin = davies_bouldin_score(scaled_data, labels)

            # Calculate BIC and AIC for model selection
            bic = gmm.bic(scaled_data)
            aic = gmm.aic(scaled_data)

            # Create results
            results = {
                'method': 'gaussian_mixture',
                'n_components': n_components,
                'covariance_type': covariance_type,
                'labels': labels,
                'probabilities': probabilities,
                'weights': gmm.weights_,
                'means': gmm.means_,
                'covariances': gmm.covariances_,
                'metrics': {
                    'silhouette_score': silhouette_avg,
                    'calinski_harabasz_score': calinski_harabasz,
                    'davies_bouldin_score': davies_bouldin,
                    'bic': bic,
                    'aic': aic
                },
                'cluster_sizes': pd.Series(labels).value_counts().to_dict(),
                'model': gmm,
                'scaler': scaler
            }

            logger.info(f"GMM clustering completed: {n_components} components identified")

            return results

    @handle_analysis_exception
    def find_optimal_clusters(
            self,
            df: pd.DataFrame,
            columns: List[str],
            method: str = 'kmeans',
            max_clusters: int = 10,
            **kwargs
    ) -> Dict[str, Any]:
        """
        Find optimal number of clusters using multiple metrics.

        Args:
            df: Input DataFrame
            columns: Columns to use for clustering
            method: Clustering method
            max_clusters: Maximum number of clusters to test
            **kwargs: Additional clustering parameters

        Returns:
            Dictionary with optimal cluster analysis
        """
        with PerformanceLogger("optimal cluster search", logger):
            # Prepare data
            cluster_data = df[columns].dropna()

            if len(cluster_data) < 3:
                raise AnalysisError("Insufficient data for cluster analysis")

            # Standardize data
            scaler = StandardScaler()
            scaled_data = scaler.fit_transform(cluster_data)

            # Test different numbers of clusters
            cluster_range = range(2, min(max_clusters + 1, len(cluster_data)))
            metrics_data = []

            for n_clusters in cluster_range:
                try:
                    if method == 'kmeans':
                        clusterer = KMeans(n_clusters=n_clusters, random_state=42, **kwargs)
                    elif method == 'hierarchical':
                        clusterer = AgglomerativeClustering(n_clusters=n_clusters, **kwargs)
                    elif method == 'gaussian_mixture':
                        clusterer = GaussianMixture(n_components=n_clusters, random_state=42, **kwargs)
                    else:
                        continue

                    labels = clusterer.fit_predict(scaled_data)

                    # Calculate metrics
                    if len(set(labels)) > 1:
                        silhouette_avg = silhouette_score(scaled_data, labels)
                        calinski_harabasz = calinski_harabasz_score(scaled_data, labels)
                        davies_bouldin = davies_bouldin_score(scaled_data, labels)
                    else:
                        silhouette_avg = calinski_harabasz = davies_bouldin = np.nan

                    # For K-means, get inertia
                    inertia = getattr(clusterer, 'inertia_', np.nan)

                    # For GMM, get BIC and AIC
                    bic = getattr(clusterer, 'bic_', np.nan)(scaled_data) if hasattr(clusterer, 'bic_') else np.nan
                    aic = getattr(clusterer, 'aic_', np.nan)(scaled_data) if hasattr(clusterer, 'aic_') else np.nan

                    metrics_data.append({
                        'n_clusters': n_clusters,
                        'silhouette_score': silhouette_avg,
                        'calinski_harabasz_score': calinski_harabasz,
                        'davies_bouldin_score': davies_bouldin,
                        'inertia': inertia,
                        'bic': bic,
                        'aic': aic
                    })

                except Exception as e:
                    logger.warning(f"Failed to cluster with {n_clusters} clusters: {str(e)}")
                    continue

            if not metrics_data:
                raise AnalysisError("No valid cluster configurations found")

            metrics_df = pd.DataFrame(metrics_data)

            # Find optimal number of clusters based on silhouette score
            optimal_silhouette = metrics_df.loc[metrics_df['silhouette_score'].idxmax()]

            results = {
                'method': method,
                'metrics_df': metrics_df,
                'optimal_clusters': int(optimal_silhouette['n_clusters']),
                'optimal_silhouette': optimal_silhouette['silhouette_score'],
                'recommendation': f"Optimal number of clusters: {int(optimal_silhouette['n_clusters'])}"
            }

            logger.info(f"Optimal cluster analysis completed: {results['optimal_clusters']} clusters recommended")

            return results

    @handle_analysis_exception
    def cluster_characterization(
            self,
            df: pd.DataFrame,
            clustering_results: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Characterize clusters based on original features.

        Args:
            df: Original DataFrame
            clustering_results: Results from clustering analysis

        Returns:
            Dictionary with cluster characterization
        """
        with PerformanceLogger("cluster characterization", logger):
            # Add cluster labels to original data
            cluster_data = df.copy()
            cluster_data['cluster'] = clustering_results['labels']

            # Get numeric columns for characterization
            numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()

            # Calculate cluster statistics
            cluster_stats = cluster_data.groupby('cluster')[numeric_columns].agg([
                'mean', 'std', 'count'
            ]).round(4)

            # Calculate feature importance for clustering (ANOVA F-value)
            from sklearn.feature_selection import f_classif

            X = cluster_data[numeric_columns].fillna(0)
            y = cluster_data['cluster']

            f_values, p_values = f_classif(X, y)
            feature_importance = pd.DataFrame({
                'feature': numeric_columns,
                'f_value': f_values,
                'p_value': p_values
            }).sort_values('f_value', ascending=False)

            # Create cluster profiles
            cluster_profiles = {}
            for cluster_id in cluster_data['cluster'].unique():
                cluster_subset = cluster_data[cluster_data['cluster'] == cluster_id]
                profile = {
                    'size': len(cluster_subset),
                    'percentage': len(cluster_subset) / len(cluster_data) * 100,
                    'feature_means': cluster_subset[numeric_columns].mean().to_dict(),
                    'feature_stds': cluster_subset[numeric_columns].std().to_dict()
                }
                cluster_profiles[cluster_id] = profile

            results = {
                'cluster_stats': cluster_stats,
                'feature_importance': feature_importance,
                'cluster_profiles': cluster_profiles,
                'cluster_data': cluster_data
            }

            logger.info("Cluster characterization completed")

            return results