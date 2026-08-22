"""Clustering model methods - 8 algorithms implementing BaseMethod."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from ...common.base_method import BaseMethod, MethodResult, ParameterDef


def _prepare_data(
    df: pd.DataFrame,
    columns: Optional[List[str]] = None,
):
    """Select numeric columns and drop NaN rows."""
    if columns:
        feat_cols = [c for c in columns if c in df.columns]
    else:
        feat_cols = df.select_dtypes(include="number").columns.tolist()
    if not feat_cols:
        raise ValueError("No numeric columns available")
    df_clean = df[feat_cols].dropna()
    return df_clean, feat_cols


def _calc_silhouette(X, labels):
    """Calculate silhouette score if possible (need >= 2 clusters and < n samples clusters)."""
    from sklearn.metrics import silhouette_score
    unique_labels = set(labels)
    unique_labels.discard(-1)  # Remove noise label for DBSCAN/OPTICS
    if len(unique_labels) < 2 or len(unique_labels) >= len(X):
        return None
    return float(silhouette_score(X, labels))


def _build_cluster_result(df_orig, labels, model_name, feat_cols, extra=None):
    metrics = {"n_clusters": len(set(labels) - {-1}), "labels": labels.tolist()}
    sil = _calc_silhouette(df_orig[feat_cols].values, labels)
    if sil is not None:
        metrics["silhouette_score"] = sil
    if extra:
        metrics.update(extra)
    result_df = df_orig.copy()
    result_df["cluster_label"] = labels
    return MethodResult(
        df=result_df, success=True, message=f"{model_name} clustering complete",
        metrics=metrics, details={"n_samples": len(labels), "features": feat_cols},
    )


_STD_PARAMS = [
    ParameterDef(name="columns", type="list", required=False, default=None, description="Column names to use for clustering"),
]


class KMeansMethod(BaseMethod):
    @property
    def name(self): return "kmeans"
    @property
    def description(self): return "K-Means clustering"
    @property
    def category(self): return "clustering"
    @property
    def parameters(self):
        return list(_STD_PARAMS) + [
            ParameterDef(name="n_clusters", type="int", required=False, default=3, description="Number of clusters"),
            ParameterDef(name="random_state", type="int", required=False, default=42, description="Random seed"),
            ParameterDef(name="n_init", type="int", required=False, default=10, description="Number of initializations"),
            ParameterDef(name="max_iter", type="int", required=False, default=300, description="Maximum iterations"),
        ]

    def execute(self, df, **kwargs):
        from sklearn.cluster import KMeans
        from sklearn.preprocessing import StandardScaler
        cols = kwargs.get("columns"); nc = kwargs.get("n_clusters", 3); rs = kwargs.get("random_state", 42)
        ni = kwargs.get("n_init", 10); mi = kwargs.get("max_iter", 300)
        df_clean, feat = _prepare_data(df, cols)
        sx = StandardScaler(); X = sx.fit_transform(df_clean)
        m = KMeans(n_clusters=nc, random_state=rs, n_init=ni, max_iter=mi)
        labels = m.fit_predict(X)
        return _build_cluster_result(df_clean, labels, "kmeans", feat,
            {"inertia": float(m.inertia_), "n_init": ni, "max_iter": mi, "centers": m.cluster_centers_.tolist()})


class MiniBatchKMeansMethod(BaseMethod):
    @property
    def name(self): return "mini_batch_kmeans"
    @property
    def description(self): return "Mini-Batch K-Means clustering"
    @property
    def category(self): return "clustering"
    @property
    def parameters(self):
        return list(_STD_PARAMS) + [
            ParameterDef(name="n_clusters", type="int", required=False, default=3, description="Number of clusters"),
            ParameterDef(name="random_state", type="int", required=False, default=42, description="Random seed"),
            ParameterDef(name="batch_size", type="int", required=False, default=100, description="Batch size"),
        ]

    def execute(self, df, **kwargs):
        from sklearn.cluster import MiniBatchKMeans
        from sklearn.preprocessing import StandardScaler
        cols = kwargs.get("columns"); nc = kwargs.get("n_clusters", 3); rs = kwargs.get("random_state", 42)
        bs = kwargs.get("batch_size", 100)
        df_clean, feat = _prepare_data(df, cols)
        sx = StandardScaler(); X = sx.fit_transform(df_clean)
        m = MiniBatchKMeans(n_clusters=nc, random_state=rs, batch_size=bs)
        labels = m.fit_predict(X)
        return _build_cluster_result(df_clean, labels, "mini_batch_kmeans", feat,
            {"inertia": float(m.inertia_), "batch_size": bs, "centers": m.cluster_centers_.tolist()})


class DbscanMethod(BaseMethod):
    @property
    def name(self): return "dbscan"
    @property
    def description(self): return "DBSCAN density-based clustering"
    @property
    def category(self): return "clustering"
    @property
    def parameters(self):
        return list(_STD_PARAMS) + [
            ParameterDef(name="eps", type="float", required=False, default=0.5, description="Maximum neighborhood distance"),
            ParameterDef(name="min_samples", type="int", required=False, default=5, description="Minimum samples in neighborhood"),
            ParameterDef(name="metric", type="str", required=False, default="euclidean", description="Distance metric"),
        ]

    def execute(self, df, **kwargs):
        from sklearn.cluster import DBSCAN
        from sklearn.preprocessing import StandardScaler
        cols = kwargs.get("columns"); eps = kwargs.get("eps", 0.5); ms = kwargs.get("min_samples", 5)
        metric = kwargs.get("metric", "euclidean")
        df_clean, feat = _prepare_data(df, cols)
        sx = StandardScaler(); X = sx.fit_transform(df_clean)
        m = DBSCAN(eps=eps, min_samples=ms, metric=metric)
        labels = m.fit_predict(X)
        n_noise = int((labels == -1).sum())
        return _build_cluster_result(df_clean, labels, "dbscan", feat,
            {"eps": eps, "min_samples": ms, "metric": metric, "n_noise_points": n_noise})


class HierarchicalMethod(BaseMethod):
    @property
    def name(self): return "hierarchical"
    @property
    def description(self): return "Agglomerative hierarchical clustering"
    @property
    def category(self): return "clustering"
    @property
    def parameters(self):
        return list(_STD_PARAMS) + [
            ParameterDef(name="n_clusters", type="int", required=False, default=3, description="Number of clusters"),
            ParameterDef(name="linkage", type="str", required=False, default="ward", description="Linkage criterion", options=["ward", "complete", "average", "single"]),
        ]

    def execute(self, df, **kwargs):
        from sklearn.cluster import AgglomerativeClustering
        from sklearn.preprocessing import StandardScaler
        cols = kwargs.get("columns"); nc = kwargs.get("n_clusters", 3); linkage = kwargs.get("linkage", "ward")
        df_clean, feat = _prepare_data(df, cols)
        sx = StandardScaler(); X = sx.fit_transform(df_clean)
        m = AgglomerativeClustering(n_clusters=nc, linkage=linkage)
        labels = m.fit_predict(X)
        return _build_cluster_result(df_clean, labels, "hierarchical", feat,
            {"linkage": linkage, "n_clusters": nc})


class GaussianMixtureMethod(BaseMethod):
    @property
    def name(self): return "gaussian_mixture"
    @property
    def description(self): return "Gaussian Mixture Model clustering"
    @property
    def category(self): return "clustering"
    @property
    def parameters(self):
        return list(_STD_PARAMS) + [
            ParameterDef(name="n_components", type="int", required=False, default=3, description="Number of mixture components"),
            ParameterDef(name="covariance_type", type="str", required=False, default="full", description="Covariance type", options=["full", "tied", "diag", "spherical"]),
            ParameterDef(name="random_state", type="int", required=False, default=42, description="Random seed"),
        ]

    def execute(self, df, **kwargs):
        from sklearn.mixture import GaussianMixture
        from sklearn.preprocessing import StandardScaler
        cols = kwargs.get("columns"); nc = kwargs.get("n_components", 3)
        cv = kwargs.get("covariance_type", "full"); rs = kwargs.get("random_state", 42)
        df_clean, feat = _prepare_data(df, cols)
        sx = StandardScaler(); X = sx.fit_transform(df_clean)
        m = GaussianMixture(n_components=nc, covariance_type=cv, random_state=rs)
        labels = m.fit_predict(X)
        return _build_cluster_result(df_clean, labels, "gaussian_mixture", feat,
            {"n_components": nc, "covariance_type": cv, "aic": float(m.aic(X)), "bic": float(m.bic(X))})


class SpectralMethod(BaseMethod):
    @property
    def name(self): return "spectral"
    @property
    def description(self): return "Spectral clustering"
    @property
    def category(self): return "clustering"
    @property
    def parameters(self):
        return list(_STD_PARAMS) + [
            ParameterDef(name="n_clusters", type="int", required=False, default=3, description="Number of clusters"),
            ParameterDef(name="affinity", type="str", required=False, default="rbf", description="Affinity type", options=["rbf", "nearest_neighbors", "precomputed"]),
            ParameterDef(name="random_state", type="int", required=False, default=42, description="Random seed"),
        ]

    def execute(self, df, **kwargs):
        from sklearn.cluster import SpectralClustering
        from sklearn.preprocessing import StandardScaler
        cols = kwargs.get("columns"); nc = kwargs.get("n_clusters", 3)
        affinity = kwargs.get("affinity", "rbf"); rs = kwargs.get("random_state", 42)
        df_clean, feat = _prepare_data(df, cols)
        sx = StandardScaler(); X = sx.fit_transform(df_clean)
        m = SpectralClustering(n_clusters=nc, affinity=affinity, random_state=rs)
        labels = m.fit_predict(X)
        return _build_cluster_result(df_clean, labels, "spectral", feat,
            {"n_clusters": nc, "affinity": affinity})


class BirchMethod(BaseMethod):
    @property
    def name(self): return "birch"
    @property
    def description(self): return "BIRCH clustering"
    @property
    def category(self): return "clustering"
    @property
    def parameters(self):
        return list(_STD_PARAMS) + [
            ParameterDef(name="n_clusters", type="int", required=False, default=3, description="Number of clusters"),
            ParameterDef(name="threshold", type="float", required=False, default=0.5, description="Subcluster radius threshold"),
        ]

    def execute(self, df, **kwargs):
        from sklearn.cluster import Birch
        from sklearn.preprocessing import StandardScaler
        cols = kwargs.get("columns"); nc = kwargs.get("n_clusters", 3); th = kwargs.get("threshold", 0.5)
        df_clean, feat = _prepare_data(df, cols)
        sx = StandardScaler(); X = sx.fit_transform(df_clean)
        m = Birch(n_clusters=nc, threshold=th)
        labels = m.fit_predict(X)
        return _build_cluster_result(df_clean, labels, "birch", feat,
            {"n_clusters": nc, "threshold": th})


class OpticsMethod(BaseMethod):
    @property
    def name(self): return "optics"
    @property
    def description(self): return "OPTICS density-based clustering"
    @property
    def category(self): return "clustering"
    @property
    def parameters(self):
        return list(_STD_PARAMS) + [
            ParameterDef(name="min_samples", type="int", required=False, default=5, description="Minimum samples in neighborhood"),
            ParameterDef(name="xi", type="float", required=False, default=0.05, description="Xi threshold for cluster extraction"),
        ]

    def execute(self, df, **kwargs):
        from sklearn.cluster import OPTICS
        from sklearn.preprocessing import StandardScaler
        cols = kwargs.get("columns"); ms = kwargs.get("min_samples", 5); xi = kwargs.get("xi", 0.05)
        df_clean, feat = _prepare_data(df, cols)
        sx = StandardScaler(); X = sx.fit_transform(df_clean)
        m = OPTICS(min_samples=ms, xi=xi)
        labels = m.fit_predict(X)
        n_noise = int((labels == -1).sum())
        return _build_cluster_result(df_clean, labels, "optics", feat,
            {"min_samples": ms, "xi": xi, "n_noise_points": n_noise, "reachability": m.reachability_.tolist()})
