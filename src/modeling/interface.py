"""数学建模接口——暴露给 MCP Server 的统一入口。"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import numpy as np

from ..common.json_utils import safe_dumps
from ..tracker import ProfileManager, CallTracker
from ..cache_manager import CacheManager
from .loader import get_modeling_loader


class ModelingInterface:
    """数学建模统一接口类。"""

    REGRESSION_MODELS = [
        "linear_regression", "ridge_regression", "lasso_regression", "elastic_net",
        "bayesian_ridge", "huber_regression", "quantile_regression", "svr",
        "decision_tree_regression", "random_forest_regression",
        "gradient_boosting_regression", "xgboost_regression",
        "lightgbm_regression", "knn_regression", "mlp_regression",
    ]

    CLASSIFICATION_MODELS = [
        "logistic_regression", "lda_classifier", "qda_classifier",
        "svm_classifier", "decision_tree_classifier", "random_forest_classifier",
        "gradient_boosting_classifier", "xgboost_classifier",
        "lightgbm_classifier", "adaboost_classifier", "bagging_classifier",
        "knn_classifier", "naive_bayes", "mlp_classifier",
    ]

    CLUSTERING_MODELS = [
        "kmeans", "mini_batch_kmeans", "dbscan", "hierarchical",
        "gaussian_mixture", "spectral", "birch", "optics",
    ]

    def __init__(self) -> None:
        self._pm = ProfileManager()
        self._tracker = CallTracker()
        self._cache = CacheManager()
        self._method_loader = get_modeling_loader()

    def _get_df(self, dataset_id: str) -> pd.DataFrame:
        profile = self._pm.get(dataset_id)
        source = profile.source_path
        if not source:
            raise ValueError(f"数据集 {dataset_id} 无来源路径")
        p = Path(source)
        if not p.exists():
            raise FileNotFoundError(f"数据文件不存在: {p}")
        suffix = p.suffix.lower()
        if suffix == ".csv":
            return pd.read_csv(p)
        elif suffix in (".xls", ".xlsx"):
            return pd.read_excel(p)
        elif suffix == ".parquet":
            return pd.read_parquet(p)
        return pd.read_csv(p)

    def _make_serializable(self, obj: Any) -> Any:
        if isinstance(obj, dict):
            return {str(k): self._make_serializable(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [self._make_serializable(v) for v in obj]
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.bool_,)):
            return bool(obj)
        if isinstance(obj, float) and (np.isnan(obj) or np.isinf(obj)):
            return None
        return obj

    def execute_method(
        self, method_name: str, dataset_id: str,
        return_mode: str = "summary", **kwargs: Any,
    ) -> Dict[str, Any]:
        record = self._tracker.before_call(
            method_name, "modeling",
            {"dataset_id": dataset_id, "return_mode": return_mode, **kwargs},
            input_dataset_id=dataset_id,
        )
        try:
            df = self._get_df(dataset_id)
            result = self._method_loader.execute_safe(method_name, df, **kwargs)
            if not result.success:
                self._tracker.after_call(record, None, success=False, error=result.message)
                return {"success": False, "error": result.message}

            ret = self._format_return(result, df, dataset_id, return_mode)
            self._tracker.after_call(record, ret, success=True, output_dataset_id=dataset_id)
            return ret
        except Exception as e:
            self._tracker.after_call(record, None, success=False, error=str(e))
            return {"success": False, "error": str(e)}

    def _format_return(self, result: Any, df: pd.DataFrame, dataset_id: str, return_mode: str) -> Dict[str, Any]:
        base = {"success": True, "dataset_id": dataset_id}
        if return_mode == "full":
            base["return_mode"] = "full"
            base["result"] = self._make_serializable(result.to_dict())
        elif return_mode == "data":
            base["return_mode"] = "data"
            base["shape"] = list(df.shape)
            base["data"] = df.head(200).to_dict(orient="records")
        elif return_mode == "head":
            base["return_mode"] = "head"
            base["head"] = df.head(5).to_dict(orient="records")
        else:  # summary
            base["return_mode"] = "summary"
            base["metrics"] = self._make_serializable(result.metrics)
            base["message"] = result.message
        return base

    # ------------------------------------------------------------------
    # 常用接口
    # ------------------------------------------------------------------
    def regression(self, dataset_id: str, *, target_column: str, model_type: str = "linear_regression", feature_columns: Optional[List[str]] = None, test_size: float = 0.2, random_state: int = 42, return_mode: str = "summary", **model_params: Any) -> Dict[str, Any]:
        return self.execute_method(model_type, dataset_id, return_mode=return_mode, target_column=target_column, feature_columns=feature_columns, test_size=test_size, random_state=random_state, **model_params)

    def classification(self, dataset_id: str, *, target_column: str, model_type: str = "logistic_regression", feature_columns: Optional[List[str]] = None, test_size: float = 0.2, random_state: int = 42, return_mode: str = "summary", **model_params: Any) -> Dict[str, Any]:
        return self.execute_method(model_type, dataset_id, return_mode=return_mode, target_column=target_column, feature_columns=feature_columns, test_size=test_size, random_state=random_state, **model_params)

    def clustering(self, dataset_id: str, *, model_type: str = "kmeans", columns: Optional[List[str]] = None, n_clusters: int = 3, return_mode: str = "summary", **model_params: Any) -> Dict[str, Any]:
        return self.execute_method(model_type, dataset_id, return_mode=return_mode, columns=columns, n_clusters=n_clusters, **model_params)

    def evaluate(self, dataset_id: str, *, target_column: str, model_type: str = "linear_regression", cv: int = 5, scoring: str = "r2", feature_columns: Optional[List[str]] = None, return_mode: str = "summary", **model_params: Any) -> Dict[str, Any]:
        return self.execute_method("cross_validate", dataset_id, return_mode=return_mode, model_type=model_type, target_column=target_column, cv=cv, scoring=scoring, feature_columns=feature_columns, **model_params)

    def grid_search(self, dataset_id: str, *, target_column: str, model_type: str, param_grid: Dict[str, List[Any]], cv: int = 5, scoring: str = "r2", feature_columns: Optional[List[str]] = None, return_mode: str = "summary") -> Dict[str, Any]:
        return self.execute_method("grid_search", dataset_id, return_mode=return_mode, model_type=model_type, target_column=target_column, param_grid=param_grid, cv=cv, scoring=scoring, feature_columns=feature_columns)

    def list_models(self) -> Dict[str, List[str]]:
        return {
            "regression": self.REGRESSION_MODELS,
            "classification": self.CLASSIFICATION_MODELS,
            "clustering": self.CLUSTERING_MODELS,
        }

    def list_methods(self) -> Dict[str, Any]:
        return {
            "methods": self._method_loader.list_names(),
            "by_category": self._method_loader.list_by_category(),
            "models": self.list_models(),
        }
