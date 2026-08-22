"""数据分析接口——暴露给 MCP Server 的统一入口。"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import numpy as np

from ..common.json_utils import safe_dumps
from ..tracker import ProfileManager, CallTracker
from ..cache_manager import CacheManager
from .loader import get_analysis_loader


class AnalysisInterface:
    """数据分析统一接口类。"""

    def __init__(self) -> None:
        self._pm = ProfileManager()
        self._tracker = CallTracker()
        self._cache = CacheManager()
        self._method_loader = get_analysis_loader()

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
            method_name, "analysis",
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
        if return_mode == "full":
            return {
                "success": True, "return_mode": "full", "dataset_id": dataset_id,
                "result": self._make_serializable(result.to_dict()),
            }
        elif return_mode == "data":
            return {
                "success": True, "return_mode": "data", "dataset_id": dataset_id,
                "shape": list(df.shape), "columns": df.columns.tolist(),
                "data": df.head(200).to_dict(orient="records"),
            }
        elif return_mode == "head":
            return {
                "success": True, "return_mode": "head", "dataset_id": dataset_id,
                "shape": list(df.shape), "columns": df.columns.tolist(),
                "head": df.head().to_dict(orient="records"),
            }
        elif return_mode == "path":
            profile = self._pm.get(dataset_id)
            return {
                "success": True, "return_mode": "path", "dataset_id": dataset_id,
                "path": profile.source_path,
            }
        else:  # summary
            metrics = self._make_serializable(result.metrics)
            return {
                "success": True, "return_mode": "summary", "dataset_id": dataset_id,
                "shape": list(result.df.shape),
                "metrics": metrics,
                "message": result.message,
            }

    # ------------------------------------------------------------------
    # 常用接口（快捷方式）
    # ------------------------------------------------------------------
    def summary(self, dataset_id: str, *, columns: Optional[List[str]] = None, return_mode: str = "summary") -> Dict[str, Any]:
        return self.execute_method("basic_stats", dataset_id, return_mode=return_mode, columns=columns)

    def correlation_analysis(self, dataset_id: str, *, columns: Optional[List[str]] = None, method: str = "pearson", threshold: float = 0.7, return_mode: str = "summary") -> Dict[str, Any]:
        return self.execute_method("correlation_matrix", dataset_id, return_mode=return_mode, columns=columns, method=method)

    def distribution_analysis(self, dataset_id: str, *, columns: Optional[List[str]] = None, return_mode: str = "summary") -> Dict[str, Any]:
        return self.execute_method("distribution", dataset_id, return_mode=return_mode, columns=columns)

    def hypothesis_test(self, dataset_id: str, *, test_type: str, return_mode: str = "summary", **kwargs: Any) -> Dict[str, Any]:
        test_map = {
            "ttest_ind": "ttest_ind", "ttest_onesample": "ttest_onesample",
            "ttest_paired": "ttest_paired", "chi2": "chi2_test",
            "anova": "anova", "normality": "normality_test",
            "mannwhitney": "mannwhitney", "wilcoxon": "wilcoxon",
            "kruskalwallis": "kruskalwallis", "levene": "levene_test",
        }
        method_name = test_map.get(test_type, test_type)
        return self.execute_method(method_name, dataset_id, return_mode=return_mode, **kwargs)

    def list_methods(self) -> Dict[str, Any]:
        return {
            "methods": self._method_loader.list_names(),
            "by_category": self._method_loader.list_by_category(),
        }
