"""可视化接口——暴露给 MCP Server 的统一入口。

PlottingInterface 封装 Plotter，集成 ProfileManager 与 CallTracker，
提供以 dataset_id 为参数的便捷绘图方法。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..common.json_utils import safe_dumps
from ..tracker import ProfileManager, CallTracker
from ..cache_manager import CacheManager
from .plotter import Plotter


# ------------------------------------------------------------------
# 单例快捷访问
# ------------------------------------------------------------------
_interface_instance: Optional["PlottingInterface"] = None


def get_plotting_interface() -> "PlottingInterface":
    """获取全局 PlottingInterface 单例。"""
    global _interface_instance
    if _interface_instance is None:
        _interface_instance = PlottingInterface()
    return _interface_instance


# ======================================================================
# PlottingInterface
# ======================================================================
class PlottingInterface:
    """可视化统一接口类。

    整合 Plotter、ProfileManager、CallTracker、CacheManager，
    提供以 dataset_id 为入口的各类绘图方法。
    """

    def __init__(self, cache_dir: str = "cache/plotting") -> None:
        self._pm = ProfileManager()
        self._tracker = CallTracker()
        self._cache = CacheManager()
        self._plotter = Plotter(cache_dir=cache_dir)

    # ------------------------------------------------------------------
    # 内部工具
    # ------------------------------------------------------------------
    def _get_df(self, dataset_id: str) -> pd.DataFrame:
        """根据 dataset_id 从 ProfileManager 获取数据。"""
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

    def _track(self, method: str, args: Dict[str, Any], dataset_id: Optional[str] = None):
        """调用前记录。"""
        return self._tracker.before_call(
            method, "plotting", args, input_dataset_id=dataset_id,
        )

    def _finish(self, record, result: Dict[str, Any]) -> None:
        """调用后记录。"""
        self._tracker.after_call(record, result, success=result.get("success", False),
                                 error=result.get("message") if not result.get("success") else None)

    def _wrap_exception(self, e: Exception, record=None) -> Dict[str, Any]:
        """将异常包装为标准返回格式。"""
        result = {"success": False, "message": str(e)}
        if record is not None:
            self._finish(record, result)
        return result

    # ------------------------------------------------------------------
    # 1. 分布图
    # ------------------------------------------------------------------
    def plot_distribution(
        self, dataset_id: str, columns: Optional[List[str]] = None,
        bins: int = 30, figsize: Tuple[int, int] = (12, 8),
    ) -> Dict[str, Any]:
        """绘制数值列的分布直方图 + KDE。"""
        record = self._track("plot_distribution",
                             {"dataset_id": dataset_id, "columns": columns, "bins": bins},
                             dataset_id)
        try:
            df = self._get_df(dataset_id)
            result = self._plotter.distribution_plot(df, columns=columns, bins=bins, figsize=figsize)
            self._finish(record, result)
            return result
        except Exception as e:
            return self._wrap_exception(e, record)

    # ------------------------------------------------------------------
    # 2. 箱线图
    # ------------------------------------------------------------------
    def plot_box(
        self, dataset_id: str, columns: Optional[List[str]] = None,
        figsize: Tuple[int, int] = (12, 6),
    ) -> Dict[str, Any]:
        """绘制数值列的箱线图。"""
        record = self._track("plot_box",
                             {"dataset_id": dataset_id, "columns": columns},
                             dataset_id)
        try:
            df = self._get_df(dataset_id)
            result = self._plotter.box_plot(df, columns=columns, figsize=figsize)
            self._finish(record, result)
            return result
        except Exception as e:
            return self._wrap_exception(e, record)

    # ------------------------------------------------------------------
    # 3. 散点图
    # ------------------------------------------------------------------
    def plot_scatter(
        self, dataset_id: str, x_col: str, y_col: str,
        color_col: Optional[str] = None,
        figsize: Tuple[int, int] = (10, 7),
    ) -> Dict[str, Any]:
        """绘制散点图，支持可选颜色分组。"""
        record = self._track("plot_scatter",
                             {"dataset_id": dataset_id, "x_col": x_col,
                              "y_col": y_col, "color_col": color_col},
                             dataset_id)
        try:
            df = self._get_df(dataset_id)
            result = self._plotter.scatter_plot(df, x_col, y_col, color_col=color_col, figsize=figsize)
            self._finish(record, result)
            return result
        except Exception as e:
            return self._wrap_exception(e, record)

    # ------------------------------------------------------------------
    # 4. 相关性热力图
    # ------------------------------------------------------------------
    def plot_correlation(
        self, dataset_id: str, columns: Optional[List[str]] = None,
        method: str = "pearson",
        figsize: Tuple[int, int] = (10, 8),
    ) -> Dict[str, Any]:
        """绘制相关性矩阵热力图。"""
        record = self._track("plot_correlation",
                             {"dataset_id": dataset_id, "columns": columns, "method": method},
                             dataset_id)
        try:
            df = self._get_df(dataset_id)
            result = self._plotter.correlation_heatmap(df, columns=columns, method=method, figsize=figsize)
            self._finish(record, result)
            return result
        except Exception as e:
            return self._wrap_exception(e, record)

    # ------------------------------------------------------------------
    # 5. 混淆矩阵
    # ------------------------------------------------------------------
    def plot_confusion_matrix(
        self, y_true, y_pred, labels: Optional[List[str]] = None,
        figsize: Tuple[int, int] = (8, 7),
    ) -> Dict[str, Any]:
        """绘制混淆矩阵。"""
        record = self._track("plot_confusion_matrix",
                             {"labels": labels, "n_samples": len(y_true) if hasattr(y_true, '__len__') else None},
                             None)
        try:
            result = self._plotter.confusion_matrix_plot(y_true, y_pred, labels=labels, figsize=figsize)
            self._finish(record, result)
            return result
        except Exception as e:
            return self._wrap_exception(e, record)

    # ------------------------------------------------------------------
    # 6. ROC 曲线
    # ------------------------------------------------------------------
    def plot_roc(
        self, y_true, y_score,
        figsize: Tuple[int, int] = (8, 7),
    ) -> Dict[str, Any]:
        """绘制 ROC 曲线。"""
        record = self._track("plot_roc",
                             {"n_samples": len(y_true) if hasattr(y_true, '__len__') else None},
                             None)
        try:
            result = self._plotter.roc_curve_plot(y_true, y_score, figsize=figsize)
            self._finish(record, result)
            return result
        except Exception as e:
            return self._wrap_exception(e, record)

    # ------------------------------------------------------------------
    # 7. 特征重要性
    # ------------------------------------------------------------------
    def plot_feature_importance(
        self, feature_names: List[str], importance_values,
        top_n: int = 20,
        figsize: Tuple[int, int] = (10, 7),
    ) -> Dict[str, Any]:
        """绘制特征重要性水平条形图。"""
        record = self._track("plot_feature_importance",
                             {"top_n": top_n, "n_features": len(feature_names)},
                             None)
        try:
            result = self._plotter.feature_importance_plot(feature_names, importance_values,
                                                           top_n=top_n, figsize=figsize)
            self._finish(record, result)
            return result
        except Exception as e:
            return self._wrap_exception(e, record)

    # ------------------------------------------------------------------
    # 8. 残差图
    # ------------------------------------------------------------------
    def plot_residuals(
        self, y_true, y_pred,
        figsize: Tuple[int, int] = (10, 6),
    ) -> Dict[str, Any]:
        """绘制残差分析图。"""
        record = self._track("plot_residuals",
                             {"n_samples": len(y_true) if hasattr(y_true, '__len__') else None},
                             None)
        try:
            result = self._plotter.residual_plot(y_true, y_pred, figsize=figsize)
            self._finish(record, result)
            return result
        except Exception as e:
            return self._wrap_exception(e, record)

    # ------------------------------------------------------------------
    # 9. 配对图
    # ------------------------------------------------------------------
    def plot_pair(
        self, dataset_id: str, columns: Optional[List[str]] = None,
        hue: Optional[str] = None,
        figsize: Tuple[int, int] = (12, 12),
    ) -> Dict[str, Any]:
        """绘制配对散点图矩阵。"""
        record = self._track("plot_pair",
                             {"dataset_id": dataset_id, "columns": columns, "hue": hue},
                             dataset_id)
        try:
            df = self._get_df(dataset_id)
            result = self._plotter.pair_plot(df, columns=columns, hue=hue, figsize=figsize)
            self._finish(record, result)
            return result
        except Exception as e:
            return self._wrap_exception(e, record)

    # ------------------------------------------------------------------
    # 10. 前后对比图
    # ------------------------------------------------------------------
    def plot_before_after(
        self, dataset_before_id: str, dataset_after_id: str,
        columns: Optional[List[str]] = None, title: str = "",
        figsize: Tuple[int, int] = (14, 6),
    ) -> Dict[str, Any]:
        """并排对比处理前后的数据分布。"""
        record = self._track("plot_before_after",
                             {"before_id": dataset_before_id, "after_id": dataset_after_id,
                              "columns": columns, "title": title},
                             dataset_before_id)
        try:
            df_before = self._get_df(dataset_before_id)
            df_after = self._get_df(dataset_after_id)
            result = self._plotter.before_after_comparison(df_before, df_after,
                                                          columns=columns, title=title, figsize=figsize)
            self._finish(record, result)
            return result
        except Exception as e:
            return self._wrap_exception(e, record)
