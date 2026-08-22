"""描述性统计分析方法类。

包含 12 个方法类，涵盖基本统计量、详细数值统计、分布分析、
频率分析、缺失分析、重复分析、异常值检测等。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from ...common.base_method import BaseMethod, MethodResult, ParameterDef
from ...common.validators import resolve_columns, numeric_columns


class BasicStatsMethod(BaseMethod):
    """基本统计量（describe）。"""

    @property
    def name(self) -> str:
        return "basic_stats"

    @property
    def description(self) -> str:
        return "基本统计量：count/mean/std/min/25%/50%/75%/max"

    @property
    def category(self) -> str:
        return "descriptive"

    @property
    def parameters(self) -> List[ParameterDef]:
        return [
            ParameterDef(name="columns", type="list", required=False,
                         description="指定列列表，空表示全部列"),
        ]

    def execute(self, df: pd.DataFrame, **kwargs: Any) -> MethodResult:
        columns = kwargs.get("columns")
        target = resolve_columns(df, columns)
        if not target:
            return MethodResult(df=df, success=False, message="未找到有效列")
        desc = df[target].describe(include="all")
        metrics: Dict[str, Any] = {}
        for col in desc.columns:
            col_stats: Dict[str, Any] = {}
            for stat_name in desc.index:
                val = desc.loc[stat_name, col]
                if pd.notna(val):
                    col_stats[str(stat_name)] = _to_native(val)
            metrics[str(col)] = col_stats
        return MethodResult(
            df=df, success=True,
            message=f"已计算 {len(target)} 列的基本统计量",
            metrics=metrics,
        )


class DetailedNumericStatsMethod(BaseMethod):
    """详细数值统计。"""

    @property
    def name(self) -> str:
        return "detailed_numeric_stats"

    @property
    def description(self) -> str:
        return "详细数值统计：偏度、峰度、变异系数、IQR、极差、标准误、MAD、零值计数、负值计数"

    @property
    def category(self) -> str:
        return "descriptive"

    @property
    def parameters(self) -> List[ParameterDef]:
        return [
            ParameterDef(name="columns", type="list", required=False,
                         description="指定列列表"),
        ]

    def execute(self, df: pd.DataFrame, **kwargs: Any) -> MethodResult:
        columns = kwargs.get("columns")
        target = resolve_columns(df, columns)
        num_cols = [c for c in target if pd.api.types.is_numeric_dtype(df[c])]
        if not num_cols:
            return MethodResult(df=df, success=False, message="无数值列可分析")
        metrics: Dict[str, Any] = {}
        for col in num_cols:
            s = df[col].dropna()
            q1 = s.quantile(0.25)
            q3 = s.quantile(0.75)
            mean_val = s.mean()
            std_val = s.std()
            metrics[col] = {
                "skewness": _to_native(s.skew()),
                "kurtosis": _to_native(s.kurtosis()),
                "cv": _to_native(std_val / mean_val) if mean_val != 0 else None,
                "iqr": _to_native(q3 - q1),
                "range": _to_native(s.max() - s.min()),
                "sem": _to_native(s.sem()),
                "mad": _to_native(s.mad()) if hasattr(s, 'mad') else _to_native((s - s.mean()).abs().mean()),
                "zero_count": int((s == 0).sum()),
                "negative_count": int((s < 0).sum()),
            }
        return MethodResult(
            df=df, success=True,
            message=f"已计算 {len(num_cols)} 列的详细数值统计",
            metrics=metrics,
        )


class DistributionMethod(BaseMethod):
    """分布分析。"""

    @property
    def name(self) -> str:
        return "distribution"

    @property
    def description(self) -> str:
        return "分布分析：直方图数据、偏度、峰度"

    @property
    def category(self) -> str:
        return "descriptive"

    @property
    def parameters(self) -> List[ParameterDef]:
        return [
            ParameterDef(name="columns", type="list", required=False,
                         description="指定列列表"),
            ParameterDef(name="bins", type="int", required=False,
                         default=20, description="直方图分箱数"),
        ]

    def execute(self, df: pd.DataFrame, **kwargs: Any) -> MethodResult:
        columns = kwargs.get("columns")
        bins = kwargs.get("bins", 20)
        target = resolve_columns(df, columns)
        num_cols = [c for c in target if pd.api.types.is_numeric_dtype(df[c])]
        if not num_cols:
            return MethodResult(df=df, success=False, message="无数值列可分析")
        metrics: Dict[str, Any] = {}
        for col in num_cols:
            s = df[col].dropna()
            if len(s) == 0:
                metrics[col] = {"skewness": None, "kurtosis": None, "histogram": {}}
                continue
            counts, bin_edges = np.histogram(s, bins=bins)
            histogram = {
                "bin_edges": [float(e) for e in bin_edges],
                "counts": [int(c) for c in counts],
            }
            metrics[col] = {
                "skewness": _to_native(s.skew()),
                "kurtosis": _to_native(s.kurtosis()),
                "histogram": histogram,
            }
        return MethodResult(
            df=df, success=True,
            message=f"已计算 {len(num_cols)} 列的分布信息",
            metrics=metrics,
        )


class FrequencyMethod(BaseMethod):
    """频率分析（适用于分类列）。"""

    @property
    def name(self) -> str:
        return "frequency"

    @property
    def description(self) -> str:
        return "频率分析：分类列的值频次统计"

    @property
    def category(self) -> str:
        return "descriptive"

    @property
    def parameters(self) -> List[ParameterDef]:
        return [
            ParameterDef(name="columns", type="list", required=False,
                         description="指定列列表"),
            ParameterDef(name="top_n", type="int", required=False,
                         default=20, description="返回前 N 个高频值"),
        ]

    def execute(self, df: pd.DataFrame, **kwargs: Any) -> MethodResult:
        columns = kwargs.get("columns")
        top_n = kwargs.get("top_n", 20)
        target = resolve_columns(df, columns)
        cat_cols = [c for c in target
                    if not pd.api.types.is_numeric_dtype(df[c])
                    or df[c].nunique() <= 20]
        if not cat_cols:
            return MethodResult(df=df, success=False, message="未找到分类列")
        metrics: Dict[str, Any] = {}
        for col in cat_cols:
            vc = df[col].value_counts().head(top_n)
            metrics[col] = {str(k): int(v) for k, v in vc.items()}
        return MethodResult(
            df=df, success=True,
            message=f"已计算 {len(cat_cols)} 列的频率",
            metrics=metrics,
        )


class ValueCountsAllMethod(BaseMethod):
    """所有指定列的值计数。"""

    @property
    def name(self) -> str:
        return "value_counts_all"

    @property
    def description(self) -> str:
        return "值计数分析：对所有指定列进行 value_counts"

    @property
    def category(self) -> str:
        return "descriptive"

    @property
    def parameters(self) -> List[ParameterDef]:
        return [
            ParameterDef(name="columns", type="list", required=False,
                         description="指定列列表"),
            ParameterDef(name="top_n", type="int", required=False,
                         default=20, description="返回前 N 个值"),
        ]

    def execute(self, df: pd.DataFrame, **kwargs: Any) -> MethodResult:
        columns = kwargs.get("columns")
        top_n = kwargs.get("top_n", 20)
        target = resolve_columns(df, columns)
        if not target:
            return MethodResult(df=df, success=False, message="未找到有效列")
        metrics: Dict[str, Any] = {}
        for col in target:
            vc = df[col].value_counts().head(top_n)
            metrics[col] = {str(k): int(v) for k, v in vc.items()}
        return MethodResult(
            df=df, success=True,
            message=f"已计算 {len(target)} 列的值计数",
            metrics=metrics,
        )


class MissingAnalysisMethod(BaseMethod):
    """缺失值分析。"""

    @property
    def name(self) -> str:
        return "missing_analysis"

    @property
    def description(self) -> str:
        return "缺失值分析：各列缺失数量、百分比及缺失模式"

    @property
    def category(self) -> str:
        return "descriptive"

    @property
    def parameters(self) -> List[ParameterDef]:
        return []

    def execute(self, df: pd.DataFrame, **kwargs: Any) -> MethodResult:
        total_cells = df.shape[0] * df.shape[1]
        total_missing = int(df.isna().sum().sum())
        missing_by_col: Dict[str, Any] = {}
        for col in df.columns:
            mc = int(df[col].isna().sum())
            if mc > 0:
                missing_by_col[col] = {
                    "missing_count": mc,
                    "missing_pct": round(mc / df.shape[0] * 100, 4),
                    "dtype": str(df[col].dtype),
                }
        # Missing pattern: rows with any missing
        rows_with_missing = int(df.isna().any(axis=1).sum())
        complete_rows = df.shape[0] - rows_with_missing
        metrics: Dict[str, Any] = {
            "total_cells": total_cells,
            "total_missing": total_missing,
            "total_missing_pct": round(total_missing / total_cells * 100, 4) if total_cells > 0 else 0.0,
            "columns_with_missing": len(missing_by_col),
            "rows_with_missing": rows_with_missing,
            "complete_rows": complete_rows,
            "complete_rows_pct": round(complete_rows / df.shape[0] * 100, 4) if df.shape[0] > 0 else 0.0,
            "by_column": missing_by_col,
        }
        return MethodResult(
            df=df, success=True,
            message=f"缺失率: {metrics['total_missing_pct']}%",
            metrics=metrics,
        )


class DuplicateAnalysisMethod(BaseMethod):
    """重复行分析。"""

    @property
    def name(self) -> str:
        return "duplicate_analysis"

    @property
    def description(self) -> str:
        return "重复行分析：重复数量、百分比、示例重复行"

    @property
    def category(self) -> str:
        return "descriptive"

    @property
    def parameters(self) -> List[ParameterDef]:
        return [
            ParameterDef(name="subset", type="list", required=False,
                         description="用于判断重复的列子集"),
        ]

    def execute(self, df: pd.DataFrame, **kwargs: Any) -> MethodResult:
        subset = kwargs.get("subset")
        dup_mask = df.duplicated(subset=subset, keep=False)
        dup_count = int(df.duplicated(subset=subset, keep="first").sum())
        dup_pct = round(dup_count / df.shape[0] * 100, 4) if df.shape[0] > 0 else 0.0
        sample = df[dup_mask].head(10)
        metrics: Dict[str, Any] = {
            "duplicate_count": dup_count,
            "duplicate_pct": dup_pct,
            "total_rows": df.shape[0],
            "unique_rows": df.shape[0] - dup_count,
            "subset": subset,
            "sample_duplicates": sample.to_dict(orient="records"),
        }
        return MethodResult(
            df=df, success=True,
            message=f"发现 {dup_count} 行重复 ({dup_pct}%)",
            metrics=metrics,
        )


class OutlierDetectionMethod(BaseMethod):
    """异常值检测。"""

    @property
    def name(self) -> str:
        return "outlier_detection"

    @property
    def description(self) -> str:
        return "异常值检测：IQR 或 Z-score 方法"

    @property
    def category(self) -> str:
        return "descriptive"

    @property
    def parameters(self) -> List[ParameterDef]:
        return [
            ParameterDef(name="columns", type="list", required=False,
                         description="指定列列表"),
            ParameterDef(name="method", type="str", required=False,
                         default="iqr", options=["iqr", "zscore"],
                         description="检测方法"),
            ParameterDef(name="threshold", type="float", required=False,
                         default=1.5, description="阈值（IQR倍数或Z分数）"),
        ]

    def execute(self, df: pd.DataFrame, **kwargs: Any) -> MethodResult:
        columns = kwargs.get("columns")
        method = kwargs.get("method", "iqr")
        threshold = kwargs.get("threshold", 1.5)
        target = resolve_columns(df, columns)
        num_cols = [c for c in target if pd.api.types.is_numeric_dtype(df[c])]
        if not num_cols:
            return MethodResult(df=df, success=False, message="无数值列可分析")
        metrics: Dict[str, Any] = {}
        all_outlier_indices: set = set()
        for col in num_cols:
            s = df[col].dropna()
            if method == "iqr":
                q1 = s.quantile(0.25)
                q3 = s.quantile(0.75)
                iqr = q3 - q1
                lower = q1 - threshold * iqr
                upper = q3 + threshold * iqr
                outlier_mask = (df[col] < lower) | (df[col] > upper)
            else:  # zscore
                mean = s.mean()
                std = s.std()
                if std == 0:
                    metrics[col] = {"outlier_count": 0, "outlier_indices": []}
                    continue
                z_scores = (df[col] - mean).abs() / std
                outlier_mask = z_scores > threshold
            outlier_idx = df.index[outlier_mask.fillna(False)].tolist()
            all_outlier_indices.update(outlier_idx)
            metrics[col] = {
                "outlier_count": len(outlier_idx),
                "outlier_pct": round(len(outlier_idx) / df.shape[0] * 100, 4) if df.shape[0] > 0 else 0.0,
                "outlier_indices": outlier_idx[:100],
                "method": method,
                "threshold": threshold,
            }
        metrics["_summary"] = {
            "total_outlier_rows": len(all_outlier_indices),
            "columns_analyzed": len(num_cols),
        }
        return MethodResult(
            df=df, success=True,
            message=f"检测了 {len(num_cols)} 列，发现 {len(all_outlier_indices)} 个异常行",
            metrics=metrics,
        )


class DataTypeSummaryMethod(BaseMethod):
    """数据类型汇总。"""

    @property
    def name(self) -> str:
        return "data_type_summary"

    @property
    def description(self) -> str:
        return "数据类型汇总：各列类型分组及内存占用"

    @property
    def category(self) -> str:
        return "descriptive"

    @property
    def parameters(self) -> List[ParameterDef]:
        return []

    def execute(self, df: pd.DataFrame, **kwargs: Any) -> MethodResult:
        type_groups: Dict[str, List[str]] = {}
        column_info: Dict[str, Any] = {}
        for col in df.columns:
            dtype_str = str(df[col].dtype)
            group = _dtype_group(df[col].dtype)
            type_groups.setdefault(group, []).append(col)
            mem_bytes = int(df[col].memory_usage(deep=True))
            column_info[col] = {
                "dtype": dtype_str,
                "group": group,
                "memory_bytes": mem_bytes,
                "memory_mb": round(mem_bytes / (1024 * 1024), 4),
                "nunique": int(df[col].nunique()),
            }
        total_mem = sum(v["memory_bytes"] for v in column_info.values())
        metrics: Dict[str, Any] = {
            "type_groups": type_groups,
            "column_info": column_info,
            "total_memory_bytes": total_mem,
            "total_memory_mb": round(total_mem / (1024 * 1024), 4),
            "shape": list(df.shape),
        }
        return MethodResult(
            df=df, success=True,
            message=f"共 {df.shape[1]} 列，{len(type_groups)} 种类型分组",
            metrics=metrics,
        )


class UniqueAnalysisMethod(BaseMethod):
    """唯一值分析。"""

    @property
    def name(self) -> str:
        return "unique_analysis"

    @property
    def description(self) -> str:
        return "唯一值分析：nunique、is_unique、is_constant"

    @property
    def category(self) -> str:
        return "descriptive"

    @property
    def parameters(self) -> List[ParameterDef]:
        return [
            ParameterDef(name="columns", type="list", required=False,
                         description="指定列列表"),
        ]

    def execute(self, df: pd.DataFrame, **kwargs: Any) -> MethodResult:
        columns = kwargs.get("columns")
        target = resolve_columns(df, columns)
        if not target:
            return MethodResult(df=df, success=False, message="未找到有效列")
        metrics: Dict[str, Any] = {}
        for col in target:
            n = int(df[col].nunique(dropna=True))
            metrics[col] = {
                "nunique": n,
                "is_unique": n == df.shape[0],
                "is_constant": n <= 1,
                "unique_pct": round(n / df.shape[0] * 100, 4) if df.shape[0] > 0 else 0.0,
            }
        return MethodResult(
            df=df, success=True,
            message=f"已分析 {len(target)} 列的唯一值",
            metrics=metrics,
        )


class PercentilesMethod(BaseMethod):
    """百分位数。"""

    @property
    def name(self) -> str:
        return "percentiles"

    @property
    def description(self) -> str:
        return "百分位数：自定义分位数列表"

    @property
    def category(self) -> str:
        return "descriptive"

    @property
    def parameters(self) -> List[ParameterDef]:
        return [
            ParameterDef(name="columns", type="list", required=False,
                         description="指定列列表"),
            ParameterDef(name="percentiles", type="list", required=False,
                         default=[1, 5, 10, 25, 50, 75, 90, 95, 99],
                         description="百分位数列表"),
        ]

    def execute(self, df: pd.DataFrame, **kwargs: Any) -> MethodResult:
        columns = kwargs.get("columns")
        percentiles = kwargs.get("percentiles", [1, 5, 10, 25, 50, 75, 90, 95, 99])
        target = resolve_columns(df, columns)
        num_cols = [c for c in target if pd.api.types.is_numeric_dtype(df[c])]
        if not num_cols:
            return MethodResult(df=df, success=False, message="无数值列可分析")
        quantiles = [p / 100.0 for p in percentiles]
        metrics: Dict[str, Any] = {}
        for col in num_cols:
            vals = df[col].quantile(quantiles)
            metrics[col] = {
                f"p{int(p)}": _to_native(vals[q])
                for p, q in zip(percentiles, quantiles)
            }
        return MethodResult(
            df=df, success=True,
            message=f"已计算 {len(num_cols)} 列的百分位数",
            metrics=metrics,
        )


class GroupStatsMethod(BaseMethod):
    """分组统计。"""

    @property
    def name(self) -> str:
        return "group_stats"

    @property
    def description(self) -> str:
        return "分组统计：按分组列对值列进行聚合"

    @property
    def category(self) -> str:
        return "descriptive"

    @property
    def parameters(self) -> List[ParameterDef]:
        return [
            ParameterDef(name="group_column", type="str", required=True,
                         description="分组列名"),
            ParameterDef(name="value_columns", type="list", required=False,
                         description="值列列表"),
            ParameterDef(name="agg_functions", type="list", required=False,
                         default=["count", "mean", "std", "min", "max", "median"],
                         description="聚合函数列表"),
        ]

    def execute(self, df: pd.DataFrame, **kwargs: Any) -> MethodResult:
        group_column = kwargs.get("group_column")
        if not group_column or group_column not in df.columns:
            return MethodResult(df=df, success=False,
                                message=f"分组列 '{group_column}' 不存在")
        value_columns = kwargs.get("value_columns")
        agg_functions = kwargs.get("agg_functions", ["count", "mean", "std", "min", "max", "median"])
        if value_columns:
            val_cols = [c for c in value_columns
                        if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
        else:
            val_cols = [c for c in df.columns
                        if c != group_column and pd.api.types.is_numeric_dtype(df[c])]
        if not val_cols:
            return MethodResult(df=df, success=False, message="无数值列可聚合")
        # Map "median" -> "median" (pandas supports it)
        valid_aggs = []
        for a in agg_functions:
            if a in ("count", "mean", "std", "min", "max", "median", "sum", "var"):
                valid_aggs.append(a)
        if not valid_aggs:
            valid_aggs = ["count", "mean", "std", "min", "max", "median"]
        grouped = df.groupby(group_column)[val_cols].agg(valid_aggs)
        result_dict: Dict[str, Any] = {}
        for grp_val in grouped.index:
            grp_key = str(grp_val)
            result_dict[grp_key] = {}
            for vc in val_cols:
                result_dict[grp_key][vc] = {}
                for agg_name in valid_aggs:
                    try:
                        val = grouped.loc[grp_val, (vc, agg_name)]
                        result_dict[grp_key][vc][agg_name] = _to_native(val)
                    except (KeyError, TypeError):
                        result_dict[grp_key][vc][agg_name] = None
        metrics: Dict[str, Any] = {
            "group_column": group_column,
            "value_columns": val_cols,
            "agg_functions": valid_aggs,
            "n_groups": len(grouped),
            "results": result_dict,
        }
        return MethodResult(
            df=df, success=True,
            message=f"按 '{group_column}' 分组，{len(grouped)} 组，{len(val_cols)} 个值列",
            metrics=metrics,
        )


# ======================================================================
# 辅助函数
# ======================================================================

def _to_native(val: Any) -> Any:
    """将 numpy 类型转为 Python 原生类型。"""
    if isinstance(val, (np.integer,)):
        return int(val)
    if isinstance(val, (np.floating,)):
        return float(val)
    if isinstance(val, np.ndarray):
        return val.tolist()
    if isinstance(val, (np.bool_,)):
        return bool(val)
    if isinstance(val, float) and (np.isnan(val) or np.isinf(val)):
        return None
    return val


def _dtype_group(dtype) -> str:
    """将 dtype 分类为大组。"""
    if pd.api.types.is_bool_dtype(dtype):
        return "boolean"
    if pd.api.types.is_integer_dtype(dtype):
        return "integer"
    if pd.api.types.is_float_dtype(dtype):
        return "float"
    if pd.api.types.is_datetime64_any_dtype(dtype):
        return "datetime"
    if pd.api.types.is_categorical_dtype(dtype):
        return "categorical"
    if pd.api.types.is_object_dtype(dtype):
        return "object"
    return "other"


__all__ = [
    "BasicStatsMethod",
    "DetailedNumericStatsMethod",
    "DistributionMethod",
    "FrequencyMethod",
    "ValueCountsAllMethod",
    "MissingAnalysisMethod",
    "DuplicateAnalysisMethod",
    "OutlierDetectionMethod",
    "DataTypeSummaryMethod",
    "UniqueAnalysisMethod",
    "PercentilesMethod",
    "GroupStatsMethod",
]
