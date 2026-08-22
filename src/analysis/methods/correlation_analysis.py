"""相关性分析方法类。

包含 6 个方法类，涵盖相关矩阵、成对相关、目标相关、
偏相关、相关性网络、自相关分析。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from ...common.base_method import BaseMethod, MethodResult, ParameterDef
from ...common.validators import resolve_columns


def _to_native(val: Any) -> Any:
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


class CorrelationMatrixMethod(BaseMethod):
    """相关矩阵。"""

    @property
    def name(self) -> str:
        return "correlation_matrix"

    @property
    def description(self) -> str:
        return "相关矩阵：计算数值列间的 Pearson/Spearman/Kendall 相关系数矩阵"

    @property
    def category(self) -> str:
        return "correlation"

    @property
    def parameters(self) -> List[ParameterDef]:
        return [
            ParameterDef(name="columns", type="list", required=False,
                         description="指定列列表"),
            ParameterDef(name="method", type="str", required=False,
                         default="pearson", options=["pearson", "spearman", "kendall"],
                         description="相关性方法"),
        ]

    def execute(self, df: pd.DataFrame, **kwargs: Any) -> MethodResult:
        columns = kwargs.get("columns")
        method = kwargs.get("method", "pearson")
        target = resolve_columns(df, columns)
        num_cols = [c for c in target if pd.api.types.is_numeric_dtype(df[c])]
        if len(num_cols) < 2:
            return MethodResult(df=df, success=False, message="至少需要 2 个数值列")
        corr_matrix = df[num_cols].corr(method=method)
        matrix_dict: Dict[str, Dict[str, Any]] = {}
        for col in corr_matrix.columns:
            matrix_dict[str(col)] = {}
            for idx in corr_matrix.index:
                matrix_dict[str(col)][str(idx)] = _to_native(corr_matrix.loc[idx, col])
        metrics: Dict[str, Any] = {
            "method": method,
            "columns": num_cols,
            "correlation_matrix": matrix_dict,
        }
        return MethodResult(
            df=df, success=True,
            message=f"已计算 {len(num_cols)} 列的 {method} 相关矩阵",
            metrics=metrics,
        )


class PairwiseCorrelationMethod(BaseMethod):
    """成对相关分析。"""

    @property
    def name(self) -> str:
        return "pairwise_correlation"

    @property
    def description(self) -> str:
        return "成对相关分析：找出高相关性的列对"

    @property
    def category(self) -> str:
        return "correlation"

    @property
    def parameters(self) -> List[ParameterDef]:
        return [
            ParameterDef(name="columns", type="list", required=False,
                         description="指定列列表"),
            ParameterDef(name="method", type="str", required=False,
                         default="pearson", options=["pearson", "spearman", "kendall"],
                         description="相关性方法"),
            ParameterDef(name="threshold", type="float", required=False,
                         default=0.7, description="相关系数绝对值阈值"),
        ]

    def execute(self, df: pd.DataFrame, **kwargs: Any) -> MethodResult:
        columns = kwargs.get("columns")
        method = kwargs.get("method", "pearson")
        threshold = kwargs.get("threshold", 0.7)
        target = resolve_columns(df, columns)
        num_cols = [c for c in target if pd.api.types.is_numeric_dtype(df[c])]
        if len(num_cols) < 2:
            return MethodResult(df=df, success=False, message="至少需要 2 个数值列")
        corr_matrix = df[num_cols].corr(method=method)
        pairs: List[Dict[str, Any]] = []
        for i in range(len(num_cols)):
            for j in range(i + 1, len(num_cols)):
                c1, c2 = num_cols[i], num_cols[j]
                r = _to_native(corr_matrix.loc[c1, c2])
                if r is not None and abs(r) >= threshold:
                    pairs.append({
                        "col1": c1,
                        "col2": c2,
                        "correlation": r,
                        "abs_correlation": abs(r),
                    })
        pairs.sort(key=lambda x: x["abs_correlation"], reverse=True)
        metrics: Dict[str, Any] = {
            "method": method,
            "threshold": threshold,
            "total_pairs": len(pairs),
            "pairs": pairs,
        }
        return MethodResult(
            df=df, success=True,
            message=f"发现 {len(pairs)} 对相关系数 >= {threshold} 的列对",
            metrics=metrics,
        )


class TargetCorrelationMethod(BaseMethod):
    """目标列相关性分析。"""

    @property
    def name(self) -> str:
        return "target_correlation"

    @property
    def description(self) -> str:
        return "目标列相关性：所有数值列与目标列的相关系数"

    @property
    def category(self) -> str:
        return "correlation"

    @property
    def parameters(self) -> List[ParameterDef]:
        return [
            ParameterDef(name="target_column", type="str", required=True,
                         description="目标列名"),
            ParameterDef(name="method", type="str", required=False,
                         default="pearson", options=["pearson", "spearman", "kendall"],
                         description="相关性方法"),
        ]

    def execute(self, df: pd.DataFrame, **kwargs: Any) -> MethodResult:
        target_column = kwargs.get("target_column")
        method = kwargs.get("method", "pearson")
        if not target_column or target_column not in df.columns:
            return MethodResult(df=df, success=False, message=f"目标列 '{target_column}' 不存在")
        if not pd.api.types.is_numeric_dtype(df[target_column]):
            return MethodResult(df=df, success=False, message=f"目标列 '{target_column}' 不是数值类型")
        num_cols = [c for c in df.columns
                    if c != target_column and pd.api.types.is_numeric_dtype(df[c])]
        if not num_cols:
            return MethodResult(df=df, success=False, message="无数值列可分析")
        correlations: Dict[str, Any] = {}
        for col in num_cols:
            mask = df[target_column].notna() & df[col].notna()
            if mask.sum() < 3:
                correlations[col] = {"correlation": None, "n": int(mask.sum())}
                continue
            r = df.loc[mask, [target_column, col]].corr(method=method).iloc[0, 1]
            correlations[col] = {"correlation": _to_native(r), "n": int(mask.sum())}
        # Sort by absolute correlation
        sorted_corr = dict(sorted(
            correlations.items(),
            key=lambda x: abs(x[1]["correlation"]) if x[1]["correlation"] is not None else 0,
            reverse=True,
        ))
        metrics: Dict[str, Any] = {
            "target_column": target_column,
            "method": method,
            "correlations": sorted_corr,
        }
        return MethodResult(
            df=df, success=True,
            message=f"已计算 {len(num_cols)} 列与 '{target_column}' 的 {method} 相关性",
            metrics=metrics,
        )


class PartialCorrelationMethod(BaseMethod):
    """偏相关分析。"""

    @property
    def name(self) -> str:
        return "partial_correlation"

    @property
    def description(self) -> str:
        return "偏相关分析：控制其他变量后两变量间的相关性"

    @property
    def category(self) -> str:
        return "correlation"

    @property
    def parameters(self) -> List[ParameterDef]:
        return [
            ParameterDef(name="col1", type="str", required=True,
                         description="第一列名"),
            ParameterDef(name="col2", type="str", required=True,
                         description="第二列名"),
            ParameterDef(name="controlling", type="list", required=True,
                         description="控制变量列名列表"),
        ]

    def execute(self, df: pd.DataFrame, **kwargs: Any) -> MethodResult:
        col1 = kwargs.get("col1")
        col2 = kwargs.get("col2")
        controlling = kwargs.get("controlling")
        if not col1 or not col2 or not controlling:
            return MethodResult(df=df, success=False, message="缺少参数")
        for c in [col1, col2] + list(controlling):
            if c not in df.columns:
                return MethodResult(df=df, success=False, message=f"列 '{c}' 不存在")
            if not pd.api.types.is_numeric_dtype(df[c]):
                return MethodResult(df=df, success=False, message=f"列 '{c}' 不是数值类型")
        # Use residual method: regress col on controlling vars, then correlate residuals
        all_cols = [col1, col2] + list(controlling)
        clean = df[all_cols].dropna()
        if len(clean) < len(controlling) + 3:
            return MethodResult(df=df, success=False, message="有效数据不足")
        X = clean[list(controlling)].values
        # Add intercept
        X_with_intercept = np.column_stack([np.ones(len(X)), X])
        try:
            # Residuals for col1
            beta1 = np.linalg.lstsq(X_with_intercept, clean[col1].values, rcond=None)[0]
            res1 = clean[col1].values - X_with_intercept @ beta1
            # Residuals for col2
            beta2 = np.linalg.lstsq(X_with_intercept, clean[col2].values, rcond=None)[0]
            res2 = clean[col2].values - X_with_intercept @ beta2
        except np.linalg.LinAlgError:
            return MethodResult(df=df, success=False, message="线性回归求解失败")
        corr_matrix = np.corrcoef(res1, res2)
        partial_r = float(corr_matrix[0, 1])
        # Approximate p-value using Fisher's z-transform
        n = len(res1)
        k = len(controlling)
        df_val = n - k - 3
        if df_val > 0 and abs(partial_r) < 1.0:
            z = 0.5 * np.log((1 + partial_r) / (1 - partial_r))
            se = 1.0 / np.sqrt(df_val)
            from scipy.stats import norm
            p_value = float(2 * norm.sf(abs(z / se)))
        else:
            p_value = None
        metrics: Dict[str, Any] = {
            "col1": col1,
            "col2": col2,
            "controlling": list(controlling),
            "partial_correlation": _to_native(partial_r),
            "p_value": _to_native(p_value),
            "n": n,
            "degrees_of_freedom": df_val,
        }
        return MethodResult(
            df=df, success=True,
            message=f"偏相关 r={_to_native(partial_r):.4f}",
            metrics=metrics,
        )


class CorrelationNetworkMethod(BaseMethod):
    """相关性网络。"""

    @property
    def name(self) -> str:
        return "correlation_network"

    @property
    def description(self) -> str:
        return "相关性网络：生成节点和边数据用于可视化"

    @property
    def category(self) -> str:
        return "correlation"

    @property
    def parameters(self) -> List[ParameterDef]:
        return [
            ParameterDef(name="columns", type="list", required=False,
                         description="指定列列表"),
            ParameterDef(name="threshold", type="float", required=False,
                         default=0.5, description="相关系数绝对值阈值"),
        ]

    def execute(self, df: pd.DataFrame, **kwargs: Any) -> MethodResult:
        columns = kwargs.get("columns")
        threshold = kwargs.get("threshold", 0.5)
        target = resolve_columns(df, columns)
        num_cols = [c for c in target if pd.api.types.is_numeric_dtype(df[c])]
        if len(num_cols) < 2:
            return MethodResult(df=df, success=False, message="至少需要 2 个数值列")
        corr_matrix = df[num_cols].corr()
        nodes = [{"id": col, "label": col} for col in num_cols]
        edges: List[Dict[str, Any]] = []
        for i in range(len(num_cols)):
            for j in range(i + 1, len(num_cols)):
                c1, c2 = num_cols[i], num_cols[j]
                r = _to_native(corr_matrix.loc[c1, c2])
                if r is not None and abs(r) >= threshold:
                    edges.append({
                        "source": c1,
                        "target": c2,
                        "correlation": r,
                        "abs_correlation": abs(r),
                        "weight": abs(r),
                    })
        edges.sort(key=lambda x: x["abs_correlation"], reverse=True)
        metrics: Dict[str, Any] = {
            "threshold": threshold,
            "nodes": nodes,
            "edges": edges,
            "n_nodes": len(nodes),
            "n_edges": len(edges),
        }
        return MethodResult(
            df=df, success=True,
            message=f"网络: {len(nodes)} 节点, {len(edges)} 边 (阈值={threshold})",
            metrics=metrics,
        )


class AutocorrelationMethod(BaseMethod):
    """自相关分析。"""

    @property
    def name(self) -> str:
        return "autocorrelation"

    @property
    def description(self) -> str:
        return "自相关分析：ACF 值及 Durbin-Watson 统计量"

    @property
    def category(self) -> str:
        return "correlation"

    @property
    def parameters(self) -> List[ParameterDef]:
        return [
            ParameterDef(name="column", type="str", required=True,
                         description="待分析的列名"),
            ParameterDef(name="max_lag", type="int", required=False,
                         default=20, description="最大滞后阶数"),
        ]

    def execute(self, df: pd.DataFrame, **kwargs: Any) -> MethodResult:
        column = kwargs.get("column")
        max_lag = kwargs.get("max_lag", 20)
        if not column or column not in df.columns:
            return MethodResult(df=df, success=False, message=f"列 '{column}' 不存在")
        if not pd.api.types.is_numeric_dtype(df[column]):
            return MethodResult(df=df, success=False, message=f"列 '{column}' 不是数值类型")
        data = df[column].dropna().values
        n = len(data)
        if n < 3:
            return MethodResult(df=df, success=False, message="数据量不足")
        mean = np.mean(data)
        var = np.var(data)
        if var == 0:
            return MethodResult(df=df, success=False, message="数据方差为零")
        actual_max_lag = min(max_lag, n - 1)
        acf_values: Dict[int, float] = {}
        for lag in range(0, actual_max_lag + 1):
            if lag == 0:
                acf_values[0] = 1.0
            else:
                cov = np.sum((data[:n - lag] - mean) * (data[lag:] - mean)) / n
                acf_values[lag] = _to_native(cov / var)
        # Durbin-Watson statistic
        residuals = data[1:] - data[:-1]
        dw = float(np.sum(residuals ** 2) / np.sum((data - mean) ** 2))
        metrics: Dict[str, Any] = {
            "column": column,
            "n": n,
            "max_lag": actual_max_lag,
            "acf": {str(k): v for k, v in acf_values.items()},
            "durbin_watson": _to_native(dw),
        }
        return MethodResult(
            df=df, success=True,
            message=f"自相关分析完成，DW={_to_native(dw):.4f}",
            metrics=metrics,
        )


__all__ = [
    "CorrelationMatrixMethod",
    "PairwiseCorrelationMethod",
    "TargetCorrelationMethod",
    "PartialCorrelationMethod",
    "CorrelationNetworkMethod",
    "AutocorrelationMethod",
]
