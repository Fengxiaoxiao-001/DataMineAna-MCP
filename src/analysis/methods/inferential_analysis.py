"""推断性统计分析方法类。

包含 11 个方法类，涵盖 t 检验、卡方检验、ANOVA、
非参数检验、正态性检验、方差齐性检验等。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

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


class TtestOnesampleMethod(BaseMethod):
    """单样本 t 检验。"""

    @property
    def name(self) -> str:
        return "ttest_onesample"

    @property
    def description(self) -> str:
        return "单样本 t 检验：检验样本均值是否等于指定总体均值"

    @property
    def category(self) -> str:
        return "inferential"

    @property
    def parameters(self) -> List[ParameterDef]:
        return [
            ParameterDef(name="column", type="str", required=True,
                         description="待检验的列名"),
            ParameterDef(name="popmean", type="float", required=True,
                         description="总体均值"),
        ]

    def execute(self, df: pd.DataFrame, **kwargs: Any) -> MethodResult:
        column = kwargs.get("column")
        popmean = kwargs.get("popmean")
        if column is None or popmean is None:
            return MethodResult(df=df, success=False, message="缺少参数 column 或 popmean")
        if column not in df.columns:
            return MethodResult(df=df, success=False, message=f"列 '{column}' 不存在")
        data = df[column].dropna()
        if len(data) < 2:
            return MethodResult(df=df, success=False, message="数据量不足")
        stat, pvalue = sp_stats.ttest_1samp(data, popmean=float(popmean))
        metrics: Dict[str, Any] = {
            "column": column,
            "popmean": float(popmean),
            "sample_mean": _to_native(data.mean()),
            "sample_std": _to_native(data.std()),
            "n": len(data),
            "t_statistic": _to_native(stat),
            "p_value": _to_native(pvalue),
            "significant_005": bool(pvalue < 0.05),
        }
        return MethodResult(
            df=df, success=True,
            message=f"t={_to_native(stat):.4f}, p={_to_native(pvalue):.4e}",
            metrics=metrics,
        )


class TtestIndMethod(BaseMethod):
    """独立样本 t 检验。"""

    @property
    def name(self) -> str:
        return "ttest_ind"

    @property
    def description(self) -> str:
        return "独立样本 t 检验：比较两组的均值差异"

    @property
    def category(self) -> str:
        return "inferential"

    @property
    def parameters(self) -> List[ParameterDef]:
        return [
            ParameterDef(name="column", type="str", required=True,
                         description="待检验的数值列名"),
            ParameterDef(name="group_column", type="str", required=True,
                         description="分组列名（需恰好有两个唯一值）"),
        ]

    def execute(self, df: pd.DataFrame, **kwargs: Any) -> MethodResult:
        column = kwargs.get("column")
        group_column = kwargs.get("group_column")
        if not column or not group_column:
            return MethodResult(df=df, success=False, message="缺少参数 column 或 group_column")
        if column not in df.columns or group_column not in df.columns:
            return MethodResult(df=df, success=False, message="列名不存在")
        groups = df[group_column].dropna().unique()
        if len(groups) != 2:
            return MethodResult(df=df, success=False,
                                message=f"分组列需恰好 2 个唯一值，实际 {len(groups)} 个")
        g1 = df[df[group_column] == groups[0]][column].dropna()
        g2 = df[df[group_column] == groups[1]][column].dropna()
        if len(g1) < 2 or len(g2) < 2:
            return MethodResult(df=df, success=False, message="各组数据量不足")
        stat, pvalue = sp_stats.ttest_ind(g1, g2)
        metrics: Dict[str, Any] = {
            "column": column,
            "group_column": group_column,
            "group1": {"value": str(groups[0]), "n": len(g1), "mean": _to_native(g1.mean()), "std": _to_native(g1.std())},
            "group2": {"value": str(groups[1]), "n": len(g2), "mean": _to_native(g2.mean()), "std": _to_native(g2.std())},
            "t_statistic": _to_native(stat),
            "p_value": _to_native(pvalue),
            "significant_005": bool(pvalue < 0.05),
        }
        return MethodResult(
            df=df, success=True,
            message=f"t={_to_native(stat):.4f}, p={_to_native(pvalue):.4e}",
            metrics=metrics,
        )


class TtestPairedMethod(BaseMethod):
    """配对样本 t 检验。"""

    @property
    def name(self) -> str:
        return "ttest_paired"

    @property
    def description(self) -> str:
        return "配对样本 t 检验：比较两配对列的均值差异"

    @property
    def category(self) -> str:
        return "inferential"

    @property
    def parameters(self) -> List[ParameterDef]:
        return [
            ParameterDef(name="column1", type="str", required=True,
                         description="第一列名"),
            ParameterDef(name="column2", type="str", required=True,
                         description="第二列名"),
        ]

    def execute(self, df: pd.DataFrame, **kwargs: Any) -> MethodResult:
        column1 = kwargs.get("column1")
        column2 = kwargs.get("column2")
        if not column1 or not column2:
            return MethodResult(df=df, success=False, message="缺少参数 column1 或 column2")
        if column1 not in df.columns or column2 not in df.columns:
            return MethodResult(df=df, success=False, message="列名不存在")
        mask = df[column1].notna() & df[column2].notna()
        d1 = df.loc[mask, column1]
        d2 = df.loc[mask, column2]
        if len(d1) < 2:
            return MethodResult(df=df, success=False, message="有效配对数据不足")
        stat, pvalue = sp_stats.ttest_rel(d1, d2)
        diff = d1 - d2
        metrics: Dict[str, Any] = {
            "column1": column1,
            "column2": column2,
            "n_pairs": len(d1),
            "mean_diff": _to_native(diff.mean()),
            "std_diff": _to_native(diff.std()),
            "t_statistic": _to_native(stat),
            "p_value": _to_native(pvalue),
            "significant_005": bool(pvalue < 0.05),
        }
        return MethodResult(
            df=df, success=True,
            message=f"t={_to_native(stat):.4f}, p={_to_native(pvalue):.4e}",
            metrics=metrics,
        )


class Chi2TestMethod(BaseMethod):
    """卡方检验。"""

    @property
    def name(self) -> str:
        return "chi2_test"

    @property
    def description(self) -> str:
        return "卡方独立性检验：检验两个分类变量是否独立"

    @property
    def category(self) -> str:
        return "inferential"

    @property
    def parameters(self) -> List[ParameterDef]:
        return [
            ParameterDef(name="col1", type="str", required=True,
                         description="第一个分类列名"),
            ParameterDef(name="col2", type="str", required=True,
                         description="第二个分类列名"),
        ]

    def execute(self, df: pd.DataFrame, **kwargs: Any) -> MethodResult:
        col1 = kwargs.get("col1")
        col2 = kwargs.get("col2")
        if not col1 or not col2:
            return MethodResult(df=df, success=False, message="缺少参数 col1 或 col2")
        if col1 not in df.columns or col2 not in df.columns:
            return MethodResult(df=df, success=False, message="列名不存在")
        ct = pd.crosstab(df[col1], df[col2])
        if ct.shape[0] < 2 or ct.shape[1] < 2:
            return MethodResult(df=df, success=False, message="列联表维度不足（至少2x2）")
        chi2, pvalue, dof, expected = sp_stats.chi2_contingency(ct)
        metrics: Dict[str, Any] = {
            "col1": col1,
            "col2": col2,
            "chi2_statistic": _to_native(chi2),
            "p_value": _to_native(pvalue),
            "degrees_of_freedom": int(dof),
            "contingency_table_shape": list(ct.shape),
            "contingency_table": ct.to_dict(),
            "significant_005": bool(pvalue < 0.05),
        }
        return MethodResult(
            df=df, success=True,
            message=f"chi2={_to_native(chi2):.4f}, p={_to_native(pvalue):.4e}, dof={dof}",
            metrics=metrics,
        )


class AnovaMethod(BaseMethod):
    """单因素方差分析（ANOVA）。"""

    @property
    def name(self) -> str:
        return "anova"

    @property
    def description(self) -> str:
        return "单因素方差分析：比较多组均值是否有显著差异"

    @property
    def category(self) -> str:
        return "inferential"

    @property
    def parameters(self) -> List[ParameterDef]:
        return [
            ParameterDef(name="column", type="str", required=True,
                         description="待检验的数值列名"),
            ParameterDef(name="group_column", type="str", required=True,
                         description="分组列名"),
        ]

    def execute(self, df: pd.DataFrame, **kwargs: Any) -> MethodResult:
        column = kwargs.get("column")
        group_column = kwargs.get("group_column")
        if not column or not group_column:
            return MethodResult(df=df, success=False, message="缺少参数")
        if column not in df.columns or group_column not in df.columns:
            return MethodResult(df=df, success=False, message="列名不存在")
        groups_data = []
        group_info: Dict[str, Any] = {}
        for gval, grp in df.groupby(group_column):
            vals = grp[column].dropna()
            if len(vals) > 0:
                groups_data.append(vals.values)
                group_info[str(gval)] = {"n": len(vals), "mean": _to_native(vals.mean()), "std": _to_native(vals.std())}
        if len(groups_data) < 2:
            return MethodResult(df=df, success=False, message="至少需要 2 个有效分组")
        stat, pvalue = sp_stats.f_oneway(*groups_data)
        metrics: Dict[str, Any] = {
            "column": column,
            "group_column": group_column,
            "n_groups": len(groups_data),
            "group_info": group_info,
            "f_statistic": _to_native(stat),
            "p_value": _to_native(pvalue),
            "significant_005": bool(pvalue < 0.05),
        }
        return MethodResult(
            df=df, success=True,
            message=f"F={_to_native(stat):.4f}, p={_to_native(pvalue):.4e}",
            metrics=metrics,
        )


class MannwhitneyMethod(BaseMethod):
    """Mann-Whitney U 检验。"""

    @property
    def name(self) -> str:
        return "mannwhitney"

    @property
    def description(self) -> str:
        return "Mann-Whitney U 检验：非参数独立样本检验"

    @property
    def category(self) -> str:
        return "inferential"

    @property
    def parameters(self) -> List[ParameterDef]:
        return [
            ParameterDef(name="column", type="str", required=True,
                         description="待检验的数值列名"),
            ParameterDef(name="group_column", type="str", required=True,
                         description="分组列名（需恰好有两个唯一值）"),
        ]

    def execute(self, df: pd.DataFrame, **kwargs: Any) -> MethodResult:
        column = kwargs.get("column")
        group_column = kwargs.get("group_column")
        if not column or not group_column:
            return MethodResult(df=df, success=False, message="缺少参数")
        if column not in df.columns or group_column not in df.columns:
            return MethodResult(df=df, success=False, message="列名不存在")
        groups = df[group_column].dropna().unique()
        if len(groups) != 2:
            return MethodResult(df=df, success=False, message=f"分组列需恰好 2 个唯一值，实际 {len(groups)}")
        g1 = df[df[group_column] == groups[0]][column].dropna()
        g2 = df[df[group_column] == groups[1]][column].dropna()
        if len(g1) < 1 or len(g2) < 1:
            return MethodResult(df=df, success=False, message="数据量不足")
        stat, pvalue = sp_stats.mannwhitneyu(g1, g2, alternative="two-sided")
        metrics: Dict[str, Any] = {
            "column": column,
            "group_column": group_column,
            "group1": {"value": str(groups[0]), "n": len(g1), "median": _to_native(g1.median()), "rank_mean": None},
            "group2": {"value": str(groups[1]), "n": len(g2), "median": _to_native(g2.median()), "rank_mean": None},
            "u_statistic": _to_native(stat),
            "p_value": _to_native(pvalue),
            "significant_005": bool(pvalue < 0.05),
        }
        return MethodResult(
            df=df, success=True,
            message=f"U={_to_native(stat):.4f}, p={_to_native(pvalue):.4e}",
            metrics=metrics,
        )


class WilcoxonMethod(BaseMethod):
    """Wilcoxon 符号秩检验。"""

    @property
    def name(self) -> str:
        return "wilcoxon"

    @property
    def description(self) -> str:
        return "Wilcoxon 符号秩检验：非参数配对样本检验"

    @property
    def category(self) -> str:
        return "inferential"

    @property
    def parameters(self) -> List[ParameterDef]:
        return [
            ParameterDef(name="column1", type="str", required=True,
                         description="第一列名"),
            ParameterDef(name="column2", type="str", required=True,
                         description="第二列名"),
        ]

    def execute(self, df: pd.DataFrame, **kwargs: Any) -> MethodResult:
        column1 = kwargs.get("column1")
        column2 = kwargs.get("column2")
        if not column1 or not column2:
            return MethodResult(df=df, success=False, message="缺少参数")
        if column1 not in df.columns or column2 not in df.columns:
            return MethodResult(df=df, success=False, message="列名不存在")
        mask = df[column1].notna() & df[column2].notna()
        d1 = df.loc[mask, column1].values
        d2 = df.loc[mask, column2].values
        diff = d1 - d2
        # Remove zero differences
        nonzero = diff[diff != 0]
        if len(nonzero) < 2:
            return MethodResult(df=df, success=False, message="非零差值数据不足")
        stat, pvalue = sp_stats.wilcoxon(d1, d2)
        metrics: Dict[str, Any] = {
            "column1": column1,
            "column2": column2,
            "n_pairs": int(mask.sum()),
            "n_nonzero_diff": len(nonzero),
            "median_diff": _to_native(float(np.median(d1 - d2))),
            "w_statistic": _to_native(stat),
            "p_value": _to_native(pvalue),
            "significant_005": bool(pvalue < 0.05),
        }
        return MethodResult(
            df=df, success=True,
            message=f"W={_to_native(stat):.4f}, p={_to_native(pvalue):.4e}",
            metrics=metrics,
        )


class KruskalwallisMethod(BaseMethod):
    """Kruskal-Wallis H 检验。"""

    @property
    def name(self) -> str:
        return "kruskalwallis"

    @property
    def description(self) -> str:
        return "Kruskal-Wallis H 检验：非参数多组比较"

    @property
    def category(self) -> str:
        return "inferential"

    @property
    def parameters(self) -> List[ParameterDef]:
        return [
            ParameterDef(name="column", type="str", required=True,
                         description="待检验的数值列名"),
            ParameterDef(name="group_column", type="str", required=True,
                         description="分组列名"),
        ]

    def execute(self, df: pd.DataFrame, **kwargs: Any) -> MethodResult:
        column = kwargs.get("column")
        group_column = kwargs.get("group_column")
        if not column or not group_column:
            return MethodResult(df=df, success=False, message="缺少参数")
        if column not in df.columns or group_column not in df.columns:
            return MethodResult(df=df, success=False, message="列名不存在")
        groups_data = []
        group_info: Dict[str, Any] = {}
        for gval, grp in df.groupby(group_column):
            vals = grp[column].dropna()
            if len(vals) > 0:
                groups_data.append(vals.values)
                group_info[str(gval)] = {"n": len(vals), "median": _to_native(vals.median())}
        if len(groups_data) < 2:
            return MethodResult(df=df, success=False, message="至少需要 2 个有效分组")
        stat, pvalue = sp_stats.kruskal(*groups_data)
        metrics: Dict[str, Any] = {
            "column": column,
            "group_column": group_column,
            "n_groups": len(groups_data),
            "group_info": group_info,
            "h_statistic": _to_native(stat),
            "p_value": _to_native(pvalue),
            "significant_005": bool(pvalue < 0.05),
        }
        return MethodResult(
            df=df, success=True,
            message=f"H={_to_native(stat):.4f}, p={_to_native(pvalue):.4e}",
            metrics=metrics,
        )


class NormalityTestMethod(BaseMethod):
    """正态性检验。"""

    @property
    def name(self) -> str:
        return "normality_test"

    @property
    def description(self) -> str:
        return "正态性检验：Shapiro-Wilk / Anderson-Darling / D'Agostino"

    @property
    def category(self) -> str:
        return "inferential"

    @property
    def parameters(self) -> List[ParameterDef]:
        return [
            ParameterDef(name="columns", type="list", required=False,
                         description="指定列列表"),
            ParameterDef(name="method", type="str", required=False,
                         default="shapiro", options=["shapiro", "anderson", "dagostino"],
                         description="检验方法"),
        ]

    def execute(self, df: pd.DataFrame, **kwargs: Any) -> MethodResult:
        columns = kwargs.get("columns")
        method = kwargs.get("method", "shapiro")
        target = resolve_columns(df, columns)
        num_cols = [c for c in target if pd.api.types.is_numeric_dtype(df[c])]
        if not num_cols:
            return MethodResult(df=df, success=False, message="无数值列可分析")
        metrics: Dict[str, Any] = {}
        for col in num_cols:
            data = df[col].dropna()
            if len(data) < 3:
                metrics[col] = {"method": method, "error": "数据量不足"}
                continue
            if method == "shapiro":
                # Shapiro-Wilk works best for n <= 5000
                sample = data if len(data) <= 5000 else data.sample(5000, random_state=42)
                stat, pvalue = sp_stats.shapiro(sample)
                metrics[col] = {
                    "method": "shapiro",
                    "statistic": _to_native(stat),
                    "p_value": _to_native(pvalue),
                    "is_normal_005": bool(pvalue >= 0.05),
                    "n": len(sample),
                }
            elif method == "anderson":
                result = sp_stats.anderson(data.values, dist="norm")
                crit_vals: Dict[str, Any] = {}
                for sl, cv in zip(result.significance_level, result.critical_values):
                    crit_vals[f"sl_{int(sl)}"] = {
                        "critical_value": _to_native(cv),
                        "is_normal": bool(result.statistic < cv),
                    }
                metrics[col] = {
                    "method": "anderson",
                    "statistic": _to_native(result.statistic),
                    "critical_values": crit_vals,
                }
            elif method == "dagostino":
                if len(data) < 20:
                    metrics[col] = {"method": "dagostino", "error": "D'Agostino 至少需要 20 个数据点"}
                    continue
                stat, pvalue = sp_stats.normaltest(data)
                metrics[col] = {
                    "method": "dagostino",
                    "statistic": _to_native(stat),
                    "p_value": _to_native(pvalue),
                    "is_normal_005": bool(pvalue >= 0.05),
                    "n": len(data),
                }
        return MethodResult(
            df=df, success=True,
            message=f"已对 {len(num_cols)} 列进行 {method} 正态性检验",
            metrics=metrics,
        )


class LeveneTestMethod(BaseMethod):
    """Levene 方差齐性检验。"""

    @property
    def name(self) -> str:
        return "levene_test"

    @property
    def description(self) -> str:
        return "Levene 方差齐性检验：检验多组方差是否相等"

    @property
    def category(self) -> str:
        return "inferential"

    @property
    def parameters(self) -> List[ParameterDef]:
        return [
            ParameterDef(name="column", type="str", required=True,
                         description="待检验的数值列名"),
            ParameterDef(name="group_column", type="str", required=True,
                         description="分组列名"),
        ]

    def execute(self, df: pd.DataFrame, **kwargs: Any) -> MethodResult:
        column = kwargs.get("column")
        group_column = kwargs.get("group_column")
        if not column or not group_column:
            return MethodResult(df=df, success=False, message="缺少参数")
        if column not in df.columns or group_column not in df.columns:
            return MethodResult(df=df, success=False, message="列名不存在")
        groups_data = []
        group_info: Dict[str, Any] = {}
        for gval, grp in df.groupby(group_column):
            vals = grp[column].dropna()
            if len(vals) > 0:
                groups_data.append(vals.values)
                group_info[str(gval)] = {"n": len(vals), "var": _to_native(vals.var())}
        if len(groups_data) < 2:
            return MethodResult(df=df, success=False, message="至少需要 2 个有效分组")
        stat, pvalue = sp_stats.levene(*groups_data)
        metrics: Dict[str, Any] = {
            "column": column,
            "group_column": group_column,
            "n_groups": len(groups_data),
            "group_info": group_info,
            "levene_statistic": _to_native(stat),
            "p_value": _to_native(pvalue),
            "equal_variances_005": bool(pvalue >= 0.05),
        }
        return MethodResult(
            df=df, success=True,
            message=f"Levene W={_to_native(stat):.4f}, p={_to_native(pvalue):.4e}",
            metrics=metrics,
        )


class CorrelationTestMethod(BaseMethod):
    """相关性显著性检验。"""

    @property
    def name(self) -> str:
        return "correlation_test"

    @property
    def description(self) -> str:
        return "相关性检验：Pearson 或 Spearman 相关系数及 p 值"

    @property
    def category(self) -> str:
        return "inferential"

    @property
    def parameters(self) -> List[ParameterDef]:
        return [
            ParameterDef(name="col1", type="str", required=True,
                         description="第一列名"),
            ParameterDef(name="col2", type="str", required=True,
                         description="第二列名"),
            ParameterDef(name="method", type="str", required=False,
                         default="pearson", options=["pearson", "spearman"],
                         description="相关性方法"),
        ]

    def execute(self, df: pd.DataFrame, **kwargs: Any) -> MethodResult:
        col1 = kwargs.get("col1")
        col2 = kwargs.get("col2")
        method = kwargs.get("method", "pearson")
        if not col1 or not col2:
            return MethodResult(df=df, success=False, message="缺少参数")
        if col1 not in df.columns or col2 not in df.columns:
            return MethodResult(df=df, success=False, message="列名不存在")
        mask = df[col1].notna() & df[col2].notna()
        d1 = df.loc[mask, col1]
        d2 = df.loc[mask, col2]
        if len(d1) < 3:
            return MethodResult(df=df, success=False, message="有效数据不足")
        if method == "spearman":
            corr, pvalue = sp_stats.spearmanr(d1, d2)
        else:
            corr, pvalue = sp_stats.pearsonr(d1, d2)
        metrics: Dict[str, Any] = {
            "col1": col1,
            "col2": col2,
            "method": method,
            "correlation": _to_native(corr),
            "p_value": _to_native(pvalue),
            "n": len(d1),
            "significant_005": bool(pvalue < 0.05),
        }
        return MethodResult(
            df=df, success=True,
            message=f"{method} r={_to_native(corr):.4f}, p={_to_native(pvalue):.4e}",
            metrics=metrics,
        )


__all__ = [
    "TtestOnesampleMethod",
    "TtestIndMethod",
    "TtestPairedMethod",
    "Chi2TestMethod",
    "AnovaMethod",
    "MannwhitneyMethod",
    "WilcoxonMethod",
    "KruskalwallisMethod",
    "NormalityTestMethod",
    "LeveneTestMethod",
    "CorrelationTestMethod",
]
