"""数据转换方法集。"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from ...common.base_method import BaseMethod, MethodResult, ParameterDef


# ======================================================================
# 1. ScaleMethod
# ======================================================================
class ScaleMethod(BaseMethod):
    @property
    def name(self) -> str:
        return "scale"

    @property
    def description(self) -> str:
        return "数值列缩放。"

    @property
    def category(self) -> str:
        return "transformation"

    @property
    def parameters(self) -> List[ParameterDef]:
        return [
            ParameterDef(name="method", type="str", default="minmax",
                         description="缩放方法",
                         options=["minmax", "standard", "robust", "maxabs"]),
            ParameterDef(name="columns", type="list", default=None,
                         description="目标列"),
        ]

    def execute(self, df: pd.DataFrame, **kwargs: Any) -> MethodResult:
        method = kwargs.get("method", "minmax")
        columns = kwargs.get("columns")
        result = df.copy()
        cols = columns if columns else [c for c in result.columns
                                         if pd.api.types.is_numeric_dtype(result[c])]

        if method == "minmax":
            from sklearn.preprocessing import MinMaxScaler
            scaler = MinMaxScaler()
        elif method == "standard":
            from sklearn.preprocessing import StandardScaler
            scaler = StandardScaler()
        elif method == "robust":
            from sklearn.preprocessing import RobustScaler
            scaler = RobustScaler()
        elif method == "maxabs":
            from sklearn.preprocessing import MaxAbsScaler
            scaler = MaxAbsScaler()
        else:
            return MethodResult(df=df, success=False,
                                message=f"未知缩放方法: {method}")

        result[cols] = scaler.fit_transform(result[cols])
        return MethodResult(df=result, success=True,
                            message=f"缩放完成 (方法={method})",
                            metrics={"scaled_columns": cols})


# ======================================================================
# 2. LogTransformMethod
# ======================================================================
class LogTransformMethod(BaseMethod):
    @property
    def name(self) -> str:
        return "log_transform"

    @property
    def description(self) -> str:
        return "对数变换。"

    @property
    def category(self) -> str:
        return "transformation"

    @property
    def parameters(self) -> List[ParameterDef]:
        return [
            ParameterDef(name="columns", type="list", default=None,
                         description="目标列"),
            ParameterDef(name="offset", type="float", default=1.0,
                         description="偏移量，确保正值"),
        ]

    def execute(self, df: pd.DataFrame, **kwargs: Any) -> MethodResult:
        columns = kwargs.get("columns")
        offset = kwargs.get("offset", 1.0)

        result = df.copy()
        cols = columns if columns else [c for c in result.columns
                                         if pd.api.types.is_numeric_dtype(result[c])]

        for c in cols:
            result[c] = np.log(result[c] + offset)

        return MethodResult(df=result, success=True,
                            message=f"对数变换完成，处理了 {len(cols)} 列",
                            metrics={"transformed_columns": cols})


# ======================================================================
# 3. PowerTransformMethod
# ======================================================================
class PowerTransformMethod(BaseMethod):
    @property
    def name(self) -> str:
        return "power_transform"

    @property
    def description(self) -> str:
        return "幂变换（Box-Cox / Yeo-Johnson）。"

    @property
    def category(self) -> str:
        return "transformation"

    @property
    def parameters(self) -> List[ParameterDef]:
        return [
            ParameterDef(name="method", type="str", default="yeo-johnson",
                         description="变换方法", options=["yeo-johnson", "box-cox"]),
            ParameterDef(name="columns", type="list", default=None,
                         description="目标列"),
        ]

    def execute(self, df: pd.DataFrame, **kwargs: Any) -> MethodResult:
        method = kwargs.get("method", "yeo-johnson")
        columns = kwargs.get("columns")

        result = df.copy()
        cols = columns if columns else [c for c in result.columns
                                         if pd.api.types.is_numeric_dtype(result[c])]

        from sklearn.preprocessing import PowerTransformer
        pt = PowerTransformer(method=method)

        if method == "box-cox":
            for c in cols:
                if (result[c] <= 0).any():
                    return MethodResult(
                        df=df, success=False,
                        message=f"Box-Cox 要求所有值为正，列 {c} 包含非正值")

        result[cols] = pt.fit_transform(result[cols])
        return MethodResult(df=result, success=True,
                            message=f"幂变换完成 (方法={method})",
                            metrics={"transformed_columns": cols})


# ======================================================================
# 4. BinningMethod
# ======================================================================
class BinningMethod(BaseMethod):
    @property
    def name(self) -> str:
        return "binning"

    @property
    def description(self) -> str:
        return "数值分箱。"

    @property
    def category(self) -> str:
        return "transformation"

    @property
    def parameters(self) -> List[ParameterDef]:
        return [
            ParameterDef(name="column", type="str", required=True,
                         description="目标列"),
            ParameterDef(name="bins", type="int", default=5,
                         description="分箱数"),
            ParameterDef(name="method", type="str", default="equal_width",
                         description="分箱方法",
                         options=["equal_width", "equal_freq", "kmeans"]),
            ParameterDef(name="labels", type="list", default=None,
                         description="标签列表"),
            ParameterDef(name="new_column", type="str", default=None,
                         description="新列名"),
        ]

    def execute(self, df: pd.DataFrame, **kwargs: Any) -> MethodResult:
        column = kwargs.get("column")
        bins = kwargs.get("bins", 5)
        method = kwargs.get("method", "equal_width")
        labels = kwargs.get("labels")
        new_column = kwargs.get("new_column", f"{column}_binned")

        if not column or column not in df.columns:
            return MethodResult(df=df, success=False,
                                message=f"列 {column} 不存在")

        result = df.copy()

        if method == "equal_width":
            result[new_column] = pd.cut(result[column], bins=bins,
                                        labels=labels)
        elif method == "equal_freq":
            result[new_column] = pd.qcut(result[column], q=bins,
                                         labels=labels, duplicates="drop")
        elif method == "kmeans":
            from sklearn.cluster import KMeans
            data = result[column].dropna().values.reshape(-1, 1)
            km = KMeans(n_clusters=bins, random_state=42, n_init=10)
            labels_arr = km.fit_predict(data)
            result.loc[result[column].notna(), new_column] = labels_arr
        else:
            return MethodResult(df=df, success=False,
                                message=f"未知分箱方法: {method}")

        return MethodResult(df=result, success=True,
                            message=f"分箱完成 (方法={method})",
                            metrics={"new_column": new_column})


# ======================================================================
# 5. OneHotEncodeMethod
# ======================================================================
class OneHotEncodeMethod(BaseMethod):
    @property
    def name(self) -> str:
        return "one_hot_encode"

    @property
    def description(self) -> str:
        return "独热编码。"

    @property
    def category(self) -> str:
        return "transformation"

    @property
    def parameters(self) -> List[ParameterDef]:
        return [
            ParameterDef(name="columns", type="list", default=None,
                         description="目标列"),
            ParameterDef(name="drop_first", type="bool", default=False,
                         description="删除第一列避免共线性"),
            ParameterDef(name="dummy_na", type="bool", default=False,
                         description="为 NaN 创建虚拟列"),
            ParameterDef(name="max_categories", type="int", default=20,
                         description="最大类别数"),
        ]

    def execute(self, df: pd.DataFrame, **kwargs: Any) -> MethodResult:
        columns = kwargs.get("columns")
        drop_first = kwargs.get("drop_first", False)
        dummy_na = kwargs.get("dummy_na", False)
        max_categories = kwargs.get("max_categories", 20)

        result = df.copy()
        cols = columns if columns else [c for c in result.columns
                                         if not pd.api.types.is_numeric_dtype(result[c])]

        valid_cols = [c for c in cols if result[c].nunique(dropna=not dummy_na) <= max_categories]
        skipped = [c for c in cols if c not in valid_cols]

        result = pd.get_dummies(result, columns=valid_cols,
                                drop_first=drop_first, dummy_na=dummy_na)

        return MethodResult(
            df=result, success=True,
            message=f"独热编码完成，编码 {len(valid_cols)} 列",
            metrics={"encoded_columns": valid_cols, "skipped_columns": skipped},
        )


# ======================================================================
# 6. LabelEncodeMethod
# ======================================================================
class LabelEncodeMethod(BaseMethod):
    @property
    def name(self) -> str:
        return "label_encode"

    @property
    def description(self) -> str:
        return "标签编码。"

    @property
    def category(self) -> str:
        return "transformation"

    @property
    def parameters(self) -> List[ParameterDef]:
        return [
            ParameterDef(name="columns", type="list", default=None,
                         description="目标列"),
        ]

    def execute(self, df: pd.DataFrame, **kwargs: Any) -> MethodResult:
        columns = kwargs.get("columns")
        result = df.copy()
        cols = columns if columns else [c for c in result.columns
                                         if not pd.api.types.is_numeric_dtype(result[c])]

        from sklearn.preprocessing import LabelEncoder
        for c in cols:
            le = LabelEncoder()
            result[c] = le.fit_transform(result[c].astype(str))

        return MethodResult(df=result, success=True,
                            message=f"标签编码完成，处理了 {len(cols)} 列",
                            metrics={"encoded_columns": cols})


# ======================================================================
# 7. TargetEncodeMethod
# ======================================================================
class TargetEncodeMethod(BaseMethod):
    @property
    def name(self) -> str:
        return "target_encode"

    @property
    def description(self) -> str:
        return "目标编码。"

    @property
    def category(self) -> str:
        return "transformation"

    @property
    def parameters(self) -> List[ParameterDef]:
        return [
            ParameterDef(name="columns", type="list", required=True,
                         description="目标列"),
            ParameterDef(name="target_column", type="str", required=True,
                         description="目标变量列"),
            ParameterDef(name="smoothing", type="float", default=1.0,
                         description="平滑系数"),
        ]

    def execute(self, df: pd.DataFrame, **kwargs: Any) -> MethodResult:
        columns = kwargs.get("columns", [])
        target_column = kwargs.get("target_column")
        smoothing = kwargs.get("smoothing", 1.0)

        if not columns or not target_column:
            return MethodResult(df=df, success=False,
                                message="必须指定 columns 和 target_column")
        if target_column not in df.columns:
            return MethodResult(df=df, success=False,
                                message=f"列 {target_column} 不存在")

        result = df.copy()
        global_mean = result[target_column].mean()

        for c in columns:
            if c not in result.columns:
                continue
            stats = result.groupby(c)[target_column].agg(["mean", "count"])
            smooth_mean = (stats["count"] * stats["mean"] + smoothing * global_mean) / (stats["count"] + smoothing)
            result[c] = result[c].map(smooth_mean).fillna(global_mean)

        return MethodResult(df=result, success=True,
                            message=f"目标编码完成，处理了 {len(columns)} 列",
                            metrics={"encoded_columns": columns})


# ======================================================================
# 8. DatetimeFeaturesMethod
# ======================================================================
class DatetimeFeaturesMethod(BaseMethod):
    @property
    def name(self) -> str:
        return "datetime_features"

    @property
    def description(self) -> str:
        return "从日期时间列提取特征。"

    @property
    def category(self) -> str:
        return "transformation"

    @property
    def parameters(self) -> List[ParameterDef]:
        return [
            ParameterDef(name="column", type="str", required=True,
                         description="日期时间列"),
            ParameterDef(name="drop_original", type="bool", default=False,
                         description="删除原始列"),
            ParameterDef(name="prefix", type="str", default=None,
                         description="新列前缀"),
            ParameterDef(name="features", type="list", default=None,
                         description="提取的特征列表",
                         options=["year", "month", "day", "hour", "minute",
                                  "second", "dayofweek", "quarter",
                                  "is_month_start", "is_month_end",
                                  "is_weekend", "season"]),
        ]

    def execute(self, df: pd.DataFrame, **kwargs: Any) -> MethodResult:
        column = kwargs.get("column")
        drop_original = kwargs.get("drop_original", False)
        prefix = kwargs.get("prefix", column)
        features = kwargs.get("features", ["year", "month", "day", "dayofweek"])

        if not column or column not in df.columns:
            return MethodResult(df=df, success=False,
                                message=f"列 {column} 不存在")

        result = df.copy()
        dt = pd.to_datetime(result[column], errors="coerce")
        created = []

        season_map = {1: 0, 2: 0, 3: 1, 4: 1, 5: 1, 6: 2,
                      7: 2, 8: 2, 9: 3, 10: 3, 11: 3, 12: 0}

        for feat in features:
            col_name = f"{prefix}_{feat}"
            if feat == "year":
                result[col_name] = dt.dt.year
            elif feat == "month":
                result[col_name] = dt.dt.month
            elif feat == "day":
                result[col_name] = dt.dt.day
            elif feat == "hour":
                result[col_name] = dt.dt.hour
            elif feat == "minute":
                result[col_name] = dt.dt.minute
            elif feat == "second":
                result[col_name] = dt.dt.second
            elif feat == "dayofweek":
                result[col_name] = dt.dt.dayofweek
            elif feat == "quarter":
                result[col_name] = dt.dt.quarter
            elif feat == "is_month_start":
                result[col_name] = dt.dt.is_month_start.astype(int)
            elif feat == "is_month_end":
                result[col_name] = dt.dt.is_month_end.astype(int)
            elif feat == "is_weekend":
                result[col_name] = (dt.dt.dayofweek >= 5).astype(int)
            elif feat == "season":
                result[col_name] = dt.dt.month.map(season_map)
            created.append(col_name)

        if drop_original:
            result = result.drop(columns=[column])

        return MethodResult(df=result, success=True,
                            message=f"日期特征提取完成，创建了 {len(created)} 列",
                            metrics={"created_columns": created})


# ======================================================================
# 9. PolynomialFeaturesMethod
# ======================================================================
class PolynomialFeaturesMethod(BaseMethod):
    @property
    def name(self) -> str:
        return "polynomial_features"

    @property
    def description(self) -> str:
        return "生成多项式特征。"

    @property
    def category(self) -> str:
        return "transformation"

    @property
    def parameters(self) -> List[ParameterDef]:
        return [
            ParameterDef(name="columns", type="list", default=None,
                         description="目标列"),
            ParameterDef(name="degree", type="int", default=2,
                         description="多项式阶数"),
            ParameterDef(name="interaction_only", type="bool", default=False,
                         description="仅交互项"),
        ]

    def execute(self, df: pd.DataFrame, **kwargs: Any) -> MethodResult:
        columns = kwargs.get("columns")
        degree = kwargs.get("degree", 2)
        interaction_only = kwargs.get("interaction_only", False)

        result = df.copy()
        cols = columns if columns else [c for c in result.columns
                                         if pd.api.types.is_numeric_dtype(result[c])]

        from sklearn.preprocessing import PolynomialFeatures
        poly = PolynomialFeatures(degree=degree, interaction_only=interaction_only,
                                  include_bias=False)
        poly_data = poly.fit_transform(result[cols].fillna(0))
        poly_names = poly.get_feature_names_out(cols)
        poly_df = pd.DataFrame(poly_data, columns=poly_names, index=result.index)

        new_cols = [c for c in poly_df.columns if c not in cols]
        result = pd.concat([result, poly_df[new_cols]], axis=1)

        return MethodResult(df=result, success=True,
                            message=f"多项式特征生成完成，新增 {len(new_cols)} 列",
                            metrics={"new_columns": new_cols})


# ======================================================================
# 10. InteractionFeaturesMethod
# ======================================================================
class InteractionFeaturesMethod(BaseMethod):
    @property
    def name(self) -> str:
        return "interaction_features"

    @property
    def description(self) -> str:
        return "生成交互特征。"

    @property
    def category(self) -> str:
        return "transformation"

    @property
    def parameters(self) -> List[ParameterDef]:
        return [
            ParameterDef(name="column_pairs", type="list", required=True,
                         description="列对列表 [[c1,c2], ...]"),
            ParameterDef(name="operations", type="list", default=None,
                         description="运算列表",
                         options=["multiply", "add", "subtract", "divide"]),
        ]

    def execute(self, df: pd.DataFrame, **kwargs: Any) -> MethodResult:
        column_pairs = kwargs.get("column_pairs", [])
        operations = kwargs.get("operations", ["multiply"])

        if not column_pairs:
            return MethodResult(df=df, success=False,
                                message="必须指定 column_pairs")

        result = df.copy()
        created = []

        for pair in column_pairs:
            c1, c2 = pair[0], pair[1]
            if c1 not in result.columns or c2 not in result.columns:
                continue
            for op in operations:
                if op == "multiply":
                    col_name = f"{c1}_x_{c2}"
                    result[col_name] = result[c1] * result[c2]
                elif op == "add":
                    col_name = f"{c1}_plus_{c2}"
                    result[col_name] = result[c1] + result[c2]
                elif op == "subtract":
                    col_name = f"{c1}_minus_{c2}"
                    result[col_name] = result[c1] - result[c2]
                elif op == "divide":
                    col_name = f"{c1}_div_{c2}"
                    result[col_name] = result[c1] / result[c2].replace(0, np.nan)
                created.append(col_name)

        return MethodResult(df=result, success=True,
                            message=f"交互特征生成完成，创建了 {len(created)} 列",
                            metrics={"created_columns": created})


# ======================================================================
# 11. TextFeaturesMethod
# ======================================================================
class TextFeaturesMethod(BaseMethod):
    @property
    def name(self) -> str:
        return "text_features"

    @property
    def description(self) -> str:
        return "从文本列提取特征。"

    @property
    def category(self) -> str:
        return "transformation"

    @property
    def parameters(self) -> List[ParameterDef]:
        return [
            ParameterDef(name="columns", type="list", default=None,
                         description="文本列"),
            ParameterDef(name="features", type="list", default=None,
                         description="提取的特征",
                         options=["length", "word_count", "char_count",
                                  "digit_count", "has_upper", "has_lower"]),
        ]

    def execute(self, df: pd.DataFrame, **kwargs: Any) -> MethodResult:
        columns = kwargs.get("columns")
        features = kwargs.get("features", ["length", "word_count"])

        result = df.copy()
        cols = columns if columns else [c for c in result.columns
                                         if pd.api.types.is_string_dtype(result[c])]
        created = []

        for c in cols:
            s = result[c].astype(str)
            for feat in features:
                col_name = f"{c}_{feat}"
                if feat == "length":
                    result[col_name] = s.str.len()
                elif feat == "word_count":
                    result[col_name] = s.str.split().str.len()
                elif feat == "char_count":
                    result[col_name] = s.str.replace(r'\s', '', regex=True).str.len()
                elif feat == "digit_count":
                    result[col_name] = s.str.count(r'\d')
                elif feat == "has_upper":
                    result[col_name] = s.str.contains(r'[A-Z]', regex=True).astype(int)
                elif feat == "has_lower":
                    result[col_name] = s.str.contains(r'[a-z]', regex=True).astype(int)
                created.append(col_name)

        return MethodResult(df=result, success=True,
                            message=f"文本特征提取完成，创建了 {len(created)} 列",
                            metrics={"created_columns": created})


# ======================================================================
# 12. CustomTransformMethod
# ======================================================================
class CustomTransformMethod(BaseMethod):
    @property
    def name(self) -> str:
        return "custom_transform"

    @property
    def description(self) -> str:
        return "自定义表达式转换。"

    @property
    def category(self) -> str:
        return "transformation"

    @property
    def parameters(self) -> List[ParameterDef]:
        return [
            ParameterDef(name="column", type="str", required=True,
                         description="目标列"),
            ParameterDef(name="expression", type="str", required=True,
                         description="表达式，使用 col 代表列值"),
            ParameterDef(name="new_column", type="str", default=None,
                         description="结果列名"),
        ]

    def execute(self, df: pd.DataFrame, **kwargs: Any) -> MethodResult:
        column = kwargs.get("column")
        expression = kwargs.get("expression")
        new_column = kwargs.get("new_column", f"{column}_custom")

        if not column or column not in df.columns:
            return MethodResult(df=df, success=False,
                                message=f"列 {column} 不存在")
        if not expression:
            return MethodResult(df=df, success=False,
                                message="必须指定 expression")

        result = df.copy()
        col = result[column]
        try:
            result[new_column] = eval(expression, {"col": col, "np": np, "pd": pd})
        except Exception as e:
            return MethodResult(df=df, success=False,
                                message=f"表达式执行失败: {e}")

        return MethodResult(df=result, success=True,
                            message=f"自定义转换完成",
                            metrics={"new_column": new_column})
