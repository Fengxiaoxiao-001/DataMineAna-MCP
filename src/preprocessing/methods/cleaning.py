"""数据清洗方法集。"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from ...common.base_method import BaseMethod, MethodResult, ParameterDef


# ======================================================================
# 1. HandleMissingMethod
# ======================================================================
class HandleMissingMethod(BaseMethod):
    @property
    def name(self) -> str:
        return "handle_missing"

    @property
    def description(self) -> str:
        return "处理缺失值，支持多种策略。"

    @property
    def category(self) -> str:
        return "cleaning"

    @property
    def parameters(self) -> List[ParameterDef]:
        return [
            ParameterDef(name="strategy", type="str", default="mean",
                         description="填充策略", options=[
                             "mean", "median", "mode", "constant", "ffill",
                             "bfill", "interpolate", "drop_rows", "drop_cols",
                             "knn", "mice"]),
            ParameterDef(name="columns", type="list", default=None,
                         description="目标列"),
            ParameterDef(name="fill_value", type="any", default=None,
                         description="常数填充值"),
            ParameterDef(name="threshold", type="float", default=0.5,
                         description="缺失率阈值（用于 drop_cols）"),
            ParameterDef(name="n_neighbors", type="int", default=5,
                         description="KNN 近邻数"),
        ]

    def execute(self, df: pd.DataFrame, **kwargs: Any) -> MethodResult:
        strategy = kwargs.get("strategy", "mean")
        columns = kwargs.get("columns")
        fill_value = kwargs.get("fill_value")
        threshold = kwargs.get("threshold", 0.5)
        n_neighbors = kwargs.get("n_neighbors", 5)

        result = df.copy()
        cols = columns if columns else result.columns.tolist()
        before_missing = int(result[cols].isna().sum().sum())

        if strategy == "mean":
            num_cols = [c for c in cols if pd.api.types.is_numeric_dtype(result[c])]
            result[num_cols] = result[num_cols].fillna(result[num_cols].mean())

        elif strategy == "median":
            num_cols = [c for c in cols if pd.api.types.is_numeric_dtype(result[c])]
            result[num_cols] = result[num_cols].fillna(result[num_cols].median())

        elif strategy == "mode":
            for c in cols:
                if result[c].isna().any():
                    mode_val = result[c].mode()
                    if len(mode_val) > 0:
                        result[c] = result[c].fillna(mode_val.iloc[0])

        elif strategy == "constant":
            result[cols] = result[cols].fillna(fill_value)

        elif strategy == "ffill":
            result[cols] = result[cols].ffill()

        elif strategy == "bfill":
            result[cols] = result[cols].bfill()

        elif strategy == "interpolate":
            num_cols = [c for c in cols if pd.api.types.is_numeric_dtype(result[c])]
            result[num_cols] = result[num_cols].interpolate()

        elif strategy == "drop_rows":
            result = result.dropna(subset=cols)

        elif strategy == "drop_cols":
            missing_ratio = df[cols].isna().mean()
            drop_cols = missing_ratio[missing_ratio > threshold].index.tolist()
            result = result.drop(columns=drop_cols)

        elif strategy == "knn":
            from sklearn.impute import KNNImputer
            num_cols = [c for c in cols if pd.api.types.is_numeric_dtype(result[c])]
            imputer = KNNImputer(n_neighbors=n_neighbors)
            result[num_cols] = imputer.fit_transform(result[num_cols])

        elif strategy == "mice":
            from sklearn.impute import IterativeImputer
            num_cols = [c for c in cols if pd.api.types.is_numeric_dtype(result[c])]
            imputer = IterativeImputer(random_state=42)
            result[num_cols] = imputer.fit_transform(result[num_cols])

        else:
            return MethodResult(df=df, success=False,
                                message=f"未知策略: {strategy}")

        after_missing = int(result.isna().sum().sum())
        return MethodResult(
            df=result,
            success=True,
            message=f"缺失值处理完成 (策略={strategy})",
            metrics={"before_missing": before_missing, "after_missing": after_missing},
        )


# ======================================================================
# 2. HandleOutliersMethod
# ======================================================================
class HandleOutliersMethod(BaseMethod):
    @property
    def name(self) -> str:
        return "handle_outliers"

    @property
    def description(self) -> str:
        return "检测并处理异常值。"

    @property
    def category(self) -> str:
        return "cleaning"

    @property
    def parameters(self) -> List[ParameterDef]:
        return [
            ParameterDef(name="method", type="str", default="iqr",
                         description="检测方法",
                         options=["iqr", "zscore", "percentile", "isolation_forest"]),
            ParameterDef(name="action", type="str", default="cap",
                         description="处理动作", options=["cap", "null", "drop"]),
            ParameterDef(name="columns", type="list", default=None,
                         description="目标列"),
            ParameterDef(name="threshold", type="float", default=1.5,
                         description="阈值"),
            ParameterDef(name="contamination", type="float", default=0.05,
                         description="污染比例（isolation_forest）"),
        ]

    def execute(self, df: pd.DataFrame, **kwargs: Any) -> MethodResult:
        method = kwargs.get("method", "iqr")
        action = kwargs.get("action", "cap")
        columns = kwargs.get("columns")
        threshold = kwargs.get("threshold", 1.5)
        contamination = kwargs.get("contamination", 0.05)

        result = df.copy()
        cols = columns if columns else [c for c in result.columns
                                         if pd.api.types.is_numeric_dtype(result[c])]

        outlier_mask = pd.DataFrame(False, index=result.index, columns=cols)

        if method == "iqr":
            for c in cols:
                q1 = result[c].quantile(0.25)
                q3 = result[c].quantile(0.75)
                iqr = q3 - q1
                lower = q1 - threshold * iqr
                upper = q3 + threshold * iqr
                outlier_mask[c] = (result[c] < lower) | (result[c] > upper)
                if action == "cap":
                    result[c] = result[c].clip(lower=lower, upper=upper)
                elif action == "null":
                    result.loc[outlier_mask[c], c] = np.nan

        elif method == "zscore":
            from scipy import stats
            for c in cols:
                z = np.abs(stats.zscore(result[c].dropna()))
                idx = result[c].dropna().index
                mask = pd.Series(False, index=result.index)
                mask.loc[idx] = z > threshold
                outlier_mask[c] = mask
                if action == "cap":
                    mean = result[c].mean()
                    std = result[c].std()
                    result[c] = result[c].clip(
                        lower=mean - threshold * std,
                        upper=mean + threshold * std)
                elif action == "null":
                    result.loc[mask, c] = np.nan

        elif method == "percentile":
            lower_pct = threshold / 100 if threshold < 1 else 0.01
            upper_pct = 1 - lower_pct
            for c in cols:
                lower = result[c].quantile(lower_pct)
                upper = result[c].quantile(upper_pct)
                outlier_mask[c] = (result[c] < lower) | (result[c] > upper)
                if action == "cap":
                    result[c] = result[c].clip(lower=lower, upper=upper)
                elif action == "null":
                    result.loc[outlier_mask[c], c] = np.nan

        elif method == "isolation_forest":
            from sklearn.ensemble import IsolationForest
            num_data = result[cols].dropna()
            iso = IsolationForest(contamination=contamination, random_state=42)
            preds = iso.fit_predict(num_data)
            outlier_idx = num_data.index[preds == -1]
            for c in cols:
                outlier_mask.loc[outlier_idx, c] = True
            if action == "drop":
                result = result.drop(index=outlier_idx)
            elif action == "null":
                result.loc[outlier_idx, cols] = np.nan

        else:
            return MethodResult(df=df, success=False,
                                message=f"未知方法: {method}")

        if action == "drop" and method != "isolation_forest":
            any_outlier = outlier_mask.any(axis=1)
            result = result[~any_outlier]

        total_outliers = int(outlier_mask.sum().sum())
        return MethodResult(
            df=result, success=True,
            message=f"异常值处理完成 (方法={method}, 动作={action})",
            metrics={"total_outliers": total_outliers},
        )


# ======================================================================
# 3. DropDuplicatesMethod
# ======================================================================
class DropDuplicatesMethod(BaseMethod):
    @property
    def name(self) -> str:
        return "drop_duplicates"

    @property
    def description(self) -> str:
        return "删除重复行。"

    @property
    def category(self) -> str:
        return "cleaning"

    @property
    def parameters(self) -> List[ParameterDef]:
        return [
            ParameterDef(name="subset", type="list", default=None,
                         description="用于判断重复的列"),
            ParameterDef(name="keep", type="str", default="first",
                         description="保留策略", options=["first", "last", "false"]),
        ]

    def execute(self, df: pd.DataFrame, **kwargs: Any) -> MethodResult:
        subset = kwargs.get("subset")
        keep = kwargs.get("keep", "first")
        keep_val = False if keep == "false" else keep

        before = len(df)
        result = df.drop_duplicates(subset=subset, keep=keep_val)
        removed = before - len(result)

        return MethodResult(
            df=result, success=True,
            message=f"删除了 {removed} 行重复数据",
            metrics={"rows_removed": removed, "rows_remaining": len(result)},
        )


# ======================================================================
# 4. NormalizeTextMethod
# ======================================================================
class NormalizeTextMethod(BaseMethod):
    @property
    def name(self) -> str:
        return "normalize_text"

    @property
    def description(self) -> str:
        return "文本列标准化。"

    @property
    def category(self) -> str:
        return "cleaning"

    @property
    def parameters(self) -> List[ParameterDef]:
        return [
            ParameterDef(name="columns", type="list", default=None,
                         description="文本列"),
            ParameterDef(name="lower", type="bool", default=True,
                         description="转小写"),
            ParameterDef(name="strip", type="bool", default=True,
                         description="去首尾空白"),
            ParameterDef(name="remove_extra_spaces", type="bool", default=True,
                         description="合并多余空格"),
        ]

    def execute(self, df: pd.DataFrame, **kwargs: Any) -> MethodResult:
        columns = kwargs.get("columns")
        to_lower = kwargs.get("lower", True)
        to_strip = kwargs.get("strip", True)
        remove_extra = kwargs.get("remove_extra_spaces", True)

        result = df.copy()
        cols = columns if columns else [c for c in result.columns
                                         if pd.api.types.is_string_dtype(result[c])]

        for c in cols:
            if to_lower:
                result[c] = result[c].astype(str).str.lower()
            if to_strip:
                result[c] = result[c].astype(str).str.strip()
            if remove_extra:
                result[c] = result[c].astype(str).str.replace(r'\s+', ' ', regex=True)

        return MethodResult(df=result, success=True,
                            message=f"文本标准化完成，处理了 {len(cols)} 列",
                            metrics={"columns_processed": len(cols)})


# ======================================================================
# 5. ConvertTypesMethod
# ======================================================================
class ConvertTypesMethod(BaseMethod):
    @property
    def name(self) -> str:
        return "convert_types"

    @property
    def description(self) -> str:
        return "转换列数据类型。"

    @property
    def category(self) -> str:
        return "cleaning"

    @property
    def parameters(self) -> List[ParameterDef]:
        return [
            ParameterDef(name="type_map", type="dict", default=None,
                         description='列类型映射，如 {"col": "int64"}'),
        ]

    def execute(self, df: pd.DataFrame, **kwargs: Any) -> MethodResult:
        type_map = kwargs.get("type_map", {})
        if not type_map:
            return MethodResult(df=df, success=False, message="未指定 type_map")

        result = df.copy()
        converted = []
        for col, dtype in type_map.items():
            if col not in result.columns:
                continue
            try:
                if dtype == "datetime64":
                    result[col] = pd.to_datetime(result[col])
                elif dtype == "category":
                    result[col] = result[col].astype("category")
                else:
                    result[col] = result[col].astype(dtype)
                converted.append(col)
            except (ValueError, TypeError) as e:
                return MethodResult(df=df, success=False,
                                    message=f"列 {col} 转换失败: {e}")

        return MethodResult(df=result, success=True,
                            message=f"成功转换 {len(converted)} 列",
                            metrics={"converted_columns": converted})


# ======================================================================
# 6. CorrectValuesMethod
# ======================================================================
class CorrectValuesMethod(BaseMethod):
    @property
    def name(self) -> str:
        return "correct_values"

    @property
    def description(self) -> str:
        return "修正数据值。"

    @property
    def category(self) -> str:
        return "cleaning"

    @property
    def parameters(self) -> List[ParameterDef]:
        return [
            ParameterDef(name="corrections", type="dict", default=None,
                         description='修正映射 {"col": {"old": "new"}} 或 {"col": func}'),
        ]

    def execute(self, df: pd.DataFrame, **kwargs: Any) -> MethodResult:
        corrections = kwargs.get("corrections", {})
        if not corrections:
            return MethodResult(df=df, success=False, message="未指定 corrections")

        result = df.copy()
        changes = 0
        for col, mapping in corrections.items():
            if col not in result.columns:
                continue
            if callable(mapping):
                result[col] = result[col].apply(mapping)
                changes += 1
            elif isinstance(mapping, dict):
                result[col] = result[col].replace(mapping)
                changes += 1

        return MethodResult(df=result, success=True,
                            message=f"修正了 {changes} 列",
                            metrics={"columns_corrected": changes})


# ======================================================================
# 7. ValidateValuesMethod
# ======================================================================
class ValidateValuesMethod(BaseMethod):
    @property
    def name(self) -> str:
        return "validate_values"

    @property
    def description(self) -> str:
        return "验证数据值是否符合规则。"

    @property
    def category(self) -> str:
        return "cleaning"

    @property
    def parameters(self) -> List[ParameterDef]:
        return [
            ParameterDef(name="rules", type="dict", default=None,
                         description='验证规则 {"col": {"min":0,"max":100}}'),
        ]

    def execute(self, df: pd.DataFrame, **kwargs: Any) -> MethodResult:
        rules = kwargs.get("rules", {})
        if not rules:
            return MethodResult(df=df, success=False, message="未指定 rules")

        result = df.copy()
        violations: Dict[str, int] = {}
        mask_total = pd.Series(False, index=result.index)

        for col, rule in rules.items():
            if col not in result.columns:
                continue
            col_mask = pd.Series(False, index=result.index)

            if "min" in rule:
                col_mask |= result[col] < rule["min"]
            if "max" in rule:
                col_mask |= result[col] > rule["max"]
            if "allowed" in rule:
                col_mask |= ~result[col].isin(rule["allowed"])
            if "pattern" in rule:
                try:
                    col_mask |= ~result[col].astype(str).str.match(rule["pattern"], na=False)
                except re.error:
                    pass

            violations[col] = int(col_mask.sum())
            mask_total |= col_mask

        result["__valid__"] = ~mask_total
        total_violations = int(mask_total.sum())

        return MethodResult(
            df=result, success=True,
            message=f"验证完成，发现 {total_violations} 条违规记录",
            metrics={"violations": violations, "total_violations": total_violations},
        )


# ======================================================================
# 8. HandleImbalancedMethod
# ======================================================================
class HandleImbalancedMethod(BaseMethod):
    @property
    def name(self) -> str:
        return "handle_imbalanced"

    @property
    def description(self) -> str:
        return "处理类别不平衡数据。"

    @property
    def category(self) -> str:
        return "cleaning"

    @property
    def parameters(self) -> List[ParameterDef]:
        return [
            ParameterDef(name="target_column", type="str", required=True,
                         description="目标列"),
            ParameterDef(name="method", type="str", default="oversample",
                         description="采样方法",
                         options=["oversample", "undersample", "smote"]),
            ParameterDef(name="sampling_strategy", type="str", default="auto",
                         description="采样策略"),
        ]

    def execute(self, df: pd.DataFrame, **kwargs: Any) -> MethodResult:
        target_column = kwargs.get("target_column")
        method = kwargs.get("method", "oversample")
        sampling_strategy = kwargs.get("sampling_strategy", "auto")

        if not target_column:
            return MethodResult(df=df, success=False, message="必须指定 target_column")
        if target_column not in df.columns:
            return MethodResult(df=df, success=False,
                                message=f"列 {target_column} 不存在")

        result = df.copy()
        y = result[target_column]
        X = result.drop(columns=[target_column])

        if method == "oversample":
            from sklearn.utils import resample
            max_count = y.value_counts().max()
            dfs = []
            for cls_val in y.unique():
                cls_df = result[y == cls_val]
                if len(cls_df) < max_count:
                    cls_df = resample(cls_df, replace=True,
                                      n_samples=max_count, random_state=42)
                dfs.append(cls_df)
            result = pd.concat(dfs, ignore_index=True)

        elif method == "undersample":
            from sklearn.utils import resample
            min_count = y.value_counts().min()
            dfs = []
            for cls_val in y.unique():
                cls_df = result[y == cls_val]
                if len(cls_df) > min_count:
                    cls_df = resample(cls_df, replace=False,
                                      n_samples=min_count, random_state=42)
                dfs.append(cls_df)
            result = pd.concat(dfs, ignore_index=True)

        elif method == "smote":
            try:
                from imblearn.over_sampling import SMOTE
            except ImportError:
                raise ImportError(
                    "SMOTE 需要安装 imbalanced-learn: pip install imbalanced-learn")
            smote = SMOTE(sampling_strategy=sampling_strategy, random_state=42)
            X_res, y_res = smote.fit_resample(X, y)
            result = pd.concat([X_res, y_res], axis=1)

        else:
            return MethodResult(df=df, success=False,
                                message=f"未知方法: {method}")

        return MethodResult(
            df=result, success=True,
            message=f"类别平衡处理完成 (方法={method})",
            metrics={"class_distribution": result[target_column].value_counts().to_dict()},
        )


# ======================================================================
# 9. RemoveConstantColumnsMethod
# ======================================================================
class RemoveConstantColumnsMethod(BaseMethod):
    @property
    def name(self) -> str:
        return "remove_constant_columns"

    @property
    def description(self) -> str:
        return "删除常量列（所有值相同的列）。"

    @property
    def category(self) -> str:
        return "cleaning"

    def execute(self, df: pd.DataFrame, **kwargs: Any) -> MethodResult:
        result = df.copy()
        constant_cols = [c for c in result.columns if result[c].nunique() <= 1]
        result = result.drop(columns=constant_cols)

        return MethodResult(
            df=result, success=True,
            message=f"删除了 {len(constant_cols)} 个常量列",
            metrics={"removed_columns": constant_cols},
        )


# ======================================================================
# 10. RemoveHighCardinalityMethod
# ======================================================================
class RemoveHighCardinalityMethod(BaseMethod):
    @property
    def name(self) -> str:
        return "remove_high_cardinality"

    @property
    def description(self) -> str:
        return "删除高基数列。"

    @property
    def category(self) -> str:
        return "cleaning"

    @property
    def parameters(self) -> List[ParameterDef]:
        return [
            ParameterDef(name="threshold", type="int", default=100,
                         description="唯一值数量阈值"),
            ParameterDef(name="columns", type="list", default=None,
                         description="检查的列"),
        ]

    def execute(self, df: pd.DataFrame, **kwargs: Any) -> MethodResult:
        threshold = kwargs.get("threshold", 100)
        columns = kwargs.get("columns")

        result = df.copy()
        cols = columns if columns else result.columns.tolist()
        high_card = [c for c in cols if result[c].nunique() > threshold]
        result = result.drop(columns=high_card)

        return MethodResult(
            df=result, success=True,
            message=f"删除了 {len(high_card)} 个高基数列",
            metrics={"removed_columns": high_card},
        )


# ======================================================================
# 11. EncodeCategoricalMethod
# ======================================================================
class EncodeCategoricalMethod(BaseMethod):
    @property
    def name(self) -> str:
        return "encode_categorical"

    @property
    def description(self) -> str:
        return "编码分类变量。"

    @property
    def category(self) -> str:
        return "cleaning"

    @property
    def parameters(self) -> List[ParameterDef]:
        return [
            ParameterDef(name="columns", type="list", default=None,
                         description="目标列"),
            ParameterDef(name="method", type="str", default="label",
                         description="编码方法",
                         options=["label", "one_hot", "target", "frequency"]),
            ParameterDef(name="target_column", type="str", default=None,
                         description="目标编码时的目标列"),
        ]

    def execute(self, df: pd.DataFrame, **kwargs: Any) -> MethodResult:
        columns = kwargs.get("columns")
        method = kwargs.get("method", "label")
        target_column = kwargs.get("target_column")

        result = df.copy()
        cols = columns if columns else [c for c in result.columns
                                         if not pd.api.types.is_numeric_dtype(result[c])]

        if method == "label":
            from sklearn.preprocessing import LabelEncoder
            for c in cols:
                le = LabelEncoder()
                result[c] = le.fit_transform(result[c].astype(str))

        elif method == "one_hot":
            result = pd.get_dummies(result, columns=cols)

        elif method == "target":
            if not target_column:
                return MethodResult(df=df, success=False,
                                    message="target 编码需要 target_column")
            global_mean = result[target_column].mean()
            for c in cols:
                agg = result.groupby(c)[target_column].mean()
                result[c] = result[c].map(agg).fillna(global_mean)

        elif method == "frequency":
            for c in cols:
                freq = result[c].value_counts(normalize=True)
                result[c] = result[c].map(freq)

        else:
            return MethodResult(df=df, success=False,
                                message=f"未知编码方法: {method}")

        return MethodResult(df=result, success=True,
                            message=f"分类编码完成 (方法={method})",
                            metrics={"encoded_columns": cols})


# ======================================================================
# 12. StandardizeFormatsMethod
# ======================================================================
class StandardizeFormatsMethod(BaseMethod):
    @property
    def name(self) -> str:
        return "standardize_formats"

    @property
    def description(self) -> str:
        return "标准化数据格式。"

    @property
    def category(self) -> str:
        return "cleaning"

    @property
    def parameters(self) -> List[ParameterDef]:
        return [
            ParameterDef(name="columns", type="list", default=None,
                         description="目标列"),
            ParameterDef(name="date_format", type="str", default=None,
                         description="日期格式字符串"),
        ]

    def execute(self, df: pd.DataFrame, **kwargs: Any) -> MethodResult:
        columns = kwargs.get("columns")
        date_format = kwargs.get("date_format")

        result = df.copy()
        cols = columns if columns else result.columns.tolist()
        converted = []

        for c in cols:
            if pd.api.types.is_datetime64_any_dtype(result[c]):
                if date_format:
                    result[c] = result[c].dt.strftime(date_format)
                    converted.append(c)
            else:
                try:
                    parsed = pd.to_datetime(result[c], errors="coerce", infer_datetime_format=True)
                    if parsed.notna().sum() > len(result) * 0.5:
                        if date_format:
                            result[c] = parsed.dt.strftime(date_format)
                        else:
                            result[c] = parsed
                        converted.append(c)
                except (ValueError, TypeError):
                    pass

        return MethodResult(
            df=result, success=True,
            message=f"格式标准化完成，处理了 {len(converted)} 列",
            metrics={"standardized_columns": converted},
        )
