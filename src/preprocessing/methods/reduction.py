"""数据降维与特征选择方法集。"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from ...common.base_method import BaseMethod, MethodResult, ParameterDef


# ======================================================================
# 1. SelectFeaturesMethod
# ======================================================================
class SelectFeaturesMethod(BaseMethod):
    @property
    def name(self) -> str:
        return "select_features"

    @property
    def description(self) -> str:
        return "特征选择。"

    @property
    def category(self) -> str:
        return "reduction"

    @property
    def parameters(self) -> List[ParameterDef]:
        return [
            ParameterDef(name="method", type="str", default="variance",
                         description="选择方法",
                         options=["missing_rate", "variance", "correlation",
                                  "mutual_info", "chi2", "anova"]),
            ParameterDef(name="threshold", type="float", default=0.9,
                         description="阈值"),
            ParameterDef(name="columns", type="list", default=None,
                         description="候选列"),
            ParameterDef(name="target_column", type="str", default=None,
                         description="目标列"),
            ParameterDef(name="n_features", type="int", default=None,
                         description="保留特征数"),
        ]

    def execute(self, df: pd.DataFrame, **kwargs: Any) -> MethodResult:
        method = kwargs.get("method", "variance")
        threshold = kwargs.get("threshold", 0.9)
        columns = kwargs.get("columns")
        target_column = kwargs.get("target_column")
        n_features = kwargs.get("n_features")

        result = df.copy()
        cols = columns if columns else [c for c in result.columns
                                         if pd.api.types.is_numeric_dtype(result[c])]

        if method == "missing_rate":
            missing = result[cols].isna().mean()
            keep = missing[missing <= threshold].index.tolist()
            drop = [c for c in cols if c not in keep]
            result = result.drop(columns=drop)
            return MethodResult(df=result, success=True,
                                message=f"基于缺失率选择了 {len(keep)} 个特征",
                                metrics={"kept": keep, "dropped": drop})

        elif method == "variance":
            variances = result[cols].var()
            if n_features:
                keep = variances.nlargest(n_features).index.tolist()
            else:
                var_threshold = variances.quantile(1 - threshold) if threshold <= 1 else threshold
                keep = variances[variances >= var_threshold].index.tolist()
            drop = [c for c in cols if c not in keep]
            result = result.drop(columns=drop)
            return MethodResult(df=result, success=True,
                                message=f"基于方差选择了 {len(keep)} 个特征",
                                metrics={"kept": keep, "dropped": drop,
                                         "variances": variances.to_dict()})

        elif method == "correlation":
            corr = result[cols].corr().abs()
            upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
            drop = [c for c in upper.columns if any(upper[c] > threshold)]
            keep = [c for c in cols if c not in drop]
            if n_features and len(keep) > n_features:
                keep = keep[:n_features]
            result = result.drop(columns=drop)
            return MethodResult(df=result, success=True,
                                message=f"基于相关性选择了 {len(keep)} 个特征",
                                metrics={"kept": keep, "dropped": drop})

        elif method == "mutual_info":
            if not target_column or target_column not in result.columns:
                return MethodResult(df=df, success=False,
                                    message="mutual_info 需要 target_column")
            from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
            X = result[cols].fillna(0)
            y = result[target_column]
            if pd.api.types.is_numeric_dtype(y) and y.nunique() > 20:
                mi = mutual_info_regression(X, y, random_state=42)
            else:
                mi = mutual_info_classif(X, y, random_state=42)
            mi_series = pd.Series(mi, index=cols)
            if n_features:
                keep = mi_series.nlargest(n_features).index.tolist()
            else:
                keep = mi_series[mi_series > threshold].index.tolist()
                if not keep:
                    keep = mi_series.nlargest(max(1, int(len(cols) * 0.5))).index.tolist()
            drop = [c for c in cols if c not in keep]
            result = result.drop(columns=drop)
            return MethodResult(df=result, success=True,
                                message=f"基于互信息选择了 {len(keep)} 个特征",
                                metrics={"kept": keep, "dropped": drop,
                                         "mi_scores": mi_series.to_dict()})

        elif method == "chi2":
            if not target_column or target_column not in result.columns:
                return MethodResult(df=df, success=False,
                                    message="chi2 需要 target_column")
            from sklearn.feature_selection import chi2, SelectKBest
            X = result[cols].fillna(0).abs()
            y = result[target_column]
            k = n_features if n_features else max(1, int(len(cols) * 0.5))
            selector = SelectKBest(chi2, k=min(k, len(cols)))
            selector.fit(X, y)
            keep_mask = selector.get_support()
            keep = [c for c, m in zip(cols, keep_mask) if m]
            drop = [c for c in cols if c not in keep]
            result = result.drop(columns=drop)
            return MethodResult(df=result, success=True,
                                message=f"基于卡方检验选择了 {len(keep)} 个特征",
                                metrics={"kept": keep, "dropped": drop})

        elif method == "anova":
            if not target_column or target_column not in result.columns:
                return MethodResult(df=df, success=False,
                                    message="anova 需要 target_column")
            from sklearn.feature_selection import f_classif, SelectKBest
            X = result[cols].fillna(0)
            y = result[target_column]
            k = n_features if n_features else max(1, int(len(cols) * 0.5))
            selector = SelectKBest(f_classif, k=min(k, len(cols)))
            selector.fit(X, y)
            keep_mask = selector.get_support()
            keep = [c for c, m in zip(cols, keep_mask) if m]
            drop = [c for c in cols if c not in keep]
            result = result.drop(columns=drop)
            return MethodResult(df=result, success=True,
                                message=f"基于 ANOVA 选择了 {len(keep)} 个特征",
                                metrics={"kept": keep, "dropped": drop})

        return MethodResult(df=df, success=False,
                            message=f"未知方法: {method}")


# ======================================================================
# 2. PcaMethod
# ======================================================================
class PcaMethod(BaseMethod):
    @property
    def name(self) -> str:
        return "pca"

    @property
    def description(self) -> str:
        return "主成分分析降维。"

    @property
    def category(self) -> str:
        return "reduction"

    @property
    def parameters(self) -> List[ParameterDef]:
        return [
            ParameterDef(name="n_components", type="int", default=2,
                         description="主成分数"),
            ParameterDef(name="columns", type="list", default=None,
                         description="目标列"),
            ParameterDef(name="keep_non_numeric", type="bool", default=True,
                         description="保留非数值列"),
        ]

    def execute(self, df: pd.DataFrame, **kwargs: Any) -> MethodResult:
        n_components = kwargs.get("n_components", 2)
        columns = kwargs.get("columns")
        keep_non_numeric = kwargs.get("keep_non_numeric", True)

        result = df.copy()
        num_cols = columns if columns else [c for c in result.columns
                                             if pd.api.types.is_numeric_dtype(result[c])]

        from sklearn.decomposition import PCA
        pca = PCA(n_components=min(n_components, len(num_cols)))
        transformed = pca.fit_transform(result[num_cols].fillna(0))
        pca_cols = [f"PC{i+1}" for i in range(transformed.shape[1])]
        pca_df = pd.DataFrame(transformed, columns=pca_cols, index=result.index)

        if keep_non_numeric:
            non_num = [c for c in result.columns if c not in num_cols]
            result = pd.concat([result[non_num].reset_index(drop=True),
                                pca_df.reset_index(drop=True)], axis=1)
        else:
            result = pca_df

        return MethodResult(
            df=result, success=True,
            message=f"PCA 降维完成 (n_components={transformed.shape[1]})",
            metrics={"explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
                     "cumulative_variance": np.cumsum(pca.explained_variance_ratio_).tolist()},
        )


# ======================================================================
# 3. TsneMethod
# ======================================================================
class TsneMethod(BaseMethod):
    @property
    def name(self) -> str:
        return "tsne"

    @property
    def description(self) -> str:
        return "t-SNE 降维。"

    @property
    def category(self) -> str:
        return "reduction"

    @property
    def parameters(self) -> List[ParameterDef]:
        return [
            ParameterDef(name="n_components", type="int", default=2,
                         description="目标维度"),
            ParameterDef(name="columns", type="list", default=None,
                         description="目标列"),
            ParameterDef(name="perplexity", type="float", default=30.0,
                         description="困惑度"),
        ]

    def execute(self, df: pd.DataFrame, **kwargs: Any) -> MethodResult:
        n_components = kwargs.get("n_components", 2)
        columns = kwargs.get("columns")
        perplexity = kwargs.get("perplexity", 30.0)

        result = df.copy()
        cols = columns if columns else [c for c in result.columns
                                         if pd.api.types.is_numeric_dtype(result[c])]

        from sklearn.manifold import TSNE
        perp = min(perplexity, len(result) - 1)
        tsne = TSNE(n_components=n_components, perplexity=perp, random_state=42)
        transformed = tsne.fit_transform(result[cols].fillna(0))
        tsne_cols = [f"TSNE{i+1}" for i in range(n_components)]
        tsne_df = pd.DataFrame(transformed, columns=tsne_cols, index=result.index)

        non_num = [c for c in result.columns if c not in cols]
        result = pd.concat([result[non_num].reset_index(drop=True),
                            tsne_df.reset_index(drop=True)], axis=1)

        return MethodResult(df=result, success=True,
                            message=f"t-SNE 降维完成 (n_components={n_components})",
                            metrics={"tsne_columns": tsne_cols})


# ======================================================================
# 4. LdaMethod
# ======================================================================
class LdaMethod(BaseMethod):
    @property
    def name(self) -> str:
        return "lda"

    @property
    def description(self) -> str:
        return "线性判别分析降维。"

    @property
    def category(self) -> str:
        return "reduction"

    @property
    def parameters(self) -> List[ParameterDef]:
        return [
            ParameterDef(name="n_components", type="int", default=None,
                         description="目标维度"),
            ParameterDef(name="columns", type="list", default=None,
                         description="特征列"),
            ParameterDef(name="target_column", type="str", required=True,
                         description="目标列"),
        ]

    def execute(self, df: pd.DataFrame, **kwargs: Any) -> MethodResult:
        n_components = kwargs.get("n_components")
        columns = kwargs.get("columns")
        target_column = kwargs.get("target_column")

        if not target_column or target_column not in df.columns:
            return MethodResult(df=df, success=False,
                                message=f"必须指定有效的 target_column")

        result = df.copy()
        cols = columns if columns else [c for c in result.columns
                                         if pd.api.types.is_numeric_dtype(result[c])
                                         and c != target_column]

        X = result[cols].fillna(0)
        y = result[target_column]

        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
        n_cls = y.nunique()
        n_comp = n_components if n_components else min(n_cls - 1, len(cols))

        lda = LinearDiscriminantAnalysis(n_components=n_comp)
        transformed = lda.fit_transform(X, y)
        lda_cols = [f"LD{i+1}" for i in range(transformed.shape[1])]
        lda_df = pd.DataFrame(transformed, columns=lda_cols, index=result.index)

        non_feat = [c for c in result.columns if c not in cols]
        result = pd.concat([result[non_feat].reset_index(drop=True),
                            lda_df.reset_index(drop=True)], axis=1)

        return MethodResult(df=result, success=True,
                            message=f"LDA 降维完成 (n_components={transformed.shape[1]})",
                            metrics={"explained_variance_ratio": lda.explained_variance_ratio_.tolist()})


# ======================================================================
# 5. SampleMethod
# ======================================================================
class SampleMethod(BaseMethod):
    @property
    def name(self) -> str:
        return "sample"

    @property
    def description(self) -> str:
        return "数据采样。"

    @property
    def category(self) -> str:
        return "reduction"

    @property
    def parameters(self) -> List[ParameterDef]:
        return [
            ParameterDef(name="n", type="int", default=None,
                         description="采样数量"),
            ParameterDef(name="frac", type="float", default=None,
                         description="采样比例"),
            ParameterDef(name="method", type="str", default="random",
                         description="采样方法",
                         options=["random", "stratified", "systematic"]),
            ParameterDef(name="stratify", type="str", default=None,
                         description="分层列"),
            ParameterDef(name="random_state", type="int", default=42,
                         description="随机种子"),
        ]

    def execute(self, df: pd.DataFrame, **kwargs: Any) -> MethodResult:
        n = kwargs.get("n")
        frac = kwargs.get("frac")
        method = kwargs.get("method", "random")
        stratify = kwargs.get("stratify")
        random_state = kwargs.get("random_state", 42)

        if not n and not frac:
            return MethodResult(df=df, success=False,
                                message="必须指定 n 或 frac")

        if method == "random":
            result = df.sample(n=n, frac=frac, random_state=random_state)

        elif method == "stratified":
            if not stratify or stratify not in df.columns:
                return MethodResult(df=df, success=False,
                                    message="分层采样需要 stratify 列")
            result = df.groupby(stratify, group_keys=False).apply(
                lambda x: x.sample(frac=frac, n=n, random_state=random_state))

        elif method == "systematic":
            total = len(df)
            size = n if n else int(total * frac)
            step = max(1, total // size)
            indices = list(range(0, total, step))[:size]
            result = df.iloc[indices]

        else:
            return MethodResult(df=df, success=False,
                                message=f"未知采样方法: {method}")

        return MethodResult(
            df=result.reset_index(drop=True), success=True,
            message=f"采样完成 (方法={method}, 样本数={len(result)})",
            metrics={"sample_size": len(result), "original_size": len(df)},
        )


# ======================================================================
# 6. OptimizeMemoryMethod
# ======================================================================
class OptimizeMemoryMethod(BaseMethod):
    @property
    def name(self) -> str:
        return "optimize_memory"

    @property
    def description(self) -> str:
        return "优化 DataFrame 内存使用。"

    @property
    def category(self) -> str:
        return "reduction"

    def execute(self, df: pd.DataFrame, **kwargs: Any) -> MethodResult:
        result = df.copy()
        before_mem = result.memory_usage(deep=True).sum()

        for c in result.columns:
            col = result[c]
            if pd.api.types.is_integer_dtype(col):
                c_min, c_max = col.min(), col.max()
                if c_min >= 0:
                    if c_max <= 255:
                        result[c] = col.astype(np.uint8)
                    elif c_max <= 65535:
                        result[c] = col.astype(np.uint16)
                    elif c_max <= 4294967295:
                        result[c] = col.astype(np.uint32)
                else:
                    if -128 <= c_min and c_max <= 127:
                        result[c] = col.astype(np.int8)
                    elif -32768 <= c_min and c_max <= 32767:
                        result[c] = col.astype(np.int16)
                    elif -2147483648 <= c_min and c_max <= 2147483647:
                        result[c] = col.astype(np.int32)

            elif pd.api.types.is_float_dtype(col):
                c_min, c_max = col.min(), col.max()
                if np.finfo(np.float32).min <= c_min and c_max <= np.finfo(np.float32).max:
                    result[c] = col.astype(np.float32)

            elif col.dtype == object:
                nunique = col.nunique()
                if nunique / len(col) < 0.5:
                    result[c] = col.astype("category")

        after_mem = result.memory_usage(deep=True).sum()
        saved = before_mem - after_mem

        return MethodResult(
            df=result, success=True,
            message=f"内存优化完成，节省 {saved / 1024:.1f} KB",
            metrics={"before_memory_kb": before_mem / 1024,
                     "after_memory_kb": after_mem / 1024,
                     "saved_kb": saved / 1024},
        )


# ======================================================================
# 7. RemoveCollinearMethod
# ======================================================================
class RemoveCollinearMethod(BaseMethod):
    @property
    def name(self) -> str:
        return "remove_collinear"

    @property
    def description(self) -> str:
        return "删除共线性列。"

    @property
    def category(self) -> str:
        return "reduction"

    @property
    def parameters(self) -> List[ParameterDef]:
        return [
            ParameterDef(name="threshold", type="float", default=0.95,
                         description="相关性阈值"),
            ParameterDef(name="columns", type="list", default=None,
                         description="检查的列"),
        ]

    def execute(self, df: pd.DataFrame, **kwargs: Any) -> MethodResult:
        threshold = kwargs.get("threshold", 0.95)
        columns = kwargs.get("columns")

        result = df.copy()
        cols = columns if columns else [c for c in result.columns
                                         if pd.api.types.is_numeric_dtype(result[c])]

        corr = result[cols].corr().abs()
        upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        drop = [c for c in upper.columns if any(upper[c] > threshold)]
        result = result.drop(columns=drop)

        return MethodResult(df=result, success=True,
                            message=f"删除了 {len(drop)} 个共线性列",
                            metrics={"removed_columns": drop,
                                     "threshold": threshold})


# ======================================================================
# 8. FeatureImportanceSelectMethod
# ======================================================================
class FeatureImportanceSelectMethod(BaseMethod):
    @property
    def name(self) -> str:
        return "feature_importance_select"

    @property
    def description(self) -> str:
        return "基于特征重要性的特征选择。"

    @property
    def category(self) -> str:
        return "reduction"

    @property
    def parameters(self) -> List[ParameterDef]:
        return [
            ParameterDef(name="target_column", type="str", required=True,
                         description="目标列"),
            ParameterDef(name="n_features", type="int", default=None,
                         description="保留特征数"),
            ParameterDef(name="model_type", type="str", default="random_forest",
                         description="模型类型"),
        ]

    def execute(self, df: pd.DataFrame, **kwargs: Any) -> MethodResult:
        target_column = kwargs.get("target_column")
        n_features = kwargs.get("n_features")
        model_type = kwargs.get("model_type", "random_forest")

        if not target_column or target_column not in df.columns:
            return MethodResult(df=df, success=False,
                                message=f"必须指定有效的 target_column")

        result = df.copy()
        feat_cols = [c for c in result.columns
                     if c != target_column and pd.api.types.is_numeric_dtype(result[c])]
        X = result[feat_cols].fillna(0)
        y = result[target_column]

        if model_type == "random_forest":
            from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
            if pd.api.types.is_numeric_dtype(y) and y.nunique() > 20:
                model = RandomForestRegressor(n_estimators=100, random_state=42)
            else:
                model = RandomForestClassifier(n_estimators=100, random_state=42)
        elif model_type == "gradient_boosting":
            from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
            if pd.api.types.is_numeric_dtype(y) and y.nunique() > 20:
                model = GradientBoostingRegressor(n_estimators=100, random_state=42)
            else:
                model = GradientBoostingClassifier(n_estimators=100, random_state=42)
        else:
            return MethodResult(df=df, success=False,
                                message=f"不支持的模型类型: {model_type}")

        model.fit(X, y)
        importances = pd.Series(model.feature_importances_, index=feat_cols)
        importances = importances.sort_values(ascending=False)

        keep = importances.head(n_features).index.tolist() if n_features else importances[importances > 0].index.tolist()
        drop = [c for c in feat_cols if c not in keep]
        result = result.drop(columns=drop)

        return MethodResult(
            df=result, success=True,
            message=f"特征重要性选择了 {len(keep)} 个特征",
            metrics={"kept": keep, "dropped": drop,
                     "importances": importances.to_dict()},
        )


# ======================================================================
# 9. VarianceInflationFactorMethod
# ======================================================================
class VarianceInflationFactorMethod(BaseMethod):
    @property
    def name(self) -> str:
        return "variance_inflation_factor"

    @property
    def description(self) -> str:
        return "计算方差膨胀因子。"

    @property
    def category(self) -> str:
        return "reduction"

    @property
    def parameters(self) -> List[ParameterDef]:
        return [
            ParameterDef(name="columns", type="list", default=None,
                         description="检查的列"),
            ParameterDef(name="threshold", type="float", default=10.0,
                         description="VIF 阈值"),
        ]

    def execute(self, df: pd.DataFrame, **kwargs: Any) -> MethodResult:
        columns = kwargs.get("columns")
        threshold = kwargs.get("threshold", 10.0)

        result = df.copy()
        cols = columns if columns else [c for c in result.columns
                                         if pd.api.types.is_numeric_dtype(result[c])]

        from statsmodels.stats.outliers_influence import variance_inflation_factor
        X = result[cols].dropna()
        vif_data = {}
        for i, col in enumerate(cols):
            try:
                vif_data[col] = float(variance_inflation_factor(X.values, i))
            except Exception:
                vif_data[col] = float("inf")

        high_vif = {k: v for k, v in vif_data.items() if v > threshold}

        return MethodResult(
            df=df, success=True,
            message=f"VIF 计算完成，{len(high_vif)} 个变量 VIF > {threshold}",
            metrics={"vif_values": vif_data, "high_vif": high_vif},
        )
