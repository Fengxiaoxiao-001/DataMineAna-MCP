"""Regression model methods - 15 algorithms implementing BaseMethod."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from ...common.base_method import BaseMethod, MethodResult, ParameterDef


def _split_data(
    df: pd.DataFrame,
    target_column: str,
    feature_columns: Optional[List[str]] = None,
    test_size: float = 0.2,
    random_state: int = 42,
):
    """Split DataFrame into train/test sets."""
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found")
    if feature_columns:
        feat_cols = [c for c in feature_columns if c in df.columns and c != target_column]
    else:
        feat_cols = [c for c in df.select_dtypes(include="number").columns if c != target_column]
    if not feat_cols:
        raise ValueError("No numeric feature columns available")
    cols = feat_cols + [target_column]
    df_clean = df[cols].dropna()
    X = df_clean[feat_cols]
    y = df_clean[target_column]
    return train_test_split(X, y, test_size=test_size, random_state=random_state), feat_cols


def _calc_metrics(y_true, y_pred) -> Dict[str, float]:
    """Calculate regression metrics."""
    from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    r2 = float(r2_score(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    nonzero = y_true != 0
    if nonzero.any():
        mape = float(np.mean(np.abs((y_true[nonzero] - y_pred[nonzero]) / y_true[nonzero])) * 100)
    else:
        mape = float("nan")
    return {"r2": r2, "rmse": rmse, "mae": mae, "mape": mape}


def _build_result(y_test, y_pred, model_name, extra_metrics=None):
    metrics = _calc_metrics(y_test, y_pred)
    if extra_metrics:
        metrics.update(extra_metrics)
    predictions_df = pd.DataFrame({
        "actual": y_test.values,
        "predicted": y_pred,
        "residual": y_test.values - y_pred,
    })
    return MethodResult(
        df=predictions_df, success=True, message=f"{model_name} training complete",
        metrics=metrics, details={"n_test": len(y_test)},
    )


_STD_PARAMS = [
    ParameterDef(name="target_column", type="str", required=True, description="Target column name"),
    ParameterDef(name="feature_columns", type="list", required=False, default=None, description="Feature column names"),
    ParameterDef(name="test_size", type="float", required=False, default=0.2, description="Test set ratio"),
    ParameterDef(name="random_state", type="int", required=False, default=42, description="Random seed"),
]


def _std_kwargs(kwargs):
    return (
        kwargs["target_column"],
        kwargs.get("feature_columns"),
        kwargs.get("test_size", 0.2),
        kwargs.get("random_state", 42),
    )


class LinearRegressionMethod(BaseMethod):
    @property
    def name(self): return "linear_regression"
    @property
    def description(self): return "Ordinary least squares linear regression"
    @property
    def category(self): return "regression"
    @property
    def parameters(self): return list(_STD_PARAMS)

    def execute(self, df, **kwargs):
        from sklearn.linear_model import LinearRegression
        tc, fc, ts, rs = _std_kwargs(kwargs)
        (X_tr, X_te, y_tr, y_te), feat = _split_data(df, tc, fc, ts, rs)
        m = LinearRegression(); m.fit(X_tr, y_tr); yp = m.predict(X_te)
        return _build_result(y_te, yp, "linear_regression",
            {"coefficients": dict(zip(feat, m.coef_.tolist())), "intercept": float(m.intercept_)})


class RidgeMethod(BaseMethod):
    @property
    def name(self): return "ridge_regression"
    @property
    def description(self): return "Ridge regression (L2 regularization)"
    @property
    def category(self): return "regression"
    @property
    def parameters(self):
        return list(_STD_PARAMS) + [ParameterDef(name="alpha", type="float", required=False, default=1.0, description="Regularization strength")]

    def execute(self, df, **kwargs):
        from sklearn.linear_model import Ridge
        tc, fc, ts, rs = _std_kwargs(kwargs)
        alpha = kwargs.get("alpha", 1.0)
        (X_tr, X_te, y_tr, y_te), feat = _split_data(df, tc, fc, ts, rs)
        m = Ridge(alpha=alpha); m.fit(X_tr, y_tr); yp = m.predict(X_te)
        return _build_result(y_te, yp, "ridge_regression",
            {"alpha": alpha, "coefficients": dict(zip(feat, m.coef_.tolist())), "intercept": float(m.intercept_)})


class LassoMethod(BaseMethod):
    @property
    def name(self): return "lasso_regression"
    @property
    def description(self): return "Lasso regression (L1 regularization)"
    @property
    def category(self): return "regression"
    @property
    def parameters(self):
        return list(_STD_PARAMS) + [ParameterDef(name="alpha", type="float", required=False, default=1.0, description="Regularization strength")]

    def execute(self, df, **kwargs):
        from sklearn.linear_model import Lasso
        tc, fc, ts, rs = _std_kwargs(kwargs)
        alpha = kwargs.get("alpha", 1.0)
        (X_tr, X_te, y_tr, y_te), feat = _split_data(df, tc, fc, ts, rs)
        m = Lasso(alpha=alpha); m.fit(X_tr, y_tr); yp = m.predict(X_te)
        return _build_result(y_te, yp, "lasso_regression",
            {"alpha": alpha, "coefficients": dict(zip(feat, m.coef_.tolist())), "intercept": float(m.intercept_)})


class ElasticNetMethod(BaseMethod):
    @property
    def name(self): return "elastic_net"
    @property
    def description(self): return "Elastic Net regression (L1 + L2 regularization)"
    @property
    def category(self): return "regression"
    @property
    def parameters(self):
        return list(_STD_PARAMS) + [
            ParameterDef(name="alpha", type="float", required=False, default=1.0, description="Regularization strength"),
            ParameterDef(name="l1_ratio", type="float", required=False, default=0.5, description="L1 ratio"),
        ]

    def execute(self, df, **kwargs):
        from sklearn.linear_model import ElasticNet
        tc, fc, ts, rs = _std_kwargs(kwargs)
        alpha = kwargs.get("alpha", 1.0); l1r = kwargs.get("l1_ratio", 0.5)
        (X_tr, X_te, y_tr, y_te), feat = _split_data(df, tc, fc, ts, rs)
        m = ElasticNet(alpha=alpha, l1_ratio=l1r); m.fit(X_tr, y_tr); yp = m.predict(X_te)
        return _build_result(y_te, yp, "elastic_net",
            {"alpha": alpha, "l1_ratio": l1r, "coefficients": dict(zip(feat, m.coef_.tolist())), "intercept": float(m.intercept_)})


class BayesianRidgeMethod(BaseMethod):
    @property
    def name(self): return "bayesian_ridge"
    @property
    def description(self): return "Bayesian Ridge regression"
    @property
    def category(self): return "regression"
    @property
    def parameters(self): return list(_STD_PARAMS)

    def execute(self, df, **kwargs):
        from sklearn.linear_model import BayesianRidge
        tc, fc, ts, rs = _std_kwargs(kwargs)
        (X_tr, X_te, y_tr, y_te), feat = _split_data(df, tc, fc, ts, rs)
        m = BayesianRidge(); m.fit(X_tr, y_tr); yp = m.predict(X_te)
        return _build_result(y_te, yp, "bayesian_ridge",
            {"coefficients": dict(zip(feat, m.coef_.tolist())), "intercept": float(m.intercept_)})


class HuberMethod(BaseMethod):
    @property
    def name(self): return "huber_regression"
    @property
    def description(self): return "Huber regression (robust to outliers)"
    @property
    def category(self): return "regression"
    @property
    def parameters(self): return list(_STD_PARAMS)

    def execute(self, df, **kwargs):
        from sklearn.linear_model import HuberRegressor
        tc, fc, ts, rs = _std_kwargs(kwargs)
        (X_tr, X_te, y_tr, y_te), feat = _split_data(df, tc, fc, ts, rs)
        m = HuberRegressor(); m.fit(X_tr, y_tr); yp = m.predict(X_te)
        return _build_result(y_te, yp, "huber_regression",
            {"coefficients": dict(zip(feat, m.coef_.tolist())), "intercept": float(m.intercept_)})


class QuantileRegressionMethod(BaseMethod):
    @property
    def name(self): return "quantile_regression"
    @property
    def description(self): return "Quantile regression"
    @property
    def category(self): return "regression"
    @property
    def parameters(self):
        return list(_STD_PARAMS) + [ParameterDef(name="quantile", type="float", required=False, default=0.5, description="Quantile (0-1)")]

    def execute(self, df, **kwargs):
        from sklearn.linear_model import QuantileRegressor
        tc, fc, ts, rs = _std_kwargs(kwargs)
        quantile = kwargs.get("quantile", 0.5)
        (X_tr, X_te, y_tr, y_te), feat = _split_data(df, tc, fc, ts, rs)
        m = QuantileRegressor(quantile=quantile); m.fit(X_tr, y_tr); yp = m.predict(X_te)
        return _build_result(y_te, yp, "quantile_regression",
            {"quantile": quantile, "coefficients": dict(zip(feat, m.coef_.tolist())), "intercept": float(m.intercept_)})


class SvrMethod(BaseMethod):
    @property
    def name(self): return "svr"
    @property
    def description(self): return "Support Vector Regression (SVR)"
    @property
    def category(self): return "regression"
    @property
    def parameters(self):
        return list(_STD_PARAMS) + [
            ParameterDef(name="kernel", type="str", required=False, default="rbf", description="Kernel function", options=["linear", "poly", "rbf", "sigmoid"]),
            ParameterDef(name="C", type="float", required=False, default=1.0, description="Penalty parameter"),
        ]

    def execute(self, df, **kwargs):
        from sklearn.svm import SVR
        from sklearn.preprocessing import StandardScaler
        tc, fc, ts, rs = _std_kwargs(kwargs)
        kernel = kwargs.get("kernel", "rbf"); C = kwargs.get("C", 1.0)
        (X_tr, X_te, y_tr, y_te), feat = _split_data(df, tc, fc, ts, rs)
        sx = StandardScaler(); X_trs = sx.fit_transform(X_tr); X_tes = sx.transform(X_te)
        sy = StandardScaler(); y_trs = sy.fit_transform(y_tr.values.reshape(-1, 1)).ravel()
        m = SVR(kernel=kernel, C=C); m.fit(X_trs, y_trs)
        yp = sy.inverse_transform(m.predict(X_tes).reshape(-1, 1)).ravel()
        return _build_result(y_te, yp, "svr", {"kernel": kernel, "C": C, "scaled": True})


class DecisionTreeRegressorMethod(BaseMethod):
    @property
    def name(self): return "decision_tree_regression"
    @property
    def description(self): return "Decision tree regression"
    @property
    def category(self): return "regression"
    @property
    def parameters(self):
        return list(_STD_PARAMS) + [ParameterDef(name="max_depth", type="int", required=False, default=None, description="Maximum depth")]

    def execute(self, df, **kwargs):
        from sklearn.tree import DecisionTreeRegressor
        tc, fc, ts, rs = _std_kwargs(kwargs)
        md = kwargs.get("max_depth", None)
        (X_tr, X_te, y_tr, y_te), feat = _split_data(df, tc, fc, ts, rs)
        m = DecisionTreeRegressor(max_depth=md, random_state=rs); m.fit(X_tr, y_tr); yp = m.predict(X_te)
        return _build_result(y_te, yp, "decision_tree_regression",
            {"feature_importance": dict(zip(feat, m.feature_importances_.tolist())), "max_depth": md})


class RandomForestRegressorMethod(BaseMethod):
    @property
    def name(self): return "random_forest_regression"
    @property
    def description(self): return "Random forest regression"
    @property
    def category(self): return "regression"
    @property
    def parameters(self):
        return list(_STD_PARAMS) + [
            ParameterDef(name="n_estimators", type="int", required=False, default=100, description="Number of trees"),
            ParameterDef(name="max_depth", type="int", required=False, default=None, description="Maximum depth"),
        ]

    def execute(self, df, **kwargs):
        from sklearn.ensemble import RandomForestRegressor
        tc, fc, ts, rs = _std_kwargs(kwargs)
        ne = kwargs.get("n_estimators", 100); md = kwargs.get("max_depth", None)
        (X_tr, X_te, y_tr, y_te), feat = _split_data(df, tc, fc, ts, rs)
        m = RandomForestRegressor(n_estimators=ne, max_depth=md, random_state=rs); m.fit(X_tr, y_tr); yp = m.predict(X_te)
        return _build_result(y_te, yp, "random_forest_regression",
            {"feature_importance": dict(zip(feat, m.feature_importances_.tolist())), "n_estimators": ne, "max_depth": md})


class GradientBoostingRegressorMethod(BaseMethod):
    @property
    def name(self): return "gradient_boosting_regression"
    @property
    def description(self): return "Gradient Boosting regression"
    @property
    def category(self): return "regression"
    @property
    def parameters(self):
        return list(_STD_PARAMS) + [
            ParameterDef(name="n_estimators", type="int", required=False, default=100, description="Number of boosting stages"),
            ParameterDef(name="learning_rate", type="float", required=False, default=0.1, description="Learning rate"),
            ParameterDef(name="max_depth", type="int", required=False, default=3, description="Maximum depth"),
        ]

    def execute(self, df, **kwargs):
        from sklearn.ensemble import GradientBoostingRegressor
        tc, fc, ts, rs = _std_kwargs(kwargs)
        ne = kwargs.get("n_estimators", 100); lr = kwargs.get("learning_rate", 0.1); md = kwargs.get("max_depth", 3)
        (X_tr, X_te, y_tr, y_te), feat = _split_data(df, tc, fc, ts, rs)
        m = GradientBoostingRegressor(n_estimators=ne, learning_rate=lr, max_depth=md, random_state=rs)
        m.fit(X_tr, y_tr); yp = m.predict(X_te)
        return _build_result(y_te, yp, "gradient_boosting_regression",
            {"feature_importance": dict(zip(feat, m.feature_importances_.tolist())), "n_estimators": ne, "learning_rate": lr, "max_depth": md})


class XGBoostRegressorMethod(BaseMethod):
    @property
    def name(self): return "xgboost_regression"
    @property
    def description(self): return "XGBoost regression (fallback to GradientBoosting)"
    @property
    def category(self): return "regression"
    @property
    def parameters(self):
        return list(_STD_PARAMS) + [
            ParameterDef(name="n_estimators", type="int", required=False, default=100, description="Number of boosting stages"),
            ParameterDef(name="learning_rate", type="float", required=False, default=0.1, description="Learning rate"),
            ParameterDef(name="max_depth", type="int", required=False, default=3, description="Maximum depth"),
        ]

    def execute(self, df, **kwargs):
        tc, fc, ts, rs = _std_kwargs(kwargs)
        ne = kwargs.get("n_estimators", 100); lr = kwargs.get("learning_rate", 0.1); md = kwargs.get("max_depth", 3)
        (X_tr, X_te, y_tr, y_te), feat = _split_data(df, tc, fc, ts, rs)
        try:
            from xgboost import XGBRegressor
            m = XGBRegressor(n_estimators=ne, learning_rate=lr, max_depth=md, random_state=rs, verbosity=0)
            mn = "xgboost_regression"
        except ImportError:
            from sklearn.ensemble import GradientBoostingRegressor
            m = GradientBoostingRegressor(n_estimators=ne, learning_rate=lr, max_depth=md, random_state=rs)
            mn = "xgboost_regression (fallback: GradientBoosting)"
        m.fit(X_tr, y_tr); yp = m.predict(X_te)
        return _build_result(y_te, yp, mn,
            {"feature_importance": dict(zip(feat, m.feature_importances_.tolist())), "n_estimators": ne, "learning_rate": lr, "max_depth": md})


class LightGBMRegressorMethod(BaseMethod):
    @property
    def name(self): return "lightgbm_regression"
    @property
    def description(self): return "LightGBM regression (fallback to GradientBoosting)"
    @property
    def category(self): return "regression"
    @property
    def parameters(self):
        return list(_STD_PARAMS) + [
            ParameterDef(name="n_estimators", type="int", required=False, default=100, description="Number of boosting stages"),
            ParameterDef(name="learning_rate", type="float", required=False, default=0.1, description="Learning rate"),
            ParameterDef(name="max_depth", type="int", required=False, default=3, description="Maximum depth"),
        ]

    def execute(self, df, **kwargs):
        tc, fc, ts, rs = _std_kwargs(kwargs)
        ne = kwargs.get("n_estimators", 100); lr = kwargs.get("learning_rate", 0.1); md = kwargs.get("max_depth", 3)
        (X_tr, X_te, y_tr, y_te), feat = _split_data(df, tc, fc, ts, rs)
        try:
            from lightgbm import LGBMRegressor
            m = LGBMRegressor(n_estimators=ne, learning_rate=lr, max_depth=md, random_state=rs, verbose=-1)
            mn = "lightgbm_regression"
        except ImportError:
            from sklearn.ensemble import GradientBoostingRegressor
            m = GradientBoostingRegressor(n_estimators=ne, learning_rate=lr, max_depth=md, random_state=rs)
            mn = "lightgbm_regression (fallback: GradientBoosting)"
        m.fit(X_tr, y_tr); yp = m.predict(X_te)
        return _build_result(y_te, yp, mn,
            {"feature_importance": dict(zip(feat, m.feature_importances_.tolist())), "n_estimators": ne, "learning_rate": lr, "max_depth": md})


class KnnRegressorMethod(BaseMethod):
    @property
    def name(self): return "knn_regression"
    @property
    def description(self): return "K-Nearest Neighbors regression"
    @property
    def category(self): return "regression"
    @property
    def parameters(self):
        return list(_STD_PARAMS) + [
            ParameterDef(name="n_neighbors", type="int", required=False, default=5, description="Number of neighbors"),
            ParameterDef(name="weights", type="str", required=False, default="uniform", description="Weight function", options=["uniform", "distance"]),
        ]

    def execute(self, df, **kwargs):
        from sklearn.neighbors import KNeighborsRegressor
        from sklearn.preprocessing import StandardScaler
        tc, fc, ts, rs = _std_kwargs(kwargs)
        nn = kwargs.get("n_neighbors", 5); w = kwargs.get("weights", "uniform")
        (X_tr, X_te, y_tr, y_te), feat = _split_data(df, tc, fc, ts, rs)
        sx = StandardScaler(); X_trs = sx.fit_transform(X_tr); X_tes = sx.transform(X_te)
        m = KNeighborsRegressor(n_neighbors=nn, weights=w); m.fit(X_trs, y_tr); yp = m.predict(X_tes)
        return _build_result(y_te, yp, "knn_regression", {"n_neighbors": nn, "weights": w, "scaled": True})


class MlpRegressorMethod(BaseMethod):
    @property
    def name(self): return "mlp_regression"
    @property
    def description(self): return "Multi-layer Perceptron regression (neural network)"
    @property
    def category(self): return "regression"
    @property
    def parameters(self):
        return list(_STD_PARAMS) + [
            ParameterDef(name="hidden_layers", type="list", required=False, default=[100], description="Hidden layer sizes"),
            ParameterDef(name="max_iter", type="int", required=False, default=500, description="Maximum iterations"),
        ]

    def execute(self, df, **kwargs):
        from sklearn.neural_network import MLPRegressor
        from sklearn.preprocessing import StandardScaler
        tc, fc, ts, rs = _std_kwargs(kwargs)
        hl = kwargs.get("hidden_layers", [100]); mi = kwargs.get("max_iter", 500)
        (X_tr, X_te, y_tr, y_te), feat = _split_data(df, tc, fc, ts, rs)
        sx = StandardScaler(); X_trs = sx.fit_transform(X_tr); X_tes = sx.transform(X_te)
        hls = tuple(hl) if isinstance(hl, list) else (100,)
        m = MLPRegressor(hidden_layer_sizes=hls, max_iter=mi, random_state=rs)
        m.fit(X_trs, y_tr); yp = m.predict(X_tes)
        return _build_result(y_te, yp, "mlp_regression",
            {"hidden_layers": list(hls), "max_iter": mi, "n_iter": int(m.n_iter_), "scaled": True})
