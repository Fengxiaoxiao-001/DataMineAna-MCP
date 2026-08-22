"""Classification model methods - 14 algorithms implementing BaseMethod."""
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


def _calc_cls_metrics(y_true, y_pred) -> Dict[str, Any]:
    from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                                 f1_score, confusion_matrix, classification_report)
    acc = float(accuracy_score(y_true, y_pred))
    avg = "weighted" if len(set(y_true)) > 2 else "binary"
    prec = float(precision_score(y_true, y_pred, average=avg, zero_division=0))
    rec = float(recall_score(y_true, y_pred, average=avg, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, average=avg, zero_division=0))
    cm = confusion_matrix(y_true, y_pred)
    cr = classification_report(y_true, y_pred, zero_division=0)
    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1,
            "confusion_matrix": cm.tolist(), "classification_report": cr}


def _build_cls_result(y_test, y_pred, model_name, extra=None):
    metrics = _calc_cls_metrics(y_test, y_pred)
    if extra:
        metrics.update(extra)
    predictions_df = pd.DataFrame({"actual": y_test.values, "predicted": y_pred})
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


class LogisticMethod(BaseMethod):
    @property
    def name(self): return "logistic_regression"
    @property
    def description(self): return "Logistic regression classifier"
    @property
    def category(self): return "classification"
    @property
    def parameters(self):
        return list(_STD_PARAMS) + [ParameterDef(name="max_iter", type="int", required=False, default=1000, description="Maximum iterations")]

    def execute(self, df, **kwargs):
        from sklearn.linear_model import LogisticRegression
        tc, fc, ts, rs = _std_kwargs(kwargs)
        mi = kwargs.get("max_iter", 1000)
        (X_tr, X_te, y_tr, y_te), feat = _split_data(df, tc, fc, ts, rs)
        m = LogisticRegression(max_iter=mi, random_state=rs); m.fit(X_tr, y_tr); yp = m.predict(X_te)
        return _build_cls_result(y_te, yp, "logistic_regression",
            {"coefficients": dict(zip(feat, m.coef_[0].tolist())), "classes": m.classes_.tolist()})


class LdaClassifierMethod(BaseMethod):
    @property
    def name(self): return "lda_classifier"
    @property
    def description(self): return "Linear Discriminant Analysis classifier"
    @property
    def category(self): return "classification"
    @property
    def parameters(self): return list(_STD_PARAMS)

    def execute(self, df, **kwargs):
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
        tc, fc, ts, rs = _std_kwargs(kwargs)
        (X_tr, X_te, y_tr, y_te), feat = _split_data(df, tc, fc, ts, rs)
        m = LinearDiscriminantAnalysis(); m.fit(X_tr, y_tr); yp = m.predict(X_te)
        return _build_cls_result(y_te, yp, "lda_classifier", {"classes": m.classes_.tolist()})


class QdaClassifierMethod(BaseMethod):
    @property
    def name(self): return "qda_classifier"
    @property
    def description(self): return "Quadratic Discriminant Analysis classifier"
    @property
    def category(self): return "classification"
    @property
    def parameters(self): return list(_STD_PARAMS)

    def execute(self, df, **kwargs):
        from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
        tc, fc, ts, rs = _std_kwargs(kwargs)
        (X_tr, X_te, y_tr, y_te), feat = _split_data(df, tc, fc, ts, rs)
        m = QuadraticDiscriminantAnalysis(); m.fit(X_tr, y_tr); yp = m.predict(X_te)
        return _build_cls_result(y_te, yp, "qda_classifier", {"classes": m.classes_.tolist()})


class SvmClassifierMethod(BaseMethod):
    @property
    def name(self): return "svm_classifier"
    @property
    def description(self): return "Support Vector Machine classifier"
    @property
    def category(self): return "classification"
    @property
    def parameters(self):
        return list(_STD_PARAMS) + [
            ParameterDef(name="kernel", type="str", required=False, default="rbf", description="Kernel function", options=["linear", "poly", "rbf", "sigmoid"]),
            ParameterDef(name="C", type="float", required=False, default=1.0, description="Penalty parameter"),
        ]

    def execute(self, df, **kwargs):
        from sklearn.svm import SVC
        from sklearn.preprocessing import StandardScaler
        tc, fc, ts, rs = _std_kwargs(kwargs)
        kernel = kwargs.get("kernel", "rbf"); C = kwargs.get("C", 1.0)
        (X_tr, X_te, y_tr, y_te), feat = _split_data(df, tc, fc, ts, rs)
        sx = StandardScaler(); X_trs = sx.fit_transform(X_tr); X_tes = sx.transform(X_te)
        m = SVC(kernel=kernel, C=C, random_state=rs); m.fit(X_trs, y_tr); yp = m.predict(X_tes)
        return _build_cls_result(y_te, yp, "svm_classifier", {"kernel": kernel, "C": C, "scaled": True, "classes": m.classes_.tolist()})


class DecisionTreeClassifierMethod(BaseMethod):
    @property
    def name(self): return "decision_tree_classifier"
    @property
    def description(self): return "Decision tree classifier"
    @property
    def category(self): return "classification"
    @property
    def parameters(self):
        return list(_STD_PARAMS) + [ParameterDef(name="max_depth", type="int", required=False, default=None, description="Maximum depth")]

    def execute(self, df, **kwargs):
        from sklearn.tree import DecisionTreeClassifier
        tc, fc, ts, rs = _std_kwargs(kwargs)
        md = kwargs.get("max_depth", None)
        (X_tr, X_te, y_tr, y_te), feat = _split_data(df, tc, fc, ts, rs)
        m = DecisionTreeClassifier(max_depth=md, random_state=rs); m.fit(X_tr, y_tr); yp = m.predict(X_te)
        return _build_cls_result(y_te, yp, "decision_tree_classifier",
            {"feature_importance": dict(zip(feat, m.feature_importances_.tolist())), "max_depth": md, "classes": m.classes_.tolist()})


class RandomForestClassifierMethod(BaseMethod):
    @property
    def name(self): return "random_forest_classifier"
    @property
    def description(self): return "Random forest classifier"
    @property
    def category(self): return "classification"
    @property
    def parameters(self):
        return list(_STD_PARAMS) + [
            ParameterDef(name="n_estimators", type="int", required=False, default=100, description="Number of trees"),
            ParameterDef(name="max_depth", type="int", required=False, default=None, description="Maximum depth"),
        ]

    def execute(self, df, **kwargs):
        from sklearn.ensemble import RandomForestClassifier
        tc, fc, ts, rs = _std_kwargs(kwargs)
        ne = kwargs.get("n_estimators", 100); md = kwargs.get("max_depth", None)
        (X_tr, X_te, y_tr, y_te), feat = _split_data(df, tc, fc, ts, rs)
        m = RandomForestClassifier(n_estimators=ne, max_depth=md, random_state=rs); m.fit(X_tr, y_tr); yp = m.predict(X_te)
        return _build_cls_result(y_te, yp, "random_forest_classifier",
            {"feature_importance": dict(zip(feat, m.feature_importances_.tolist())), "n_estimators": ne, "max_depth": md, "classes": m.classes_.tolist()})


class GradientBoostingClassifierMethod(BaseMethod):
    @property
    def name(self): return "gradient_boosting_classifier"
    @property
    def description(self): return "Gradient Boosting classifier"
    @property
    def category(self): return "classification"
    @property
    def parameters(self):
        return list(_STD_PARAMS) + [
            ParameterDef(name="n_estimators", type="int", required=False, default=100, description="Number of boosting stages"),
            ParameterDef(name="learning_rate", type="float", required=False, default=0.1, description="Learning rate"),
            ParameterDef(name="max_depth", type="int", required=False, default=3, description="Maximum depth"),
        ]

    def execute(self, df, **kwargs):
        from sklearn.ensemble import GradientBoostingClassifier
        tc, fc, ts, rs = _std_kwargs(kwargs)
        ne = kwargs.get("n_estimators", 100); lr = kwargs.get("learning_rate", 0.1); md = kwargs.get("max_depth", 3)
        (X_tr, X_te, y_tr, y_te), feat = _split_data(df, tc, fc, ts, rs)
        m = GradientBoostingClassifier(n_estimators=ne, learning_rate=lr, max_depth=md, random_state=rs)
        m.fit(X_tr, y_tr); yp = m.predict(X_te)
        return _build_cls_result(y_te, yp, "gradient_boosting_classifier",
            {"feature_importance": dict(zip(feat, m.feature_importances_.tolist())), "n_estimators": ne, "learning_rate": lr, "max_depth": md, "classes": m.classes_.tolist()})


class XGBoostClassifierMethod(BaseMethod):
    @property
    def name(self): return "xgboost_classifier"
    @property
    def description(self): return "XGBoost classifier (fallback to GradientBoosting)"
    @property
    def category(self): return "classification"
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
            from xgboost import XGBClassifier
            m = XGBClassifier(n_estimators=ne, learning_rate=lr, max_depth=md, random_state=rs, verbosity=0, use_label_encoder=False, eval_metric="logloss")
            mn = "xgboost_classifier"
        except ImportError:
            from sklearn.ensemble import GradientBoostingClassifier
            m = GradientBoostingClassifier(n_estimators=ne, learning_rate=lr, max_depth=md, random_state=rs)
            mn = "xgboost_classifier (fallback: GradientBoosting)"
        m.fit(X_tr, y_tr); yp = m.predict(X_te)
        return _build_cls_result(y_te, yp, mn,
            {"feature_importance": dict(zip(feat, m.feature_importances_.tolist())), "n_estimators": ne, "learning_rate": lr, "max_depth": md, "classes": m.classes_.tolist()})


class LightGBMClassifierMethod(BaseMethod):
    @property
    def name(self): return "lightgbm_classifier"
    @property
    def description(self): return "LightGBM classifier (fallback to GradientBoosting)"
    @property
    def category(self): return "classification"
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
            from lightgbm import LGBMClassifier
            m = LGBMClassifier(n_estimators=ne, learning_rate=lr, max_depth=md, random_state=rs, verbose=-1)
            mn = "lightgbm_classifier"
        except ImportError:
            from sklearn.ensemble import GradientBoostingClassifier
            m = GradientBoostingClassifier(n_estimators=ne, learning_rate=lr, max_depth=md, random_state=rs)
            mn = "lightgbm_classifier (fallback: GradientBoosting)"
        m.fit(X_tr, y_tr); yp = m.predict(X_te)
        return _build_cls_result(y_te, yp, mn,
            {"feature_importance": dict(zip(feat, m.feature_importances_.tolist())), "n_estimators": ne, "learning_rate": lr, "max_depth": md, "classes": m.classes_.tolist()})


class AdaBoostMethod(BaseMethod):
    @property
    def name(self): return "adaboost_classifier"
    @property
    def description(self): return "AdaBoost classifier"
    @property
    def category(self): return "classification"
    @property
    def parameters(self):
        return list(_STD_PARAMS) + [
            ParameterDef(name="n_estimators", type="int", required=False, default=50, description="Number of estimators"),
            ParameterDef(name="learning_rate", type="float", required=False, default=1.0, description="Learning rate"),
        ]

    def execute(self, df, **kwargs):
        from sklearn.ensemble import AdaBoostClassifier
        tc, fc, ts, rs = _std_kwargs(kwargs)
        ne = kwargs.get("n_estimators", 50); lr = kwargs.get("learning_rate", 1.0)
        (X_tr, X_te, y_tr, y_te), feat = _split_data(df, tc, fc, ts, rs)
        m = AdaBoostClassifier(n_estimators=ne, learning_rate=lr, random_state=rs)
        m.fit(X_tr, y_tr); yp = m.predict(X_te)
        return _build_cls_result(y_te, yp, "adaboost_classifier",
            {"feature_importance": dict(zip(feat, m.feature_importances_.tolist())), "n_estimators": ne, "learning_rate": lr, "classes": m.classes_.tolist()})


class BaggingMethod(BaseMethod):
    @property
    def name(self): return "bagging_classifier"
    @property
    def description(self): return "Bagging classifier"
    @property
    def category(self): return "classification"
    @property
    def parameters(self):
        return list(_STD_PARAMS) + [
            ParameterDef(name="n_estimators", type="int", required=False, default=10, description="Number of base estimators"),
        ]

    def execute(self, df, **kwargs):
        from sklearn.ensemble import BaggingClassifier
        tc, fc, ts, rs = _std_kwargs(kwargs)
        ne = kwargs.get("n_estimators", 10)
        (X_tr, X_te, y_tr, y_te), feat = _split_data(df, tc, fc, ts, rs)
        m = BaggingClassifier(n_estimators=ne, random_state=rs)
        m.fit(X_tr, y_tr); yp = m.predict(X_te)
        return _build_cls_result(y_te, yp, "bagging_classifier",
            {"n_estimators": ne, "classes": m.classes_.tolist()})


class KnnClassifierMethod(BaseMethod):
    @property
    def name(self): return "knn_classifier"
    @property
    def description(self): return "K-Nearest Neighbors classifier"
    @property
    def category(self): return "classification"
    @property
    def parameters(self):
        return list(_STD_PARAMS) + [
            ParameterDef(name="n_neighbors", type="int", required=False, default=5, description="Number of neighbors"),
            ParameterDef(name="weights", type="str", required=False, default="uniform", description="Weight function", options=["uniform", "distance"]),
        ]

    def execute(self, df, **kwargs):
        from sklearn.neighbors import KNeighborsClassifier
        from sklearn.preprocessing import StandardScaler
        tc, fc, ts, rs = _std_kwargs(kwargs)
        nn = kwargs.get("n_neighbors", 5); w = kwargs.get("weights", "uniform")
        (X_tr, X_te, y_tr, y_te), feat = _split_data(df, tc, fc, ts, rs)
        sx = StandardScaler(); X_trs = sx.fit_transform(X_tr); X_tes = sx.transform(X_te)
        m = KNeighborsClassifier(n_neighbors=nn, weights=w); m.fit(X_trs, y_tr); yp = m.predict(X_tes)
        return _build_cls_result(y_te, yp, "knn_classifier",
            {"n_neighbors": nn, "weights": w, "scaled": True, "classes": m.classes_.tolist()})


class NaiveBayesMethod(BaseMethod):
    @property
    def name(self): return "naive_bayes"
    @property
    def description(self): return "Naive Bayes classifier (Gaussian/Multinomial/Bernoulli)"
    @property
    def category(self): return "classification"
    @property
    def parameters(self):
        return list(_STD_PARAMS) + [
            ParameterDef(name="method", type="str", required=False, default="gaussian", description="NB variant", options=["gaussian", "multinomial", "bernoulli"]),
        ]

    def execute(self, df, **kwargs):
        tc, fc, ts, rs = _std_kwargs(kwargs)
        method = kwargs.get("method", "gaussian")
        (X_tr, X_te, y_tr, y_te), feat = _split_data(df, tc, fc, ts, rs)
        if method == "multinomial":
            from sklearn.naive_bayes import MultinomialNB
            # Shift data to be non-negative for MultinomialNB
            offset = X_tr.min().min()
            X_tr_n = X_tr - offset if offset < 0 else X_tr
            X_te_n = X_te - offset if offset < 0 else X_te
            m = MultinomialNB(); m.fit(X_tr_n, y_tr); yp = m.predict(X_te_n)
        elif method == "bernoulli":
            from sklearn.naive_bayes import BernoulliNB
            m = BernoulliNB(); m.fit(X_tr, y_tr); yp = m.predict(X_te)
        else:
            from sklearn.naive_bayes import GaussianNB
            m = GaussianNB(); m.fit(X_tr, y_tr); yp = m.predict(X_te)
        return _build_cls_result(y_te, yp, "naive_bayes",
            {"method": method, "classes": m.classes_.tolist()})


class MlpClassifierMethod(BaseMethod):
    @property
    def name(self): return "mlp_classifier"
    @property
    def description(self): return "Multi-layer Perceptron classifier (neural network)"
    @property
    def category(self): return "classification"
    @property
    def parameters(self):
        return list(_STD_PARAMS) + [
            ParameterDef(name="hidden_layers", type="list", required=False, default=[100], description="Hidden layer sizes"),
            ParameterDef(name="max_iter", type="int", required=False, default=500, description="Maximum iterations"),
        ]

    def execute(self, df, **kwargs):
        from sklearn.neural_network import MLPClassifier
        from sklearn.preprocessing import StandardScaler
        tc, fc, ts, rs = _std_kwargs(kwargs)
        hl = kwargs.get("hidden_layers", [100]); mi = kwargs.get("max_iter", 500)
        (X_tr, X_te, y_tr, y_te), feat = _split_data(df, tc, fc, ts, rs)
        sx = StandardScaler(); X_trs = sx.fit_transform(X_tr); X_tes = sx.transform(X_te)
        hls = tuple(hl) if isinstance(hl, list) else (100,)
        m = MLPClassifier(hidden_layer_sizes=hls, max_iter=mi, random_state=rs)
        m.fit(X_trs, y_tr); yp = m.predict(X_tes)
        return _build_cls_result(y_te, yp, "mlp_classifier",
            {"hidden_layers": list(hls), "max_iter": mi, "n_iter": int(m.n_iter_), "scaled": True, "classes": m.classes_.tolist()})
