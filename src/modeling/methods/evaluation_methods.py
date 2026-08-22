"""Evaluation method classes - 10 methods implementing BaseMethod."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from ...common.base_method import BaseMethod, MethodResult, ParameterDef


def _split_xy(df, target_column, feature_columns=None):
    """Split df into X, y."""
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
    return df_clean[feat_cols], df_clean[target_column], feat_cols


def _get_model(model_type, task="regression", **kwargs):
    """Instantiate a model by name string."""
    regression_models = {
        "linear": ("sklearn.linear_model", "LinearRegression"),
        "ridge": ("sklearn.linear_model", "Ridge"),
        "lasso": ("sklearn.linear_model", "Lasso"),
        "elastic_net": ("sklearn.linear_model", "ElasticNet"),
        "bayesian_ridge": ("sklearn.linear_model", "BayesianRidge"),
        "huber": ("sklearn.linear_model", "HuberRegressor"),
        "svr": ("sklearn.svm", "SVR"),
        "decision_tree": ("sklearn.tree", "DecisionTreeRegressor"),
        "random_forest": ("sklearn.ensemble", "RandomForestRegressor"),
        "gradient_boosting": ("sklearn.ensemble", "GradientBoostingRegressor"),
        "knn": ("sklearn.neighbors", "KNeighborsRegressor"),
        "mlp": ("sklearn.neural_network", "MLPRegressor"),
    }
    classification_models = {
        "logistic": ("sklearn.linear_model", "LogisticRegression"),
        "lda": ("sklearn.discriminant_analysis", "LinearDiscriminantAnalysis"),
        "qda": ("sklearn.discriminant_analysis", "QuadraticDiscriminantAnalysis"),
        "svm": ("sklearn.svm", "SVC"),
        "decision_tree": ("sklearn.tree", "DecisionTreeClassifier"),
        "random_forest": ("sklearn.ensemble", "RandomForestClassifier"),
        "gradient_boosting": ("sklearn.ensemble", "GradientBoostingClassifier"),
        "adaboost": ("sklearn.ensemble", "AdaBoostClassifier"),
        "bagging": ("sklearn.ensemble", "BaggingClassifier"),
        "knn": ("sklearn.neighbors", "KNeighborsClassifier"),
        "naive_bayes": ("sklearn.naive_bayes", "GaussianNB"),
        "mlp": ("sklearn.neural_network", "MLPClassifier"),
    }
    if task == "auto":
        all_models = {**regression_models, **classification_models}
        if model_type in regression_models:
            task = "regression"
        elif model_type in classification_models:
            task = "classification"
        else:
            raise ValueError(f"Unknown model type: {model_type}")
    models = regression_models if task == "regression" else classification_models
    if model_type not in models:
        raise ValueError(f"Unknown {task} model type: {model_type}. Available: {list(models.keys())}")
    mod_path, cls_name = models[model_type]
    import importlib
    mod = importlib.import_module(mod_path)
    cls = getattr(mod, cls_name)
    return cls(**kwargs)


def _is_classifier(model_type):
    cls_models = {"logistic", "lda", "qda", "svm", "decision_tree", "random_forest",
                  "gradient_boosting", "adaboost", "bagging", "knn", "naive_bayes", "mlp",
                  "xgboost", "lightgbm"}
    return model_type in cls_models


_MODEL_PARAMS = [
    ParameterDef(name="target_column", type="str", required=True, description="Target column name"),
    ParameterDef(name="feature_columns", type="list", required=False, default=None, description="Feature column names"),
]


class CrossValidateMethod(BaseMethod):
    @property
    def name(self): return "cross_validate"
    @property
    def description(self): return "Cross-validation evaluation of a model"
    @property
    def category(self): return "evaluation"
    @property
    def parameters(self):
        return [
            ParameterDef(name="model_type", type="str", required=True, description="Model type name"),
            ParameterDef(name="target_column", type="str", required=True, description="Target column name"),
            ParameterDef(name="feature_columns", type="list", required=False, default=None, description="Feature column names"),
            ParameterDef(name="cv", type="int", required=False, default=5, description="Number of CV folds"),
            ParameterDef(name="scoring", type="str", required=False, default="r2", description="Scoring metric"),
        ]

    def execute(self, df, **kwargs):
        from sklearn.model_selection import cross_val_score
        model_type = kwargs["model_type"]; tc = kwargs["target_column"]
        fc = kwargs.get("feature_columns"); cv = kwargs.get("cv", 5); scoring = kwargs.get("scoring", "r2")
        X, y, feat = _split_xy(df, tc, fc)
        task = "classification" if _is_classifier(model_type) else "regression"
        model = _get_model(model_type, task=task)
        scores = cross_val_score(model, X, y, cv=cv, scoring=scoring)
        result_df = pd.DataFrame({"fold": list(range(1, len(scores) + 1)), "score": scores})
        return MethodResult(df=result_df, success=True, message=f"Cross-validation ({cv}-fold) complete",
            metrics={"model_type": model_type, "scoring": scoring, "cv": cv,
                     "mean_score": float(scores.mean()), "std_score": float(scores.std()),
                     "scores": scores.tolist()},
            details={"features": feat, "n_samples": len(X)})


class GridSearchMethod(BaseMethod):
    @property
    def name(self): return "grid_search"
    @property
    def description(self): return "Grid search hyperparameter tuning"
    @property
    def category(self): return "evaluation"
    @property
    def parameters(self):
        return [
            ParameterDef(name="model_type", type="str", required=True, description="Model type name"),
            ParameterDef(name="target_column", type="str", required=True, description="Target column name"),
            ParameterDef(name="feature_columns", type="list", required=False, default=None, description="Feature column names"),
            ParameterDef(name="param_grid", type="dict", required=True, description="Parameter grid"),
            ParameterDef(name="cv", type="int", required=False, default=5, description="Number of CV folds"),
            ParameterDef(name="scoring", type="str", required=False, default="r2", description="Scoring metric"),
        ]

    def execute(self, df, **kwargs):
        from sklearn.model_selection import GridSearchCV
        model_type = kwargs["model_type"]; tc = kwargs["target_column"]
        fc = kwargs.get("feature_columns"); pg = kwargs["param_grid"]
        cv = kwargs.get("cv", 5); scoring = kwargs.get("scoring", "r2")
        X, y, feat = _split_xy(df, tc, fc)
        task = "classification" if _is_classifier(model_type) else "regression"
        model = _get_model(model_type, task=task)
        gs = GridSearchCV(model, pg, cv=cv, scoring=scoring, return_train_score=True)
        gs.fit(X, y)
        cv_results = gs.cv_results_
        rows = []
        for i in range(len(cv_results["params"])):
            row = {**cv_results["params"][i], "mean_test_score": float(cv_results["mean_test_score"][i]),
                   "std_test_score": float(cv_results["std_test_score"][i]),
                   "rank_test_score": int(cv_results["rank_test_score"][i])}
            rows.append(row)
        result_df = pd.DataFrame(rows)
        return MethodResult(df=result_df, success=True, message=f"Grid search complete",
            metrics={"model_type": model_type, "best_params": gs.best_params_,
                     "best_score": float(gs.best_score_), "scoring": scoring, "cv": cv},
            details={"n_combinations": len(cv_results["params"]), "features": feat})


class RandomSearchMethod(BaseMethod):
    @property
    def name(self): return "random_search"
    @property
    def description(self): return "Random search hyperparameter tuning"
    @property
    def category(self): return "evaluation"
    @property
    def parameters(self):
        return [
            ParameterDef(name="model_type", type="str", required=True, description="Model type name"),
            ParameterDef(name="target_column", type="str", required=True, description="Target column name"),
            ParameterDef(name="feature_columns", type="list", required=False, default=None, description="Feature column names"),
            ParameterDef(name="param_distributions", type="dict", required=True, description="Parameter distributions"),
            ParameterDef(name="n_iter", type="int", required=False, default=20, description="Number of iterations"),
            ParameterDef(name="cv", type="int", required=False, default=5, description="Number of CV folds"),
            ParameterDef(name="scoring", type="str", required=False, default="r2", description="Scoring metric"),
            ParameterDef(name="random_state", type="int", required=False, default=42, description="Random seed"),
        ]

    def execute(self, df, **kwargs):
        from sklearn.model_selection import RandomizedSearchCV
        model_type = kwargs["model_type"]; tc = kwargs["target_column"]
        fc = kwargs.get("feature_columns"); pd_ = kwargs["param_distributions"]
        ni = kwargs.get("n_iter", 20); cv = kwargs.get("cv", 5)
        scoring = kwargs.get("scoring", "r2"); rs = kwargs.get("random_state", 42)
        X, y, feat = _split_xy(df, tc, fc)
        task = "classification" if _is_classifier(model_type) else "regression"
        model = _get_model(model_type, task=task)
        rs_cv = RandomizedSearchCV(model, pd_, n_iter=ni, cv=cv, scoring=scoring, random_state=rs, return_train_score=True)
        rs_cv.fit(X, y)
        cv_results = rs_cv.cv_results_
        rows = []
        for i in range(len(cv_results["params"])):
            row = {str(cv_results["params"][i]): None, "mean_test_score": float(cv_results["mean_test_score"][i]),
                   "std_test_score": float(cv_results["std_test_score"][i]),
                   "rank_test_score": int(cv_results["rank_test_score"][i])}
            rows.append({"params": str(cv_results["params"][i]), "mean_test_score": float(cv_results["mean_test_score"][i]),
                        "std_test_score": float(cv_results["std_test_score"][i]),
                        "rank_test_score": int(cv_results["rank_test_score"][i])})
        result_df = pd.DataFrame(rows)
        return MethodResult(df=result_df, success=True, message=f"Random search ({ni} iterations) complete",
            metrics={"model_type": model_type, "best_params": rs_cv.best_params_,
                     "best_score": float(rs_cv.best_score_), "scoring": scoring, "cv": cv, "n_iter": ni},
            details={"n_combinations": len(cv_results["params"]), "features": feat})


class LearningCurveMethod(BaseMethod):
    @property
    def name(self): return "learning_curve"
    @property
    def description(self): return "Learning curve analysis"
    @property
    def category(self): return "evaluation"
    @property
    def parameters(self):
        return [
            ParameterDef(name="model_type", type="str", required=True, description="Model type name"),
            ParameterDef(name="target_column", type="str", required=True, description="Target column name"),
            ParameterDef(name="feature_columns", type="list", required=False, default=None, description="Feature column names"),
            ParameterDef(name="cv", type="int", required=False, default=5, description="Number of CV folds"),
            ParameterDef(name="scoring", type="str", required=False, default="r2", description="Scoring metric"),
            ParameterDef(name="train_sizes", type="list", required=False, default=None, description="Training set sizes"),
        ]

    def execute(self, df, **kwargs):
        from sklearn.model_selection import learning_curve
        model_type = kwargs["model_type"]; tc = kwargs["target_column"]
        fc = kwargs.get("feature_columns"); cv = kwargs.get("cv", 5)
        scoring = kwargs.get("scoring", "r2"); ts = kwargs.get("train_sizes")
        X, y, feat = _split_xy(df, tc, fc)
        task = "classification" if _is_classifier(model_type) else "regression"
        model = _get_model(model_type, task=task)
        if ts is None:
            ts = np.linspace(0.1, 1.0, 5)
        train_sizes_abs, train_scores, test_scores = learning_curve(model, X, y, cv=cv, scoring=scoring, train_sizes=ts)
        rows = []
        for i, size in enumerate(train_sizes_abs):
            rows.append({
                "train_size": int(size),
                "train_mean": float(train_scores[i].mean()),
                "train_std": float(train_scores[i].std()),
                "test_mean": float(test_scores[i].mean()),
                "test_std": float(test_scores[i].std()),
            })
        result_df = pd.DataFrame(rows)
        return MethodResult(df=result_df, success=True, message=f"Learning curve complete",
            metrics={"model_type": model_type, "scoring": scoring, "cv": cv,
                     "train_sizes": train_sizes_abs.tolist()},
            details={"features": feat, "n_samples": len(X)})


class ValidationCurveMethod(BaseMethod):
    @property
    def name(self): return "validation_curve"
    @property
    def description(self): return "Validation curve analysis"
    @property
    def category(self): return "evaluation"
    @property
    def parameters(self):
        return [
            ParameterDef(name="model_type", type="str", required=True, description="Model type name"),
            ParameterDef(name="target_column", type="str", required=True, description="Target column name"),
            ParameterDef(name="feature_columns", type="list", required=False, default=None, description="Feature column names"),
            ParameterDef(name="param_name", type="str", required=True, description="Parameter name to vary"),
            ParameterDef(name="param_range", type="list", required=True, description="Parameter values to test"),
            ParameterDef(name="cv", type="int", required=False, default=5, description="Number of CV folds"),
        ]

    def execute(self, df, **kwargs):
        from sklearn.model_selection import validation_curve
        model_type = kwargs["model_type"]; tc = kwargs["target_column"]
        fc = kwargs.get("feature_columns"); pn = kwargs["param_name"]
        pr = kwargs["param_range"]; cv = kwargs.get("cv", 5)
        X, y, feat = _split_xy(df, tc, fc)
        task = "classification" if _is_classifier(model_type) else "regression"
        model = _get_model(model_type, task=task)
        train_scores, test_scores = validation_curve(model, X, y, param_name=pn, param_range=pr, cv=cv)
        rows = []
        for i, val in enumerate(pr):
            rows.append({
                "param_value": val,
                "train_mean": float(train_scores[i].mean()),
                "train_std": float(train_scores[i].std()),
                "test_mean": float(test_scores[i].mean()),
                "test_std": float(test_scores[i].std()),
            })
        result_df = pd.DataFrame(rows)
        return MethodResult(df=result_df, success=True, message=f"Validation curve complete",
            metrics={"model_type": model_type, "param_name": pn, "cv": cv,
                     "best_param_value": pr[int(np.argmax([r["test_mean"] for r in rows]))]},
            details={"features": feat, "n_samples": len(X)})


class RocCurveMethod(BaseMethod):
    @property
    def name(self): return "roc_curve"
    @property
    def description(self): return "ROC curve analysis for classifiers"
    @property
    def category(self): return "evaluation"
    @property
    def parameters(self):
        return list(_MODEL_PARAMS) + [
            ParameterDef(name="model_type", type="str", required=True, description="Model type name"),
            ParameterDef(name="random_state", type="int", required=False, default=42, description="Random seed"),
            ParameterDef(name="test_size", type="float", required=False, default=0.2, description="Test set ratio"),
        ]

    def execute(self, df, **kwargs):
        from sklearn.metrics import roc_curve, auc, roc_auc_score
        from sklearn.model_selection import train_test_split
        model_type = kwargs["model_type"]; tc = kwargs["target_column"]
        fc = kwargs.get("feature_columns"); rs = kwargs.get("random_state", 42); ts = kwargs.get("test_size", 0.2)
        X, y, feat = _split_xy(df, tc, fc)
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=ts, random_state=rs)
        model = _get_model(model_type, task="classification")
        model.fit(X_tr, y_tr)
        classes = sorted(y.unique())
        if hasattr(model, "predict_proba"):
            y_proba = model.predict_proba(X_te)
        elif hasattr(model, "decision_function"):
            y_proba = model.decision_function(X_te)
        else:
            raise ValueError("Model does not support probability prediction")
        rows = []
        if len(classes) == 2:
            if y_proba.ndim == 2:
                scores = y_proba[:, 1]
            else:
                scores = y_proba
            fpr, tpr, thresholds = roc_curve(y_te, scores, pos_label=classes[1])
            roc_auc = auc(fpr, tpr)
            for i in range(len(fpr)):
                rows.append({"fpr": float(fpr[i]), "tpr": float(tpr[i]),
                            "threshold": float(thresholds[i]) if i < len(thresholds) else float("nan"),
                            "class": str(classes[1])})
        else:
            roc_auc = {}
            for cls_idx, cls in enumerate(classes):
                y_bin = (y_te == cls).astype(int)
                if y_proba.ndim == 2:
                    scores = y_proba[:, cls_idx]
                else:
                    scores = y_proba
                fpr, tpr, thresholds = roc_curve(y_bin, scores)
                auc_val = auc(fpr, tpr)
                roc_auc[str(cls)] = float(auc_val)
                for i in range(len(fpr)):
                    rows.append({"fpr": float(fpr[i]), "tpr": float(tpr[i]),
                                "threshold": float(thresholds[i]) if i < len(thresholds) else float("nan"),
                                "class": str(cls)})
        result_df = pd.DataFrame(rows)
        return MethodResult(df=result_df, success=True, message=f"ROC curve complete",
            metrics={"model_type": model_type, "roc_auc": roc_auc if isinstance(roc_auc, dict) else float(roc_auc),
                     "classes": [str(c) for c in classes]},
            details={"features": feat, "n_test": len(X_te)})


class PrecisionRecallCurveMethod(BaseMethod):
    @property
    def name(self): return "precision_recall_curve"
    @property
    def description(self): return "Precision-Recall curve analysis"
    @property
    def category(self): return "evaluation"
    @property
    def parameters(self):
        return list(_MODEL_PARAMS) + [
            ParameterDef(name="model_type", type="str", required=True, description="Model type name"),
            ParameterDef(name="random_state", type="int", required=False, default=42, description="Random seed"),
            ParameterDef(name="test_size", type="float", required=False, default=0.2, description="Test set ratio"),
        ]

    def execute(self, df, **kwargs):
        from sklearn.metrics import precision_recall_curve, average_precision_score
        from sklearn.model_selection import train_test_split
        model_type = kwargs["model_type"]; tc = kwargs["target_column"]
        fc = kwargs.get("feature_columns"); rs = kwargs.get("random_state", 42); ts = kwargs.get("test_size", 0.2)
        X, y, feat = _split_xy(df, tc, fc)
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=ts, random_state=rs)
        model = _get_model(model_type, task="classification")
        model.fit(X_tr, y_tr)
        classes = sorted(y.unique())
        if hasattr(model, "predict_proba"):
            y_proba = model.predict_proba(X_te)
        elif hasattr(model, "decision_function"):
            y_proba = model.decision_function(X_te)
        else:
            raise ValueError("Model does not support probability prediction")
        rows = []
        if len(classes) == 2:
            scores = y_proba[:, 1] if y_proba.ndim == 2 else y_proba
            prec, rec, thresholds = precision_recall_curve(y_te, scores, pos_label=classes[1])
            ap = average_precision_score(y_te, scores, pos_label=classes[1])
            for i in range(len(prec)):
                rows.append({"precision": float(prec[i]), "recall": float(rec[i]),
                            "threshold": float(thresholds[i]) if i < len(thresholds) else float("nan"),
                            "class": str(classes[1])})
        else:
            ap = {}
            for cls_idx, cls in enumerate(classes):
                y_bin = (y_te == cls).astype(int)
                scores = y_proba[:, cls_idx] if y_proba.ndim == 2 else y_proba
                prec, rec, thresholds = precision_recall_curve(y_bin, scores)
                ap_val = average_precision_score(y_bin, scores)
                ap[str(cls)] = float(ap_val)
                for i in range(len(prec)):
                    rows.append({"precision": float(prec[i]), "recall": float(rec[i]),
                                "threshold": float(thresholds[i]) if i < len(thresholds) else float("nan"),
                                "class": str(cls)})
        result_df = pd.DataFrame(rows)
        return MethodResult(df=result_df, success=True, message=f"Precision-Recall curve complete",
            metrics={"model_type": model_type, "average_precision": ap,
                     "classes": [str(c) for c in classes]},
            details={"features": feat, "n_test": len(X_te)})


class FeatureImportanceMethod(BaseMethod):
    @property
    def name(self): return "feature_importance"
    @property
    def description(self): return "Feature importance analysis"
    @property
    def category(self): return "evaluation"
    @property
    def parameters(self):
        return list(_MODEL_PARAMS) + [
            ParameterDef(name="model_type", type="str", required=True, description="Model type name"),
            ParameterDef(name="random_state", type="int", required=False, default=42, description="Random seed"),
            ParameterDef(name="test_size", type="float", required=False, default=0.2, description="Test set ratio"),
        ]

    def execute(self, df, **kwargs):
        from sklearn.model_selection import train_test_split
        model_type = kwargs["model_type"]; tc = kwargs["target_column"]
        fc = kwargs.get("feature_columns"); rs = kwargs.get("random_state", 42); ts = kwargs.get("test_size", 0.2)
        X, y, feat = _split_xy(df, tc, fc)
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=ts, random_state=rs)
        task = "classification" if _is_classifier(model_type) else "regression"
        model = _get_model(model_type, task=task, random_state=rs)
        model.fit(X_tr, y_tr)
        if hasattr(model, "feature_importances_"):
            importances = model.feature_importances_
        elif hasattr(model, "coef_"):
            coef = model.coef_
            importances = np.abs(coef).mean(axis=0) if coef.ndim > 1 else np.abs(coef)
        else:
            raise ValueError(f"Model {model_type} does not expose feature importances")
        rows = [{"feature": feat[i], "importance": float(importances[i])} for i in range(len(feat))]
        rows.sort(key=lambda r: r["importance"], reverse=True)
        result_df = pd.DataFrame(rows)
        return MethodResult(df=result_df, success=True, message=f"Feature importance complete",
            metrics={"model_type": model_type, "task": task,
                     "top_feature": rows[0]["feature"] if rows else None,
                     "top_importance": rows[0]["importance"] if rows else None},
            details={"features": feat, "n_samples": len(X)})


class PermutationImportanceMethod(BaseMethod):
    @property
    def name(self): return "permutation_importance"
    @property
    def description(self): return "Permutation feature importance"
    @property
    def category(self): return "evaluation"
    @property
    def parameters(self):
        return list(_MODEL_PARAMS) + [
            ParameterDef(name="model_type", type="str", required=True, description="Model type name"),
            ParameterDef(name="n_repeats", type="int", required=False, default=10, description="Number of repeats"),
            ParameterDef(name="scoring", type="str", required=False, default="r2", description="Scoring metric"),
            ParameterDef(name="random_state", type="int", required=False, default=42, description="Random seed"),
        ]

    def execute(self, df, **kwargs):
        from sklearn.inspection import permutation_importance
        from sklearn.model_selection import train_test_split
        model_type = kwargs["model_type"]; tc = kwargs["target_column"]
        fc = kwargs.get("feature_columns"); nr = kwargs.get("n_repeats", 10)
        scoring = kwargs.get("scoring", "r2"); rs = kwargs.get("random_state", 42)
        X, y, feat = _split_xy(df, tc, fc)
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=rs)
        task = "classification" if _is_classifier(model_type) else "regression"
        model = _get_model(model_type, task=task, random_state=rs)
        model.fit(X_tr, y_tr)
        perm = permutation_importance(model, X_te, y_te, n_repeats=nr, random_state=rs, scoring=scoring)
        rows = []
        for i in np.argsort(perm.importances_mean)[::-1]:
            rows.append({"feature": feat[i], "importance_mean": float(perm.importances_mean[i]),
                        "importance_std": float(perm.importances_std[i])})
        result_df = pd.DataFrame(rows)
        return MethodResult(df=result_df, success=True, message=f"Permutation importance complete",
            metrics={"model_type": model_type, "scoring": scoring, "n_repeats": nr,
                     "top_feature": rows[0]["feature"] if rows else None,
                     "top_importance": rows[0]["importance_mean"] if rows else None},
            details={"features": feat, "n_test": len(X_te)})


class ShapValuesMethod(BaseMethod):
    @property
    def name(self): return "shap_values"
    @property
    def description(self): return "SHAP value analysis"
    @property
    def category(self): return "evaluation"
    @property
    def parameters(self):
        return list(_MODEL_PARAMS) + [
            ParameterDef(name="model_type", type="str", required=True, description="Model type name"),
            ParameterDef(name="max_samples", type="int", required=False, default=100, description="Max samples for SHAP computation"),
            ParameterDef(name="random_state", type="int", required=False, default=42, description="Random seed"),
        ]

    def execute(self, df, **kwargs):
        try:
            import shap
        except ImportError:
            return MethodResult(
                df=pd.DataFrame(), success=False,
                message="shap package not installed. Install with: pip install shap",
                metrics={"error": "shap not available"},
                details={"install_command": "pip install shap"},
            )
        from sklearn.model_selection import train_test_split
        model_type = kwargs["model_type"]; tc = kwargs["target_column"]
        fc = kwargs.get("feature_columns"); ms = kwargs.get("max_samples", 100); rs = kwargs.get("random_state", 42)
        X, y, feat = _split_xy(df, tc, fc)
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=rs)
        task = "classification" if _is_classifier(model_type) else "regression"
        model = _get_model(model_type, task=task, random_state=rs)
        model.fit(X_tr, y_tr)
        X_sample = X_te.iloc[:ms] if len(X_te) > ms else X_te
        try:
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_sample)
        except Exception:
            explainer = shap.KernelExplainer(model.predict, X_tr.iloc[:min(100, len(X_tr))])
            shap_values = explainer.shap_values(X_sample)
        if isinstance(shap_values, list):
            sv = shap_values[0] if len(shap_values) > 0 else shap_values
        else:
            sv = shap_values
        sv = np.array(sv)
        if sv.ndim == 1:
            sv = sv.reshape(1, -1)
        mean_abs = np.abs(sv).mean(axis=0)
        rows = [{"feature": feat[i], "mean_abs_shap": float(mean_abs[i]),
                 "mean_shap": float(sv[:, i].mean()), "std_shap": float(sv[:, i].std())}
                for i in range(len(feat))]
        rows.sort(key=lambda r: r["mean_abs_shap"], reverse=True)
        result_df = pd.DataFrame(rows)
        return MethodResult(df=result_df, success=True, message=f"SHAP values complete",
            metrics={"model_type": model_type, "task": task,
                     "top_feature": rows[0]["feature"] if rows else None,
                     "top_shap": rows[0]["mean_abs_shap"] if rows else None,
                     "n_samples_analyzed": len(X_sample)},
            details={"features": feat, "n_samples": len(X), "max_samples": ms})
