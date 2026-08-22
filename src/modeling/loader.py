"""Math modeling method loader."""
from ..common.method_loader import MethodLoader


class ModelingLoader(MethodLoader):
    def __init__(self):
        super().__init__(name="modeling")
        from .methods.regression_models import (
            LinearRegressionMethod, RidgeMethod, LassoMethod, ElasticNetMethod,
            BayesianRidgeMethod, HuberMethod, QuantileRegressionMethod, SvrMethod,
            DecisionTreeRegressorMethod, RandomForestRegressorMethod,
            GradientBoostingRegressorMethod, XGBoostRegressorMethod,
            LightGBMRegressorMethod, KnnRegressorMethod, MlpRegressorMethod,
        )
        from .methods.classification_models import (
            LogisticMethod, LdaClassifierMethod, QdaClassifierMethod,
            SvmClassifierMethod, DecisionTreeClassifierMethod,
            RandomForestClassifierMethod, GradientBoostingClassifierMethod,
            XGBoostClassifierMethod, LightGBMClassifierMethod,
            AdaBoostMethod, BaggingMethod, KnnClassifierMethod,
            NaiveBayesMethod, MlpClassifierMethod,
        )
        from .methods.clustering_models import (
            KMeansMethod, MiniBatchKMeansMethod, DbscanMethod, HierarchicalMethod,
            GaussianMixtureMethod, SpectralMethod, BirchMethod, OpticsMethod,
        )
        from .methods.evaluation_methods import (
            CrossValidateMethod, GridSearchMethod, RandomSearchMethod,
            LearningCurveMethod, ValidationCurveMethod, RocCurveMethod,
            PrecisionRecallCurveMethod, FeatureImportanceMethod,
            PermutationImportanceMethod, ShapValuesMethod,
        )
        self.register_many([
            LinearRegressionMethod, RidgeMethod, LassoMethod, ElasticNetMethod,
            BayesianRidgeMethod, HuberMethod, QuantileRegressionMethod, SvrMethod,
            DecisionTreeRegressorMethod, RandomForestRegressorMethod,
            GradientBoostingRegressorMethod, XGBoostRegressorMethod,
            LightGBMRegressorMethod, KnnRegressorMethod, MlpRegressorMethod,
            LogisticMethod, LdaClassifierMethod, QdaClassifierMethod,
            SvmClassifierMethod, DecisionTreeClassifierMethod,
            RandomForestClassifierMethod, GradientBoostingClassifierMethod,
            XGBoostClassifierMethod, LightGBMClassifierMethod,
            AdaBoostMethod, BaggingMethod, KnnClassifierMethod,
            NaiveBayesMethod, MlpClassifierMethod,
            KMeansMethod, MiniBatchKMeansMethod, DbscanMethod, HierarchicalMethod,
            GaussianMixtureMethod, SpectralMethod, BirchMethod, OpticsMethod,
            CrossValidateMethod, GridSearchMethod, RandomSearchMethod,
            LearningCurveMethod, ValidationCurveMethod, RocCurveMethod,
            PrecisionRecallCurveMethod, FeatureImportanceMethod,
            PermutationImportanceMethod, ShapValuesMethod,
        ])


_modeling_loader = None


def get_modeling_loader() -> ModelingLoader:
    global _modeling_loader
    if _modeling_loader is None:
        _modeling_loader = ModelingLoader()
    return _modeling_loader
