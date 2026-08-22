"""预处理方法加载器——加载并管理所有预处理方法类。"""
from ..common.method_loader import MethodLoader


class PreprocessingLoader(MethodLoader):
    def __init__(self):
        super().__init__(name="preprocessing")
        from .methods.cleaning import (
            HandleMissingMethod, HandleOutliersMethod, DropDuplicatesMethod,
            NormalizeTextMethod, ConvertTypesMethod, CorrectValuesMethod,
            ValidateValuesMethod, HandleImbalancedMethod, RemoveConstantColumnsMethod,
            RemoveHighCardinalityMethod, EncodeCategoricalMethod, StandardizeFormatsMethod,
        )
        from .methods.transformation import (
            ScaleMethod, LogTransformMethod, PowerTransformMethod, BinningMethod,
            OneHotEncodeMethod, LabelEncodeMethod, TargetEncodeMethod,
            DatetimeFeaturesMethod, PolynomialFeaturesMethod, InteractionFeaturesMethod,
            TextFeaturesMethod, CustomTransformMethod,
        )
        from .methods.reduction import (
            SelectFeaturesMethod, PcaMethod, TsneMethod, LdaMethod,
            SampleMethod, OptimizeMemoryMethod, RemoveCollinearMethod,
            FeatureImportanceSelectMethod, VarianceInflationFactorMethod,
        )
        from .methods.splitting import (
            RandomSplitMethod, StratifiedSplitMethod, TimeSplitMethod,
            GroupSplitMethod, KfoldSplitMethod,
        )
        self.register_many([
            # Cleaning
            HandleMissingMethod, HandleOutliersMethod, DropDuplicatesMethod,
            NormalizeTextMethod, ConvertTypesMethod, CorrectValuesMethod,
            ValidateValuesMethod, HandleImbalancedMethod, RemoveConstantColumnsMethod,
            RemoveHighCardinalityMethod, EncodeCategoricalMethod, StandardizeFormatsMethod,
            # Transformation
            ScaleMethod, LogTransformMethod, PowerTransformMethod, BinningMethod,
            OneHotEncodeMethod, LabelEncodeMethod, TargetEncodeMethod,
            DatetimeFeaturesMethod, PolynomialFeaturesMethod, InteractionFeaturesMethod,
            TextFeaturesMethod, CustomTransformMethod,
            # Reduction
            SelectFeaturesMethod, PcaMethod, TsneMethod, LdaMethod,
            SampleMethod, OptimizeMemoryMethod, RemoveCollinearMethod,
            FeatureImportanceSelectMethod, VarianceInflationFactorMethod,
            # Splitting
            RandomSplitMethod, StratifiedSplitMethod, TimeSplitMethod,
            GroupSplitMethod, KfoldSplitMethod,
        ])


_preprocessing_loader = None


def get_preprocessing_loader() -> PreprocessingLoader:
    global _preprocessing_loader
    if _preprocessing_loader is None:
        _preprocessing_loader = PreprocessingLoader()
    return _preprocessing_loader
