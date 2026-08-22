"""数据分析方法加载器。"""
from ..common.method_loader import MethodLoader


class AnalysisLoader(MethodLoader):
    def __init__(self):
        super().__init__(name="analysis")
        from .methods.descriptive_analysis import (
            BasicStatsMethod, DetailedNumericStatsMethod, DistributionMethod,
            FrequencyMethod, ValueCountsAllMethod, MissingAnalysisMethod,
            DuplicateAnalysisMethod, OutlierDetectionMethod, DataTypeSummaryMethod,
            UniqueAnalysisMethod, PercentilesMethod, GroupStatsMethod,
        )
        from .methods.inferential_analysis import (
            TtestOnesampleMethod, TtestIndMethod, TtestPairedMethod,
            Chi2TestMethod, AnovaMethod, MannwhitneyMethod, WilcoxonMethod,
            KruskalwallisMethod, NormalityTestMethod, LeveneTestMethod,
            CorrelationTestMethod,
        )
        from .methods.correlation_analysis import (
            CorrelationMatrixMethod, PairwiseCorrelationMethod,
            TargetCorrelationMethod, PartialCorrelationMethod,
            CorrelationNetworkMethod, AutocorrelationMethod,
        )
        self.register_many([
            BasicStatsMethod, DetailedNumericStatsMethod, DistributionMethod,
            FrequencyMethod, ValueCountsAllMethod, MissingAnalysisMethod,
            DuplicateAnalysisMethod, OutlierDetectionMethod, DataTypeSummaryMethod,
            UniqueAnalysisMethod, PercentilesMethod, GroupStatsMethod,
            TtestOnesampleMethod, TtestIndMethod, TtestPairedMethod,
            Chi2TestMethod, AnovaMethod, MannwhitneyMethod, WilcoxonMethod,
            KruskalwallisMethod, NormalityTestMethod, LeveneTestMethod,
            CorrelationTestMethod,
            CorrelationMatrixMethod, PairwiseCorrelationMethod,
            TargetCorrelationMethod, PartialCorrelationMethod,
            CorrelationNetworkMethod, AutocorrelationMethod,
        ])


_analysis_loader = None


def get_analysis_loader() -> AnalysisLoader:
    global _analysis_loader
    if _analysis_loader is None:
        _analysis_loader = AnalysisLoader()
    return _analysis_loader
