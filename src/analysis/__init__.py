"""数据分析模块。"""
from .interface import AnalysisInterface
from .loader import AnalysisLoader, get_analysis_loader

__all__ = ["AnalysisInterface", "AnalysisLoader", "get_analysis_loader"]
