"""Advanced / Extension module.

Provides dynamic method loading, a template for custom methods,
and built-in extension methods.
"""
from .loader import AdvancedLoader
from .methods import OutlierReportMethod

_advanced_instance = None

def get_advanced_loader() -> AdvancedLoader:
    """Get global AdvancedLoader singleton."""
    global _advanced_instance
    if _advanced_instance is None:
        _advanced_instance = AdvancedLoader()
    return _advanced_instance

__all__ = [
    "AdvancedLoader",
    "OutlierReportMethod",
    "get_advanced_loader",
]
