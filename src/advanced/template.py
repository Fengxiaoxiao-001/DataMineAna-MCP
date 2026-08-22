# Template: How to create a custom method
# ============================================================
# Copy this file, rename it, and implement your logic.
# Then place it in src/advanced/methods/ (persistent) or
# cache/advanced/ (runtime/dynamic).
#
# The AdvancedLoader will auto-discover all .py files in both
# directories and register any BaseMethod subclasses found.
# ============================================================

from src.common.base_method import BaseMethod, MethodResult, ParameterDef
import pandas as pd


class MyCustomMethod(BaseMethod):
    @property
    def name(self) -> str:
        return "my_custom_method"  # Must be unique across ALL methods

    @property
    def description(self) -> str:
        return "Description of what this method does"

    @property
    def category(self) -> str:
        return "custom"  # Used for grouping in UI

    @property
    def parameters(self):
        return [
            ParameterDef(
                name="param1",
                type="str",       # str, int, float, bool, list, dict
                required=True,
                default=None,
                description="Description of param1",
                options=["option1", "option2"],  # Optional: dropdown choices
            ),
            ParameterDef(
                name="param2",
                type="int",
                required=False,
                default=10,
                description="Description of param2",
                # min_val and max_val are optional for numeric types
            ),
        ]

    def execute(self, df: pd.DataFrame, **kwargs) -> MethodResult:
        # Your logic here
        result = df.copy()
        # ... process ...
        return MethodResult(
            df=result,
            success=True,
            message="Done",
            metrics={"key": "value"},
            details={"extra": "info"},
        )
