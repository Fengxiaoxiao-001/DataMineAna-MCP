"""公共函数库。"""
from .types import PathLike, ColumnSelector, RowSelector, Shape, FileType, Stage
from .json_utils import safe_dumps, safe_loads, json_default
from .validators import (
    ensure_dataframe, ensure_columns_exist, resolve_columns,
    numeric_columns, categorical_columns, datetime_columns,
    validate_file_path, detect_file_type,
)
from .base_method import BaseMethod, ParameterDef, MethodResult
from .method_loader import MethodLoader

__all__ = [
    "PathLike", "ColumnSelector", "RowSelector", "Shape",
    "FileType", "Stage",
    "safe_dumps", "safe_loads", "json_default",
    "ensure_dataframe", "ensure_columns_exist", "resolve_columns",
    "numeric_columns", "categorical_columns", "datetime_columns",
    "validate_file_path", "detect_file_type",
    "BaseMethod", "ParameterDef", "MethodResult", "MethodLoader",
]
