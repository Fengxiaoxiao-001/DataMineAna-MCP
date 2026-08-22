"""参数校验工具。"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import pandas as pd

from .types import PathLike, FileType


def ensure_dataframe(obj: Any) -> pd.DataFrame:
    """确保输入是 DataFrame，否则抛异常。"""
    if isinstance(obj, pd.DataFrame):
        return obj
    raise TypeError(f"需要 pd.DataFrame，实际收到: {type(obj).__name__}")


def ensure_columns_exist(df: pd.DataFrame, columns: Iterable[str]) -> List[str]:
    """验证列名存在，返回有效的列名列表，跳过不存在的列。"""
    valid = []
    for col in columns:
        if col in df.columns:
            valid.append(col)
    return valid


def resolve_columns(df: pd.DataFrame, columns: Optional[Iterable[str]]) -> List[str]:
    """解析列选择器：None 返回全部列，否则返回有效列。"""
    if columns is None:
        return df.columns.tolist()
    return ensure_columns_exist(df, columns)


def numeric_columns(df: pd.DataFrame) -> List[str]:
    """获取数值列名列表。"""
    return df.select_dtypes(include="number").columns.tolist()


def categorical_columns(df: pd.DataFrame) -> List[str]:
    """获取分类列名列表。"""
    return df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()


def datetime_columns(df: pd.DataFrame) -> List[str]:
    """获取时间列名列表。"""
    return df.select_dtypes(include=["datetime64", "datetimetz"]).columns.tolist()


def validate_file_path(path: PathLike) -> Path:
    """验证文件路径存在，返回 Path 对象。"""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"文件不存在: {p.resolve()}")
    return p


def detect_file_type(path: PathLike) -> FileType:
    """根据文件后缀推断文件类型。"""
    return FileType.from_extension(Path(path).suffix)
