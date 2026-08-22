"""公共类型定义。所有模块共用的基础类型。"""
from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

# ---------- 路径类型 ----------
PathLike = Union[str, Path]

# ---------- 列/行选择器 ----------
ColumnSelector = Optional[Union[str, Sequence[str]]]
RowSelector = Optional[Union[int, Sequence[int], slice]]

# ---------- 数据形状 ----------
Shape = Tuple[Optional[int], Optional[int]]


class FileType(str, Enum):
    """支持的文件类型枚举。"""
    CSV = "csv"
    XLSX = "xlsx"
    XLS = "xls"
    TSV = "tsv"
    JSON = "json"
    PARQUET = "parquet"
    UNKNOWN = "unknown"

    @classmethod
    def from_extension(cls, ext: str) -> "FileType":
        ext = ext.lower().lstrip(".")
        try:
            return cls(ext)
        except ValueError:
            return cls.UNKNOWN


class Stage(str, Enum):
    """MCP 处理阶段枚举。"""
    PREPROCESSING = "preprocessing"
    ANALYSIS = "analysis"
    MODELING = "modeling"
