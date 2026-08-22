"""数据加载器——支持多格式文件读取。"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import pandas as pd

from ..common.types import PathLike, FileType
from ..common.validators import validate_file_path, detect_file_type
from ..tracker import ProfileManager


class DataLoader:
    """数据加载器。支持 CSV/TSV/Excel/JSON/Parquet，大文件分块加载。"""

    def __init__(self) -> None:
        self._pm = ProfileManager()

    def load(
        self, path: PathLike, *, file_type: Optional[str] = None,
        encoding: Optional[str] = None, columns: Optional[List[str]] = None,
        dtype: Optional[Dict[str, str]] = None,
        sheet_name: Optional[Union[str, int]] = 0,
        lazy: bool = False, chunksize: int = 10000, **kwargs: Any,
    ) -> str:
        p = validate_file_path(path)
        ft = FileType.from_extension(file_type) if file_type else detect_file_type(p)

        if lazy:
            return self._load_lazy(p, ft, usecols=columns, dtype=dtype,
                                   chunksize=chunksize, encoding=encoding,
                                   sheet_name=sheet_name, **kwargs)

        df = self._load_eager(p, ft, usecols=columns, dtype=dtype,
                              encoding=encoding, sheet_name=sheet_name, **kwargs)
        name = p.stem
        dataset_id = self._pm.register_dataframe(
            df, name=name, source_path=str(p), stage="preprocessing"
        )
        return dataset_id

    def _load_eager(self, path: Path, ft: FileType, **kwargs: Any) -> pd.DataFrame:
        usecols = kwargs.pop("usecols", None)
        dtype = kwargs.pop("dtype", None)
        encoding = kwargs.pop("encoding", None)
        sheet_name = kwargs.pop("sheet_name", 0)

        if ft == FileType.CSV:
            return pd.read_csv(path, usecols=usecols, dtype=dtype, encoding=encoding, **kwargs)
        elif ft == FileType.TSV:
            return pd.read_csv(path, sep="\t", usecols=usecols, dtype=dtype, encoding=encoding, **kwargs)
        elif ft in (FileType.XLSX, FileType.XLS):
            return pd.read_excel(path, sheet_name=sheet_name, usecols=usecols, dtype=dtype, **kwargs)
        elif ft == FileType.JSON:
            return pd.read_json(path, dtype=dtype, encoding=encoding, **kwargs)
        elif ft == FileType.PARQUET:
            return pd.read_parquet(path, columns=usecols, **kwargs)
        else:
            return pd.read_csv(path, usecols=usecols, dtype=dtype, encoding=encoding, **kwargs)

    def _load_lazy(self, path: Path, ft: FileType, **kwargs: Any) -> str:
        usecols = kwargs.pop("usecols", None)
        dtype = kwargs.pop("dtype", None)
        encoding = kwargs.pop("encoding", None)
        chunksize = kwargs.pop("chunksize", 10000)
        sheet_name = kwargs.pop("sheet_name", 0)

        preview_df = self._load_eager(
            path, ft, usecols=usecols, dtype=dtype,
            encoding=encoding, sheet_name=sheet_name, nrows=100, **kwargs
        )
        name = path.stem
        dataset_id = self._pm.generate_id(prefix="lazy")
        self._pm.register_dataframe(
            preview_df, dataset_id=dataset_id,
            name=f"{name}(lazy_preview)",
            source_path=str(path), stage="preprocessing"
        )
        profile = self._pm.get(dataset_id)
        profile.add_history("load_lazy", f"path={path}, chunksize={chunksize}")
        return dataset_id

    def load_full(self, dataset_id: str) -> pd.DataFrame:
        profile = self._pm.get(dataset_id)
        source = profile.source_path
        if not source:
            raise ValueError(f"数据集 {dataset_id} 无来源路径")
        df = pd.read_csv(source)
        self._pm.refresh(dataset_id, df)
        profile.add_history("load_full", f"shape={df.shape}")
        return df
