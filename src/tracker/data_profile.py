"""DataProfile - Dataset information container.

Core data structure for MCP function call tracking.
Maintained from data loading through modeling to reduce LLM burden.
"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd


@dataclass
class ColumnProfile:
    """Single column profile."""
    name: str
    dtype: str
    non_null_count: int = 0
    null_count: int = 0
    null_pct: float = 0.0
    unique_count: int = 0
    # Numeric columns
    mean: Optional[float] = None
    std: Optional[float] = None
    min_val: Optional[float] = None
    max_val: Optional[float] = None
    median: Optional[float] = None
    q25: Optional[float] = None
    q75: Optional[float] = None
    skewness: Optional[float] = None
    kurtosis: Optional[float] = None
    zero_count: Optional[int] = None
    negative_count: Optional[int] = None
    # Categorical columns
    top_value: Optional[str] = None
    top_freq: Optional[int] = None
    bottom_value: Optional[str] = None
    bottom_freq: Optional[int] = None
    # Datetime columns
    min_date: Optional[str] = None
    max_date: Optional[str] = None
    date_range_days: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if v is not None}


@dataclass
class DataProfile:
    """Complete dataset profile."""
    dataset_id: str
    name: str = ""
    shape: Tuple[Optional[int], Optional[int]] = (None, None)
    columns: List[str] = field(default_factory=list)
    column_profiles: Dict[str, ColumnProfile] = field(default_factory=dict)
    dtypes: Dict[str, str] = field(default_factory=dict)
    missing: Dict[str, int] = field(default_factory=dict)
    missing_total: int = 0
    missing_pct: float = 0.0
    memory_mb: float = 0.0
    memory_readable: str = ""
    duplicate_rows: int = -1
    duplicate_pct: float = 0.0
    numeric_cols: List[str] = field(default_factory=list)
    categorical_cols: List[str] = field(default_factory=list)
    datetime_cols: List[str] = field(default_factory=list)
    bool_cols: List[str] = field(default_factory=list)
    numeric_stats: Dict[str, Dict[str, float]] = field(default_factory=dict)
    categorical_stats: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    correlations: Optional[Dict[str, Dict[str, float]]] = None
    sample_head: List[Dict[str, Any]] = field(default_factory=list)
    sample_tail: List[Dict[str, Any]] = field(default_factory=list)
    sample_random: List[Dict[str, Any]] = field(default_factory=list)
    source_path: Optional[str] = None
    source_format: Optional[str] = None
    # Lineage tracking
    parent_id: Optional[str] = None
    lineage: List[str] = field(default_factory=list)
    # Processing stage
    stage: str = "preprocessing"
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    history: List[Dict[str, Any]] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    @classmethod
    def from_dataframe(
        cls,
        df: pd.DataFrame,
        dataset_id: str,
        name: str = "",
        source_path: Optional[str] = None,
        source_format: Optional[str] = None,
        stage: str = "preprocessing",
        parent_id: Optional[str] = None,
        sample_rows: int = 5,
        compute_correlations: bool = False,
    ) -> "DataProfile":
        profile = cls(dataset_id=dataset_id, name=name, stage=stage)
        profile.source_path = source_path
        profile.source_format = source_format
        profile.parent_id = parent_id
        profile.refresh_from(df, sample_rows=sample_rows,
                             compute_correlations=compute_correlations)
        return profile

    def refresh_from(
        self, df: pd.DataFrame, sample_rows: int = 5,
        compute_correlations: bool = False,
    ) -> None:
        n_rows, n_cols = df.shape
        self.shape = (n_rows, n_cols)
        self.columns = df.columns.tolist()
        self.dtypes = {str(c): str(df[c].dtype) for c in df.columns}

        self.numeric_cols = df.select_dtypes(include="number").columns.tolist()
        self.categorical_cols = df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
        self.datetime_cols = df.select_dtypes(include=["datetime64", "datetimetz"]).columns.tolist()
        self.bool_cols = df.select_dtypes(include=["bool"]).columns.tolist()

        self.missing = {str(c): int(df[c].isna().sum()) for c in df.columns}
        self.missing_total = sum(self.missing.values())
        self.missing_pct = round(self.missing_total / max(n_rows * n_cols, 1), 4)

        mem_bytes = df.memory_usage(deep=True).sum()
        self.memory_mb = round(mem_bytes / 1024 / 1024, 4)
        self.memory_readable = self._format_bytes(mem_bytes)

        try:
            self.duplicate_rows = int(df.duplicated().sum())
            self.duplicate_pct = round(self.duplicate_rows / max(n_rows, 1), 4)
        except Exception:
            self.duplicate_rows = -1
            self.duplicate_pct = 0.0

        self.numeric_stats = {}
        for col in self.numeric_cols:
            s = df[col].dropna()
            if len(s) > 0:
                self.numeric_stats[col] = {
                    "mean": round(float(s.mean()), 6),
                    "std": round(float(s.std()), 6),
                    "min": round(float(s.min()), 6),
                    "max": round(float(s.max()), 6),
                    "median": round(float(s.median()), 6),
                }

        self.categorical_stats = {}
        for col in self.categorical_cols:
            s = df[col].dropna()
            if len(s) > 0:
                vc = s.value_counts()
                self.categorical_stats[col] = {
                    "nunique": int(s.nunique()),
                    "top": str(vc.index[0]),
                    "top_freq": int(vc.iloc[0]),
                }

        sample_n = min(sample_rows, n_rows)
        if sample_n > 0:
            self.sample_head = df.head(sample_n).to_dict(orient="records")
            self.sample_tail = df.tail(sample_n).to_dict(orient="records")
            try:
                self.sample_random = df.sample(sample_n, random_state=42).to_dict(orient="records")
            except Exception:
                self.sample_random = []

        if compute_correlations and len(self.numeric_cols) >= 2:
            try:
                corr = df[self.numeric_cols].corr()
                self.correlations = {
                    str(c): {str(k): round(float(v), 4) for k, v in row.items()}
                    for c, row in corr.to_dict().items()
                }
            except Exception:
                self.correlations = None

        self.column_profiles = {}
        for col in df.columns:
            self.column_profiles[str(col)] = self._profile_column(df[col])

        self.warnings = self._check_quality(df)
        self.updated_at = time.time()

    def _profile_column(self, s: pd.Series) -> ColumnProfile:
        cp = ColumnProfile(name=str(s.name), dtype=str(s.dtype))
        cp.non_null_count = int(s.count())
        cp.null_count = int(s.isna().sum())
        cp.null_pct = round(cp.null_count / max(len(s), 1), 4)
        cp.unique_count = int(s.nunique())

        if pd.api.types.is_numeric_dtype(s):
            valid = s.dropna()
            if len(valid) > 0:
                cp.mean = round(float(valid.mean()), 6)
                cp.std = round(float(valid.std()), 6)
                cp.min_val = round(float(valid.min()), 6)
                cp.max_val = round(float(valid.max()), 6)
                cp.median = round(float(valid.median()), 6)
                cp.q25 = round(float(valid.quantile(0.25)), 6)
                cp.q75 = round(float(valid.quantile(0.75)), 6)
                cp.skewness = round(float(valid.skew()), 6)
                cp.kurtosis = round(float(valid.kurtosis()), 6)
                cp.zero_count = int((valid == 0).sum())
                cp.negative_count = int((valid < 0).sum())
        elif pd.api.types.is_datetime64_any_dtype(s):
            valid = s.dropna()
            if len(valid) > 0:
                cp.min_date = str(valid.min())
                cp.max_date = str(valid.max())
                try:
                    cp.date_range_days = float((valid.max() - valid.min()).days)
                except Exception:
                    pass
        else:
            valid = s.dropna()
            if len(valid) > 0:
                vc = valid.value_counts()
                cp.top_value = str(vc.index[0])
                cp.top_freq = int(vc.iloc[0])
                if len(vc) > 1:
                    cp.bottom_value = str(vc.index[-1])
                    cp.bottom_freq = int(vc.iloc[-1])
        return cp

    def _check_quality(self, df: pd.DataFrame) -> List[str]:
        warnings = []
        n_rows = len(df)
        if n_rows == 0:
            warnings.append("Dataset is empty")
            return warnings
        for col in df.columns:
            miss_pct = df[col].isna().mean()
            if miss_pct > 0.5:
                warnings.append(f"Column '{col}' missing rate {miss_pct:.1%} > 50%")
            elif miss_pct > 0.2:
                warnings.append(f"Column '{col}' missing rate {miss_pct:.1%} > 20%")
        if self.duplicate_pct > 0.1:
            warnings.append(f"Duplicate rows rate {self.duplicate_pct:.1%} > 10%")
        for col in self.numeric_cols:
            s = df[col].dropna()
            if len(s) > 0 and s.std() == 0:
                warnings.append(f"Column '{col}' has zero variance (constant)")
        high_card = [c for c in self.categorical_cols
                     if df[c].nunique() > min(100, n_rows * 0.5)]
        if high_card:
            warnings.append(f"High cardinality columns: {high_card[:5]}")
        return warnings

    @staticmethod
    def _format_bytes(b: float) -> str:
        for unit in ["B", "KB", "MB", "GB"]:
            if b < 1024:
                return f"{b:.1f}{unit}"
            b /= 1024
        return f"{b:.1f}TB"

    def add_history(self, step: str, summary: str = "", params: Optional[Dict] = None) -> None:
        entry = {"step": step, "timestamp": time.time(), "summary": summary}
        if params:
            entry["params"] = params
        self.history.append(entry)
        self.updated_at = time.time()

    def add_to_lineage(self, dataset_id: str) -> None:
        """Add a dataset to the lineage chain."""
        if dataset_id not in self.lineage:
            self.lineage.append(dataset_id)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dataset_id": self.dataset_id,
            "name": self.name,
            "shape": list(self.shape),
            "columns": self.columns,
            "dtypes": self.dtypes,
            "missing": self.missing,
            "missing_total": self.missing_total,
            "missing_pct": self.missing_pct,
            "memory_mb": self.memory_mb,
            "memory_readable": self.memory_readable,
            "duplicate_rows": self.duplicate_rows,
            "duplicate_pct": self.duplicate_pct,
            "column_types": {
                "numeric": self.numeric_cols,
                "categorical": self.categorical_cols,
                "datetime": self.datetime_cols,
                "bool": self.bool_cols,
            },
            "numeric_stats": self.numeric_stats,
            "categorical_stats": self.categorical_stats,
            "correlations": self.correlations,
            "sample_head": self.sample_head,
            "sample_tail": self.sample_tail,
            "source_path": self.source_path,
            "source_format": self.source_format,
            "parent_id": self.parent_id,
            "lineage": self.lineage,
            "stage": self.stage,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "history": self.history,
            "warnings": self.warnings,
        }

    def summary(self) -> Dict[str, Any]:
        return {
            "dataset_id": self.dataset_id,
            "name": self.name,
            "shape": list(self.shape),
            "columns": self.columns,
            "dtypes": self.dtypes,
            "missing_total": self.missing_total,
            "missing_pct": self.missing_pct,
            "missing_cols": {k: v for k, v in self.missing.items() if v > 0},
            "memory_mb": self.memory_mb,
            "memory_readable": self.memory_readable,
            "duplicate_rows": self.duplicate_rows,
            "column_types": {
                "numeric": self.numeric_cols,
                "categorical": self.categorical_cols,
                "datetime": self.datetime_cols,
            },
            "parent_id": self.parent_id,
            "stage": self.stage,
            "warnings": self.warnings,
            "history_count": len(self.history),
        }

    def brief(self) -> str:
        rows, cols = self.shape
        return (
            f"[{self.dataset_id}] {self.name}: "
            f"{rows}x{cols}, missing={self.missing_total}, "
            f"dup={self.duplicate_rows}, mem={self.memory_readable}, "
            f"stage={self.stage}"
        )
