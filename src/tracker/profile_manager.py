"""档案管理器（ProfileManager）—— 全局数据档案注册中心。

单例模式，管理所有数据集的 DataProfile。
"""
from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from .data_profile import DataProfile


class ProfileManager:
    """全局数据档案管理器（单例）。"""

    _instance: Optional["ProfileManager"] = None

    def __new__(cls) -> "ProfileManager":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._profiles: Dict[str, DataProfile] = {}
        return cls._instance

    @classmethod
    def reset(cls) -> None:
        if cls._instance is not None:
            cls._instance._profiles.clear()
        cls._instance = None

    @staticmethod
    def generate_id(prefix: str = "ds") -> str:
        short = uuid.uuid4().hex[:8]
        ts = int(time.time()) % 100000
        return f"{prefix}_{ts}_{short}"

    def register(self, profile: DataProfile) -> str:
        self._profiles[profile.dataset_id] = profile
        return profile.dataset_id

    def register_dataframe(
        self, df: pd.DataFrame, dataset_id: Optional[str] = None,
        name: str = "", source_path: Optional[str] = None,
        stage: str = "preprocessing", parent_id: Optional[str] = None,
    ) -> str:
        did = dataset_id or self.generate_id()
        profile = DataProfile.from_dataframe(
            df, dataset_id=did, name=name,
            source_path=source_path, stage=stage,
        )
        if parent_id:
            profile.parent_id = parent_id
            # Inherit lineage from parent
            try:
                parent = self.get(parent_id)
                profile.lineage = list(parent.lineage) + [parent_id]
            except KeyError:
                profile.lineage = [parent_id]
        return self.register(profile)

    def get(self, dataset_id: str) -> DataProfile:
        if dataset_id not in self._profiles:
            raise KeyError(f"数据集档案不存在: {dataset_id}")
        return self._profiles[dataset_id]

    def exists(self, dataset_id: str) -> bool:
        return dataset_id in self._profiles

    def list_all(self) -> List[str]:
        return [p.brief() for p in self._profiles.values()]

    def list_summaries(self) -> List[Dict[str, Any]]:
        return [p.summary() for p in self._profiles.values()]

    def refresh(self, dataset_id: str, df: pd.DataFrame) -> None:
        profile = self.get(dataset_id)
        profile.refresh_from(df)

    def update_stage(self, dataset_id: str, stage: str) -> None:
        profile = self.get(dataset_id)
        profile.stage = stage

    def add_history(self, dataset_id: str, step: str, summary: str = "", params: Optional[Dict] = None) -> None:
        profile = self.get(dataset_id)
        profile.add_history(step, summary, params)

    def unregister(self, dataset_id: str) -> bool:
        if dataset_id in self._profiles:
            del self._profiles[dataset_id]
            return True
        return False

    def clear(self) -> None:
        self._profiles.clear()

    def save_snapshot(self, path: str) -> None:
        data = {did: p.to_dict() for did, p in self._profiles.items()}
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def load_snapshot(self, path: str) -> None:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        for did, pdata in data.items():
            profile = DataProfile(
                dataset_id=pdata["dataset_id"],
                name=pdata.get("name", ""),
                shape=tuple(pdata.get("shape", (None, None))),
                columns=pdata.get("columns", []),
                dtypes=pdata.get("dtypes", {}),
                missing=pdata.get("missing", {}),
                memory_mb=pdata.get("memory_mb", 0.0),
                duplicate_rows=pdata.get("duplicate_rows", -1),
                numeric_stats=pdata.get("numeric_stats", {}),
                categorical_stats=pdata.get("categorical_stats", {}),
                sample_head=pdata.get("sample_head", []),
                source_path=pdata.get("source_path"),
                stage=pdata.get("stage", "preprocessing"),
                created_at=pdata.get("created_at", 0),
                updated_at=pdata.get("updated_at", 0),
                history=pdata.get("history", []),
            )
            self._profiles[did] = profile

