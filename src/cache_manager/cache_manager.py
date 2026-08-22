# Cache manager - unified temp file management for MCP.
from __future__ import annotations

import shutil
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from ..common.types import PathLike, Stage

CACHE_DIRS = ["preprocessing", "analysis", "modeling", "plotting", "advanced", "tracker", "ui"]


class CacheManager:
    _instance = None

    def __new__(cls, base_dir="cache"):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._base = Path(base_dir)
            cls._instance._ensure_dirs()
        return cls._instance

    @classmethod
    def reset(cls):
        cls._instance = None

    def _ensure_dirs(self):
        for sub in CACHE_DIRS:
            (self._base / sub).mkdir(parents=True, exist_ok=True)

    @property
    def base_dir(self):
        return self._base

    def stage_dir(self, stage):
        d = self._base / stage
        d.mkdir(parents=True, exist_ok=True)
        return d

    def get_path(self, stage, filename):
        return self.stage_dir(stage) / filename

    def create_temp_file(self, stage, suffix=".tmp", prefix="tmp_"):
        name = f"{prefix}{uuid.uuid4().hex[:8]}{suffix}"
        path = self.stage_dir(stage) / name
        path.touch()
        return path

    def save_temp_data(self, stage, data, filename=None, fmt="csv"):
        if filename is None:
            filename = f"data_{uuid.uuid4().hex[:8]}.{fmt}"
        path = self.stage_dir(stage) / filename
        if isinstance(data, pd.DataFrame):
            if fmt == "csv":
                data.to_csv(path, index=False)
            elif fmt == "parquet":
                data.to_parquet(path, index=False)
            elif fmt == "json":
                data.to_json(path, orient="records", force_ascii=False)
            else:
                raise ValueError(f"Unsupported format: {fmt}")
        else:
            import pickle
            with open(path, "wb") as f:
                pickle.dump(data, f)
        return path

    def list_files(self, stage):
        d = self.stage_dir(stage)
        files = []
        for fp in sorted(d.iterdir()):
            if fp.is_file():
                stat = fp.stat()
                files.append({"name": fp.name, "path": str(fp), "size_bytes": stat.st_size, "modified": stat.st_mtime})
        return files

    def list_all_files(self):
        return {stage: self.list_files(stage) for stage in CACHE_DIRS}

    def cleanup_stage(self, stage, max_age_hours=24.0):
        cutoff = time.time() - max_age_hours * 3600
        d = self.stage_dir(stage)
        removed = 0
        for fp in d.iterdir():
            if fp.is_file() and fp.stat().st_mtime < cutoff:
                try:
                    fp.unlink()
                    removed += 1
                except Exception:
                    continue
        return removed

    def cleanup_all(self, max_age_hours=24.0):
        return {stage: self.cleanup_stage(stage, max_age_hours) for stage in CACHE_DIRS}

    def clear_stage(self, stage):
        d = self.stage_dir(stage)
        removed = 0
        for fp in d.iterdir():
            if fp.is_file():
                try:
                    fp.unlink()
                    removed += 1
                except Exception:
                    continue
        return removed

    def clear_all(self):
        total = 0
        for stage in CACHE_DIRS:
            total += self.clear_stage(stage)
        return total

    def stats(self):
        result = {}
        total_size = 0
        total_count = 0
        for stage in CACHE_DIRS:
            d = self.stage_dir(stage)
            files = [f for f in d.iterdir() if f.is_file()]
            size = sum(f.stat().st_size for f in files)
            result[stage] = {"file_count": len(files), "total_bytes": size}
            total_size += size
            total_count += len(files)
        result["total"] = {"file_count": total_count, "total_bytes": total_size}
        return result
