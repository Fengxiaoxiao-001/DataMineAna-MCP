"""函数调用追踪器（CallTracker）。

核心功能：每次 MCP 函数调用前后自动记录信息。
- 调用前：记录传入数据的格式、基本信息
- 调用后：记录返回结果信息、是否报错
- 自动更新 DataProfile
"""
from __future__ import annotations

import json
import time
import traceback
import functools
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, TypeVar

import pandas as pd

from .data_profile import DataProfile
from .profile_manager import ProfileManager

F = TypeVar("F", bound=Callable[..., Any])


@dataclass
class CallRecord:
    """单次函数调用的追踪记录。"""
    call_id: str
    function_name: str
    module: str
    timestamp: float
    input_summary: Dict[str, Any] = field(default_factory=dict)
    output_summary: Dict[str, Any] = field(default_factory=dict)
    success: bool = True
    error: Optional[str] = None
    elapsed_seconds: float = 0.0
    input_dataset_id: Optional[str] = None
    output_dataset_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "call_id": self.call_id,
            "function_name": self.function_name,
            "module": self.module,
            "timestamp": self.timestamp,
            "input_summary": self.input_summary,
            "output_summary": self.output_summary,
            "success": self.success,
            "error": self.error,
            "elapsed_seconds": self.elapsed_seconds,
            "input_dataset_id": self.input_dataset_id,
            "output_dataset_id": self.output_dataset_id,
        }


class CallTracker:
    """函数调用追踪器（单例）。"""

    _instance: Optional["CallTracker"] = None

    def __new__(cls, cache_dir: str = "cache/tracker") -> "CallTracker":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._cache_dir = Path(cache_dir)
            cls._instance._cache_dir.mkdir(parents=True, exist_ok=True)
            cls._instance.records: List[CallRecord] = []
            cls._instance._pm = ProfileManager()
        return cls._instance

    @classmethod
    def reset(cls) -> None:
        if cls._instance is not None:
            cls._instance.records.clear()
        cls._instance = None

    def before_call(
        self, function_name: str, module: str,
        kwargs: Dict[str, Any], input_dataset_id: Optional[str] = None,
    ) -> CallRecord:
        record = CallRecord(
            call_id=uuid.uuid4().hex[:12],
            function_name=function_name,
            module=module,
            timestamp=time.time(),
            input_dataset_id=input_dataset_id,
        )
        input_summary: Dict[str, Any] = {}
        for key, value in kwargs.items():
            if isinstance(value, pd.DataFrame):
                input_summary[key] = {
                    "type": "DataFrame",
                    "shape": list(value.shape),
                    "columns": [str(c) for c in value.columns[:20]],
                }
            elif isinstance(value, str) and len(value) < 200:
                input_summary[key] = value
            elif isinstance(value, (int, float, bool, type(None))):
                input_summary[key] = value
            elif isinstance(value, (list, tuple)):
                input_summary[key] = f"{type(value).__name__}[{len(value)}]"
            elif isinstance(value, dict):
                input_summary[key] = f"dict[{len(value)} keys]"
            else:
                input_summary[key] = f"{type(value).__name__}"
        record.input_summary = input_summary
        return record

    def after_call(
        self, record: CallRecord, result: Any = None,
        *, success: bool = True, error: Optional[str] = None,
        output_dataset_id: Optional[str] = None,
    ) -> CallRecord:
        record.elapsed_seconds = round(time.time() - record.timestamp, 4)
        record.success = success
        record.error = error
        record.output_dataset_id = output_dataset_id

        if success and result is not None:
            if isinstance(result, dict):
                record.output_summary = {
                    k: str(v)[:200] if not isinstance(v, (int, float, bool, type(None))) else v
                    for k, v in list(result.items())[:10]
                }
            else:
                record.output_summary = {"type": type(result).__name__}
        elif error:
            record.output_summary = {"error": error[:500]}

        self.records.append(record)
        self._save_record(record)
        return record

    def track(self, module: str) -> Callable[[F], F]:
        def decorator(func: F) -> F:
            @functools.wraps(func)
            def wrapper(*args: Any, **kwargs: Any) -> Any:
                import inspect
                sig = inspect.signature(func)
                param_names = list(sig.parameters.keys())
                all_kwargs = dict(kwargs)
                for i, arg in enumerate(args):
                    if i < len(param_names):
                        all_kwargs[param_names[i]] = arg

                input_dataset_id = None
                first_val = args[0] if args else None
                if isinstance(first_val, str) and self._pm.exists(first_val):
                    input_dataset_id = first_val

                record = self.before_call(func.__name__, module, all_kwargs, input_dataset_id)
                try:
                    result = func(*args, **kwargs)
                    out_id = None
                    if isinstance(result, dict):
                        out_id = result.get("dataset_id")
                    self.after_call(record, result, success=True, output_dataset_id=out_id)
                    return result
                except Exception as e:
                    self.after_call(record, None, success=False, error=str(e))
                    raise
            return wrapper  # type: ignore
        return decorator

    def get_records(self, limit: int = 50) -> List[Dict[str, Any]]:
        return [r.to_dict() for r in self.records[-limit:]]

    def get_records_by_module(self, module: str) -> List[Dict[str, Any]]:
        return [r.to_dict() for r in self.records if r.module == module]

    def get_records_by_dataset(self, dataset_id: str) -> List[Dict[str, Any]]:
        return [
            r.to_dict() for r in self.records
            if r.input_dataset_id == dataset_id or r.output_dataset_id == dataset_id
        ]

    def get_pipeline_report(self) -> Dict[str, Any]:
        """生成完整的调用流水线报告（用于写论文）。"""
        report = {
            "total_calls": len(self.records),
            "success_count": sum(1 for r in self.records if r.success),
            "fail_count": sum(1 for r in self.records if not r.success),
            "total_elapsed": round(sum(r.elapsed_seconds for r in self.records), 4),
            "steps": [],
        }
        for i, r in enumerate(self.records, 1):
            step = {
                "step": i,
                "function": r.function_name,
                "module": r.module,
                "success": r.success,
                "elapsed": r.elapsed_seconds,
                "timestamp": r.timestamp,
            }
            if r.input_dataset_id:
                step["input_dataset"] = r.input_dataset_id
            if r.output_dataset_id:
                step["output_dataset"] = r.output_dataset_id
            if r.input_summary:
                step["params"] = {
                    k: v for k, v in r.input_summary.items()
                    if k not in ("data", "df") and isinstance(v, (str, int, float, bool, type(None)))
                }
            if r.error:
                step["error"] = r.error
            report["steps"].append(step)
        return report

    def clear_records(self) -> None:
        self.records.clear()

    def _save_record(self, record: CallRecord) -> None:
        file_path = self._cache_dir / f"call_{record.call_id}.json"
        try:
            with open(file_path, "w", encoding="utf-8") as f:
                json.dump(record.to_dict(), f, ensure_ascii=False, indent=2)
        except Exception:
            pass

    def load_records(self) -> None:
        for fp in sorted(self._cache_dir.glob("call_*.json")):
            try:
                with open(fp, "r", encoding="utf-8") as f:
                    data = json.load(f)
                record = CallRecord(
                    call_id=data["call_id"],
                    function_name=data["function_name"],
                    module=data["module"],
                    timestamp=data["timestamp"],
                    input_summary=data.get("input_summary", {}),
                    output_summary=data.get("output_summary", {}),
                    success=data.get("success", True),
                    error=data.get("error"),
                    elapsed_seconds=data.get("elapsed_seconds", 0.0),
                    input_dataset_id=data.get("input_dataset_id"),
                    output_dataset_id=data.get("output_dataset_id"),
                )
                self.records.append(record)
            except Exception:
                continue

    def cleanup_old_records(self, max_age_hours: float = 24.0) -> int:
        cutoff = time.time() - max_age_hours * 3600
        removed = 0
        for fp in self._cache_dir.glob("call_*.json"):
            try:
                if fp.stat().st_mtime < cutoff:
                    fp.unlink()
                    removed += 1
            except Exception:
                continue
        self.records = [r for r in self.records if r.timestamp >= cutoff]
        return removed
