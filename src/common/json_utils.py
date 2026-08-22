"""JSON 安全序列化工具。"""
from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from datetime import datetime, date
from pathlib import Path
from typing import Any


def json_default(obj: Any) -> Any:
    """json.dumps 的 default 回调，处理非常规 JSON 类型。"""
    if isinstance(obj, (datetime, date)):
        return obj.isoformat()
    if isinstance(obj, Path):
        return str(obj)
    if is_dataclass(obj) and not isinstance(obj, type):
        return asdict(obj)
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        return obj.to_dict()
    if hasattr(obj, "tolist") and callable(obj.tolist):
        return obj.tolist()
    return repr(obj)


def safe_dumps(obj: Any, *, indent: int = 2, ensure_ascii: bool = False) -> str:
    """安全 JSON 序列化，自动处理非常规类型。"""
    return json.dumps(obj, default=json_default, indent=indent, ensure_ascii=ensure_ascii)


def safe_loads(s: str) -> Any:
    """JSON 反序列化。"""
    return json.loads(s)
