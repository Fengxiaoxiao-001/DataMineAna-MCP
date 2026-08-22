# Session state manager for UI - backed by MCPServer
from __future__ import annotations
from pathlib import Path
from typing import Any, Dict, List, Optional
import pandas as pd
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.mcp_server.server import MCPServer
from src.tracker import ProfileManager, CallTracker
from src.cache_manager import CacheManager


class SessionState:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self._initialized = True
        # MCP Server is the single source of truth
        self.server = MCPServer()
        self.pm = ProfileManager()
        self.tracker = CallTracker()
        self.cache = CacheManager()
        self.current_dataset_id = None
        self.step_completed = {"load": False, "preprocess": False, "analyze": False, "model": False}
        self.loaded_datasets = []

    def call_tool(self, tool_name: str, **kwargs) -> dict:
        import json
        result_json = self.server.call_tool(tool_name, **kwargs)
        return json.loads(result_json)

    def refresh_datasets(self):
        self.loaded_datasets = self.pm.list_all()

    def get_current_df(self):
        if not self.current_dataset_id:
            return None
        try:
            profile = self.pm.get(self.current_dataset_id)
            p = Path(profile.source_path)
            if not p.exists():
                return None
            if p.suffix == ".csv":
                return pd.read_csv(p)
            elif p.suffix in (".xls", ".xlsx"):
                return pd.read_excel(p)
            elif p.suffix == ".parquet":
                return pd.read_parquet(p)
            return pd.read_csv(p)
        except Exception:
            return None

    def get_current_profile_summary(self):
        if not self.current_dataset_id:
            return None
        try:
            return self.pm.get(self.current_dataset_id).summary()
        except Exception:
            return None

    def get_method_schema(self, method_name: str, module: str = None) -> dict:
        result = self.call_tool("get_method_schema", method_name=method_name, module=module)
        if result.get("success"):
            return result.get("schema", {})
        return {}

    def get_module_methods(self, module: str) -> list:
        tool_name = f"list_{module}_methods"
        result = self.call_tool(tool_name)
        return result if isinstance(result, list) else []

    def reset(self):
        ProfileManager.reset()
        CallTracker.reset()
        CacheManager.reset()
        self._initialized = False
        self.__init__()

    @classmethod
    def reset_singleton(cls):
        cls._instance = None


def get_state() -> SessionState:
    return SessionState()
