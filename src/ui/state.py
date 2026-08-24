# Session state manager for UI - backed by MCPServer
from __future__ import annotations
from pathlib import Path
from typing import Any, Dict, List, Optional
import pandas as pd
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.mcp_server.server import MCPServer
from src.tracker import ProfileManager, CallTracker
from src.cache_manager import CacheManager

# Tools that do not count as "operations" for tracking
_SKIP_TRACKING = frozenset({
    "list_datasets", "list_preprocessing_methods",
    "list_analysis_methods", "list_modeling_methods",
    "list_advanced_methods", "cache_stats",
    "get_pipeline_report", "get_method_schema",
})

# Map tool names to step categories
_STEP_MAP = {
    "load_data": "load",
    "clean_data": "preprocess", "transform_data": "preprocess",
    "split_data": "preprocess", "execute_preprocessing": "preprocess",
    "analyze_summary": "analyze", "analyze_correlation": "analyze",
    "analyze_distribution": "analyze", "hypothesis_test": "analyze",
    "execute_analysis": "analyze",
    "regression": "model", "classification": "model",
    "clustering": "model", "evaluate_model": "model",
    "grid_search": "model", "execute_modeling": "model",
}


class SessionState:
    """Singleton session state backed by MCPServer.

    Convenience properties ``preprocessing``, ``analysis``, ``modeling``
    expose the underlying interface objects from MCPServer so that callers
    (including tests) can access them directly when needed.
    """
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
        self.server = MCPServer()
        self.pm = ProfileManager()
        self.tracker = CallTracker()
        self.cache = CacheManager()
        self.current_dataset_id: Optional[str] = None
        self.operations_done: List[str] = []
        self.step_completed: Dict[str, bool] = {
            "load": False, "preprocess": False,
            "analyze": False, "model": False,
        }
        self.loaded_datasets: List[Any] = []

    # ------------------------------------------------------------------
    # Convenience properties: expose interface objects from MCPServer
    # ------------------------------------------------------------------
    @property
    def preprocessing(self):
        """PreprocessingInterface instance."""
        return self.server._preprocessing

    @property
    def analysis(self):
        """AnalysisInterface instance."""
        return self.server._analysis

    @property
    def modeling(self):
        """ModelingInterface instance."""
        return self.server._modeling

    # ------------------------------------------------------------------
    # Core tool dispatch
    # ------------------------------------------------------------------
    def call_tool(self, tool_name: str, **kwargs):
        """Dispatch a tool call through the MCP Server and track it."""
        result_json = self.server.call_tool(tool_name, **kwargs)
        result = json.loads(result_json)
        # Track operations (only for dict results with success=True)
        if isinstance(result, dict) and result.get("success"):
            if tool_name not in _SKIP_TRACKING:
                if tool_name not in self.operations_done:
                    self.operations_done.append(tool_name)
                # Update step_completed flags
                step = _STEP_MAP.get(tool_name)
                if step:
                    self.step_completed[step] = True
        return result

    # ------------------------------------------------------------------
    # Dataset helpers
    # ------------------------------------------------------------------
    def refresh_datasets(self):
        self.loaded_datasets = self.pm.list_all()

    def get_current_df(self):
        """Read the current dataset as a DataFrame (or None)."""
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
        """Return a summary dict for the current dataset (or None)."""
        if not self.current_dataset_id:
            return None
        try:
            return self.pm.get(self.current_dataset_id).summary()
        except Exception:
            return None

    # ------------------------------------------------------------------
    # Schema / method queries
    # ------------------------------------------------------------------
    def get_method_schema(self, method_name: str, module: str = None) -> dict:
        result = self.call_tool("get_method_schema", method_name=method_name, module=module)
        if isinstance(result, dict) and result.get("success"):
            return result.get("schema", {})
        return {}

    def get_module_methods(self, module: str) -> list:
        """List methods for a module (preprocessing / analysis / modeling)."""
        tool_name = f"list_{module}_methods"
        result = self.call_tool(tool_name)
        if isinstance(result, list):
            return result
        if isinstance(result, dict) and "methods" in result:
            return result["methods"]
        return []

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------
    def reset(self):
        ProfileManager.reset()
        CallTracker.reset()
        CacheManager.reset()
        self._initialized = False
        self.operations_done = []
        self.step_completed = {
            "load": False, "preprocess": False,
            "analyze": False, "model": False,
        }
        self.__init__()

    @classmethod
    def reset_singleton(cls):
        cls._instance = None


def get_state() -> SessionState:
    """Return the global singleton SessionState."""
    return SessionState()
