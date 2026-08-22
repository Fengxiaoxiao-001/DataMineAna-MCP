"""MCP Server - bottom-layer interface.

Responsibilities:
1. Register all MCP tools
2. Handle tool call requests
3. Manage documentation delivery
4. Generate pipeline reports
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..preprocessing import PreprocessingInterface
from ..analysis import AnalysisInterface
from ..modeling import ModelingInterface
from ..tracker import ProfileManager, CallTracker
from ..cache_manager import CacheManager
from ..common.json_utils import safe_dumps


class MCPServer:
    """MCP Server - bottom-layer interface service."""

    def __init__(self) -> None:
        self._preprocessing = PreprocessingInterface()
        self._analysis = AnalysisInterface()
        self._modeling = ModelingInterface()
        self._pm = ProfileManager()
        self._tracker = CallTracker()
        self._cache = CacheManager()
        # Lazy-loaded modules
        self._plotting = None
        self._advanced_loader = None
        self._tools = self._build_tool_registry()

    @property
    def plotting(self):
        if self._plotting is None:
            try:
                from ..plotting import get_plotting_interface
                self._plotting = get_plotting_interface()
            except ImportError:
                pass
        return self._plotting

    @property
    def advanced_loader(self):
        if self._advanced_loader is None:
            try:
                from ..advanced import get_advanced_loader
                self._advanced_loader = get_advanced_loader()
            except ImportError:
                pass
        return self._advanced_loader

    def _build_tool_registry(self) -> Dict[str, Dict[str, Any]]:
        tools = {
            # Preprocessing common
            "load_data": {
                "handler": self._preprocessing.load,
                "module": "preprocessing", "common": True,
                "description": "Load data file, return dataset_id and profile",
            },
            "clean_data": {
                "handler": self._preprocessing.clean,
                "module": "preprocessing", "common": True,
                "description": "Data cleaning (missing/outliers/dedup/encode)",
            },
            "transform_data": {
                "handler": self._preprocessing.transform,
                "module": "preprocessing", "common": True,
                "description": "Data transformation (scale/log/encode/datetime/binning)",
            },
            "split_data": {
                "handler": self._preprocessing.split,
                "module": "preprocessing", "common": True,
                "description": "Data splitting (train/valid/test)",
            },
            "get_profile": {
                "handler": self._preprocessing.profile,
                "module": "preprocessing", "common": True,
                "description": "Get dataset profile",
            },
            # Preprocessing extended
            "execute_preprocessing": {
                "handler": self._preprocessing.execute_method,
                "module": "preprocessing", "common": False,
                "description": "Execute any preprocessing method by name",
            },
            "list_preprocessing_methods": {
                "handler": lambda: self._preprocessing._method_loader.list_methods(),
                "module": "preprocessing", "common": False,
                "description": "List all preprocessing methods with schemas",
            },
            "list_datasets": {
                "handler": self._preprocessing.list_datasets,
                "module": "preprocessing", "common": False,
                "description": "List all loaded datasets",
            },
            "delete_dataset": {
                "handler": self._preprocessing.delete_dataset,
                "module": "preprocessing", "common": False,
                "description": "Delete a dataset",
            },
            # Analysis common
            "analyze_summary": {
                "handler": self._analysis.summary,
                "module": "analysis", "common": True,
                "description": "Descriptive statistics summary",
            },
            "analyze_correlation": {
                "handler": self._analysis.correlation_analysis,
                "module": "analysis", "common": True,
                "description": "Correlation analysis",
            },
            "analyze_distribution": {
                "handler": self._analysis.distribution_analysis,
                "module": "analysis", "common": True,
                "description": "Distribution analysis",
            },
            "hypothesis_test": {
                "handler": self._analysis.hypothesis_test,
                "module": "analysis", "common": True,
                "description": "Hypothesis testing (t-test/chi2/ANOVA/normality)",
            },
            # Analysis extended
            "execute_analysis": {
                "handler": self._analysis.execute_method,
                "module": "analysis", "common": False,
                "description": "Execute any analysis method by name",
            },
            "list_analysis_methods": {
                "handler": lambda: self._analysis._method_loader.list_methods(),
                "module": "analysis", "common": False,
                "description": "List all analysis methods with schemas",
            },
            # Modeling common
            "regression": {
                "handler": self._modeling.regression,
                "module": "modeling", "common": True,
                "description": "Regression modeling",
            },
            "classification": {
                "handler": self._modeling.classification,
                "module": "modeling", "common": True,
                "description": "Classification modeling",
            },
            "clustering": {
                "handler": self._modeling.clustering,
                "module": "modeling", "common": True,
                "description": "Clustering modeling",
            },
            "evaluate_model": {
                "handler": self._modeling.evaluate,
                "module": "modeling", "common": True,
                "description": "Model evaluation (cross-validation)",
            },
            # Modeling extended
            "execute_modeling": {
                "handler": self._modeling.execute_method,
                "module": "modeling", "common": False,
                "description": "Execute any modeling method by name",
            },
            "grid_search": {
                "handler": self._modeling.grid_search,
                "module": "modeling", "common": False,
                "description": "Grid search hyperparameters",
            },
            "list_modeling_methods": {
                "handler": lambda: self._modeling._method_loader.list_methods(),
                "module": "modeling", "common": False,
                "description": "List all modeling methods with schemas",
            },
            "list_models": {
                "handler": self._modeling.list_models,
                "module": "modeling", "common": False,
                "description": "List all model types",
            },
            # Plotting
            "plot_distribution": {
                "handler": self._tool_plot_distribution,
                "module": "plotting", "common": True,
                "description": "Plot data distribution (histogram + KDE)",
            },
            "plot_box": {
                "handler": self._tool_plot_box,
                "module": "plotting", "common": True,
                "description": "Box plot for numeric columns",
            },
            "plot_correlation_heatmap": {
                "handler": self._tool_plot_correlation,
                "module": "plotting", "common": True,
                "description": "Correlation heatmap",
            },
            "plot_scatter": {
                "handler": self._tool_plot_scatter,
                "module": "plotting", "common": False,
                "description": "Scatter plot of two columns",
            },
            "plot_feature_importance": {
                "handler": self._tool_plot_feature_importance,
                "module": "plotting", "common": False,
                "description": "Feature importance bar chart",
            },
            "plot_before_after": {
                "handler": self._tool_plot_before_after,
                "module": "plotting", "common": False,
                "description": "Before/after comparison plot",
            },
            # Advanced / Extensions
            "list_advanced_methods": {
                "handler": self._tool_list_advanced,
                "module": "advanced", "common": False,
                "description": "List all advanced/extension methods",
            },
            "create_method": {
                "handler": self._tool_create_method,
                "module": "advanced", "common": False,
                "description": "Create a method from Python code string",
            },
            "get_method_schema": {
                "handler": self._tool_get_method_schema,
                "module": "system", "common": False,
                "description": "Get parameter schema for any method",
            },
            # System
            "get_call_records": {
                "handler": self._tracker.get_records,
                "module": "system", "common": False,
                "description": "Get call tracking records",
            },
            "get_pipeline_report": {
                "handler": self._tracker.get_pipeline_report,
                "module": "system", "common": True,
                "description": "Get full pipeline report (for papers)",
            },
            "cleanup_cache": {
                "handler": self._cache.cleanup_all,
                "module": "system", "common": False,
                "description": "Cleanup expired cache files",
            },
            "clear_cache": {
                "handler": self._cache.clear_all,
                "module": "system", "common": False,
                "description": "Clear all cache",
            },
            "cache_stats": {
                "handler": self._cache.stats,
                "module": "system", "common": False,
                "description": "Cache statistics",
            },
        }
        return tools

    # Plotting tool handlers
    def _tool_plot_distribution(self, dataset_id, columns=None, **kw):
        if not self.plotting:
            return {"success": False, "error": "Plotting module not available"}
        return self.plotting.plot_distribution(dataset_id, columns=columns, **kw)

    def _tool_plot_box(self, dataset_id, columns=None, **kw):
        if not self.plotting:
            return {"success": False, "error": "Plotting module not available"}
        return self.plotting.plot_box(dataset_id, columns=columns, **kw)

    def _tool_plot_correlation(self, dataset_id, columns=None, method="pearson", **kw):
        if not self.plotting:
            return {"success": False, "error": "Plotting module not available"}
        return self.plotting.plot_correlation_heatmap(dataset_id, columns=columns, method=method, **kw)

    def _tool_plot_scatter(self, dataset_id, x_col, y_col, color_col=None, **kw):
        if not self.plotting:
            return {"success": False, "error": "Plotting module not available"}
        return self.plotting.plot_scatter(dataset_id, x_col, y_col, color_col=color_col, **kw)

    def _tool_plot_feature_importance(self, model_result_id=None, feature_names=None, importance_values=None, **kw):
        if not self.plotting:
            return {"success": False, "error": "Plotting module not available"}
        return self.plotting.plot_feature_importance(feature_names=feature_names, importance_values=importance_values, **kw)

    def _tool_plot_before_after(self, dataset_id_before, dataset_id_after, columns=None, **kw):
        if not self.plotting:
            return {"success": False, "error": "Plotting module not available"}
        return self.plotting.plot_before_after(dataset_id_before, dataset_id_after, columns=columns, **kw)

    # Advanced tool handlers
    def _tool_list_advanced(self):
        if not self.advanced_loader:
            return {"success": False, "error": "Advanced module not available"}
        return {"success": True, "methods": self.advanced_loader.list_methods()}

    def _tool_create_method(self, code, module="preprocessing", **kw):
        if not self.advanced_loader:
            return {"success": False, "error": "Advanced module not available"}
        try:
            result = self.advanced_loader.load_from_code(code, module=module)
            return {"success": True, "registered": result}
        except Exception as e:
            return {"success": False, "error": str(e)}

    def _tool_get_method_schema(self, method_name, module=None):
        loaders = {
            "preprocessing": self._preprocessing._method_loader,
            "analysis": self._analysis._method_loader,
            "modeling": self._modeling._method_loader,
        }
        if module:
            loader = loaders.get(module)
            if loader and loader.has(method_name):
                return {"success": True, "schema": loader.get_class(method_name)().get_schema()}
        for m, loader in loaders.items():
            if loader.has(method_name):
                return {"success": True, "schema": loader.get_class(method_name)().get_schema(), "module": m}
        return {"success": False, "error": f"Method not found: {method_name}"}

    def call_tool(self, tool_name: str, **kwargs: Any) -> str:
        if tool_name not in self._tools:
            return safe_dumps({"success": False, "error": f"Unknown tool: {tool_name}", "available_tools": list(self._tools.keys())})
        tool = self._tools[tool_name]
        handler = tool["handler"]
        try:
            result = handler(**kwargs)
            return safe_dumps(result)
        except Exception as e:
            return safe_dumps({"success": False, "error": str(e), "tool": tool_name, "type": type(e).__name__})

    def list_tools(self) -> List[Dict[str, Any]]:
        return [{"name": name, "module": info["module"], "common": info["common"], "description": info["description"]} for name, info in self._tools.items()]

    def get_common_tools(self) -> List[Dict[str, Any]]:
        return [t for t in self.list_tools() if t["common"]]

    def get_all_tools(self) -> List[Dict[str, Any]]:
        return self.list_tools()

    def get_mcp_usage_docs(self) -> str:
        docs_path = Path(__file__).parent.parent.parent / "docs" / "MCP_USAGE.md"
        if docs_path.exists():
            return docs_path.read_text(encoding="utf-8")
        return "MCP usage docs not found."

    def get_common_api_docs(self) -> str:
        docs_path = Path(__file__).parent.parent.parent / "docs" / "COMMON_API.md"
        if docs_path.exists():
            return docs_path.read_text(encoding="utf-8")
        return "Common API docs not found."

    def get_full_api_docs(self) -> str:
        docs_path = Path(__file__).parent.parent.parent / "docs" / "FULL_API.md"
        if docs_path.exists():
            return docs_path.read_text(encoding="utf-8")
        return "Full API docs not found."
