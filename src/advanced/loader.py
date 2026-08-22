"""Advanced method loader with dynamic code loading.

Extends MethodLoader to support:
- Auto-discovery from src/advanced/methods/ (persistent extensions)
- Auto-discovery from cache/advanced/ (runtime/dynamic methods)
- Loading methods from arbitrary .py files
- Creating methods from Python code strings (LLM-generated or UI-written)
"""
from __future__ import annotations

import importlib
import importlib.util
import inspect
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Type

import pandas as pd

from ..common.base_method import BaseMethod, MethodResult
from ..common.method_loader import MethodLoader

# Project root (two levels up from src/advanced/loader.py)
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

# Persistent extensions directory (part of the src.advanced.methods package)
_METHODS_DIR = Path(__file__).resolve().parent / "methods"

# Runtime/dynamic methods directory (relative to project root)
_RUNTIME_DIR = _PROJECT_ROOT / "cache" / "advanced"


class AdvancedLoader(MethodLoader):
    """Dynamic method loader for advanced / user-defined methods.

    Lifecycle:
        1. __init__ calls _auto_discover() to load all built-in and
           cached methods.
        2. load_from_file(path) can register additional methods from any
           .py file on disk.
        3. load_from_code(code, name) compiles Python source at runtime,
           registers the discovered BaseMethod subclasses, and persists
           the source to cache/advanced/ for the session.
    """

    def __init__(self) -> None:
        super().__init__(name="advanced")
        # Tracks where each method came from (filepath or "<dynamic>")
        self._source_map: Dict[str, str] = {}
        self._auto_discover()

    # ------------------------------------------------------------------
    # Auto-discovery
    # ------------------------------------------------------------------
    def _auto_discover(self) -> None:
        """Scan built-in methods/ and cache/advanced/ directories."""
        # --- Built-in methods (proper package -> use register_module) ---
        try:
            self.register_module("src.advanced.methods")
            # register_module doesn't track sources, so fill them in
            for name, cls in self._registry.items():
                if name not in self._source_map:
                    try:
                        self._source_map[name] = inspect.getfile(cls)
                    except (TypeError, OSError):
                        self._source_map[name] = "<module>"
        except Exception as exc:
            print(f"[AdvancedLoader] error loading built-in methods: {exc}")

        # --- Runtime/cached methods (standalone files -> use load_from_file) ---
        if not _RUNTIME_DIR.exists():
            _RUNTIME_DIR.mkdir(parents=True, exist_ok=True)

        for py_file in sorted(_RUNTIME_DIR.glob("*.py")):
            if py_file.name.startswith("__"):
                continue
            try:
                self.load_from_file(str(py_file))
            except Exception as exc:
                print(f"[AdvancedLoader] skipping {py_file.name}: {exc}")

    # ------------------------------------------------------------------
    # File-based loading
    # ------------------------------------------------------------------
    def load_from_file(self, filepath: str) -> List[str]:
        """Load all BaseMethod subclasses from a .py file.

        The file is executed in an isolated namespace with common
        base classes pre-injected so that both absolute and simple
        imports work.

        Args:
            filepath: Absolute or relative path to a Python source file.

        Returns:
            List of registered method names.

        Raises:
            ValueError: If a discovered method name conflicts with an
                already-registered method.
        """
        filepath = str(Path(filepath).resolve())

        # Pre-inject common classes into the namespace so the loaded
        # file can reference BaseMethod/MethodResult/ParameterDef
        # without needing a full package import.
        namespace: Dict[str, Any] = {
            "__name__": "_adv_file",
            "__file__": filepath,
            "__builtins__": __builtins__,
            "pd": pd,
            "BaseMethod": BaseMethod,
            "MethodResult": MethodResult,
            "ParameterDef": __import__(
                "src.common.base_method", fromlist=["ParameterDef"]
            ).ParameterDef,
        }

        source = Path(filepath).read_text(encoding="utf-8")
        try:
            compiled = compile(source, filepath, "exec")
            exec(compiled, namespace)  # noqa: S102
        except Exception as exc:
            raise ImportError(f"Error executing {filepath}: {exc}") from exc

        names = self._scan_and_register(namespace)
        for n in names:
            self._source_map[n] = filepath
        return names

    def _scan_and_register(self, namespace: Dict[str, Any]) -> List[str]:
        """Inspect a namespace dict, register every BaseMethod subclass.

        Returns list of newly registered method names.
        Raises ValueError on name conflict.
        """
        registered: List[str] = []
        for _attr_name, obj in namespace.items():
            if (
                inspect.isclass(obj)
                and issubclass(obj, BaseMethod)
                and obj is not BaseMethod
            ):
                temp = obj()
                if self.has(temp.name):
                    raise ValueError(
                        f"Method name conflict: '{temp.name}' is already "
                        f"registered.  Unregister or rename before loading."
                    )
                self.register(obj)
                registered.append(temp.name)
        return registered

    # ------------------------------------------------------------------
    # Code-string loading (LLM / UI / programmatic)
    # ------------------------------------------------------------------
    def load_from_code(
        self,
        code_string: str,
        method_name: Optional[str] = None,
    ) -> List[str]:
        """Execute a Python code string and register any BaseMethod subclasses.

        Steps:
            1. Execute *code_string* in an isolated namespace that
               already contains the common base classes.
            2. Discover every BaseMethod subclass in the namespace.
            3. Register them (with conflict checks).
            4. Persist the source to cache/advanced/<timestamp>.py so
               the method survives until the cache is cleared.

        Args:
            code_string: Valid Python source code that (should) define
                one or more BaseMethod subclasses.
            method_name: Optional hint used only for the persisted
                filename when no classes are found.

        Returns:
            List of registered method names.

        Raises:
            ValueError: On name conflict.
            RuntimeError: If no BaseMethod subclasses are found.
        """
        # --- isolated namespace with common imports available ---
        namespace: Dict[str, Any] = {
            "__name__": "_adv_dynamic",
            "__builtins__": __builtins__,
            "pd": pd,
            "BaseMethod": BaseMethod,
            "MethodResult": MethodResult,
            "ParameterDef": __import__(
                "src.common.base_method", fromlist=["ParameterDef"]
            ).ParameterDef,
        }

        try:
            exec(compile(code_string, "<advanced_dynamic>", "exec"), namespace)  # noqa: S102
        except Exception as exc:
            raise RuntimeError(f"Error executing code string: {exc}") from exc

        # --- discover and register ---
        registered: List[str] = []
        for _attr_name, obj in namespace.items():
            if (
                inspect.isclass(obj)
                and issubclass(obj, BaseMethod)
                and obj is not BaseMethod
            ):
                temp = obj()
                if self.has(temp.name):
                    raise ValueError(
                        f"Method name conflict: '{temp.name}' is already "
                        f"registered."
                    )
                self.register(obj)
                registered.append(temp.name)
                self._source_map[temp.name] = "<dynamic>"

        if not registered:
            raise RuntimeError(
                "No BaseMethod subclasses found in the provided code string."
            )

        # --- persist to cache/advanced/ ---
        _RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        hint = method_name or registered[0]
        safe_hint = "".join(c if c.isalnum() or c == "_" else "_" for c in hint)
        cache_path = _RUNTIME_DIR / f"{stamp}_{safe_hint}.py"
        cache_path.write_text(code_string, encoding="utf-8")

        # Update source map to point to persisted file
        for n in registered:
            self._source_map[n] = str(cache_path)

        return registered

    # ------------------------------------------------------------------
    # Unregistration (useful for hot-swapping)
    # ------------------------------------------------------------------
    def unregister(self, name: str) -> None:
        """Remove a method from the registry by name."""
        if name not in self._registry:
            raise KeyError(f"Method '{name}' is not registered")
        del self._registry[name]
        self._source_map.pop(name, None)

    # ------------------------------------------------------------------
    # Introspection helpers
    # ------------------------------------------------------------------
    def list_sources(self) -> Dict[str, str]:
        """Return {method_name: source_file_path} for all registered methods."""
        return dict(self._source_map)
