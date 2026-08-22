"""方法加载器——注册和管理方法类。

使用方式：
    loader = MethodLoader()
    loader.register(HandleMissingMethod)
    loader.register(DropDuplicatesMethod)

    # 或批量注册
    loader.register_module("src.preprocessing.methods")

    # 调用
    result = loader.execute("handle_missing", df, strategy="mean")

    # 查询
    loader.list_methods()  # [{name, description, parameters}]
"""
from __future__ import annotations

import importlib
import inspect
import pkgutil
from typing import Any, Dict, List, Optional, Type

import pandas as pd

from .base_method import BaseMethod, MethodResult


class MethodLoader:
    """方法加载器。

    职责：
    - 注册方法类（单个/批量/模块扫描）
    - 根据名称实例化并执行方法
    - 提供方法列表和 schema
    """

    def __init__(self, name: str = "default") -> None:
        self._name = name
        self._registry: Dict[str, Type[BaseMethod]] = {}

    @property
    def name(self) -> str:
        return self._name

    # ------------------------------------------------------------------
    # 注册
    # ------------------------------------------------------------------
    def register(self, method_class: Type[BaseMethod]) -> None:
        """注册单个方法类。"""
        if not (isinstance(method_class, type) and issubclass(method_class, BaseMethod)):
            raise TypeError(f"{method_class} 必须是 BaseMethod 的子类")
        instance = method_class()
        if instance.name in self._registry:
            raise ValueError(f"方法名重复: {instance.name}")
        self._registry[instance.name] = method_class

    def register_many(self, classes: List[Type[BaseMethod]]) -> None:
        """批量注册方法类。"""
        for cls in classes:
            self.register(cls)

    def register_module(self, module_path: str) -> None:
        """扫描指定模块/包，自动注册所有 BaseMethod 子类。

        Args:
            module_path: 模块路径，如 "src.preprocessing.methods"
        """
        mod = importlib.import_module(module_path)

        # 如果是包，扫描所有子模块
        if hasattr(mod, "__path__"):
            for importer, modname, ispkg in pkgutil.walk_packages(
                mod.__path__, prefix=mod.__name__ + "."
            ):
                sub = importlib.import_module(modname)
                self._scan_module(sub)
        else:
            self._scan_module(mod)

    def _scan_module(self, module: Any) -> None:
        """扫描模块中的 BaseMethod 子类并注册。"""
        for name, obj in inspect.getmembers(module, inspect.isclass):
            if issubclass(obj, BaseMethod) and obj is not BaseMethod:
                self.register(obj)

    # ------------------------------------------------------------------
    # 查询
    # ------------------------------------------------------------------
    def has(self, name: str) -> bool:
        return name in self._registry

    def get_class(self, name: str) -> Type[BaseMethod]:
        """获取方法类（不实例化）。"""
        if name not in self._registry:
            raise KeyError(f"未知方法: {name}，可用方法: {list(self._registry.keys())}")
        return self._registry[name]

    def list_methods(self) -> List[Dict[str, Any]]:
        """列出所有已注册方法的 schema。"""
        result = []
        for name, cls in self._registry.items():
            instance = cls()
            result.append(instance.get_schema())
        return result

    def list_names(self) -> List[str]:
        """列出所有方法名。"""
        return list(self._registry.keys())

    def list_by_category(self) -> Dict[str, List[str]]:
        """按分类列出方法名。"""
        categories: Dict[str, List[str]] = {}
        for name, cls in self._registry.items():
            instance = cls()
            cat = instance.category
            if cat not in categories:
                categories[cat] = []
            categories[cat].append(name)
        return categories

    # ------------------------------------------------------------------
    # 执行
    # ------------------------------------------------------------------
    def execute(self, name: str, df: pd.DataFrame, **kwargs: Any) -> MethodResult:
        """执行指定方法。

        Args:
            name: 方法名
            df: 输入 DataFrame
            **kwargs: 方法参数

        Returns:
            MethodResult
        """
        cls = self.get_class(name)
        instance = cls()
        return instance.execute(df, **kwargs)

    def execute_safe(self, name: str, df: pd.DataFrame, **kwargs: Any) -> MethodResult:
        """安全执行（捕获异常，不会抛出）。"""
        try:
            return self.execute(name, df, **kwargs)
        except Exception as e:
            return MethodResult(df=df, success=False, message=f"{type(e).__name__}: {e}")
