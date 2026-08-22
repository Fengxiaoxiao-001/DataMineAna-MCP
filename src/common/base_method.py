"""Base method classes for all preprocessing/analysis/modeling methods.

Extension pattern:
1. Inherit BaseMethod
2. Implement name, description, parameters properties
3. Implement execute(df, **kwargs) -> MethodResult
4. Register in the corresponding module's loader

Method classes are NOT exposed externally - accessed only via MethodLoader.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import pandas as pd


# ======================================================================
# Parameter definition - describes one method parameter
# ======================================================================
@dataclass
class ParameterDef:
    """Parameter definition for a method.

    Used by both MCP (LLM) and UI (human) to understand what a method needs.
    UI auto-generates form fields based on these definitions.

    Attributes:
        name: Parameter name (used as kwargs key)
        type: Data type - str|int|float|bool|list|dict|column|columns|file
              Special types for UI:
                "column"  -> dropdown of dataset columns
                "columns" -> multi-select of dataset columns
                "file"    -> file upload widget
        required: Whether parameter must be provided
        default: Default value if not provided
        description: Human/LLM readable description
        options: List of allowed values (creates dropdown in UI)
        min_val: Minimum value for numeric types (UI slider)
        max_val: Maximum value for numeric types (UI slider)
        step: Step size for numeric slider in UI
        group: Parameter group name (for UI section grouping)
        placeholder: Placeholder text for UI input fields
    """
    name: str
    type: str = "str"
    required: bool = False
    default: Any = None
    description: str = ""
    options: Optional[List[str]] = None
    min_val: Optional[float] = None
    max_val: Optional[float] = None
    step: Optional[float] = None
    group: Optional[str] = None
    placeholder: str = ""

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "name": self.name,
            "type": self.type,
            "required": self.required,
            "description": self.description,
        }
        if self.default is not None:
            d["default"] = self.default
        if self.options:
            d["options"] = self.options
        if self.min_val is not None:
            d["min_val"] = self.min_val
        if self.max_val is not None:
            d["max_val"] = self.max_val
        if self.step is not None:
            d["step"] = self.step
        if self.group:
            d["group"] = self.group
        if self.placeholder:
            d["placeholder"] = self.placeholder
        return d


# ======================================================================
# Method execution result
# ======================================================================
@dataclass
class MethodResult:
    """Method execution result.

    Attributes:
        df: Result DataFrame (processed data or predictions)
        success: Whether execution succeeded
        message: Human-readable result message
        metrics: Numeric metrics (accuracy, r2, etc.)
        details: Extra information (model params, split info, etc.)
        image_path: Path to generated plot image (if any)
    """
    df: pd.DataFrame
    success: bool = True
    message: str = ""
    metrics: Dict[str, Any] = field(default_factory=dict)
    details: Dict[str, Any] = field(default_factory=dict)
    image_path: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to serializable dict (excluding df itself)."""
        d = {
            "success": self.success,
            "message": self.message,
            "metrics": self.metrics,
            "details": self.details,
            "shape": list(self.df.shape),
            "columns": self.df.columns.tolist(),
        }
        if self.image_path:
            d["image_path"] = self.image_path
        return d


# ======================================================================
# Base method class - all methods inherit from this
# ======================================================================
class BaseMethod(ABC):
    """Base class for all methods.

    Subclasses MUST implement:
    - name: unique identifier string
    - description: what the method does
    - execute(df, **kwargs) -> MethodResult

    Subclasses SHOULD implement:
    - parameters: list of ParameterDef for UI/MCP auto-adaptation
    - category: grouping label (cleaning, transformation, regression, etc.)
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique method identifier. Must not conflict with other methods."""
        ...

    @property
    @abstractmethod
    def description(self) -> str:
        """Brief description of what this method does."""
        ...

    @property
    def category(self) -> str:
        """Method category for grouping (e.g. 'cleaning', 'regression')."""
        return "general"

    @property
    def parameters(self) -> List[ParameterDef]:
        """Parameter definitions. Override to specify required/optional params.

        UI auto-generates form fields from these.
        MCP uses these to validate and fill parameters.
        """
        return []

    @abstractmethod
    def execute(self, df: pd.DataFrame, **kwargs: Any) -> MethodResult:
        """Execute the method.

        Args:
            df: Input DataFrame
            **kwargs: Method parameters (matching self.parameters)

        Returns:
            MethodResult with processed df and metadata
        """
        ...

    def get_schema(self) -> Dict[str, Any]:
        """Get complete method schema for MCP docs and UI generation."""
        return {
            "name": self.name,
            "description": self.description,
            "category": self.category,
            "parameters": [p.to_dict() for p in self.parameters],
        }

    def get_required_params(self) -> List[str]:
        """Get names of required parameters."""
        return [p.name for p in self.parameters if p.required]

    def get_optional_params(self) -> List[Dict[str, Any]]:
        """Get optional parameter info with defaults."""
        return [
            {"name": p.name, "default": p.default, "type": p.type}
            for p in self.parameters
            if not p.required
        ]
