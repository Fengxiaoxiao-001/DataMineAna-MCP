# Shared UI components for dynamic method execution
from __future__ import annotations
import json
from typing import Any, Dict, List, Optional, Tuple

import gradio as gr

from ..state import get_state


def build_method_selector(module: str) -> Tuple[gr.Dropdown, gr.Button]:
    state = get_state()
    methods = state.get_module_methods(module)
    names = [m["name"] for m in methods] if isinstance(methods, list) else []

    method_dd = gr.Dropdown(
        label=f"Select {module} method",
        choices=names,
        interactive=True,
    )
    refresh_btn = gr.Button("Refresh", size="sm")
    return method_dd, refresh_btn


def build_dynamic_params(method_name: str, module: str) -> dict:
    state = get_state()
    if not method_name:
        return {"components": [], "schema": {}}

    schema = state.get_method_schema(method_name, module=module)
    if not schema:
        return {"components": [], "schema": {}}

    params = schema.get("parameters", [])
    components = []
    for p in params:
        comp = _param_to_component(p)
        if comp:
            components.append(comp)
    return {"components": components, "schema": schema}


def _param_to_component(p: dict):
    name = p.get("name", "")
    ptype = p.get("type", "str")
    desc = p.get("description", name)
    default = p.get("default")
    options = p.get("options")
    required = p.get("required", False)
    min_val = p.get("min_val")
    max_val = p.get("max_val")
    placeholder = p.get("placeholder", "")

    label = f"{'*' if required else ''} {desc}" if desc else name

    if options:
        return gr.Dropdown(label=label, choices=options, value=default, interactive=True)
    if ptype in ("column",):
        return gr.Textbox(label=label, value=default or "", placeholder=placeholder or "column name")
    if ptype in ("columns",):
        return gr.Textbox(label=label, value=default or "", placeholder=placeholder or "col1,col2,...")
    if ptype == "bool":
        return gr.Checkbox(label=label, value=bool(default) if default is not None else False)
    if ptype == "int":
        if min_val is not None and max_val is not None:
            return gr.Slider(label=label, minimum=min_val, maximum=max_val, value=default or int(min_val), step=p.get("step", 1))
        return gr.Number(label=label, value=default, precision=0)
    if ptype == "float":
        if min_val is not None and max_val is not None:
            return gr.Slider(label=label, minimum=min_val, maximum=max_val, value=default or min_val, step=p.get("step", 0.01))
        return gr.Number(label=label, value=default)
    if ptype == "list":
        return gr.Textbox(label=label, value=json.dumps(default) if default else "", placeholder=placeholder or "[item1, item2]")
    if ptype == "dict":
        return gr.Code(label=label, value=json.dumps(default, indent=2) if default else "{}", language="json")
    if ptype == "file":
        return gr.File(label=label)
    return gr.Textbox(label=label, value=str(default) if default is not None else "", placeholder=placeholder)


def execute_dynamic_method(module: str, method_name: str, params_json: str, dataset_id: str, return_mode: str = "summary") -> dict:
    state = get_state()
    if not dataset_id:
        return {"success": False, "error": "No dataset loaded"}
    if not method_name:
        return {"success": False, "error": "No method selected"}

    try:
        extra_params = json.loads(params_json) if params_json.strip() else {}
    except json.JSONDecodeError as e:
        return {"success": False, "error": f"Invalid JSON parameters: {e}"}

    tool_name = f"execute_{module}"
    result = state.call_tool(tool_name, method_name=method_name, dataset_id=dataset_id, return_mode=return_mode, **extra_params)

    if result.get("success"):
        if module == "preprocessing":
            state.step_completed["preprocess"] = True
        elif module == "analysis":
            state.step_completed["analyze"] = True
        elif module == "modeling":
            state.step_completed["model"] = True
    return result
