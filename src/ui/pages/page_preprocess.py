# Page 2: Data Preprocessing - backed by MCPServer
from __future__ import annotations
import json
from typing import Any, Dict, List

import gradio as gr
import pandas as pd

from ..state import get_state
from .components import build_method_selector, execute_dynamic_method


def build_page():
    state = get_state()

    with gr.Column():
        gr.Markdown("## Step 2: Data Preprocessing")
        current_status = gr.Markdown("No dataset loaded.")
        refresh_status_btn = gr.Button("Refresh Status", size="sm")

        with gr.Tab("Quick Clean"):
            with gr.Row():
                missing_strategy = gr.Dropdown(label="Missing Strategy", choices=["mean","median","mode","drop","ffill","bfill","constant"], value="mean")
                outlier_method = gr.Dropdown(label="Outlier Method", choices=["iqr","zscore","none"], value="iqr")
                outlier_action = gr.Dropdown(label="Outlier Action", choices=["clip","remove"], value="clip")
            with gr.Row():
                drop_dup = gr.Checkbox(label="Drop Duplicates", value=True)
                encode_cat = gr.Checkbox(label="Encode Categorical", value=False)
            clean_btn = gr.Button("Apply Cleaning", variant="primary")

        with gr.Tab("Quick Transform"):
            with gr.Row():
                scale_method = gr.Dropdown(label="Scale", choices=["none","standard","minmax","robust","maxabs"], value="none")
                log_cols = gr.Textbox(label="Log Columns (comma-sep)")
            with gr.Row():
                one_hot_cols = gr.Textbox(label="One-Hot Columns (comma-sep)")
                binning_json = gr.Textbox(label="Binning JSON", placeholder='{"column":"age","bins":5}')
            transform_btn = gr.Button("Apply Transform", variant="primary")

        with gr.Tab("Any Method (Dynamic)"):
            gr.Markdown("Select any registered preprocessing method. Parameters auto-generate from schema.")
            method_dd, refresh_methods_btn = build_method_selector("preprocessing")
            method_info = gr.Markdown("Select a method to see its parameters.")
            params_input = gr.Code(label="Parameters (JSON)", language="json", value="{}")
            return_mode = gr.Dropdown(label="Return Mode", choices=["summary","full","data","head","tail","sample","path"], value="summary")
            exec_btn = gr.Button("Execute Method", variant="primary")

        with gr.Tab("Split Data"):
            with gr.Row():
                split_method = gr.Dropdown(label="Method", choices=["random","stratified","time","kfold"], value="random")
                test_size = gr.Slider(label="Test Size", minimum=0.1, maximum=0.5, value=0.2, step=0.05)
                target_col = gr.Textbox(label="Target Column")
            split_btn = gr.Button("Split Data", variant="primary")

        result_status = gr.Markdown("")
        result_preview = gr.Dataframe(label="Result Preview", interactive=False)
        result_profile = gr.JSON(label="Profile")
        history_output = gr.JSON(label="History")

        def _refresh_status():
            if not state.current_dataset_id:
                return "No dataset loaded. Load data in Step 1."
            prof = state.get_current_profile_summary()
            if prof:
                return f"Dataset: **{state.current_dataset_id}** | Shape: {prof.get('shape')} | Missing: {prof.get('missing_total',0)} | Memory: {prof.get('memory_readable','N/A')}"
            return f"Dataset: {state.current_dataset_id}"

        def _after_op(result):
            if not result.get("success"):
                return f"Error: {result.get('error','Unknown')}", None, None, None
            state.step_completed["preprocess"] = True
            did = result.get("dataset_id", state.current_dataset_id)
            df = state.get_current_df()
            preview = df.head(20) if df is not None else None
            prof = state.get_current_profile_summary()
            hist = state.pm.get(did).history if did else []
            return f"Success! {result.get('message','')}", preview, prof, hist

        def _apply_clean(strategy, outlier_m, outlier_a, drop_dups, encode_c):
            if not state.current_dataset_id:
                return "No dataset loaded.", None, None, None
            result = state.call_tool("clean_data", dataset_id=state.current_dataset_id, missing_strategy=strategy, outlier_method=outlier_m if outlier_m!="none" else None, outlier_action=outlier_a, drop_duplicates=drop_dups, encode_categorical=encode_c)
            return _after_op(result)

        def _apply_transform(scale, log_s, oh_s, bin_s):
            if not state.current_dataset_id:
                return "No dataset loaded.", None, None, None
            kwargs = {}
            if scale and scale != "none":
                kwargs["scale"] = scale
                kwargs["scale_method"] = scale
            if log_s.strip():
                kwargs["log_transform"] = True
                kwargs["log_columns"] = [c.strip() for c in log_s.split(",")]
            if oh_s.strip():
                kwargs["one_hot"] = True
                kwargs["one_hot_columns"] = [c.strip() for c in oh_s.split(",")]
            if bin_s.strip():
                try:
                    kwargs["binning"] = json.loads(bin_s)
                except:
                    return "Invalid binning JSON.", None, None, None
            result = state.call_tool("transform_data", dataset_id=state.current_dataset_id, **kwargs)
            return _after_op(result)

        def _on_method_select(method_name):
            if not method_name:
                return "Select a method to see its parameters."
            schema = state.get_method_schema(method_name, module="preprocessing")
            if not schema:
                return f"Method: {method_name}"
            desc = schema.get("description", "")
            params = schema.get("parameters", [])
            lines = [f"**{method_name}**: {desc}"]
            if params:
                lines.append("\n| Parameter | Type | Required | Default | Description |")
                lines.append("|---|---|---|---|---|")
                for p in params:
                    req = "Yes" if p.get("required") else "No"
                    default = p.get("default", "-")
                    lines.append(f"| {p['name']} | {p['type']} | {req} | {default} | {p.get('description','')} |")
            else:
                lines.append("\nNo parameters required.")
            return "\n".join(lines)

        def _exec_dynamic(method_name, params_json, ret_mode):
            result = execute_dynamic_method("preprocessing", method_name, params_json, state.current_dataset_id, ret_mode)
            return _after_op(result)

        def _apply_split(method, test_sz, target):
            if not state.current_dataset_id:
                return "No dataset loaded.", None, None, None
            kwargs = {"method": method, "test_size": test_sz}
            if target.strip():
                kwargs["target_column"] = target.strip()
            result = state.call_tool("split_data", dataset_id=state.current_dataset_id, **kwargs)
            if result.get("success"):
                state.step_completed["preprocess"] = True
                return f"Split: {json.dumps(result.get('splits',{}), default=str)}", None, result, None
            return f"Error: {result.get('error')}", None, None, None

        refresh_status_btn.click(_refresh_status, outputs=[current_status])
        clean_btn.click(_apply_clean, inputs=[missing_strategy, outlier_method, outlier_action, drop_dup, encode_cat], outputs=[result_status, result_preview, result_profile, history_output])
        transform_btn.click(_apply_transform, inputs=[scale_method, log_cols, one_hot_cols, binning_json], outputs=[result_status, result_preview, result_profile, history_output])
        method_dd.change(_on_method_select, inputs=[method_dd], outputs=[method_info])
        refresh_methods_btn.click(lambda: build_method_selector("preprocessing")[0], outputs=[method_dd])
        exec_btn.click(_exec_dynamic, inputs=[method_dd, params_input, return_mode], outputs=[result_status, result_preview, result_profile, history_output])
        split_btn.click(_apply_split, inputs=[split_method, test_size, target_col], outputs=[result_status, result_preview, result_profile, history_output])
