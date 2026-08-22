# Page 3: Data Analysis - backed by MCPServer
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
        gr.Markdown("## Step 3: Data Analysis")
        current_status = gr.Markdown("No dataset loaded.")
        refresh_status_btn = gr.Button("Refresh Status", size="sm")

        with gr.Tab("Descriptive"):
            with gr.Row():
                desc_cols = gr.Textbox(label="Columns (comma-sep)")
                desc_mode = gr.Dropdown(label="Return Mode", choices=["summary","full","head","data"], value="summary")
            desc_btn = gr.Button("Compute", variant="primary")
            desc_result = gr.JSON(label="Result")

        with gr.Tab("Correlation"):
            with gr.Row():
                corr_cols = gr.Textbox(label="Columns")
                corr_method = gr.Dropdown(label="Method", choices=["pearson","spearman","kendall"], value="pearson")
                corr_threshold = gr.Slider(label="Threshold", minimum=0.0, maximum=1.0, value=0.7, step=0.05)
            corr_btn = gr.Button("Compute", variant="primary")
            corr_result = gr.JSON(label="Result")

        with gr.Tab("Distribution"):
            dist_cols = gr.Textbox(label="Columns")
            dist_btn = gr.Button("Analyze", variant="primary")
            dist_result = gr.JSON(label="Result")

        with gr.Tab("Hypothesis Test"):
            with gr.Row():
                test_type = gr.Dropdown(label="Test", choices=["ttest_ind","ttest_onesample","ttest_paired","chi2_test","anova","normality_test","mannwhitney","wilcoxon","kruskalwallis","levene_test"], value="ttest_ind")
                test_col1 = gr.Textbox(label="Column 1")
                test_col2 = gr.Textbox(label="Column 2 (optional)")
            test_params = gr.Code(label="Extra Params (JSON)", language="json", value="{}")
            test_btn = gr.Button("Run Test", variant="primary")
            test_result = gr.JSON(label="Result")

        with gr.Tab("Any Method (Dynamic)"):
            gr.Markdown("Select any registered analysis method. Parameters auto-generate from schema.")
            method_dd, refresh_methods_btn = build_method_selector("analysis")
            method_info = gr.Markdown("Select a method to see its parameters.")
            params_input = gr.Code(label="Parameters (JSON)", language="json", value="{}")
            return_mode = gr.Dropdown(label="Return Mode", choices=["summary","full","data","head"], value="summary")
            exec_btn = gr.Button("Execute", variant="primary")

        result_status = gr.Markdown("")

        def _refresh_status():
            if not state.current_dataset_id:
                return "No dataset loaded."
            prof = state.get_current_profile_summary()
            if prof:
                return f"Dataset: **{state.current_dataset_id}** | Shape: {prof.get('shape')} | Stage: {prof.get('stage','N/A')}"
            return f"Dataset: {state.current_dataset_id}"

        def _check():
            if not state.current_dataset_id:
                return None, "No dataset loaded."
            return state.current_dataset_id, ""

        def _parse_cols(s):
            return [c.strip() for c in s.split(",") if c.strip()] if s.strip() else None

        def _ok(result):
            if result.get("success"):
                state.step_completed["analyze"] = True
                return "Done.", result
            return f"Error: {result.get('error')}", None

        def _desc(cols_s, mode):
            did, err = _check()
            if err: return err, None
            return _ok(state.call_tool("analyze_summary", dataset_id=did, columns=_parse_cols(cols_s), return_mode=mode))

        def _corr(cols_s, method, threshold):
            did, err = _check()
            if err: return err, None
            return _ok(state.call_tool("analyze_correlation", dataset_id=did, columns=_parse_cols(cols_s), method=method, threshold=threshold))

        def _dist(cols_s):
            did, err = _check()
            if err: return err, None
            return _ok(state.call_tool("analyze_distribution", dataset_id=did, columns=_parse_cols(cols_s)))

        def _test(test_t, c1, c2, pj):
            did, err = _check()
            if err: return err, None
            try:
                extra = json.loads(pj) if pj.strip() else {}
            except: return "Invalid JSON.", None
            kw = {}
            if c1.strip(): kw["column"] = c1.strip(); kw["sample_col"] = c1.strip()
            if c2.strip(): kw["column2"] = c2.strip(); kw["group_col"] = c2.strip()
            kw.update(extra)
            return _ok(state.call_tool("hypothesis_test", dataset_id=did, test_type=test_t, **kw))

        def _on_method_select(method_name):
            if not method_name: return "Select a method."
            schema = state.get_method_schema(method_name, module="analysis")
            if not schema: return f"Method: {method_name}"
            desc = schema.get("description", "")
            params = schema.get("parameters", [])
            lines = [f"**{method_name}**: {desc}"]
            if params:
                lines.append("\n| Param | Type | Required | Default | Description |")
                lines.append("|---|---|---|---|---|")
                for p in params:
                    req = "Y" if p.get("required") else "N"
                    lines.append(f"| {p['name']} | {p['type']} | {req} | {p.get('default','-')} | {p.get('description','')} |")
            return "\n".join(lines)

        def _exec_dynamic(method_name, params_json, ret_mode):
            result = execute_dynamic_method("analysis", method_name, params_json, state.current_dataset_id, ret_mode)
            if result.get("success"):
                state.step_completed["analyze"] = True
                return "Done.", result
            return f"Error: {result.get('error')}", None

        refresh_status_btn.click(_refresh_status, outputs=[current_status])
        desc_btn.click(_desc, inputs=[desc_cols, desc_mode], outputs=[result_status, desc_result])
        corr_btn.click(_corr, inputs=[corr_cols, corr_method, corr_threshold], outputs=[result_status, corr_result])
        dist_btn.click(_dist, inputs=[dist_cols], outputs=[result_status, dist_result])
        test_btn.click(_test, inputs=[test_type, test_col1, test_col2, test_params], outputs=[result_status, test_result])
        method_dd.change(_on_method_select, inputs=[method_dd], outputs=[method_info])
        refresh_methods_btn.click(lambda: build_method_selector("analysis")[0], outputs=[method_dd])
        exec_btn.click(_exec_dynamic, inputs=[method_dd, params_input, return_mode], outputs=[result_status, desc_result])
