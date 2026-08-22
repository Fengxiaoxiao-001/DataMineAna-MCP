# Page 4: Model Building - backed by MCPServer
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
        gr.Markdown("## Step 4: Build Model")
        current_status = gr.Markdown("No dataset loaded.")
        refresh_status_btn = gr.Button("Refresh Status", size="sm")

        with gr.Tab("Regression"):
            with gr.Row():
                reg_model = gr.Dropdown(label="Model", choices=["linear_regression","ridge_regression","lasso_regression","elastic_net","bayesian_ridge","huber_regression","svr","decision_tree_regression","random_forest_regression","gradient_boosting_regression","xgboost_regression","lightgbm_regression","knn_regression","mlp_regression"], value="linear_regression")
                reg_target = gr.Textbox(label="Target Column")
                reg_features = gr.Textbox(label="Features (comma-sep)")
            with gr.Row():
                reg_test_size = gr.Slider(label="Test Size", minimum=0.1, maximum=0.5, value=0.2, step=0.05)
                reg_seed = gr.Number(label="Random State", value=42, precision=0)
            reg_params = gr.Code(label="Extra Params (JSON)", language="json", value="{}")
            reg_btn = gr.Button("Train", variant="primary")
            reg_result = gr.JSON(label="Result")

        with gr.Tab("Classification"):
            with gr.Row():
                clf_model = gr.Dropdown(label="Model", choices=["logistic_regression","lda_classifier","qda_classifier","svm_classifier","decision_tree_classifier","random_forest_classifier","gradient_boosting_classifier","xgboost_classifier","lightgbm_classifier","adaboost_classifier","bagging_classifier","knn_classifier","naive_bayes","mlp_classifier"], value="logistic_regression")
                clf_target = gr.Textbox(label="Target Column")
                clf_features = gr.Textbox(label="Features")
            with gr.Row():
                clf_test_size = gr.Slider(label="Test Size", minimum=0.1, maximum=0.5, value=0.2, step=0.05)
                clf_seed = gr.Number(label="Random State", value=42, precision=0)
            clf_params = gr.Code(label="Extra Params (JSON)", language="json", value="{}")
            clf_btn = gr.Button("Train", variant="primary")
            clf_result = gr.JSON(label="Result")

        with gr.Tab("Clustering"):
            with gr.Row():
                clu_model = gr.Dropdown(label="Model", choices=["kmeans","mini_batch_kmeans","dbscan","hierarchical","gaussian_mixture","spectral","birch","optics"], value="kmeans")
                clu_cols = gr.Textbox(label="Columns")
                clu_n = gr.Slider(label="N Clusters", minimum=2, maximum=20, value=3, step=1)
            clu_params = gr.Code(label="Extra Params (JSON)", language="json", value="{}")
            clu_btn = gr.Button("Run", variant="primary")
            clu_result = gr.JSON(label="Result")

        with gr.Tab("Evaluate / CV"):
            with gr.Row():
                ev_model = gr.Textbox(label="Model Type", value="linear_regression")
                ev_target = gr.Textbox(label="Target Column")
                ev_features = gr.Textbox(label="Features")
            with gr.Row():
                ev_cv = gr.Slider(label="CV Folds", minimum=2, maximum=20, value=5, step=1)
                ev_scoring = gr.Textbox(label="Scoring", value="r2")
            ev_btn = gr.Button("Cross-Validate", variant="primary")
            ev_result = gr.JSON(label="Result")

        with gr.Tab("Grid Search"):
            with gr.Row():
                gs_model = gr.Textbox(label="Model Type", value="random_forest_regression")
                gs_target = gr.Textbox(label="Target Column")
            gs_params = gr.Code(label="Param Grid (JSON)", language="json", value='{"n_estimators":[50,100],"max_depth":[3,5]}')
            with gr.Row():
                gs_cv = gr.Slider(label="CV Folds", minimum=2, maximum=10, value=5, step=1)
                gs_scoring = gr.Textbox(label="Scoring", value="r2")
            gs_btn = gr.Button("Grid Search", variant="primary")
            gs_result = gr.JSON(label="Result")

        with gr.Tab("Any Method (Dynamic)"):
            gr.Markdown("Select any registered modeling method.")
            method_dd, refresh_methods_btn = build_method_selector("modeling")
            method_info = gr.Markdown("Select a method to see its parameters.")
            params_input = gr.Code(label="Parameters (JSON)", language="json", value="{}")
            return_mode = gr.Dropdown(label="Return Mode", choices=["summary","full","data","head"], value="summary")
            exec_btn = gr.Button("Execute", variant="primary")

        result_status = gr.Markdown("")

        def _refresh_status():
            if not state.current_dataset_id: return "No dataset loaded."
            prof = state.get_current_profile_summary()
            if prof: return f"Dataset: **{state.current_dataset_id}** | Shape: {prof.get('shape')} | Cols: {len(prof.get('columns',[]))}"
            return f"Dataset: {state.current_dataset_id}"

        def _check():
            if not state.current_dataset_id: return None, "No dataset loaded."
            return state.current_dataset_id, ""

        def _pc(s): return [c.strip() for c in s.split(",") if c.strip()] if s.strip() else None
        def _pp(s):
            try: return json.loads(s) if s.strip() else {}
            except: return {}

        def _train(model, target, features, ts, seed, pj, typ):
            did, err = _check()
            if err: return err, None
            if not target.strip(): return "Target required.", None
            extra = _pp(pj)
            result = state.call_tool(typ, dataset_id=did, target_column=target.strip(), model_type=model, feature_columns=_pc(features), test_size=ts, random_state=int(seed), **extra)
            if result.get("success"):
                state.step_completed["model"] = True
                return "Trained!", result
            return f"Error: {result.get('error')}", None

        def _cluster(model, cols_s, n, pj):
            did, err = _check()
            if err: return err, None
            result = state.call_tool("clustering", dataset_id=did, model_type=model, columns=_pc(cols_s), n_clusters=int(n), **_pp(pj))
            if result.get("success"):
                state.step_completed["model"] = True
                return "Done!", result
            return f"Error: {result.get('error')}", None

        def _cv(model, target, features, cv, scoring):
            did, err = _check()
            if err: return err, None
            if not target.strip(): return "Target required.", None
            result = state.call_tool("evaluate_model", dataset_id=did, target_column=target.strip(), model_type=model, cv=int(cv), scoring=scoring, feature_columns=_pc(features))
            if result.get("success"):
                state.step_completed["model"] = True
                return "CV done!", result
            return f"Error: {result.get('error')}", None

        def _gs(model, target, pj, cv, scoring):
            did, err = _check()
            if err: return err, None
            if not target.strip(): return "Target required.", None
            result = state.call_tool("grid_search", dataset_id=did, target_column=target.strip(), model_type=model, param_grid=_pp(pj), cv=int(cv), scoring=scoring)
            if result.get("success"):
                state.step_completed["model"] = True
                return "Grid search done!", result
            return f"Error: {result.get('error')}", None

        def _on_method_select(method_name):
            if not method_name: return "Select a method."
            schema = state.get_method_schema(method_name, module="modeling")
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
            result = execute_dynamic_method("modeling", method_name, params_json, state.current_dataset_id, ret_mode)
            if result.get("success"):
                state.step_completed["model"] = True
                return "Done.", result
            return f"Error: {result.get('error')}", None

        refresh_status_btn.click(_refresh_status, outputs=[current_status])
        reg_btn.click(lambda m,t,f,ts,s,p: _train(m,t,f,ts,s,p,"regression"), inputs=[reg_model,reg_target,reg_features,reg_test_size,reg_seed,reg_params], outputs=[result_status,reg_result])
        clf_btn.click(lambda m,t,f,ts,s,p: _train(m,t,f,ts,s,p,"classification"), inputs=[clf_model,clf_target,clf_features,clf_test_size,clf_seed,clf_params], outputs=[result_status,clf_result])
        clu_btn.click(_cluster, inputs=[clu_model,clu_cols,clu_n,clu_params], outputs=[result_status,clu_result])
        ev_btn.click(_cv, inputs=[ev_model,ev_target,ev_features,ev_cv,ev_scoring], outputs=[result_status,ev_result])
        gs_btn.click(_gs, inputs=[gs_model,gs_target,gs_params,gs_cv,gs_scoring], outputs=[result_status,gs_result])
        method_dd.change(_on_method_select, inputs=[method_dd], outputs=[method_info])
        refresh_methods_btn.click(lambda: build_method_selector("modeling")[0], outputs=[method_dd])
        exec_btn.click(_exec_dynamic, inputs=[method_dd, params_input, return_mode], outputs=[result_status,reg_result])
