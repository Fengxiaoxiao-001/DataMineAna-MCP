# Page: Plot / Visualization - backed by MCPServer
"""Plotting page for interactive data visualization.

Tabs:
  - Distribution: histogram + KDE
  - Box Plot: outlier visualization
  - Correlation Heatmap
  - Scatter Plot: x vs y with optional color
  - Before/After: compare two datasets
  - Confusion Matrix / ROC (model evaluation plots)
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Tuple

import gradio as gr

from ..state import get_state


def build_page():
    state = get_state()

    with gr.Column():
        gr.Markdown("## Visualization")
        current_status = gr.Markdown("No dataset loaded.")
        refresh_status_btn = gr.Button("Refresh Status", size="sm")

        # -- Tab 1: Distribution --
        with gr.Tab("Distribution"):
            dist_cols = gr.Textbox(label="Columns (comma-sep, blank=auto)", placeholder="col1,col2,...")
            dist_bins = gr.Slider(label="Bins", minimum=5, maximum=100, value=30, step=5)
            dist_btn = gr.Button("Plot Distribution", variant="primary")
            dist_img = gr.Image(label="Distribution Plot", type="filepath")
            dist_result = gr.JSON(label="Metrics", visible=False)

        # -- Tab 2: Box Plot --
        with gr.Tab("Box Plot"):
            box_cols = gr.Textbox(label="Columns (comma-sep, blank=auto)", placeholder="col1,col2,...")
            box_btn = gr.Button("Plot Box", variant="primary")
            box_img = gr.Image(label="Box Plot", type="filepath")
            box_result = gr.JSON(label="Metrics", visible=False)

        # -- Tab 3: Correlation Heatmap --
        with gr.Tab("Correlation Heatmap"):
            corr_cols = gr.Textbox(label="Columns (comma-sep, blank=auto)")
            corr_method = gr.Dropdown(label="Method", choices=["pearson", "spearman", "kendall"], value="pearson")
            corr_btn = gr.Button("Plot Heatmap", variant="primary")
            corr_img = gr.Image(label="Correlation Heatmap", type="filepath")
            corr_result = gr.JSON(label="Metrics", visible=False)

        # -- Tab 4: Scatter Plot --
        with gr.Tab("Scatter Plot"):
            with gr.Row():
                scatter_x = gr.Textbox(label="X Column")
                scatter_y = gr.Textbox(label="Y Column")
                scatter_color = gr.Textbox(label="Color Column (optional)")
            scatter_btn = gr.Button("Plot Scatter", variant="primary")
            scatter_img = gr.Image(label="Scatter Plot", type="filepath")
            scatter_result = gr.JSON(label="Metrics", visible=False)

        # -- Tab 5: Before/After Comparison --
        with gr.Tab("Before / After"):
            gr.Markdown("Compare distribution of two datasets (e.g. raw vs cleaned).")
            with gr.Row():
                before_dd = gr.Dropdown(label="Before Dataset", choices=[], interactive=True)
                after_dd = gr.Dropdown(label="After Dataset", choices=[], interactive=True)
                refresh_datasets_btn = gr.Button("Refresh Datasets", size="sm")
            ba_cols = gr.Textbox(label="Columns (comma-sep, blank=auto)")
            ba_btn = gr.Button("Compare", variant="primary")
            ba_img = gr.Image(label="Before / After", type="filepath")
            ba_result = gr.JSON(label="Metrics", visible=False)

        # -- Tab 6: Model Evaluation --
        with gr.Tab("Model Evaluation"):
            gr.Markdown("Confusion matrix and ROC curve require model predictions.")
            with gr.Tab("Confusion Matrix"):
                cm_true_col = gr.Textbox(label="True Labels Column")
                cm_pred_col = gr.Textbox(label="Predicted Labels Column")
                cm_labels = gr.Textbox(label="Labels (comma-sep, optional)")
                cm_btn = gr.Button("Plot Confusion Matrix", variant="primary")
                cm_img = gr.Image(label="Confusion Matrix", type="filepath")
                cm_result = gr.JSON(label="Metrics", visible=False)
            with gr.Tab("ROC Curve"):
                roc_true_col = gr.Textbox(label="True Labels Column")
                roc_score_col = gr.Textbox(label="Predicted Scores Column")
                roc_btn = gr.Button("Plot ROC Curve", variant="primary")
                roc_img = gr.Image(label="ROC Curve", type="filepath")
                roc_result = gr.JSON(label="Metrics", visible=False)

        plot_status = gr.Markdown("")

        # -- Helpers --
        def _refresh_status():
            if not state.current_dataset_id:
                return "No dataset loaded."
            prof = state.get_current_profile_summary()
            if prof:
                return f"Dataset: **{state.current_dataset_id}** | Shape: {prof.get('shape')} | Stage: {prof.get('stage', 'N/A')}"
            return f"Dataset: {state.current_dataset_id}"

        def _parse_cols(s):
            return [c.strip() for c in s.split(",") if c.strip()] if s.strip() else None

        def _get_image(result):
            if result and result.get("success") and result.get("image_path"):
                return result["image_path"]
            return None

        def _get_metrics(result):
            if result and result.get("success"):
                return result.get("metrics", {})
            return None

        def _plot_dist(cols_s, bins):
            if not state.current_dataset_id:
                return "No dataset loaded.", None, None
            result = state.call_tool("plot_distribution", dataset_id=state.current_dataset_id,
                                     columns=_parse_cols(cols_s), bins=int(bins))
            if not result.get("success"):
                return f"Error: {result.get('error', result.get('message', 'unknown'))}", None, None
            return "Distribution plot generated.", _get_image(result), _get_metrics(result)

        def _plot_box(cols_s):
            if not state.current_dataset_id:
                return "No dataset loaded.", None, None
            result = state.call_tool("plot_box", dataset_id=state.current_dataset_id,
                                     columns=_parse_cols(cols_s))
            if not result.get("success"):
                return f"Error: {result.get('error', result.get('message', 'unknown'))}", None, None
            return "Box plot generated.", _get_image(result), _get_metrics(result)

        def _plot_corr(cols_s, method):
            if not state.current_dataset_id:
                return "No dataset loaded.", None, None
            result = state.call_tool("plot_correlation", dataset_id=state.current_dataset_id,
                                     columns=_parse_cols(cols_s), method=method)
            if not result.get("success"):
                return f"Error: {result.get('error', result.get('message', 'unknown'))}", None, None
            return "Heatmap generated.", _get_image(result), _get_metrics(result)

        def _plot_scatter(x, y, color):
            if not state.current_dataset_id:
                return "No dataset loaded.", None, None
            if not x.strip() or not y.strip():
                return "X and Y columns are required.", None, None
            result = state.call_tool("plot_scatter", dataset_id=state.current_dataset_id,
                                     x_col=x.strip(), y_col=y.strip(),
                                     color_col=color.strip() if color.strip() else None)
            if not result.get("success"):
                return f"Error: {result.get('error', result.get('message', 'unknown'))}", None, None
            return "Scatter plot generated.", _get_image(result), _get_metrics(result)

        def _refresh_datasets():
            state.refresh_datasets()
            ds_list = state.loaded_datasets
            names = [d.get("dataset_id", d.get("name", "")) for d in ds_list] if isinstance(ds_list, list) else []
            return gr.update(choices=names), gr.update(choices=names)

        def _plot_ba(before_id, after_id, cols_s):
            if not before_id or not after_id:
                return "Select both before and after datasets.", None, None
            result = state.call_tool("plot_before_after",
                                     dataset_id_before=before_id, dataset_id_after=after_id,
                                     columns=_parse_cols(cols_s))
            if not result.get("success"):
                return f"Error: {result.get('error', result.get('message', 'unknown'))}", None, None
            return "Before/After comparison generated.", _get_image(result), _get_metrics(result)

        def _plot_cm(true_col, pred_col, labels_s):
            if not state.current_dataset_id:
                return "No dataset loaded.", None, None
            if not true_col.strip() or not pred_col.strip():
                return "True and predicted columns are required.", None, None
            df = state.get_current_df()
            if df is None:
                return "Cannot read dataset.", None, None
            if true_col.strip() not in df.columns or pred_col.strip() not in df.columns:
                return f"Column not found in dataset.", None, None
            y_true = df[true_col.strip()].values
            y_pred = df[pred_col.strip()].values
            labels = [l.strip() for l in labels_s.split(",") if l.strip()] if labels_s.strip() else None
            # Need to import plotting interface directly for array-based methods
            from src.plotting import get_plotting_interface
            pi = get_plotting_interface()
            result = pi.plot_confusion_matrix(y_true, y_pred, labels=labels)
            if not result.get("success"):
                return f"Error: {result.get('message', 'unknown')}", None, None
            return "Confusion matrix generated.", _get_image(result), _get_metrics(result)

        def _plot_roc(true_col, score_col):
            if not state.current_dataset_id:
                return "No dataset loaded.", None, None
            if not true_col.strip() or not score_col.strip():
                return "True labels and score columns are required.", None, None
            df = state.get_current_df()
            if df is None:
                return "Cannot read dataset.", None, None
            if true_col.strip() not in df.columns or score_col.strip() not in df.columns:
                return "Column not found in dataset.", None, None
            y_true = df[true_col.strip()].values
            y_score = df[score_col.strip()].values
            from src.plotting import get_plotting_interface
            pi = get_plotting_interface()
            result = pi.plot_roc(y_true, y_score)
            if not result.get("success"):
                return f"Error: {result.get('message', 'unknown')}", None, None
            return "ROC curve generated.", _get_image(result), _get_metrics(result)

        # -- Wire events --
        refresh_status_btn.click(_refresh_status, outputs=[current_status])
        dist_btn.click(_plot_dist, inputs=[dist_cols, dist_bins], outputs=[plot_status, dist_img, dist_result])
        box_btn.click(_plot_box, inputs=[box_cols], outputs=[plot_status, box_img, box_result])
        corr_btn.click(_plot_corr, inputs=[corr_cols, corr_method], outputs=[plot_status, corr_img, corr_result])
        scatter_btn.click(_plot_scatter, inputs=[scatter_x, scatter_y, scatter_color], outputs=[plot_status, scatter_img, scatter_result])
        refresh_datasets_btn.click(_refresh_datasets, outputs=[before_dd, after_dd])
        ba_btn.click(_plot_ba, inputs=[before_dd, after_dd, ba_cols], outputs=[plot_status, ba_img, ba_result])
        cm_btn.click(_plot_cm, inputs=[cm_true_col, cm_pred_col, cm_labels], outputs=[plot_status, cm_img, cm_result])
        roc_btn.click(_plot_roc, inputs=[roc_true_col, roc_score_col], outputs=[plot_status, roc_img, roc_result])
