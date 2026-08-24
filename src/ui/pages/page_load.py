# Page 1: Data Loading
from __future__ import annotations
import json
import shutil
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import gradio as gr
import pandas as pd

from ..state import get_state


def build_page() -> gr.Blocks:
    """Build the data loading page."""
    state = get_state()

    with gr.Column() as page:
        gr.Markdown("## Step 1: Load Data")

        with gr.Row():
            file_input = gr.File(
                label="Upload Data File",
                file_types=[".csv", ".tsv", ".xlsx", ".xls", ".json", ".parquet"],
                type="filepath",
            )
            with gr.Column():
                encoding_input = gr.Textbox(
                    label="Encoding (optional)",
                    placeholder="utf-8",
                    value="",
                )
                sheet_input = gr.Textbox(
                    label="Sheet name/index (Excel only)",
                    placeholder="0",
                    value="0",
                )

        load_btn = gr.Button("Load Data", variant="primary")
        status_text = gr.Markdown("")
        data_preview = gr.Dataframe(label="Data Preview", interactive=False)
        profile_output = gr.JSON(label="Data Profile")

        # Dataset selector for previously loaded datasets
        with gr.Row():
            dataset_dropdown = gr.Dropdown(
                label="Previously Loaded Datasets",
                choices=[],
                interactive=True,
            )
            refresh_btn = gr.Button("Refresh List")
            select_btn = gr.Button("Select Dataset")
            delete_btn = gr.Button("Delete Dataset", variant="stop")

        def _load_file(file_path, encoding, sheet_name):
            if file_path is None:
                return "Please upload a file first.", None, None, gr.update()
            try:
                # Copy file to cache/ui
                cache_path = state.cache.get_path("ui", Path(file_path).name)
                shutil.copy2(file_path, cache_path)

                enc = encoding.strip() if encoding.strip() else None
                try:
                    sheet = int(sheet_name)
                except ValueError:
                    sheet = sheet_name

                kwargs = {"path": str(cache_path), "encoding": enc}
                if str(cache_path).endswith((".xlsx", ".xls")):
                    kwargs["sheet_name"] = sheet

                # Use MCP call_tool for consistency
                result = state.call_tool("load_data", **kwargs)
                if not result.get("success"):
                    return f"Error: {result.get('error', 'Unknown')}", None, None, gr.update()

                dataset_id = result["dataset_id"]
                state.current_dataset_id = dataset_id
                state.step_completed["load"] = True
                state.refresh_datasets()

                profile = state.pm.get(dataset_id)
                df = state.get_current_df()

                preview = df.head(20) if df is not None else None
                status = f"Loaded successfully! Dataset ID: {dataset_id}"
                prof = profile.summary()

                return (
                    status,
                    preview,
                    prof,
                    gr.update(choices=state.loaded_datasets, value=dataset_id),
                )
            except Exception as e:
                return f"Error: {e}", None, None, gr.update()

        def _refresh_list():
            state.refresh_datasets()
            return gr.update(choices=state.loaded_datasets)

        def _select_dataset(choice):
            if not choice:
                return "No dataset selected.", None, None
            try:
                # Extract dataset_id from brief string like "[ds_xxx_yyy] name: ..."
                did = choice.split("]")[0].lstrip("[")
                state.current_dataset_id = did
                profile = state.pm.get(did)
                df = state.get_current_df()
                preview = df.head(20) if df is not None else None
                return f"Selected: {did}", preview, profile.summary()
            except Exception as e:
                return f"Error: {e}", None, None

        def _delete_dataset(choice):
            if not choice:
                return "No dataset selected.", gr.update()
            try:
                did = choice.split("]")[0].lstrip("[")
                result = state.call_tool("delete_dataset", dataset_id=did)
                if result.get("success"):
                    if state.current_dataset_id == did:
                        state.current_dataset_id = None
                        state.step_completed["load"] = False
                    state.refresh_datasets()
                    return f"Deleted: {did}", gr.update(choices=state.loaded_datasets)
                return f"Error: {result.get('error')}", gr.update()
            except Exception as e:
                return f"Error: {e}", gr.update()

        load_btn.click(
            _load_file,
            inputs=[file_input, encoding_input, sheet_input],
            outputs=[status_text, data_preview, profile_output, dataset_dropdown],
        )
        refresh_btn.click(_refresh_list, outputs=[dataset_dropdown])
        select_btn.click(
            _select_dataset,
            inputs=[dataset_dropdown],
            outputs=[status_text, data_preview, profile_output],
        )
        delete_btn.click(
            _delete_dataset,
            inputs=[dataset_dropdown],
            outputs=[status_text, dataset_dropdown],
        )

    return page
