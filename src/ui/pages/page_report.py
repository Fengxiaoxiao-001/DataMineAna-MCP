# Page 5: Pipeline Report
from __future__ import annotations
import json
from typing import Any, Dict

import gradio as gr
import pandas as pd

from ..state import get_state


def build_page() -> gr.Blocks:
    """Build the pipeline report page."""
    state = get_state()

    with gr.Column() as page:
        gr.Markdown("## Step 5: Pipeline Report")
        gr.Markdown("View the complete workflow report with all steps executed.")

        with gr.Row():
            gen_btn = gr.Button("Generate Report", variant="primary")
            export_btn = gr.Button("Export Report (JSON)", variant="secondary")
            clear_btn = gr.Button("Clear All Cache", variant="stop")

        report_status = gr.Markdown("")
        pipeline_json = gr.JSON(label="Pipeline Report")
        call_records = gr.JSON(label="Call Records")
        datasets_json = gr.JSON(label="Active Datasets")
        cache_json = gr.JSON(label="Cache Statistics")

        export_path = gr.Textbox(label="Export Path", visible=False)

        def _generate_report():
            try:
                report = state.tracker.get_pipeline_report()
                records = state.tracker.get_records(limit=100)
                datasets = state.pm.list_summaries()
                cache_stats = state.cache.stats()

                total = report.get("total_calls", 0)
                success = report.get("success_count", 0)
                elapsed = report.get("total_elapsed", 0)

                status = (
                    f"**Pipeline Summary**: {total} calls | "
                    f"{success} successful | "
                    f"Total time: {elapsed:.2f}s | "
                    f"Datasets: {len(datasets)}"
                )
                return status, report, records, datasets, cache_stats
            except Exception as e:
                return f"Error: {e}", None, None, None, None

        def _export_report():
            try:
                report = state.tracker.get_pipeline_report()
                cache_path = state.cache.get_path("ui", "pipeline_report.json")
                with open(cache_path, "w", encoding="utf-8") as f:
                    json.dump(report, f, ensure_ascii=False, indent=2, default=str)
                return f"Report exported to: {cache_path}"
            except Exception as e:
                return f"Export error: {e}"

        def _clear_cache():
            try:
                removed = state.cache.clear_all()
                return f"Cleared {removed} cache files."
            except Exception as e:
                return f"Error: {e}"

        gen_btn.click(
            _generate_report,
            outputs=[report_status, pipeline_json, call_records, datasets_json, cache_json],
        )
        export_btn.click(_export_report, outputs=[report_status])
        clear_btn.click(_clear_cache, outputs=[report_status])

    return page
