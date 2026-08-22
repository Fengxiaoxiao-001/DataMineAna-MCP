# Main Gradio Application
from __future__ import annotations
import sys
from pathlib import Path

_project_root = Path(__file__).resolve().parents[2]
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

import gradio as gr

from src.ui.state import get_state
from src.ui.pages import page_load, page_preprocess, page_analysis, page_model, page_plot, page_report


def create_app() -> gr.Blocks:
    """Create the main Gradio application."""
    with gr.Blocks(title="DataMineAna - Interactive Modeling Workbench") as app:
        gr.Markdown("# DataMineAna - Interactive Modeling Workbench\nStep-by-step data analysis, visualization, and modeling tool.")

        with gr.Tabs():
            with gr.Tab("1. Load Data"):
                page_load.build_page()
            with gr.Tab("2. Preprocess"):
                page_preprocess.build_page()
            with gr.Tab("3. Analyze"):
                page_analysis.build_page()
            with gr.Tab("4. Visualize"):
                page_plot.build_page()
            with gr.Tab("5. Model"):
                page_model.build_page()
            with gr.Tab("6. Report"):
                page_report.build_page()

        gr.Markdown("---\n*DataMineAna MCP Toolkit - UI Module*")

    return app


def main():
    """Launch the UI."""
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--no-open", action="store_true")
    args = parser.parse_args()

    app = create_app()
    print(f"Starting DataMineAna UI on http://{args.host}:{args.port}")
    print("Press Ctrl+C to stop.")
    try:
        app.launch(
            server_name=args.host,
            server_port=args.port,
            share=False,
            show_error=True,
            inbrowser=not args.no_open,
            prevent_thread_lock=False,
            theme=gr.themes.Soft(),
        )
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        print("DataMineAna UI stopped.")


if __name__ == "__main__":
    main()
