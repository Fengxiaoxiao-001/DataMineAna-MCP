#!/usr/bin/env python
"""DataMineAna UI - Interactive Modeling Workbench.

Usage:
    python run_ui.py              # Launch on default port 7860
    python run_ui.py --port 8080  # Launch on custom port
    python run_ui.py --no-open    # Launch without opening browser
"""
import argparse
import sys
from pathlib import Path

# Ensure project root is on path
_project_root = Path(__file__).resolve().parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))


def main():
    parser = argparse.ArgumentParser(description="DataMineAna UI")
    parser.add_argument("--host", default="127.0.0.1", help="Server host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=7860, help="Server port (default: 7860)")
    parser.add_argument("--no-open", action="store_true", help="Do not open browser automatically")
    args = parser.parse_args()

    from src.ui.app import create_app
    import gradio as gr

    print(f"Starting DataMineAna UI on http://{args.host}:{args.port}")
    print("Press Ctrl+C to stop the server.")

    app = create_app()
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
        print("DataMineAna UI stopped. Goodbye!")


if __name__ == "__main__":
    main()
