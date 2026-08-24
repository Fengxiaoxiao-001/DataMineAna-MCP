#!/usr/bin/env python
"""DataMineAna UI - Interactive Modeling Workbench.

Usage:
    python run_ui.py              # Launch on default port 7860
    python run_ui.py --port 8080  # Launch on custom port
    python run_ui.py --no-open    # Launch without opening browser
"""
import argparse
import socket
import sys
from pathlib import Path

# Ensure project root is on path
_project_root = Path(__file__).resolve().parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))


def _port_available(host: str, port: int) -> bool:
    """Check whether *host:port* is free to bind."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(1)
        return sock.connect_ex((host, port)) != 0


def main():
    parser = argparse.ArgumentParser(description="DataMineAna UI")
    parser.add_argument("--host", default="127.0.0.1", help="Server host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=7860, help="Server port (default: 7860)")
    parser.add_argument("--no-open", action="store_true", help="Do not open browser automatically")
    args = parser.parse_args()

    from src.ui.app import create_app
    import gradio as gr

    # Pre-check: is the port available?
    if not _port_available(args.host, args.port):
        print(f"ERROR: Port {args.port} is already in use on {args.host}.")
        print(f"  - Stop the other process, or")
        print(f"  - Use a different port:  python run_ui.py --port {args.port + 1}")
        sys.exit(1)

    app = create_app()
    print(f"Starting DataMineAna UI on http://{args.host}:{args.port}")
    print("Press Ctrl+C to stop the server.")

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
    except OSError as exc:
        print(f"\nERROR: Could not start server - {exc}")
        print(f"  Try a different port:  python run_ui.py --port {args.port + 1}")
    finally:
        try:
            app.close()
        except Exception:
            pass
        print("DataMineAna UI stopped. Goodbye!")


if __name__ == "__main__":
    main()
