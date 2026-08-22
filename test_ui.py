# UI Module Test
from __future__ import annotations
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def test_ui_imports():
    """Test that all UI modules can be imported."""
    from src.ui.state import get_state, SessionState
    from src.ui.pages import page_load, page_preprocess, page_analysis, page_model, page_report
    from src.ui.app import create_app
    print("[PASS] All UI imports OK")
    return True


def test_session_state():
    """Test session state singleton."""
    from src.ui.state import get_state, SessionState
    SessionState.reset_singleton()
    s = get_state()
    assert s.current_dataset_id is None
    assert s.step_completed["load"] is False
    assert s.preprocessing is not None
    assert s.analysis is not None
    assert s.modeling is not None
    print("[PASS] SessionState OK")
    SessionState.reset_singleton()
    return True


def test_app_creation():
    """Test that Gradio app can be created."""
    from src.ui.state import SessionState
    SessionState.reset_singleton()
    from src.ui.app import create_app
    app = create_app()
    assert app is not None
    print("[PASS] App creation OK")
    SessionState.reset_singleton()
    return True


def test_server_launch_exit():
    """Test server can launch on a test port and exit cleanly."""
    from src.ui.state import SessionState
    SessionState.reset_singleton()
    from src.ui.app import create_app
    import time

    app = create_app()
    app.launch(
        server_name="127.0.0.1",
        server_port=7861,
        share=False,
        show_error=True,
        inbrowser=False,
        prevent_thread_lock=True,
    )
    time.sleep(1)
    app.close()
    print("[PASS] Server launch/exit OK")
    SessionState.reset_singleton()
    return True


if __name__ == "__main__":
    print("=" * 60)
    print("DataMineAna UI Test")
    print("=" * 60)
    tests = [
        ("UI Imports", test_ui_imports),
        ("Session State", test_session_state),
        ("App Creation", test_app_creation),
        ("Server Launch/Exit", test_server_launch_exit),
    ]
    passed = 0
    failed = 0
    for name, test_fn in tests:
        try:
            if test_fn():
                passed += 1
            else:
                failed += 1
                print(f"[FAIL] {name}")
        except Exception as e:
            failed += 1
            print(f"[FAIL] {name}: {e}")

    print("=" * 60)
    print(f"Results: {passed}/{passed+failed} passed, {failed} failed")
    print("=" * 60)
