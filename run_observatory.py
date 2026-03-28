#!/usr/bin/env python3
"""
╔══════════════════════════════════════════════════════════╗
║              🔭  Neural Observatory                      ║
║         Transformer Interpretability Platform            ║
╚══════════════════════════════════════════════════════════╝

USAGE:
    python run_observatory.py

No arguments needed. A browser window will open automatically.
Use the GUI to select your model files and run analysis.

Press Ctrl+C to stop the server.
"""
from __future__ import annotations

import os
import socket
import sys
import threading
import time
import webbrowser
from pathlib import Path

# ── Ensure we can find sibling modules ────────────────────────────────────────
THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

BANNER = """
\033[38;5;39m╔══════════════════════════════════════════════════════════╗
║                                                          ║
║              🔭  Neural Observatory                      ║
║         Transformer Interpretability Platform            ║
║                                                          ║
╚══════════════════════════════════════════════════════════╝\033[0m
"""

# ── Dependency check ──────────────────────────────────────────────────────────

REQUIRED = {
    "flask":         "flask",
    "flask_socketio":"flask-socketio",
    "torch":         "torch",
}

def check_deps() -> list[str]:
    missing = []
    for mod, pkg in REQUIRED.items():
        try:
            __import__(mod)
        except ImportError:
            missing.append(pkg)
    return missing


def find_free_port(preferred: int = 5055) -> int:
    """Return the preferred port if free, else the next available one."""
    for port in range(preferred, preferred + 200):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    return preferred


def _wait_for_server(host: str, port: int, timeout: float = 30.0) -> bool:
    """Block until the Flask server is accepting connections."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.3)
            try:
                s.connect((host, port))
                return True
            except (ConnectionRefusedError, OSError):
                time.sleep(0.1)
    return False


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    print(BANNER)

    # --- dependency check ---------------------------------------------------
    missing = check_deps()
    if missing:
        print("\033[91m[ERROR] Missing required packages:\033[0m")
        for pkg in missing:
            print(f"  • {pkg}")
        print(f"\nInstall with:\n  pip install {' '.join(missing)}\n")
        sys.exit(1)

    # --- find port ----------------------------------------------------------
    port = find_free_port(5055)
    host = "127.0.0.1"
    url  = f"http://{host}:{port}"

    print(f"\033[38;5;39m  ▸ Starting server on  {url}\033[0m")
    print(f"\033[38;5;39m  ▸ Opening browser automatically…\033[0m")
    print(f"\033[90m  Press Ctrl+C to stop.\033[0m\n")

    # --- import server (deferred so dependency check happens first) ----------
    from observatory_server import create_app_standalone  # type: ignore

    app, socketio = create_app_standalone(port=port)

    # --- open browser once server is ready ----------------------------------
    def _open_browser():
        if _wait_for_server(host, port, timeout=30):
            webbrowser.open(url)
        else:
            print(f"\033[93m[WARN] Server did not start in time. Visit {url} manually.\033[0m")

    threading.Thread(target=_open_browser, daemon=True).start()

    # --- run (blocking) -----------------------------------------------------
    try:
        socketio.run(
            app,
            host=host,
            port=port,
            debug=False,
            allow_unsafe_werkzeug=True,
            log_output=False,
        )
    except KeyboardInterrupt:
        print("\n\033[90m[observatory] stopped.\033[0m\n")


if __name__ == "__main__":
    main()
