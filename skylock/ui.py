"""
Project SKYLOCK: Web UI Launcher.
Starts the embedded HTTP server and opens the tactical EW cockpit in the default web browser.

Usage:
    python -m skylock.ui
    python -m skylock.ui --port 8080 --no-browser
"""

import argparse
import os
import sys
import time
import webbrowser

from .web.server import SkylockWebServer


def main():
    env_port = os.environ.get("PORT")
    default_port = int(env_port) if env_port else 8080
    default_host = "0.0.0.0" if env_port else "127.0.0.1"

    parser = argparse.ArgumentParser(
        description="Launch Project SKYLOCK Tactical Cockpit Web Console."
    )
    parser.add_argument(
        "--port",
        type=int,
        default=default_port,
        help="Port to serve Web UI on (default: 8080, auto-increments if occupied)",
    )
    parser.add_argument(
        "--host",
        type=str,
        default=default_host,
        help="Host IP address to bind server (default: 127.0.0.1, or 0.0.0.0 on Render)",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        default=bool(env_port),
        help="Do not open browser automatically upon launch",
    )
    args = parser.parse_args()

    print("==================================================================")
    print("      PROJECT SKYLOCK: COGNITIVE ELECTRONIC WARFARE CONSOLE       ")
    print("   Tactical ESM Receiver Scanning Strategy & Machine Learning UI  ")
    print("==================================================================")

    server = SkylockWebServer(port=args.port, host=args.host)
    actual_port = server.start()
    url = f"http://{args.host}:{actual_port}"

    if not args.no_browser:
        print(f"Opening tactical cockpit console in browser: {url}")
        try:
            webbrowser.open(url)
        except Exception as e:
            print(f"Note: Could not open browser automatically ({e}). Please visit {url}")

    print("\nPress Ctrl+C to terminate the tactical console.\n")
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\nShutting down SKYLOCK Web UI Server...")
        server.stop()
        print("Done.")


if __name__ == "__main__":
    main()
