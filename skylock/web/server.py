"""
Lightweight, Zero-Dependency Embedded HTTP Server for Project SKYLOCK Web UI.
Uses Python's built-in http.server and socketserver to serve both static assets
and high-frequency REST telemetry endpoints. Runs anywhere without pip installs.
"""

import http.server
import json
import mimetypes
import os
import socketserver
import threading
import time
from typing import Optional
from urllib.parse import parse_qs, urlparse

from .simulation_controller import SimulationController


class SkylockRequestHandler(http.server.SimpleHTTPRequestHandler):
    """Handles HTTP requests for static dashboard assets and dynamic REST endpoints."""

    controller: Optional[SimulationController] = None
    static_dir: str = ""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=self.static_dir, **kwargs)

    def end_headers(self):
        # Enable CORS and disable caching for live telemetry
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
        super().end_headers()

    def do_OPTIONS(self):
        self.send_response(200)
        self.end_headers()

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/api/state":
            self._send_json(self.controller.get_state_snapshot())
            return
        elif path == "/api/export":
            snapshot = self.controller.get_state_snapshot()
            data = json.dumps(snapshot, indent=2).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Disposition", "attachment; filename=skylock_mission_report.json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        # Default root serves index.html
        if path == "/" or path == "":
            self.path = "/index.html"

        super().do_GET()

    def do_POST(self):
        parsed = urlparse(self.path)
        path = parsed.path

        # Read JSON body if present
        content_length = int(self.headers.get("Content-Length", 0))
        body = {}
        if content_length > 0:
            raw_body = self.rfile.read(content_length)
            try:
                body = json.loads(raw_body.decode("utf-8"))
            except Exception:
                body = {}

        if path == "/api/step":
            slots = int(body.get("slots", 4))
            snapshot = self.controller.step(slots)
            self._send_json(snapshot)
            return

        elif path == "/api/run":
            speed = float(body.get("speed", 1.0))
            self.controller.simulation_speed = speed
            self.controller.is_running = True
            self._send_json({"status": "running", "speed": speed})
            return

        elif path == "/api/pause":
            self.controller.is_running = False
            self._send_json({"status": "paused"})
            return

        elif path == "/api/reset":
            self.controller.reset()
            self._send_json(self.controller.get_state_snapshot())
            return

        elif path == "/api/set_mode":
            mode_key = str(body.get("mode", "skylock_ducb"))
            self.controller.set_mode(mode_key)
            self._send_json(self.controller.get_state_snapshot())
            return

        elif path == "/api/set_bandit":
            bandit_key = str(body.get("bandit", "d_ucb"))
            self.controller.set_bandit(bandit_key)
            self._send_json(self.controller.get_state_snapshot())
            return

        elif path == "/api/toggle_jammer":
            enabled = body.get("enabled", None)
            new_state = self.controller.toggle_jammer(enabled)
            self._send_json({"jammer_enabled": new_state})
            return

        elif path == "/api/trigger_missile":
            self.controller.trigger_missile_popup()
            self._send_json({"status": "missile_triggered", "time_us": self.controller.current_time_us})
            return

        elif path == "/api/set_deadline":
            deadline = float(body.get("deadline_ms", 35.0))
            self.controller.reaction_deadline_ms = deadline
            self._send_json({"reaction_deadline_ms": deadline})
            return

        elif path == "/api/add_threat":
            name = str(body.get("name", "Custom-Threat"))
            freq_mhz = float(body.get("freq_mhz", 9500.0))
            aoa_deg = float(body.get("aoa_deg", 45.0))
            pri_us = float(body.get("pri_us", 800.0))
            is_decoy = bool(body.get("is_decoy", False))
            res = self.controller.add_custom_threat(name, freq_mhz, aoa_deg, pri_us, is_decoy)
            self._send_json(res)
            return

        elif path == "/api/multi_run":
            num_seeds = int(body.get("num_seeds", 15))
            res = self.controller.run_multi_seed_test(num_seeds)
            self._send_json(res)
            return

        self.send_error(404, "Endpoint Not Found")

    def _send_json(self, data: dict):
        body = json.dumps(data).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        # Silence routine GET/POST console logs to keep terminal clean
        return


class ThreadedHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


class SkylockWebServer:
    """Manages the lifecycle of the embedded Web UI server and background simulator runner."""

    def __init__(self, port: int = 8080, host: str = "127.0.0.1"):
        env_port = os.environ.get("PORT")
        if env_port:
            port = int(env_port)
            host = "0.0.0.0"

        self.port = port
        self.host = host
        self.controller = SimulationController()

        # Locate static directory
        base_dir = os.path.dirname(os.path.abspath(__file__))
        self.static_dir = os.path.join(base_dir, "static")
        os.makedirs(self.static_dir, exist_ok=True)

        SkylockRequestHandler.controller = self.controller
        SkylockRequestHandler.static_dir = self.static_dir

        self.httpd: Optional[ThreadedHTTPServer] = None
        self.server_thread: Optional[threading.Thread] = None
        self.runner_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

    def start(self):
        # Find available port starting from self.port
        start_port = self.port
        for p in range(start_port, start_port + 100):
            try:
                self.httpd = ThreadedHTTPServer((self.host, p), SkylockRequestHandler)
                self.port = p
                break
            except OSError:
                continue

        if self.httpd is None:
            raise OSError(f"Could not bind HTTP server on {self.host} ports {start_port}-{start_port + 100}")

        self.server_thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.server_thread.start()

        # Start background simulator loop
        self.runner_thread = threading.Thread(target=self._run_simulation_loop, daemon=True)
        self.runner_thread.start()

        print(f"\n[SKYLOCK] Web UI Console active at http://{self.host}:{self.port}")
        return self.port

    def _run_simulation_loop(self):
        """Continuously steps simulation when running."""
        last_time = time.perf_counter()
        accumulated_slots = 0.0
        while not self._stop_event.is_set():
            now = time.perf_counter()
            dt = now - last_time
            last_time = now

            if self.controller.is_running:
                # Target slot rate based on simulation speed:
                # Baseline 3.0 slots per tick at 1.0x (coprime to 40-slot frame to prevent phase aliasing)
                speed = max(0.05, float(self.controller.simulation_speed))
                accumulated_slots += 3.0 * speed
                if accumulated_slots >= 1.0:
                    slots_to_step = int(accumulated_slots)
                    accumulated_slots -= slots_to_step
                    self.controller.step(slots_to_step)

            time.sleep(0.016)  # ~60 FPS update tick

    def stop(self):
        self._stop_event.set()
        if self.httpd:
            self.httpd.shutdown()
            self.httpd.server_close()
