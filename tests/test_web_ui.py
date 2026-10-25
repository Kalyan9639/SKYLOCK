"""
Unit tests for Project SKYLOCK Web UI, SimulationController, and Embedded Server.
"""

import io
import json
import pytest

from skylock.config import SkylockConfig
from skylock.metrics import TacticalScannerMetrics
from skylock.web.server import SkylockRequestHandler, SkylockWebServer
from skylock.web.simulation_controller import SimulationController


def test_simulation_controller_lifecycle():
    config = SkylockConfig()
    ctrl = SimulationController(config)

    # 1. Initial snapshot check
    snap0 = ctrl.get_state_snapshot()
    assert snap0["clock"]["slot"] == 0
    assert snap0["active_scanner"]["mode_key"] == "skylock_ducb"
    assert len(snap0["xai_brain"]["bandit_scores"]) == 18

    # 2. Step forward
    snap1 = ctrl.step(num_slots=8)
    assert snap1["clock"]["slot"] == 8
    assert snap1["clock"]["time_us"] == 8 * config.SLOT_DURATION_US

    # 3. Mode switching
    ctrl.set_mode("round_robin")
    assert ctrl.active_mode_key == "round_robin"
    snap2 = ctrl.step(num_slots=4)
    assert snap2["active_scanner"]["mode_key"] == "round_robin"

    # 4. Trigger missile popup
    ctrl.trigger_missile_popup()
    assert ctrl.injected_missile_active is True

    # 5. Toggle jammer
    old_state = ctrl.jammer_enabled
    new_state = ctrl.toggle_jammer()
    assert new_state != old_state

    # 6. Step with SKYLOCK to verify active tracks in snapshot
    ctrl.set_mode("skylock_ducb")
    snap_live = ctrl.step(num_slots=100)
    assert snap_live["clock"]["slot"] > 0
    # Verify snapshot serializes cleanly with tracks
    assert isinstance(snap_live["xai_brain"]["active_tracks"], list)

    # 7. Add custom threat (Judge sandbox)
    add_res = ctrl.add_custom_threat("SAM-Site-Alpha", 10250.0, 180.0, 500.0)
    assert add_res["status"] == "added"
    assert any(e.emitter_id == "SAM-Site-Alpha" for e in ctrl.env.emitters)

    # 8. Verify floor_labels, threat_targets and recent_emissions in snapshot
    snap_after = ctrl.get_state_snapshot()
    assert "floor_labels" in snap_after["battlefield"]
    assert "recent_emissions" in snap_after["battlefield"]
    assert "threat_targets" in snap_after["battlefield"]
    assert len(snap_after["battlefield"]["floor_labels"]) == 18
    targets = snap_after["battlefield"]["threat_targets"]
    assert len(targets) >= 3
    for t in targets:
        assert "id" in t
        assert "aoa_deg" in t
        assert "priority_radius" in t
        assert "color" in t
        assert "is_active" in t

    # 9. Reset
    ctrl.reset()
    assert ctrl.current_slot == 0
    assert ctrl.lane_metrics["skylock"].total_intercepted_pulses == 0


def test_missile_trigger_and_jammer_toggle_reactivity():
    """Verify that trigger_missile_popup resets reaction timer and toggle_jammer resets entropy."""
    config = SkylockConfig()
    ctrl = SimulationController(config)

    # Step past default missile at 120 ms
    ctrl.step(num_slots=600)  # 150 ms
    snap = ctrl.get_state_snapshot()
    assert ctrl.lane_metrics["skylock"].popup_first_intercept_us.get("Ku-MISSILE-SEEKER") is not None

    # Now click "Launch Missile" live
    ctrl.trigger_missile_popup()
    # Verify stopwatch reset across all lanes
    for lane in ctrl.lane_metrics.values():
        assert "Ku-MISSILE-SEEKER" not in lane.popup_first_intercept_us

    # Toggle jammer OFF
    ctrl.toggle_jammer(enabled=False)
    assert ctrl.jammer_enabled is False
    sb = ctrl.c_band_sub_band
    # Verify SKYLOCK entropy history cleared
    skylock_sc = ctrl.lanes["skylock"]
    assert len(skylock_sc.engine.stage3_entropy._sub_band_histories[sb]) == 0
    # Verify Pure AI reward on decoy floor reset to 0
    pure_ai = ctrl.lanes["pure_ai"]
    assert pure_ai.sub_band_rewards[sb - 1] == 0.0


def test_ui_metrics_match_benchmark():
    """Verify that TacticalScannerMetrics computes identical metrics for UI and benchmark."""
    from skylock.benchmark import run_mission_benchmark
    from skylock.scanners import TraditionalRoundRobinScanner

    cfg = SkylockConfig()
    benchmark_res = run_mission_benchmark(
        TraditionalRoundRobinScanner(cfg), "Round-Robin", duration_ms=200.0, seed=105, config=cfg
    )

    # Now run via SimulationController with same seed
    ctrl = SimulationController(cfg)
    ctrl.env.reset(seed=105)
    ctrl.lanes["round_robin"].reset()
    ctrl.lane_metrics["round_robin"] = TacticalScannerMetrics(scanner_id="round_robin")

    total_slots = int(200.0 * 1000.0 // cfg.SLOT_DURATION_US)
    ctrl.step(num_slots=total_slots)

    snap = ctrl.get_state_snapshot()
    ui_rr = snap["duel_summary"]["round_robin"]

    assert ui_rr["threat_poi"] == benchmark_res.overall_intercept_rate
    assert ui_rr["xband_poi"] == benchmark_res.x_band_intercept_rate
    assert ui_rr["decoy_dwell"] == benchmark_res.decoy_dwell_fraction


class DummySocket:
    """Mock socket for testing SimpleHTTPRequestHandler in sandboxed memory."""

    def __init__(self, request_bytes: bytes):
        self.rfile = io.BytesIO(request_bytes)
        self.wfile = io.BytesIO()

    def makefile(self, mode: str, bufsize: int = -1):
        if "b" in mode:
            if "r" in mode:
                return self.rfile
            else:
                return self.wfile
        raise ValueError(f"Unsupported mode: {mode}")

    def sendall(self, data):
        self.wfile.write(data)


def test_handler_rest_endpoints():
    config = SkylockConfig()
    ctrl = SimulationController(config)
    SkylockRequestHandler.controller = ctrl

    # 1. Test GET /api/state
    req_data = b"GET /api/state HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n"
    sock = DummySocket(req_data)
    handler = SkylockRequestHandler(sock, ("127.0.0.1", 12345), None)  # type: ignore

    out = sock.wfile.getvalue().decode("utf-8")
    assert "200 OK" in out
    assert "application/json" in out
    assert "active_scanner" in out

    # 2. Test POST /api/step
    post_body = json.dumps({"slots": 6}).encode("utf-8")
    req_post = (
        b"POST /api/step HTTP/1.1\r\n"
        b"Host: 127.0.0.1\r\n"
        b"Content-Type: application/json\r\n"
        b"Content-Length: " + str(len(post_body)).encode("utf-8") + b"\r\n\r\n" + post_body
    )
    sock_post = DummySocket(req_post)
    handler_post = SkylockRequestHandler(sock_post, ("127.0.0.1", 12345), None)  # type: ignore

    out_post = sock_post.wfile.getvalue().decode("utf-8")
    assert "200 OK" in out_post
    assert '"slot": 6' in out_post

    # 3. Test POST /api/set_mode
    mode_body = json.dumps({"mode": "pure_ai"}).encode("utf-8")
    req_mode = (
        b"POST /api/set_mode HTTP/1.1\r\n"
        b"Host: 127.0.0.1\r\n"
        b"Content-Type: application/json\r\n"
        b"Content-Length: " + str(len(mode_body)).encode("utf-8") + b"\r\n\r\n" + mode_body
    )
    sock_mode = DummySocket(req_mode)
    handler_mode = SkylockRequestHandler(sock_mode, ("127.0.0.1", 12345), None)  # type: ignore

    out_mode = sock_mode.wfile.getvalue().decode("utf-8")
    assert "200 OK" in out_mode
    assert '"mode_key": "pure_ai"' in out_mode

    # 4. Test POST /api/set_deadline
    deadline_body = json.dumps({"deadline_ms": 42.0}).encode("utf-8")
    req_deadline = (
        b"POST /api/set_deadline HTTP/1.1\r\n"
        b"Host: 127.0.0.1\r\n"
        b"Content-Type: application/json\r\n"
        b"Content-Length: " + str(len(deadline_body)).encode("utf-8") + b"\r\n\r\n" + deadline_body
    )
    sock_dl = DummySocket(req_deadline)
    handler_dl = SkylockRequestHandler(sock_dl, ("127.0.0.1", 12345), None)  # type: ignore
    out_dl = sock_dl.wfile.getvalue().decode("utf-8")
    assert "200 OK" in out_dl
    assert '"reaction_deadline_ms": 42.0' in out_dl

    # 5. Test POST /api/add_threat
    threat_body = json.dumps({"name": "Test-Radar", "freq_mhz": 9100.0, "aoa_deg": 120.0}).encode("utf-8")
    req_threat = (
        b"POST /api/add_threat HTTP/1.1\r\n"
        b"Host: 127.0.0.1\r\n"
        b"Content-Type: application/json\r\n"
        b"Content-Length: " + str(len(threat_body)).encode("utf-8") + b"\r\n\r\n" + threat_body
    )
    sock_th = DummySocket(req_threat)
    handler_th = SkylockRequestHandler(sock_th, ("127.0.0.1", 12345), None)  # type: ignore
    out_th = sock_th.wfile.getvalue().decode("utf-8")
    assert "200 OK" in out_th
    assert '"status": "added"' in out_th

    # 6. Test POST /api/multi_run
    multi_body = json.dumps({"num_seeds": 2}).encode("utf-8")
    req_multi = (
        b"POST /api/multi_run HTTP/1.1\r\n"
        b"Host: 127.0.0.1\r\n"
        b"Content-Type: application/json\r\n"
        b"Content-Length: " + str(len(multi_body)).encode("utf-8") + b"\r\n\r\n" + multi_body
    )
    sock_mu = DummySocket(req_multi)
    handler_mu = SkylockRequestHandler(sock_mu, ("127.0.0.1", 12345), None)  # type: ignore
    out_mu = sock_mu.wfile.getvalue().decode("utf-8")
    assert "200 OK" in out_mu
    assert '"skylock"' in out_mu
    assert '"total_runs": 2' in out_mu

    # 7. Test GET / (serves index.html with guided steps and without broken IDs)
    import os
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    static_dir = os.path.join(base_dir, "skylock", "web", "static")
    SkylockRequestHandler.static_dir = static_dir

    req_index = b"GET /index.html HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n"
    sock_idx = DummySocket(req_index)
    handler_idx = SkylockRequestHandler(sock_idx, ("127.0.0.1", 12345), None)  # type: ignore
    out_idx = sock_idx.wfile.getvalue().decode("utf-8")
    assert "200 OK" in out_idx
    assert "step-1-btn" in out_idx
    assert "input-threat-aoa" in out_idx
    assert "hotel-grid" in out_idx
    assert "war-radar-canvas" in out_idx
    assert "radar-beam-mode-tag" in out_idx
    assert "radar-threat-tbody" in out_idx
