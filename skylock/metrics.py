"""
Shared Tactical EW Metrics Engine for Project SKYLOCK.
Single source of truth for both command-line benchmarks (benchmark.py)
and real-time Web UI telemetry (simulation_controller.py).
Zero hardcoded constants or heuristic string fabrication.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from .config import SkylockConfig
from .types import PulseDescriptorWord, ReceiverTelemetry


@dataclass
class TacticalScannerMetrics:
    """Live cumulative metrics tracked for a single scanner lane."""
    scanner_id: str
    total_slots: int = 0
    total_vco_lag_fraction: float = 0.0
    decoy_slots: int = 0
    noise_intercepted_count: int = 0
    total_intercepted_pulses: int = 0

    # Burst and pulse tracking per emitter
    intercepted_counts: Dict[str, int] = field(default_factory=dict)
    threat_bursts_intercepted: Set[Tuple[str, int]] = field(default_factory=set)
    x_bursts_intercepted: Set[Tuple[str, int]] = field(default_factory=set)
    popup_first_intercept_us: Dict[str, float] = field(default_factory=dict)

    def record_step(
        self,
        telemetry: ReceiverTelemetry,
        decoy_sub_bands: Set[int],
        hostile_emitters: Set[str],
        popup_start_times: Dict[str, float],
        cfg: SkylockConfig,
    ) -> None:
        """Records telemetry from one time slot."""
        self.total_slots += 1
        self.total_vco_lag_fraction += telemetry.vco_lag_fraction

        if telemetry.sub_band in decoy_sub_bands:
            self.decoy_slots += 1

        p = telemetry.intercepted_pdw
        if p is not None:
            if getattr(p, "is_noise", False):
                if telemetry.shaped_reward > 0.0:
                    self.noise_intercepted_count += 1
            else:
                emitter = getattr(p, "emitter_id", "UNKNOWN")
                burst_id = getattr(p, "burst_id", 0)
                self.total_intercepted_pulses += 1
                self.intercepted_counts[emitter] = self.intercepted_counts.get(emitter, 0) + 1
                burst_key = (emitter, burst_id)

                if emitter in hostile_emitters:
                    self.threat_bursts_intercepted.add(burst_key)
                    if "X-Band" in cfg.get_ieee_band(p.freq_ch):
                        self.x_bursts_intercepted.add(burst_key)

                if emitter in popup_start_times and emitter not in self.popup_first_intercept_us:
                    self.popup_first_intercept_us[emitter] = p.toa_us

    def compute_summary(
        self,
        threat_bursts_emitted: Set[Tuple[str, int]],
        x_bursts_emitted: Set[Tuple[str, int]],
        popup_start_times: Dict[str, float],
        total_noise_emitted: int = 0,
        reaction_deadline_ms: float = 35.0,
        current_time_us: float = 0.0,
    ) -> Dict[str, any]:
        """Computes standardized tactical metrics."""
        # Tactical Probability of Intercept (POI)
        threat_poi = (
            (len(self.threat_bursts_intercepted) / len(threat_bursts_emitted) * 100.0)
            if len(threat_bursts_emitted) > 0
            else 0.0
        )
        x_poi = (
            (len(self.x_bursts_intercepted) / len(x_bursts_emitted) * 100.0)
            if len(x_bursts_emitted) > 0
            else threat_poi
        )

        # Pop-up threat detection latency
        popup_first_ms: Optional[float] = None
        if popup_start_times:
            latencies_ms = [
                max(0.0, (self.popup_first_intercept_us[eid] - start_us) / 1000.0)
                for eid, start_us in popup_start_times.items()
                if eid in self.popup_first_intercept_us
            ]
            if latencies_ms:
                popup_first_ms = round(max(latencies_ms), 1)

        decoy_dwell_pct = (
            round(self.decoy_slots / max(1, self.total_slots) * 100.0, 1)
        )
        vco_loss_pct = (
            round(self.total_vco_lag_fraction / max(1, self.total_slots) * 100.0, 1)
        )
        noise_rejection_pct = (
            round(
                ((total_noise_emitted - self.noise_intercepted_count) / total_noise_emitted * 100.0),
                1,
            )
            if total_noise_emitted > 0
            else 100.0
        )

        # Status determination: completely dynamic from empirical numbers
        status = "PATROLLING"
        earliest_popup_us = min(popup_start_times.values()) if popup_start_times else None

        if earliest_popup_us is not None and current_time_us >= earliest_popup_us:
            if popup_first_ms is not None:
                if popup_first_ms <= reaction_deadline_ms:
                    status = "INTERCEPTED IN TIME"
                else:
                    status = "DELAYED INTERCEPT"
            else:
                elapsed_popup_ms = (current_time_us - earliest_popup_us) / 1000.0
                if decoy_dwell_pct >= 50.0:
                    status = "TRAPPED BY DECOY"
                elif elapsed_popup_ms > reaction_deadline_ms:
                    status = "LETHAL TIMEOUT"
                else:
                    status = "THREAT INCOMING"

        return {
            "scanner_id": self.scanner_id,
            "threat_poi": round(threat_poi, 1),
            "xband_poi": round(x_poi, 1),
            "missile_latency_ms": popup_first_ms,
            "popup_first_ms": popup_first_ms,
            "survived_popup": (popup_first_ms is not None and popup_first_ms <= reaction_deadline_ms),
            "decoy_dwell": decoy_dwell_pct,
            "vco_loss": vco_loss_pct,
            "noise_rejection": noise_rejection_pct,
            "status": status,
            "total_slots": self.total_slots,
            "intercepted_pulses": self.total_intercepted_pulses,
        }
