"""
Noise, Clutter, and False-Alarm Filtering for Electronic Support Measures.
Implements CFAR thresholding, pulse width bounds gating, and M-of-N spatial-temporal
coherence validation to prevent noise pulses from hijacking the Bandit while preserving
all genuine radar pulse trains.
"""

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, List, Optional, Tuple

import numpy as np

from .config import SkylockConfig
from .types import PulseDescriptorWord


@dataclass
class TentativeCluster:
    """Provisional spatial-temporal pulse cluster awaiting M-of-N confirmation."""
    cluster_id: int
    mean_aoa_deg: float
    pulses: List[PulseDescriptorWord] = field(default_factory=list)
    first_toa_us: float = 0.0
    last_toa_us: float = 0.0


class NoiseAndFalseAlarmFilter:
    """
    Robust front-end filter for Radar Warning Receivers.
    
    Filters out thermal receiver noise, EMI transients, and non-coherent clutter
    WITHOUT discarding legitimate weak or agile radar pulses.
    """

    def __init__(self, config: Optional[SkylockConfig] = None):
        self.config = config or SkylockConfig()
        self._next_cluster_id = 1
        self._tentative_clusters: List[TentativeCluster] = []
        self._confirmed_cluster_ids: set = set()
        self._filtered_noise_count = 0
        self._passed_pulse_count = 0

    @property
    def filtered_noise_count(self) -> int:
        return self._filtered_noise_count

    @property
    def passed_pulse_count(self) -> int:
        return self._passed_pulse_count

    def process_pulse(self, pdw: PulseDescriptorWord) -> Tuple[bool, Optional[List[PulseDescriptorWord]]]:
        """
        Evaluates an intercepted Pulse Descriptor Word.

        Returns:
            (is_valid, confirmed_pulses)
            - is_valid: True if pulse passes physical CFAR & PW sanity gates.
            - confirmed_pulses: If this pulse causes a tentative cluster to cross the
              M-of-N confirmation threshold (M >= 3), all buffered pulses for that cluster
              are returned at once so downstream stages never lose historical pulses!
              If already confirmed, returns [pdw]. If still tentative, returns None.
        """
        # Step 1: Pre-detection gating (CFAR SNR and Pulse Width bounds)
        if pdw.snr_db < self.config.MIN_SNR_DB:
            self._filtered_noise_count += 1
            return False, None

        if not (self.config.MIN_PULSE_WIDTH_US <= pdw.pulse_width_us <= self.config.MAX_PULSE_WIDTH_US):
            self._filtered_noise_count += 1
            return False, None

        # Step 2: Clean expired tentative clusters outside the confirmation window
        current_time_us = pdw.toa_us
        self._purge_expired_clusters(current_time_us)

        # Step 3: Match against existing tentative clusters using circular angular distance
        matched_cluster = self._find_matching_cluster(pdw.aoa_deg)

        if matched_cluster is not None:
            # Append pulse to existing cluster and update circular centroid
            matched_cluster.pulses.append(pdw)
            matched_cluster.last_toa_us = current_time_us
            matched_cluster.mean_aoa_deg = self._update_circular_mean(
                matched_cluster.mean_aoa_deg, pdw.aoa_deg, len(matched_cluster.pulses)
            )

            # Check if this cluster just crossed the M-of-N threshold
            if matched_cluster.cluster_id not in self._confirmed_cluster_ids:
                if len(matched_cluster.pulses) >= self.config.CONFIRM_M_PULSES:
                    self._confirmed_cluster_ids.add(matched_cluster.cluster_id)
                    # Cluster is confirmed! Release all accumulated pulses so none are swept away
                    self._passed_pulse_count += len(matched_cluster.pulses)
                    return True, list(matched_cluster.pulses)
                else:
                    # Still tentative, holding in buffer
                    return True, None
            else:
                # Already confirmed cluster, pass through immediately
                self._passed_pulse_count += 1
                return True, [pdw]
        else:
            # New spatial line-of-bearing detected: initialize a tentative cluster
            new_cluster = TentativeCluster(
                cluster_id=self._next_cluster_id,
                mean_aoa_deg=pdw.aoa_deg,
                pulses=[pdw],
                first_toa_us=current_time_us,
                last_toa_us=current_time_us,
            )
            self._next_cluster_id += 1
            self._tentative_clusters.append(new_cluster)

            # Keep buffer bounded to prevent memory leaks under intense clutter
            if len(self._tentative_clusters) > self.config.MAX_UNCONFIRMED_BUFFER:
                oldest = self._tentative_clusters.pop(0)
                if oldest.cluster_id not in self._confirmed_cluster_ids:
                    self._filtered_noise_count += len(oldest.pulses)

            return True, None

    def _find_matching_cluster(self, aoa_deg: float) -> Optional[TentativeCluster]:
        best_cluster = None
        min_dist = float("inf")
        for cluster in self._tentative_clusters:
            dist = self.circular_distance_deg(aoa_deg, cluster.mean_aoa_deg)
            if dist < min_dist and dist <= self.config.AOA_GATE_DEG:
                min_dist = dist
                best_cluster = cluster
        return best_cluster

    def _purge_expired_clusters(self, current_time_us: float) -> None:
        valid_clusters = []
        for cluster in self._tentative_clusters:
            # If already confirmed, retain for track continuity
            if cluster.cluster_id in self._confirmed_cluster_ids:
                valid_clusters.append(cluster)
            elif (current_time_us - cluster.first_toa_us) <= self.config.CONFIRM_WINDOW_US:
                valid_clusters.append(cluster)
            else:
                # Expired unconfirmed cluster: isolated noise pulses dropped safely
                self._filtered_noise_count += len(cluster.pulses)
        self._tentative_clusters = valid_clusters

    @staticmethod
    def circular_distance_deg(ang1: float, ang2: float) -> float:
        """Computes shortest angular distance on the circle [0, 360)."""
        diff = abs(ang1 - ang2) % 360.0
        return diff if diff <= 180.0 else 360.0 - diff

    @staticmethod
    def _update_circular_mean(old_mean: float, new_val: float, count: int) -> float:
        """Incremental circular mean on unit circle."""
        weight = 1.0 / count
        s = (1.0 - weight) * np.sin(np.radians(old_mean)) + weight * np.sin(np.radians(new_val))
        c = (1.0 - weight) * np.cos(np.radians(old_mean)) + weight * np.cos(np.radians(new_val))
        return float(np.degrees(np.arctan2(s, c)) % 360.0)

    def reset(self) -> None:
        self._next_cluster_id = 1
        self._tentative_clusters.clear()
        self._confirmed_cluster_ids.clear()
        self._filtered_noise_count = 0
        self._passed_pulse_count = 0
