"""
Stage 3: Electronic Counter-Countermeasures (ECCM) & Pulse Timing Synchronization.
Contains:
1. ShannonEntropyFilter: Detects repetitive decoy jammers via information entropy and discounts rewards.
   Accurately evaluates burst-to-burst carrier hopping without falsely penalizing intra-burst pulses.
2. SDIFPRITracker: Estimates Pulse Repetition Interval (PRI) and predicts burst arrival windows.
"""

from collections import deque
from typing import Dict, List, Optional, Tuple
import numpy as np

from ..config import SkylockConfig
from ..types import EmitterTrack


class ShannonEntropyFilter:
    """
    Evaluates the spectral dispersion (information entropy) of pulses within each sub-band.
    Penalizes repetitive fixed-channel decoy jammers while rewarding legitimate agile radars.

    Critical EW Realism Safeguard:
    A legitimate coherent radar emits multiple pulses during a single frequency dwell (CPI burst).
    The entropy filter evaluates dwell-to-dwell frequency dispersion rather than treating repeated
    pulses inside the same burst as a decoy!
    """

    def __init__(self, config: Optional[SkylockConfig] = None):
        self.config = config or SkylockConfig()
        num_sb = self.config.NUM_SUB_BANDS
        # Per sub-band sliding window of recent distinct channel dwell observations
        self._sub_band_histories: Dict[int, deque] = {
            b: deque(maxlen=self.config.ENTROPY_WINDOW_HITS) for b in range(1, num_sb + 1)
        }
        self._last_registered_channel: Dict[int, int] = {b: -1 for b in range(1, num_sb + 1)}
        self._last_registered_toa_us: Dict[int, float] = {b: -1e9 for b in range(1, num_sb + 1)}
        self._current_entropies: np.ndarray = np.ones(num_sb + 1, dtype=np.float64)  # 1-indexed

    def register_hit(self, channel: int, toa_us: Optional[float] = None) -> Tuple[float, float, bool]:
        """
        Registers an intercepted pulse on a channel and updates sub-band entropy.
        Down-samples consecutive pulses on the exact same channel arriving within
        the radar dwell duration (6 ms) so that an active agile radar's burst does not
        trigger false decoy classification!

        Returns:
            (entropy, reward_multiplier, is_decoy)
        """
        sub_band = self.config.channel_to_sub_band(channel)
        start_ch, _ = self.config.get_sub_band_channel_range(sub_band)
        rel_channel = channel - start_ch  # 0 to CHANNELS_PER_SUB_BAND - 1

        last_ch = self._last_registered_channel[sub_band]
        last_toa = self._last_registered_toa_us[sub_band]

        if toa_us is not None:
            time_since_last_us = toa_us - last_toa
            is_new_frequency = (channel != last_ch)
            is_new_dwell = (time_since_last_us > 6000.0)
            record_observation = is_new_frequency or is_new_dwell
            if record_observation:
                self._last_registered_toa_us[sub_band] = toa_us
        else:
            record_observation = True

        if record_observation:
            self._sub_band_histories[sub_band].append(rel_channel)
            self._last_registered_channel[sub_band] = channel

        entropy, multiplier, is_decoy = self.compute_entropy_for_sub_band(sub_band)
        self._current_entropies[sub_band] = entropy
        return entropy, multiplier, is_decoy

    def compute_entropy_for_sub_band(self, sub_band: int) -> Tuple[float, float, bool]:
        """
        Calculates normalized Shannon entropy H_b in [0, 1] for sub-band.
        """
        history = self._sub_band_histories[sub_band]
        num_hits = len(history)

        if num_hits < self.config.ENTROPY_MIN_HITS:
            # Insufficient samples: neutral multiplier
            return 1.0, 1.0, False

        # Frequency histogram of channels inside this sub-band
        counts = np.bincount(list(history), minlength=self.config.CHANNELS_PER_SUB_BAND)
        probs = counts / float(num_hits)

        # Shannon entropy: H = -sum(p * log2(p)) / log2(CHANNELS_PER_SUB_BAND)
        nonzero_p = probs[probs > 0]
        raw_entropy = -np.sum(nonzero_p * np.log2(nonzero_p))
        max_possible_entropy = np.log2(float(max(2, self.config.CHANNELS_PER_SUB_BAND)))
        norm_entropy = float(np.clip(raw_entropy / max_possible_entropy, 0.0, 1.0))

        # Reward shaping discount
        thresh = self.config.ENTROPY_DECIDED_THRESHOLD
        if norm_entropy < thresh:
            is_decoy = True
            scale = norm_entropy / thresh if thresh > 0 else 0.0
            floor = self.config.ENTROPY_MIN_REWARD_FLOOR
            multiplier = float(floor + (1.0 - floor) * scale)
        else:
            is_decoy = False
            multiplier = 1.0

        return norm_entropy, multiplier, is_decoy

    def is_sub_band_decoy(self, sub_band: int) -> bool:
        """Returns True if sub_band is currently classified as an adversarial low-entropy decoy."""
        _, _, is_decoy = self.compute_entropy_for_sub_band(sub_band)
        return is_decoy

    def get_all_entropy_multipliers(self) -> List[float]:
        """Returns reward multipliers for sub-bands 1..NUM_SUB_BANDS."""
        multipliers = []
        for b in range(1, self.config.NUM_SUB_BANDS + 1):
            _, mult, _ = self.compute_entropy_for_sub_band(b)
            multipliers.append(mult)
        return multipliers

    def get_sub_band_entropy(self, sub_band: int) -> float:
        return float(self._current_entropies[sub_band])

    def reset(self) -> None:
        num_sb = self.config.NUM_SUB_BANDS
        for b in range(1, num_sb + 1):
            self._sub_band_histories[b].clear()
            self._last_registered_channel[b] = -1
            self._last_registered_toa_us[b] = -1e9
        self._current_entropies.fill(1.0)


class SDIFPRITracker:
    """
    Sequential Difference Interval Histogram (SDIF) tracker.
    Estimates fundamental Pulse Repetition Interval (PRI) per track and calculates
    predictive phase synchronization boosts for the Bandit scheduler.
    """

    def __init__(self, config: Optional[SkylockConfig] = None):
        self.config = config or SkylockConfig()
        self._track_toas: Dict[int, deque] = {}
        self._estimated_pris: Dict[int, float] = {}

    def register_pulse(self, track_id: int, toa_us: float) -> Optional[float]:
        """
        Updates pulse timing sequence for a track and estimates its fundamental PRI.

        Returns:
            estimated_pri_us (or None if not enough pulses)
        """
        if track_id not in self._track_toas:
            self._track_toas[track_id] = deque(maxlen=self.config.PRI_HISTORY_WINDOW)

        self._track_toas[track_id].append(toa_us)
        pri = self._estimate_pri_sdif(track_id)
        if pri is not None:
            self._estimated_pris[track_id] = pri
        return pri

    def _estimate_pri_sdif(self, track_id: int) -> Optional[float]:
        toas = np.array(self._track_toas[track_id], dtype=np.float64)
        if len(toas) < self.config.PRI_MIN_PULSES:
            return None

        # Level-1 sequential differences (ToA_k - ToA_{k-1})
        diffs = np.diff(toas)
        valid_diffs = diffs[(diffs >= self.config.PRI_MIN_US) & (diffs <= self.config.PRI_MAX_US)]

        if len(valid_diffs) == 0:
            return None

        # Robust median / mode estimation on lowest sequential difference cluster (fundamental PRI)
        sorted_diffs = np.sort(valid_diffs)
        best_pri = float(np.median(sorted_diffs[:max(3, len(sorted_diffs) // 2)]))
        return best_pri

    def compute_pri_boosts(
        self, current_time_us: float, active_tracks: List[EmitterTrack]
    ) -> List[float]:
        """
        Calculates Phase-Locked PRI synchronization boost Phi_b(t) for all sub-bands.
        When a pulse from a known track is predicted to arrive in the current slot,
        the sub-band containing that track receives an exponential priority boost.
        """
        boosts = [0.0] * self.config.NUM_SUB_BANDS

        for track in active_tracks:
            pri = self._estimated_pris.get(track.track_id)
            if pri is None or pri <= 0.0 or track.last_toa_us <= 0.0:
                continue

            sub_band_idx = track.sub_band_id - 1
            if not (0 <= sub_band_idx < self.config.NUM_SUB_BANDS):
                continue

            elapsed_us = current_time_us - track.last_toa_us
            if elapsed_us <= 0:
                continue

            # Calculate phase error relative to nearest pulse harmonic
            nearest_n = max(1.0, round(elapsed_us / pri))
            predicted_arrival_us = track.last_toa_us + nearest_n * pri
            phase_error_us = abs(current_time_us - predicted_arrival_us)

            if phase_error_us <= self.config.PRI_SYNC_TOLERANCE_US:
                boost_val = self.config.PRI_BOOST_COEFFICIENT * np.exp(
                    -(phase_error_us**2) / (2.0 * (self.config.PRI_SIGMA_US**2))
                )
                boosts[sub_band_idx] = max(boosts[sub_band_idx], float(boost_val))

        return boosts

    def get_estimated_pri(self, track_id: int) -> Optional[float]:
        return self._estimated_pris.get(track_id)

    def get_estimated_pri_for_sub_band(
        self, sub_band_id: int, active_tracks: List[EmitterTrack]
    ) -> float:
        """
        Returns the estimated PRI (us) for confirmed tracks in sub_band_id,
        or config.DEFAULT_PRI_ESTIMATE_US if no track in that sub-band has locked PRI yet.
        """
        for track in active_tracks:
            if track.sub_band_id == sub_band_id and not track.is_decoy:
                pri = self._estimated_pris.get(track.track_id)
                if pri is not None and pri > 0.0:
                    return pri
        return self.config.DEFAULT_PRI_ESTIMATE_US

    def reset(self) -> None:
        self._track_toas.clear()
        self._estimated_pris.clear()
