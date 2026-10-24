"""
Stage 1: Spatial Angle-of-Arrival (AoA) Deinterleaver.
Clusters intercepted radar pulses by spatial bearing using unit-circle circular statistics,
isolating independent multi-emitter tracks across 0 to 360 degrees.
"""

from typing import Dict, List, Optional
import numpy as np

from ..config import SkylockConfig
from ..types import EmitterTrack, PulseDescriptorWord


class CircularAoADeinterleaver:
    """
    Deinterleaves multi-emitter radar pulse streams using circular Angle-of-Arrival statistics.
    Correctly resolves the 0 deg / 360 deg wrap-around boundary without numerical distortion.
    """

    def __init__(self, config: Optional[SkylockConfig] = None):
        self.config = config or SkylockConfig()
        self._tracks: Dict[int, EmitterTrack] = {}
        self._next_track_id = 1

    @property
    def tracks(self) -> Dict[int, EmitterTrack]:
        return self._tracks

    def update_with_pulses(self, pulses: List[PulseDescriptorWord]) -> List[int]:
        """
        Processes a list of confirmed pulses, updating existing tracks or initializing new ones.

        Returns:
            List of track_ids that were updated.
        """
        updated_track_ids = []
        for pulse in pulses:
            track_id = self.process_pulse(pulse)
            updated_track_ids.append(track_id)
        return updated_track_ids

    def process_pulse(self, pulse: PulseDescriptorWord) -> int:
        """
        Associates an intercepted PDW with the closest existing emitter track
        or initializes a new track if distance exceeds AOA_GATE_DEG.

        Returns:
            track_id of the matched or newly created track.
        """
        sub_band = self.config.channel_to_sub_band(pulse.freq_ch)
        best_track_id: Optional[int] = None
        min_dist = float("inf")

        for track_id, track in self._tracks.items():
            # Joint AoA + Sub-Band Gating:
            # Allows frequency agile hopping within the same radar band (|delta_b| <= 1),
            # while isolating distinct emitters (e.g. S-Band search vs Ku-Band missile) along the same line-of-bearing.
            if abs(sub_band - track.sub_band_id) <= 1:
                dist = self.circular_distance(pulse.aoa_deg, track.centroid_aoa_deg)
                if dist < min_dist and dist <= self.config.AOA_GATE_DEG:
                    min_dist = dist
                    best_track_id = track_id

        if best_track_id is not None:
            # Update existing emitter track
            track = self._tracks[best_track_id]
            track.hit_count += 1
            track.last_toa_us = pulse.toa_us
            track.sub_band_id = sub_band  # Update current operating sub-band
            track.centroid_aoa_deg = self._smooth_circular_centroid(
                track.centroid_aoa_deg, pulse.aoa_deg, self.config.AOA_CENTROID_ALPHA
            )
            track.recent_channels.append(pulse.freq_ch)
            track.recent_toas_us.append(pulse.toa_us)
            if len(track.recent_channels) > self.config.ENTROPY_WINDOW_HITS:
                track.recent_channels.pop(0)
            if len(track.recent_toas_us) > self.config.TRACK_TOA_HISTORY_LEN:
                track.recent_toas_us.pop(0)
            return best_track_id
        else:
            # Initialize a new active emitter track
            new_id = self._next_track_id
            self._next_track_id += 1
            new_track = EmitterTrack(
                track_id=new_id,
                centroid_aoa_deg=pulse.aoa_deg,
                sub_band_id=sub_band,
                confirmed=True,
                hit_count=1,
                first_toa_us=pulse.toa_us,
                last_toa_us=pulse.toa_us,
                recent_channels=[pulse.freq_ch],
                recent_toas_us=[pulse.toa_us],
            )
            self._tracks[new_id] = new_track
            return new_id

    @staticmethod
    def circular_distance(angle1_deg: float, angle2_deg: float) -> float:
        """Shortest angular distance on the 0-360 degree circle."""
        diff = abs(angle1_deg - angle2_deg) % 360.0
        return diff if diff <= 180.0 else 360.0 - diff

    @staticmethod
    def _smooth_circular_centroid(current_mean_deg: float, new_angle_deg: float, alpha: float) -> float:
        """Exponential moving average on the 2D complex unit circle."""
        s = (1.0 - alpha) * np.sin(np.radians(current_mean_deg)) + alpha * np.sin(np.radians(new_angle_deg))
        c = (1.0 - alpha) * np.cos(np.radians(current_mean_deg)) + alpha * np.cos(np.radians(new_angle_deg))
        return float(np.degrees(np.arctan2(s, c)) % 360.0)

    def get_tracks_in_sub_band(self, sub_band_id: int) -> List[EmitterTrack]:
        """Returns all confirmed emitter tracks currently active in sub_band_id."""
        return [t for t in self._tracks.values() if t.sub_band_id == sub_band_id]

    def reset(self) -> None:
        self._tracks.clear()
        self._next_track_id = 1
