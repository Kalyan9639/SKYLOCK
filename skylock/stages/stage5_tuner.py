"""
Stage 5: Smooth Adjacent-Channel Tuner (Hardware VCO Lag Minimizer).
Executes Boustrophedon (Triangle / Ping-Pong) sweeps inside locked sub-bands
with Burst-Lock (Sweep-and-Hold on active radar dwells), Synchronous Look-Through
windows for PRI-predicted pulse arrivals, and contiguous sweeps during sentry patrol,
keeping step size to |delta_c| <= 1 to eliminate nonlinear PLL settling delays.
"""

from typing import Dict, Optional
from ..config import SkylockConfig
from ..types import OperatingMode


class SmoothAdjacentTuner:
    """
    Cognitive channel selector ensuring minimum Local Oscillator retuning downtime.
    Features:
    1. Smooth adjacent Boustrophedon sweep (|delta_c| = 1) across the sub-band.
    2. Burst-Lock: Holds on active CPI burst channel (delta_c = 0, 0% VCO lag) until burst completes.
    3. Synchronous Look-Through: Dwells on predicted pulse arrival channel when pulse is imminent.
    4. Contiguous Sentry sweep across all TOTAL_CHANNELS channels.
    """

    def __init__(self, config: Optional[SkylockConfig] = None):
        self.config = config or SkylockConfig()
        num_sb = self.config.NUM_SUB_BANDS
        # Per sub-band internal pointer (0 to CHANNELS_PER_SUB_BAND - 1) and sweep direction (+1 or -1)
        self._sub_band_pointers: Dict[int, int] = {b: 0 for b in range(1, num_sb + 1)}
        self._sub_band_directions: Dict[int, int] = {b: +1 for b in range(1, num_sb + 1)}

        # Active CPI burst tracking (Sweep-and-Hold)
        self._locked_burst_channel: Optional[int] = None
        self._burst_timeout_us: float = 0.0
        self._current_time_us: float = 0.0

        # Global sentry sweep pointer (1 to TOTAL_CHANNELS)
        self._sentry_channel_ptr: int = 1
        self._last_tuned_channel: int = 1

    @property
    def last_tuned_channel(self) -> int:
        return self._last_tuned_channel

    def notify_pulse_intercepted(
        self, channel: int, toa_us: float, pri_us: Optional[float] = None
    ) -> None:
        """
        Signals that a valid radar pulse was intercepted on channel.
        Activates Burst-Lock (dwell-on-burst) for the duration of this CPI burst.
        """
        self._locked_burst_channel = channel
        fallback_pri = self.config.DEFAULT_PRI_ESTIMATE_US
        raw_pri = pri_us if (pri_us is not None and pri_us > 0.0) else fallback_pri
        effective_pri = max(self.config.PRI_MIN_US, raw_pri)
        self._burst_timeout_us = toa_us + self.config.BURST_HOLD_PRI_MULTIPLIER * effective_pri

    def get_next_channel(
        self,
        mode: OperatingMode,
        locked_sub_band: int,
        current_time_us: float = 0.0,
        imminent_channel: Optional[int] = None,
    ) -> int:
        """
        Determines the next Local Oscillator discrete channel (1 to TOTAL_CHANNELS).
        """
        self._current_time_us = current_time_us

        if mode == OperatingMode.FOCUS:
            channel = self._get_focus_channel(locked_sub_band, imminent_channel=imminent_channel)
        else:
            channel = self._get_sentry_channel()

        self._last_tuned_channel = channel
        return channel

    def _get_focus_channel(self, sub_band: int, imminent_channel: Optional[int] = None) -> int:
        """
        Returns channel for FOCUS mode:
        1. Synchronous Look-Through: If a predicted pulse from an active threat is imminent on channel,
           dwell on that channel to capture the pulse with zero miss rate.
        2. Burst-Lock: If locked onto an active radar CPI burst in this sub-band: dwell on that channel (0% lag).
        3. Smooth adjacent Boustrophedon sweep (|delta_c| = 1).
        """
        start_ch, _ = self.config.get_sub_band_channel_range(sub_band)
        max_rel_idx = max(0, self.config.CHANNELS_PER_SUB_BAND - 1)

        # 1. Synchronous Look-Through priority
        if imminent_channel is not None:
            if self.config.channel_to_sub_band(imminent_channel) == sub_band:
                rel_ch = imminent_channel - start_ch
                self._sub_band_pointers[sub_band] = min(max_rel_idx, max(0, rel_ch))
                return imminent_channel

        # 2. Check Burst-Lock condition
        if self._locked_burst_channel is not None:
            burst_sub_band = self.config.channel_to_sub_band(self._locked_burst_channel)
            if burst_sub_band == sub_band:
                if self._current_time_us <= self._burst_timeout_us:
                    # Still within active CPI burst: hold on channel (delta_c = 0)
                    return self._locked_burst_channel
                else:
                    # Burst completed / hopped: release hold and resume smooth sweep
                    rel_ch = self._locked_burst_channel - start_ch
                    self._sub_band_pointers[sub_band] = min(max_rel_idx, max(0, rel_ch))
                    self._locked_burst_channel = None

        ptr = self._sub_band_pointers[sub_band]
        direction = self._sub_band_directions[sub_band]
        target_ch = start_ch + ptr

        if self.config.CHANNELS_PER_SUB_BAND <= 1:
            self._sub_band_pointers[sub_band] = 0
            return target_ch

        # Advance pointer for next step inside this sub-band
        next_ptr = ptr + direction
        if next_ptr >= self.config.CHANNELS_PER_SUB_BAND:
            self._sub_band_directions[sub_band] = -1
            self._sub_band_pointers[sub_band] = max(0, self.config.CHANNELS_PER_SUB_BAND - 2)
        elif next_ptr < 0:
            self._sub_band_directions[sub_band] = +1
            self._sub_band_pointers[sub_band] = min(max_rel_idx, 1)
        else:
            self._sub_band_pointers[sub_band] = next_ptr

        return target_ch

    def _get_sentry_channel(self) -> int:
        """Deterministic round-robin sentry sweep across all TOTAL_CHANNELS channels."""
        ch = self._sentry_channel_ptr
        self._sentry_channel_ptr = (self._sentry_channel_ptr % self.config.TOTAL_CHANNELS) + 1
        return ch

    def reset(self) -> None:
        num_sb = self.config.NUM_SUB_BANDS
        self._sub_band_pointers = {b: 0 for b in range(1, num_sb + 1)}
        self._sub_band_directions = {b: +1 for b in range(1, num_sb + 1)}
        self._locked_burst_channel = None
        self._burst_timeout_us = 0.0
        self._current_time_us = 0.0
        self._sentry_channel_ptr = 1
        self._last_tuned_channel = 1
