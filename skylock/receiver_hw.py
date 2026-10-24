"""
Physical Digital Receiver Front-End & Nonlinear PLL/VCO Settling Model.
Implements the Pinhole Reception Gate and hardware frequency tuning dynamics.
"""

from typing import List, Optional, Tuple
import numpy as np

from .config import SkylockConfig
from .types import PulseDescriptorWord


class PhysicalReceiverHardware:
    """
    Models a narrowband superheterodyne/digital IF Electronic Support Measures receiver.
    Enforces the single-channel Pinhole Reception Gate and VCO settling downtime.
    """

    def __init__(self, config: Optional[SkylockConfig] = None, initial_channel: int = 1):
        self.config = config or SkylockConfig()
        self.current_channel: int = initial_channel
        self.previous_channel: int = initial_channel
        self.total_slots_executed: int = 0
        self.total_settling_downtime_us: float = 0.0

    def compute_vco_settling_lag(self, target_channel: int) -> Tuple[float, float]:
        """
        Calculates VCO/PLL settling downtime based on frequency step size.

        Returns:
            (lag_us, lag_fraction)
            - lag_us: Microseconds during which receiver is deaf.
            - lag_fraction: Fraction of slot duration lost to settling [0.0, MAX_LAG].
        """
        step = abs(target_channel - self.current_channel)

        if step == 0:
            # Same channel: zero settling lag (dwell hold)
            lag_fraction = 0.0
        elif step == 1:
            # Smooth adjacent step: stays within linear PLL phase detector lock range
            lag_fraction = self.config.VCO_ADJACENT_LAG_FRACTION
        else:
            # Wide jump: triggers cycle slipping and charge-pump non-linear slewing
            is_cross_band = 1.0 if step > self.config.CHANNELS_PER_SUB_BAND else 0.0
            lag_fraction = (
                self.config.VCO_ADJACENT_LAG_FRACTION
                + self.config.VCO_WIDE_JUMP_ALPHA * float(np.log(step))
                + self.config.VCO_CROSS_BAND_PENALTY * is_cross_band
            )
            lag_fraction = min(self.config.VCO_MAX_LAG_FRACTION, lag_fraction)

        lag_us = lag_fraction * self.config.SLOT_DURATION_US
        return lag_us, lag_fraction

    def tune_to_channel(self, target_channel: int) -> Tuple[float, float]:
        """
        Executes a Local Oscillator (LO) frequency retune command.

        Returns:
            (lag_us, lag_fraction)
        """
        if not (1 <= target_channel <= self.config.TOTAL_CHANNELS):
            raise ValueError(f"Invalid channel {target_channel}. Must be 1..{self.config.TOTAL_CHANNELS}")

        lag_us, lag_fraction = self.compute_vco_settling_lag(target_channel)
        self.previous_channel = self.current_channel
        self.current_channel = target_channel
        self.total_slots_executed += 1
        self.total_settling_downtime_us += lag_us

        return lag_us, lag_fraction

    def attempt_pulse_intercept(
        self,
        incoming_pulses: List[PulseDescriptorWord],
        slot_start_us: float,
        vco_lag_us: float,
    ) -> Tuple[Optional[PulseDescriptorWord], List[PulseDescriptorWord]]:
        """
        Enforces the Pinhole Reception Gate.
        A pulse is intercepted IF AND ONLY IF:
          1. Emitter frequency channel == receiver current tuned channel.
          2. Pulse RF energy overlaps the active settled listening window:
             (pulse.toa_us + pulse.pulse_width_us >= settled_start_us and pulse.toa_us <= slot_end_us).

        Returns:
            (intercepted_pdw, missed_pulses)
        """
        settled_start_us = slot_start_us + vco_lag_us
        slot_end_us = slot_start_us + self.config.SLOT_DURATION_US

        intercepted: Optional[PulseDescriptorWord] = None
        missed: List[PulseDescriptorWord] = []

        for pulse in incoming_pulses:
            if pulse.freq_ch == self.current_channel:
                pulse_end_us = pulse.toa_us + max(0.5, pulse.pulse_width_us)
                # Check if pulse RF energy overlaps the active listening window after VCO settling
                if pulse_end_us >= settled_start_us and pulse.toa_us <= slot_end_us:
                    if intercepted is None or pulse.amplitude_dbm > intercepted.amplitude_dbm:
                        intercepted = pulse
                else:
                    missed.append(pulse)
            else:
                missed.append(pulse)

        return intercepted, missed

    def reset(self, initial_channel: int = 1) -> None:
        self.current_channel = initial_channel
        self.previous_channel = initial_channel
        self.total_slots_executed = 0
        self.total_settling_downtime_us = 0.0
