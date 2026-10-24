"""
Configuration and IEEE Std 521 Radar Band specifications for SKYLOCK.
All geometric, hardware, and algorithmic parameters are centralized here.
No magic numbers are hardcoded in downstream pipeline stages; changing any
parameter in SkylockConfig dynamically scales the entire cognitive engine.
"""

from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class SkylockConfig:
    """System-wide avionics and signal processing parameters."""

    # Spectrum geometry
    TOTAL_CHANNELS: int = 360
    CHANNEL_BANDWIDTH_MHZ: float = 50.0
    NUM_SUB_BANDS: int = 18
    CHANNELS_PER_SUB_BAND: int = 20

    # Hardware time-slot timing (avionic clock)
    SLOT_DURATION_US: float = 250.0  # 250 microseconds per tuning dwell slot

    # VCO / PLL Settling Lag model parameters
    VCO_ADJACENT_LAG_FRACTION: float = 0.15  # 15% lost dwell on |delta_c| = 1 step
    VCO_WIDE_JUMP_ALPHA: float = 0.08        # Logarithmic scale for wide frequency jump
    VCO_CROSS_BAND_PENALTY: float = 0.15     # Extra penalty when jumping across sub-bands
    VCO_MAX_LAG_FRACTION: float = 0.65       # Upper bound on settling loss (65% blind)

    # 60/40 Dual-Loop scheduler (10 ms Tactical Frame per CONTEXT.md)
    FRAME_SIZE_SLOTS: int = 40               # 10 ms tactical frame (40 slots * 250 us)
    FOCUS_SLOTS_PER_FRAME: int = 24          # 6 ms (60%) dwell time for Cognitive Focus
    SENTRY_SLOTS_PER_FRAME: int = 16         # 4 ms (40%) dwell time for Sentry Patrol

    # Multi-Armed Bandit parameters
    BANDIT_DISCOUNT_FACTOR: float = 0.992    # Gamma for D-UCB and dTS
    BANDIT_SLIDING_WINDOW_TAU: int = 200     # Window size tau for SW-UCB
    BANDIT_UCB_EXPLORATION_C: float = 0.20   # Calibrated exploration coefficient c_ucb
    FOCUS_TRACK_PERSISTENCE_REWARD: float = 0.50  # Continuity reward when holding confirmed threat sub-band
    SENTRY_DISCOVERY_BOOST_MULT: float = 1.50     # Priority multiplier when Sentry discovers a threat
    PURE_AI_EPSILON: float = 0.05            # Exploration epsilon for UnconstrainedPureAIScanner baseline
    EPSILON_NUMERICAL: float = 1e-6

    # Electronic Counter-Countermeasures (ECCM) - Shannon Entropy
    ENTROPY_WINDOW_HITS: int = 30            # Recent hits per sub-band for distribution
    ENTROPY_MIN_HITS: int = 8                # Minimum hits required before applying penalty
    ENTROPY_DECIDED_THRESHOLD: float = 0.25  # Normalized entropy below which decoy is flagged
    ENTROPY_MIN_REWARD_FLOOR: float = 0.05   # Minimum residual reward (5%) to prevent arm starvation

    # Pulse Repetition Interval (PRI) tracking & synchronization
    PRI_MIN_US: float = 100.0                # 10 kHz max PRF
    PRI_MAX_US: float = 25000.0              # 40 Hz min PRF
    PRI_SYNC_TOLERANCE_US: float = 50.0      # Phase tolerance window for predicted pulse
    PRI_BOOST_COEFFICIENT: float = 0.35      # Peak priority boost when pulse is imminent
    PRI_SIGMA_US: float = 30.0               # Gaussian decay width for phase alignment
    PRI_HISTORY_WINDOW: int = 40             # Max ToA history per track for SDIF estimation
    PRI_MIN_PULSES: int = 4                  # Minimum pulses required before estimating PRI
    DEFAULT_PRI_ESTIMATE_US: float = 800.0   # Fallback PRI before SDIF lock is established
    BURST_HOLD_PRI_MULTIPLIER: float = 2.5   # Number of PRIs to hold Burst-Lock before resuming sweep

    # Spatial Angle-of-Arrival (AoA) clustering
    AOA_GATE_DEG: float = 5.0                # Interferometer angular clustering threshold
    AOA_CENTROID_ALPHA: float = 0.2          # Exponential smoothing factor on unit circle
    TRACK_TOA_HISTORY_LEN: int = 50          # Recent ToAs stored on EmitterTrack

    # Noise and False-Alarm Filtering (Avionics CFAR & M-of-N Gating)
    MIN_SNR_DB: float = 6.0                  # CFAR sensitivity threshold
    MIN_PULSE_WIDTH_US: float = 0.1          # Reject sub-nanosecond transient spikes
    MAX_PULSE_WIDTH_US: float = 120.0        # Reject continuous-wave interference
    CONFIRM_M_PULSES: int = 3                # M pulses required to confirm tentative track
    CONFIRM_WINDOW_US: float = 250000.0      # N time-span window for confirmation (250 ms)
    MAX_UNCONFIRMED_BUFFER: int = 120        # Memory buffer for tentative pulses
    DEFAULT_NOISE_FLOOR_DBM: float = -90.0   # Thermal noise floor for deriving SNR from amplitude

    def __post_init__(self) -> None:
        if self.TOTAL_CHANNELS != self.NUM_SUB_BANDS * self.CHANNELS_PER_SUB_BAND:
            raise ValueError(
                f"Inconsistent spectrum geometry: TOTAL_CHANNELS ({self.TOTAL_CHANNELS}) "
                f"must equal NUM_SUB_BANDS ({self.NUM_SUB_BANDS}) * "
                f"CHANNELS_PER_SUB_BAND ({self.CHANNELS_PER_SUB_BAND})."
            )
        if self.FOCUS_SLOTS_PER_FRAME + self.SENTRY_SLOTS_PER_FRAME != self.FRAME_SIZE_SLOTS:
            raise ValueError(
                f"Inconsistent frame schedule: FOCUS_SLOTS_PER_FRAME ({self.FOCUS_SLOTS_PER_FRAME}) + "
                f"SENTRY_SLOTS_PER_FRAME ({self.SENTRY_SLOTS_PER_FRAME}) must equal "
                f"FRAME_SIZE_SLOTS ({self.FRAME_SIZE_SLOTS})."
            )

    @property
    def TOTAL_BANDWIDTH_MHZ(self) -> float:
        """Total monitored instantaneous spectrum bandwidth in MHz."""
        return float(self.TOTAL_CHANNELS) * self.CHANNEL_BANDWIDTH_MHZ

    @property
    def SUB_BAND_BANDWIDTH_MHZ(self) -> float:
        """Bandwidth of each sub-band arm in MHz."""
        return float(self.CHANNELS_PER_SUB_BAND) * self.CHANNEL_BANDWIDTH_MHZ

    def get_sub_band_channel_range(self, sub_band_id: int) -> Tuple[int, int]:
        """Returns (min_channel, max_channel) inclusive for sub_band_id (1 to NUM_SUB_BANDS)."""
        if not (1 <= sub_band_id <= self.NUM_SUB_BANDS):
            raise ValueError(
                f"sub_band_id must be between 1 and {self.NUM_SUB_BANDS}, got {sub_band_id}"
            )
        start_ch = self.CHANNELS_PER_SUB_BAND * (sub_band_id - 1) + 1
        end_ch = self.CHANNELS_PER_SUB_BAND * sub_band_id
        return start_ch, end_ch

    def channel_to_sub_band(self, channel: int) -> int:
        """Maps channel index (1 to TOTAL_CHANNELS) to sub-band arm (1 to NUM_SUB_BANDS)."""
        if not (1 <= channel <= self.TOTAL_CHANNELS):
            raise ValueError(
                f"channel must be between 1 and {self.TOTAL_CHANNELS}, got {channel}"
            )
        return ((channel - 1) // self.CHANNELS_PER_SUB_BAND) + 1

    def channel_to_frequency_mhz(self, channel: int) -> float:
        """Returns the center frequency in MHz for a given channel (1 to TOTAL_CHANNELS)."""
        return self.CHANNEL_BANDWIDTH_MHZ * (channel - 0.5)

    def frequency_mhz_to_channel(self, freq_mhz: float) -> int:
        """Maps continuous frequency in MHz to discrete channel index (1 to TOTAL_CHANNELS)."""
        ch = int(freq_mhz // self.CHANNEL_BANDWIDTH_MHZ) + 1
        return max(1, min(self.TOTAL_CHANNELS, ch))

    def get_ieee_band(self, channel: int) -> str:
        """Returns the IEEE Std 521 Radar Band designation based on the channel's physical frequency."""
        freq_mhz = self.channel_to_frequency_mhz(channel)
        if freq_mhz <= 2000.0:
            return "UHF/L-Band (0.0 - 2.0 GHz)"
        elif freq_mhz <= 4000.0:
            return "S-Band (2.0 - 4.0 GHz)"
        elif freq_mhz <= 8000.0:
            return "C-Band (4.0 - 8.0 GHz)"
        elif freq_mhz <= 12000.0:
            return "X-Band (8.0 - 12.0 GHz)"
        else:
            return "Ku-Band (12.0 - 18.0 GHz)"
