"""
Tactical Electromagnetic RF Combat Environment Generator.
Generates multi-emitter radar pulse streams with realistic physical parameters,
agile hopping, PRI jitter, and ambient RF clutter to benchmark ESM receivers.
All channel pools and sub-band mappings are dynamically derived from physical MHz
frequencies using SkylockConfig, so custom spectrum geometries work automatically.
"""

from dataclasses import dataclass
from typing import List, Optional, Set
import numpy as np

from .config import SkylockConfig
from .types import PulseDescriptorWord


@dataclass
class SimulatedEmitter:
    """Configurable hostile or neutral electromagnetic emitter."""
    emitter_id: str
    ieee_band: str
    sub_band_id: int                  # 1 to NUM_SUB_BANDS
    channel_pool: List[int]           # Active hopping frequency channels
    aoa_deg: float                    # True physical bearing
    pri_us: float                     # Pulse Repetition Interval in microseconds
    pulse_width_us: float             # Pulse duration in microseconds
    snr_db: float                     # Signal-to-Noise Ratio
    amplitude_dbm: float              # Power level
    is_hopping: bool = True           # True if frequency agile
    is_decoy: bool = False            # True if adversarial decoy jammer
    start_time_us: float = 0.0        # Activation time (for pop-up threats)
    last_toa_us: float = -1.0         # Timestamp of most recent pulse emission (-1 indicates uninitialized)
    active: bool = True
    hop_dwell_pulses: int = 6         # Number of pulses emitted per frequency dwell burst
    current_channel: int = -1
    pulses_emitted_in_hop: int = 0
    current_burst_id: int = 0


class TacticalRFEnvironment:
    """
    Simulates the congested electromagnetic environment around an aircraft.
    Generates genuine radar pulse trains and ambient thermal noise/clutter.
    """

    def __init__(self, config: Optional[SkylockConfig] = None, seed: Optional[int] = 42):
        self.config = config or SkylockConfig()
        self.rng = np.random.default_rng(seed)
        self.emitters: List[SimulatedEmitter] = []
        self._setup_default_combat_scenario()

        # Environmental noise settings
        self.noise_pulse_rate_hz: float = 800.0  # Ambient noise pulses per second
        self.total_generated_pulses: int = 0
        self.total_noise_pulses: int = 0

    def _channels_for_freq_band_mhz(self, min_freq_mhz: float, max_freq_mhz: float) -> List[int]:
        """Dynamically maps a physical frequency band [min_freq_mhz, max_freq_mhz] to discrete channels."""
        max_bw = self.config.TOTAL_BANDWIDTH_MHZ
        clamped_min = min(max(0.0, min_freq_mhz), max_bw - self.config.CHANNEL_BANDWIDTH_MHZ)
        clamped_max = min(max(clamped_min, max_freq_mhz - 1e-3), max_bw - 1e-3)
        start_ch = self.config.frequency_mhz_to_channel(clamped_min)
        end_ch = self.config.frequency_mhz_to_channel(clamped_max)
        return list(range(start_ch, max(start_ch, end_ch) + 1))

    def _setup_default_combat_scenario(self) -> None:
        """
        Configures the standard 4-threat Electronic Warfare scenario.
        Channel indices and sub-band IDs are derived dynamically from physical MHz frequencies
        via self.config so changing TOTAL_CHANNELS / CHANNEL_BANDWIDTH_MHZ scales seamlessly.
        """
        self.emitters.clear()

        # 1. S-Band Early Warning / Surveillance Ground Radar (2.0 - 3.0 GHz)
        s_channels = self._channels_for_freq_band_mhz(2000.0, 3000.0)
        s_sub_band = self.config.channel_to_sub_band(s_channels[0])
        self.emitters.append(
            SimulatedEmitter(
                emitter_id="S-RADAR-SEARCH",
                ieee_band="S-Band",
                sub_band_id=s_sub_band,
                channel_pool=s_channels,
                aoa_deg=60.0,
                pri_us=2000.0,  # 500 Hz PRF
                pulse_width_us=12.0,
                snr_db=18.0,
                amplitude_dbm=-45.0,
                is_hopping=True,
                is_decoy=False,
                start_time_us=0.0,
                hop_dwell_pulses=12,
            )
        )

        # 2. X-Band Airborne Fire-Control Radar (Hostile Fighter Jet Lock-On, 9.0 - 10.0 GHz)
        x_channels = self._channels_for_freq_band_mhz(9000.0, 10000.0)
        x_sub_band = self.config.channel_to_sub_band(x_channels[0])
        self.emitters.append(
            SimulatedEmitter(
                emitter_id="X-FIGHTER-FIRE-CTRL",
                ieee_band="X-Band",
                sub_band_id=x_sub_band,
                channel_pool=x_channels,
                aoa_deg=210.0,
                pri_us=800.0,  # 1250 Hz PRF
                pulse_width_us=2.5,
                snr_db=22.0,
                amplitude_dbm=-38.0,
                is_hopping=True,
                is_decoy=False,
                start_time_us=0.0,
                hop_dwell_pulses=24,
            )
        )

        # 3. Ku-Band Active Radar Homing Missile Seeker (Pop-Up Surprise Attack, 14.0 - 15.0 GHz)
        ku_channels = self._channels_for_freq_band_mhz(14000.0, 15000.0)
        ku_sub_band = self.config.channel_to_sub_band(ku_channels[0])
        self.emitters.append(
            SimulatedEmitter(
                emitter_id="Ku-MISSILE-SEEKER",
                ieee_band="Ku-Band",
                sub_band_id=ku_sub_band,
                channel_pool=ku_channels,
                aoa_deg=315.0,
                pri_us=300.0,  # 3333 Hz high PRF
                pulse_width_us=0.8,
                snr_db=26.0,
                amplitude_dbm=-32.0,
                is_hopping=True,
                is_decoy=False,
                start_time_us=120000.0,  # Pops up at 120 ms
                hop_dwell_pulses=32,
            )
        )

        # 4. C-Band Adversarial Decoy Jammer (Greedy AI Trap, Fixed 5.475 GHz)
        c_ch = self.config.frequency_mhz_to_channel(5475.0)
        c_sub_band = self.config.channel_to_sub_band(c_ch)
        self.emitters.append(
            SimulatedEmitter(
                emitter_id="C-DECOY-JAMMER",
                ieee_band="C-Band",
                sub_band_id=c_sub_band,
                channel_pool=[c_ch],
                aoa_deg=130.0,
                pri_us=200.0,  # 5000 Hz continuous flood
                pulse_width_us=6.0,
                snr_db=24.0,
                amplitude_dbm=-35.0,
                is_hopping=False,
                is_decoy=True,
                start_time_us=0.0,
            )
        )

    @property
    def hostile_emitter_ids(self) -> Set[str]:
        """Returns IDs of all genuine hostile radar emitters (excluding decoys)."""
        return {e.emitter_id for e in self.emitters if not e.is_decoy and e.active}

    @property
    def decoy_sub_bands(self) -> Set[int]:
        """Returns sub-band IDs occupied by adversarial decoy jammers."""
        return {e.sub_band_id for e in self.emitters if e.is_decoy and e.active}

    def generate_pulses_for_slot(
        self, slot_start_us: float, slot_duration_us: float
    ) -> List[PulseDescriptorWord]:
        """
        Generates all physical pulses impinging on the receiver during [slot_start_us, slot_start_us + slot_duration_us].
        """
        slot_end_us = slot_start_us + slot_duration_us
        pulses: List[PulseDescriptorWord] = []

        # 1. Generate pulses from active tactical emitters
        for emitter in self.emitters:
            if not emitter.active or slot_end_us < emitter.start_time_us:
                continue

            # Determine time of next scheduled pulse
            if emitter.last_toa_us < 0.0:
                next_toa = emitter.start_time_us
            else:
                next_toa = emitter.last_toa_us + emitter.pri_us

            # Generate all pulses falling within this slot [slot_start_us, slot_end_us]
            while next_toa <= slot_end_us:
                if next_toa >= slot_start_us:
                    # Select frequency channel according to dwell burst
                    if emitter.is_hopping:
                        if emitter.current_channel == -1 or emitter.pulses_emitted_in_hop >= emitter.hop_dwell_pulses:
                            emitter.current_channel = int(self.rng.choice(emitter.channel_pool))
                            emitter.pulses_emitted_in_hop = 0
                            emitter.current_burst_id += 1
                        ch = emitter.current_channel
                        emitter.pulses_emitted_in_hop += 1
                    else:
                        ch = emitter.channel_pool[0]
                        if emitter.current_channel == -1:
                            emitter.current_channel = ch
                            emitter.current_burst_id = 1

                    freq_mhz = self.config.channel_to_frequency_mhz(ch)
                    measured_aoa = float((emitter.aoa_deg + self.rng.normal(0.0, 0.4)) % 360.0)
                    pdw = PulseDescriptorWord(
                        toa_us=next_toa,
                        freq_mhz=freq_mhz,
                        freq_ch=ch,
                        aoa_deg=measured_aoa,
                        pulse_width_us=emitter.pulse_width_us,
                        snr_db=emitter.snr_db + float(self.rng.normal(0.0, 0.5)),
                        amplitude_dbm=emitter.amplitude_dbm,
                        emitter_id=emitter.emitter_id,
                        burst_id=emitter.current_burst_id,
                        is_noise=False,
                    )
                    pulses.append(pdw)
                    self.total_generated_pulses += 1
                    emitter.last_toa_us = next_toa
                else:
                    emitter.last_toa_us = next_toa

                next_toa = emitter.last_toa_us + emitter.pri_us

        # 2. Generate ambient Poisson thermal noise and non-coherent clutter
        slot_duration_sec = slot_duration_us * 1e-6
        expected_noise_pulses = self.noise_pulse_rate_hz * slot_duration_sec
        num_noise = int(self.rng.poisson(expected_noise_pulses))

        for _ in range(num_noise):
            noise_toa = float(self.rng.uniform(slot_start_us, slot_end_us))
            noise_ch = int(self.rng.integers(1, self.config.TOTAL_CHANNELS + 1))
            noise_aoa = float(self.rng.uniform(0.0, 360.0))
            noise_snr = float(self.rng.uniform(2.0, 8.5))
            noise_pw = float(self.rng.choice([0.05, 0.08, 140.0, 200.0, float(self.rng.uniform(0.1, 20.0))]))

            noise_pdw = PulseDescriptorWord(
                toa_us=noise_toa,
                freq_mhz=self.config.channel_to_frequency_mhz(noise_ch),
                freq_ch=noise_ch,
                aoa_deg=noise_aoa,
                pulse_width_us=noise_pw,
                snr_db=noise_snr,
                amplitude_dbm=-75.0,
                emitter_id="NOISE-CLUTTER",
                is_noise=True,
            )
            pulses.append(noise_pdw)
            self.total_noise_pulses += 1

        pulses.sort(key=lambda p: p.toa_us)
        return pulses

    def reset(self, seed: Optional[int] = 42) -> None:
        self.rng = np.random.default_rng(seed)
        self.total_generated_pulses = 0
        self.total_noise_pulses = 0
        self._setup_default_combat_scenario()
