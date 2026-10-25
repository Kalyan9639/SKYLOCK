"""
Comparative Scanner Implementations for Benchmarking.
Contains:
1. TraditionalRoundRobinScanner: Legacy deterministic sequential sweep (1 -> TOTAL_CHANNELS).
2. UnconstrainedPureAIScanner: Greedy RL agent lacking 60/40 sentry loop and entropy filter (demonstrates failure modes).
3. SkylockCognitiveScanner: Full 5-stage cognitive scheduling engine.
"""

from abc import ABC, abstractmethod
from typing import List, Optional
import numpy as np

from .config import SkylockConfig
from .engine import SkylockCognitiveEngine
from .receiver_hw import PhysicalReceiverHardware
from .types import BanditAlgorithmType, OperatingMode, PulseDescriptorWord, ReceiverTelemetry


class BaseScanner(ABC):
    """Abstract base class for scanner benchmarks."""

    def __init__(self, config: Optional[SkylockConfig] = None):
        self.config = config or SkylockConfig()
        self.receiver = PhysicalReceiverHardware(self.config)
        self.total_slots = 0
        self.total_intercepts = 0
        self.intercepted_pulses: List[PulseDescriptorWord] = []

    @abstractmethod
    def step(self, slot_start_us: float, incoming_pulses: List[PulseDescriptorWord]) -> ReceiverTelemetry:
        pass

    @abstractmethod
    def reset(self) -> None:
        pass


class TraditionalRoundRobinScanner(BaseScanner):
    """
    Standard sequential receiver scanning channels 1 through TOTAL_CHANNELS sequentially.
    Wastes >95% dwell on empty spectrum; high first-intercept latency.
    """

    def __init__(self, config: Optional[SkylockConfig] = None):
        super().__init__(config)
        self.current_channel_ptr = 1

    def step(self, slot_start_us: float, incoming_pulses: List[PulseDescriptorWord]) -> ReceiverTelemetry:
        self.total_slots += 1

        # Target next sequential channel (1 to TOTAL_CHANNELS)
        target_ch = self.current_channel_ptr
        self.current_channel_ptr = (self.current_channel_ptr % self.config.TOTAL_CHANNELS) + 1

        # Retune LO and calculate settling lag
        vco_lag_us, lag_fraction = self.receiver.tune_to_channel(target_ch)
        effective_listen = 1.0 - lag_fraction

        # Pinhole Reception Gate
        intercepted, missed = self.receiver.attempt_pulse_intercept(
            incoming_pulses, slot_start_us, vco_lag_us
        )

        if intercepted is not None and not intercepted.is_noise:
            self.total_intercepts += 1
            self.intercepted_pulses.append(intercepted)

        return ReceiverTelemetry(
            slot_idx=self.total_slots,
            time_us=slot_start_us,
            channel=target_ch,
            sub_band=self.config.channel_to_sub_band(target_ch),
            operating_mode=OperatingMode.SENTRY,
            vco_lag_fraction=lag_fraction,
            effective_listen_fraction=effective_listen,
            intercepted_pdw=intercepted,
            shaped_reward=1.0 if intercepted is not None else 0.0,
            confirmed_tracks_count=0,
            suppressed_decoys_count=0,
        )

    def reset(self) -> None:
        self.receiver.reset()
        self.current_channel_ptr = 1
        self.total_slots = 0
        self.total_intercepts = 0
        self.intercepted_pulses.clear()


class UnconstrainedPureAIScanner(BaseScanner):
    """
    Greedy Reinforcement Learning scanner without avionics safeguards:
    - 100% exploitation (NO 40% Sentry Loop: leaves remaining spectrum unmonitored).
    - NO Shannon Entropy Filter (gets completely trapped by adversarial decoy jammers).
    - Random channel hops inside sub-band (triggers heavy VCO settling downtime).
    """

    def __init__(self, config: Optional[SkylockConfig] = None, seed: Optional[int] = 123):
        super().__init__(config)
        self.rng = np.random.default_rng(seed)
        num_sb = self.config.NUM_SUB_BANDS
        self.sub_band_rewards = np.zeros(num_sb, dtype=np.float64)
        self.sub_band_counts = np.zeros(num_sb, dtype=np.float64)
        self.current_sub_band = 1
        self._last_reward: float = 0.0

    def step(self, slot_start_us: float, incoming_pulses: List[PulseDescriptorWord]) -> ReceiverTelemetry:
        self.total_slots += 1
        num_sb = self.config.NUM_SUB_BANDS

        # Greedy sub-band choice: pick sub-band with highest empirical average
        # (with small epsilon exploration from config.PURE_AI_EPSILON)
        if self.rng.random() < self.config.PURE_AI_EPSILON or np.all(self.sub_band_rewards == 0):
            self.current_sub_band = int(self.rng.integers(1, num_sb + 1))
        else:
            averages = self.sub_band_rewards / np.maximum(1.0, self.sub_band_counts)
            self.current_sub_band = int(np.argmax(averages)) + 1

        # Greedy channel choice: if previously rewarded on this channel, exploit it greedily;
        # otherwise hop randomly inside sub-band (causing VCO settling lag)
        start_ch, end_ch = self.config.get_sub_band_channel_range(self.current_sub_band)
        if self._last_reward > 0.0 and start_ch <= self.receiver.current_channel <= end_ch:
            target_ch = self.receiver.current_channel
        else:
            target_ch = int(self.rng.integers(start_ch, end_ch + 1))

        # Retune LO: wide or erratic jumps incur heavy VCO settling lag
        vco_lag_us, lag_fraction = self.receiver.tune_to_channel(target_ch)
        effective_listen = 1.0 - lag_fraction

        # Pinhole Reception Gate
        intercepted, missed = self.receiver.attempt_pulse_intercept(
            incoming_pulses, slot_start_us, vco_lag_us
        )

        reward = 0.0
        if intercepted is not None and not intercepted.is_noise:
            self.total_intercepts += 1
            self.intercepted_pulses.append(intercepted)
            reward = 1.0  # Naive +1 reward without entropy decay

        self._last_reward = reward

        # Update greedy table
        arm_idx = self.current_sub_band - 1
        self.sub_band_counts[arm_idx] += 1.0
        self.sub_band_rewards[arm_idx] += reward

        return ReceiverTelemetry(
            slot_idx=self.total_slots,
            time_us=slot_start_us,
            channel=target_ch,
            sub_band=self.current_sub_band,
            operating_mode=OperatingMode.FOCUS,
            vco_lag_fraction=lag_fraction,
            effective_listen_fraction=effective_listen,
            intercepted_pdw=intercepted,
            shaped_reward=reward,
            confirmed_tracks_count=0,
            suppressed_decoys_count=0,
        )

    def reset(self) -> None:
        self.receiver.reset()
        self.sub_band_rewards.fill(0.0)
        self.sub_band_counts.fill(0.0)
        self.current_sub_band = 1
        self._last_reward = 0.0
        self.total_slots = 0
        self.total_intercepts = 0
        self.intercepted_pulses.clear()


class SkylockCognitiveScanner(BaseScanner):
    """
    Full 5-Stage SKYLOCK Cognitive Architecture.
    Combines Non-Stationary Bandit, 60/40 Dual-Loop, Shannon Entropy ECCM,
    SDIF PRI Synchronization, and Smooth Adjacent Tuning.
    """

    def __init__(
        self,
        bandit_type: BanditAlgorithmType = BanditAlgorithmType.DISCOUNTED_UCB,
        config: Optional[SkylockConfig] = None,
    ):
        super().__init__(config)
        self.engine = SkylockCognitiveEngine(bandit_type, self.config)

    def step(self, slot_start_us: float, incoming_pulses: List[PulseDescriptorWord]) -> ReceiverTelemetry:
        telemetry = self.engine.step(slot_start_us, incoming_pulses)
        self.total_slots += 1
        if telemetry.intercepted_pdw is not None and not telemetry.intercepted_pdw.is_noise:
            self.total_intercepts += 1
            self.intercepted_pulses.append(telemetry.intercepted_pdw)
        return telemetry

    def reset(self) -> None:
        self.engine.reset()
        self.total_slots = 0
        self.total_intercepts = 0
        self.intercepted_pulses.clear()
