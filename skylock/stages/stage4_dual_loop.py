"""
Stage 4: Certifiable 60/40 Dual-Loop Time-Slot Scheduler.
Partitions receiver dwell time into 60% cognitive focus (Bandit sub-band)
and 40% deterministic sentry sweep (full 360-channel patrol), guaranteeing
bounded worst-case pop-up threat detection latency under avionics certification rules.
"""

from typing import Optional, Tuple
from ..config import SkylockConfig
from ..types import OperatingMode


class DualLoopScheduler:
    """
    Time-division multiplexer enforcing the 60/40 Focus/Sentry cycle.
    """

    def __init__(self, config: Optional[SkylockConfig] = None):
        self.config = config or SkylockConfig()
        self.current_slot: int = 0
        self.focus_slots_executed: int = 0
        self.sentry_slots_executed: int = 0

    def step(self) -> OperatingMode:
        """
        Advances the avionic slot clock and determines whether the upcoming
        slot is allocated to the Cognitive FOCUS Loop (60%) or SENTRY Loop (40%).

        Returns:
            OperatingMode.FOCUS or OperatingMode.SENTRY
        """
        slot_in_frame = self.current_slot % self.config.FRAME_SIZE_SLOTS
        self.current_slot += 1

        if slot_in_frame < self.config.FOCUS_SLOTS_PER_FRAME:
            mode = OperatingMode.FOCUS
            self.focus_slots_executed += 1
        else:
            mode = OperatingMode.SENTRY
            self.sentry_slots_executed += 1

        return mode

    def get_worst_case_blind_time_us(self) -> float:
        """
        Returns the theoretical upper bound on time required for the 40% Sentry
        patrol to visit all 360 channels sequentially without interruption.
        T_max = (360 / 0.40) * T_slot
        """
        sentry_duty_cycle = self.config.SENTRY_SLOTS_PER_FRAME / float(self.config.FRAME_SIZE_SLOTS)
        return (self.config.TOTAL_CHANNELS / sentry_duty_cycle) * self.config.SLOT_DURATION_US

    @property
    def empirical_focus_ratio(self) -> float:
        total = self.focus_slots_executed + self.sentry_slots_executed
        return (self.focus_slots_executed / total) if total > 0 else 0.60

    @property
    def empirical_sentry_ratio(self) -> float:
        total = self.focus_slots_executed + self.sentry_slots_executed
        return (self.sentry_slots_executed / total) if total > 0 else 0.40

    def reset(self) -> None:
        self.current_slot = 0
        self.focus_slots_executed = 0
        self.sentry_slots_executed = 0
