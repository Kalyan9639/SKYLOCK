"""
Integration tests for closed-loop SKYLOCK Cognitive Engine and Scanners.
"""

import pytest
from skylock.config import SkylockConfig
from skylock.engine import SkylockCognitiveEngine
from skylock.environment import TacticalRFEnvironment
from skylock.scanners import (
    SkylockCognitiveScanner,
    TraditionalRoundRobinScanner,
    UnconstrainedPureAIScanner,
)
from skylock.types import BanditAlgorithmType, OperatingMode


def test_engine_closed_loop_execution():
    cfg = SkylockConfig()
    env = TacticalRFEnvironment(cfg, seed=99)
    engine = SkylockCognitiveEngine(BanditAlgorithmType.DISCOUNTED_UCB, cfg)

    # Run 50 slots
    for slot_idx in range(50):
        t_us = slot_idx * cfg.SLOT_DURATION_US
        pulses = env.generate_pulses_for_slot(t_us, cfg.SLOT_DURATION_US)
        telemetry = engine.step(t_us, pulses)
        assert telemetry.slot_idx == slot_idx + 1
        assert 1 <= telemetry.channel <= 360
        assert 1 <= telemetry.sub_band <= 18
        assert telemetry.operating_mode in [OperatingMode.FOCUS, OperatingMode.SENTRY]


def test_comparative_scanners_run_without_errors():
    cfg = SkylockConfig()
    env = TacticalRFEnvironment(cfg, seed=123)

    rr = TraditionalRoundRobinScanner(cfg)
    pure_ai = UnconstrainedPureAIScanner(cfg, seed=123)
    skylock = SkylockCognitiveScanner(BanditAlgorithmType.DISCOUNTED_UCB, cfg)

    for slot_idx in range(30):
        t_us = slot_idx * cfg.SLOT_DURATION_US
        pulses = env.generate_pulses_for_slot(t_us, cfg.SLOT_DURATION_US)
        t_rr = rr.step(t_us, pulses)
        t_ai = pure_ai.step(t_us, pulses)
        t_sky = skylock.step(t_us, pulses)

        assert t_rr.channel == (slot_idx % 360) + 1
        assert 1 <= t_ai.channel <= 360
        assert 1 <= t_sky.channel <= 360
