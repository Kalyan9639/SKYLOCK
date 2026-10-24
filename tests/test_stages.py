"""
Unit Tests for Stages 1 through 5 of the SKYLOCK Cognitive EW Pipeline.
"""

import pytest
import numpy as np

from skylock.config import SkylockConfig
from skylock.stages import (
    CircularAoADeinterleaver,
    DiscountedThompsonSamplingBandit,
    DiscountedUCBBandit,
    DualLoopScheduler,
    SDIFPRITracker,
    ShannonEntropyFilter,
    SlidingWindowUCBBandit,
    SmoothAdjacentTuner,
    SubBandBanditEngine,
)
from skylock.types import BanditAlgorithmType, OperatingMode, PulseDescriptorWord


def test_stage1_aoa_circular_wrap_around():
    """Validates that 359.5 deg and 0.5 deg cluster into the same emitter track."""
    deinterleaver = CircularAoADeinterleaver()

    p1 = PulseDescriptorWord(toa_us=100.0, freq_mhz=9000.0, freq_ch=180, aoa_deg=359.5, pulse_width_us=2.0, snr_db=15.0, amplitude_dbm=-40.0)
    p2 = PulseDescriptorWord(toa_us=200.0, freq_mhz=9000.0, freq_ch=180, aoa_deg=0.5, pulse_width_us=2.0, snr_db=15.0, amplitude_dbm=-40.0)
    p3 = PulseDescriptorWord(toa_us=300.0, freq_mhz=3000.0, freq_ch=60, aoa_deg=180.0, pulse_width_us=2.0, snr_db=15.0, amplitude_dbm=-40.0)

    t1 = deinterleaver.process_pulse(p1)
    t2 = deinterleaver.process_pulse(p2)
    t3 = deinterleaver.process_pulse(p3)

    # p1 and p2 are only 1 degree apart across the 0/360 boundary: must share track
    assert t1 == t2
    # p3 is at 180 degrees: distinct track
    assert t3 != t1
    assert len(deinterleaver.tracks) == 2


def test_stage2_discounted_ucb_learning():
    bandit = DiscountedUCBBandit()

    # Simulate closed-loop interaction over 80 steps where Sub-Band 10 gives reward 1.0
    for _ in range(80):
        arm, _, _, _ = bandit.select_arm()
        reward = 1.0 if arm == 10 else 0.0
        bandit.update(arm_1_indexed=arm, reward=reward)

    # Sub-Band 10 should have highest empirical mean and be chosen
    best_arm, scores, means, exploration = bandit.select_arm()
    assert best_arm == 10
    assert means[9] > means[0]


def test_stage2_all_three_bandits_instantiate():
    for algo_type in [
        BanditAlgorithmType.DISCOUNTED_UCB,
        BanditAlgorithmType.SLIDING_WINDOW_UCB,
        BanditAlgorithmType.DISCOUNTED_THOMPSON_SAMPLING,
    ]:
        engine = SubBandBanditEngine(algo_type)
        best_arm, scores, _, _ = engine.select_sub_band()
        assert 1 <= best_arm <= 18
        assert len(scores) == 18
        engine.update_sub_band(best_arm, 1.0)


def test_stage3_shannon_entropy_decoy_suppression():
    entropy_flt = ShannonEntropyFilter()

    # 1. Simulate repetitive Decoy Jammer on single channel (Ch 110, Sub-Band 6)
    for _ in range(25):
        entropy, mult, is_decoy = entropy_flt.register_hit(channel=110)

    # Single-channel distribution has zero Shannon entropy
    assert entropy == pytest.approx(0.0, abs=1e-3)
    assert is_decoy is True
    # Reward multiplier drops by ~95%
    assert mult == pytest.approx(0.05, abs=0.01)

    # 2. Simulate frequency-agile radar hopping uniformly across Sub-Band 10 (Ch 181..200)
    for ch in range(181, 201):
        entropy, mult, is_decoy = entropy_flt.register_hit(channel=ch)

    # Dispersed distribution has high Shannon entropy
    assert entropy > 0.80
    assert is_decoy is False
    assert mult == 1.0


def test_stage3_pri_sdif_tracking():
    pri_tracker = SDIFPRITracker()
    track_id = 1
    true_pri_us = 1000.0

    # Feed pulses spaced by 1000 us
    for k in range(10):
        t = 1000.0 + k * true_pri_us
        pri_tracker.register_pulse(track_id, t)

    est_pri = pri_tracker.get_estimated_pri(track_id)
    assert est_pri is not None
    assert est_pri == pytest.approx(true_pri_us, abs=5.0)


def test_stage4_dual_loop_ratio_and_bound():
    scheduler = DualLoopScheduler()
    # Run 5 full 40-slot frames (200 slots)
    modes = [scheduler.step() for _ in range(200)]

    focus_count = sum(1 for m in modes if m == OperatingMode.FOCUS)
    sentry_count = sum(1 for m in modes if m == OperatingMode.SENTRY)

    assert focus_count == 120  # 60% of 200
    assert sentry_count == 80   # 40% of 200
    # Worst case blind time = 900 slots * 250 us = 225,000 us = 225 ms
    assert scheduler.get_worst_case_blind_time_us() == 225000.0


def test_stage5_smooth_boustrophedon_sweep():
    """Verifies that every single step inside a locked sub-band is adjacent (|delta_c| = 1)."""
    tuner = SmoothAdjacentTuner()
    sub_band = 10  # Channels 181 to 200

    prev_ch = tuner.get_next_channel(OperatingMode.FOCUS, sub_band)
    for _ in range(38):
        next_ch = tuner.get_next_channel(OperatingMode.FOCUS, sub_band)
        step = abs(next_ch - prev_ch)
        assert step == 1, f"Tuning step was {step}, expected 1! prev={prev_ch}, next={next_ch}"
        assert 181 <= next_ch <= 200
        prev_ch = next_ch
