"""
Tests for IEEE Std 521 Band Mappings, Config Geometry, and Non-Default Parameter Scaling.
"""

import pytest
from skylock.config import SkylockConfig
from skylock.benchmark import run_mission_benchmark
from skylock.scanners import SkylockCognitiveScanner, UnconstrainedPureAIScanner
from skylock.types import BanditAlgorithmType


def test_channel_to_sub_band_mapping():
    cfg = SkylockConfig()
    # Check boundaries
    assert cfg.channel_to_sub_band(1) == 1
    assert cfg.channel_to_sub_band(20) == 1
    assert cfg.channel_to_sub_band(21) == 2
    assert cfg.channel_to_sub_band(40) == 2
    assert cfg.channel_to_sub_band(41) == 3   # S-Band start
    assert cfg.channel_to_sub_band(80) == 4   # S-Band end
    assert cfg.channel_to_sub_band(81) == 5   # C-Band start
    assert cfg.channel_to_sub_band(160) == 8  # C-Band end
    assert cfg.channel_to_sub_band(161) == 9  # X-Band start
    assert cfg.channel_to_sub_band(240) == 12 # X-Band end
    assert cfg.channel_to_sub_band(241) == 13 # Ku-Band start
    assert cfg.channel_to_sub_band(360) == 18 # Ku-Band end


def test_sub_band_channel_ranges():
    cfg = SkylockConfig()
    for b in range(1, 19):
        start_ch, end_ch = cfg.get_sub_band_channel_range(b)
        assert start_ch == 20 * (b - 1) + 1
        assert end_ch == 20 * b
        assert (end_ch - start_ch + 1) == 20


def test_frequency_channel_bijectivity():
    cfg = SkylockConfig()
    for ch in [1, 50, 100, 185, 250, 360]:
        f_mhz = cfg.channel_to_frequency_mhz(ch)
        mapped_ch = cfg.frequency_mhz_to_channel(f_mhz)
        assert mapped_ch == ch


def test_invalid_channel_bounds():
    cfg = SkylockConfig()
    with pytest.raises(ValueError):
        cfg.channel_to_sub_band(0)
    with pytest.raises(ValueError):
        cfg.channel_to_sub_band(361)


def test_inconsistent_config_validation():
    with pytest.raises(ValueError, match="Inconsistent spectrum geometry"):
        SkylockConfig(TOTAL_CHANNELS=500, NUM_SUB_BANDS=18, CHANNELS_PER_SUB_BAND=20)

    with pytest.raises(ValueError, match="Inconsistent frame schedule"):
        SkylockConfig(FRAME_SIZE_SLOTS=40, FOCUS_SLOTS_PER_FRAME=30, SENTRY_SLOTS_PER_FRAME=20)


def test_non_default_custom_spectrum_geometry_end_to_end():
    """
    Verifies that changing SkylockConfig to a completely custom geometry
    (720 channels, 24 sub-bands, 30 channels/sub-band, 25 MHz channel width,
    50-slot frame with 70/30 split) propagates through all 5 stages,
    environment generator, and benchmark suite without any hardcoded limits.
    """
    custom_cfg = SkylockConfig(
        TOTAL_CHANNELS=720,
        CHANNEL_BANDWIDTH_MHZ=25.0,
        NUM_SUB_BANDS=24,
        CHANNELS_PER_SUB_BAND=30,
        SLOT_DURATION_US=200.0,
        FRAME_SIZE_SLOTS=50,
        FOCUS_SLOTS_PER_FRAME=35,
        SENTRY_SLOTS_PER_FRAME=15,
    )

    assert custom_cfg.TOTAL_BANDWIDTH_MHZ == 18000.0
    assert custom_cfg.SUB_BAND_BANDWIDTH_MHZ == 750.0
    assert custom_cfg.channel_to_sub_band(720) == 24
    assert custom_cfg.get_sub_band_channel_range(24) == (691, 720)

    scanner = SkylockCognitiveScanner(BanditAlgorithmType.DISCOUNTED_UCB, config=custom_cfg)
    pure_ai = UnconstrainedPureAIScanner(config=custom_cfg, seed=42)

    # In a 24-sub-band system, 500 ms provides 2500 slots (50 frames) to systematically
    # explore across all 24 sub-bands and intercept agile radar threats
    metrics = run_mission_benchmark(
        scanner, "Custom 720-ch SKYLOCK", duration_ms=500.0, seed=42, config=custom_cfg
    )
    ai_metrics = run_mission_benchmark(
        pure_ai, "Custom 720-ch Pure AI", duration_ms=500.0, seed=42, config=custom_cfg
    )

    assert metrics.total_slots == 2500
    assert metrics.total_emitted_pulses > 0
    assert metrics.total_intercepted_pulses > 0
    assert ai_metrics.total_slots == 2500
