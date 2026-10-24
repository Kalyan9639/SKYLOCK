"""
Tests for Physical Digital Receiver Front-End and VCO Settling Dynamics.
"""

import pytest
from skylock.config import SkylockConfig
from skylock.receiver_hw import PhysicalReceiverHardware
from skylock.types import PulseDescriptorWord


def test_vco_settling_step_dynamics():
    hw = PhysicalReceiverHardware(initial_channel=100)

    # 1. Zero jump (dwell on same channel)
    lag_us, frac = hw.compute_vco_settling_lag(100)
    assert lag_us == 0.0
    assert frac == 0.0

    # 2. Smooth adjacent step (|delta_c| = 1)
    lag_us, frac = hw.compute_vco_settling_lag(101)
    assert frac == pytest.approx(0.15)
    assert lag_us == pytest.approx(0.15 * 250.0)

    # 3. Wide jump (|delta_c| = 100)
    lag_us_wide, frac_wide = hw.compute_vco_settling_lag(200)
    assert frac_wide > frac
    assert frac_wide <= 0.65


def test_pinhole_reception_gate():
    hw = PhysicalReceiverHardware(initial_channel=185)
    slot_start_us = 1000.0
    vco_lag_us = 37.5  # 15% settling time

    # Pulse on different channel (Ch 186): should be missed due to pinhole
    p_wrong_ch = PulseDescriptorWord(toa_us=1050.0, freq_mhz=9300.0, freq_ch=186, aoa_deg=45.0, pulse_width_us=2.0, snr_db=15.0, amplitude_dbm=-40.0)
    inter, missed = hw.attempt_pulse_intercept([p_wrong_ch], slot_start_us, vco_lag_us)
    assert inter is None
    assert len(missed) == 1

    # Pulse on correct channel but arriving while VCO is settling (toa = 1020 us < 1037.5 us)
    p_during_settling = PulseDescriptorWord(toa_us=1020.0, freq_mhz=9250.0, freq_ch=185, aoa_deg=45.0, pulse_width_us=2.0, snr_db=15.0, amplitude_dbm=-40.0)
    inter, missed = hw.attempt_pulse_intercept([p_during_settling], slot_start_us, vco_lag_us)
    assert inter is None
    assert len(missed) == 1

    # Pulse on correct channel arriving after VCO has settled (toa = 1100 us)
    p_settled = PulseDescriptorWord(toa_us=1100.0, freq_mhz=9250.0, freq_ch=185, aoa_deg=45.0, pulse_width_us=2.0, snr_db=15.0, amplitude_dbm=-40.0)
    inter, missed = hw.attempt_pulse_intercept([p_settled], slot_start_us, vco_lag_us)
    assert inter is not None
    assert inter.toa_us == 1100.0
    assert len(missed) == 0
