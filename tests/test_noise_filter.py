"""
Tests for Noise, Clutter, and False-Alarm Filtering.
Verifies that random noise is safely rejected while legitimate radar pulse trains
are 100% preserved without data loss.
"""

import pytest
from skylock.config import SkylockConfig
from skylock.noise_filter import NoiseAndFalseAlarmFilter
from skylock.types import PulseDescriptorWord


def test_cfar_snr_gating():
    flt = NoiseAndFalseAlarmFilter()
    # Pulse with 3 dB SNR (below 6 dB CFAR threshold)
    noise_pdw = PulseDescriptorWord(
        toa_us=100.0,
        freq_mhz=9000.0,
        freq_ch=180,
        aoa_deg=45.0,
        pulse_width_us=2.0,
        snr_db=3.0,
        amplitude_dbm=-80.0,
    )
    is_valid, confirmed = flt.process_pulse(noise_pdw)
    assert not is_valid
    assert confirmed is None
    assert flt.filtered_noise_count == 1


def test_pulse_width_gating():
    flt = NoiseAndFalseAlarmFilter()
    # Sub-nanosecond spike (0.02 us)
    spike_pdw = PulseDescriptorWord(
        toa_us=100.0,
        freq_mhz=9000.0,
        freq_ch=180,
        aoa_deg=45.0,
        pulse_width_us=0.02,
        snr_db=15.0,
        amplitude_dbm=-50.0,
    )
    is_valid, confirmed = flt.process_pulse(spike_pdw)
    assert not is_valid
    assert confirmed is None


def test_m_of_n_preservation_of_radar_pulse_train():
    """
    Verifies that pulses are NOT discarded prematurely while tentative,
    and all historical pulses are recovered when M-of-N confirmation occurs.
    """
    flt = NoiseAndFalseAlarmFilter()

    p1 = PulseDescriptorWord(toa_us=1000.0, freq_mhz=9200.0, freq_ch=184, aoa_deg=60.0, pulse_width_us=2.5, snr_db=18.0, amplitude_dbm=-40.0)
    p2 = PulseDescriptorWord(toa_us=2000.0, freq_mhz=9250.0, freq_ch=185, aoa_deg=60.2, pulse_width_us=2.5, snr_db=18.5, amplitude_dbm=-40.0)
    p3 = PulseDescriptorWord(toa_us=3000.0, freq_mhz=9150.0, freq_ch=183, aoa_deg=59.8, pulse_width_us=2.5, snr_db=17.8, amplitude_dbm=-40.0)
    p4 = PulseDescriptorWord(toa_us=4000.0, freq_mhz=9300.0, freq_ch=186, aoa_deg=60.1, pulse_width_us=2.5, snr_db=18.2, amplitude_dbm=-40.0)

    # Pulse 1: Valid, held tentatively in buffer
    v1, c1 = flt.process_pulse(p1)
    assert v1 is True
    assert c1 is None

    # Pulse 2: Valid, held tentatively in buffer
    v2, c2 = flt.process_pulse(p2)
    assert v2 is True
    assert c2 is None

    # Pulse 3: Reaches M=3 threshold! All 3 accumulated pulses returned
    v3, c3 = flt.process_pulse(p3)
    assert v3 is True
    assert c3 is not None
    assert len(c3) == 3
    assert c3[0].toa_us == 1000.0
    assert c3[1].toa_us == 2000.0
    assert c3[2].toa_us == 3000.0

    # Pulse 4: Track is already confirmed, passed through immediately
    v4, c4 = flt.process_pulse(p4)
    assert v4 is True
    assert c4 is not None
    assert len(c4) == 1
    assert c4[0].toa_us == 4000.0


def test_circular_distance():
    flt = NoiseAndFalseAlarmFilter()
    assert flt.circular_distance_deg(1.0, 359.0) == pytest.approx(2.0)
    assert flt.circular_distance_deg(359.0, 1.0) == pytest.approx(2.0)
    assert flt.circular_distance_deg(180.0, 180.0) == 0.0
    assert flt.circular_distance_deg(0.0, 180.0) == 180.0
