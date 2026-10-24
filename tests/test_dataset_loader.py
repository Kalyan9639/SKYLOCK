"""
Tests for External & Hugging Face PDW Dataset Loader and Closed-Loop Replay Environment.
"""

from pathlib import Path
from skylock.benchmark import run_mission_benchmark
from skylock.config import SkylockConfig
from skylock.dataset_loader import (
    PDWDatasetReplayEnvironment,
    export_environment_to_csv,
    parse_pdw_record,
)
from skylock.environment import TacticalRFEnvironment
from skylock.scanners import SkylockCognitiveScanner
from skylock.types import BanditAlgorithmType


def test_parse_pdw_record_formats():
    cfg = SkylockConfig()

    # 1. Turing Synthetic Radar Dataset (TSRD) style record
    tsrd_row = {
        "ToA": 1250.0,
        "RF": 9425.0,  # X-Band MHz -> channel 189
        "PW": 2.5,
        "AoA": 215.0,
        "Amplitude": 22.0,  # Positive dB SNR
        "label": "X_BAND_RADAR_1",
    }
    pdw = parse_pdw_record(tsrd_row, cfg)
    assert pdw.toa_us == 1250.0
    assert pdw.freq_mhz == 9425.0
    assert pdw.freq_ch == 189
    assert pdw.pulse_width_us == 2.5
    assert pdw.aoa_deg == 215.0
    assert pdw.snr_db == 22.0
    assert pdw.emitter_id == "X_BAND_RADAR_1"
    assert not pdw.is_noise

    # 2. GHz + millisecond style record
    ghz_row = {
        "time_ms": 5.5,
        "freq_ghz": 14.225,
        "pw_us": 0.8,
        "bearing_deg": 315.0,
        "power_dbm": -32.0,
        "emitter_id": "KU_SEEKER",
    }
    pdw2 = parse_pdw_record(ghz_row, cfg)
    assert pdw2.toa_us == 5500.0
    assert abs(pdw2.freq_mhz - 14225.0) < 1e-6
    assert pdw2.freq_ch == 285
    assert pdw2.snr_db == -32.0 - cfg.DEFAULT_NOISE_FLOOR_DBM


def test_huggingface_tsrd_columnar_replay():
    """
    Simulates loading a columnar episode from Hugging Face's
    alan-turing-institute/turing-synthetic-radar-dataset and running SKYLOCK on it.
    Target is an agile radar in X-Band (sub-band 10) emitting coherent processing interval
    (CPI) bursts across frequency channels.
    """
    cfg = SkylockConfig()
    num_bursts = 60
    pulses_per_burst = 8
    pri_us = 300.0
    channels = [183, 185, 188, 192, 185, 183]

    all_toas, all_rfs, all_pws, all_aoas, all_amps, all_labels = [], [], [], [], [], []
    current_t = 100.0

    for b in range(num_bursts):
        ch = channels[b % len(channels)]
        rf = cfg.channel_to_frequency_mhz(ch)
        for _ in range(pulses_per_burst):
            all_toas.append(current_t)
            all_rfs.append(rf)
            all_pws.append(2.0)
            all_aoas.append(180.0)
            all_amps.append(24.0)
            all_labels.append("TSRD_AGILE_RADAR")
            current_t += pri_us
        current_t += 1000.0

    tsrd_sample = {
        "ToA": all_toas,
        "RF": all_rfs,
        "PW": all_pws,
        "AoA": all_aoas,
        "Amplitude": all_amps,
        "label": all_labels,
    }

    replay_env = PDWDatasetReplayEnvironment.from_huggingface_tsrd(tsrd_sample, config=cfg)
    assert len(replay_env.pulses) > 0
    assert "TSRD_AGILE_RADAR" in replay_env.hostile_emitter_ids

    scanner = SkylockCognitiveScanner(BanditAlgorithmType.DISCOUNTED_UCB, config=cfg)
    metrics = run_mission_benchmark(
        scanner,
        "SKYLOCK on HuggingFace TSRD",
        duration_ms=200.0,
        config=cfg,
        environment=replay_env,
    )
    assert metrics.total_emitted_pulses > 100
    assert metrics.total_intercepted_pulses > 0


def test_csv_export_and_replay_roundtrip(tmp_path: Path):
    """
    Verifies exporting TacticalRFEnvironment to CSV and replaying it via PDWDatasetReplayEnvironment.
    """
    cfg = SkylockConfig()
    env = TacticalRFEnvironment(cfg, seed=99)
    csv_file = tmp_path / "dummy_mission_pdws.csv"

    written_count = export_environment_to_csv(env, csv_file, duration_ms=200.0)
    assert written_count > 500
    assert csv_file.exists()

    loaded_env = PDWDatasetReplayEnvironment.from_csv(csv_file, config=cfg)
    assert len(loaded_env.pulses) == written_count
    assert "X-FIGHTER-FIRE-CTRL" in loaded_env.hostile_emitter_ids
    assert 6 in loaded_env.decoy_sub_bands

    scanner = SkylockCognitiveScanner(BanditAlgorithmType.DISCOUNTED_UCB, config=cfg)
    metrics = run_mission_benchmark(
        scanner,
        "SKYLOCK CSV Replay",
        duration_ms=200.0,
        config=cfg,
        environment=loaded_env,
    )
    assert metrics.total_intercepted_pulses > 0
    assert metrics.overall_intercept_rate > 5.0
