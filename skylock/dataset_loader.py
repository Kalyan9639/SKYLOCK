"""
External & Hugging Face PDW Dataset Loader and Closed-Loop Replay Environment.
Supports:
1. Hugging Face Turing Synthetic Radar Dataset (TSRD: alan-turing-institute/turing-synthetic-radar-dataset)
2. Custom CSV / JSON / Pandas DataFrame / Python Dict PDW logs
3. Exporting TacticalRFEnvironment episodes to standard CSV/JSON files for offline verification

Crucial Architectural Note on Evaluating Active Scanners with Static Datasets:
A static PDW file represents the omniscient "Stare-Mode" RF environment (all pulses arriving
at the aircraft antenna across 0-18 GHz). To evaluate an active scanning receiver like SKYLOCK,
PDWDatasetReplayEnvironment slices the chronological dataset into discrete time slots [t, t + dt]
and feeds them into the receiver's Physical Pinhole Reception Gate, so only pulses on the
scanner's actively tuned channel (after VCO settling) are intercepted.
"""

import bisect
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Union

from .config import SkylockConfig
from .environment import TacticalRFEnvironment
from .types import PulseDescriptorWord


@dataclass
class DatasetEmitterSummary:
    """Inferred metadata for an emitter present in an external PDW dataset."""
    emitter_id: str
    sub_band_id: int
    start_time_us: float
    is_decoy: bool
    pulse_count: int
    unique_channels: int


def _extract_first(record: Dict[str, Any], keys: Sequence[str], default: Any = None) -> Any:
    for k in keys:
        if k in record and record[k] is not None and record[k] != "":
            return record[k]
    return default


def parse_pdw_record(
    record: Dict[str, Any],
    config: Optional[SkylockConfig] = None,
) -> PulseDescriptorWord:
    """
    Parses a single dictionary/row from a CSV, JSON, Pandas DataFrame, or Hugging Face dataset
    into a validated PulseDescriptorWord.

    Supports both SKYLOCK native column names and NATO / Turing Synthetic Radar Dataset (TSRD)
    column conventions (ToA, RF, PW, AoA, Amplitude, label/emitter_id).
    """
    cfg = config or SkylockConfig()

    # 1. Time of Arrival (convert to microseconds if given in ms or seconds)
    raw_toa_us = _extract_first(record, ("toa_us", "ToA", "toa", "TOA", "time_us"))
    if raw_toa_us is not None:
        toa_us = float(raw_toa_us)
    elif _extract_first(record, ("toa_ms", "time_ms")) is not None:
        toa_us = float(_extract_first(record, ("toa_ms", "time_ms"))) * 1000.0
    elif _extract_first(record, ("toa_s", "time_s", "timestamp")) is not None:
        toa_us = float(_extract_first(record, ("toa_s", "time_s", "timestamp"))) * 1_000_000.0
    else:
        raise ValueError(f"PDW record missing Time of Arrival (toa_us / ToA): {record}")

    # 2. Carrier Frequency (MHz) and Discrete Channel Index (1 .. TOTAL_CHANNELS)
    raw_freq_mhz = _extract_first(record, ("freq_mhz", "RF", "rf", "freq", "frequency_mhz"))
    raw_freq_ghz = _extract_first(record, ("freq_ghz", "rf_ghz", "frequency_ghz"))
    raw_freq_ch = _extract_first(record, ("freq_ch", "channel", "ch"))

    if raw_freq_mhz is not None:
        freq_mhz = float(raw_freq_mhz)
    elif raw_freq_ghz is not None:
        freq_mhz = float(raw_freq_ghz) * 1000.0
    elif raw_freq_ch is not None:
        freq_mhz = cfg.channel_to_frequency_mhz(int(raw_freq_ch))
    else:
        raise ValueError(f"PDW record missing Frequency (freq_mhz / RF / freq_ch): {record}")

    if raw_freq_ch is not None:
        freq_ch = max(1, min(cfg.TOTAL_CHANNELS, int(raw_freq_ch)))
    else:
        freq_ch = cfg.frequency_mhz_to_channel(freq_mhz)

    # 3. Angle of Arrival (Degrees in [0, 360))
    raw_aoa = _extract_first(record, ("aoa_deg", "AoA", "aoa", "DOA", "doa", "bearing_deg"), default=0.0)
    aoa_deg = float(raw_aoa) % 360.0

    # 4. Pulse Width (Microseconds)
    raw_pw = _extract_first(record, ("pulse_width_us", "PW", "pw", "pw_us", "pulse_width"), default=1.0)
    pulse_width_us = float(raw_pw)

    # 5. Amplitude (dBm / dB) and SNR (dB)
    raw_amp = _extract_first(record, ("amplitude_dbm", "Amplitude", "amplitude", "amp_db", "power_dbm"))
    raw_snr = _extract_first(record, ("snr_db", "SNR", "snr"))

    if raw_amp is not None and raw_snr is not None:
        amplitude_dbm = float(raw_amp)
        snr_db = float(raw_snr)
    elif raw_amp is not None and raw_snr is None:
        amp_val = float(raw_amp)
        # In TSRD, Amplitude is often given in dB SNR directly (positive) or dBm (negative)
        if amp_val < 0.0:
            amplitude_dbm = amp_val
            snr_db = amp_val - cfg.DEFAULT_NOISE_FLOOR_DBM
        else:
            snr_db = amp_val
            amplitude_dbm = cfg.DEFAULT_NOISE_FLOOR_DBM + snr_db
    elif raw_snr is not None and raw_amp is None:
        snr_db = float(raw_snr)
        amplitude_dbm = cfg.DEFAULT_NOISE_FLOOR_DBM + snr_db
    else:
        amplitude_dbm = -40.0
        snr_db = 20.0

    # 6. Ground-Truth Metadata (Optional, used only for benchmark scoring, never by AI)
    raw_emitter = _extract_first(
        record, ("emitter_id", "label", "emitter", "source_id", "target_id"), default="EXTERNAL_EMITTER"
    )
    emitter_id = str(raw_emitter)

    raw_is_noise = _extract_first(record, ("is_noise", "noise", "clutter"), default=False)
    if isinstance(raw_is_noise, str):
        is_noise = raw_is_noise.strip().lower() in ("true", "1", "yes", "noise", "clutter")
    else:
        is_noise = bool(raw_is_noise)

    if emitter_id.upper() in ("NOISE", "NOISE-CLUTTER", "CLUTTER", "-1", "NONE"):
        is_noise = True

    raw_burst = _extract_first(record, ("burst_id", "cpi_id", "dwell_id"), default=0)
    burst_id = int(raw_burst)

    return PulseDescriptorWord(
        toa_us=toa_us,
        freq_mhz=freq_mhz,
        freq_ch=freq_ch,
        aoa_deg=aoa_deg,
        pulse_width_us=pulse_width_us,
        snr_db=snr_db,
        amplitude_dbm=amplitude_dbm,
        emitter_id=emitter_id,
        burst_id=burst_id,
        is_noise=is_noise,
    )


class PDWDatasetReplayEnvironment:
    """
    Replays an external or Hugging Face PDW dataset chronologically through
    discrete avionic time slots [slot_start_us, slot_start_us + slot_duration_us].
    Drop-in compatible with TacticalRFEnvironment for benchmarking and verification.
    """

    def __init__(
        self,
        pulses: Iterable[PulseDescriptorWord],
        config: Optional[SkylockConfig] = None,
        normalize_start_time: bool = True,
        decoy_emitter_ids: Optional[Set[str]] = None,
    ):
        self.config = config or SkylockConfig()
        sorted_pulses = sorted(list(pulses), key=lambda p: p.toa_us)

        if normalize_start_time and len(sorted_pulses) > 0 and sorted_pulses[0].toa_us > 0.0:
            t0 = sorted_pulses[0].toa_us
            t0_offset = t0 % self.config.SLOT_DURATION_US
            for p in sorted_pulses:
                p.toa_us = p.toa_us - t0 + t0_offset

        # Auto-assign CPI burst_id if dataset records did not provide burst_id (all 0)
        self._assign_missing_burst_ids(sorted_pulses)

        self.pulses: List[PulseDescriptorWord] = sorted_pulses
        self._toa_index: List[float] = [p.toa_us for p in self.pulses]

        # Analyze emitters in dataset for benchmark reporting
        self.emitters: List[DatasetEmitterSummary] = self._summarize_emitters(decoy_emitter_ids)

    def _assign_missing_burst_ids(self, sorted_pulses: List[PulseDescriptorWord]) -> None:
        """Infers Coherent Processing Interval (CPI) burst IDs when dataset only provides raw pulses."""
        if not sorted_pulses:
            return
        if any(p.burst_id > 0 for p in sorted_pulses if not p.is_noise):
            return

        last_ch_by_emitter: Dict[str, int] = {}
        burst_counter_by_emitter: Dict[str, int] = {}
        pulses_in_current_burst: Dict[str, int] = {}

        for p in sorted_pulses:
            if p.is_noise:
                continue
            eid = p.emitter_id
            prev_ch = last_ch_by_emitter.get(eid)
            count = pulses_in_current_burst.get(eid, 0)
            # New burst when frequency channel hops or every 20 pulses on fixed-frequency radar
            if prev_ch is None or prev_ch != p.freq_ch or count >= 20:
                burst_counter_by_emitter[eid] = burst_counter_by_emitter.get(eid, 0) + 1
                last_ch_by_emitter[eid] = p.freq_ch
                pulses_in_current_burst[eid] = 1
            else:
                pulses_in_current_burst[eid] = count + 1
            p.burst_id = burst_counter_by_emitter[eid]

    def _summarize_emitters(
        self, explicit_decoys: Optional[Set[str]] = None
    ) -> List[DatasetEmitterSummary]:
        by_emitter: Dict[str, List[PulseDescriptorWord]] = {}
        for p in self.pulses:
            if not p.is_noise:
                by_emitter.setdefault(p.emitter_id, []).append(p)

        summaries: List[DatasetEmitterSummary] = []
        for eid, plist in by_emitter.items():
            channels = {p.freq_ch for p in plist}
            sub_bands = [self.config.channel_to_sub_band(p.freq_ch) for p in plist]
            primary_sb = max(set(sub_bands), key=sub_bands.count)
            start_t = min(p.toa_us for p in plist)

            if explicit_decoys is not None:
                is_decoy = eid in explicit_decoys
            else:
                is_decoy = "DECOY" in eid.upper() or "JAMMER" in eid.upper()

            summaries.append(
                DatasetEmitterSummary(
                    emitter_id=eid,
                    sub_band_id=primary_sb,
                    start_time_us=start_t,
                    is_decoy=is_decoy,
                    pulse_count=len(plist),
                    unique_channels=len(channels),
                )
            )
        return summaries

    @property
    def hostile_emitter_ids(self) -> Set[str]:
        return {e.emitter_id for e in self.emitters if not e.is_decoy}

    @property
    def decoy_sub_bands(self) -> Set[int]:
        return {e.sub_band_id for e in self.emitters if e.is_decoy}

    @property
    def duration_ms(self) -> float:
        if not self._toa_index:
            return 0.0
        return (self._toa_index[-1] - self._toa_index[0]) / 1000.0

    def generate_pulses_for_slot(
        self, slot_start_us: float, slot_duration_us: float
    ) -> List[PulseDescriptorWord]:
        """
        Returns all dataset pulses whose Time of Arrival falls in [slot_start_us, slot_start_us + slot_duration_us]
        in O(log N) time via binary search.
        """
        slot_end_us = slot_start_us + slot_duration_us
        left_idx = bisect.bisect_left(self._toa_index, slot_start_us)
        right_idx = bisect.bisect_right(self._toa_index, slot_end_us)
        return self.pulses[left_idx:right_idx]

    def reset(self, seed: Optional[int] = None) -> None:
        pass

    @classmethod
    def from_records(
        cls,
        records: Iterable[Dict[str, Any]],
        config: Optional[SkylockConfig] = None,
        normalize_start_time: bool = False,
    ) -> "PDWDatasetReplayEnvironment":
        """Loads a dataset from an iterable of dicts (e.g., Pandas df.to_dict('records') or Hugging Face dataset)."""
        cfg = config or SkylockConfig()
        pulses = [parse_pdw_record(r, cfg) for r in records]
        return cls(pulses, config=cfg, normalize_start_time=normalize_start_time)

    @classmethod
    def from_csv(
        cls,
        csv_path: Union[str, Path],
        config: Optional[SkylockConfig] = None,
        normalize_start_time: bool = False,
    ) -> "PDWDatasetReplayEnvironment":
        """Loads a PDW dataset from a CSV file."""
        cfg = config or SkylockConfig()
        path = Path(csv_path)
        pulses: List[PulseDescriptorWord] = []
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                pulses.append(parse_pdw_record(row, cfg))
        return cls(pulses, config=cfg, normalize_start_time=normalize_start_time)

    @classmethod
    def from_json(
        cls,
        json_path: Union[str, Path],
        config: Optional[SkylockConfig] = None,
        normalize_start_time: bool = False,
    ) -> "PDWDatasetReplayEnvironment":
        """Loads a PDW dataset from a JSON list of pulse records."""
        cfg = config or SkylockConfig()
        path = Path(json_path)
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        records = data["pulses"] if isinstance(data, dict) and "pulses" in data else data
        return cls.from_records(records, config=cfg, normalize_start_time=normalize_start_time)

    @classmethod
    def from_huggingface_tsrd(
        cls,
        tsrd_sample: Dict[str, Any],
        config: Optional[SkylockConfig] = None,
        normalize_start_time: bool = True,
    ) -> "PDWDatasetReplayEnvironment":
        """
        Converts an episode/row from the Hugging Face Turing Synthetic Radar Dataset
        (alan-turing-institute/turing-synthetic-radar-dataset) into a replay environment.

        Supports both columnar dict format:
            {"ToA": [...], "RF": [...], "PW": [...], "AoA": [...], "Amplitude": [...], "label": [...]}
        and list-of-dicts format.
        """
        cfg = config or SkylockConfig()
        toas = _extract_first(tsrd_sample, ("ToA", "toa", "toa_us"))
        if isinstance(toas, (list, tuple)):
            n = len(toas)
            rfs = _extract_first(tsrd_sample, ("RF", "rf", "freq_mhz")) or [1000.0] * n
            pws = _extract_first(tsrd_sample, ("PW", "pw", "pulse_width_us")) or [1.0] * n
            aoas = _extract_first(tsrd_sample, ("AoA", "aoa", "aoa_deg")) or [0.0] * n
            amps = _extract_first(tsrd_sample, ("Amplitude", "amplitude", "amplitude_dbm")) or [20.0] * n
            labels = _extract_first(tsrd_sample, ("label", "labels", "emitter_id")) or ["TSRD_EMITTER"] * n

            records = [
                {
                    "ToA": toas[i],
                    "RF": rfs[i],
                    "PW": pws[i],
                    "AoA": aoas[i],
                    "Amplitude": amps[i],
                    "emitter_id": f"TSRD_EMITTER_{labels[i]}" if not str(labels[i]).startswith("TSRD") else str(labels[i]),
                }
                for i in range(n)
            ]
            return cls.from_records(records, config=cfg, normalize_start_time=normalize_start_time)
        else:
            raise ValueError("Expected columnar lists for ToA, RF, PW, AoA, Amplitude in TSRD sample.")


def export_environment_to_csv(
    env: TacticalRFEnvironment,
    csv_path: Union[str, Path],
    duration_ms: float = 200.0,
) -> int:
    """
    Generates a full PDW dataset from TacticalRFEnvironment and saves it to a CSV file.
    Returns total number of pulses written.
    """
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    slot_us = env.config.SLOT_DURATION_US
    num_slots = int((duration_ms * 1000.0) // slot_us)

    all_pulses: List[PulseDescriptorWord] = []
    for slot_idx in range(num_slots):
        slot_start_us = slot_idx * slot_us
        all_pulses.extend(env.generate_pulses_for_slot(slot_start_us, slot_us))

    fieldnames = [
        "toa_us",
        "freq_mhz",
        "freq_ch",
        "aoa_deg",
        "pulse_width_us",
        "snr_db",
        "amplitude_dbm",
        "emitter_id",
        "burst_id",
        "is_noise",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for p in all_pulses:
            writer.writerow(asdict(p))

    return len(all_pulses)
