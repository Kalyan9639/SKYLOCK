"""
Unified SKYLOCK Closed-Loop Cognitive Electronic Warfare Engine.
Integrates the 5-Stage Cognitive Pipeline, Physical Receiver Front-End,
and Noise/False-Alarm Filter into an avionic-grade execution loop.
"""

from typing import List, Optional
import numpy as np

from .config import SkylockConfig
from .noise_filter import NoiseAndFalseAlarmFilter
from .receiver_hw import PhysicalReceiverHardware
from .stages import (
    CircularAoADeinterleaver,
    DualLoopScheduler,
    SDIFPRITracker,
    ShannonEntropyFilter,
    SmoothAdjacentTuner,
    SubBandBanditEngine,
)
from .types import (
    BanditAlgorithmType,
    BanditDecision,
    OperatingMode,
    PulseDescriptorWord,
    ReceiverTelemetry,
)


class SkylockCognitiveEngine:
    """
    Complete closed-loop Cognitive EW scheduler.
    All parameters are dynamically driven by SkylockConfig with zero hardcoded constants.
    """

    def __init__(
        self,
        bandit_type: BanditAlgorithmType = BanditAlgorithmType.DISCOUNTED_UCB,
        config: Optional[SkylockConfig] = None,
    ):
        self.config = config or SkylockConfig()
        self.bandit_type = bandit_type

        # Front-end & Hardware Models
        self.noise_filter = NoiseAndFalseAlarmFilter(self.config)
        self.receiver = PhysicalReceiverHardware(self.config)

        # 5-Stage Cognitive Pipeline
        self.stage1_aoa = CircularAoADeinterleaver(self.config)
        self.stage2_bandit = SubBandBanditEngine(bandit_type, self.config)
        self.stage3_entropy = ShannonEntropyFilter(self.config)
        self.stage3_pri = SDIFPRITracker(self.config)
        self.stage4_scheduler = DualLoopScheduler(self.config)
        self.stage5_tuner = SmoothAdjacentTuner(self.config)

        # Telemetry & Statistics
        self.total_slots = 0
        self.total_intercepts = 0
        self.total_decoy_hits = 0

        # Tactical Dwell Block State (Focus Block)
        self.current_focus_sub_band: int = 1
        self.focus_block_reward: float = 0.0
        self.focus_block_hits: int = 0
        self.previous_mode: Optional[OperatingMode] = None
        self.last_decision: Optional[BanditDecision] = None

    def step(
        self, slot_start_us: float, incoming_pulses: List[PulseDescriptorWord]
    ) -> ReceiverTelemetry:
        """
        Executes one discrete avionic time slot (config.SLOT_DURATION_US).

        Args:
            slot_start_us: Current mission timestamp in microseconds.
            incoming_pulses: True RF pulses impinging on aircraft antennas during this slot.

        Returns:
            ReceiverTelemetry detailing actions, receiver state, and intercepted signals.
        """
        self.total_slots += 1

        # 1. Stage 4: Determine Operating Mode (FOCUS vs SENTRY)
        mode = self.stage4_scheduler.step()

        # 2. Stage 3B: Calculate Temporal PRI Synchronization Boosts for active tracks
        active_tracks = list(self.stage1_aoa.tracks.values())
        pri_boosts = self.stage3_pri.compute_pri_boosts(slot_start_us, active_tracks)

        # 3. Stage 2: Bandit selects active sub-band arm (1 to NUM_SUB_BANDS)
        # Tactical Dwell Block: Bandit selects the threat sub-band at the start of each Focus Block
        # and sweeps through that sub-band intensely.
        # When entering Focus mode, evaluate PRI prediction across the full block-horizon!
        if mode == OperatingMode.FOCUS:
            if self.previous_mode != OperatingMode.FOCUS:
                block_dur_us = self.config.FOCUS_SLOTS_PER_FRAME * self.config.SLOT_DURATION_US
                block_pri_boosts = self.stage3_pri.compute_block_pri_boosts(slot_start_us, block_dur_us, active_tracks)
                best_sub_band, scores, raw_means, exploration = self.stage2_bandit.select_sub_band(block_pri_boosts)
                self.current_focus_sub_band = best_sub_band
            else:
                best_sub_band = self.current_focus_sub_band
                scores, raw_means, exploration = self.stage2_bandit.peek_scores(pri_boosts)
        else:
            best_sub_band = self.current_focus_sub_band
            scores, raw_means, exploration = self.stage2_bandit.peek_scores(pri_boosts)

        self.previous_mode = mode

        # 4. Stage 5: Select channel via Boustrophedon / Burst-Lock / Sentry Tuner
        target_channel = self.stage5_tuner.get_next_channel(
            mode, best_sub_band, current_time_us=slot_start_us
        )

        # 5. Physical Receiver: Retune Local Oscillator & calculate settling lag
        vco_lag_us, lag_fraction = self.receiver.tune_to_channel(target_channel)
        effective_listen = 1.0 - lag_fraction

        # 6. Physical Pinhole Reception Gate: Test frequency alignment & settling window
        intercepted, missed = self.receiver.attempt_pulse_intercept(
            incoming_pulses, slot_start_us, vco_lag_us
        )

        shaped_reward = 0.0
        entropy_multipliers = self.stage3_entropy.get_all_entropy_multipliers()

        # 7. Front-End Noise Gating & Spatial/Temporal Processing
        if intercepted is not None:
            passes_cfar = (
                intercepted.snr_db >= self.config.MIN_SNR_DB
                and (
                    self.config.MIN_PULSE_WIDTH_US
                    <= intercepted.pulse_width_us
                    <= self.config.MAX_PULSE_WIDTH_US
                )
            )

            if passes_cfar:
                active_sub_band = (
                    best_sub_band
                    if mode == OperatingMode.FOCUS
                    else self.config.channel_to_sub_band(target_channel)
                )
                entropy_mult = entropy_multipliers[active_sub_band - 1]

                # Process through M-of-N spatial-temporal confirmation filter
                is_valid, confirmed_pulses = self.noise_filter.process_pulse(intercepted)

                if is_valid:
                    base_reward = 1.0 * effective_listen

                    pulses_to_process = (
                        confirmed_pulses if confirmed_pulses is not None else [intercepted]
                    )
                    self.total_intercepts += len(pulses_to_process)

                    for p in pulses_to_process:
                        track_id = self.stage1_aoa.process_pulse(p)
                        self.stage3_pri.register_pulse(track_id, p.toa_us)
                        est_pri = self.stage3_pri.get_estimated_pri(track_id)
                        entropy, mult, is_decoy = self.stage3_entropy.register_hit(
                            p.freq_ch, p.toa_us, est_pri
                        )

                        if track_id in self.stage1_aoa.tracks:
                            self.stage1_aoa.tracks[track_id].shannon_entropy = entropy
                            self.stage1_aoa.tracks[track_id].is_decoy = is_decoy
                            if est_pri is not None:
                                self.stage1_aoa.tracks[track_id].estimated_pri_us = est_pri

                        if is_decoy:
                            self.total_decoy_hits += 1

                    # Re-evaluate entropy multiplier after registering the new hit(s)
                    entropy_multipliers = self.stage3_entropy.get_all_entropy_multipliers()
                    entropy_mult = entropy_multipliers[active_sub_band - 1]
                    shaped_reward = base_reward * entropy_mult

                    # Activate Burst-Lock if sub-band is not classified as a decoy
                    is_known_decoy = self.stage3_entropy.is_sub_band_decoy(active_sub_band)
                    if not is_known_decoy and mode == OperatingMode.FOCUS:
                        estimated_pri = self.stage3_pri.get_estimated_pri_for_sub_band(
                            active_sub_band, list(self.stage1_aoa.tracks.values())
                        )
                        self.stage5_tuner.notify_pulse_intercepted(
                            intercepted.freq_ch, intercepted.toa_us, estimated_pri
                        )

        # 8. Stage 2: Feedback reward to Multi-Armed Bandit
        if mode == OperatingMode.FOCUS:
            if shaped_reward > 0.0:
                self.focus_block_reward = max(self.focus_block_reward, 1.0 * effective_listen)
                self.focus_block_hits += 1

            # Check if this is the last slot of the Focus Block (transitioning to Sentry)
            slot_in_frame = self.stage4_scheduler.current_slot % self.config.FRAME_SIZE_SLOTS
            if slot_in_frame == self.config.FOCUS_SLOTS_PER_FRAME or slot_in_frame == 0:
                latest_entropy_mult = self.stage3_entropy.compute_entropy_for_sub_band(best_sub_band)[1]
                is_band_decoy = self.stage3_entropy.is_sub_band_decoy(best_sub_band)
                if self.focus_block_hits > 0:
                    bandit_reward = self.focus_block_reward * latest_entropy_mult
                else:
                    active_in_band = (
                        not is_band_decoy
                        and any(
                            not t.is_decoy
                            for t in self.stage1_aoa.get_tracks_in_sub_band(best_sub_band)
                        )
                    )
                    bandit_reward = (
                        self.config.FOCUS_TRACK_PERSISTENCE_REWARD if active_in_band else 0.0
                    )

                self.stage2_bandit.update_sub_band(best_sub_band, bandit_reward)
                self.focus_block_reward = 0.0
                self.focus_block_hits = 0
        else:
            # In SENTRY mode, an intercept represents an immediate tactical discovery!
            discovered_sub_band = self.config.channel_to_sub_band(target_channel)
            if shaped_reward > 0.0:
                self.stage2_bandit.update_sub_band(
                    discovered_sub_band,
                    shaped_reward * self.config.SENTRY_DISCOVERY_BOOST_MULT,
                )

        self.last_decision = BanditDecision(
            slot_idx=self.total_slots,
            operating_mode=mode,
            selected_sub_band=best_sub_band,
            selected_channel=target_channel,
            sub_band_scores=scores,
            raw_means=raw_means,
            exploration_bonuses=exploration,
            pri_boosts=pri_boosts,
            entropy_discounts=entropy_multipliers,
        )

        telemetry = ReceiverTelemetry(
            slot_idx=self.total_slots,
            time_us=slot_start_us,
            channel=target_channel,
            sub_band=self.config.channel_to_sub_band(target_channel),
            operating_mode=mode,
            vco_lag_fraction=lag_fraction,
            effective_listen_fraction=effective_listen,
            intercepted_pdw=intercepted,
            shaped_reward=shaped_reward,
            confirmed_tracks_count=len(self.stage1_aoa.tracks),
            suppressed_decoys_count=self.total_decoy_hits,
        )

        return telemetry

    def reset(self) -> None:
        self.noise_filter.reset()
        self.receiver.reset()
        self.stage1_aoa.reset()
        self.stage2_bandit.reset()
        self.stage3_entropy.reset()
        self.stage3_pri.reset()
        self.stage4_scheduler.reset()
        self.stage5_tuner.reset()
        self.total_slots = 0
        self.total_intercepts = 0
        self.total_decoy_hits = 0
        self.current_focus_sub_band = 1
        self.focus_block_reward = 0.0
        self.focus_block_hits = 0
        self.previous_mode = None
        self.last_decision = None
