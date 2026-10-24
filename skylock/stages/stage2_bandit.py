"""
Stage 2: Non-Stationary Multi-Armed Bandit Sub-Band Selection Engine.
Implements Discounted-UCB (D-UCB), Sliding-Window UCB (SW-UCB), and
Discounted Thompson Sampling (dTS) across K = config.NUM_SUB_BANDS arms.
"""

from abc import ABC, abstractmethod
from collections import deque
from typing import List, Optional, Tuple
import numpy as np

from ..config import SkylockConfig
from ..types import BanditAlgorithmType


class BaseSubBandBandit(ABC):
    """Abstract base class for non-stationary sub-band bandit policies."""

    def __init__(self, config: Optional[SkylockConfig] = None):
        self.config = config or SkylockConfig()
        self.num_arms: int = self.config.NUM_SUB_BANDS
        self.total_steps: int = 0
        self.raw_pulls: np.ndarray = np.zeros(self.num_arms, dtype=np.float64)
        self._last_scores: List[float] = [0.0] * self.num_arms
        self._last_means: List[float] = [0.0] * self.num_arms
        self._last_exploration: List[float] = [0.0] * self.num_arms

    @abstractmethod
    def select_arm(self, pri_boosts: Optional[List[float]] = None) -> Tuple[int, List[float], List[float], List[float]]:
        """
        Computes priority scores and selects optimal sub-band arm (1 to NUM_SUB_BANDS).

        Returns:
            (best_arm_1_indexed, total_scores, raw_means, exploration_bonuses)
        """
        pass

    def peek_scores(self, pri_boosts: Optional[List[float]] = None) -> Tuple[List[float], List[float], List[float]]:
        """
        Read-only query of current arm scores for telemetry without advancing step counters
        or drawing new random posterior samples.
        """
        if pri_boosts is not None and len(self._last_means) == self.num_arms:
            scores = [
                m + e + b for m, e, b in zip(self._last_means, self._last_exploration, pri_boosts)
            ]
            return scores, list(self._last_means), list(self._last_exploration)
        return list(self._last_scores), list(self._last_means), list(self._last_exploration)

    @abstractmethod
    def update(self, arm_1_indexed: int, reward: float) -> None:
        """Updates internal statistics after observing reward for selected arm."""
        pass

    @abstractmethod
    def reset(self) -> None:
        """Resets all arm statistics."""
        pass


class DiscountedUCBBandit(BaseSubBandBandit):
    """
    Discounted-UCB (Garivier & Moulines, 2011).
    Applies an exponential discount factor gamma to past observations,
    allowing rapid adaptation to dynamic radar hopping and emitter appearance/departure.
    Includes textbook initialization ensuring all arms are explored before pure exploitation.
    """

    def __init__(self, config: Optional[SkylockConfig] = None):
        super().__init__(config)
        self.gamma: float = self.config.BANDIT_DISCOUNT_FACTOR
        self.c: float = self.config.BANDIT_UCB_EXPLORATION_C
        self.discounted_pulls: np.ndarray = np.zeros(self.num_arms, dtype=np.float64)
        self.discounted_rewards: np.ndarray = np.zeros(self.num_arms, dtype=np.float64)

    def select_arm(self, pri_boosts: Optional[List[float]] = None) -> Tuple[int, List[float], List[float], List[float]]:
        self.total_steps += 1
        eps = self.config.EPSILON_NUMERICAL
        boosts = np.array(pri_boosts if pri_boosts is not None else np.zeros(self.num_arms), dtype=np.float64)

        # Empirical discounted means
        means = self.discounted_rewards / (self.discounted_pulls + eps)

        # Total discounted observations across all arms
        total_discounted_n = float(np.sum(self.discounted_pulls))
        if total_discounted_n < 1.0:
            total_discounted_n = 1.0

        # Optimistic initialization: unpulled arms receive an initial optimistic prior (0.35),
        # ensuring systematic exploration of unknown spectrum when quiet, but allowing an immediate
        # tactical threat discovery (reward >= 0.50) to lock onto the threat without waiting 180 ms!
        unpulled = (self.raw_pulls == 0)
        standard_expl = self.c * np.sqrt(np.log(total_discounted_n) / (self.discounted_pulls + eps))
        exploration = np.where(unpulled, 0.35 - 0.005 * np.arange(self.num_arms), standard_expl)

        # Combined priority index
        scores = means + exploration + boosts

        # Pick arm with highest score (1-indexed)
        best_arm_idx = int(np.argmax(scores))
        best_arm = best_arm_idx + 1

        self._last_scores = scores.tolist()
        self._last_means = means.tolist()
        self._last_exploration = exploration.tolist()

        return best_arm, self._last_scores, self._last_means, self._last_exploration

    def update(self, arm_1_indexed: int, reward: float) -> None:
        arm_idx = arm_1_indexed - 1
        self.raw_pulls[arm_idx] += 1.0
        # Discount all arms
        self.discounted_pulls *= self.gamma
        self.discounted_rewards *= self.gamma

        # Increment chosen arm
        self.discounted_pulls[arm_idx] += 1.0
        self.discounted_rewards[arm_idx] += float(reward)

    def reset(self) -> None:
        self.total_steps = 0
        self.raw_pulls.fill(0.0)
        self.discounted_pulls.fill(0.0)
        self.discounted_rewards.fill(0.0)
        self._last_scores = [0.0] * self.num_arms
        self._last_means = [0.0] * self.num_arms
        self._last_exploration = [0.0] * self.num_arms


class SlidingWindowUCBBandit(BaseSubBandBandit):
    """
    Sliding-Window UCB (SW-UCB, Garivier & Moulines, 2011).
    Discards observations outside a strict sliding window of length tau.
    """

    def __init__(self, config: Optional[SkylockConfig] = None):
        super().__init__(config)
        self.tau: int = self.config.BANDIT_SLIDING_WINDOW_TAU
        self.c: float = self.config.BANDIT_UCB_EXPLORATION_C
        self.history: deque = deque(maxlen=self.tau)  # stores (arm_idx, reward)

    def select_arm(self, pri_boosts: Optional[List[float]] = None) -> Tuple[int, List[float], List[float], List[float]]:
        self.total_steps += 1
        eps = self.config.EPSILON_NUMERICAL
        boosts = np.array(pri_boosts if pri_boosts is not None else np.zeros(self.num_arms), dtype=np.float64)

        window_pulls = np.zeros(self.num_arms, dtype=np.float64)
        window_rewards = np.zeros(self.num_arms, dtype=np.float64)

        for arm_idx, reward in self.history:
            window_pulls[arm_idx] += 1.0
            window_rewards[arm_idx] += reward

        means = window_rewards / (window_pulls + eps)

        effective_t = min(self.total_steps, self.tau)
        unpulled = (self.raw_pulls == 0)
        standard_expl = self.c * np.sqrt(np.log(max(2, effective_t)) / (window_pulls + eps))
        exploration = np.where(unpulled, 0.35 - 0.005 * np.arange(self.num_arms), standard_expl)

        scores = means + exploration + boosts
        best_arm_idx = int(np.argmax(scores))
        best_arm = best_arm_idx + 1

        self._last_scores = scores.tolist()
        self._last_means = means.tolist()
        self._last_exploration = exploration.tolist()

        return best_arm, self._last_scores, self._last_means, self._last_exploration

    def update(self, arm_1_indexed: int, reward: float) -> None:
        arm_idx = arm_1_indexed - 1
        self.raw_pulls[arm_idx] += 1.0
        self.history.append((arm_idx, float(reward)))

    def reset(self) -> None:
        self.total_steps = 0
        self.raw_pulls.fill(0.0)
        self.history.clear()
        self._last_scores = [0.0] * self.num_arms
        self._last_means = [0.0] * self.num_arms
        self._last_exploration = [0.0] * self.num_arms


class DiscountedThompsonSamplingBandit(BaseSubBandBandit):
    """
    Discounted Thompson Sampling (dTS).
    Maintains a Bayesian Beta(alpha, beta) distribution per arm discounted over time.
    Stochastic nature eliminates periodic blind spots against smart agile radars.
    """

    def __init__(self, config: Optional[SkylockConfig] = None):
        super().__init__(config)
        self.gamma: float = self.config.BANDIT_DISCOUNT_FACTOR
        self.alpha: np.ndarray = np.ones(self.num_arms, dtype=np.float64)
        self.beta: np.ndarray = np.ones(self.num_arms, dtype=np.float64)

    def select_arm(self, pri_boosts: Optional[List[float]] = None) -> Tuple[int, List[float], List[float], List[float]]:
        self.total_steps += 1
        boosts = np.array(pri_boosts if pri_boosts is not None else np.zeros(self.num_arms), dtype=np.float64)

        unpulled = (self.raw_pulls == 0)
        standard_samples = np.random.beta(np.maximum(1e-3, self.alpha), np.maximum(1e-3, self.beta))
        samples = np.where(unpulled, 0.35 - 0.005 * np.arange(self.num_arms), standard_samples)
        means = self.alpha / (self.alpha + self.beta)
        exploration = samples - means

        scores = samples + boosts
        best_arm_idx = int(np.argmax(scores))
        best_arm = best_arm_idx + 1

        self._last_scores = scores.tolist()
        self._last_means = means.tolist()
        self._last_exploration = exploration.tolist()

        return best_arm, self._last_scores, self._last_means, self._last_exploration

    def update(self, arm_1_indexed: int, reward: float) -> None:
        arm_idx = arm_1_indexed - 1
        self.raw_pulls[arm_idx] += 1.0
        r = float(np.clip(reward, 0.0, 1.0))

        # Discount towards uniform Beta(1, 1) prior
        self.alpha = 1.0 + self.gamma * (self.alpha - 1.0)
        self.beta = 1.0 + self.gamma * (self.beta - 1.0)

        # Update chosen arm
        self.alpha[arm_idx] += r
        self.beta[arm_idx] += (1.0 - r)

    def reset(self) -> None:
        self.total_steps = 0
        self.raw_pulls.fill(0.0)
        self.alpha.fill(1.0)
        self.beta.fill(1.0)
        self._last_scores = [0.0] * self.num_arms
        self._last_means = [0.0] * self.num_arms
        self._last_exploration = [0.0] * self.num_arms


class SubBandBanditEngine:
    """
    Unified manager for Stage 2 sub-band bandit scheduling.
    Allows runtime switching between D-UCB, SW-UCB, and Discounted Thompson Sampling.
    """

    def __init__(
        self,
        algorithm_type: BanditAlgorithmType = BanditAlgorithmType.DISCOUNTED_UCB,
        config: Optional[SkylockConfig] = None,
    ):
        self.config = config or SkylockConfig()
        self.algorithm_type = algorithm_type
        self.algorithm: BaseSubBandBandit = self._create_bandit(algorithm_type)

    def _create_bandit(self, algo_type: BanditAlgorithmType) -> BaseSubBandBandit:
        if algo_type == BanditAlgorithmType.DISCOUNTED_UCB:
            return DiscountedUCBBandit(self.config)
        elif algo_type == BanditAlgorithmType.SLIDING_WINDOW_UCB:
            return SlidingWindowUCBBandit(self.config)
        elif algo_type == BanditAlgorithmType.DISCOUNTED_THOMPSON_SAMPLING:
            return DiscountedThompsonSamplingBandit(self.config)
        else:
            raise ValueError(f"Unknown BanditAlgorithmType: {algo_type}")

    def set_algorithm(self, algo_type: BanditAlgorithmType) -> None:
        """Switches bandit policy at runtime while preserving config."""
        self.algorithm_type = algo_type
        self.algorithm = self._create_bandit(algo_type)

    def select_sub_band(self, pri_boosts: Optional[List[float]] = None) -> Tuple[int, List[float], List[float], List[float]]:
        """Selects optimal sub-band arm (1 to NUM_SUB_BANDS)."""
        return self.algorithm.select_arm(pri_boosts)

    def peek_scores(self, pri_boosts: Optional[List[float]] = None) -> Tuple[List[float], List[float], List[float]]:
        """Returns current sub-band scores without advancing step counters or drawing new random samples."""
        return self.algorithm.peek_scores(pri_boosts)

    def update_sub_band(self, sub_band_id: int, shaped_reward: float) -> None:
        """Updates internal statistics with shaped reward."""
        self.algorithm.update(sub_band_id, shaped_reward)

    def reset(self) -> None:
        self.algorithm.reset()
