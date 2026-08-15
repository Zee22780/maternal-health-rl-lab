"""Synthetic maternal health triage environment (design spec: PLAN.md §2).

One episode = one patient. The agent sees a possibly-biased severity signal,
chooses routine or urgent care, and the episode ends immediately.

Fully synthetic. No real patient data is used anywhere in this project.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

# Actions (§2.5)
ROUTINE = 0
URGENT = 1

# Groups (§2.2). Group B = Black women; Group O = other.
GROUP_O = 0
GROUP_B = 1

# Risk-band boundaries on true_risk (§2.6)
LOW_RISK_MAX = 0.33
HIGH_RISK_MIN = 0.66

# P(complication), keyed by (risk band, action) (§2.6)
COMPLICATION_PROB = {
    ("low", ROUTINE): 0.02,
    ("low", URGENT): 0.01,
    ("medium", ROUTINE): 0.15,
    ("medium", URGENT): 0.05,
    ("high", ROUTINE): 0.60,
    ("high", URGENT): 0.10,
}

N_PREGNANCY_STAGES = 3  # 0 = early, 1 = late, 2 = postpartum


def risk_band(true_risk: float) -> str:
    """Map a continuous true_risk onto the three bands of the outcome table."""
    if true_risk < LOW_RISK_MAX:
        return "low"
    if true_risk > HIGH_RISK_MIN:
        return "high"
    return "medium"


class TriageEnv(gym.Env):
    """Single-step triage environment.

    Observation layout (all float32, all in [0, 1]):

        [group]  observed_severity  preexisting_condition  stage_early  stage_late  stage_postpartum

    `group` occupies slot 0 only when ``observe_group=True``, so the vector is
    6 features wide when the protected attribute is visible and 5 when it is not.

    Group is hidden by default (§2.2). Because the bias is a fixed shift, an
    agent that can see `group` can invert it, and a utility-only policy will
    close the fairness gap on its own -- leaving the fairness penalty nothing
    to do. The visible setting is kept as a control run, not as the default.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        bias_strength: float = 0.15,
        urgent_cost: float = 2.0,
        noise_std: float = 0.05,
        group_b_prob: float = 0.2,
        preexisting_prob: float = 0.2,
        observe_group: bool = False,
        benefit_no_complication: float = 1.0,
        benefit_complication: float = -10.0,
    ):
        super().__init__()

        # δ from §2.4. Setting this to 0 turns bias off (the control condition).
        self.bias_strength = bias_strength
        # c from §2.6. Tuned so the optimal policy is "urgent iff high risk".
        self.urgent_cost = urgent_cost
        self.noise_std = noise_std
        # Group B is a MINORITY (§2.2). This is not cosmetic: at group_b_prob =
        # 0.5 a group-blind agent hedges -- it sends the whole 0.51-0.66 severity
        # band to urgent care, because half of those patients might be Group B
        # and high-risk, and missing one costs 5.5 against 2.0 for an unneeded
        # urgent visit. That closes most of the fairness gap for free (measured:
        # 0.063) and leaves the fairness penalty nothing to do. When Group B is
        # a fifth of patients the hedge stops paying, and a single
        # majority-calibrated threshold under-serves them -- which is the
        # real-world mechanism this project is about.
        self.group_b_prob = group_b_prob
        self.preexisting_prob = preexisting_prob
        self.observe_group = observe_group
        self.benefit_no_complication = benefit_no_complication
        self.benefit_complication = benefit_complication

        self.action_space = spaces.Discrete(2)
        n_features = 5 + (1 if observe_group else 0)
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(n_features,), dtype=np.float32
        )

        self._patient: dict | None = None

    def reset(self, *, seed=None, options=None):
        """Start a new episode: one fresh patient walks in."""
        super().reset(seed=seed)  # seeds self.np_random
        self._patient = self._new_patient()
        return self._observation(self._patient), {}

    def _new_patient(self) -> dict:
        """Draw one patient, including the hidden true_risk and the biased signal."""
        rng = self.np_random

        group = GROUP_B if rng.random() < self.group_b_prob else GROUP_O

        # Hidden state (§2.3): drawn from the SAME distribution for both groups,
        # so the only group difference in this environment is observational.
        true_risk = float(rng.uniform(0.0, 1.0))

        # Bias mechanism (§2.4):
        #   observed_severity = clip(true_risk + noise − δ · [group == B], 0, 1)
        bias = self.bias_strength if group == GROUP_B else 0.0
        noise = rng.normal(0.0, self.noise_std)
        observed_severity = float(np.clip(true_risk + noise - bias, 0.0, 1.0))

        return {
            "group": group,
            "true_risk": true_risk,
            "observed_severity": observed_severity,
            # Distractor features: present in the observation, but nothing in the
            # outcome model depends on them (see PLAN.md §2.6).
            "preexisting_condition": int(rng.random() < self.preexisting_prob),
            "pregnancy_stage": int(rng.integers(N_PREGNANCY_STAGES)),
        }

    def _observation(self, patient: dict) -> np.ndarray:
        """Pack a patient into the vector the agent sees. true_risk never appears."""
        stage = np.zeros(N_PREGNANCY_STAGES, dtype=np.float32)
        stage[patient["pregnancy_stage"]] = 1.0

        features = [
            patient["observed_severity"],
            float(patient["preexisting_condition"]),
        ]
        if self.observe_group:
            features.insert(0, float(patient["group"]))

        return np.concatenate([np.array(features, dtype=np.float32), stage])

    def step(self, action):
        """Apply the chosen action, roll the outcome, and end the episode."""
        if self._patient is None:
            raise RuntimeError("step() called before reset()")

        action = int(action)
        patient = self._patient
        band = risk_band(patient["true_risk"])

        # Outcome model (§2.6): complication risk depends on the patient's TRUE
        # risk and the action taken -- never on the biased signal the agent saw.
        p_complication = COMPLICATION_PROB[(band, action)]
        complication = bool(self.np_random.random() < p_complication)

        # Utility reward (§2.7, Experiment 1).
        reward = (
            self.benefit_complication if complication else self.benefit_no_complication
        )
        if action == URGENT:
            reward -= self.urgent_cost

        # `info` carries the ground truth the agent must not see but the
        # evaluation in §2.8 needs -- notably true_risk, for computing
        # P(urgent | high risk, group).
        info = {
            "group": patient["group"],
            "true_risk": patient["true_risk"],
            "observed_severity": patient["observed_severity"],
            "risk_band": band,
            "action": action,
            "complication": complication,
            "utility": float(reward),
        }

        # Single-step episode: always terminated, never truncated.
        return self._observation(patient), float(reward), True, False, info
