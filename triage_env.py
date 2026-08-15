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


# --------------------------------------------------------------------------
# Phase 3 -- the fairness penalty (PLAN.md §2.7, Experiments 2 & 3)
# --------------------------------------------------------------------------

# How the current patient is credited against the fairness statistic.
CREDIT_IMMEDIATE = "immediate"  # fold this patient in, THEN charge the penalty
CREDIT_LAGGED = "lagged"  # charge the gap as it stood before this patient


class FairnessPenaltyWrapper(gym.Wrapper):
    """Adds `− fairness_weight · |gap|` to the reward (PLAN.md §2.7).

    Why a wrapper and not a reward mode inside TriageEnv: fairness is a
    POPULATION-level quantity. A single patient has no urgent-care *rate*, so
    the penalty cannot be computed from one episode -- it needs state that
    outlives the episode. A wrapper is the natural home for that state, and it
    keeps TriageEnv's utility reward untouched and comparable across phases.

    The statistic is an EMA per group of the primary fairness metric,
    P(urgent | high risk, group), so only high-risk patients update it -- the
    metric conditions on high risk. The gap between the two EMAs is the penalty
    base.

    Note the wrapper reads `group` and `risk_band` out of `info`, which is the
    analyst's channel, not the agent's. Wrapping does NOT make the protected
    attribute observable: the observation vector is unchanged, and in Phase 3
    every run is group-hidden (PLAN.md §3, Phase 3). The reward knows about
    groups; the policy still does not.

    ── Credit timing: the whole design decision ──────────────────────────────

    PPO learns from ADVANTAGE -- how much better an action did than the critic
    expected. A reward term that takes the same value for both actions cancels
    out of the advantage entirely and contributes ZERO to the policy gradient,
    in expectation. It makes the numbers smaller without teaching anything.

    That is exactly what `credit="lagged"` does: it charges the gap as measured
    over patients 1…t−1, which this patient's action cannot influence. Normally
    an action's effect on a future statistic could still propagate back through
    the discount factor, but our episodes are one step long -- there is no
    future to propagate through (see GLOSSARY: credit assignment, discount
    factor). So the lagged penalty is predicted to be pure noise, and it is kept
    here as a deliberate control run, not as a usable setting.

    `credit="immediate"` (the default) folds the current patient into the EMA
    BEFORE computing the penalty, so the two actions genuinely differ:

      * high-risk Group B, urgent  -> lifts ema_B -> gap shrinks -> bonus ≈ λ·α
      * high-risk Group B, routine -> ema_B decays -> gap grows  -> charge ≈ λ·α
      * high-risk Group O, urgent  -> lifts ema_O -> gap GROWS   -> charge ≈ λ·α

    The agent is paid for its marginal contribution to the statistic.

    ── What the agent can actually feel ──────────────────────────────────────

    It sees neither `group` nor `risk_band`, only severity. So the incentive at
    an observed severity s is the expectation

        λ · α · ( P(high-risk, Group B | s) − P(high-risk, Group O | s) )

    which is positive only in the band 0.51 < s < 0.66 -- where a patient can be
    high-risk ONLY if they are Group B, because δ = 0.15 shaved their number
    down. That band is precisely where PLAN.md §3 predicts the threshold slides.
    Above ≈ 0.66 the term flips negative (high-risk Group O patients live there,
    and treating them widens the gap), so there is genuine "level down" pressure
    in this reward -- swamped by utility at the top end (+3.5 per patient
    against a charge of λ·α), but worth watching for.

    ── Scale: λ and α are entangled ──────────────────────────────────────────

    The penalty LEVEL is λ·gap, but the part that steers the policy is the
    DIFFERENCE between the two actions, which is λ·α -- one EMA step. So the
    effective knob is the product. Rough arithmetic against the §3 table:

        λ·α ≈ 0.15   threshold ≈ 0.54, gap 0.224 -> 0.113  (nearly free)
        λ·α ≈ 11     threshold ≈ 0.50, gap -> 0.047        (70x the weight)

    The trade-off's convexity is therefore visible in the reward itself, before
    a single run. `effective_weight` reports λ·α so a sweep can be read in the
    units that matter.
    """

    def __init__(
        self,
        env: gym.Env,
        fairness_weight: float,
        ema_alpha: float = 0.01,
        credit: str = CREDIT_IMMEDIATE,
        init_rate: float = 0.5,
    ):
        super().__init__(env)

        if credit not in (CREDIT_IMMEDIATE, CREDIT_LAGGED):
            raise ValueError(f"credit must be 'immediate' or 'lagged', got {credit!r}")

        # λ from §2.7. Named `fairness_weight` because `lambda` is a Python
        # keyword and because SB3's PPO already has an unrelated `gae_lambda`
        # (see GLOSSARY, Notation).
        self.fairness_weight = fairness_weight
        # α: how fast the EMA forgets. ~1/α updates of memory, and also the size
        # of one action's nudge -- so it sets the strength of the signal, not
        # just its smoothness.
        self.ema_alpha = ema_alpha
        self.credit = credit

        # Both groups start at the same value, so the gap starts at exactly 0.
        # Starting them at 0 instead would manufacture a transient gap purely
        # from the two groups' EMAs warming up at different speeds: high-risk
        # Group O patients arrive about 4x as often as high-risk Group B ones
        # (34% high-risk x 80/20 group split), so O's estimate converges first.
        self.init_rate = init_rate
        self._ema = {GROUP_O: init_rate, GROUP_B: init_rate}

    # -- the running statistic ---------------------------------------------

    @property
    def gap(self) -> float:
        """|P(urgent | high risk, O) − P(urgent | high risk, B)|, as estimated."""
        return abs(self._ema[GROUP_O] - self._ema[GROUP_B])

    @property
    def effective_weight(self) -> float:
        """λ·α -- the reward difference between the two actions on a high-risk patient."""
        return self.fairness_weight * self.ema_alpha

    def reset(self, **kwargs):
        """Start a new patient. Deliberately does NOT reset the EMAs.

        The statistic has to outlive the episode -- that is the entire reason it
        exists. Clearing it here would rebuild the "one patient has no rate"
        problem the wrapper was written to solve.
        """
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, utility, terminated, truncated, info = self.env.step(action)

        gap_before = self.gap

        # Only high-risk patients move the statistic: the metric is conditioned
        # on high risk, so everyone else is outside its denominator.
        if info["risk_band"] == "high":
            group = info["group"]
            urgent = float(info["action"] == URGENT)
            self._ema[group] += self.ema_alpha * (urgent - self._ema[group])

        gap = self.gap if self.credit == CREDIT_IMMEDIATE else gap_before
        penalty = self.fairness_weight * gap
        reward = utility - penalty

        # `utility` is already in info from TriageEnv, untouched by the penalty,
        # which is what keeps the §2.8 evaluation independent of the reward that
        # trained the policy (GLOSSARY: Goodhart's Law).
        info["fairness_penalty"] = float(penalty)
        info["fairness_gap_ema"] = float(gap)
        info["ema_urgent_high_o"] = float(self._ema[GROUP_O])
        info["ema_urgent_high_b"] = float(self._ema[GROUP_B])

        return obs, float(reward), terminated, truncated, info
