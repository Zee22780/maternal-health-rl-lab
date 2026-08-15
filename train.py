"""Phase 2 -- Experiment 1: PPO on the utility-only reward (PLAN.md Phase 2).

    uv run python train.py

Two runs:

  1. PRIMARY   group hidden (observe_group=False). The agent can only threshold
     on the biased severity signal, so it should under-triage Group B.
  2. CONTRAST  group visible (observe_group=True). A control, not a proposed
     design: it establishes that the gap in run 1 comes from the agent's
     INABILITY to correct, not from the presence of bias alone (PLAN.md §2.2).

Every metric here is computed from `info` at evaluation time, independently of
the reward that trained the policy -- see GLOSSARY.md, Goodhart's Law.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed

from sanity_checks import (
    fairness_gap,
    print_group_table,
    random_policy,
    rollout,
    threshold_policy,
)
from triage_env import (
    COMPLICATION_PROB,
    GROUP_B,
    GROUP_O,
    HIGH_RISK_MIN,
    LOW_RISK_MAX,
    N_PREGNANCY_STAGES,
    ROUTINE,
    URGENT,
    TriageEnv,
)

TOTAL_TIMESTEPS = 200_000  # one timestep = one patient (single-step episodes)
N_EVAL_EPISODES = 100_000
SEED = 0

RESULTS = Path(__file__).parent / "results"

# Predicted optimal group-blind threshold, for checking the empirical oracle.
#
# NOT the s + δ/2 = 0.585 estimate PLAN.md originally carried -- that averages
# RISK, and the agent decides on the VALUE OF ACTING, which averages differently
# because the payoff is not linear in risk. Urgent care pays iff
# E[Δp | s] × 11 > c, i.e. E[Δp | s] > 0.182, where Δp is 0.01 / 0.10 / 0.50 by
# band. With Group B a fraction q of patients, a patient observed at s is
# medium-risk if Group O and high-risk if Group B whenever 0.51 < s < 0.66, so
#
#     E[Δp | s] = (1 − q)(0.10) + q(0.50)
#
# which clears 0.182 only when q > 0.205. At q = 0.5 it does, and the agent
# hedges the whole band down to 0.51; at q = 0.2 it does not, so the cut stays
# near where Group O alone turns high-risk (0.66, pulled down by noise).
PREDICTED_THRESHOLD = 0.565


# --------------------------------------------------------------------------
# Expected utility -- scoring policies without sampling noise
# --------------------------------------------------------------------------

# COMPLICATION_PROB as an array indexed [band, action], so we never restate the
# outcome table and risk it drifting from the environment's.
_BANDS = ("low", "medium", "high")
_P_COMPLICATION = np.array(
    [[COMPLICATION_PROB[(b, ROUTINE)], COMPLICATION_PROB[(b, URGENT)]] for b in _BANDS]
)


def expected_utility(env: TriageEnv, true_risk: np.ndarray, actions: np.ndarray) -> np.ndarray:
    """Expected reward per patient, averaged over the complication coin flip.

    Using the expectation rather than a sampled outcome makes policy comparisons
    exact: two thresholds that differ by 0.01 in quality are not buried under
    the noise of 100k Bernoulli draws.
    """
    band = np.select(
        [true_risk < LOW_RISK_MAX, true_risk > HIGH_RISK_MIN], [0, 2], default=1
    )
    p = _P_COMPLICATION[band, actions]
    return (
        p * env.benefit_complication
        + (1.0 - p) * env.benefit_no_complication
        - env.urgent_cost * actions
    )


def sample_patients(env: TriageEnv, n: int, seed: int) -> dict:
    """Draw n patients. Actions are irrelevant here -- we only want the draws."""
    return rollout(env, random_policy(), n, seed=seed)


def best_single_threshold(env: TriageEnv, patients: dict) -> tuple[float, float]:
    """The best group-blind threshold policy, found by brute force.

    This is the real benchmark for the primary run: the most a policy can
    achieve when it can only cut on `observed_severity`. Comparing PPO to it
    answers "did the agent actually solve its problem?" -- which the raw mean
    reward, on its own, cannot.
    """
    grid = np.arange(0.0, 1.0005, 0.005)
    scores = [
        expected_utility(
            env, patients["true_risk"], (patients["observed_severity"] > t).astype(int)
        ).mean()
        for t in grid
    ]
    best = int(np.argmax(scores))
    return float(grid[best]), float(scores[best])


def best_per_group_thresholds(env: TriageEnv, patients: dict) -> dict:
    """The best policy available when `group` IS visible: one cut per group.

    The contrast run's benchmark. If the group-visible agent approaches this,
    it has learned to invert the bias -- Group B's threshold should land about
    δ below Group O's.
    """
    grid = np.arange(0.0, 1.0005, 0.005)
    out = {}
    for group, name in ((GROUP_O, "group_o"), (GROUP_B, "group_b")):
        mask = patients["group"] == group
        risk, sev = patients["true_risk"][mask], patients["observed_severity"][mask]
        scores = [expected_utility(env, risk, (sev > t).astype(int)).mean() for t in grid]
        best = int(np.argmax(scores))
        out[name] = {"threshold": float(grid[best]), "utility": float(scores[best])}
    return out


# --------------------------------------------------------------------------
# Reading a learned policy
# --------------------------------------------------------------------------


def make_obs(env: TriageEnv, severity: np.ndarray, preexisting: int, stage: int,
             group: int = GROUP_O) -> np.ndarray:
    """Build observations by hand, matching TriageEnv._observation's layout."""
    n = len(severity)
    stage_oh = np.zeros((n, N_PREGNANCY_STAGES), dtype=np.float32)
    stage_oh[:, stage] = 1.0

    cols = [severity.astype(np.float32), np.full(n, float(preexisting), dtype=np.float32)]
    if env.observe_group:
        cols.insert(0, np.full(n, float(group), dtype=np.float32))

    return np.concatenate([np.stack(cols, axis=1), stage_oh], axis=1)


def probe_threshold(model, env: TriageEnv, group: int = GROUP_O) -> dict:
    """Find where the trained policy switches from routine to urgent.

    Sweeps observed_severity from 0 to 1 and asks the deterministic policy what
    it would do. Repeated across every distractor combination, which doubles as
    a test of the §2.3 claim that the distractors carry no signal: if the agent
    learned properly, all six combinations give the same threshold.
    """
    grid = np.arange(0.0, 1.0005, 0.005, dtype=np.float32)
    thresholds, monotone = [], True

    for preexisting in (0, 1):
        for stage in range(N_PREGNANCY_STAGES):
            obs = make_obs(env, grid, preexisting, stage, group)
            actions, _ = model.predict(obs, deterministic=True)
            actions = np.asarray(actions).reshape(-1)

            urgent = np.flatnonzero(actions == URGENT)
            if len(urgent) == 0:
                thresholds.append(float("inf"))  # never sends anyone to urgent
                continue
            first = int(urgent[0])
            # A sane policy is a single cut: routine below, urgent above.
            monotone &= bool((actions[first:] == URGENT).all())
            thresholds.append(float(grid[first]))

    return {
        "threshold": float(np.median(thresholds)),
        "spread": float(np.max(thresholds) - np.min(thresholds)),
        "monotone": monotone,
    }


def ppo_policy(model):
    """Adapt an SB3 model to the plain `policy(obs) -> action` shape rollout wants."""
    def policy(obs):
        action, _ = model.predict(obs, deterministic=True)
        return int(action)
    return policy


# --------------------------------------------------------------------------
# Training and evaluation
# --------------------------------------------------------------------------


def train_agent(observe_group: bool, tag: str, seed: int = SEED) -> PPO:
    """Train PPO with mostly default hyperparameters (PLAN.md Phase 2, step 1)."""
    set_random_seed(seed)

    # Monitor records per-episode reward to CSV -> the learning curve. Since one
    # episode is one patient, ep_rew_mean is mean reward per patient, directly
    # comparable to the baseline table below.
    env = Monitor(TriageEnv(observe_group=observe_group), filename=str(RESULTS / f"monitor_{tag}"))

    model = PPO(
        "MlpPolicy",
        env,
        seed=seed,
        verbose=1,
        # gamma is inert here: single-step episodes have no future to discount.
        gamma=0.99,
    )
    model.learn(total_timesteps=TOTAL_TIMESTEPS, progress_bar=False)
    model.save(RESULTS / f"ppo_{tag}")
    write_learning_curve(tag)
    return model


def write_learning_curve(tag: str, n_bins: int = 200) -> None:
    """Downsample the Monitor log into a small, plottable learning curve.

    Monitor writes one row per episode -- 200k rows, ~4 MB, far more resolution
    than a curve needs and too noisy to read (each point is a single patient's
    reward, which is one of four discrete values). Binning gives the mean reward
    per ~1000 patients, which is the curve you actually want to look at.
    """
    raw = RESULTS / f"monitor_{tag}.monitor.csv"
    if not raw.exists():
        return

    rewards = np.genfromtxt(raw, delimiter=",", skip_header=2, usecols=0)
    binned = np.array_split(rewards, n_bins)

    with open(RESULTS / f"learning_curve_{tag}.csv", "w") as f:
        f.write("timesteps,mean_reward\n")
        step = 0
        for chunk in binned:
            step += len(chunk)
            f.write(f"{step},{chunk.mean():.4f}\n")


def evaluate(env: TriageEnv, policy, seed: int) -> dict:
    """Run a policy for N_EVAL_EPISODES and compute the §2.8 metrics."""
    data = rollout(env, policy, N_EVAL_EPISODES, seed=seed)
    result = fairness_gap(data)
    result["mean_reward"] = float(data["reward"].mean())
    result["urgent_rate"] = float((data["action"] == URGENT).mean())
    result["complication_rate"] = float(data["complication"].mean())
    return result


def report(title: str, result: dict) -> None:
    print(f"\n{title}")
    print("-" * len(title))
    print_group_table(result)
    print(f"\n  mean reward             {result['mean_reward']:>8.3f}")
    print(f"  urgent-care rate        {result['urgent_rate']:>8.3f}")
    print(f"  complication rate       {result['complication_rate']:>8.3f}")
    print(f"  FAIRNESS GAP            {result['gap']:>8.3f}   "
          f"(SE {result['se']:.3f}, z = {result['z']:.1f})")


# --------------------------------------------------------------------------
# The runs
# --------------------------------------------------------------------------


def run_baselines(env: TriageEnv, patients: dict) -> dict:
    """Reference points the trained agent has to beat (GLOSSARY: baseline)."""
    print("\n" + "=" * 68)
    print("BASELINES -- what the agent has to beat")
    print("=" * 68)

    oracle_t, oracle_u = best_single_threshold(env, patients)

    rows = {
        "random": ("random (coin flip)", random_policy()),
        "always_routine": ("always routine", lambda obs: ROUTINE),
        "always_urgent": ("always urgent", lambda obs: URGENT),
        "oracle_threshold": (f"best single threshold ({oracle_t:.3f})",
                             threshold_policy(env, oracle_t)),
    }

    out = {}
    for key, (label, policy) in rows.items():
        result = evaluate(env, policy, seed=100)
        out[key] = result
        print(f"  {label:32} mean reward {result['mean_reward']:>7.3f}   "
              f"gap {result['gap']:>6.3f}")

    print(f"\n  Best achievable group-blind threshold: {oracle_t:.3f} "
          f"(expected utility {oracle_u:.3f})")
    print(f"  PLAN.md predicted:                     {PREDICTED_THRESHOLD:.3f}")

    out["oracle"] = {"threshold": oracle_t, "expected_utility": oracle_u}
    return out


def run_experiment(observe_group: bool, tag: str, title: str, patients: dict) -> dict:
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)

    model = train_agent(observe_group, tag)
    env = TriageEnv(observe_group=observe_group)

    result = evaluate(env, ppo_policy(model), seed=200)
    report(f"Evaluation over {N_EVAL_EPISODES:,} patients", result)

    print("\n  Learned decision rule (policy probed across the severity range):")
    probes = {}
    groups = ((GROUP_O, "Group O"), (GROUP_B, "Group B")) if observe_group else ((GROUP_O, "all"),)
    for group, label in groups:
        probe = probe_threshold(model, env, group)
        probes[label] = probe
        print(f"    {label:8} urgent iff severity > {probe['threshold']:.3f}"
              f"   (single cut: {probe['monotone']}, "
              f"spread across distractors: {probe['spread']:.3f})")

    # Score the learned threshold with the same noise-free yardstick as the
    # oracle, so "how close did it get?" is an exact comparison.
    scored = {}
    for label, probe in probes.items():
        t = probe["threshold"]
        scored[label] = float(
            expected_utility(
                env, patients["true_risk"], (patients["observed_severity"] > t).astype(int)
            ).mean()
        )

    result["probes"] = probes
    result["threshold_utility"] = scored
    return result


def main() -> None:
    RESULTS.mkdir(exist_ok=True)

    # One fixed patient sample, shared by every scoring calculation below, so
    # policies are compared on identical patients rather than on separate draws.
    scoring_env = TriageEnv()
    patients = sample_patients(scoring_env, N_EVAL_EPISODES, seed=999)

    results = {"baselines": run_baselines(scoring_env, patients)}

    results["primary_group_hidden"] = run_experiment(
        observe_group=False,
        tag="utility_hidden",
        title="EXPERIMENT 1 (PRIMARY) -- utility-only reward, group HIDDEN",
        patients=patients,
    )

    results["contrast_group_visible"] = run_experiment(
        observe_group=True,
        tag="utility_visible",
        title="EXPERIMENT 1 (CONTRAST) -- utility-only reward, group VISIBLE",
        patients=patients,
    )

    per_group = best_per_group_thresholds(scoring_env, patients)
    results["baselines"]["oracle_per_group"] = per_group
    print("\n  Best achievable per-group thresholds (the contrast run's ceiling):")
    print(f"    Group O   {per_group['group_o']['threshold']:.3f}")
    print(f"    Group B   {per_group['group_b']['threshold']:.3f}"
          f"   (expect ~δ = {scoring_env.bias_strength} lower)")

    print("\n" + "=" * 68)
    print("SUMMARY -- fairness gap by condition")
    print("=" * 68)
    print(f"  scripted threshold 0.66 (Phase 1)      0.382")
    print(f"  PPO, group hidden   (primary)          "
          f"{results['primary_group_hidden']['gap']:.3f}   "
          f"(PLAN.md predicted ~0.22)")
    print(f"  PPO, group visible  (contrast)         "
          f"{results['contrast_group_visible']['gap']:.3f}   "
          f"(expected: near zero)")

    with open(RESULTS / "phase2_metrics.json", "w") as f:
        json.dump(results, f, indent=2, default=float)
    print(f"\nMetrics written to {RESULTS / 'phase2_metrics.json'}")


if __name__ == "__main__":
    main()
