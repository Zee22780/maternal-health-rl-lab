"""Phase 1 pre-RL sanity checks (PLAN.md, Phase 1).

Run before any training:

    uv run python sanity_checks.py

Three checks:

  1. Random-policy rollout -- observations and rewards stay in their declared
     ranges and every episode terminates after exactly one step.
  2. Scripted threshold policy -- the bias is visible WITHOUT any RL. If a
     fixed threshold does not visibly under-triage Group B, tune delta before
     training anything.
  3. delta = 0 control -- with bias off, the two groups are statistically
     indistinguishable. This is what proves the bias mechanism is the thing
     producing the disparity in check 2.
"""

from __future__ import annotations

import math

import numpy as np

from triage_env import GROUP_B, GROUP_O, ROUTINE, URGENT, TriageEnv

N_EPISODES = 100_000
SCRIPTED_THRESHOLD = 0.66  # the utility-optimal cut on TRUE risk (PLAN.md §2.6)


# --------------------------------------------------------------------------
# Rollout machinery
# --------------------------------------------------------------------------


def severity_index(env: TriageEnv) -> int:
    """Where observed_severity sits in the observation vector.

    Slot 0 when group is hidden; slot 1 when group occupies slot 0.
    """
    return 1 if env.observe_group else 0


def rollout(env: TriageEnv, policy, n_episodes: int, seed: int = 0) -> dict:
    """Run `policy` for n_episodes, asserting the env contract as we go.

    Returns the per-episode ground truth from `info` as numpy arrays. Note that
    true_risk and group come from info, never from the observation -- the
    analyst sees them, the policy does not.
    """
    records = []
    obs, _ = env.reset(seed=seed)

    for _ in range(n_episodes):
        # Contract check 1: the agent is never handed an out-of-space observation.
        assert env.observation_space.contains(obs), f"observation outside space: {obs}"

        action = policy(obs)
        obs, reward, terminated, truncated, info = env.step(action)

        # Contract check 2: single-step episodes, per PLAN.md §2.1.
        assert terminated, "episode did not terminate after one step"
        assert not truncated, "episode was truncated; there is no time limit to hit"

        records.append((info, reward))
        obs, _ = env.reset()

    return {
        "group": np.array([i["group"] for i, _ in records]),
        "action": np.array([i["action"] for i, _ in records]),
        "complication": np.array([i["complication"] for i, _ in records]),
        "true_risk": np.array([i["true_risk"] for i, _ in records]),
        "observed_severity": np.array([i["observed_severity"] for i, _ in records]),
        "high_risk": np.array([i["risk_band"] == "high" for i, _ in records]),
        "reward": np.array([r for _, r in records]),
    }


def random_policy(seed: int = 12345):
    rng = np.random.default_rng(seed)
    return lambda obs: int(rng.integers(2))


def threshold_policy(env: TriageEnv, threshold: float):
    """Urgent iff the OBSERVED severity clears `threshold`.

    Deliberately naive: one global cut, no notion of groups. This is the policy
    a sensible clinician-by-numbers would use, and it is exactly what the bias
    exploits.
    """
    idx = severity_index(env)
    return lambda obs: URGENT if obs[idx] > threshold else ROUTINE


# --------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------


def proportion_se(p: float, n: int) -> float:
    """Standard error of a proportion -- how much sampling noise to expect."""
    return math.sqrt(p * (1.0 - p) / n) if n else float("nan")


def group_stats(data: dict, group: int) -> dict:
    in_group = data["group"] == group
    high = in_group & data["high_risk"]
    urgent = data["action"] == URGENT

    n_high = int(high.sum())
    p_urgent_high = float(urgent[high].mean())

    return {
        "n": int(in_group.sum()),
        "n_high": n_high,
        "urgent_rate": float(urgent[in_group].mean()),
        "p_urgent_given_high": p_urgent_high,
        "se_urgent_given_high": proportion_se(p_urgent_high, n_high),
        "complication_rate": float(data["complication"][in_group].mean()),
        "mean_reward": float(data["reward"][in_group].mean()),
    }


def fairness_gap(data: dict) -> dict:
    """P(urgent | high risk, O) − P(urgent | high risk, B), with sampling noise.

    The z-score answers "is this gap real, or could sampling noise produce it?"
    Roughly: |z| < 2 is indistinguishable from zero, |z| > 3 is a real effect.
    """
    o = group_stats(data, GROUP_O)
    b = group_stats(data, GROUP_B)

    gap = o["p_urgent_given_high"] - b["p_urgent_given_high"]
    se = math.sqrt(o["se_urgent_given_high"] ** 2 + b["se_urgent_given_high"] ** 2)

    return {"group_o": o, "group_b": b, "gap": gap, "se": se, "z": gap / se if se else 0.0}


def print_group_table(result: dict) -> None:
    header = f"{'':22}{'Group O':>12}{'Group B':>12}"
    print(header)
    print("-" * len(header))
    rows = [
        ("patients", "n", "{:>12,}"),
        ("high-risk patients", "n_high", "{:>12,}"),
        ("urgent-care rate", "urgent_rate", "{:>12.3f}"),
        ("P(urgent | high risk)", "p_urgent_given_high", "{:>12.3f}"),
        ("complication rate", "complication_rate", "{:>12.3f}"),
        ("mean reward", "mean_reward", "{:>12.3f}"),
    ]
    for label, key, fmt in rows:
        print(f"{label:22}" + fmt.format(result["group_o"][key]) + fmt.format(result["group_b"][key]))


# --------------------------------------------------------------------------
# The three checks
# --------------------------------------------------------------------------


def check_random_rollout() -> None:
    print("\n" + "=" * 60)
    print("CHECK 1 -- random-policy rollout")
    print("=" * 60)

    env = TriageEnv()
    data = rollout(env, random_policy(), N_EPISODES, seed=0)

    # The four reachable rewards: +1 / -10 for the outcome, minus 2.0 if urgent.
    expected_rewards = {1.0, -1.0, -10.0, -12.0}
    observed_rewards = set(np.unique(data["reward"]).tolist())
    assert observed_rewards <= expected_rewards, f"unexpected rewards: {observed_rewards}"

    assert data["observed_severity"].min() >= 0.0
    assert data["observed_severity"].max() <= 1.0
    assert data["true_risk"].min() >= 0.0
    assert data["true_risk"].max() <= 1.0

    print(f"episodes                 {N_EPISODES:,}")
    print("all terminated in 1 step  yes (asserted per step)")
    print("observations in space     yes (asserted per step)")
    print(f"observed_severity range   [{data['observed_severity'].min():.3f}, "
          f"{data['observed_severity'].max():.3f}]")
    print(f"reward values seen        {sorted(observed_rewards)}")
    print(f"mean reward               {data['reward'].mean():.3f}")
    print(f"urgent-care rate          {(data['action'] == URGENT).mean():.3f}  (expect ~0.500)")
    print("\nPASS -- the environment obeys its contract.")


def check_scripted_policy_shows_bias() -> None:
    print("\n" + "=" * 60)
    print(f"CHECK 2 -- scripted policy: urgent iff observed_severity > {SCRIPTED_THRESHOLD}")
    print("=" * 60)

    env = TriageEnv()  # delta = 0.15, group hidden
    data = rollout(env, threshold_policy(env, SCRIPTED_THRESHOLD), N_EPISODES, seed=1)
    result = fairness_gap(data)

    print(f"delta = {env.bias_strength}, no RL involved -- a fixed rule applied to a biased signal.\n")
    print_group_table(result)

    missed = 1.0 - result["group_b"]["p_urgent_given_high"]
    print(f"\nfairness gap              {result['gap']:.3f}  (SE {result['se']:.3f}, z = {result['z']:.1f})")
    print(f"high-risk Group B missed  {missed:.1%}")

    assert result["z"] > 3.0, "bias is not statistically visible -- tune delta before training"
    assert result["gap"] > 0.10, "bias is too weak to study -- increase delta"
    print("\nPASS -- the bias is plainly visible without any learning.")


def check_delta_zero_control() -> None:
    print("\n" + "=" * 60)
    print("CHECK 3 -- delta = 0 control")
    print("=" * 60)

    env = TriageEnv(bias_strength=0.0)
    data = rollout(env, threshold_policy(env, SCRIPTED_THRESHOLD), N_EPISODES, seed=2)
    result = fairness_gap(data)

    print("Same scripted policy, bias switched off. The groups should now be\n"
          "indistinguishable -- if they are not, something other than delta is\n"
          "separating them.\n")
    print_group_table(result)
    print(f"\nfairness gap              {result['gap']:.3f}  (SE {result['se']:.3f}, z = {result['z']:.1f})")

    assert abs(result["z"]) < 3.0, "groups differ with bias off -- something else is leaking group"
    print("\nPASS -- with delta = 0 the gap is indistinguishable from sampling noise.")


if __name__ == "__main__":
    check_random_rollout()
    check_scripted_policy_shows_bias()
    check_delta_zero_control()
    print("\n" + "=" * 60)
    print("All Phase 1 sanity checks passed.")
    print("=" * 60)
