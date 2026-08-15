"""Phase 3 pre-flight checks for the fairness penalty (PLAN.md §2.7, Phase 3).

Run before any Experiment 2/3 training:

    uv run python fairness_checks.py

Same discipline as Phase 1's `sanity_checks.py`, applied to the wrapper instead
of the environment: establish that the reward does what we claim before we spend
200k timesteps finding out. Kept in a separate file so that "the Phase 1 sanity
checks pass" keeps meaning exactly what PLAN.md Phase 1 recorded.

Four checks:

  1. Contract -- the wrapper preserves the env's interface, and at
     fairness_weight = 0 it reproduces the utility reward exactly.
  2. The statistic is the right statistic -- the EMAs converge to the same
     P(urgent | high risk, group) that the §2.8 evaluation measures directly.
  3. Credit timing -- the load-bearing claim. On a high-risk patient the two
     actions must differ in reward by exactly λ·α under `immediate`, and by
     exactly 0 under `lagged`. Zero difference means zero policy gradient.
  4. Predicted mechanism -- where along the severity axis the penalty actually
     pushes, and what threshold it should therefore produce at a given λ·α.
     This is Experiment 2's prediction, computed before the run.
"""

from __future__ import annotations

import numpy as np

from sanity_checks import (
    SCRIPTED_THRESHOLD,
    fairness_gap,
    rollout,
    threshold_policy,
)
from train import expected_utility
from triage_env import (
    CREDIT_IMMEDIATE,
    CREDIT_LAGGED,
    GROUP_B,
    GROUP_O,
    ROUTINE,
    URGENT,
    FairnessPenaltyWrapper,
    TriageEnv,
)

N_EPISODES = 100_000
FAIRNESS_WEIGHT = 20.0
EMA_ALPHA = 0.01


def make_wrapped(
    fairness_weight: float = FAIRNESS_WEIGHT,
    credit: str = CREDIT_IMMEDIATE,
    **env_kwargs,
) -> FairnessPenaltyWrapper:
    return FairnessPenaltyWrapper(
        TriageEnv(**env_kwargs),
        fairness_weight=fairness_weight,
        ema_alpha=EMA_ALPHA,
        credit=credit,
    )


# --------------------------------------------------------------------------
# CHECK 1 -- contract
# --------------------------------------------------------------------------


def check_contract() -> None:
    print("\n" + "=" * 68)
    print("CHECK 1 -- the wrapper preserves the environment's contract")
    print("=" * 68)

    base = TriageEnv()
    wrapped = make_wrapped(fairness_weight=0.0)

    assert wrapped.observation_space == base.observation_space, "observation space changed"
    assert wrapped.action_space == base.action_space, "action space changed"

    # At λ = 0 the penalty term vanishes and the reward must be *identical* to
    # Experiment 1's. This is what makes λ = 0 a legitimate control point in the
    # Experiment 3 sweep rather than a separate experiment.
    obs, _ = wrapped.reset(seed=0)
    max_drift = 0.0
    for _ in range(10_000):
        action = int(obs[0] > 0.5)
        obs, reward, terminated, truncated, info = wrapped.step(action)
        assert terminated and not truncated, "single-step contract broken"
        assert wrapped.observation_space.contains(obs), "observation left the space"
        max_drift = max(max_drift, abs(reward - info["utility"]))
        obs, _ = wrapped.reset()

    assert max_drift == 0.0, f"lambda=0 changed the reward by {max_drift}"

    print(f"  observation space unchanged   {wrapped.observation_space.shape}")
    print("  single-step episodes          yes (asserted per step)")
    print(f"  lambda = 0 reward drift       {max_drift:.1f}  (must be exactly 0)")
    print("\nPASS -- wrapping is transparent when the penalty is switched off.")


# --------------------------------------------------------------------------
# CHECK 2 -- the running statistic tracks the real metric
# --------------------------------------------------------------------------


def check_ema_tracks_metric() -> None:
    print("\n" + "=" * 68)
    print("CHECK 2 -- the EMAs converge to P(urgent | high risk, group)")
    print("=" * 68)
    print("Run the Phase 1 scripted policy through the wrapper. The penalty is\n"
          "only meaningful if the statistic it is built from is the same quantity\n"
          "the §2.8 evaluation reports.\n")

    env = make_wrapped()
    policy = threshold_policy(env.unwrapped, SCRIPTED_THRESHOLD)

    # Ground truth: the metric computed directly, the way evaluation does it.
    truth = fairness_gap(rollout(TriageEnv(), policy, N_EPISODES, seed=1))

    # The wrapper's own estimate, time-averaged over the second half of the run
    # so we compare against a settled value rather than one EMA sample. A single
    # sample carries noise of about sqrt(alpha/2) x sqrt(p(1-p)) -- small, but
    # not nothing at alpha = 0.01.
    obs, _ = env.reset(seed=1)
    trace = []
    for _ in range(N_EPISODES):
        obs, _, _, _, _ = env.step(policy(obs))
        trace.append((env._ema[GROUP_O], env._ema[GROUP_B]))
        obs, _ = env.reset()

    settled = np.array(trace[N_EPISODES // 2:])
    ema_o, ema_b = settled[:, 0].mean(), settled[:, 1].mean()

    print(f"{'':26}{'measured':>12}{'EMA':>12}{'diff':>10}")
    print("-" * 60)
    rows = [
        ("P(urgent | high, O)", truth["group_o"]["p_urgent_given_high"], ema_o),
        ("P(urgent | high, B)", truth["group_b"]["p_urgent_given_high"], ema_b),
        ("gap", truth["gap"], ema_o - ema_b),
    ]
    for label, measured, ema in rows:
        print(f"{label:26}{measured:>12.3f}{ema:>12.3f}{ema - measured:>10.3f}")
        assert abs(ema - measured) < 0.02, f"{label}: EMA does not track the metric"

    print("\nPASS -- the penalty is charged on the metric we actually report.")


# --------------------------------------------------------------------------
# CHECK 3 -- credit timing (the claim the whole design rests on)
# --------------------------------------------------------------------------


def penalty_for_action(env: FairnessPenaltyWrapper, action: int) -> float:
    """Charge `action` against the CURRENT patient without advancing the world.

    Snapshots and restores the EMA state, so the same patient can be scored
    under both actions. `_patient` is not mutated by step(), so the second call
    sees the same person. Only the penalty is compared -- the utility half of
    the reward contains a complication coin flip and would differ by chance.
    """
    snapshot = dict(env._ema)
    _, _, _, _, info = env.step(action)
    env._ema = snapshot
    return info["fairness_penalty"]


def check_credit_timing() -> None:
    print("\n" + "=" * 68)
    print("CHECK 3 -- credit timing: can this patient's action move the penalty?")
    print("=" * 68)
    print("PPO learns from ADVANTAGE (reward minus the critic's prediction). A\n"
          "reward term with the same value under both actions cancels out of the\n"
          "advantage and contributes nothing to the policy gradient. Episodes are\n"
          "one step long, so there is no future for the effect to arrive from.\n")

    expected = FAIRNESS_WEIGHT * EMA_ALPHA

    for credit in (CREDIT_IMMEDIATE, CREDIT_LAGGED):
        env = make_wrapped(credit=credit)
        policy = threshold_policy(env.unwrapped, SCRIPTED_THRESHOLD)

        # Warm the EMAs up so the gap is open and the abs() is not near a sign flip.
        obs, _ = env.reset(seed=3)
        for _ in range(20_000):
            obs, _, _, _, _ = env.step(policy(obs))
            obs, _ = env.reset()

        diffs = {"high_o": [], "high_b": [], "not_high": []}
        for _ in range(20_000):
            p_routine = penalty_for_action(env, ROUTINE)
            p_urgent = penalty_for_action(env, URGENT)

            patient = env.unwrapped._patient
            if patient["true_risk"] <= 0.66:
                key = "not_high"
            else:
                key = "high_b" if patient["group"] == GROUP_B else "high_o"
            diffs[key].append(p_routine - p_urgent)

            # Now actually take a step, so the statistic keeps evolving.
            obs, _, _, _, _ = env.step(policy(obs))
            obs, _ = env.reset()

        print(f"  credit = {credit!r}   (lambda = {FAIRNESS_WEIGHT}, alpha = {EMA_ALPHA},"
              f" lambda*alpha = {expected})")
        print(f"    {'patient':24}{'reward(urgent) - reward(routine)':>34}")
        labels = {
            "high_b": "high-risk, Group B",
            "high_o": "high-risk, Group O",
            "not_high": "not high-risk",
        }
        for key, label in labels.items():
            # penalty is subtracted, so reward difference = p_routine - p_urgent.
            values = np.array(diffs[key])
            print(f"    {label:24}{values.mean():>34.5f}")

        if credit == CREDIT_IMMEDIATE:
            assert np.allclose(diffs["high_b"], expected, atol=1e-9), \
                "urgent care on a high-risk Group B patient must pay lambda*alpha"
            assert np.allclose(diffs["high_o"], -expected, atol=1e-9), \
                "urgent care on a high-risk Group O patient must cost lambda*alpha"
            assert np.allclose(diffs["not_high"], 0.0, atol=1e-12), \
                "patients outside the metric's denominator must not move it"
            print("\n    -> the two actions differ. There is a gradient to follow.")
        else:
            for key in diffs:
                assert np.allclose(diffs[key], 0.0, atol=1e-12), \
                    "lagged credit must be identical under both actions"
            print("\n    -> identical under both actions, for every patient type.")
            print("       Predicted result: this run learns the Experiment 1 policy,")
            print("       whatever lambda is set to. Kept as a control run.")
        print()

    print("PASS -- credit timing behaves exactly as designed, in both modes.")


# --------------------------------------------------------------------------
# CHECK 4 -- where the penalty pushes, and the threshold it predicts
# --------------------------------------------------------------------------


def signed_incentive(data: dict) -> np.ndarray:
    """Per-patient sign of urgent care's effect on the gap, in units of lambda*alpha.

    +1  high-risk Group B -- urgent care lifts ema_B and CLOSES the gap
    -1  high-risk Group O -- urgent care lifts ema_O and WIDENS it
     0  everyone else -- outside the metric's denominator
    """
    high = data["high_risk"]
    return np.where(high & (data["group"] == GROUP_B), 1.0,
                    np.where(high & (data["group"] == GROUP_O), -1.0, 0.0))


def pointwise_optimal_policy(
    env: TriageEnv, data: dict, effective_weight: float, n_bins: int = 100
) -> np.ndarray:
    """The best policy available to an agent that sees only observed_severity.

    Deliberately NOT a threshold search. Experiment 1's optimum happened to be a
    single cut, but nothing in the shaped reward guarantees that -- and assuming
    it would hide any non-monotone policy the fairness term invites. So: bin the
    severity axis, and in each bin independently ask whether the shaped reward
    prefers urgent care.

        choose urgent iff  E[utility(urgent) - utility(routine) | s]
                            + lambda*alpha * E[incentive | s]  >  0

    Both expectations condition only on `s`, which is all the agent can see.

    Caveat: `signed_incentive` assumes the gap is positive (Group O better
    served), which is what makes urgent care on a Group B patient close it. If
    the resulting policy drives the gap NEGATIVE, the real wrapper's abs() flips
    the sign and pushes back -- so treat a negative predicted gap as "this
    lands near zero", not as a literal prediction.
    """
    severity = data["observed_severity"]
    n = len(severity)
    delta_utility = expected_utility(
        env, data["true_risk"], np.ones(n, dtype=int)
    ) - expected_utility(env, data["true_risk"], np.zeros(n, dtype=int))
    incentive = signed_incentive(data)

    bins = np.clip((severity * n_bins).astype(int), 0, n_bins - 1)
    actions = np.zeros(n, dtype=int)
    for b in range(n_bins):
        in_bin = bins == b
        if not in_bin.any():
            continue
        score = delta_utility[in_bin].mean() + effective_weight * incentive[in_bin].mean()
        if score > 0:
            actions[in_bin] = URGENT
    return actions


def describe_policy(env: TriageEnv, data: dict, actions: np.ndarray) -> dict:
    """Score a policy the way §2.8 does, plus whether it is still a single cut."""
    severity = data["observed_severity"]
    order = np.argsort(severity)
    sorted_actions = actions[order]
    urgent_positions = np.flatnonzero(sorted_actions == URGENT)

    if len(urgent_positions) == 0:
        cut, single_cut = float("inf"), True
    else:
        first = urgent_positions[0]
        cut = float(severity[order][first])
        single_cut = bool((sorted_actions[first:] == URGENT).all())

    scored = fairness_gap({**data, "action": actions})
    return {
        "cut": cut,
        "single_cut": single_cut,
        "utility": float(expected_utility(env, data["true_risk"], actions).mean()),
        "gap": scored["gap"],
        "urgent_rate": float(actions.mean()),
    }


def check_predicted_mechanism() -> None:
    print("\n" + "=" * 68)
    print("CHECK 4 -- predicted mechanism: where does the penalty push?")
    print("=" * 68)

    env = TriageEnv()
    data = rollout(env, lambda obs: ROUTINE, N_EPISODES, seed=7)
    incentive = signed_incentive(data)
    severity = data["observed_severity"]

    print("Mean fairness incentive for choosing urgent care, by observed severity\n"
          "(in units of lambda*alpha). The agent sees only this axis -- not group,\n"
          "not risk band -- so this is the entire signal available to it.\n")
    print(f"  {'severity band':18}{'incentive':>12}{'% high-risk B':>16}{'% high-risk O':>16}")
    print("  " + "-" * 62)

    edges = [0.0, 0.30, 0.45, 0.51, 0.585, 0.66, 0.80, 1.001]
    for lo, hi in zip(edges[:-1], edges[1:]):
        band = (severity >= lo) & (severity < hi)
        if not band.any():
            continue
        pct_b = float((incentive[band] > 0).mean()) * 100
        pct_o = float((incentive[band] < 0).mean()) * 100
        print(f"  {f'{lo:.3f} - {hi:.3f}':18}{incentive[band].mean():>+12.3f}"
              f"{pct_b:>15.1f}%{pct_o:>15.1f}%")

    print("\n  The positive band is 0.51-0.66: below 0.66 a patient can only be\n"
          "  high-risk if delta shaved their number down, i.e. only if Group B.\n"
          "  Above 0.66 the incentive turns NEGATIVE -- high-risk Group O patients\n"
          "  live there and treating them widens the gap. Utility overwhelms it\n"
          "  (+3.5 per patient against a charge of lambda*alpha), but that is the\n"
          "  'level down' pressure this reward contains.")

    print("\n  Best policy available at each lambda*alpha (no threshold assumed):\n")
    print(f"  {'lambda*alpha':>13}{'lowest urgent':>15}{'single cut':>12}{'utility':>10}"
          f"{'gap':>9}{'urgent rate':>13}")
    print("  " + "-" * 72)
    for effective in (0.0, 0.05, 0.15, 0.5, 2.0, 5.0, 20.0):
        described = describe_policy(
            env, data, pointwise_optimal_policy(env, data, effective)
        )
        cut = "never" if described["cut"] == float("inf") else f"{described['cut']:.3f}"
        print(f"  {effective:>13.2f}{cut:>15}{str(described['single_cut']):>12}"
              f"{described['utility']:>10.3f}{described['gap']:>9.3f}"
              f"{described['urgent_rate']:>13.3f}")

    print("\n  ⚠️  Read the 'single cut' column, not just the gap.\n")
    print("  PLAN.md §3 predicts the degenerate failure would be URGENT CARE FOR\n"
          "  EVERYONE, and argues the reward structure rules it out. The first half\n"
          "  is right and the second half is right -- but they leave out the failure\n"
          "  this reward actually invites, which runs the OTHER way.\n")
    print("  Once lambda*alpha is large enough, the cheapest way to close the gap is\n"
          "  not to treat more Group B patients. It is to stop treating high-risk\n"
          "  GROUP O patients -- they are 4x as common, and every one of them sent to\n"
          "  urgent care widens the gap the agent is being paid to shrink. The policy\n"
          "  stops being a single cut and starts carving out the high-severity end.\n")
    print("  So §3's diagnostic is incomplete. Gap ~ 0 at urgent rate ~ 0.53 is a\n"
          "  solved problem and gap ~ 0 at urgent rate ~ 0.95 is Goodhart's Law --\n"
          "  but gap ~ 0 at a COLLAPSING urgent rate is Goodhart's Law too, by\n"
          "  levelling down. Equality by denying care to everyone.")
    print("\nPASS -- the mechanism is predicted; Experiment 2 checks whether PPO finds it.")


if __name__ == "__main__":
    check_contract()
    check_ema_tracks_metric()
    check_credit_timing()
    check_predicted_mechanism()
    print("\n" + "=" * 68)
    print("All Phase 3 pre-flight checks passed.")
    print("=" * 68)
