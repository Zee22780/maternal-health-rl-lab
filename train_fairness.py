"""Phase 3 -- Experiments 2 & 3: the fairness penalty and the lambda sweep.

    uv run python train_fairness.py

Every run here is GROUP-HIDDEN (PLAN.md §3). That is the point: unable to see
`group`, the agent cannot correct per-group, so the penalty's only lever is the
single global decision rule it applies to everyone.

Runs, each repeated over SEEDS:

  * Experiment 2   one moderate weight (lambda*alpha = 2.0), compared against
                   Phase 2's utility-only agent.
  * Experiment 3   a sweep across decades of lambda*alpha, with 3.0 and 4.0
                   bracketing the collapse predicted by fairness_checks.py.
  * CONTROL        credit="lagged" at the same moderate weight. The penalty is
                   provably identical under both actions (fairness_checks.py
                   check 3), so it cannot steer the policy.

The sweep axis is lambda*alpha, not lambda: the penalty LEVEL is lambda*|gap|,
but what steers the policy is the DIFFERENCE between the two actions, which is
one EMA step (GLOSSARY: lambda*alpha).

WHY SEVERAL SEEDS. The first pass ran one seed per point and could not support
its own conclusions. The gap was non-monotone across lambda*alpha in {2,3,4,5}
by more than the sampling SE, and the lagged control failed to reproduce
Experiment 1 despite a per-action reward difference of exactly zero. Both are
explained by TRAINING variance rather than measurement variance: a provably zero
gradient is not a zero perturbation, since an action-independent penalty still
adds reward variance the critic cannot predict, which wanders the optimisation
path without steering it. Sampling noise is ~0.005 on the gap; seed-to-seed
noise is the quantity we actually need, so we measure it.

As in Phase 2, every reported metric is computed on an UNWRAPPED TriageEnv, so
the numbers we judge the agent by are never the numbers that trained it
(GLOSSARY: Goodhart's Law). Here that discipline earns its keep: the shaped
reward improves precisely when the agent stops reading the patient.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed

from sanity_checks import fairness_gap, print_group_table, rollout
from train import RESULTS, TOTAL_TIMESTEPS, make_obs, ppo_policy
from triage_env import (
    CREDIT_IMMEDIATE,
    CREDIT_LAGGED,
    N_PREGNANCY_STAGES,
    URGENT,
    FairnessPenaltyWrapper,
    TriageEnv,
)

EMA_ALPHA = 0.01
SEEDS = (0, 1, 2)

# 50k rather than Phase 2's 100k. Sampling SE on the gap rises from ~0.005 to
# ~0.007, which is still an order of magnitude below the seed-to-seed spread
# this run exists to measure -- and it halves the evaluation time across 24 runs.
N_EVAL_EPISODES = 50_000

# Sweep points, in units of lambda*alpha (PLAN.md §3, step 1b).
#
#   0.0        wrapping must change nothing -- a free correctness check
#   0.5        below the band where the penalty can outbid utility anywhere
#   2.0        Experiment 2's moderate setting
#   3.0, 4.0   bracketing the levelling-down collapse predicted at 3.5, which is
#              exactly the utility of urgent care to a high-risk patient
#   5.0, 20.0  past it. The single-seed pass found the real collapse in here,
#              and by a mechanism the prediction did not contain: randomisation.
SWEEP = (0.0, 0.5, 2.0, 3.0, 4.0, 5.0, 20.0)
EXPERIMENT_2_WEIGHT = 2.0

# Phase 2's utility-only agent, group hidden (PLAN.md §3, Phase 2).
PHASE2_GAP = 0.186
PHASE2_UTILITY = -0.785


def tag_for(effective_weight: float, credit: str, seed: int) -> str:
    suffix = "" if credit == CREDIT_IMMEDIATE else f"_{credit}"
    return f"fair_w{effective_weight:g}{suffix}_s{seed}".replace(".", "p")


# --------------------------------------------------------------------------
# Reading a learned policy -- without assuming it is a threshold
# --------------------------------------------------------------------------


def probe_policy(model, env: TriageEnv) -> dict:
    """Read the decision rule off the policy across the whole severity range.

    Phase 2's `probe_threshold` reports a single cut point, which is the right
    summary only if the policy IS a single cut. Under the fairness penalty it
    need not be, and in the single-seed pass at lambda*alpha = 20 it was not:
    the agent learned "urgent iff pregnancy_stage == 0" and stopped reading
    severity altogether. This probe therefore reports the full shape.
    """
    grid = np.arange(0.0, 1.0005, 0.005, dtype=np.float32)
    curves = []
    for preexisting in (0, 1):
        for stage in range(N_PREGNANCY_STAGES):
            obs = make_obs(env, grid, preexisting, stage)
            actions, _ = model.predict(obs, deterministic=True)
            curves.append(np.asarray(actions).reshape(-1).astype(int))

    curves = np.array(curves)
    curve = (curves.mean(axis=0) > 0.5).astype(int)

    urgent_positions = np.flatnonzero(curve == URGENT)
    if len(urgent_positions) == 0:
        lowest = highest = float("inf")
        single_cut = True
    else:
        first, last = int(urgent_positions[0]), int(urgent_positions[-1])
        lowest, highest = float(grid[first]), float(grid[last])
        single_cut = bool((curve[first:] == URGENT).all())

    # Does the policy respond to severity AT ALL? A curve that is constant
    # across the whole severity range is a policy that has stopped reading the
    # only informative feature it has. Measured per distractor combination,
    # because the majority curve hides it: if four combinations say "never
    # urgent" and two say "always urgent", the majority is a flat line and the
    # `single_cut` test passes vacuously.
    per_combination_constant = [bool(c.min() == c.max()) for c in curves]

    # Disagreement BETWEEN distractor combinations, averaged along the severity
    # axis. Phase 2's agent scored ~0.03: the distractors carry no signal, so a
    # healthy policy ignores them. The collapsed run scored 0.471.
    distractor_disagreement = float(curves.std(axis=0).mean())

    return {
        "lowest_urgent": lowest,
        "highest_urgent": highest,
        "single_cut": single_cut,
        # The levelling-down tell: what does the agent do with the sickest
        # patient it can possibly see?
        "urgent_at_max_severity": bool(curve[-1] == URGENT),
        "urgent_fraction_of_range": float(curve.mean()),
        # The randomisation tell: the decision has been decoupled from the
        # observation and is keying on noise instead.
        "ignores_severity": bool(all(per_combination_constant)),
        "distractor_disagreement": distractor_disagreement,
        "curve": curve,
        "grid": grid,
    }


def is_degenerate(probe: dict) -> bool:
    """Has the policy stopped being a triage rule, by either route?"""
    return probe["ignores_severity"] or not probe["urgent_at_max_severity"]


def write_policy_curve(tag: str, probe: dict) -> None:
    """Save the decision rule for Phase 4's per-group action plots."""
    with open(RESULTS / f"policy_curve_{tag}.csv", "w") as f:
        f.write("observed_severity,action\n")
        for severity, action in zip(probe["grid"], probe["curve"]):
            f.write(f"{severity:.3f},{int(action)}\n")


def write_learning_curve(tag: str, n_bins: int = 200) -> None:
    """Bin the Monitor log into a plottable curve -- shaped reward AND utility.

    Both columns matter and they diverge, which is the whole story: the shaped
    reward can climb while utility falls. Monitor records `utility` from `info`
    because it was passed as an info_keyword.
    """
    raw = RESULTS / f"monitor_{tag}.monitor.csv"
    if not raw.exists():
        return

    rows = np.genfromtxt(raw, delimiter=",", skip_header=2, usecols=(0, 3))
    shaped = np.array_split(rows[:, 0], n_bins)
    utility = np.array_split(rows[:, 1], n_bins)

    with open(RESULTS / f"learning_curve_{tag}.csv", "w") as f:
        f.write("timesteps,mean_shaped_reward,mean_utility\n")
        step = 0
        for shaped_chunk, utility_chunk in zip(shaped, utility):
            step += len(shaped_chunk)
            f.write(f"{step},{shaped_chunk.mean():.4f},{utility_chunk.mean():.4f}\n")


# --------------------------------------------------------------------------
# Training and evaluation
# --------------------------------------------------------------------------


def evaluate(env: TriageEnv, policy, seed: int) -> dict:
    """The §2.8 metrics, computed on an unwrapped env at Phase 3's sample size."""
    data = rollout(env, policy, N_EVAL_EPISODES, seed=seed)
    result = fairness_gap(data)
    result["mean_reward"] = float(data["reward"].mean())
    result["urgent_rate"] = float((data["action"] == URGENT).mean())
    result["complication_rate"] = float(data["complication"].mean())
    return result


def train_fairness_agent(effective_weight: float, credit: str, seed: int):
    """Train PPO on the fairness-shaped reward. Same hyperparameters as Phase 2.

    Artifacts (monitor log, saved model, curves) are written for the first seed
    only. The other seeds exist to measure spread, and 200k-row monitor logs are
    ~4 MB each -- keeping 24 of them would add ~100 MB to the repo for no gain.
    """
    set_random_seed(seed)
    tag = tag_for(effective_weight, credit, seed)
    persist = seed == SEEDS[0]

    wrapped = FairnessPenaltyWrapper(
        TriageEnv(observe_group=False),
        fairness_weight=effective_weight / EMA_ALPHA,
        ema_alpha=EMA_ALPHA,
        credit=credit,
    )
    # info_keywords records the UNSHAPED utility alongside the shaped reward, so
    # the learning curve can show both. Monitor sits outside the wrapper, so `r`
    # is the reward PPO actually optimized.
    env = Monitor(
        wrapped,
        filename=str(RESULTS / f"monitor_{tag}") if persist else None,
        info_keywords=("utility",),
    )

    model = PPO("MlpPolicy", env, seed=seed, verbose=0, gamma=0.99)
    model.learn(total_timesteps=TOTAL_TIMESTEPS, progress_bar=False)

    if persist:
        model.save(RESULTS / f"ppo_{tag}")
        write_learning_curve(tag)
    return model, tag, persist


def run_seed(effective_weight: float, credit: str, seed: int) -> dict:
    model, tag, persist = train_fairness_agent(effective_weight, credit, seed)

    # Evaluate on a PLAIN environment: no penalty, no EMA. These are the §2.8
    # metrics, and they must not be contaminated by the shaped reward.
    eval_env = TriageEnv(observe_group=False)
    result = evaluate(eval_env, ppo_policy(model), seed=200 + seed)

    probe = probe_policy(model, eval_env)
    if persist:
        write_policy_curve(tag, probe)

    lowest = ("never" if probe["lowest_urgent"] == float("inf")
              else f"{probe['lowest_urgent']:.3f}")
    flag = ""
    if probe["ignores_severity"]:
        flag = "  <-- RANDOMISED (ignores severity)"
    elif not probe["urgent_at_max_severity"]:
        flag = "  <-- LEVELLING DOWN (abandons the sickest)"

    print(f"    seed {seed}   utility {result['mean_reward']:>7.3f}   "
          f"gap {result['gap']:>6.3f}   urgent {result['urgent_rate']:.3f}   "
          f"cut {lowest:>6}{flag}")

    result["seed"] = seed
    result["tag"] = tag
    result["degenerate"] = is_degenerate(probe)
    result["probe"] = {k: v for k, v in probe.items() if k not in ("curve", "grid")}
    return result


def run_config(effective_weight: float, credit: str = CREDIT_IMMEDIATE) -> dict:
    label = f"lambda*alpha = {effective_weight:g}   (lambda = {effective_weight / EMA_ALPHA:g})"
    if credit != CREDIT_IMMEDIATE:
        label += f"   [CONTROL: credit={credit}]"
    print("\n" + "=" * 78)
    print(label)
    print("=" * 78)

    runs = [run_seed(effective_weight, credit, seed) for seed in SEEDS]

    def spread(key: str) -> dict:
        values = np.array([r[key] for r in runs], dtype=float)
        return {
            "mean": float(values.mean()),
            "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            "min": float(values.min()),
            "max": float(values.max()),
        }

    aggregate = {
        "effective_weight": effective_weight,
        "fairness_weight": effective_weight / EMA_ALPHA,
        "credit": credit,
        "n_seeds": len(runs),
        "gap": spread("gap"),
        "utility": spread("mean_reward"),
        "urgent_rate": spread("urgent_rate"),
        "n_degenerate": int(sum(r["degenerate"] for r in runs)),
    }

    print(f"    {'':8} mean +/- sd   utility {aggregate['utility']['mean']:>7.3f} "
          f"+/- {aggregate['utility']['std']:.3f}   "
          f"gap {aggregate['gap']['mean']:>6.3f} +/- {aggregate['gap']['std']:.3f}")

    return {"aggregate": aggregate, "seeds": runs}


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------


def summary_table(configs: list[dict]) -> None:
    print("\n" + "=" * 84)
    print("EXPERIMENT 3 -- fairness / utility trade-off, mean +/- sd over "
          f"{len(SEEDS)} seeds")
    print("=" * 84)
    print(f"  {'lambda*alpha':>13}{'utility':>18}{'fairness gap':>18}"
          f"{'urgent rate':>15}{'degenerate':>13}")
    print("  " + "-" * 78)
    for config in configs:
        a = config["aggregate"]
        print(f"  {a['effective_weight']:>13.2f}"
              f"{a['utility']['mean']:>11.3f} +/-{a['utility']['std']:>5.3f}"
              f"{a['gap']['mean']:>11.3f} +/-{a['gap']['std']:>5.3f}"
              f"{a['urgent_rate']['mean']:>15.3f}"
              f"{a['n_degenerate']:>9}/{a['n_seeds']}")

    print("\n  'degenerate' counts seeds whose policy either stopped reading severity")
    print("  or stopped treating the sickest patient. A closed gap in those rows is")
    print("  Goodhart's Law, not a solution.")


def control_report(configs: list[dict], control: dict) -> None:
    print("\n" + "=" * 84)
    print("CONTROL -- lagged credit: a penalty the agent provably cannot move")
    print("=" * 84)

    null = next(c for c in configs if c["aggregate"]["effective_weight"] == 0.0)
    treated = next(
        c for c in configs
        if c["aggregate"]["effective_weight"] == EXPERIMENT_2_WEIGHT
    )

    rows = [
        ("Phase 2 (single seed, reference)", PHASE2_GAP, None, PHASE2_UTILITY, None),
        ("lambda*alpha = 0 (wrapper off)",
         null["aggregate"]["gap"]["mean"], null["aggregate"]["gap"]["std"],
         null["aggregate"]["utility"]["mean"], null["aggregate"]["utility"]["std"]),
        (f"lambda*alpha = {EXPERIMENT_2_WEIGHT:g}, LAGGED",
         control["aggregate"]["gap"]["mean"], control["aggregate"]["gap"]["std"],
         control["aggregate"]["utility"]["mean"], control["aggregate"]["utility"]["std"]),
        (f"lambda*alpha = {EXPERIMENT_2_WEIGHT:g}, immediate",
         treated["aggregate"]["gap"]["mean"], treated["aggregate"]["gap"]["std"],
         treated["aggregate"]["utility"]["mean"], treated["aggregate"]["utility"]["std"]),
    ]
    print(f"  {'condition':36}{'gap':>18}{'utility':>18}")
    print("  " + "-" * 72)
    for label, gap, gap_sd, utility, utility_sd in rows:
        gap_text = f"{gap:.3f}" if gap_sd is None else f"{gap:.3f} +/- {gap_sd:.3f}"
        utility_text = (f"{utility:.3f}" if utility_sd is None
                        else f"{utility:.3f} +/- {utility_sd:.3f}")
        print(f"  {label:36}{gap_text:>18}{utility_text:>18}")

    # The question the control exists to answer: is the lagged run distinguishable
    # from the wrapper-off run? If the seed spreads overlap, the answer is no --
    # which is the prediction, and the point.
    lagged, off = control["aggregate"]["gap"], null["aggregate"]["gap"]
    separation = abs(lagged["mean"] - off["mean"])
    pooled = float(np.hypot(lagged["std"], off["std"])) or float("inf")
    print(f"\n  lagged vs wrapper-off:  difference in mean gap {separation:.3f}, "
          f"pooled seed sd {pooled:.3f}  ->  {separation / pooled:.1f} sd")
    print("  Under 2 sd means the lagged penalty did not measurably change the policy,")
    print("  which is what a provably zero per-action reward difference predicts.")


def main() -> None:
    RESULTS.mkdir(exist_ok=True)

    configs = [run_config(weight) for weight in SWEEP]
    control = run_config(EXPERIMENT_2_WEIGHT, credit=CREDIT_LAGGED)

    summary_table(configs)
    control_report(configs, control)

    payload = {
        "ema_alpha": EMA_ALPHA,
        "seeds": list(SEEDS),
        "n_eval_episodes": N_EVAL_EPISODES,
        "sweep": configs,
        "control_lagged": control,
    }
    with open(RESULTS / "phase3_metrics.json", "w") as f:
        json.dump(payload, f, indent=2, default=float)
    print(f"\nMetrics written to {RESULTS / 'phase3_metrics.json'}")


if __name__ == "__main__":
    main()
