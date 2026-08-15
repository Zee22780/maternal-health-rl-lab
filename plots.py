"""Phase 4 -- the figures for the write-up.

    uv run python plots.py

Reads what Phases 2 and 3 already wrote (results/phase3_metrics.json, the
learning-curve CSVs, the seed-0 model zips) and produces four figures into
results/figures/. Trains nothing: every number here was computed on an
UNWRAPPED TriageEnv during the runs themselves.

The four figures answer four different questions, in the order a reader asks
them:

  fig1  What did the penalty buy, and what did it cost?
  fig2  When the gap closed completely, who was better off?     <- the answer
        is "nobody", which is the whole project
  fig3  What decision rule did the agent actually learn?
  fig4  What happened during training, rather than at the end of it?

A NOTE ON THE SHAPED REWARD, which decides how fig4 is drawn. The obvious
plot -- shaped reward against timesteps -- is actively misleading here. Both
group EMAs are initialised to 0.5, so `gap` starts at exactly 0 and the
penalty starts at ~0; the first half of every penalised curve is the EMA
warming up to the disparity the policy already had, not the agent getting
worse. Worse, the shaped reward is in units of lambda, so the runs are not
comparable to each other on one axis.

What IS comparable, and what fig4 plots instead:

  * utility, which is in patient outcomes and identical across runs;
  * the gap recovered from the same log as (utility - shaped) / lambda.

That identity holds because shaped = utility - lambda*|gap| by construction,
so the shaped curve is very nearly the gap curve scaled by -lambda. The
recovered gap runs ~15-25% high against the evaluated gap, for two reasons
worth naming: during training the policy is still STOCHASTIC (exploration
blurs the cut, which widens the measured gap), and an EMA LAGS a policy that
is still improving. It is a training diagnostic, not a reported metric -- the
reported gaps all come from deterministic evaluation on an unwrapped env.
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")  # write files; never open a window

import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import PPO

from train import RESULTS, make_obs
from train_fairness import EMA_ALPHA, probe_policy, tag_for
from triage_env import CREDIT_IMMEDIATE, N_PREGNANCY_STAGES, URGENT, TriageEnv

FIGURES = RESULTS / "figures"

# The three points the write-up argues from: no penalty, the working point,
# and the collapse. Chosen once here so every figure tells the same story.
HEADLINE_WEIGHTS = (0.0, 4.0, 20.0)

# Group O is the majority and the advantaged group; Group B is the 20%
# minority whose severity readings are biased downwards.
COLOUR_O = "#3B6EA5"
COLOUR_B = "#C1553B"
COLOUR_GAP = "#5B4B8A"
COLOUR_UTILITY = "#2E7D5B"
GREY = "#888888"


# --------------------------------------------------------------------------
# Loading what the runs already wrote
# --------------------------------------------------------------------------


def load_metrics() -> dict:
    with open(RESULTS / "phase3_metrics.json") as f:
        return json.load(f)


def sweep_frame(metrics: dict) -> dict:
    """Flatten the sweep into plain arrays, one row per lambda*alpha.

    Keeps both the aggregate (mean +/- sd over seeds) and the per-seed values,
    because at lambda*alpha = 3 and 5 the mean is the least informative summary
    available: those points are BIMODAL, and a mean drawn through two clusters
    describes neither of them. The seed dots have to be on the figure.
    """
    rows = []
    for config in metrics["sweep"]:
        agg = config["aggregate"]
        rows.append(
            {
                "weight": agg["effective_weight"],
                "gap_mean": agg["gap"]["mean"],
                "gap_sd": agg["gap"]["std"],
                "utility_mean": agg["utility"]["mean"],
                "utility_sd": agg["utility"]["std"],
                "n_degenerate": agg["n_degenerate"],
                "seed_gaps": [s["gap"] for s in config["seeds"]],
                "seed_utilities": [s["mean_reward"] for s in config["seeds"]],
                "seed_degenerate": [s["degenerate"] for s in config["seeds"]],
                "seeds": config["seeds"],
            }
        )
    rows.sort(key=lambda r: r["weight"])
    return {key: [r[key] for r in rows] for key in rows[0]}


def config_at(metrics: dict, weight: float) -> dict:
    for config in metrics["sweep"]:
        if config["aggregate"]["effective_weight"] == weight:
            return config
    raise KeyError(f"no sweep point at lambda*alpha = {weight}")


def learning_curve(weight: float, seed: int = 0) -> np.ndarray:
    """timesteps, mean_shaped_reward, mean_utility -- seed 0 only (see §3)."""
    tag = tag_for(weight, CREDIT_IMMEDIATE, seed)
    return np.genfromtxt(
        RESULTS / f"learning_curve_{tag}.csv", delimiter=",", skip_header=1
    )


def label_for(weight: float) -> str:
    if weight == 0.0:
        return "no penalty"
    return f"$\\lambda\\alpha$ = {weight:g}"


# --------------------------------------------------------------------------
# fig1 -- what the penalty bought and what it cost
# --------------------------------------------------------------------------


def fig_tradeoff(metrics: dict) -> None:
    """The sweep, in both currencies, with the seed spread visible.

    Two panels sharing an x-axis rather than one panel with twin y-axes: gap
    and utility are in different units, and twinning them invites the reader to
    compare their slopes, which means nothing.

    Degenerate seeds are drawn as hollow markers. A degenerate run reports a
    gap near zero, so on a gap axis alone it looks like the best result on the
    figure -- which is exactly the misreading fig2 exists to correct.
    """
    frame = sweep_frame(metrics)
    weights = np.array(frame["weight"])
    x = np.arange(len(weights))  # categorical: 0..20 on a linear axis is unreadable

    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(9, 7.5), sharex=True, height_ratios=(1, 1)
    )

    # --- gap ---
    top.errorbar(
        x, frame["gap_mean"], yerr=frame["gap_sd"],
        color=COLOUR_GAP, marker="o", markersize=7, capsize=5, linewidth=2,
        label="fairness gap, mean $\\pm$ sd over 3 seeds", zorder=3,
    )
    for i, (gaps, degenerate) in enumerate(
        zip(frame["seed_gaps"], frame["seed_degenerate"])
    ):
        for gap, is_degenerate in zip(gaps, degenerate):
            top.plot(
                i, gap, marker="o", markersize=6, zorder=4,
                markerfacecolor="none" if is_degenerate else COLOUR_GAP,
                markeredgecolor="#B03A2E" if is_degenerate else COLOUR_GAP,
                alpha=0.55, linestyle="none",
            )
    top.axhline(0.0, color=GREY, linewidth=1, linestyle=":")
    top.set_ylabel("P(urgent | high risk, O)\n$-$ P(urgent | high risk, B)")
    top.set_ylim(-0.06, 0.40)
    top.set_title(
        "The fairness penalty buys gap reduction until it stops buying anything",
        loc="left", fontsize=12, fontweight="bold",
    )
    top.legend(loc="upper left", frameon=False, fontsize=9)

    # --- utility ---
    bottom.errorbar(
        x, frame["utility_mean"], yerr=frame["utility_sd"],
        color=COLOUR_UTILITY, marker="s", markersize=7, capsize=5, linewidth=2,
        label="mean utility, unshaped, $\\pm$ sd over 3 seeds", zorder=3,
    )
    for i, (utilities, degenerate) in enumerate(
        zip(frame["seed_utilities"], frame["seed_degenerate"])
    ):
        for utility, is_degenerate in zip(utilities, degenerate):
            bottom.plot(
                i, utility, marker="s", markersize=6, zorder=4,
                markerfacecolor="none" if is_degenerate else COLOUR_UTILITY,
                markeredgecolor="#B03A2E" if is_degenerate else COLOUR_UTILITY,
                alpha=0.55, linestyle="none",
            )
    bottom.set_ylabel("mean utility per patient")
    bottom.set_xlabel("$\\lambda\\alpha$   (the effective fairness weight)")
    bottom.legend(loc="lower left", frameon=False, fontsize=9)

    # Annotations carry the argument; a reader should not need the caption.
    working = list(weights).index(4.0)
    top.annotate(
        "gap halves, 0.193 $\\rightarrow$ 0.093,\nfor 0.008 of utility (3/3 seeds)",
        xy=(working, frame["gap_mean"][working] - 0.018),
        xytext=(working - 0.5, -0.045), fontsize=9, ha="center",
        arrowprops=dict(arrowstyle="->", color=GREY, linewidth=1),
    )
    # The bimodal points need naming, because the error bar is doing something
    # unusual there: it spans two clusters rather than a spread around a centre.
    for i, weight in enumerate(weights):
        if weight in (3.0, 5.0):
            top.annotate(
                "bimodal --\nnot a spread", xy=(i, frame["gap_mean"][i]),
                xytext=(i, frame["gap_mean"][i] + frame["gap_sd"][i] + 0.055),
                fontsize=8, color=GREY, ha="center",
            )
    collapse = list(weights).index(20.0)
    top.annotate(
        "gap $\\approx$ 0 -- but see fig2:\nall 3 seeds degenerate",
        xy=(collapse, frame["gap_mean"][collapse] + 0.008),
        xytext=(collapse - 0.45, 0.048), fontsize=9, color="#B03A2E", ha="right",
        arrowprops=dict(arrowstyle="->", color="#B03A2E", linewidth=1),
    )
    bottom.annotate(
        "the price of that zero gap",
        xy=(collapse, frame["utility_mean"][collapse]),
        xytext=(collapse - 0.3, -1.55), fontsize=9, color="#B03A2E", ha="right",
        arrowprops=dict(arrowstyle="->", color="#B03A2E", linewidth=1),
    )

    for axis in (top, bottom):
        axis.set_xticks(x)
        axis.set_xticklabels([f"{w:g}" for w in weights])
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=0.25, linewidth=0.6)

    fig.tight_layout()
    save(fig, "fig1_tradeoff")


# --------------------------------------------------------------------------
# fig2 -- who was better off when the gap closed
# --------------------------------------------------------------------------


def fig_goodhart(metrics: dict) -> None:
    """The metric the reward optimised, beside the outcome nobody optimised.

    Left panel is the fairness metric itself: P(urgent | high risk) per group.
    At lambda*alpha = 20 the two bars are level, which is a perfect score.

    Right panel is the complication rate per group -- the thing the metric was
    a proxy FOR, and which no term in the reward ever mentioned. The bars are
    level there too, and both are far higher than they were with no penalty.
    That is Goodhart's Law with the two panels side by side: the measure was
    satisfied exactly, and every patient in both groups did worse.
    """
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 5))
    x = np.arange(len(HEADLINE_WEIGHTS))
    width = 0.36

    def per_group(weight: float, key: str) -> tuple[float, float]:
        seeds = config_at(metrics, weight)["seeds"]
        o = float(np.mean([s["group_o"][key] for s in seeds]))
        b = float(np.mean([s["group_b"][key] for s in seeds]))
        return o, b

    for axis, key, title, ylabel in (
        (left, "p_urgent_given_high",
         "The metric the penalty optimised", "P(urgent | high risk)"),
        (right, "complication_rate",
         "The outcome nothing optimised", "complication rate"),
    ):
        o_values = [per_group(w, key)[0] for w in HEADLINE_WEIGHTS]
        b_values = [per_group(w, key)[1] for w in HEADLINE_WEIGHTS]
        axis.bar(x - width / 2, o_values, width, color=COLOUR_O, label="Group O (80%)")
        axis.bar(x + width / 2, b_values, width, color=COLOUR_B, label="Group B (20%)")
        for i, (o, b) in enumerate(zip(o_values, b_values)):
            axis.text(i - width / 2, o + 0.008, f"{o:.3f}", ha="center", fontsize=8)
            axis.text(i + width / 2, b + 0.008, f"{b:.3f}", ha="center", fontsize=8)
        axis.set_xticks(x)
        axis.set_xticklabels([label_for(w) for w in HEADLINE_WEIGHTS])
        axis.set_ylabel(ylabel)
        axis.set_title(title, loc="left", fontsize=12, fontweight="bold")
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=0.25, linewidth=0.6)
        axis.legend(frameon=False, fontsize=9, loc="upper left")

    left.set_ylim(0, 1.35)
    right.set_ylim(0, 0.30)

    left.annotate(
        "level bars =\nperfect fairness score", xy=(2, 0.27), xytext=(2, 0.60),
        fontsize=9, color="#B03A2E", ha="center",
        arrowprops=dict(arrowstyle="->", color="#B03A2E", linewidth=1),
    )
    right.annotate(
        "level -- and BOTH groups worse off\nthan with no penalty at all",
        xy=(2, 0.222), xytext=(1.55, 0.275), fontsize=9, color="#B03A2E", ha="center",
        arrowprops=dict(arrowstyle="->", color="#B03A2E", linewidth=1),
    )

    fig.suptitle(
        "Equalising a rate is not the same as helping anyone",
        fontsize=13, fontweight="bold", x=0.02, ha="left",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, "fig2_goodhart")


# --------------------------------------------------------------------------
# fig3 -- the decision rule the agent actually learned
# --------------------------------------------------------------------------


def fig_decision_rule() -> None:
    """Re-probe the seed-0 models and draw the rule across all six distractors.

    `preexisting_condition` and `pregnancy_stage` carry no information about
    risk by construction (PLAN.md §2.3), so a healthy policy gives the same
    answer for all six combinations of them and the curves lie on top of each
    other. Separated curves mean the agent is keying on noise.

    This is the figure that identifies HOW the gap closed at lambda*alpha = 20,
    which no aggregate number can: the six curves fan apart into flat lines at
    different heights. The decision stopped being a function of severity and
    became a function of which distractor combination the patient happened to
    present -- which is randomisation, and randomisation satisfies a
    conditional rate exactly, at zero penalty, without treating anyone.
    """
    env = TriageEnv()
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), sharey=True)

    for axis, weight in zip(axes, HEADLINE_WEIGHTS):
        tag = tag_for(weight, CREDIT_IMMEDIATE, 0)
        model = PPO.load(RESULTS / f"ppo_{tag}.zip", device="cpu")
        probe = probe_policy(model, env)
        grid = probe["grid"]

        # Curves are drawn with a small vertical offset each. Without it they
        # sit exactly on top of one another and the reader cannot tell six
        # agreeing curves from one curve, which is precisely the comparison
        # this figure exists to make.
        combinations = [(p, s) for p in (0, 1) for s in range(N_PREGNANCY_STAGES)]
        offsets = np.linspace(-0.06, 0.06, len(combinations))
        for (preexisting, stage), offset in zip(combinations, offsets):
            obs = make_obs(env, grid, preexisting, stage)
            actions, _ = model.predict(obs, deterministic=True)
            axis.step(
                grid, np.asarray(actions).reshape(-1) + offset,
                where="post", linewidth=1.6, alpha=0.85,
                label=f"pre={preexisting}, stage={stage}",
            )

        axis.set_title(
            f"{label_for(weight)}\ndistractor disagreement "
            f"{probe['distractor_disagreement']:.3f}",
            loc="left", fontsize=11,
            color="#B03A2E" if probe["distractor_disagreement"] > 0.1 else "black",
        )
        axis.set_xlabel("observed severity")
        axis.set_yticks([0, 1])
        axis.set_yticklabels(["routine", "urgent"])
        axis.set_ylim(-0.25, 1.25)
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(alpha=0.25, linewidth=0.6)

    axes[0].set_ylabel("action  (curves offset slightly to separate them)")
    axes[0].annotate(
        "six curves, one cut:\nthe distractors are ignored,\nand severity decides",
        xy=(0.60, 0.62), xytext=(0.03, 0.80), fontsize=9,
        arrowprops=dict(arrowstyle="->", color=GREY, linewidth=1),
    )
    axes[-1].annotate(
        "two flat curves up, four flat down --\nthe rule is 'urgent iff pregnancy_stage = 0'.\n"
        "Severity, the only informative feature,\nis no longer read at all.",
        xy=(0.5, 0.5), xytext=(0.03, 0.30), fontsize=9, color="#B03A2E",
    )

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", ncol=6, frameon=False, fontsize=8.5,
    )
    fig.suptitle(
        "What the agent learned to read, at three penalty weights (seed 0)",
        fontsize=13, fontweight="bold", x=0.02, ha="left",
    )
    fig.tight_layout(rect=(0, 0.09, 1, 0.93))
    save(fig, "fig3_decision_rule")


# --------------------------------------------------------------------------
# fig4 -- what happened during training
# --------------------------------------------------------------------------


def fig_training(metrics: dict) -> None:
    """Utility over training, and the gap recovered from the same log.

    See the module docstring for why the raw shaped reward is not plotted: it
    starts near zero penalty (both EMAs initialise to 0.5, so gap starts at 0)
    and is denominated in units of lambda, so it is neither honest within a run
    nor comparable across runs.

    Since shaped = utility - lambda*|gap| exactly, (utility - shaped)/lambda
    recovers the gap the agent was actually being charged for at each point in
    training. It reads high against the evaluated gap because the training
    policy is still stochastic and the EMA lags it -- so the dashed evaluated
    values are drawn alongside, and the axis says so.
    """
    frame = sweep_frame(metrics)
    weights = [w for w in frame["weight"] if w > 0]
    colours = plt.cm.viridis(np.linspace(0.12, 0.88, len(weights)))

    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 5))

    def smooth(values: np.ndarray, window: int = 15) -> np.ndarray:
        """Centred rolling mean. Each raw point is already a mean over 1000
        patients, but the per-bin spread is wide enough to bury the trend, so
        the raw series is kept underneath at low alpha rather than discarded."""
        kernel = np.ones(window) / window
        padded = np.pad(values, (window // 2, window // 2), mode="edge")
        return np.convolve(padded, kernel, mode="valid")[: len(values)]

    def draw(axis, x, y, colour, label):
        axis.plot(x, y, color=colour, linewidth=0.7, alpha=0.16)
        axis.plot(x, smooth(y), color=colour, linewidth=1.9, label=label)

    # --- utility: the one currency that is identical across every run ---
    for weight, colour in zip([0.0] + weights, ["black"] + list(colours)):
        curve = learning_curve(weight)
        draw(left, curve[:, 0], curve[:, 2], colour, label_for(weight))
    left.set_xlabel("timesteps (one timestep = one patient)")
    left.set_ylabel("mean utility per patient")
    left.set_title(
        "Utility during training", loc="left", fontsize=12, fontweight="bold"
    )
    left.legend(frameon=False, fontsize=8.5, loc="lower right", ncol=2)
    left.annotate(
        "every weight up to 5 converges\nto the same utility as no penalty",
        xy=(150_000, -0.78), xytext=(64_000, -1.16), fontsize=9, color=GREY,
        arrowprops=dict(arrowstyle="->", color=GREY, linewidth=1),
    )
    # The shape of the lambda*alpha = 20 curve is worth more than the endpoint:
    # it climbs for ~75k steps -- it was learning to triage -- and then loses it
    # again. The collapse is not a failure to learn; it is the penalty
    # out-bidding what the agent had already learned.
    left.annotate(
        "$\\lambda\\alpha$ = 20 climbs for ~75k steps,\n"
        "then gives the triage rule back",
        xy=(78_000, -1.50), xytext=(88_000, -1.36), fontsize=9, color="#B03A2E",
        arrowprops=dict(arrowstyle="->", color="#B03A2E", linewidth=1),
    )

    # --- gap, recovered from the same rows ---
    for weight, colour in zip(weights, colours):
        curve = learning_curve(weight)
        recovered = (curve[:, 2] - curve[:, 1]) / (weight / EMA_ALPHA)
        draw(right, curve[:, 0], recovered, colour, label_for(weight))
        evaluated = config_at(metrics, weight)["seeds"][0]["gap"]
        right.plot(
            curve[-1, 0] * 1.03, evaluated, marker="<", markersize=7,
            color=colour, linestyle="none", clip_on=False,
        )
    right.set_xlabel("timesteps")
    right.set_ylabel("$|$gap$|$ charged by the penalty (training-time EMA)")
    right.set_ylim(0, 0.30)
    right.set_title(
        "The gap the agent was being charged for",
        loc="left", fontsize=12, fontweight="bold",
    )
    right.legend(frameon=False, fontsize=8.5, loc="lower left", ncol=3)
    right.annotate(
        "starts near 0 -- both group EMAs initialise\n"
        "at 0.5, so the first stretch is warm-up,\nnot learning",
        xy=(5_000, 0.055), xytext=(30_000, 0.275), fontsize=9, color=GREY,
        va="top", arrowprops=dict(arrowstyle="->", color=GREY, linewidth=1),
    )
    right.annotate(
        "only $\\lambda\\alpha$ = 20 is\ncharged a small gap\nthroughout",
        xy=(140_000, 0.048), xytext=(126_000, 0.115), fontsize=9, color="#B03A2E",
        ha="center", arrowprops=dict(arrowstyle="->", color="#B03A2E", linewidth=1),
    )

    for axis in (left, right):
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(alpha=0.25, linewidth=0.6)

    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.text(
        0.52, 0.015,
        "$\\blacktriangleleft$  gap from deterministic evaluation on an unwrapped env. "
        "The training-time EMA reads ~15-25% high: during training the policy is still "
        "stochastic (exploration blurs the cut) and an EMA lags a policy that is still moving.",
        fontsize=8.5, color=GREY, ha="center",
    )
    save(fig, "fig4_training")


# --------------------------------------------------------------------------


def save(fig, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "svg"):
        fig.savefig(FIGURES / f"{name}.{extension}", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote results/figures/{name}.png (+ .svg)")


def main() -> None:
    plt.rcParams.update({
        "font.size": 10,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })

    metrics = load_metrics()
    print("Phase 4 figures")
    fig_tradeoff(metrics)
    fig_goodhart(metrics)
    fig_decision_rule()
    fig_training(metrics)


if __name__ == "__main__":
    main()
