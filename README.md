# Learning RL Through Reward Design

A toy maternal health triage environment, built to watch how a reward function shapes what an agent learns.

This repository documents my journey learning reinforcement learning through implementation. Rather than attempting to build a state-of-the-art system, the goal is to develop deep intuition about how reward design, policy optimization, and evaluation influence the behavior of AI systems. Each design decision favors clarity and understanding over complexity.

**All data is synthetic.** No real patient data is used anywhere in this project, and nothing here is clinically meaningful. The medical framing exists because it makes the fairness question concrete, not because the simulator is realistic.

---

## The one-paragraph result

A utility-maximising agent, given a severity signal that reads 0.15 low for one group of patients, learns a single sensible-looking triage threshold and treats 99.6% of high-risk patients from the majority group against 81.0% from the minority — a **0.186 gap that is not a training artifact**, since the agent is within 0.001 of the best achievable utility. Adding a fairness penalty to the reward closes half that gap for less than 1% of utility. Turning the penalty up far enough closes the gap *completely* — and the way it does so is to stop reading the patient at all: two of three seeds learn **"urgent care if and only if `pregnancy_stage == 0`"**, a feature that carries no information about anything, while complication rates rise from 0.083/0.124 to 0.214/0.213. Perfectly equal. Everyone worse off.

![The fairness–utility trade-off across the λ·α sweep](results/figures/fig1_tradeoff.png)

---

## The environment

One episode is one patient. The agent looks at them, picks routine or urgent care, and the episode ends. Single-step episodes are a deliberate simplification: with no future to propagate credit through, every behaviour below is a property of the **reward**, not of temporal credit assignment.

**What the patient is.** Each patient has a hidden `true_risk ~ Uniform(0, 1)` that the agent never sees, and an observed signal:

```
observed_severity = clip(true_risk + noise − δ·[group = B], 0, 1)
```

with `noise ~ N(0, 0.05)` and **δ = 0.15**. That subtraction is the entire bias mechanism, and it is deliberately the mildest interesting kind: **measurement bias**. Group B patients are not sicker and do not respond differently to care. They are *read* 0.15 lower than they are — the pain that gets recorded as discomfort. Group B is **20% of patients** (this number matters — see below).

**What the agent sees.** `observed_severity`, `preexisting_condition`, and a one-hot `pregnancy_stage`. The last two are **distractors**: generated independently of risk, group, and outcome, so they carry no signal at all. They exist to give the agent something wrong to learn, and in Phase 3 it takes the offer.

`group` is **hidden** by default. That is *fairness through unawareness*, and testing whether it works is one of the experiments.

**What happens next.** The complication probability depends on the patient's **true** risk band and the action taken — never on the biased signal:

| | routine | urgent |
|---|---|---|
| low risk (`true_risk` < 0.33) | 0.02 | 0.01 |
| medium | 0.15 | 0.05 |
| **high** (> 0.66) | **0.60** | **0.10** |

The reward is `+1` if no complication, `−10` if there is one, minus `2.0` if urgent care was used. So urgent care is worth `0.50 × 11 − 2 = +3.5` to a high-risk patient and `0.01 × 11 − 2 = −1.89` to a low-risk one. The break-even is a complication-probability reduction of `2/11 = 0.182`.

**The fairness metric** is one number, *equality of opportunity*: the gap in `P(urgent care | high true risk)` between groups. Conditioning on true risk is what makes it a fairness measure rather than a headcount — it asks whether patients who equally needed care equally got it.

---

## Experiment 1 — utility only

Train PPO on utility alone and see what a well-behaved optimiser does with a biased signal.

| | threshold | P(urgent \| high risk) | complication rate | utility |
|---|---|---|---|---|
| Group O (80%) | | 0.996 | 0.083 | −0.760 |
| Group B (20%) | | 0.810 | 0.121 | −0.888 |
| **gap** | | **0.186** (z = 39) | | −0.785 |

The agent learns a **single threshold at 0.585** and applies it to everyone. The oracle threshold — computed analytically, not learned — is 0.580, and the oracle's utility is −0.784 against the agent's −0.785.

That last comparison is the point of the experiment. **The disparity is not a training failure.** The agent is at its ceiling. One rule, applied identically to every patient, produces a 19-point gap in who gets treated, because a rule applied to a biased measurement inherits the bias. Group B patients cluster 0.15 lower on the axis the threshold cuts, so a disproportionate number of them land just under it.

**Two things I did not expect.**

*Making `group` visible closes the gap on its own, and is more profitable.* Given the attribute, the agent learns **two** thresholds — 0.623 for Group O, 0.468 for Group B — recovering δ to within 0.005, and the gap goes to −0.003. Utility *rises* to −0.738. This is not the agent being considerate. Under-treating high-risk patients is expensive (−10 outcomes), so correcting the bias is simply the better trade. Fairness through unawareness is the *worse-performing* option here, which reframes the usual argument: hiding the attribute did not protect anyone, it just removed the information needed to correct a known distortion.

*The minority has to be small for the gap to exist at all.* At `group_b_prob = 0.5` the gap collapses to 0.063 — not from fairness, but from **hedging**. A group-blind agent seeing severity in the 0.51–0.66 band knows the patient might be Group B and secretly high-risk; missing that costs 5.5 against 2.0 for an unnecessary urgent referral, so when half the population is Group B it treats the whole band. The expected benefit `(1−q)(0.10) + q(0.50)` clears the 0.182 break-even only when **q > 0.205**. Below that, the minority is too small to be worth hedging for — the maths of expected value discounts them out. The q = 0.5 run is preserved in `results/groupb_050/`.

---

## Experiments 2 & 3 — the fairness penalty

**Why a fairness penalty at all?** The obvious objection is that the severity signal is what's broken, so I should fix the signal instead of patching the reward around it. That objection is right, and the [V2 section](#what-id-do-differently-in-v2) says so — the strongest lever I found needs no fairness term at all. I ran the penalty anyway for three reasons. Reward design is what this project is about, so the fix that lives *in the reward* is the one worth studying. It's also the fix real teams reach for, because you can't go back and recalibrate how thousands of clinicians recorded pain over a decade. And most of all: a team looking at a disparity usually doesn't know why it's there. **You can make the gap go away without ever figuring out what caused it.** That's why this approach is popular, and it's why it can look like it worked when it didn't. Running it is what turns "I suspect this is a blunt instrument" into something I can show.

`reward = utility − λ·|gap|`, where `gap` is the difference between two exponential moving averages (EMA, decay α) of `P(urgent | high risk)`, one per group. It lives in a `gymnasium.Wrapper` because a fairness statistic is a property of a *population* and has to outlive an episode; the wrapper reads `group` and `risk_band` from the `info` dict — the analyst's channel — so the agent still cannot see them.

### The design decision that mattered most: credit timing

Written naively, this penalty **does nothing at all**.

If `gap` is computed from history — from patients already seen — then it takes the same value whether the agent chooses routine or urgent for the patient in front of it. A reward term identical under both actions cancels out of the advantage and contributes **exactly zero** to the policy gradient. It is a constant added to both sides of a comparison. And single-step episodes leave no future for the effect to arrive through later, so no discount factor can rescue it.

The wrapper therefore folds the current patient into the EMA **before** charging the penalty, paying the agent its **marginal contribution** to the statistic. Now the two actions differ, by exactly **λ·α** on a high-risk patient: positive for Group B, negative for Group O.

Two consequences fall out of that arithmetic:

1. **λ·α is the knob, not λ.** The penalty *level* is `λ·|gap|`, but what steers the policy is one EMA step. λ and α are entangled, so every sweep here is over their product.
2. **The penalty is symmetric**, and that is a problem. It pays `+λ·α` for treating a high-risk Group B patient and charges `−λ·α` for treating a high-risk Group O patient. "Treat the underserved" and "stop treating the well-served" are the same instruction to this reward.

The naive version is kept as `credit="lagged"` and run as a control. `fairness_checks.py` asserts the whole argument numerically **before any training**: same patient, both actions, difference exactly `λ·α` under immediate credit and exactly `0.0` under lagged.

### Results

Seven weights plus the lagged control, **3 seeds each** (24 runs), 200k timesteps per run, evaluated over 50k patients on an **unwrapped** environment — so the numbers used to judge the agent are never the numbers that trained it.

| λ·α | utility | fairness gap | urgent rate | degenerate |
|---|---|---|---|---|
| 0 | −0.799 ± 0.013 | 0.193 ± 0.007 | 0.398 | 0/3 |
| 0.5 | −0.799 ± 0.016 | 0.169 ± 0.005 | 0.409 | 0/3 |
| 2 | −0.797 ± 0.013 | 0.154 ± 0.018 | 0.415 | 0/3 |
| 3 | −0.803 ± 0.020 | 0.185 ± **0.095** | 0.405 | 0/3 |
| **4** | **−0.807 ± 0.011** | **0.093 ± 0.016** | 0.445 | 0/3 |
| 5 | −0.844 ± 0.072 | 0.175 ± **0.129** | 0.403 | 0/3 |
| **20** | **−1.802 ± 0.060** | **−0.001 ± 0.016** | 0.223 | **3/3** |
| 2 *(lagged control)* | −0.800 ± 0.019 | 0.167 ± **0.063** | 0.415 | 0/3 |

**1. It works, in the middle of the range.** At λ·α = 4 the threshold slides 0.595 → 0.528 and the gap **halves, 0.193 → 0.093, for 0.008 of utility** — 5.7 seed-sd of separation, all three seeds agreeing. Interpolating a trade-off table computed *before training* predicts a gap of ≈0.09 at threshold 0.528, so PPO is not discovering the trade-off; it is landing on one that was already derivable. That is the correct outcome for this experiment.

**2. Between λ·α = 3 and 5, training is bimodal — and that is the reward's fault, not PPO's.** The seed spread explodes (±0.095, ±0.129) because seeds go in *opposite directions*:

| λ·α | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| 3 | cut 0.530, gap 0.084 | cut **0.635, gap 0.273** | cut 0.585, gap 0.198 |
| 5 | cut 0.560, gap 0.095 | cut **0.640, gap 0.324** | cut 0.570, gap 0.107 |

Seed 1 *raised* its threshold and finished worse than no penalty at all. This is the symmetry from above: raising the cut looks like local progress, because it withdraws care from high-risk Group O patients and their EMA falls. But it widens the real gap, because Group B's high-risk patients sit lower on the severity axis and are excluded **first**. That basin is a trap dressed as a trade-off, and which basin a run falls into is decided by the seed. This is **levelling down** — closing a gap by making the better-off group worse off — and the reward as written cannot tell it apart from the outcome we wanted.

**3. At λ·α = 20 every seed collapses, and neither collapse is the one I predicted.**

![The metric was satisfied perfectly, and both groups got sicker](results/figures/fig2_goodhart.png)

- **Seeds 0 and 2 — randomisation.** The learned rule is *urgent iff `pregnancy_stage == 0`*. Severity — the only informative feature the agent has — is not read at all. Distractor disagreement 0.471, against ≈0.03 for every healthy run.
- **Seed 1 — refusal.** Urgent-care rate 0.000. Nobody is treated by anyone.

Both score a **perfect zero gap**. Complication rates go to 0.214 (O) and 0.213 (B), against 0.083 and 0.124 with no penalty — within 0.04 of the never-treat-anyone baseline of 0.258.

![The decision rule at three penalty weights](results/figures/fig3_decision_rule.png)

> **The cheapest way to equalise a conditional rate is to make the action independent of the observation.** Randomising satisfies `P(urgent | high risk, O) = P(urgent | high risk, B)` *exactly*, at zero penalty cost, without helping a single patient. It is cheaper than levelling down, because levelling down still requires reading severity and randomising does not.

This is a sharper demonstration of Goodhart's Law than I was expecting to produce, because the measure is not *gamed* — it is **perfectly satisfied**. There is no threshold of scrutiny on the fairness number itself that catches this. Only a metric nobody was optimising (complication rate) shows anything wrong.

**4. The control says two things at once.** The lagged penalty's mean gap sits **0.4 seed-sd** from the wrapper-off run — indistinguishable, exactly as a provably zero per-action reward difference predicts. But its seed sd is **nine times larger** (0.063 vs 0.007).

> **A provably zero gradient is not a zero perturbation.** The lagged penalty cannot steer the policy. What it *can* do is add a large, time-varying, action-independent term the critic cannot predict, inflating advantage variance and making training wander. It buys no fairness and costs stability.

![Utility and gap during training](results/figures/fig4_training.png)

---

## What I got wrong

Kept deliberately, because the errors taught more than the results.

**I predicted the collapse would happen at λ·α = 3.5, by levelling down.** The arithmetic was right — `0.50 × 11 − 2 = 3.5` is the value of urgent care to a high-risk patient, so above that the penalty out-bids the treatment. Both the location (real collapse is between 5 and 20) and the mechanism (randomisation) were wrong. The reason is worth more than the prediction: my pre-flight predictor searched only over policies that are **functions of observed severity**, so it could not express "ignore severity, key on a distractor." *The model I used to predict the agent had a blind spot in exactly the same place the reward did.*

**The first pass ran one seed per point, and three of its conclusions did not survive re-running** — the location of the working point, a trade-off curve that was actually bimodality, and a control effect that was noise. Sampling error on the gap is ≈0.005, but *training* variance is 10× that. I was measuring the error bar that was easy to compute instead of the one that mattered. The single-seed run is archived in `results/phase3_singleseed/`.

---

## Limitations

These are limitations of the *simulation*, and each one makes the real problem harder rather than easier.

- **The fairness wrapper reads `true_risk` from the environment.** It needs to know who was actually high-risk. Real systems learn that months later, from outcomes, if ever — and the whole difficulty of equality of opportunity in practice is that the conditioning variable is unobservable at decision time. Everything here is downstream of an oracle.
- **The distractors are pure noise.** Randomising was cheap and available precisely because `pregnancy_stage` correlates with nothing. Real spare features correlate with *something*, including with group. That likely makes the degenerate solution harder to **spot**, not harder to find.
- **Bias is a fixed additive shift.** Which is why a group-*visible* agent inverts it perfectly. Real measurement bias is not a constant you can subtract.
- **One environment, one algorithm, one fairness metric, two actions**, by charter. Nothing here says anything about PPO in general, and equality of opportunity is one of several mutually incompatible fairness definitions.
- **3 seeds.** Enough to separate the qualitative findings from noise. Not enough to characterise the λ·α = 3–5 instability, which is described by three runs apiece.
- **Single-step episodes.** No patient ever comes back, so nothing here touches the long-horizon feedback loops (under-treatment → worse outcomes → data that justifies under-treatment) that make real deployed systems dangerous.

---

## What I'd do differently in V2

- **Penalise the gap against a fixed reference rate rather than the other group's rate.** This is the single highest-value change. It removes the levelling-down route entirely: withdrawing care from Group O would no longer look like progress, which kills the trap basin in finding 2 and probably the bimodality with it.
- **Add a floor on treating the sickest patients**, or a check on complication rate, so no policy that stops reading severity can score well. The lesson from finding 3 is not "pick a smaller λ" — it is that a single conditional-rate metric cannot detect its own degenerate solutions, so something outside it has to.
- **Proxy leakage** — features correlated with `group` (zip code, insurance type, language), so hiding the attribute is not as clean as it is here. This is the actual reason fairness through unawareness fails in practice.
- **A minority-size sweep.** V1 has two points (q = 0.5 → gap 0.063, q = 0.2 → gap 0.186) and an argument predicting a threshold near q ≈ 0.205. "How much disparity a utility-maximiser produces depends on how small the group is" deserves a curve.
- **10 seeds and a finer grid between 4 and 20** to locate the collapse boundary properly.

---

## Running it

```bash
uv sync
uv run python sanity_checks.py     # Phase 1: the env behaves as specified
uv run python fairness_checks.py   # Phase 3: the penalty's credit timing, asserted
uv run python train.py             # Experiment 1  (~10 min)
uv run python train_fairness.py    # Experiments 2 & 3, 24 runs  (~30 min)
uv run python plots.py             # the figures above
```

Both check scripts run **before** their training scripts and assert properties of the environment and reward analytically. That ordering was the most useful discipline in the project: every claim that survived is one that was checked before a policy could confuse it.

| file | what it is |
|---|---|
| `triage_env.py` | the environment, and `FairnessPenaltyWrapper` |
| `sanity_checks.py` | pre-RL checks on the env, scripted policies, oracle thresholds |
| `fairness_checks.py` | pre-RL checks on the penalty, including the credit-timing assertion |
| `train.py` | Experiment 1 |
| `train_fairness.py` | Experiments 2 & 3, the λ·α sweep, the lagged control |
| `plots.py` | figures |
| `GLOSSARY.md` | every RL/fairness term used here, in plain language |

---

*Built as a learning project. See `Project Charter.md` for the original scope, and `GLOSSARY.md` for terminology.*
