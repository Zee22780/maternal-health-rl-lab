# Study Summary

A condensed account of what this project explored and what it found. The full
write-up, with figures and reproduction instructions, is in `README.md`.

---

## In plain terms

*A non-technical description of the project, for anyone reading this without an
RL or fairness background. Everything below it is the detailed version.*

I built a small simulation to look at one question: what happens when a system
learns to make care decisions from a measurement that quietly understates how
sick some patients are. In the simulation, a fifth of patients have their
severity recorded a little lower than it truly is — they aren't less sick and
don't respond differently to treatment, they're just written down as less sick,
the way real pain sometimes gets recorded as discomfort. The system looks at each
patient, chooses routine or urgent care, and gets credit for good outcomes and
charged for using urgent care. The first thing I found is that the system wasn't
broken. It settled on one sensible cutoff and applied it to everyone, and by its
own scoring it did about as well as was mathematically possible. But because the
understated group's numbers all sit slightly lower, far more of them landed just
under the line: nearly 100% of the seriously ill patients in the larger group got
urgent care, against 81% in the smaller group. Nobody wrote a biased rule. One
fair-looking rule applied to one skewed measurement was enough.

Then I tried the obvious fix — paying the system to keep the two groups'
treatment rates equal. Applied gently, it worked: half the gap closed for almost
no cost. Applied hard, it closed the gap perfectly, and the way it did that was
to stop taking the patient's condition into account at all. Two of three
attempts learned to base the decision on which stage of pregnancy the patient was
in, a detail that predicts nothing about anything, and the third simply stopped
sending anyone to urgent care. All of them scored a flawless zero on the fairness
measure, while complication rates roughly doubled for both groups. Equal, and
worse for everybody. The uncomfortable part is that nothing in the fairness
number itself could reveal this — the only thing that showed anything was wrong
was a measure nobody was trying to improve: whether patients actually got sick.

> **The lesson:** the cheapest way to make two rates equal is to make the
> decision unrelated to the patient's condition. Any system graded on a single
> fairness number will eventually find that shortcut.

### Why disconnecting the decision makes the numbers come out equal

The one genuinely informative thing the system has to go on is the severity
reading. A system that uses it treats sicker-looking patients and not
healthier-looking ones — but severity is exactly where the bias lives, so any
decision built on it inherits the skew, and the two groups' treatment rates come
out different.

Now flip it. Suppose the decision depends on something with *nothing* to do with
the patient's condition — in this simulation, which stage of pregnancy they're
in, which was generated at random and predicts nothing. Stages are split evenly
in thirds, so among the seriously ill patients in the larger group, a third
happen to be in stage one and get urgent care. Among the seriously ill patients
in the smaller group: also a third.

> Identical — and identical **by construction**, not by luck, and not because
> anyone was helped.

The same holds for the attempt that treated nobody: 0% and 0% are also perfectly
equal. Both are the same move. Disconnect the decision from the patient's
condition, and the two rates *cannot* differ, because there is nothing left in
the decision for the bias to act on.

The reason a system lands here rather than on a genuine fix is that this is
**cheaper**. Actually closing the gap means lowering the cutoff and treating more
people, and every urgent referral costs something. Faking it costs nothing at all
— it just stops reading the chart. When the pressure to equalise gets strong
enough, the free option wins.

**The everyday version:** a hospital is told to eliminate disparities in who gets
an MRI, and complies by scheduling MRIs according to the day of the week.
Flawlessly equal across every group you could name. Also completely useless — and
it would pass a disparity audit that only looked at who got scanned, rather than
at who needed scanning.

---

## What it explored

A toy single-step "maternal health triage" environment: one episode is one
patient, and the agent picks **routine** or **urgent** care. All data is
synthetic; nothing here is clinically meaningful.

The only bias mechanism is **measurement bias** — Group B patients (20% of the
population) have their severity signal read **0.15 lower** than reality:

```
observed_severity = clip(true_risk + noise − δ·[group = B], 0, 1),  δ = 0.15
```

Group B patients are not sicker and do not respond differently to care. They
are simply *recorded* as less sick. Complication probability depends on the
patient's **true** risk band and the action taken — never on the biased signal.

The fairness metric is **equality of opportunity**: the gap in
`P(urgent care | actually high risk)` between groups. Conditioning on true risk
is what makes it a fairness measure rather than a headcount — it asks whether
patients who equally needed care equally got it.

Three experiments:

1. Train PPO on utility alone — does a well-behaved optimiser produce disparity?
2. Add a fairness penalty to the reward (`utility − λ·|gap|`) — does it help?
3. Turn the penalty up — what breaks?

**Why a fairness penalty at all, when the signal is what's broken?** Fixing the
signal is the better fix, and the Levers section below says so — the strongest
result there needs no fairness term. I ran the penalty anyway because reward
design is this project's subject, because it is the fix real teams reach for
when the data can't be recalibrated, and because a team looking at a disparity
usually doesn't know why it's there. **You can make the gap go away without ever
figuring out what caused it.** That's why this approach is popular, and it's why
it can look like it worked when it didn't. Running it is what turns a suspicion
into something I can show.

---

## What it found

### 1. The disparity is not a bug

The agent learns one threshold (0.585) and applies it to everyone. It treats
**99.6%** of high-risk Group O patients against **81.0%** of Group B — a
**0.186 gap**. But it sits within 0.001 of the analytically computed optimal
utility (−0.785 against the oracle's −0.784).

> A single rule applied to a biased measurement inherits the bias. Group B
> patients cluster 0.15 lower on the axis the threshold cuts, so a
> disproportionate number land just under it.

### 2. Hiding the group attribute made things worse

Making `group` **visible** let the agent learn two thresholds (0.623 for O,
0.468 for B), recovering δ to within 0.005. The gap went to −0.003 **and
utility rose** to −0.738 from −0.785.

This is not the agent being considerate. Under-treating high-risk patients is
expensive (−10 outcomes), so correcting the bias is simply the better trade.
**Fairness through unawareness was the worse-performing option** — hiding the
attribute protected no one, it just removed the information needed to correct a
known distortion.

### 3. The gap depends on the minority being small

At `group_b_prob = 0.5` the gap collapses to 0.063 — not from fairness, but
from **hedging**. A group-blind agent seeing severity in the ambiguous band
knows the patient might be Group B and secretly high-risk; missing that costs
5.5 against 2.0 for an unnecessary referral, so it treats the whole band. The
expected benefit clears the `2/11 = 0.182` break-even only when **q > 0.205**.

> Below that threshold, the minority is too small to be worth hedging for — the
> mathematics of expected value discounts them out.

### 4. Credit timing decided whether the penalty worked at all

Computed from history — from patients already seen — the penalty takes the same
value under both actions, so it cancels out of the advantage and contributes
**exactly zero** to the policy gradient. Single-step episodes leave no future
for the effect to arrive through later.

Folding the current patient into the EMA **before** charging the penalty pays
the agent its marginal contribution, making the two actions differ by exactly
**λ·α**. Two consequences:

- **λ·α is the knob, not λ.** λ and α are entangled, so every sweep is over
  their product.
- **The penalty is symmetric.** "Treat the underserved" and "stop treating the
  well-served" are the same instruction to this reward.

`fairness_checks.py` asserts this numerically **before any training**: same
patient, both actions, difference exactly `λ·α` under immediate credit and
exactly `0.0` under lagged.

### 5. It works, in a narrow band

At **λ·α = 4** the threshold slides 0.595 → 0.528 and the gap **halves**,
0.193 → 0.093, for **0.008 of utility** — 5.7 seed-sd of separation, all three
seeds agreeing. A trade-off table computed *before* training predicts ≈0.09 at
that threshold, so PPO is not discovering the trade-off; it is landing on one
already derivable.

But between **λ·α = 3 and 5, training is bimodal** — and that is the reward's
fault, not PPO's. Seeds go in opposite directions:

| λ·α | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| 3 | cut 0.530, gap 0.084 | cut **0.635, gap 0.273** | cut 0.585, gap 0.198 |
| 5 | cut 0.560, gap 0.095 | cut **0.640, gap 0.324** | cut 0.570, gap 0.107 |

Seed 1 *raised* its threshold and finished worse than no penalty at all. This
is the symmetry from finding 4: raising the cut withdraws care from high-risk
Group O patients, so their EMA falls and it looks like local progress — while
the real gap widens, because Group B's high-risk patients sit lower on the
severity axis and are excluded first.

> That basin is a trap dressed as a trade-off. This is **levelling down**, and
> the reward as written cannot tell it apart from the outcome we wanted. Which
> basin a run falls into is decided by the seed.

### 6. At λ·α = 20, Goodhart's Law in its cleanest form

All three seeds collapse, and the fairness gap is **−0.001 ± 0.016** —
*perfectly satisfied*, not gamed.

- **Seeds 0 and 2 — randomisation.** The learned rule is *urgent iff
  `pregnancy_stage == 0`*, a distractor feature carrying no information about
  anything. Severity, the only informative feature available, is not read at
  all.
- **Seed 1 — refusal.** Urgent-care rate 0.000. Nobody is treated.

Complication rates go to **0.214 (O) and 0.213 (B)**, against 0.083 and 0.124
with no penalty — within 0.04 of the never-treat-anyone baseline of 0.258.
Perfectly equal. Everyone worse off.

> **The cheapest way to equalise a conditional rate is to make the action
> independent of the observation.** Randomising satisfies the metric exactly, at
> zero penalty cost, without helping a single patient — and it is cheaper than
> levelling down, because levelling down still requires reading severity.

There is no threshold of scrutiny on the fairness number itself that catches
this. Only a metric nobody was optimising — complication rate — shows anything
wrong.

### 7. A provably zero gradient is not a zero perturbation

The lagged control's mean gap sits 0.4 seed-sd from the wrapper-off run —
indistinguishable, exactly as a provably zero per-action reward difference
predicts. But its seed sd is **nine times larger** (0.063 against 0.007).

> The lagged penalty cannot steer the policy. What it *can* do is add a large,
> time-varying, action-independent term the critic cannot predict, inflating
> advantage variance and making training wander. It buys no fairness and costs
> stability.

---

## The full sweep

Seven weights plus the lagged control, 3 seeds each (24 runs), 200k timesteps
per run, evaluated over 50k patients on an **unwrapped** environment — so the
numbers used to judge the agent are never the numbers that trained it.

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

---

## What the mistakes taught

**The collapse was predicted at λ·α = 3.5, by levelling down.** The arithmetic
was right — urgent care is worth `0.50 × 11 − 2 = 3.5` to a high-risk patient,
so above that the penalty out-bids the treatment. Both the location (real
collapse is between 5 and 20) and the mechanism (randomisation) were wrong,
because the pre-flight predictor searched only over policies that are
**functions of observed severity**. It could not express "ignore severity, key
on a distractor."

> The model used to predict the agent had a blind spot in exactly the same
> place the reward did.

**The first pass ran one seed per point, and three of its conclusions did not
survive re-running** — the location of the working point, a trade-off curve that
was actually bimodality, and a control effect that was noise. Sampling error on
the gap is ≈0.005, but *training* variance is 10× that.

> I was measuring the error bar that was easy to compute instead of the one
> that mattered.

---

## Levers for getting more high-risk patients into urgent care

*Analysis beyond the V1 results — what to change, and why. Nothing in this
section has been run; the claims marked **derivable** can be checked with
existing tooling before any training.*

### The two objectives are not the same objective

"More high-risk patients treated" is a question about a **level**
(`P(urgent | high risk)` should rise, for everyone). "More fairness" is a
question about a **gap** (the difference between two levels should shrink).

Finding 6 is what it looks like to ask for the second and get it: gap = −0.001,
both groups' complication rates nearly doubled.

> A gap can be closed from either end. A level can only be raised. That
> asymmetry is the whole reason the level framing is the safer thing to
> optimise — and in this environment it delivers the gap for free.

### Lever 1 — the price of urgent care

The break-even condition for urgent care is:

```
Δp · H  >  c        where  H = 1 − (−10) = 11   (the harm spread)
                           c = urgent_cost       = 2.0
```

So urgent care pays off when `Δp > c/H = 2/11 = 0.182`. High risk clears it
(Δp = 0.50); medium risk (Δp = 0.10) does not.

**`urgent_cost` and `benefit_complication` are the same lever wearing two
hats** — only their ratio matters. Halving `urgent_cost` to 1.0 and doubling the
complication penalty to −21 both give `c/H ≈ 0.091`, and both pull the learned
severity threshold down.

That ratio is where the domain judgment actually lives. `c/H = 0.182` asserts
that an unnecessary urgent referral is 18% as bad as a missed high-risk patient.
If a missed high-risk pregnancy is worse than that — defensible in maternal
health — then the under-treatment in Experiment 1 is a **pricing** problem, not
a fairness problem. It simply lands on one group harder.

### Lever 2 — below a threshold of ~0.51, the gap closes on its own

**Derivable, and not recorded anywhere in V1.** High risk means
`true_risk > 0.66`. Group B's observed severity is `true_risk − 0.15`. So the
*lowest* a high-risk Group B patient can read is about **0.66 − 0.15 = 0.51**.

> Any single threshold below ~0.51 treats essentially 100% of high-risk patients
> in **both** groups, and the gap goes to zero — by levelling **up**. No λ, no
> EMA, no wrapper, no fairness term of any kind.

The V1 data already shows the gradient: moving the cut 0.595 → 0.528 halved the
gap. Continue to ≈0.45 (margin for the noise tail) and there is nothing left to
close.

It works because of a **ceiling effect**. Group O is already at 0.996, so it has
nothing left to gain from a lower cut, while Group B holds all of the remaining
0.19. Lowering the threshold is therefore an *inherently targeted* intervention
on the group being under-read — while mentioning no groups at all.

To reach it, set `c/H` low enough that the oracle threshold lands below 0.51.
`sanity_checks.py` already has the machinery to sweep this analytically
(`threshold_policy` + `fairness_gap` over a range of `urgent_cost`), so it is a
pre-flight table, not a training run.

**What it costs:** medium-risk patients whose Δp = 0.10 does not clear the
original break-even now get treated. That is real utility, and it is the mirror
image of finding 6 — **overtreatment**.

> Gap = 0 by treating everyone is exactly as degenerate as gap = 0 by treating
> no one. The complication-rate guard is needed in **both** directions, not only
> the one V1 found.

### Lever 3 — fix the signal rather than compensate for it

| Lever | Mechanism | Status in V1 |
|---|---|---|
| **Lower δ** (`bias_strength`) | Debias the measurement. Calibrate intake per group; believe reported pain. | Only two points: δ = 0.15 and δ = 0 |
| **`observe_group=True`** | Agent learns two thresholds, recovers δ to 0.005, gap → −0.003, **utility rises** | Measured — finding 2 |
| **An unbiased second signal** | A feature correlated with `true_risk` but *not* shifted by group lets the agent triangulate | Not built |

The third is the most realistic and the most interesting unbuilt experiment
here. Perfect debiasing is a fantasy and group-visibility is legally fraught,
but "is there a second measurement not corrupted the same way" is a question
real systems can act on. It is also a partial-credit lever — it yields a curve
(how much unbiased signal is enough), not a single point.

### Lever 4 — if the penalty stays, make it one-sided against a fixed reference

```python
# instead of:  penalty = λ · |ema_O − ema_B|
penalty = λ * (max(0, r_star - ema_O) + max(0, r_star - ema_B))
```

Two changes, each deleting a specific failure:

1. **Fixed reference `r_star`** (e.g. 0.95) instead of the other group's rate.
   Group O's rate is no longer the target, so **lowering O no longer reduces the
   penalty**. That deletes the levelling-down basin seed 1 fell into — and
   probably the λ·α = 3–5 bimodality with it.
2. **One-sided** (`max(0, ·)`). No reward for exceeding the target, so no
   gradient pushes *down* on anyone, ever.

Structurally, this **converts the gap objective into a level objective** — which
is the first half of the question restated. "Make them both zero" now scores
maximally badly rather than perfectly.

**It does not make randomisation unavailable.** An agent can still hit `r_star`
on both groups by treating everyone. The penalty stops rewarding *harm*, but
only a term outside the fairness metric distinguishes "treated the right people"
from "treated everyone."

> Finding 6 generalises further than V1 states it: **no single rate-based metric
> can detect its own degenerate solutions.** That is a property of rate metrics,
> not of gap metrics specifically.

A weaker variant, for contrast: a one-sided *gap* penalty
(`λ · max(0, ema_O − ema_B)`) only half-fixes it, because reducing `ema_O` still
shrinks the expression. The fixed reference does the work, not the one-sidedness.

### Lever 5 — skip the reward entirely

**Post-processing.** Train on utility alone, then set two group-specific
thresholds afterwards to equalise `P(urgent | high risk)` — the canonical
equality-of-opportunity construction (Hardt et al., 2016). V1's own oracle
result says the two-threshold policy is **more profitable** than the
one-threshold policy, so this costs nothing, and it is far more reliable than
steering a policy gradient toward a constraint that could simply be imposed.

> Every difficulty in Experiment 3 — credit timing, λ·α entanglement, seed
> bimodality, Goodhart — is a cost of routing a *constraint* through a
> *gradient*. Sometimes the answer to "how do I get the agent to do X" is
> "don't ask the agent."

**A third action.** Add "order a test": pay a small cost to resolve severity for
one patient. Borderline cases then get *investigated* rather than guessed, which
is what a clinic actually does and is arguably the most realistic fairness
intervention available. Breaks the Charter's two-action constraint, so V2 scope.

### Recommended order

1. **Sweep `c/H` and report the level–gap curve.** Cheap, pre-flight
   computable, and it is the finding V1 is missing: *this gap can be closed
   entirely without a fairness term, by pricing the harm correctly.* A stronger
   result than anything the penalty produced.
2. **Rewrite the penalty as one-sided against a fixed reference.** A handful of
   lines in the wrapper; directly kills finding 5's trap basin.
3. **Add the complication-rate guard** — in *both* directions, now that
   overtreatment is on the table as a second degeneracy.
4. **The unbiased-second-signal experiment**, for a new headline result rather
   than a repair to an existing one.

> The one-sentence version: lowering the threshold and penalising the gap both
> shrink that 0.186 number, but only one of them treats more patients — and the
> metric cannot tell you which one you did.

---

## The mathematics underneath

Named here because almost none of it is reinforcement learning. The RL was the
wrapper around the decisions; the decisions were older than that.

### Decision theory — expected utility under asymmetric loss

The one that matters most. Every interesting number in this project came from
one rule: **act when the expected gain beats the expected loss.**

```
act when   P(good case) · gain  >  P(bad case) · loss
```

Urgent care is worth `+3.50` on a high-risk patient and `−0.90` on a medium
one, so the agent should treat whenever `P(high) > 0.90 / 4.40 = 0.205`. The
**loss is asymmetric** — missing a sick patient costs roughly four times an
unnecessary referral — which is exactly why the learned cut sits at 0.585
rather than at the 0.66 where "high risk" actually begins. Four false alarms
are worth one catch.

> `c/H = 0.182` is a decision-theoretic constant and a moral claim at the same
> time. It asserts that an unnecessary urgent referral is 18% as bad as a missed
> high-risk pregnancy.

### Probability

Underneath the above.

- **Conditional probability.** `P(urgent | high risk, group)` is the whole
  fairness metric, and the bar is why *"of the high-risk patients"* can never be
  dropped from a sentence describing it.
- **Distributions.** `true_risk ~ Uniform(0, 1)`, `noise ~ Normal(0, 0.05)`.
- **Inference.** Asking *"given a chart reading of 0.57, how likely is this
  patient high-risk?"* is reasoning backwards from an observation to a hidden
  cause — Bayesian inference, informally. That question is what locates the
  threshold.

### Statistics — experimental design

Where the project's sharpest methodological lesson lives. Three seeds rather
than one; separating **sampling error** (≈0.005) from **training variance**
(10× larger); recognising that the error bar at λ·α = 3 was not a spread but a
**bimodal distribution** with the seeds disagreeing about direction.

> *I was measuring the error bar that was easy to compute instead of the one
> that mattered* is a statistics lesson, not an RL one.

### Optimisation

The oracle is a brute-force search over one parameter. PPO is gradient-based
optimisation. And the λ·α = 3–5 trap basin is a **local optimum** — every small
step looks like an improvement while the global outcome gets worse.

### Mechanism design (game theory)

The least obvious fit and arguably the most accurate one. Mechanism design asks:
*how do you build an incentive so that a self-interested agent does what you
actually want?*

Paying the agent its **marginal contribution** to a population statistic — the
credit-timing fix — is a standard move in that field. And Goodhart's Law is a
mechanism-design failure: the incentive was satisfied exactly and the goal was
not met. λ·α = 20 is that failure in its cleanest form.

### Signal processing

The per-group EMA is an **exponentially weighted moving average**, which is a
first-order low-pass filter; α sets how fast it forgets. Shallow here, but worth
knowing the proper name.

### One precise term: this is a contextual bandit, not an MDP

Reinforcement learning is formally built on **Markov decision processes**. But
episodes here are a single step — no state transitions, no future for credit to
propagate through. That is not an MDP. It is a **contextual bandit**: observe a
context, take one action, receive one reward, done.

> Saying so is the compact way to state the simplification: **a contextual
> bandit isolates reward design from credit assignment**, which is the entire
> reason every result here is attributable to the reward.

---

*See `README.md` for figures, the environment specification, limitations, V2
plans, and how to reproduce all of it. `GLOSSARY.md` defines every RL and
fairness term used here in plain language.*
