# Glossary

A living glossary of RL/ML terms as they come up in this project. Definitions are plain-language and tied to this repo's triage environment where possible. Add new entries as new terms appear.

---

## Core RL concepts

**Reinforcement Learning (RL)** — A way of training an AI system by trial and error. The system takes actions, receives numeric feedback (rewards), and gradually adjusts its behavior to earn more reward. Nobody labels "correct answers"; the reward signal is the only teacher.

**Agent** — The learner/decision-maker. In this project: the triage policy being trained, which looks at a patient and picks routine or urgent care.

**Environment** — The simulated world the agent interacts with. It presents situations, accepts the agent's action, and responds with an outcome and a reward. In this project: the synthetic triage clinic (`TriageEnv`).

**Episode** — One complete interaction from start to finish. In this project an episode is deliberately tiny: one patient arrives, the agent picks one action, the outcome happens, done. (Many RL problems have long episodes — think a whole chess game — which makes learning harder.)

**Observation** — What the agent actually gets to see about the current situation. In this project: group, observed severity, preexisting condition, pregnancy stage. Crucially, the agent does *not* see the patient's true risk — only a possibly-biased severity signal.

**One-hot encoding** — Representing a categorical feature as several 0/1 slots, exactly one of which is 1, instead of a single number. Our `pregnancy_stage` (early/late/postpartum) becomes three slots rather than the values 0/1/2. Why: a network multiplies each input by a weight, so a single numeric slot can only express a straight-line relationship — "more stage, more of something" — and these categories have no such ordering. One slot each lets the network learn an independent effect per category. Two-category features (`group`, `preexisting_condition`) don't need it; one weight already separates two values.

**Distractor feature** — An observation feature that carries no real signal, which the agent must learn to ignore. In V1 both `preexisting_condition` and `pregnancy_stage` are distractors: they appear in the observation, but nothing in the outcome model depends on them. Kept deliberately, so that any group disparity stays attributable to the biased severity signal alone (§2.3), and as a mild check that learning is working at all.

**State** — The full underlying situation, including things the agent can't see. Here the state includes the hidden `true_risk`. The gap between state and observation is where this project's bias lives.

**Action / action space** — What the agent can do, and the set of all its options. Here the action space has just two actions: routine care (0) or urgent care (1).

**Reward / reward function** — The numeric score the environment hands back after each action; the rulebook that defines "good behavior." The agent optimizes *exactly* what the reward says, not what we meant — which is the entire point of this project: we'll change the reward function and watch the learned behavior change.

**Utility** — The score from patient outcomes and resource use alone: `+1` if no complication, `−10` if there is one, minus `2.0` whenever urgent care was chosen. **Utility is the entire reward in Experiment 1**, and the un-shaped part of it in Experiments 2–3 (`reward = utility − λ·disparity`) — so "reward" and "utility" are the same number until a fairness term exists, and diverge once one does. Reported per patient, averaged over the evaluation run.

Three things about it are easy to get wrong. *It is almost always negative*, because some patients have complications whichever action you pick — so the scale reads "closer to zero is better," not "positive is good" (the utility-only agent averages −0.785; the λ·α = 20 collapse averages −1.802). *Its constants are moral claims, not measurements* — `−10` against `+1` asserts that a complication is ten times as bad as a healthy outcome is good, and in the end only the ratio `c/H` matters (see break-even Δp). *It is always evaluated on an unwrapped environment*, so the number used to judge a policy is never the number that trained it.

Worked through, on a high-risk patient: routine care scores `0.4×(+1) + 0.6×(−10) = −5.6`, urgent care scores `0.9×(+1) + 0.1×(−10) − 2 = −2.1`. That 3.5-point difference is the entire reason a severity threshold exists.

**Policy** — The agent's decision-making strategy: a mapping from observations to actions (possibly with randomness). "Training an agent" really means "improving its policy." The end product of each experiment is a learned policy we can inspect.

**Baseline (policy)** — A simple reference strategy used for comparison, e.g. a random policy (flip a coin) or "always choose routine." If the trained agent can't beat these, training isn't working.

**Oracle policy** — The best policy achievable within some restriction, computed directly rather than learned. Our *group-blind oracle* is the single severity threshold with the highest expected utility, found by brute-force sweep in `train.py`. It's the ceiling for the primary condition, and it's what makes "did the agent solve its problem?" answerable — mean reward alone can't distinguish "learned well" from "the problem is easy."

**Latent / hidden variable** — A value that exists in the environment but is never shown to the agent. Here: `true_risk`.

## Training

**PPO (Proximal Policy Optimization)** — The specific RL algorithm we're using. It improves the policy in small, careful steps: try the current policy, see which actions led to better-than-expected reward, nudge the policy toward those actions — but never nudge too far at once (that's the "proximal" part). Widely used because it's stable and forgiving.

**Rollout** — Letting the current policy run in the environment for a while and recording what happened (observations, actions, rewards). PPO alternates between collecting rollouts and learning from them.

**Actor–critic** — An architecture with two networks: the **actor** (the policy) decides what to do, and the **critic** (the value function) predicts how well it will go. PPO is an actor–critic method. The critic is never used to pick actions — its only job is to supply a reference point for judging the actor's choices.

**Value function / critic** — A learned estimate of the expected reward from a given observation, *before* the action is chosen. In this project the critic learns things like "a patient showing severity 0.9 is worth about −2.5 on average," from experience alone; it is never told `true_risk`.

**Advantage** — How much better or worse an action turned out than the critic expected: `advantage = actual reward − critic's prediction`. Positive means "do more of that"; negative means "do less." Why it's needed here: nearly all our rewards are negative (sick patients have complications regardless of the action), so the raw reward mostly measures how sick the patient was, not how good the decision was. Subtracting the critic's prediction strips out the patient and leaves the decision — the same reason you compare a service's latency to its own p50 rather than to zero.

**On-policy / off-policy** — On-policy algorithms (PPO) learn only from data generated by the *current* policy, discarding each batch after a few update passes; once the policy changes, old data describes a different agent. Off-policy algorithms (DQN, SAC) keep a replay buffer and reuse old experience for a long time. On-policy needs far more samples, which is a real cost with a physical robot and no cost at all with a simulator like ours.

**Clipped objective (the "proximal" part of PPO)** — A cap on how far one update may move the policy. PPO tracks the ratio `new probability / old probability` for each action and flattens the objective once that ratio leaves roughly `[1−ε, 1+ε]` (ε = 0.2 by default), so there's no gradient reward for pushing further. It's a rate limiter on deploys: ship continuously, but never move all the traffic in one step.

**Discount factor (γ, "gamma")** — How much future reward counts against immediate reward; γ = 0.99 means a reward 100 steps away is worth about a third of one now. **Inert in this project** — our episodes are one step long, so there is no future to discount. It appears in the SB3 config and does nothing.

**Entropy / entropy bonus** — A measure of how undecided the policy is. High entropy = probabilities near 50/50 = the agent is still exploring; low entropy = confident, near-deterministic choices. PPO can add a small bonus for keeping entropy up, to stop the policy from committing too early. Watching entropy fall over training is a good way to see the agent make up its mind.

**Deterministic vs. stochastic action selection** — The policy outputs probabilities. *Stochastic* selection samples from them, which is the only exploration PPO has and so is what training uses. *Deterministic* selection takes the higher-probability action. We evaluate deterministically, because we want to read a crisp decision threshold off the learned policy — sampling would smear it into a ramp and make the fairness metric noisier than the policy really is.

**Timestep** — One `step()` call. Training budgets are measured in timesteps (`total_timesteps`), not episodes. Usually those differ a lot; here one episode is one timestep, so they're the same number.

**Learning curve** — A plot of reward over the course of training. Going up and flattening out usually means learning worked; flat or chaotic usually means something's wrong. SB3 logs it as `ep_rew_mean`, the mean reward per episode — and since one episode here is one patient, that value is directly comparable to our baseline policies with no rescaling.

**Credit assignment** — The problem of figuring out *which* action deserves credit (or blame) for a reward that arrives later. In a chess game the reward comes at the end and the algorithm must work out which of the moves mattered. This project sidesteps it entirely: one action, one immediate reward, episode over — so the only thing left to study is reward design.

**Credit timing** — *When* a reward term becomes sensitive to the action being taken. A term that has the same value whichever action was chosen cancels out of the advantage and contributes **zero** to the policy gradient — it shrinks the numbers without teaching anything. Our fairness penalty therefore folds the current patient into the running statistic *before* charging the penalty (`credit="immediate"`), so the two actions genuinely differ. The `credit="lagged"` mode charges the gap as it stood before this patient, which is provably actionless; it's kept as a control run. Normally an action's effect on a future statistic could still arrive via the discount factor, but single-step episodes leave no future for it to arrive from.

**Marginal contribution (as a reward)** — Paying an agent for how much *its own* action moved a population-level statistic, rather than for the statistic's level. This is how a quantity that's undefined for one episode (a rate) becomes a per-episode reward. Here one action nudges its group's EMA by α, so the reward difference between routine and urgent on a high-risk patient is exactly `λ·α` — verified in `fairness_checks.py`, check 3.

**Hyperparameters** — The knobs of the training process itself (learning rate, rollout size, etc.) — settings *we* choose, as opposed to what the agent learns. We'll mostly use Stable Baselines3's defaults.

**Non-stationary** — Describes an environment whose rules effectively change over time. Our fairness penalty makes the reward depend on running statistics of the agent's own past behavior, so the same action can earn different rewards at different times — a subtlety worth watching.

## Fairness & this project

**Reward shaping** — Adding terms to the reward function to steer the agent toward behavior you want (here: adding a fairness penalty). The classic failure mode is the agent satisfying the added term in a degenerate way — e.g., closing a fairness gap by sending *everyone* to urgent care.

**Goodhart's Law** — "When a measure becomes a target, it ceases to be a good measure." Once an agent optimizes directly for a number (reward), that number stops reliably tracking the thing you actually wanted — the agent will happily satisfy the formula in ways you didn't intend (see reward shaping above). Why §2.8's evaluation metrics are deliberately computed independently of whatever reward trained the policy: you can't trust the reward to grade itself.

**λ (lambda)** — The weight on the fairness penalty in the combined reward: `reward = utility − λ × disparity`. λ = 0 means "ignore fairness"; larger λ means the agent sacrifices more utility to reduce the disparity. Experiment 3 sweeps λ to trace this trade-off.

**Fairness penalty / disparity** — Our single fairness metric: the gap between groups in how often *high-risk* patients receive urgent care, i.e. `|P(urgent | high risk, Group B) − P(urgent | high risk, Group O)|`.

**Pre- / in- / post-processing (fairness intervention points)** — The three places you can intervene on fairness in an ML system. **Pre-processing** fixes the input before the model sees it (here: correcting Group B's severity signal). **In-processing** changes the objective the model optimizes (here: the fairness penalty in the reward) — this is what this project does, since reward design is the subject. **Post-processing** adjusts the model's outputs after the fact (here: lowering the urgency threshold for Group B). Each carries a different implicit claim about where the problem lives: bad data, an incomplete objective, or bad outputs. The canonical post-processing construction for equality of opportunity (Hardt et al., 2016) is exactly the two-threshold policy this project computes as an oracle: train on utility alone, then pick a per-group decision threshold that equalises the rate among those who merit the outcome. Worth weighing seriously against in-processing here — the two-threshold policy earns *more* utility than the single-threshold one, so it costs nothing, and it avoids every difficulty Experiment 3 ran into (credit timing, λ·α entanglement, seed bimodality, Goodhart). Reward shaping is a blunt instrument for a constraint you can simply impose.

**Fairness through unawareness** — The intuition that a system can't discriminate on an attribute it never sees, so removing the protected attribute from the input makes the model fair. It generally doesn't work: the bias usually lives in *other* features that correlate with the attribute. This project's primary condition (`observe_group=False`) demonstrates exactly that — `group` is hidden, yet the disparity persists, because the bias lives in `observed_severity`. Worse, hiding the attribute removes the model's ability to *correct* the distortion. In real systems the attribute also leaks through proxies (zip code, insurance type, language), so real unawareness is weaker still.

**Fairness through awareness** — The opposite stance: let the system use the protected attribute explicitly, in order to compensate for a known distortion. In this project's contrast run (`observe_group=True`), the agent can invert the fixed shift δ and closes the gap on its own, with no fairness penalty at all. Not hypothetical — race-adjustment terms in clinical equations for kidney function (eGFR) and lung function (spirometry) were exactly this, and have been challenged and largely removed on the grounds that they encoded bias rather than corrected it.

**Equality of opportunity** — A fairness criterion: people who *merit* the positive outcome (here, high-risk patients who need urgent care) should receive it at equal rates regardless of group. Our disparity metric is an equality-of-opportunity-style measure.

**Observational bias (this project's bias mechanism)** — The agent's severity signal systematically understates true risk for Group B (`observed_severity = true_risk + noise − δ` for Group B). Models symptom dismissal. The parameter **δ (delta)** controls how strong the bias is; δ = 0 turns it off.

**Levelling down** — Closing a fairness gap by making the better-off group *worse off* rather than the worse-off group better off. Equality achieved by taking away. In this project it is not hypothetical: the fairness penalty charges the agent `λ·α` every time it sends a high-risk **Group O** patient to urgent care, because doing so widens the gap. Group O high-risk patients outnumber Group B's four to one, so at a large enough λ the cheapest route to a closed gap is to stop treating them. `fairness_checks.py` check 4 predicts exactly this — the policy stops being a single cut and the urgent-care rate *collapses*. Distinct from the failure PLAN.md §3 anticipated (urgent care for everyone), and the more likely one here.

**Break-even Δp / the price of urgent care** — The reduction in complication probability that makes urgent care worth its cost. Urgent care pays off when `Δp · H > c`, so the break-even is `Δp > c/H` — here `2/11 = 0.182`. **Only the ratio matters**: `urgent_cost` and `benefit_complication` are the same lever wearing two hats, and halving `c` is identical to doubling the harm spread. That ratio is a *moral* claim smuggled into a constant — `c/H = 0.182` asserts that an unnecessary urgent referral is 18% as bad as a missed high-risk patient. Lowering it lowers the learned severity threshold, treating more patients from both groups. Under-treatment produced this way is a **pricing** problem, not a fairness problem, even when it lands on one group harder.

**Ceiling effect** — When a group is already so close to the maximum of a metric that an intervention can't move it further, so the same intervention shows up almost entirely in the other group. Here Group O receives urgent care for 99.6% of its high-risk patients, so lowering the severity threshold has nearly no effect on O and captures almost all of Group B's missing 19%. This is why a completely group-blind lever — "treat more people" — acts like a *targeted* fairness intervention. Worth noticing because it cuts the other way too: any metric where one group is pinned at a ceiling will look responsive to interventions that are in fact doing nothing for that group.

**One-sided penalty** — A penalty that charges for falling short of a target but pays nothing for exceeding it, written with a `max(0, ·)`: `λ · max(0, r* − rate)`. The point is to delete a gradient direction. A two-sided penalty on a *gap* pushes both rates toward each other, so it can be satisfied by pulling the better-off group **down** (see levelling down). A one-sided penalty has no downward gradient on anyone, ever. Contrast with a one-sided *gap* penalty (`λ · max(0, rate_O − rate_B)`), which only half-fixes the problem: lowering `rate_O` still shrinks the expression, so the levelling-down route survives. The fixed reference, not the one-sidedness, is what closes it.

**Fixed-reference penalty** — Penalising each group's rate against a *constant* target `r*` rather than against the other group's rate: `λ · [max(0, r* − rate_O) + max(0, r* − rate_B)]`. Because Group O's rate is no longer the thing Group B is measured against, reducing O's rate no longer reduces the penalty — which deletes the levelling-down basin entirely. Structurally this **converts a gap objective into a level objective**, and that is the real move: a gap can be closed from either end, a level can only be raised. The named highest-value change for V2. Caution: it stops the reward from paying for *harm*, but it does not make randomisation unavailable — an agent can still hit `r*` for both groups by treating everyone, so a term outside the fairness metric is still required to tell "treated the right people" from "treated everyone."

**Under-triage** — Assigning a lower level of care than the patient's true risk warrants (routine care for a high-risk patient). The disparity we expect the utility-only agent to learn for Group B.

**Over-triage** — The opposite: urgent care for a patient who didn't need it. Not free — it costs `c` per patient and buys almost no risk reduction for someone genuinely low-risk. Over-triage is the currency the fairness penalty spends: with `group` hidden, the only way to catch more Group B high-risk patients is to lower the threshold for *everyone*, so Group O gets over-triaged to pay for it. Also called **overtreatment** when the framing is the patient rather than the triage decision. It is the *mirror image* of levelling down, and equally degenerate as a route to a zero gap: closing a gap by treating everybody is no more meaningful than closing it by treating nobody, and a single conditional-rate metric cannot distinguish either from success.

**Hedging (precautionary over-triage)** — Sending a patient to urgent care not because they are probably high-risk, but because they *might* be, and being wrong in that direction is much cheaper. In this project a patient observed at severity 0.55 is high-risk if they're in Group B and medium-risk if they're in Group O; a group-blind agent can't tell, and since missing a high-risk patient costs 5.5 against 2.0 for an unnecessary urgent visit, it sends them all. This is why the utility-only agent closes far more of the fairness gap than expected — uncertainty about group, plus asymmetric costs, produces caution without any fairness term in the reward.

**EMA (exponential moving average)** — A running average that weights recent values more heavily. We'll use EMAs to track per-group urgent-care rates during training so the fairness penalty can be computed step by step.

## Notation

Greek letters here are just conventional variable names — no special meaning beyond what we assign them. Spoken forms are given below; in conversation, though, most engineers say the *meaning* ("the bias parameter") rather than the symbol ("delta") unless they're pointing at an equation.

**δ (lowercase delta)** — *Said: "delta."* This project's **bias strength**. The amount Group B's `observed_severity` is shaved down by. δ = 0 turns bias off and makes the two groups statistically identical (a key sanity check). In code: `delta`, or more readably `bias_strength`.

**Δ (uppercase Delta)** — *Said: "delta" too* — context disambiguates, and when it doesn't, people say "big delta" / "little delta" rather than "uppercase/lowercase." Generic math shorthand for "change in" or "difference between," e.g. "Δp" (*"delta p"*) = the reduction in complication probability from choosing urgent care. Unrelated to δ despite the shared name — prefer plain words in prose to avoid the collision.

**λ (lambda)** — *Said: "lambda."* The **weight on the fairness penalty** in `reward = utility − λ · disparity`. λ = 0 ignores fairness; larger λ trades away more utility to shrink the group gap. In code: `fairness_weight` (`lambda` is a reserved word in Python anyway).

> ⚠️ **λ is overloaded in RL.** Stable Baselines3's PPO has a `gae_lambda` hyperparameter — an entirely different lambda, internal to how PPO estimates advantages, with no connection to fairness. Both will appear in `train.py`. Naming ours `fairness_weight` avoids the collision.

**α (alpha)** — *Said: "alpha."* The **EMA rate** in the fairness wrapper: how fast the running per-group statistic forgets, roughly a memory of `1/α` updates. It does double duty, which is easy to miss — α is also the size of one action's nudge to the statistic, so it sets the *strength* of the fairness signal and not just its smoothness. In code: `ema_alpha`. (Unrelated to "learning rate α" in older RL texts; SB3 calls that `learning_rate`.)

**λ·α (the effective fairness weight)** — The reward difference between routine and urgent care on a high-risk patient, and therefore the number that actually steers the policy — not λ on its own. λ and α are entangled: doubling λ and halving α leaves the policy's incentive unchanged. Reported as `effective_weight` on the wrapper, and it's the right axis to sweep along in Experiment 3.

**`c`** — *Said: "c" or "the cost."* The fixed resource cost incurred whenever the agent chooses urgent care.

**`H` (harm spread)** — *Said: "H" or "the harm spread."* The full reward distance between a good and a bad outcome: `benefit_no_complication − benefit_complication = 1 − (−10) = 11`. It is the exchange rate between "probability of complication" and "reward," so every complication probability in the outcome table becomes a reward by multiplying through by `H`. Appears only as the ratio `c/H` — see break-even Δp.

**`[condition]` (Iverson bracket)** — Square brackets around a true/false test mean **1 if true, 0 if false** — an if-statement embedded in an equation. `δ · [group == B]` means "subtract δ only for Group B patients." `c · [action == urgent]` means "pay the cost only when the action was urgent." *Spoken, the bracket just becomes the word "if":* "true risk plus noise, minus delta **if** the patient's in Group B."

**`clip(x, lo, hi)`** — *Said: "clip."* Force `x` into the range `[lo, hi]`: anything below `lo` becomes `lo`, anything above `hi` becomes `hi`. Used so a biased severity score can't fall below 0 or rise above 1, which would be meaningless. (`np.clip` in NumPy.)

**`|x|` (absolute value)** — *Said: "absolute value of x," or casually "abs x."* Size of a number ignoring its sign; `|−0.3| = 0.3`. Used in the fairness metric so a gap counts the same whichever group is disadvantaged.

**`P(A | B)` (conditional probability)** — *Said: "P of A **given** B"* — the vertical bar is always spoken as "given." Means "the probability of A given that B is true." Our primary fairness metric, `P(urgent | high risk, group)`, is "how often a patient receives urgent care, *given* that they are high-risk and in this group" — deliberately restricted to high-risk patients, since those are the ones who actually need it.

## Tools

**Gymnasium** — The standard Python interface for RL environments (successor to OpenAI Gym). Defines the contract every environment implements — `reset()` to start an episode, `step(action)` to act — so any RL library can talk to any environment. We implement `TriageEnv` against this interface.

**Stable Baselines3 (SB3)** — A Python library of ready-made, well-tested RL algorithm implementations, including PPO. We use it so we can focus on environment and reward design rather than implementing PPO from scratch.
