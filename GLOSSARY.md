# Glossary

A living glossary of RL/ML terms as they come up in this project. Definitions are plain-language and tied to this repo's triage environment where possible. Add new entries as new terms appear.

---

## Core RL concepts

**Reinforcement Learning (RL)** — A way of training an AI system by trial and error. The system takes actions, receives numeric feedback (rewards), and gradually adjusts its behavior to earn more reward. Nobody labels "correct answers"; the reward signal is the only teacher.

**Agent** — The learner/decision-maker. In this project: the triage policy being trained, which looks at a patient and picks routine or urgent care.

**Environment** — The simulated world the agent interacts with. It presents situations, accepts the agent's action, and responds with an outcome and a reward. In this project: the synthetic triage clinic (`TriageEnv`).

**Episode** — One complete interaction from start to finish. In this project an episode is deliberately tiny: one patient arrives, the agent picks one action, the outcome happens, done. (Many RL problems have long episodes — think a whole chess game — which makes learning harder.)

**Observation** — What the agent actually gets to see about the current situation. In this project: group, observed severity, preexisting condition, pregnancy stage. Crucially, the agent does *not* see the patient's true risk — only a possibly-biased severity signal.

**State** — The full underlying situation, including things the agent can't see. Here the state includes the hidden `true_risk`. The gap between state and observation is where this project's bias lives.

**Action / action space** — What the agent can do, and the set of all its options. Here the action space has just two actions: routine care (0) or urgent care (1).

**Reward / reward function** — The numeric score the environment hands back after each action; the rulebook that defines "good behavior." The agent optimizes *exactly* what the reward says, not what we meant — which is the entire point of this project: we'll change the reward function and watch the learned behavior change.

**Policy** — The agent's decision-making strategy: a mapping from observations to actions (possibly with randomness). "Training an agent" really means "improving its policy." The end product of each experiment is a learned policy we can inspect.

**Baseline (policy)** — A simple reference strategy used for comparison, e.g. a random policy (flip a coin) or "always choose routine." If the trained agent can't beat these, training isn't working.

**Latent / hidden variable** — A value that exists in the environment but is never shown to the agent. Here: `true_risk`.

## Training

**PPO (Proximal Policy Optimization)** — The specific RL algorithm we're using. It improves the policy in small, careful steps: try the current policy, see which actions led to better-than-expected reward, nudge the policy toward those actions — but never nudge too far at once (that's the "proximal" part). Widely used because it's stable and forgiving.

**Rollout** — Letting the current policy run in the environment for a while and recording what happened (observations, actions, rewards). PPO alternates between collecting rollouts and learning from them.

**Learning curve** — A plot of reward over the course of training. Going up and flattening out usually means learning worked; flat or chaotic usually means something's wrong.

**Hyperparameters** — The knobs of the training process itself (learning rate, rollout size, etc.) — settings *we* choose, as opposed to what the agent learns. We'll mostly use Stable Baselines3's defaults.

**Non-stationary** — Describes an environment whose rules effectively change over time. Our fairness penalty makes the reward depend on running statistics of the agent's own past behavior, so the same action can earn different rewards at different times — a subtlety worth watching.

## Fairness & this project

**Reward shaping** — Adding terms to the reward function to steer the agent toward behavior you want (here: adding a fairness penalty). The classic failure mode is the agent satisfying the added term in a degenerate way — e.g., closing a fairness gap by sending *everyone* to urgent care.

**λ (lambda)** — The weight on the fairness penalty in the combined reward: `reward = utility − λ × disparity`. λ = 0 means "ignore fairness"; larger λ means the agent sacrifices more utility to reduce the disparity. Experiment 3 sweeps λ to trace this trade-off.

**Fairness penalty / disparity** — Our single fairness metric: the gap between groups in how often *high-risk* patients receive urgent care, i.e. `|P(urgent | high risk, Group B) − P(urgent | high risk, Group O)|`.

**Equality of opportunity** — A fairness criterion: people who *merit* the positive outcome (here, high-risk patients who need urgent care) should receive it at equal rates regardless of group. Our disparity metric is an equality-of-opportunity-style measure.

**Observational bias (this project's bias mechanism)** — The agent's severity signal systematically understates true risk for Group B (`observed_severity = true_risk + noise − δ` for Group B). Models symptom dismissal. The parameter **δ (delta)** controls how strong the bias is; δ = 0 turns it off.

**Under-triage** — Assigning a lower level of care than the patient's true risk warrants (routine care for a high-risk patient). The disparity we expect the utility-only agent to learn for Group B.

**EMA (exponential moving average)** — A running average that weights recent values more heavily. We'll use EMAs to track per-group urgent-care rates during training so the fairness penalty can be computed step by step.

## Tools

**Gymnasium** — The standard Python interface for RL environments (successor to OpenAI Gym). Defines the contract every environment implements — `reset()` to start an episode, `step(action)` to act — so any RL library can talk to any environment. We implement `TriageEnv` against this interface.

**Stable Baselines3 (SB3)** — A Python library of ready-made, well-tested RL algorithm implementations, including PPO. We use it so we can focus on environment and reward design rather than implementing PPO from scratch.
