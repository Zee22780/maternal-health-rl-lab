# Project Charter – Learning Reinforcement Learning Through Reward Design

## Project Title

**Learning Reinforcement Learning Through Reward Design: A Toy Maternal Health Triage Environment**

**Owner:** Zuri Lyons

---

# Purpose

The purpose of this project is **not** to build a clinically meaningful healthcare model.

The purpose is to deepen my understanding of reinforcement learning by designing and implementing the smallest possible RL environment that allows me to observe how reward functions influence learned behavior.

More specifically, I want to understand how reward design can influence fairness-related outcomes in AI systems and how reinforcement learning fits into the broader challenge of building AI systems that better align with human values.

This project is intended as a learning exercise in:

- Reinforcement Learning
- Reward Design
- Policy Optimization
- AI Fairness
- Experimental Design
- AI Engineering

---

# Learning Goals

By the end of this project, I want to confidently explain:

- How a Gymnasium environment works
- How PPO learns from interaction with an environment
- How reward functions shape learned policies
- How changing a reward changes an agent's behavior
- How fairness objectives can be incorporated into reinforcement learning
- How to design, evaluate, and communicate an RL experiment

---

# Project Scope

## In Scope

- Build one minimal Gymnasium environment.
- Train one PPO agent using Stable Baselines3.
- Run three focused experiments.
- Visualize the results.
- Document what I learned.

---

## Out of Scope

This project will **not** attempt to:

- Build a clinically accurate healthcare simulator.
- Compare multiple RL algorithms.
- Use real healthcare data.
- Produce novel research.
- Optimize benchmark performance.

The emphasis is understanding and clarity—not sophistication.

---

# Environment

## Scenario

Each episode represents one patient arriving for triage.

The agent chooses between:

- Routine Care
- Urgent Care

The environment returns a reward based on:

- patient outcome
- intervention cost
- (optionally) fairness

---

# State

Each patient contains only a small number of features.

Example:

- Group (Black / Other)
- Symptom severity
- Underlying condition
- Pregnancy stage

Each patient also has a hidden "true risk" used internally by the environment.

---

# Actions

Only two actions for Version 1:

- Action 0 — Routine Care
- Action 1 — Urgent Care

---

# Reward Design

## Experiment 1

**Utility Only**

Reward =

Clinical Benefit − Intervention Cost

---

## Experiment 2

**Utility + Fairness**

Reward =

Clinical Benefit − Intervention Cost − λ × Fairness Penalty

Only one fairness metric will be used for Version 1.

---

# RL Algorithm

Use:

- PPO
- Stable Baselines3

No algorithm comparisons.

The objective is to understand one algorithm well.

---

# Experiments

## Experiment 1

Train using utility reward only.

Measure:

- Average reward
- Urgent care rate
- Complication rate

---

## Experiment 2

Train using utility + fairness reward.

Compare:

- Learned policy
- Fairness metric
- Reward

---

## Experiment 3

Increase λ.

Observe how policy changes.

The goal is to build intuition about reward shaping—not maximize performance.

---

# Deliverables

## Code

- Gymnasium environment
- PPO training script
- Evaluation notebook

---

## Visualizations

Simple plots showing:

- Reward during training
- Action distribution
- Fairness metric

---

## Documentation

A README describing:

- Environment
- Reward function
- Experiments
- Results
- Limitations
- Future ideas

---

## Loom Video (5–10 minutes)

Walk through:

- Why I built the project
- How the environment works
- PPO at a high level
- Reward design
- Experimental results
- What surprised me
- What I learned

---

# Success Criteria

This project is successful if I can confidently explain:

- Every part of my environment
- Every term in my reward function
- How PPO interacts with the environment
- Why the learned policy changes
- The limitations of my simulation

If another engineer asks,

> "Why did the agent learn this behavior?"

I should be able to answer without referring to notes.

---

# Version 2 Ideas (Intentionally Deferred)

Possible future extensions:

- Three-action triage
- Additional fairness metrics
- Sequential decision making
- More realistic patient dynamics
- Multiple patient populations
- Comparing PPO with other RL algorithms
- Richer synthetic outcome models

These are intentionally excluded from Version 1.

---

# Guiding Principle

> **Build the smallest environment that teaches the biggest reinforcement learning lesson.**

The objective is not complexity.

The objective is understanding.
