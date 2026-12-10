# circuit-08-value-based-choice-reward-learning

## Executive Summary

This project models a two-population decision circuit under value-based evidence (`delta_v` from `-0.24` to `+0.24`) and trial-by-trial reward-prediction learning across learning rates (`alpha_lr` in `0.02`, `0.10`, `0.25`).

Choice probability scales monotonically with value difference (`0.1120` to `0.8890`) with reaction time peaking near indifference (`0.2875 s` at `delta_v = 0.00`), passing all verification and shuffled-null checks.

## Method & Verification

- **Simulation engine (`src/value_based_reward_learning.jl`)**: Integrates competing NMDA gating variables (`s1`, `s2`) and AMPA-filtered noise in Julia across value differences and RPE-driven learning blocks.
- **Runner & plotting (`scripts/run_circuit08.py`)**: Executes the Julia sweeps and saves `results/value_choice_curve.csv`, `results/reward_learning_blocks.csv`, and `figures/circuit08_value_reward_learning.png`.
- **Verification gate (`tests/verify_circuit08.py`)**: Verifies choice probability shift across value differences against a shuffled-null baseline and checks learning-block probability bounds.

## Reference

- Wong-Lin, K., & colleagues on value-based decision-making, reward learning, and attractor circuits.

## Reproducibility

```bash
python3 scripts/run_circuit08.py
python3 tests/verify_circuit08.py
```

![circuit-08 Value-Based Choice and Reward Learning](figures/circuit08_value_reward_learning.png)
