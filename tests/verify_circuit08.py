from pathlib import Path
import numpy as np, pandas as pd

def main():
    p_val = Path("results/value_choice_curve.csv")
    p_learn = Path("results/reward_learning_blocks.csv")
    assert p_val.exists() and p_learn.exists(), "Run scripts/run_circuit08.py first."

    df_v = pd.read_csv(p_val).sort_values("delta_v")
    p_vals = df_v["p_choose_high"].to_numpy()
    assert p_vals[-1] > p_vals[0] + 0.25, f"Expected choice probability to rise with value difference, got {p_vals[0]:.4f} -> {p_vals[-1]:.4f}"

    rng = np.random.default_rng(51)
    obs_shift = float(p_vals[-1] - p_vals[0])
    null_shifts = []
    for _ in range(200):
        perm = rng.permutation(p_vals)
        null_shifts.append(float(perm[-1] - perm[0]))
    assert abs(obs_shift) > 1.5 * float(np.mean(np.abs(null_shifts))), "Observed value choice shift must exceed shuffled null."

    df_l = pd.read_csv(p_learn)
    assert (df_l["p_choose_high"] >= 0.0).all() and (df_l["p_choose_high"] <= 1.0).all(), "Choice probability must lie in [0, 1]."
    print("ALL CIRCUIT-08 VERIFICATION GATES PASSED.")

if __name__ == "__main__":
    main()
