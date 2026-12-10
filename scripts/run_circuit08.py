import shutil, subprocess
from pathlib import Path
import matplotlib.pyplot as plt, pandas as pd

RESULTS_DIR, FIGURES_DIR = Path("results"), Path("figures")
JULIA_SRC = Path("src/value_based_reward_learning.jl")

def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True); FIGURES_DIR.mkdir(exist_ok=True)
    val_csv = RESULTS_DIR / "value_choice_curve.csv"
    learn_csv = RESULTS_DIR / "reward_learning_blocks.csv"
    assert shutil.which("julia") and JULIA_SRC.exists(), "Julia runtime and src/value_based_reward_learning.jl required."
    subprocess.run(["julia", str(JULIA_SRC), str(val_csv), str(learn_csv)], check=True)

    df_v = pd.read_csv(val_csv).sort_values("delta_v")
    df_l = pd.read_csv(learn_csv).sort_values(["alpha_lr", "trial_block"])

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10})
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2), dpi=300)

    axes[0].plot(df_v["delta_v"], df_v["p_choose_high"], marker="o", linewidth=2.2, color="#1f77b4")
    axes[0].set_title("A. Value-Based Choice Curve", fontweight="bold", loc="left")
    axes[0].set_xlabel("Value Difference delta_V"); axes[0].set_ylabel("P(Choose Option 1)")
    axes[0].grid(True, linestyle=":", alpha=0.5)

    axes[1].plot(df_v["delta_v"], df_v["mean_rt_sec"], marker="s", linewidth=2.2, color="#d95f02")
    axes[1].set_title("B. Choice RT Across Value Difference", fontweight="bold", loc="left")
    axes[1].set_xlabel("Value Difference delta_V"); axes[1].set_ylabel("Mean RT (s)")
    axes[1].grid(True, linestyle=":", alpha=0.5)

    for lr, sub in df_l.groupby("alpha_lr"):
        axes[2].plot(sub["trial_block"], sub["p_choose_high"], marker="^", linewidth=2.0, label=f"lr={lr:.2f}")
    axes[2].set_title("C. Reward Learning Acquisition", fontweight="bold", loc="left")
    axes[2].set_xlabel("Trial Block (10 trials/block)"); axes[2].set_ylabel("P(Choose Option 1)")
    axes[2].legend(frameon=False, fontsize=8.5); axes[2].grid(True, linestyle=":", alpha=0.5)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "circuit08_value_reward_learning.png", bbox_inches="tight")
    print("Completed circuit-08 value-based choice and reward learning benchmark.")

if __name__ == "__main__":
    main()
