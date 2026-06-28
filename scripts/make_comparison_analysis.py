from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "report" / "figures"
STACKELBERG_DIR = ROOT / "stackelberg" / "results"


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def metric(row: dict[str, str], key: str) -> float:
    try:
        return float(row.get(key, "") or 0.0)
    except Exception:
        return 0.0


def short_name(policy: str) -> str:
    names = {
        "low_tax_growth": "low tax",
        "balanced_tax": "balanced",
        "maddpg_model": "MADDPG",
        "enhanced_maddpg_model": "enh.MADDPG",
        "harl_mappo_model": "MAPPO",
        "harl_hatrpo_model": "HATRPO",
        "cem_grouped_stackelberg": "Ours-CEM",
        "deep_rl_alpha_1": "Ours-DRL",
    }
    return names.get(policy, policy)


def final_policy_effects() -> Path:
    rows = [
        row
        for row in read_rows(RESULTS_DIR / "baseline_vs_innovation_metrics.csv")
        if row["policy"]
        in {
            "low_tax_growth",
            "balanced_tax",
            "maddpg_model",
            "enhanced_maddpg_model",
            "harl_mappo_model",
            "harl_hatrpo_model",
            "cem_grouped_stackelberg",
            "deep_rl_alpha_1",
        }
    ]
    labels = [short_name(row["policy"]) for row in rows]
    colors = ["#4c78a8" if row["category"] == "baseline" else "#f58518" for row in rows]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.2))
    panels = [
        ("years", "Completed years", 1.0),
        ("per_capita_gdp", "Per-capita GDP (millions)", 1_000_000.0),
        ("average_social_welfare", "Average social welfare", 1.0),
        ("wealth_gini", "Wealth Gini", 1.0),
    ]
    for ax, (key, title, scale) in zip(axes.ravel(), panels):
        values = [metric(row, key) / scale for row in rows]
        ax.bar(labels, values, color=colors)
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=35, labelsize=8)
        ax.grid(axis="y", alpha=0.25)
        if key == "wealth_gini":
            income = [metric(row, "income_gini") for row in rows]
            ax.plot(labels, income, color="#333333", marker="o", linewidth=1.5, label="Income Gini")
            ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Final Policy Effects: Baseline Reproduction vs Our Models", fontsize=15)
    fig.tight_layout()
    out = FIGURES_DIR / "final_policy_effects.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def training_curve_comparison() -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    mappo_path = RESULTS_DIR / "harl_mappo_model_training_curves.csv"
    if mappo_path.exists():
        mappo = pd.read_csv(mappo_path)
        axes[0].plot(mappo["steps"], mappo["eval_average_episode_reward"], color="#4c78a8", marker="o", markersize=3)
    axes[0].set_title("MAPPO eval reward")
    axes[0].set_xlabel("env steps")
    axes[0].set_ylabel("eval episode reward")
    axes[0].grid(alpha=0.25)

    cem_path = STACKELBERG_DIR / "cem" / "grouped_stackelberg_training_cem300_10000.csv"
    if cem_path.exists():
        cem = pd.read_csv(cem_path)
        elite = cem.groupby("iteration", as_index=False).agg(score=("score", "max"), per_capita_gdp=("per_capita_gdp", "max"))
        axes[1].plot(elite["iteration"], elite["score"], color="#f58518", marker="o")
    axes[1].set_title("Ours-CEM best candidate score")
    axes[1].set_xlabel("CEM iteration")
    axes[1].set_ylabel("score")
    axes[1].grid(alpha=0.25)

    deep_path = STACKELBERG_DIR / "deep_rl" / "deep_rl_stackelberg_training_curves_10000.csv"
    if deep_path.exists():
        deep = pd.read_csv(deep_path)
        deep = deep[pd.to_numeric(deep.get("update"), errors="coerce").notna()]
        axes[2].plot(deep["update"], deep["per_capita_gdp"] / 1_000_000.0, color="#54a24b", marker="o", markersize=3)
    axes[2].set_title("Ours-DeepRL evaluation GDP")
    axes[2].set_xlabel("update")
    axes[2].set_ylabel("per-capita GDP (millions)")
    axes[2].grid(alpha=0.25)

    fig.suptitle("Training Curves Across Reproduction and Innovation Lines", fontsize=14)
    fig.tight_layout()
    out = FIGURES_DIR / "training_curve_comparison.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def main() -> None:
    for path in [final_policy_effects(), training_curve_comparison()]:
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
