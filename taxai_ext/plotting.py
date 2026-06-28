from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import pandas as pd

from .common import FIGURES_DIR, RESULTS_DIR, ensure_dirs


plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 160,
    }
)


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    print(f"wrote {path}")


def plot_training_curves(results_dir: Path, figures_dir: Path) -> None:
    path = results_dir / "training_curves.csv"
    if not path.exists():
        return
    df = pd.read_csv(path)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.3))
    for (alg, run), part in df.groupby(["algorithm", "run"]):
        label = f"{alg}-{run}"
        axes[0].plot(part["steps"], part["gov_reward"], marker="o", linewidth=1.4, label=label)
        axes[1].plot(part["steps"], part["average_social_welfare"], marker="o", linewidth=1.4, label=label)
    axes[0].set_title("Government reward")
    axes[1].set_title("Average social welfare")
    for ax in axes:
        ax.set_xlabel("Training frames")
        ax.grid(alpha=0.25)
    axes[1].legend(fontsize=8, loc="best")
    _save(fig, figures_dir / "training_curves.png")


def plot_fairness_efficiency(results_dir: Path, figures_dir: Path) -> None:
    path = results_dir / "final_metrics.csv"
    if not path.exists():
        return
    df = pd.read_csv(path)
    fig, ax = plt.subplots(figsize=(6.2, 4.3))
    ax.scatter(df["per_capita_gdp"], df["wealth_gini"], s=65)
    for _, row in df.iterrows():
        ax.annotate(row["policy"], (row["per_capita_gdp"], row["wealth_gini"]), fontsize=7, xytext=(4, 4), textcoords="offset points")
    ax.set_xlabel("Per capita GDP")
    ax.set_ylabel("Wealth Gini")
    ax.set_title("Fairness-efficiency frontier")
    ax.grid(alpha=0.25)
    _save(fig, figures_dir / "fairness_efficiency.png")


def plot_tax_trajectories(results_dir: Path, figures_dir: Path) -> None:
    paths = [
        results_dir / "policy_step_metrics.csv",
        results_dir / "maddpg_step_metrics.csv",
        results_dir / "enhanced_maddpg_step_metrics.csv",
    ]
    frames = [pd.read_csv(p) for p in paths if p.exists()]
    if not frames:
        return
    df = pd.concat(frames, ignore_index=True)
    keep = ["balanced_tax", "redistributive_tax", "gini_responsive_tax", "maddpg_model", "enhanced_maddpg_model"]
    df = df[df["policy"].isin(keep)]
    if df.empty:
        return
    curve = df.groupby(["policy", "step"], as_index=False)[["income_tau", "wealth_tau", "government_spending"]].mean()
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))
    cols = [("income_tau", "Income tax"), ("wealth_tau", "Wealth tax"), ("government_spending", "Gov spending")]
    for ax, (col, title) in zip(axes, cols):
        for policy, part in curve.groupby("policy"):
            ax.plot(part["step"], part[col], linewidth=1.4, label=policy)
        ax.set_title(title)
        ax.set_xlabel("Step")
        ax.grid(alpha=0.25)
    axes[-1].legend(fontsize=7, loc="best")
    _save(fig, figures_dir / "tax_rate_trajectories.png")


def plot_household_groups(results_dir: Path, figures_dir: Path) -> None:
    path = results_dir / "group_metrics.csv"
    if not path.exists():
        return
    df = pd.read_csv(path)
    keep = df[df["policy"].isin(["balanced_tax", "redistributive_tax", "gini_responsive_tax"])]
    if keep.empty:
        keep = df
    group = (
        keep.groupby(["policy", "group"], as_index=False)[["group_tax", "group_labor", "group_consumption", "group_saving"]]
        .mean()
        .sort_values(["policy", "group"])
    )
    metrics = [
        ("group_tax", "Tax"),
        ("group_labor", "Labor"),
        ("group_consumption", "Consumption"),
        ("group_saving", "Saving ratio"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(9, 6))
    for ax, (col, title) in zip(axes.ravel(), metrics):
        pivot = group.pivot(index="group", columns="policy", values=col)
        pivot.loc[[g for g in ["top10", "middle40", "bottom50"] if g in pivot.index]].plot(kind="bar", ax=ax)
        ax.set_title(title)
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=0)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=7)
    _save(fig, figures_dir / "household_group_behavior.png")


def plot_final_metrics_table(results_dir: Path, figures_dir: Path) -> None:
    path = results_dir / "final_metrics.csv"
    if not path.exists():
        return
    df = pd.read_csv(path).copy()
    cols = ["policy", "years", "average_social_welfare", "per_capita_gdp", "wealth_gini", "income_gini"]
    df = df[cols].head(8)
    for col in cols[1:]:
        df[col] = df[col].map(lambda x: f"{x:.3g}")
    fig, ax = plt.subplots(figsize=(10, 2.8))
    ax.axis("off")
    table = ax.table(cellText=df.values, colLabels=df.columns, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.4)
    _save(fig, figures_dir / "final_metrics_table.png")


def plot_system_flow(figures_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.set_axis_off()
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5)

    nodes = {
        "Government": (0.7, 3.25, 2.1, 0.85),
        "Households": (0.7, 0.85, 2.1, 0.85),
        "Production": (4.0, 2.05, 2.1, 0.85),
        "Financial market": (7.15, 0.85, 2.15, 0.85),
        "Metrics": (7.15, 3.25, 2.15, 0.85),
    }
    colors = {
        "Government": "#f4d7dc",
        "Households": "#d9e8fb",
        "Production": "#e3ead6",
        "Financial market": "#eee5cf",
        "Metrics": "#e8ddf1",
    }
    for label, (x, y, w, h) in nodes.items():
        box = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            linewidth=1.2,
            edgecolor="#333333",
            facecolor=colors[label],
        )
        ax.add_patch(box)
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=12, weight="bold")

    def arrow(start: tuple[float, float], end: tuple[float, float], text: str, label_xy: tuple[float, float], rad: float = 0.0) -> None:
        patch = FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=14,
            linewidth=1.2,
            color="#333333",
            connectionstyle=f"arc3,rad={rad}",
            shrinkA=4,
            shrinkB=4,
        )
        ax.add_patch(patch)
        ax.text(label_xy[0], label_xy[1], text, ha="center", va="center", fontsize=9, color="#333333")

    arrow((1.75, 3.25), (1.75, 1.70), "tax rates,\ntransfers", (2.5, 2.45), rad=0.0)
    arrow((2.8, 1.45), (4.0, 2.38), "labor,\nsaving", (3.5, 2.05), rad=0.05)
    arrow((4.0, 2.15), (2.8, 1.08), "wage,\nincome", (3.48, 1.34), rad=-0.05)
    arrow((2.8, 1.28), (7.15, 1.28), "assets", (5.0, 1.55), rad=0.0)
    arrow((8.2, 1.70), (6.1, 2.25), "capital", (7.08, 2.24), rad=0.02)
    arrow((6.1, 2.65), (7.15, 3.45), "GDP,\nwage", (6.82, 3.22), rad=0.02)
    arrow((7.15, 3.70), (2.8, 3.70), "public statistics", (5.0, 4.08), rad=0.0)

    ax.text(
        5,
        0.18,
        "Enhanced observation adds aggregate distribution statistics: wealth/income Gini and top/bottom shares.",
        ha="center",
        va="bottom",
        fontsize=10,
        color="#555555",
    )
    _save(fig, figures_dir / "environment_structure.png")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate report figures from TaxAI result CSV files.")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--figures-dir", type=Path, default=FIGURES_DIR)
    args = parser.parse_args()
    ensure_dirs()
    plot_training_curves(args.results_dir, args.figures_dir)
    plot_fairness_efficiency(args.results_dir, args.figures_dir)
    plot_tax_trajectories(args.results_dir, args.figures_dir)
    plot_household_groups(args.results_dir, args.figures_dir)
    plot_final_metrics_table(args.results_dir, args.figures_dir)
    plot_system_flow(args.figures_dir)


if __name__ == "__main__":
    main()
