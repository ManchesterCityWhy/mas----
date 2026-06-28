from __future__ import annotations

import argparse
from pathlib import Path
from textwrap import wrap

import imageio.v2 as imageio
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from .common import FIGURES_DIR, RESULTS_DIR, ROOT


W, H = 1280, 720
BG = (248, 249, 250)
INK = (25, 32, 44)
MUTED = (86, 96, 112)
ACCENT = (162, 20, 47)


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = [
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Light.ttc",
        "/Library/Fonts/Arial Unicode.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size, index=0)
    return ImageFont.load_default()


F_TITLE = font(44, True)
F_HEAD = font(30, True)
F_BODY = font(24)
F_SMALL = font(20)
F_MONO = font(21)


def blank(title: str, subtitle: str = "") -> Image.Image:
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, W, 12], fill=ACCENT)
    d.text((70, 54), title, font=F_TITLE, fill=INK)
    if subtitle:
        d.text((72, 112), subtitle, font=F_BODY, fill=MUTED)
    return im


def draw_wrapped(d: ImageDraw.ImageDraw, text: str, xy: tuple[int, int], width: int, fnt=F_BODY, fill=INK, line_gap=8):
    x, y = xy
    chars_per_line = max(18, int(width / (fnt.size * 0.58)))
    for para in text.split("\n"):
        lines = wrap(para, chars_per_line) or [""]
        for line in lines:
            d.text((x, y), line, font=fnt, fill=fill)
            y += fnt.size + line_gap
        y += 6
    return y


def text_slide(title: str, bullets: list[str], subtitle: str = "") -> Image.Image:
    im = blank(title, subtitle)
    d = ImageDraw.Draw(im)
    y = 175
    for bullet in bullets:
        d.ellipse([78, y + 10, 88, y + 20], fill=ACCENT)
        y = draw_wrapped(d, bullet, (105, y), 1080, F_BODY)
        y += 4
    return im


def command_slide() -> Image.Image:
    im = blank("可复现命令", "从 smoke test 到报告 PDF 的完整流程")
    d = ImageDraw.Draw(im)
    box = [85, 175, 1195, 565]
    d.rounded_rectangle(box, radius=10, fill=(28, 33, 43))
    commands = [
        "source .venv/bin/activate",
        "./scripts/run_smoke_test.sh",
        "./scripts/run_fast_baselines.sh",
        "./scripts/run_enhanced_maddpg.sh",
        "./scripts/evaluate_all.sh",
        "./scripts/make_figures.sh",
        "./scripts/build_report.sh",
    ]
    y = 205
    for cmd in commands:
        d.text((120, y), "$ " + cmd, font=F_MONO, fill=(232, 237, 243))
        y += 44
    d.text((90, 610), "输出：results/*.csv, report/figures/*.png, models/*.pt, output/taxai_optimal_tax_report.pdf", font=F_SMALL, fill=MUTED)
    return im


def terminal_slide(title: str, lines: list[str], subtitle: str = "") -> Image.Image:
    im = blank(title, subtitle)
    d = ImageDraw.Draw(im)
    box = [70, 155, 1210, 610]
    d.rounded_rectangle(box, radius=10, fill=(24, 29, 39))
    y = 185
    for line in lines[:14]:
        fill = (232, 237, 243)
        if line.startswith("$"):
            fill = (155, 220, 165)
        elif "wrote" in line or "OK" in line:
            fill = (185, 210, 255)
        d.text((100, y), line, font=F_MONO, fill=fill)
        y += 30
    return im


def metrics_slide() -> Image.Image:
    df = pd.read_csv(RESULTS_DIR / "final_metrics.csv")
    cols = ["policy", "years", "average_social_welfare", "per_capita_gdp", "wealth_gini", "income_gini"]
    df = df[cols].copy()
    df["years"] = df["years"].map(lambda x: f"{x:.1f}")
    df["average_social_welfare"] = df["average_social_welfare"].map(lambda x: f"{x:.1f}")
    df["per_capita_gdp"] = df["per_capita_gdp"].map(lambda x: f"{x/1e5:.2f}e5")
    df["wealth_gini"] = df["wealth_gini"].map(lambda x: f"{x:.3f}")
    df["income_gini"] = df["income_gini"].map(lambda x: f"{x:.3f}")

    im = blank("最终指标表", "12 个评估 episode 的均值")
    d = ImageDraw.Draw(im)
    x0, y0 = 60, 165
    widths = [275, 110, 185, 170, 145, 145]
    headers = ["policy", "years", "welfare", "GDP", "wealth Gini", "income Gini"]
    x = x0
    d.rectangle([x0, y0, 1220, y0 + 42], fill=(229, 234, 242))
    for h, w in zip(headers, widths):
        d.text((x + 8, y0 + 9), h, font=F_SMALL, fill=INK)
        x += w
    y = y0 + 48
    for _, row in df.iterrows():
        x = x0
        values = [row[c] for c in cols]
        for val, w in zip(values, widths):
            d.text((x + 8, y), str(val)[:26], font=F_SMALL, fill=INK)
            x += w
        y += 45
    d.text((70, 635), "结论：低税增长福利最高；再分配税制 Gini 最低；增强响应税制取得折中。", font=F_BODY, fill=ACCENT)
    return im


def image_slide(title: str, path: Path, subtitle: str = "") -> Image.Image:
    im = blank(title, subtitle)
    d = ImageDraw.Draw(im)
    pic = Image.open(path).convert("RGB")
    pic.thumbnail((1120, 520))
    x = (W - pic.width) // 2
    y = 155 + (520 - pic.height) // 2
    d.rectangle([x - 6, y - 6, x + pic.width + 6, y + pic.height + 6], fill=(236, 239, 244))
    im.paste(pic, (x, y))
    return im


def make_frames() -> list[Image.Image]:
    slides = [
        text_slide(
            "TaxAI 最优税收设计 Demo",
            [
                "任务：求解政府与异质家户经济体中的动态税制设计问题。",
                "交付：报告 PDF、完整代码、模型权重、结果 CSV、图表和 demo 视频。",
                "实验规模：N=10 CPU 快速配置；结论不外推到 10000 家户长训场景。",
            ],
            "基于多智能体强化学习的公平-效率权衡研究",
        ),
        terminal_slide(
            "代码结构",
            [
                "$ find taxai_ext scripts -maxdepth 2 -type f | sort",
                "scripts/run_smoke_test.sh",
                "scripts/run_fast_baselines.sh",
                "scripts/run_enhanced_maddpg.sh",
                "scripts/evaluate_all.sh",
                "scripts/make_figures.sh",
                "scripts/build_report.sh",
                "scripts/build_submission_package.sh",
                "taxai_ext/env_extensions.py",
                "taxai_ext/evaluation.py",
                "taxai_ext/plotting.py",
                "taxai_ext/train_enhanced_maddpg.py",
            ],
            "原始 TaxAI 与本作业新增代码分开保存",
        ),
        command_slide(),
        terminal_slide(
            "启动环境与训练",
            [
                "$ source .venv/bin/activate",
                "$ ./scripts/run_smoke_test.sh",
                "gov reward: ...",
                "households reward: ...",
                "$ ./scripts/run_fast_baselines.sh",
                "saved external/TaxAI/agents/models/maddpg/10/run1/agent_*.pt",
                "$ ./scripts/run_enhanced_maddpg.sh",
                "saved models/enhanced_maddpg/run_stable/agent_*.pt",
            ],
            "展示如何启动算法并保存策略网络模型",
        ),
        terminal_slide(
            "评估与图表生成",
            [
                "$ ./scripts/evaluate_all.sh",
                "wrote results/final_metrics.csv",
                "wrote results/policy_step_metrics.csv",
                "wrote results/maddpg_step_metrics.csv",
                "$ ./scripts/make_figures.sh",
                "wrote report/figures/environment_structure.png",
                "wrote report/figures/training_curves.png",
                "wrote report/figures/fairness_efficiency.png",
                "wrote report/figures/tax_rate_trajectories.png",
                "wrote report/figures/household_group_behavior.png",
            ],
            "所有最终指标和图表都由脚本生成",
        ),
        metrics_slide(),
        image_slide("环境结构", FIGURES_DIR / "environment_structure.png", "政府、家户、生产、金融市场与公共统计量的信息流"),
        image_slide("训练曲线", FIGURES_DIR / "training_curves.png", "MADDPG 与增强观测 MADDPG 的快速训练曲线"),
        image_slide("公平-效率权衡", FIGURES_DIR / "fairness_efficiency.png", "横轴人均 GDP，纵轴财富 Gini"),
        image_slide("税率轨迹", FIGURES_DIR / "tax_rate_trajectories.png", "收入税、财富税和政府支出随时间变化"),
        image_slide("家户分层行为", FIGURES_DIR / "household_group_behavior.png", "top 10%, middle 40%, bottom 50% 的税负、劳动、消费和储蓄"),
        text_slide(
            "最终结论",
            [
                "低税增长策略平均社会福利最高，但不是最公平的政策。",
                "再分配税制财富 Gini 最低，但会牺牲家户福利。",
                "增强观测和 Gini 响应税制展示了分布统计对税制设计的边际价值。",
                "快速 MADDPG 可复现并保存模型，但需要更长训练和 checkpoint selection 才能超过稳定手工策略。",
            ],
        ),
    ]
    frames: list[Image.Image] = []
    for slide in slides:
        frames.extend([slide] * 60)
    return frames


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a short MP4 demo video from generated TaxAI results.")
    parser.add_argument("--output", type=Path, default=ROOT / "demo" / "demo_recording.mp4")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frames = [frame.copy() for frame in make_frames()]
    imageio.mimsave(args.output, frames, fps=2, macro_block_size=16)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
