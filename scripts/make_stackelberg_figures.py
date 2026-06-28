from __future__ import annotations

import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
FIGURES_DIR = ROOT / "report" / "figures"
CEM_DIR = ROOT / "stackelberg" / "results" / "cem"
DEEP_DIR = ROOT / "stackelberg" / "results" / "deep_rl"

BG = "white"
INK = "#222222"
MUTED = "#666666"
GRID = "#dddddd"
CEM = "#1f77b4"
DEEP = "#d62728"
GREEN = "#2ca02c"
ORANGE = "#ff7f0e"


def font(size: int) -> ImageFont.ImageFont:
    for name in [
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Supplemental/Helvetica.ttf",
    ]:
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            pass
    return ImageFont.load_default()


F_TITLE = font(30)
F_HEAD = font(21)
F_BODY = font(17)
F_SMALL = font(14)


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def num(row: dict[str, str], key: str, default: float = 0.0) -> float:
    try:
        return float(row.get(key, "") or default)
    except Exception:
        return default


def scale(value: float, lo: float, hi: float, a: int, b: int) -> int:
    if hi <= lo:
        return (a + b) // 2
    return int(a + (value - lo) * (b - a) / (hi - lo))


def draw_axes(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], title: str, y_label: str) -> None:
    x0, y0, x1, y1 = box
    draw.rectangle(box, outline="#bbbbbb", width=1)
    for i in range(1, 5):
        y = y0 + (y1 - y0) * i // 5
        draw.line((x0, y, x1, y), fill=GRID, width=1)
    draw.text((x0, y0 - 32), title, fill=INK, font=F_HEAD)
    draw.text((x0, y1 + 10), "year", fill=MUTED, font=F_SMALL)
    draw.text((x0 - 2, y0 - 55), y_label, fill=MUTED, font=F_SMALL)


def draw_line(
    draw: ImageDraw.ImageDraw,
    data: list[dict[str, str]],
    box: tuple[int, int, int, int],
    y_key: str,
    color: str,
    y_max: float | None = None,
) -> None:
    if not data:
        return
    x0, y0, x1, y1 = box
    max_step = max(num(r, "step") for r in data)
    values = [num(r, y_key) for r in data]
    lo = min(values)
    hi = y_max if y_max is not None else max(values)
    if lo == hi:
        lo = 0.0
    points = []
    stride = max(1, len(data) // 250)
    for r in data[::stride]:
        x = scale(num(r, "step"), 1.0, max_step, x0 + 10, x1 - 10)
        y = scale(num(r, y_key), lo, hi, y1 - 15, y0 + 15)
        points.append((x, y))
    if len(points) > 1:
        draw.line(points, fill=color, width=3)
    for x, y in points[:: max(1, len(points) // 12)]:
        draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=color)


def trajectory_figure() -> Path:
    cem = rows(CEM_DIR / "grouped_stackelberg_step_metrics_cem300_10000.csv")
    deep = rows(DEEP_DIR / "deep_rl_stackelberg_step_metrics_10000.csv")
    img = Image.new("RGB", (1280, 760), BG)
    draw = ImageDraw.Draw(img)
    draw.text((60, 32), "Large-N Stackelberg trajectories", fill=INK, font=F_TITLE)
    draw.text((60, 72), "CEM completes 300 years; deep RL is stable for 100 years but lower GDP.", fill=MUTED, font=F_BODY)

    gdp_box = (80, 150, 1210, 395)
    gini_box = (80, 485, 1210, 690)
    draw_axes(draw, gdp_box, "Per-capita GDP", "GDP")
    draw_axes(draw, gini_box, "Wealth Gini", "Gini")
    draw_line(draw, cem, gdp_box, "per_capita_gdp", CEM)
    draw_line(draw, deep, gdp_box, "per_capita_gdp", DEEP)
    draw_line(draw, cem, gini_box, "wealth_gini", CEM, y_max=0.85)
    draw_line(draw, deep, gini_box, "wealth_gini", DEEP, y_max=0.85)
    draw.rectangle((870, 104, 1210, 135), fill="#f8f8f8", outline="#cccccc")
    draw.line((892, 120, 942, 120), fill=CEM, width=4)
    draw.text((950, 109), "CEM grouped Stackelberg", fill=INK, font=F_SMALL)
    draw.line((892, 132, 942, 132), fill=DEEP, width=4)
    draw.text((950, 121), "Deep RL alpha=1.0", fill=INK, font=F_SMALL)
    out = FIGURES_DIR / "stackelberg_gdp_gini_trajectory.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out)
    return out


def training_frontier_figure() -> Path:
    train = rows(CEM_DIR / "grouped_stackelberg_training_cem300_10000.csv")
    img = Image.new("RGB", (1100, 760), BG)
    draw = ImageDraw.Draw(img)
    draw.text((60, 32), "CEM candidate frontier", fill=INK, font=F_TITLE)
    draw.text((60, 72), "Each point is a candidate policy from the 300-year search.", fill=MUTED, font=F_BODY)
    box = (90, 150, 1010, 650)
    draw_axes(draw, box, "GDP vs inequality", "wealth gini")
    x0, y0, x1, y1 = box
    gdps = [num(r, "per_capita_gdp") for r in train]
    ginis = [num(r, "wealth_gini") for r in train]
    max_gdp = max(gdps) if gdps else 1.0
    for r in train:
        x = scale(num(r, "per_capita_gdp"), 0.0, max_gdp, x0 + 16, x1 - 16)
        y = scale(num(r, "wealth_gini"), min(ginis), max(ginis), y1 - 16, y0 + 16)
        color = GREEN if r.get("completed", "").lower() == "true" else "#999999"
        radius = 5 if num(r, "per_capita_gdp") >= 10_000_000 else 3
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)
    draw.text((x0, y1 + 34), "per-capita GDP", fill=MUTED, font=F_SMALL)
    draw.text((760, 116), "green = completed 300-year rollout", fill=GREEN, font=F_SMALL)
    out = FIGURES_DIR / "stackelberg_cem_training_frontier.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out)
    return out


def summary_figure() -> Path:
    summary = rows(ROOT / "results" / "advanced_stackelberg_metrics.csv")
    img = Image.new("RGB", (1200, 720), BG)
    draw = ImageDraw.Draw(img)
    draw.text((60, 34), "Advanced Stackelberg result summary", fill=INK, font=F_TITLE)
    metrics = [
        ("years", "Years", 300.0),
        ("per_capita_gdp", "GDP", 25_000_000.0),
        ("wealth_gini", "Wealth Gini", 0.85),
        ("income_gini", "Income Gini", 0.85),
    ]
    names = [r["policy"] for r in summary]
    colors = [CEM, DEEP]
    left, top = 95, 140
    panel_w, panel_h = 500, 210
    for idx, (key, title, ymax) in enumerate(metrics):
        px = left + (idx % 2) * 560
        py = top + (idx // 2) * 260
        draw.text((px, py - 35), title, fill=INK, font=F_HEAD)
        draw.rectangle((px, py, px + panel_w, py + panel_h), outline="#bbbbbb")
        for i, r in enumerate(summary):
            value = num(r, key)
            bar_h = int((value / ymax) * (panel_h - 45))
            x = px + 95 + i * 180
            draw.rectangle((x, py + panel_h - 25 - bar_h, x + 80, py + panel_h - 25), fill=colors[i % len(colors)])
            label = f"{value:.3g}"
            draw.text((x - 8, py + panel_h - 48 - bar_h), label, fill=INK, font=F_SMALL)
            draw.text((x - 35, py + panel_h - 18), names[i].replace("_", " ")[:18], fill=MUTED, font=F_SMALL)
    out = FIGURES_DIR / "advanced_stackelberg_summary.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out)
    return out


def group_outcomes_figure() -> Path:
    group_rows = rows(CEM_DIR / "grouped_stackelberg_group_metrics_cem300_10000.csv")
    final_step = max(num(r, "step") for r in group_rows)
    final = [r for r in group_rows if num(r, "step") == final_step]
    final = sorted(final, key=lambda r: num(r, "group_wealth"))
    if len(final) > 20:
        stride = max(1, len(final) // 20)
        sampled = final[::stride][:20]
    else:
        sampled = final

    img = Image.new("RGB", (1280, 760), BG)
    draw = ImageDraw.Draw(img)
    draw.text((60, 32), "CEM final-year household group outcomes", fill=INK, font=F_TITLE)
    draw.text((60, 72), "Groups are ordered by wealth; bars use normalized values for comparison.", fill=MUTED, font=F_BODY)

    metrics = [
        ("group_wealth", "Wealth", CEM),
        ("group_income", "Income", GREEN),
        ("group_labor", "Labor", ORANGE),
        ("group_tax", "Tax", DEEP),
    ]
    box = (80, 145, 1210, 650)
    draw.rectangle(box, outline="#bbbbbb")
    for i in range(1, 5):
        y = box[1] + (box[3] - box[1]) * i // 5
        draw.line((box[0], y, box[2], y), fill=GRID)

    x0, y0, x1, y1 = box
    slot = (x1 - x0 - 40) / max(1, len(sampled))
    bar_w = max(4, int(slot / (len(metrics) + 1)))
    maxima = {key: max(num(r, key) for r in sampled) or 1.0 for key, _, _ in metrics}
    for i, row in enumerate(sampled):
        base_x = int(x0 + 20 + i * slot)
        for j, (key, _label, color) in enumerate(metrics):
            value = num(row, key) / maxima[key]
            h = int(value * (y1 - y0 - 35))
            x = base_x + j * bar_w
            draw.rectangle((x, y1 - 22 - h, x + bar_w - 1, y1 - 22), fill=color)
        if i % 3 == 0:
            draw.text((base_x - 2, y1 + 8), row["group_id"], fill=MUTED, font=F_SMALL)

    legend_x = 780
    for idx, (_key, label, color) in enumerate(metrics):
        y = 106 + idx * 22
        draw.rectangle((legend_x, y, legend_x + 18, y + 12), fill=color)
        draw.text((legend_x + 28, y - 2), label, fill=INK, font=F_SMALL)
    draw.text((x0, y1 + 36), "group id, sampled across wealth-ordered groups", fill=MUTED, font=F_SMALL)
    out = FIGURES_DIR / "stackelberg_group_outcomes.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out)
    return out


def main() -> None:
    written = [summary_figure(), trajectory_figure(), training_frontier_figure(), group_outcomes_figure()]
    for path in written:
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
