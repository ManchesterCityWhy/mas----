from __future__ import annotations

import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "report" / "figures"

INK = "#222222"
MUTED = "#666666"
GRID = "#dddddd"
BASE = "#4c78a8"
INNOV = "#f58518"
GREEN = "#54a24b"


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
F_HEAD = font(20)
F_BODY = font(16)
F_SMALL = font(13)


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def val(row: dict[str, str], key: str) -> float:
    try:
        return float(row.get(key, "") or 0.0)
    except Exception:
        return 0.0


def short_policy(name: str) -> str:
    return (
        name.replace("harl_hatrpo_model", "HARL")
        .replace("harl_mappo_model", "MAPPO")
        .replace("enhanced_maddpg_model", "enh.MADDPG")
        .replace("maddpg_model", "MADDPG")
        .replace("cem_grouped_stackelberg", "CEM")
        .replace("deep_rl_alpha_1", "deepRL")
        .replace("_tax", "")
        .replace("_growth", "")
        .replace("_", " ")
    )


def bar_chart(
    draw: ImageDraw.ImageDraw,
    data: list[dict[str, str]],
    box: tuple[int, int, int, int],
    key: str,
    title: str,
    scale_factor: float = 1.0,
) -> None:
    x0, y0, x1, y1 = box
    draw.text((x0, y0 - 35), title, fill=INK, font=F_HEAD)
    draw.rectangle(box, outline="#bbbbbb")
    for i in range(1, 5):
        y = y0 + (y1 - y0) * i // 5
        draw.line((x0, y, x1, y), fill=GRID)
    max_value = max(val(row, key) for row in data) or 1.0
    slot = (x1 - x0 - 20) / max(1, len(data))
    bar_w = max(8, int(slot * 0.58))
    for i, row in enumerate(data):
        value = val(row, key)
        h = int(value / max_value * (y1 - y0 - 45))
        x = int(x0 + 10 + i * slot + (slot - bar_w) / 2)
        color = INNOV if row["category"] == "innovation" else BASE
        if row["policy"] == "harl_hatrpo_model":
            color = GREEN
        draw.rectangle((x, y1 - 25 - h, x + bar_w, y1 - 25), fill=color)
        label = f"{value / scale_factor:.2g}" if scale_factor != 1.0 else f"{value:.2g}"
        draw.text((x - 4, y1 - 45 - h), label, fill=INK, font=F_SMALL)
        draw.text((x - 14, y1 + 8), short_policy(row["policy"])[:10], fill=MUTED, font=F_SMALL)


def main() -> None:
    comparison = rows(RESULTS_DIR / "baseline_vs_innovation_metrics.csv")
    selected = [
        row
        for row in comparison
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

    img = Image.new("RGB", (1400, 820), "white")
    draw = ImageDraw.Draw(img)
    draw.text((60, 34), "Baseline reproduction vs innovation", fill=INK, font=F_TITLE)
    draw.text(
        (60, 76),
        "Baselines reproduce the TaxAI workflow on 10 households; innovation results test large-N Stackelberg policies.",
        fill=MUTED,
        font=F_BODY,
    )
    bar_chart(draw, selected, (80, 160, 1320, 390), "per_capita_gdp", "Per-capita GDP", 1_000_000.0)
    draw.text((80, 405), "bar labels are in millions", fill=MUTED, font=F_SMALL)
    bar_chart(draw, selected, (80, 505, 1320, 735), "years", "Completed years")

    out = FIGURES_DIR / "baseline_vs_innovation.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
