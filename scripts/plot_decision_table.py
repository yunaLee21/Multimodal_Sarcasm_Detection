"""Render the labeling Decision Table (reports/guides/labeling_guidelines.md, section 3) as a figure.

    python3 scripts/plot_decision_table.py

Writes reports/figures/labeling_decision_table.{png,pdf}. Plain booktabs-style table, black on white.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path("reports/figures/labeling_decision_table")

HEADERS = ["Text có mỉa mai?", "Image có mỉa mai?", "Text + Image kết hợp có mỉa mai?", "Nhãn"]
ROWS = [
    ("Không", "Không", "Không", "Non-sarcasm (0)"),
    ("Có", "Không", "Không", "Text-sarcasm (2)"),
    ("Không", "Có", "Không", "Image-sarcasm (3)"),
    ("Có", "Có", "—", "Multi-sarcasm (1)"),
    ("Không", "Không", "Có", "Multi-sarcasm (1)"),
    ("Có", "Không", "Có", "Multi-sarcasm (1)"),
    ("Không", "Có", "Có", "Multi-sarcasm (1)"),
]


def main():
    plt.rcParams["font.family"] = "DejaVu Sans"
    col_w = [2.3, 2.5, 4.0, 2.3]
    row_h = 0.42
    W, H = sum(col_w), row_h * (len(ROWS) + 1)
    fig, ax = plt.subplots(figsize=(W * 0.95, H * 0.95))
    ax.set_xlim(0, W)
    ax.set_ylim(H + 0.05, -0.05)
    ax.axis("off")
    xs = [sum(col_w[:i]) for i in range(len(col_w) + 1)]

    def row(y, cells, bold=False):
        for i, v in enumerate(cells):
            ax.text((xs[i] + xs[i + 1]) / 2, y + row_h / 2, v, ha="center", va="center",
                    fontsize=10, fontweight="bold" if bold else "normal", color="black")

    row(0, HEADERS, bold=True)
    for r, cells in enumerate(ROWS, start=1):
        row(r * row_h, cells)

    ax.plot([0, W], [0, 0], color="black", lw=1.2)              # top rule
    ax.plot([0, W], [row_h, row_h], color="black", lw=0.7)      # mid rule
    ax.plot([0, W], [H, H], color="black", lw=1.2)              # bottom rule

    OUT.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT.with_suffix(f".{ext}"), dpi=300, bbox_inches="tight", facecolor="white")
    print("wrote", OUT.with_suffix(".png"), OUT.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
