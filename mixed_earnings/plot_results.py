"""Plot observed and controlled mixed earnings headlines from figure_data.json."""

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle


INK, MUTED, LINE = "#172E46", "#4C6071", "#D8E1E8"
CLASS_COLORS = ("#AA4F0E", "#006D9F", "#515E71")
ROOT = Path(__file__).resolve().parent


def validate(data):
    def count(value):
        return type(value) is int and value >= 0

    n, counts = data["headline_n"], data["actual_counts"]
    if not count(n) or n == 0 or len(counts) != 3 or not all(map(count, counts)) or sum(counts) != n:
        raise ValueError("actual_counts must contain three counts that sum to a positive headline_n")
    if not count(data["order_flip"]) or data["order_flip"] > n:
        raise ValueError("order_flip must be a count no greater than headline_n")
    if not count(data["company_n"]) or data["company_n"] == 0:
        raise ValueError("company_n must be a positive count")
    grid = data["lexical_grid"]
    if len(grid) != 2 or any(len(row) != 2 for row in grid):
        raise ValueError("grid must have two rows and two columns")
    if any(not math.isfinite(v) or abs(v) > 1.00000001 for row in grid for v in row):
        raise ValueError("grid values must be finite probability differences in [-1, 1]")
    if not 0 <= data["actual_order_score"] <= 2.00000001:
        raise ValueError("actual_order_score must be a mean absolute change between 0 and 2")


def font_for(zh):
    candidates = (["Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC", "PingFang SC"]
                  if zh else ["Arial", "DejaVu Sans"])
    installed = {font.name for font in font_manager.fontManager.ttflist}
    for family in candidates:
        if family in installed:
            return family
    raise RuntimeError(f"Install one of the following fonts: {', '.join(candidates)}")


def draw(data, zh):
    with matplotlib.rc_context({"font.family": font_for(zh), "pdf.fonttype": 42}):
        fig = plt.figure(figsize=(11.2, 6.35), facecolor="white")

        def label(x, y, string, size=11, color=INK, bold=False, align="left"):
            fig.text(x, y, string, ha=align, va="center", size=size, color=color,
                     weight="bold" if bold else "normal")

        def rect(x, y, width, height, color):
            fig.add_artist(Rectangle((x, y), width, height, facecolor=color, edgecolor="none",
                                     transform=fig.transFigure))

        def line(x0, y0, x1, y1):
            fig.add_artist(Line2D([x0, x1], [y0, y1], lw=0.8, color=LINE,
                                  transform=fig.transFigure))

        first, second = (data["lexical_grid"][0][c] - data["lexical_grid"][1][c] for c in (0, 1))
        reverses = first * second < 0
        title = ("换一种近义说法，得分更高的财报指标也变了" if zh else
                 "Changing the wording reverses which earnings metric scores higher") if reverses else (
                 "哪项财报指标利好时，模型给分更高？" if zh else
                 "Which earnings metric draws the higher model score?")
        label(.048, .922, title, 21.3, bold=True)
        label(.049, .84, "每股收益（EPS）和营收一项超预期、一项不及预期。模型同时使用单词和相邻词对预测情感。"
              if zh else "EPS and revenue send opposite signals. The model uses individual words and adjacent word pairs to predict sentiment.",
              11.1, MUTED)

        n = data["headline_n"]
        label(.049, .722, "真实标题的预测类别" if zh else "Predictions on real headlines", 15.2, bold=True)
        label(.049, .66, f"原始语序，共 {n:,} 条标题" if zh else
              f"Original clause order, {n:,} headlines", 10.5, MUTED)
        labels = ("看跌", "看涨", "中性") if zh else ("Bearish", "Bullish", "Neutral")
        for i, (category, number, color) in enumerate(zip(labels, data["actual_counts"], CLASS_COLORS)):
            y = .548 - i * .090
            label(.049, y, category, 12.0, bold=True)
            rect(.141, y - .014, .219, .028, "#EAF0F4")
            if number:
                rect(.141, y - .014, .219 * number / n, .028, color)
            label(.471, y, f"{number:,}  ({number / n:.0%})", 11.1, align="right")

        label(.049, .243, f"互换分句后，{data['order_flip']:,} / {n:,} 条预测改变类别。" if zh else
              f"Swapping clauses changed {data['order_flip']:,} of {n:,} class predictions.", 11.1, bold=True)
        score = data["actual_order_score"]
        label(.049, .193, f"换序前后，方向分的平均绝对变化为 {score:.3f}。" if zh else
              f"The mean absolute change in score was {score:.3f}.", 10.1, MUTED)

        line(.496, .179, .496, .75)
        label(.524, .722, "人工改写标题的平均方向分" if zh else "Scores on deliberately rewritten headlines", 14.5, bold=True)
        label(.524, .66, f"每格对 {data['company_n']:,} 个公司名称及两种分句顺序取平均。" if zh else
              f"Each cell averages {data['company_n']:,} company names and both clause orders.", 9.95, MUTED)
        start, width, height = .658, .147, .098
        colnames = ("beats / misses", "tops / falls short")
        for c, category in enumerate(colnames):
            label(start + (c + .475) * width, .574, category, 10.5, MUTED, align="center")
        rownames = ("EPS 超预期", "营收超预期") if zh else ("EPS beats", "Revenue beats")
        for r, scores in enumerate(data["lexical_grid"]):
            y = .439 - r * (height + .011)
            label(.524, y + height / 2, rownames[r], 11.6, bold=True)
            for c, value in enumerate(scores):
                x = start + c * width
                fill = "#E0F0F7" if value > 0 else "#F8EBDD" if value < 0 else "#ECF0F3"
                rect(x, y, width - .008, height, fill)
                cell = f"{value:+.3f}" if abs(value) >= .0005 else "0.000"
                label(x + (width - .008) / 2, y + height / 2, cell, 17.5, bold=True, align="center")
        line(.524, .312, .944, .312)
        label(.524, .27, "上行减下行" if zh else "EPS − revenue", 10.6, bold=True)
        for c, difference in enumerate((first, second)):
            label(start + (c + .475) * width, .27, f"{difference:+.3f}".replace("-", "−"),
                  13.1, "#006D9F" if difference > 0 else "#AA4F0E" if difference < 0 else MUTED,
                  bold=True, align="center")
        implication = ("两种近义写法下，得分较高的指标相反。" if zh else
                       "The higher-scoring metric switches with the wording.") if reverses else (
                       "两列给出两种措辞下得分偏向哪项指标。" if zh else
                       "The two columns compare metric preferences across wordings.")
        label(.524, .193, implication, 9.85, MUTED)
        line(.049, .129, .952, .129)
        label(.049, .083, "方向分 = 模型预测的看涨概率 − 看跌概率。图中类别均为模型预测，行间差值在四舍五入前计算。"
              if zh else "Directional score = P(bullish) − P(bearish). All classes are model predictions. Differences use unrounded scores.",
              10.1, MUTED)
        return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "figure_data.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT)
    parser.add_argument("--pdf", action="store_true", help="also save a vector PDF in each language")
    args = parser.parse_args()
    with args.input.open(encoding="utf-8-sig") as handle:
        data = json.load(handle)
    if "lexical_grid" not in data:
        with (args.input.parent / "summary.json").open(encoding="utf-8-sig") as handle:
            controlled = json.load(handle)["controlled"]
        by_wording = {r["template"]: r["grid"] for r in controlled if r["model"] == "unigram+bigram"}
        data["lexical_grid"] = [[sum(by_wording[template][row]) / 2
                                for template in ("beats/misses", "tops/falls short")]
                               for row in range(2)]
    validate(data)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for zh, suffix in [(True, "zh"), (False, "en")]:
        fig = draw(data, zh)
        with matplotlib.rc_context({"pdf.fonttype": 42}):
            fig.savefig(args.output_dir / f"mixed_earnings_{suffix}.png", dpi=300, facecolor="white")
            if args.pdf:
                fig.savefig(args.output_dir / f"mixed_earnings_{suffix}.pdf", facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    main()
