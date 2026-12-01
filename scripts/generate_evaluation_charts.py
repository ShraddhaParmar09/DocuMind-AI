"""Generate dark-themed evaluation PNG charts from saved JSON outputs.

Uses Pillow (already included via Streamlit dependencies) with 2x supersampling
for crisp typography and anti-aliased graphics.
"""

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_EVAL_DIR = PROJECT_ROOT / "docs" / "evaluation"
DEFAULT_OUT_DIR = PROJECT_ROOT / "docs" / "assets" / "evaluation"

# Consistent dark developer palette
BG_COLOR = "#0B1020"
CARD_COLOR = "#11182E"
BORDER_COLOR = "#1F2A44"
GRID_COLOR = "#1E293B"
TEXT_PRIMARY = "#F8FAFC"
TEXT_SECONDARY = "#94A3B8"
TEXT_MUTED = "#64748B"

INDIGO = "#6366F1"
VIOLET = "#8B5CF6"
CYAN = "#22D3EE"
EMERALD = "#10B981"
AMBER = "#F59E0B"
ROSE = "#F43F5E"
SLATE_BAR = "#334155"


def _load_font(name, size):
    candidates = [
        Path("C:/Windows/Fonts") / name,
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    ]
    for path in candidates:
        if path.exists():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


class ChartCanvas:
    """2x supersampled Pillow drawing helper."""

    def __init__(self, width=1600, height=960, scale=2):
        self.width = width
        self.height = height
        self.scale = scale
        self.img = Image.new("RGB", (width * scale, height * scale), BG_COLOR)
        self.draw = ImageDraw.Draw(self.img)

    def f(self, kind, size):
        font_map = {
            "regular": "segoeui.ttf",
            "semibold": "segoeuisl.ttf",
            "bold": "segoeuib.ttf",
            "mono": "consola.ttf",
            "mono_bold": "consolab.ttf",
        }
        return _load_font(font_map[kind], size * self.scale)

    def s(self, value):
        return int(round(value * self.scale))

    def rounded_rect(self, xy, radius, fill=None, outline=None, width=1):
        x0, y0, x1, y1 = (self.s(v) for v in xy)
        self.draw.rounded_rectangle(
            [x0, y0, x1, y1],
            radius=self.s(radius),
            fill=fill,
            outline=outline,
            width=self.s(width) if outline else 0,
        )

    def rect(self, xy, fill=None, outline=None, width=1):
        x0, y0, x1, y1 = (self.s(v) for v in xy)
        self.draw.rectangle(
            [x0, y0, x1, y1],
            fill=fill,
            outline=outline,
            width=self.s(width) if outline else 0,
        )

    def line(self, xy, fill, width=1):
        coords = [self.s(v) for v in xy]
        self.draw.line(coords, fill=fill, width=self.s(width))

    def circle(self, cx, cy, r, fill, outline=None, width=1):
        self.draw.ellipse(
            [self.s(cx - r), self.s(cy - r), self.s(cx + r), self.s(cy + r)],
            fill=fill,
            outline=outline,
            width=self.s(width) if outline else 0,
        )

    def text(self, xy, text, font, fill=TEXT_PRIMARY, anchor="la"):
        x, y = self.s(xy[0]), self.s(xy[1])
        self.draw.text((x, y), text, font=font, fill=fill, anchor=anchor)

    def header(self, title, subtitle, badge_text=None):
        self.rounded_rect([36, 30, self.width - 36, self.height - 30], 18, fill=CARD_COLOR, outline=BORDER_COLOR, width=1.5)
        self.text((76, 66), title, self.f("bold", 30), fill=TEXT_PRIMARY, anchor="la")
        self.text((76, 108), subtitle, self.f("regular", 17), fill=TEXT_SECONDARY, anchor="la")
        if badge_text:
            font = self.f("mono_bold", 14)
            bbox = self.draw.textbbox((0, 0), badge_text, font=font)
            bw = (bbox[2] - bbox[0]) / self.scale + 28
            bx0 = self.width - 76 - bw
            self.rounded_rect([bx0, 68, self.width - 76, 102], 8, fill="#17203A", outline=INDIGO, width=1.2)
            self.text((bx0 + bw / 2, 85), badge_text, font, fill=CYAN, anchor="mm")
        self.line([76, 146, self.width - 76, 146], fill=BORDER_COLOR, width=1)

    def footer(self, text):
        self.line([76, self.height - 82, self.width - 76, self.height - 82], fill=BORDER_COLOR, width=1)
        self.text((76, self.height - 56), text, self.f("mono", 13), fill=TEXT_MUTED, anchor="lm")
        self.text((self.width - 76, self.height - 56), "DocuMind AI v1.0", self.f("semibold", 13), fill=TEXT_MUTED, anchor="rm")

    def save(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        out = self.img.resize((self.width, self.height), Image.Resampling.LANCZOS)
        out.save(path, format="PNG", optimize=True)


def _short_date(iso_str):
    return str(iso_str).split("T")[0] if iso_str else "unknown-date"


def _shorten_question(q, limit=56):
    if len(q) <= limit:
        return q
    return q[: limit - 1].rstrip() + "…"


def chart_category_performance(repeat_data, out_path):
    agg = repeat_data["repeated_runs"]
    counts = agg["per_category_correct_counts"]
    runs = agg["runs"]
    total_eval = agg["overall_evaluated_count"]
    total_ok = agg["overall_correct_count"]

    items = [
        ("Answerable", counts["answerable"]["correct"], counts["answerable"]["total"], EMERALD),
        ("Unanswerable (Refusal)", counts["unanswerable"]["correct"], counts["unanswerable"]["total"], CYAN),
        ("Partial-Answer", counts["partial"]["correct"], counts["partial"]["total"], AMBER),
        ("Overall Accuracy", total_ok, total_eval, INDIGO),
    ]

    c = ChartCanvas(1600, 920)
    c.header(
        "Answer Evaluation Performance by Category",
        f"Accuracy across {runs} independent runs ({total_eval} question executions) on isolated temporary Chroma collections",
        badge_text=f"Overall: {total_ok}/{total_eval} ({agg['overall_success_rate']:.1%})",
    )

    x0, y0, x1, y1 = 130, 245, 1490, 750
    for pct in (0, 25, 50, 75, 100):
        gy = y1 - (y1 - y0) * (pct / 100.0)
        c.line([x0, gy, x1, gy], fill=GRID_COLOR, width=1)
        c.text((x0 - 16, gy), f"{pct}%", c.f("mono", 15), fill=TEXT_SECONDARY, anchor="rm")

    slot_w = (x1 - x0) / len(items)
    bar_w = 150
    for idx, (label, ok, total, color) in enumerate(items):
        rate = ok / total if total else 0.0
        cx = x0 + slot_w * (idx + 0.5)
        bx0 = cx - bar_w / 2
        bx1 = cx + bar_w / 2
        bh = (y1 - y0) * rate
        by0 = y1 - bh

        # Background track
        c.rounded_rect([bx0, y0, bx1, y1], 10, fill="#161F38")
        if bh > 0:
            c.rounded_rect([bx0, by0, bx1, y1], 10, fill=color)
        c.text(
            (cx, by0 - 44),
            f"{rate:.1%}",
            c.f("bold", 24),
            fill=TEXT_PRIMARY,
            anchor="mm",
        )
        c.text(
            (cx, by0 - 18),
            f"({ok}/{total})",
            c.f("mono", 16),
            fill=TEXT_SECONDARY,
            anchor="mm",
        )
        c.text((cx, y1 + 32), label, c.f("semibold", 18), fill=TEXT_PRIMARY, anchor="mm")

    c.footer(
        f"Source: docs/evaluation/{repeat_data['_filename']} | Date: {_short_date(repeat_data.get('generated_at_utc'))} | Model: qwen2.5:3b | {repeat_data.get('command')}"
    )
    c.save(out_path)


def chart_citation_correctness(repeat_data, out_path):
    agg = repeat_data["repeated_runs"]
    correct = agg["citation_correct_count"]
    evaluated = agg["citation_evaluated_count"]
    incorrect = evaluated - correct
    rate = agg["citation_correctness"]

    cat_stats = {}
    for run in repeat_data["runs"]:
        for row in run["results"]:
            if row.get("citation_correct") is None:
                continue
            cat = row["category"]
            entry = cat_stats.setdefault(cat, {"correct": 0, "total": 0})
            entry["total"] += 1
            if row["citation_correct"]:
                entry["correct"] += 1

    c = ChartCanvas(1600, 920)
    c.header(
        "Citation Correctness Across Expected-Citation Cases",
        "Requires both exact expected (source, chunk_index) and all expected concept groups in supports_claims",
        badge_text=f"{correct}/{evaluated} ({rate:.1%})",
    )

    # Top overall stacked bar
    c.rounded_rect([76, 184, 1524, 360], 14, fill="#0F162B", outline=BORDER_COLOR, width=1)
    c.text((108, 212), f"Overall Expected-Citation Cases: {correct} correct, {incorrect} incorrect out of {evaluated} total", c.f("semibold", 19), fill=TEXT_PRIMARY, anchor="la")
    bx0, by0, bx1, by1 = 108, 256, 1492, 314
    total_w = bx1 - bx0
    split_x = bx0 + total_w * (correct / evaluated if evaluated else 0)
    c.rounded_rect([bx0, by0, bx1, by1], 10, fill=ROSE)
    if correct > 0:
        c.rounded_rect([bx0, by0, split_x, by1], 10, fill=EMERALD)
    c.text(((bx0 + split_x) / 2, (by0 + by1) / 2), f"Correct: {correct}/{evaluated} ({rate:.1%})", c.f("bold", 18), fill="#06120E", anchor="mm")
    if incorrect > 0:
        c.text(((split_x + bx1) / 2, (by0 + by1) / 2), f"Incorrect / Refused: {incorrect}/{evaluated} ({1 - rate:.1%})", c.f("bold", 18), fill=TEXT_PRIMARY, anchor="mm")

    # Left bottom: Category breakdown
    c.rounded_rect([76, 392, 780, 800], 14, fill="#0F162B", outline=BORDER_COLOR, width=1)
    c.text((108, 422), "By Question Category", c.f("bold", 20), fill=TEXT_PRIMARY, anchor="la")
    cats = [
        ("Answerable", cat_stats.get("answerable", {"correct": 0, "total": 0}), EMERALD),
        ("Partial-Answer", cat_stats.get("partial", {"correct": 0, "total": 0}), AMBER),
    ]
    for i, (label, st, color) in enumerate(cats):
        cy = 510 + i * 130
        ok, tot = st["correct"], st["total"]
        r = ok / tot if tot else 0.0
        c.text((108, cy), f"{label}", c.f("semibold", 18), fill=TEXT_PRIMARY, anchor="la")
        c.text((748, cy), f"{ok}/{tot} ({r:.1%})", c.f("mono_bold", 18), fill=color, anchor="ra")
        c.rounded_rect([108, cy + 36, 748, cy + 72], 8, fill="#19233E")
        if r > 0:
            c.rounded_rect([108, cy + 36, 108 + (748 - 108) * r, cy + 72], 8, fill=color)

    # Right bottom: Per-run breakdown
    c.rounded_rect([820, 392, 1524, 800], 14, fill="#0F162B", outline=BORDER_COLOR, width=1)
    c.text((852, 422), "By Evaluation Run", c.f("bold", 20), fill=TEXT_PRIMARY, anchor="la")
    for i, run in enumerate(repeat_data["runs"]):
        cy = 510 + i * 130
        ok = run["citation_correct_count"]
        tot = run["citation_evaluated_count"]
        r = run["citation_correctness"]
        c.text((852, cy), f"Run {run['run_number']}", c.f("semibold", 18), fill=TEXT_PRIMARY, anchor="la")
        c.text((1492, cy), f"{ok}/{tot} ({r:.1%})", c.f("mono_bold", 18), fill=CYAN, anchor="ra")
        c.rounded_rect([852, cy + 36, 1492, cy + 72], 8, fill="#19233E")
        if r > 0:
            c.rounded_rect([852, cy + 36, 852 + (1492 - 852) * r, cy + 72], 8, fill=CYAN)

    c.footer(
        f"Source: docs/evaluation/{repeat_data['_filename']} | Date: {_short_date(repeat_data.get('generated_at_utc'))} | Expected-citation cases exclude unanswerable questions"
    )
    c.save(out_path)


def chart_retrieval_metrics(ret_data, out_path):
    m = ret_data["metrics"]
    bars = [
        ("Precision@3", m["precision"], INDIGO),
        ("Recall@3", m["recall"], VIOLET),
        ("MRR", m["mrr"], CYAN),
    ]

    c = ChartCanvas(1600, 920)
    c.header(
        "Semantic Retrieval Performance (k = 3, threshold = 0.30)",
        "Measured on fixed evaluation fixtures in an isolated temporary ChromaDB collection",
        badge_text=f"P@3={m['precision']:.3f} | R@3={m['recall']:.3f} | MRR={m['mrr']:.3f}",
    )

    x0, y0, x1, y1 = 130, 210, 920, 740
    for val in (0.0, 0.25, 0.50, 0.75, 1.00):
        gy = y1 - (y1 - y0) * val
        c.line([x0, gy, x1, gy], fill=GRID_COLOR, width=1)
        c.text((x0 - 16, gy), f"{val:.2f}", c.f("mono", 15), fill=TEXT_SECONDARY, anchor="rm")

    slot_w = (x1 - x0) / len(bars)
    bar_w = 135
    for idx, (label, val, color) in enumerate(bars):
        cx = x0 + slot_w * (idx + 0.5)
        bx0, bx1 = cx - bar_w / 2, cx + bar_w / 2
        by0 = y1 - (y1 - y0) * val
        c.rounded_rect([bx0, y0, bx1, y1], 10, fill="#161F38")
        c.rounded_rect([bx0, by0, bx1, y1], 10, fill=color)
        c.text((cx, by0 - 24), f"{val:.3f}", c.f("mono_bold", 22), fill=TEXT_PRIMARY, anchor="mm")
        c.text((cx, y1 + 32), label, c.f("semibold", 18), fill=TEXT_PRIMARY, anchor="mm")

    # Right panel: Per-query breakdown
    c.rounded_rect([970, 200, 1524, 760], 14, fill="#0F162B", outline=BORDER_COLOR, width=1)
    c.text((1002, 230), "Per-Query Retrieval Results", c.f("bold", 20), fill=TEXT_PRIMARY, anchor="la")
    for idx, row in enumerate(m["results"]):
        ry = 296 + idx * 108
        c.rounded_rect([1000, ry, 1494, ry + 86], 10, fill="#151E37")
        c.text((1020, ry + 20), _shorten_question(row["question"], 44), c.f("semibold", 16), fill=TEXT_PRIMARY, anchor="la")
        c.text(
            (1020, ry + 54),
            f"P@3: {row['precision']:.3f}   R@3: {row['recall']:.3f}   MRR: {row['mrr']:.3f}",
            c.f("mono", 15),
            fill=CYAN,
            anchor="la",
        )

    c.footer(
        f"Source: docs/evaluation/{ret_data['_filename']} | Date: {_short_date(ret_data.get('generated_at_utc'))} | {ret_data.get('command')}"
    )
    c.save(out_path)


def chart_threshold_comparison(thresh_data, out_path):
    thresholds = sorted(thresh_data["thresholds"].keys(), key=float)
    series = [
        ("Precision@3", "precision", INDIGO),
        ("Recall@3", "recall", VIOLET),
        ("MRR", "mrr", CYAN),
    ]

    c = ChartCanvas(1600, 920)
    c.header(
        "Similarity Threshold Comparison (0.20 – 0.50)",
        "Precision@3, Recall@3, and MRR at k = 3 across cosine similarity cutoffs; 0.30 is the selected baseline",
        badge_text="Baseline: 0.30",
    )

    # Legend
    lx = 130
    for name, _, color in series:
        c.rounded_rect([lx, 166, lx + 20, 186], 4, fill=color)
        c.text((lx + 30, 176), name, c.f("semibold", 16), fill=TEXT_PRIMARY, anchor="lm")
        lx += 180

    x0, y0, x1, y1 = 130, 226, 1490, 745
    for val in (0.0, 0.25, 0.50, 0.75, 1.00):
        gy = y1 - (y1 - y0) * val
        c.line([x0, gy, x1, gy], fill=GRID_COLOR, width=1)
        c.text((x0 - 16, gy), f"{val:.2f}", c.f("mono", 15), fill=TEXT_SECONDARY, anchor="rm")

    slot_w = (x1 - x0) / len(thresholds)
    bar_w = 64
    gap = 12
    for t_idx, t_key in enumerate(thresholds):
        metrics = thresh_data["thresholds"][t_key]
        cx = x0 + slot_w * (t_idx + 0.5)
        if t_key in ("0.3", "0.30"):
            c.rounded_rect([cx - 132, y0 - 10, cx + 132, y1 + 56], 12, fill="#131D3A", outline=INDIGO, width=1.2)
            c.text((cx, y1 + 42), "Selected Baseline", c.f("mono_bold", 12), fill=CYAN, anchor="mm")

        total_group = 3 * bar_w + 2 * gap
        start_x = cx - total_group / 2
        for s_idx, (_, key, color) in enumerate(series):
            val = metrics[key]
            bx0 = start_x + s_idx * (bar_w + gap)
            bx1 = bx0 + bar_w
            by0 = y1 - (y1 - y0) * val
            c.rounded_rect([bx0, y0, bx1, y1], 6, fill="#161F38")
            c.rounded_rect([bx0, by0, bx1, y1], 6, fill=color)
            c.text((bx0 + bar_w / 2, by0 - 18), f"{val:.3f}", c.f("mono_bold", 14), fill=TEXT_PRIMARY, anchor="mm")

        c.text((cx, y1 + 20), f"Threshold {float(t_key):.2f}", c.f("semibold", 17), fill=TEXT_PRIMARY, anchor="mm")

    c.footer(
        f"Source: docs/evaluation/{thresh_data['_filename']} | Date: {_short_date(thresh_data.get('generated_at_utc'))} | {thresh_data.get('command')}"
    )
    c.save(out_path)


def chart_latency_distribution(repeat_data, out_path):
    agg = repeat_data["repeated_runs"]
    mean_lat = agg["question_latency_mean_seconds"]
    lat_min, lat_max = agg["question_latency_range_seconds"]

    run1 = repeat_data["runs"][0]["results"]
    run2 = repeat_data["runs"][1]["results"]
    max_axis = max(25.0, ((int(lat_max) // 5) + 1) * 5)

    c = ChartCanvas(1600, 1020)
    c.header(
        "Per-Question Evaluation Latency Distribution (n = 24 Executions)",
        f"Run 1 vs Run 2 wall-clock latency per question | Range: {lat_min:.2f}s – {lat_max:.2f}s | Mean: {mean_lat:.2f}s",
        badge_text=f"Mean: {mean_lat:.2f}s",
    )

    # Legend
    c.rounded_rect([130, 164, 150, 184], 4, fill=INDIGO)
    c.text((160, 174), f"Run 1 (mean {repeat_data['runs'][0]['mean_latency_seconds']:.2f}s)", c.f("semibold", 15), fill=TEXT_PRIMARY, anchor="lm")
    c.rounded_rect([420, 164, 440, 184], 4, fill=CYAN)
    c.text((450, 174), f"Run 2 (mean {repeat_data['runs'][1]['mean_latency_seconds']:.2f}s)", c.f("semibold", 15), fill=TEXT_PRIMARY, anchor="lm")
    c.line([740, 174, 770, 174], fill=AMBER, width=3)
    c.text((780, 174), f"Overall Mean ({mean_lat:.2f}s)", c.f("semibold", 15), fill=AMBER, anchor="lm")

    x0, y0, x1, y1 = 620, 212, 1480, 885
    for sec in range(0, int(max_axis) + 1, 5):
        gx = x0 + (x1 - x0) * (sec / max_axis)
        c.line([gx, y0, gx, y1], fill=GRID_COLOR, width=1)
        c.text((gx, y1 + 22), f"{sec}s", c.f("mono", 14), fill=TEXT_SECONDARY, anchor="mm")

    mean_x = x0 + (x1 - x0) * (mean_lat / max_axis)
    c.line([mean_x, y0 - 8, mean_x, y1 + 4], fill=AMBER, width=2)

    row_h = (y1 - y0) / len(run1)
    for idx, (r1, r2) in enumerate(zip(run1, run2)):
        ry = y0 + idx * row_h
        q_label = _shorten_question(r1["question"], 58)
        cat_color = EMERALD if r1["category"] == "answerable" else (CYAN if r1["category"] == "unanswerable" else AMBER)
        c.text((76, ry + row_h * 0.45), f"[{r1['category'][:3].upper()}]", c.f("mono_bold", 12), fill=cat_color, anchor="lm")
        c.text((130, ry + row_h * 0.45), q_label, c.f("regular", 14), fill=TEXT_PRIMARY, anchor="lm")

        # Bar 1 & Bar 2
        b1_w = (x1 - x0) * (r1["response_time"] / max_axis)
        b2_w = (x1 - x0) * (r2["response_time"] / max_axis)
        c.rounded_rect([x0, ry + 7, x0 + max(4, b1_w), ry + 23], 4, fill=INDIGO)
        c.rounded_rect([x0, ry + 27, x0 + max(4, b2_w), ry + 43], 4, fill=CYAN)
        t1_x = x0 + max(4, b1_w) + 8
        t2_x = x0 + max(4, b2_w) + 8
        c.rounded_rect([t1_x - 2, ry + 7, t1_x + 48, ry + 23], 3, fill=CARD_COLOR)
        c.rounded_rect([t2_x - 2, ry + 27, t2_x + 48, ry + 43], 3, fill=CARD_COLOR)
        c.text((t1_x, ry + 15), f"{r1['response_time']:.2f}s", c.f("mono", 12), fill=TEXT_SECONDARY, anchor="lm")
        c.text((t2_x, ry + 35), f"{r2['response_time']:.2f}s", c.f("mono", 12), fill=TEXT_SECONDARY, anchor="lm")

    c.footer(
        f"Source: docs/evaluation/{repeat_data['_filename']} | <0.05s rows are threshold-filtered early refusals (0 LLM calls)"
    )
    c.save(out_path)


def chart_repeated_run_consistency(repeat_data, out_path):
    agg = repeat_data["repeated_runs"]
    changes = agg["outcome_changes"]
    run1 = repeat_data["runs"][0]["results"]
    run2 = repeat_data["runs"][1]["results"]

    c = ChartCanvas(1600, 1020)
    c.header(
        "Repeated-Run Consistency Matrix (Run 1 vs Run 2)",
        f"Outcome transitions between adjacent runs: {agg['outcome_change_count']}/{agg['outcome_comparison_count']} comparisons ({agg['outcome_change_rate']:.1%})",
        badge_text=f"Changes: {agg['outcome_change_count']}/{agg['outcome_comparison_count']} ({agg['outcome_change_rate']:.1%})",
    )

    # Column headers
    c.text((76, 178), "Question", c.f("bold", 16), fill=TEXT_SECONDARY, anchor="la")
    c.text((780, 178), "Category", c.f("bold", 16), fill=TEXT_SECONDARY, anchor="la")
    c.text((990, 178), "Run 1 Outcome", c.f("bold", 16), fill=TEXT_SECONDARY, anchor="la")
    c.text((1230, 178), "Run 2 Outcome", c.f("bold", 16), fill=TEXT_SECONDARY, anchor="la")
    c.text((1465, 178), "Stable?", c.f("bold", 16), fill=TEXT_SECONDARY, anchor="ma")

    def pill(x, y, outcome, correct):
        label = "answered" if outcome == "successful_answer" else outcome
        bg = "#0D3B2E" if correct else "#3B1726"
        fg = EMERALD if correct else AMBER
        c.rounded_rect([x, y, x + 205, y + 36], 8, fill=bg, outline=fg, width=1)
        mark = "PASS" if correct else "MISS"
        c.text((x + 102, y + 18), f"{mark}: {label}", c.f("mono_bold", 13), fill=fg, anchor="mm")

    y_start = 216
    row_h = 58
    for idx, (r1, r2) in enumerate(zip(run1, run2)):
        ry = y_start + idx * row_h
        changed = changes[r1["question"]]["changed_between_runs"]
        row_bg = "#1D1B38" if changed else ("#0F162B" if idx % 2 == 0 else "#131C35")
        c.rounded_rect([76, ry, 1524, ry + 48], 8, fill=row_bg, outline=AMBER if changed else None, width=1.2)
        c.text((94, ry + 24), _shorten_question(r1["question"], 58), c.f("semibold", 15), fill=TEXT_PRIMARY, anchor="lm")
        c.text((780, ry + 24), r1["category"], c.f("mono", 14), fill=TEXT_SECONDARY, anchor="lm")
        pill(980, ry + 6, r1["outcome"], r1["correct"])
        pill(1220, ry + 6, r2["outcome"], r2["correct"])
        c.text(
            (1465, ry + 24),
            "Changed" if changed else "Same",
            c.f("mono_bold", 14),
            fill=AMBER if changed else EMERALD,
            anchor="mm",
        )

    c.footer(
        f"Source: docs/evaluation/{repeat_data['_filename']} | PASS/MISS indicates evaluation correctness; highlighted row changed outcome between runs"
    )
    c.save(out_path)


def generate_all(eval_dir=DEFAULT_EVAL_DIR, out_dir=DEFAULT_OUT_DIR):
    repeat_path = eval_dir / "answer_evaluation_repeat2.json"
    retrieval_path = eval_dir / "retrieval_evaluation.json"
    threshold_path = eval_dir / "threshold_evaluation.json"

    repeat_data = json.loads(repeat_path.read_text(encoding="utf-8"))
    repeat_data["_filename"] = repeat_path.name
    ret_data = json.loads(retrieval_path.read_text(encoding="utf-8"))
    ret_data["_filename"] = retrieval_path.name
    thresh_data = json.loads(threshold_path.read_text(encoding="utf-8"))
    thresh_data["_filename"] = threshold_path.name

    chart_category_performance(repeat_data, out_dir / "01_category_performance.png")
    chart_citation_correctness(repeat_data, out_dir / "02_citation_correctness.png")
    chart_retrieval_metrics(ret_data, out_dir / "03_retrieval_metrics.png")
    chart_threshold_comparison(thresh_data, out_dir / "04_threshold_comparison.png")
    chart_latency_distribution(repeat_data, out_dir / "05_latency_distribution.png")
    chart_repeated_run_consistency(repeat_data, out_dir / "06_repeated_run_consistency.png")


def main():
    parser = argparse.ArgumentParser(
        description="Regenerate evaluation charts from saved JSON outputs."
    )
    parser.add_argument("--eval-dir", type=Path, default=DEFAULT_EVAL_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()
    generate_all(eval_dir=args.eval_dir, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
