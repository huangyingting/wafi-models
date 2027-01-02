"""Overview and cross-path SVG charts for `docs/01` through `docs/07` (English & Chinese).

    uv run --no-sync --with matplotlib python experiments/eval/plot_overview_figures.py

Reads only the committed JSON reports in `reports/`, so every chart rebuilds cleanly
without the experiment folder. Generates English SVGs under `docs/assets/` and
Chinese SVGs under `docs/assets/zh/`.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "data"))
import paths  # noqa: F401

from build_bilingual_tables import CHAMPIONS, ORDER
from svg_style import (
    BLUE,
    CLASS_LABELS,
    GREEN,
    GREEN_SOFT,
    GREY,
    INK,
    OLD,
    OLD_SOFT,
    PANEL_BG,
    PURPLE,
    PURPLE_LIGHT,
    PURPLE_SOFT,
    RED,
    RED_SOFT,
    SPINE,
    SUBINK,
    WARM,
    configure,
    mark_bars,
    pill_patch,
    save_svg,
    style_axes,
)

ASSETS = ROOT / "docs/assets"
LOW, HIGH = "0.001", "0.005"
CLASS_ORDER_KEYS = ["sql", "lookup", "path", "xss", "shell", "template", "nosql", "ssrf", "xml", "deser", "ldap", "xpath", "code"]

PATHS = {"student": ("Student", GREEN), "cnn": ("CNN", WARM), "transformer": ("Transformer", BLUE)}
FINAL = {"student:t2_pad3": ("Student", GREEN), "cnn:u1_k2data": ("CNN", WARM), "k2_splicehard": ("Transformer", BLUE)}


def read(name: str):
    return json.loads((ROOT / f"reports/waf_attack_{name}_v1.json").read_text())


def signed(v: float, d: int = 2) -> str:
    return f"{v:+.{d}f}".replace("-", "−")


def span(ci, d: int = 2) -> str:
    return f"[{ci[0]:.{d}f}, {ci[1]:.{d}f}]".replace("-", "−")


class Reports:
    def __init__(self):
        self.every = read("every_run")
        self.final = read("final")
        self.transformer = read("transformer_path")
        self.runs = {(r["path"], r["name"]): r for r in self.every["runs"] if r["judged"] == "as is"}
        self.moved = {(r["path"], r["name"]): r for r in self.every["runs"] if r["judged"] != "as is"}

    def capped(self, path: str, name: str) -> float:
        return self.runs[path, name]["mean"]["caps"]["10"]

    def worst(self, path: str, name: str) -> float:
        return self.runs[path, name]["hidden_in_padding"][HIGH]["worst"]


def out_path(name: str, lang: str) -> Path:
    return (ASSETS if lang == "en" else ASSETS / "zh") / f"{name}.svg"


def save(fig, name: str, lang: str, title: str) -> None:
    p = save_svg(fig, out_path(name, lang), lang=lang, title=title)
    print(p.relative_to(ROOT), flush=True)


def interval(ax, x, y, ci, color, sure=None, seeds=3, size=8.0):
    """Draw a 95% confidence interval; filled marker means the interval excludes 0."""
    sure = (ci[0] > 0 or ci[1] < 0) if sure is None else sure
    ax.plot(ci, [y, y], color=color, lw=2.6, solid_capstyle="round", alpha=0.95 if sure else 0.45, zorder=3)
    ax.plot(
        x,
        y,
        "o" if seeds > 1 else "D",
        ms=size if seeds > 1 else size - 1.5,
        mfc=color if sure else "#ffffff",
        mec=color,
        mew=1.8,
        zorder=4,
    )


def climb(d: Reports, lang: str) -> None:
    zh = lang == "zh"
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 5.2), sharey=True, gridspec_kw=dict(wspace=0.08))
    notes = (
        dict(
            student={"s0_start": "起点", "a3_freq": "换正常样本的喂法", "t2_pad3": "加填充样本"},
            cnn={"n0_start": "起点", "n1_feed": "照搬 Student 喂法", "j2_shape_slide": "折叠 + 格子错开", "u1_k2data": "加填充样本"},
            transformer={"t0_start": "起点", "t3_fold": "照搬喂法和折叠", "d1_long6": "训练 6 轮", "g1_mix": "先卷积后注意力", "k2_splicehard": "加填充样本"},
        )
        if zh
        else dict(
            student={"s0_start": "Baseline", "a3_freq": "Benign data feeding", "t2_pad3": "Add padded attacks"},
            cnn={"n0_start": "Baseline", "n1_feed": "Student feeding", "j2_shape_slide": "Fold + shifted grid", "u1_k2data": "Add padded attacks"},
            transformer={"t0_start": "Baseline", "t3_fold": "Feeding + folding", "d1_long6": "6 epochs", "g1_mix": "Conv then attention", "k2_splicehard": "Add padded attacks"},
        )
    )
    for ax, (path, (label, color)) in zip(axes, PATHS.items()):
        place = lambda n: next(i for i, k in sorted(enumerate(ORDER[path]), key=lambda x: -len(x[1])) if n.startswith(k))
        names = sorted((n for p, n in d.runs if p == path and n != "r1_request_b"), key=lambda n: (place(n), int(re.search(r"\d+", n)[0])))
        names = [n for n in names if n not in CHAMPIONS[path]]
        order = []
        for c in CHAMPIONS[path]:
            i = place(c)
            order += (
                [n for n in names if n not in order and place(n) < i]
                + [n for n in names if n not in order and place(n) == i and int(re.search(r"\d+", n)[0]) < int(re.search(r"\d+", c)[0])]
                + [c]
            )
        order += [n for n in names if n not in order]
        at = {n: i for i, n in enumerate(order)}
        for n in order:
            if n in CHAMPIONS[path]:
                continue
            y, many = d.capped(path, n), len(d.runs[path, n]["seeds"]) > 1
            if (path, n) in d.moved:
                y2 = d.moved[path, n]["mean"]["caps"]["10"]
                ax.plot([at[n]] * 2, [y, y2], color=RED, lw=1.2, alpha=0.8, zorder=2)
                ax.plot(at[n], y, "x", color=RED, ms=6, mew=1.6, zorder=3)
                y = y2
            ax.plot(at[n], y, "o", ms=5, mfc=OLD if many else "#ffffff", mec=OLD, mew=1.2, zorder=3)
        champions = CHAMPIONS[path]
        for i, n in enumerate(champions):
            y, end = d.capped(path, n), at[champions[i + 1]] if i + 1 < len(champions) else len(order)
            ax.plot([at[n], end], [y, y], color=color, lw=2.8, solid_capstyle="round", zorder=4)
            if i + 1 < len(champions):
                ax.plot([end, end], [y, d.capped(path, champions[i + 1])], color=color, lw=2.4, zorder=4)
            ax.plot(at[n], y, "o", ms=8, color=color, mec="#ffffff", mew=1.6, zorder=5)
        lines = [f"{d.capped(path, n):.2f}  {notes[path][n]}" for n in champions]
        header = "擂主演进" if zh else "Champion progression"
        ax.text(
            0.96,
            0.05,
            f"{header}\n" + "\n".join(lines),
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=9.4,
            color=INK,
            linespacing=1.55,
            bbox=dict(fc=PANEL_BG, ec=SPINE, lw=0.9, boxstyle="round,pad=0.55"),
            zorder=6,
        )
        ax.set_title(f"{label}（{len(order)} 个做法）" if zh else f"{label} ({len(order)} recipes)", color=color, loc="left", fontsize=11.5)
        ax.set_xlim(-2, len(order) + 1)
        ax.set_ylim(66, 98)
        ax.set_xlabel("实验序号（大致按时间先后）" if zh else "Trial index (chronological)")
        style_axes(ax, grid_axis="y")
    axes[0].set_ylabel("封顶分（上限 10）" if zh else "Capped score (cap 10)")
    handles = [
        Line2D([], [], color=SUBINK, lw=2.6, marker="o", mfc=SUBINK, mec="#ffffff", ms=7, label="当时的擂主" if zh else "Reigning champion"),
        Line2D([], [], ls="", marker="o", mfc=OLD, mec=OLD, ms=5.5, label="候选做法（2–3 个种子）" if zh else "Candidate (2–3 seeds)"),
        Line2D([], [], ls="", marker="o", mfc="#ffffff", mec=OLD, mew=1.3, ms=5.5, label="候选做法（1 个种子）" if zh else "Candidate (1 seed)"),
        Line2D([], [], ls="", marker="x", color=RED, mew=1.6, ms=6, label="整请求模型：原分 → 换背景分" if zh else "Whole-request: as-is → transplanted"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.06))
    title = (
        "换喂法一步涨十几到二十几分，后续上百个做法大多挤在 90–95 分"
        if zh
        else "Changing benign feeding jumped +14 to +23 points; over 100 follow-up trials clustered in 90–95"
    )
    fig.suptitle(title, x=0.065, ha="left", fontsize=13.5, fontweight="bold", y=1.01)
    save(fig, "overview/01-climb", lang, title)


def steps(d: Reports, lang: str) -> None:
    zh = lang == "zh"
    plain = lambda p, n: (d.runs[p, n]["difference"]["same_seeds"], d.runs[p, n]["difference"]["ci95"], len(d.runs[p, n]["seeds"]))

    def deeper(n):
        r = d.transformer["more_layers_or_heads"][f"{n} minus k2_splicehard"]
        return r["delta"], r["ci95"], len(d.runs["transformer", n]["seeds"])

    def removed(n):
        delta, ci, seeds = plain("transformer", n)
        return -delta, [-ci[1], -ci[0]], seeds

    groups = (
        [
            ("正常样本的喂法", RED, [("Transformer：全部字段 + 平方根抽样 + 难例", plain("transformer", "t1_feed")), ("Student：同上", plain("student", "a3_freq")), ("CNN：同上", plain("cnn", "n1_feed"))]),
            ("训练方式", PURPLE, [("Transformer：训练 3 轮 → 6 轮", plain("transformer", "d1_long6")), ("Transformer：难例 20% → 40%", removed("x3_nohard")), ("Transformer：先用正常流量预训练", removed("x1_noinit"))]),
            ("输入怎么表示", WARM, [("CNN：折叠长数字 + 格子错开", plain("cnn", "j2_shape_slide")), ("Transformer：加解码后的内容", plain("transformer", "g2_mixviews")), ("CNN：不用片段表，直接读字节", plain("cnn", "c1_native"))]),
            ("网络结构", BLUE, [("Transformer：第一层换成卷积", plain("transformer", "g1_mix")), ("Transformer：注意力 3 层、8 个头", deeper("n4_l4h8")), ("Transformer：只多一层注意力", deeper("n1_l3")), ("Transformer：只加到 8 个头", deeper("n3_h8")), ("CNN：只看局部位置，去掉整窗口汇总", plain("cnn", "g1_local"))]),
        ]
        if zh
        else [
            ("Benign feeding", RED, [("Transformer: all fields + sqrt + hard mining", plain("transformer", "t1_feed")), ("Student: same feeding upgrade", plain("student", "a3_freq")), ("CNN: same feeding upgrade", plain("cnn", "n1_feed"))]),
            ("Training recipe", PURPLE, [("Transformer: 3 → 6 epochs", plain("transformer", "d1_long6")), ("Transformer: hard mining 20% → 40%", removed("x3_nohard")), ("Transformer: benign pre-training", removed("x1_noinit"))]),
            ("Input representation", WARM, [("CNN: shape folding + shifted grid", plain("cnn", "j2_shape_slide")), ("Transformer: add decoded views", plain("transformer", "g2_mixviews")), ("CNN: raw bytes instead of n-gram table", plain("cnn", "c1_native"))]),
            ("Architecture", BLUE, [("Transformer: replace layer 1 with conv", plain("transformer", "g1_mix")), ("Transformer: 3 attn layers, 8 heads", deeper("n4_l4h8")), ("Transformer: add 1 attention layer", deeper("n1_l3")), ("Transformer: widen to 8 heads", deeper("n3_h8")), ("CNN: local heads only (drop window pool)", plain("cnn", "g1_local"))]),
        ]
    )
    fig, ax = plt.subplots(figsize=(12.2, 7.6))
    y, ticks = 0.0, []
    for title_g, color, rows in groups:
        ax.text(-0.02, y, title_g, transform=ax.get_yaxis_transform(), ha="right", va="center", color=color, fontsize=10.8, fontweight="bold")
        y += 0.95
        for label, (delta, ci, seeds) in rows:
            interval(ax, delta, y, ci, color, seeds=seeds, size=8.2)
            ax.text(1.02, y, f"{signed(delta)}   {span(ci)}", transform=ax.get_yaxis_transform(), va="center", fontsize=9.4, color=SUBINK)
            ticks.append((y, label))
            y += 1.0
        y += 0.45
    style_axes(ax, grid_axis="x", zero_x=True)
    ax.set_yticks([t for t, _ in ticks], [s for _, s in ticks])
    ax.set_ylim(y - 0.2, -0.8)
    ax.set_xlim(-18.5, 28)
    ax.set_xlabel("封顶分变化（横线为 95% 置信区间）" if zh else "Change in capped score (bars show 95% CI)")
    ax.text(1.02, -0.75, "差值    95% 区间" if zh else "Delta     95% CI", transform=ax.get_yaxis_transform(), va="center", color=GREY, fontsize=9.3, fontweight="bold")
    handles = [
        Line2D([], [], ls="", marker="o", color=SUBINK, ms=7.5, label="实心：区间不含 0（清晰有效）" if zh else "Filled: CI excludes 0"),
        Line2D([], [], ls="", marker="o", mfc="#ffffff", mec=SUBINK, mew=1.8, ms=7.5, label="空心：区间含 0（不确定）" if zh else "Hollow: CI crosses 0"),
        Line2D([], [], ls="", marker="D", color=SUBINK, ms=6.5, label="菱形：单种子" if zh else "Diamond: 1 seed"),
    ]
    ax.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.45, -0.17))
    title = "换喂法值十几到二十几分，其余改动大多只值一分上下" if zh else "Benign data feeding is worth +14 to +23 points; most other changes move the score by ~1"
    ax.set_title(title, loc="left", fontsize=13.2, pad=14)
    save(fig, "overview/02-what-each-step-is-worth", lang, title)


def aligned(d: Reports, lang: str) -> None:
    zh = lang == "zh"
    p = d.every["pilots"]["input512"]
    own = {r["name"]: r for r in p["rows"] if r["budget"] == HIGH}
    models = {"teacher_local": ("DeBERTa", PURPLE), "student_raw": ("Student", GREEN), "cnn_local": ("CNN", WARM), "transformer_local": ("Transformer", BLUE)}
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.9), sharey=True, gridspec_kw=dict(wspace=0.10))
    for i, (name, (label, color)) in enumerate(models.items()):
        x, y = own[name]["fpr"], own[name]["unseen"]
        after = p["aligned_at_0_5"][name]["new_source"]
        for ax, xs, ys, middle in ((axes[0], x, y, np.mean(x)), (axes[1], i + 0.16 * (np.arange(len(after)) - (len(after) - 1) / 2), after, i)):
            ax.plot(xs, ys, "o", ms=5.5, color=color, alpha=0.45, mec="none", zorder=4)
            ax.plot(middle, np.mean(ys), "o", ms=11.5, color=color, mec="#ffffff", mew=1.8, zorder=5)
        up = name in ("teacher_local", "cnn_local")
        fpr_lbl = f"误报 {np.mean(x):.3f}%" if zh else f"FPR {np.mean(x):.3f}%"
        axes[0].annotate(f"{label}  {np.mean(y):.1f}%\n{fpr_lbl}", (np.mean(x), np.mean(y)), (0, 13 if up else -13), textcoords="offset points", color=color, ha="center", va="bottom" if up else "top", fontsize=9.8, fontweight="bold")
        axes[1].annotate(f"{np.mean(after):.1f}%", (i, np.mean(after)), (16, 0), textcoords="offset points", color=color, va="center", fontsize=11, fontweight="bold")
    axes[0].set_title("各用各的阈值：CNN 看似领先 Student" if zh else "Own thresholds: CNN appears ahead of Student", loc="left")
    axes[1].set_title("误报对齐到 0.5% 后：CNN 的优势消失" if zh else "Aligned at 0.5% FPR: CNN's edge disappears", loc="left")
    axes[0].set_xlim(0.1, 1.0)
    axes[0].set_xlabel("实际误报率 %（各模型并不相等）" if zh else "Observed FPR % (unequal across models)")
    axes[1].set_xlim(-0.5, 3.85)
    axes[1].set_xticks(range(4), [m[0] for m in models.values()])
    axes[1].set_xlabel("统一对齐至 0.5% 误报率" if zh else "All models aligned to exactly 0.5% FPR")
    axes[0].set_ylabel("未见来源检出率 %" if zh else "Unseen-source recall (%)")
    for ax in axes:
        ax.set_ylim(38, 104)
        style_axes(ax, grid_axis="y")
    cap = "大圆点为多种子均值，小圆点为单种子；CNN 有一个种子明显掉队。" if zh else "Large dots show seed means; small dots show individual seeds. One CNN seed lags sharply."
    fig.text(0.065, -0.04, cap, ha="left", color=GREY, fontsize=9.3)
    title = "比较模型必须先对齐实际误报率" if zh else "Fair model comparisons require matching actual false-positive rates"
    fig.suptitle(title, x=0.065, ha="left", fontsize=13.5, fontweight="bold", y=1.02)
    save(fig, "overview/03-same-false-alarms", lang, title)


def shell(d: Reports, lang: str) -> None:
    zh = lang == "zh"
    p = d.every["pilots"]
    pairs = p["shell_ablate"]["paired_at_0_5"]["pool"]
    rows = (
        [
            ("Student：片段表缩到 256 格", "tiny minus student", GREEN),
            ("Transformer：直接看前 1–3 个字节", "shift minus transformer", BLUE),
            ("Transformer：加上片段表", "ngram_t minus transformer", BLUE),
            ("Transformer：注意力限前后 16 字节", "near minus transformer", BLUE),
            ("Transformer：宽度加倍", "wide minus transformer", BLUE),
            ("Transformer：训练轮数加倍", "longer minus transformer", BLUE),
        ]
        if zh
        else [
            ("Student: shrink n-gram table to 256", "tiny minus student", GREEN),
            ("Transformer: shift in prior 1–3 bytes", "shift minus transformer", BLUE),
            ("Transformer: add n-gram embeddings", "ngram_t minus transformer", BLUE),
            ("Transformer: local ±16-byte attention", "near minus transformer", BLUE),
            ("Transformer: double hidden width", "wide minus transformer", BLUE),
            ("Transformer: double training epochs", "longer minus transformer", BLUE),
        ]
    )
    fig, (left, right) = plt.subplots(1, 2, figsize=(13.2, 4.6), gridspec_kw=dict(width_ratios=(1.55, 1), wspace=0.30))
    for y, (label, key, color) in enumerate(rows):
        r = pairs[key]["recall"]
        interval(left, r["pp"], y, r["ci95"], color, seeds=1, size=8.5)
        left.text(1.02, y, signed(r["pp"], 1) + " pp", transform=left.get_yaxis_transform(), va="center", color=color, fontsize=9.5, fontweight="bold")
    style_axes(left, grid_axis="x", zero_x=True)
    left.set_yticks(range(len(rows)), [r[0] for r in rows])
    left.set_ylim(len(rows) - 0.4, -0.6)
    left.set_xlim(-50, 28)
    left.set_xlabel("总检出率变化（百分点，95% 区间）" if zh else "Recall change (percentage points, 95% CI)")
    left.set_title("认攻击依赖相邻字节组合" if zh else "Detection depends on adjacent byte patterns", loc="left")

    full = {r["model"]: r["matched_recall"] for r in p["shell_full"]["rows"] if r["scope"] == "single" and r["budget"] == float(HIGH)}
    bars = right.bar(range(3), [full[k] for k in ("blocked", "full", "nohost")], 0.52, color=[BLUE, OLD, OLD])
    mark_bars(bars, "v")
    for b in bars:
        right.text(b.get_x() + b.get_width() / 2, b.get_height() + 2.0, f"{b.get_height():.1f}%", ha="center", fontweight="bold", fontsize=9.8, color=INK)
    right.set_xticks(range(3), ["注意力\n不能跨字段", "注意力\n可以跨字段", "跨字段\n+ 遮住 Host"] if zh else ["Blocked\nacross fields", "Full\ncross-field", "Cross-field\n(Host masked)"])
    right.set_ylim(0, 104)
    right.set_ylabel("总检出率 %" if zh else "Recall (%)")
    right.set_xlabel("仅限单窗口请求" if zh else "Single-window requests only")
    right.set_title("跨字段注意力反而更差：在记背景" if zh else "Cross-field attention hurts: it memorizes context", loc="left")
    style_axes(right, grid_axis="y")
    cap = "仅 Shell 单类、单种子、误报对齐至 0.5%，用于快速探索方向而非下结论。" if zh else "Shell-only pilot, 1 seed, matched at 0.5% FPR. Directional exploration only."
    fig.text(0.06, -0.09, cap, ha="left", color=GREY, fontsize=9.2)
    title = "Shell 小规模探索：局部字节组合最关键，跨字段会抄背景近道" if zh else "Shell pilot lessons: local byte groups matter; cross-field attention memorizes background"
    fig.suptitle(title, x=0.06, ha="left", fontsize=13.2, fontweight="bold", y=1.02)
    save(fig, "overview/04-shell-lessons", lang, title)


def padding(d: Reports, lang: str) -> None:
    zh = lang == "zh"
    pairs = [("student", "a3_freq", "t2_pad3"), ("cnn", "j2_shape_slide", "u1_k2data"), ("transformer", "g1_mix", "k2_splicehard")]
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.7), gridspec_kw=dict(wspace=0.18))
    specs = (
        [(axes[0], d.worst, "短攻击藏进长内容，最差检出率", "%"), (axes[1], d.capped, "平时总成绩（封顶分）", "")]
        if zh
        else [(axes[0], d.worst, "Worst-case recall inside long padding", "%"), (axes[1], d.capped, "Overall capped score", "")]
    )
    for ax, get, sub, unit in specs:
        for i, (path, before, after) in enumerate(pairs):
            color = PATHS[path][1]
            for x, v, c in ((i - 0.19, get(path, before), OLD), (i + 0.19, get(path, after), color)):
                b = ax.bar(x, v, 0.34, color=c)
                mark_bars(b, "v")
                ax.text(x, v + 2.0, f"{v:.1f}{unit}", ha="center", color=GREY if c == OLD else c, fontweight="bold", fontsize=9.6)
        ax.set_xticks(range(3), [PATHS[p][0] for p, _, _ in pairs])
        ax.set_ylim(0, 110)
        ax.set_title(sub, loc="left")
        style_axes(ax, grid_axis="y")
    axes[0].set_ylabel("检出率 %（误报预算 0.5%）" if zh else "Recall % (0.5% FPR budget)")
    handles = [
        pill_patch(OLD, label="未加填充样本" if zh else "Without padded training examples"),
        pill_patch(BLUE, label="加入填充样本（各路径对应彩色）" if zh else "With padded examples (colored by path)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.07))
    title = "加填充样本后，藏进长内容的攻击从几乎全漏变成大多检出，且不掉总分" if zh else "Adding padded examples rescues hidden-payload recall with no loss in overall score"
    fig.suptitle(title, x=0.065, ha="left", fontsize=13.2, fontweight="bold", y=1.02)
    save(fig, "overview/05-padding-is-data", lang, title)


def confirm(d: Reports, lang: str) -> None:
    zh = lang == "zh"
    names = (
        {"k2_splicehard minus cnn:u1_k2data": "Transformer 减 CNN", "k2_splicehard minus student:t2_pad3": "Transformer 减 Student", "cnn:u1_k2data minus student:t2_pad3": "CNN 减 Student"}
        if zh
        else {"k2_splicehard minus cnn:u1_k2data": "Transformer − CNN", "k2_splicehard minus student:t2_pad3": "Transformer − Student", "cnn:u1_k2data minus student:t2_pad3": "CNN − Student"}
    )
    fig, ax = plt.subplots(figsize=(10.8, 4.4))
    for i, key in enumerate(names):
        for k, (half, color) in enumerate((("selection_half", OLD), ("confirmation_half", BLUE))):
            r = d.final[half]["pairs"][key]
            y = i + (k - 0.5) * 0.36
            interval(ax, r["delta"], y, r["ci95"], color, size=8.8)
            ax.text(12.2, y, f"{signed(r['delta'])}   {span(r['ci95'])}", va="center", fontsize=9.8, color=GREY if k == 0 else color, fontweight="bold" if k == 1 else "normal")
    style_axes(ax, grid_axis="x", zero_x=True)
    ax.set_yticks(range(3), list(names.values()))
    ax.set_ylim(2.6, -0.6)
    ax.set_xlim(-5.2, 12.0)
    ax.set_xlabel("封顶分差值（横线为 95% 置信区间，空心表示不确定）" if zh else "Capped score difference (95% CI; hollow = crosses 0)")
    handles = [
        Line2D([], [], color=OLD, marker="o", lw=2.4, ms=7.5, label="选拔集（挑模型用过）" if zh else "Selection half (used during search)"),
        Line2D([], [], color=BLUE, marker="o", lw=2.4, ms=7.5, label="确认集（未参与挑选）" if zh else "Confirmation half (untouched holdout)"),
    ]
    ax.legend(handles=handles, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.18))
    title = "换到未参与挑选的确认集，Transformer 依然第一，CNN 对 Student 的优势消失" if zh else "On the untouched confirmation half, Transformer stays #1 while CNN loses its lead over Student"
    ax.set_title(title, loc="left", fontsize=12.8, pad=14)
    save(fig, "overview/06-selection-and-confirmation", lang, title)


def goals(d: Reports, lang: str) -> None:
    zh = lang == "zh"
    s, c = d.final["selection_half"], d.final["confirmation_half"]
    get = lambda f: [f(n) for n in FINAL]
    worst = {n: d.final["hidden_in_padding"][n][HIGH]["worst"] for n in FINAL}
    cpu = {n: d.final["cpu_ms"][n.split(":")[-1]] for n in FINAL}
    panels = (
        [
            ("泛化：未见来源 13 类平均", "越高越好 →", True, get(lambda n: s[n][HIGH]["holdout_macro"]), 100, "{:.1f}%", None),
            ("长攻击漏检：未见来源", "← 越低越好", False, get(lambda n: s[n][HIGH]["hold_long_miss"]), 60, "{:.1f}%", None),
            ("抗填充：藏进长内容最差检出", "越高越好 →", True, get(lambda n: worst[n]), 100, "{:.1f}%", None),
            ("误报：选拔阈值用于确认集", "← 越低越好", False, get(lambda n: c[n]["cutoff_from_select"][HIGH]["alarm"]), 0.8, "{:.2f}%", (0.5, "预算 0.5%")),
            ("长字段正常请求误报", "← 越低越好", False, get(lambda n: s[n][HIGH]["long_benign_alarm"]), 0.125, "{:.3f}%", (0.1, "上限 0.1%")),
            ("单线程 CPU 耗时（P95）", "← 越低越好", False, get(lambda n: cpu[n][1]), 15.5, "{:.1f} ms", None),
        ]
        if zh
        else [
            ("Generalization: unseen-source macro", "Higher is better →", True, get(lambda n: s[n][HIGH]["holdout_macro"]), 100, "{:.1f}%", None),
            ("Long-attack miss: unseen sources", "← Lower is better", False, get(lambda n: s[n][HIGH]["hold_long_miss"]), 60, "{:.1f}%", None),
            ("Padding resilience: worst-case recall", "Higher is better →", True, get(lambda n: worst[n]), 100, "{:.1f}%", None),
            ("FPR transfer: selection cutoff on confirm", "← Lower is better", False, get(lambda n: c[n]["cutoff_from_select"][HIGH]["alarm"]), 0.8, "{:.2f}%", (0.5, "0.5% budget")),
            ("Long-field benign FPR", "← Lower is better", False, get(lambda n: s[n][HIGH]["long_benign_alarm"]), 0.125, "{:.3f}%", (0.1, "0.1% limit")),
            ("Single-thread CPU P95", "← Lower is better", False, get(lambda n: cpu[n][1]), 15.5, "{:.1f} ms", None),
        ]
    )
    fig, axes = plt.subplots(2, 3, figsize=(13.6, 5.8), gridspec_kw=dict(hspace=0.68, wspace=0.14), sharey=True)
    for ax, (sub, way, higher_better, values, top, fmt, limit) in zip(axes.flat, panels):
        best = int(np.argmax(values) if higher_better else np.argmin(values))
        for y, ((label, color), v) in enumerate(zip(FINAL.values(), values)):
            b = ax.barh(y, v, 0.58, color=color, alpha=0.95 if y == best else 0.30)
            mark_bars(b, "h")
            inside = v > 0.36 * top
            ax.text(
                v + (-0.025 if inside else 0.025) * top,
                y,
                fmt.format(v),
                va="center",
                ha="right" if inside else "left",
                fontweight="bold" if y == best else "normal",
                fontsize=9.6,
                color="#ffffff" if (inside and y == best) else INK,
            )
        if limit:
            ax.axvline(limit[0], color=RED, lw=1.3, ls="--", zorder=4)
            ax.text(limit[0], -0.64, limit[1], color=RED, ha="center", va="bottom", fontsize=8.8, fontweight="bold")
        ax.set_yticks(range(3), [v[0] for v in FINAL.values()])
        ax.set_ylim(2.55, -0.65)
        ax.set_xlim(0, top)
        ax.set_xticks([])
        style_axes(ax, grid_axis=None, bottom_spine=False)
        ax.set_title(sub, loc="left", fontsize=10.8, pad=16)
        ax.text(0.0, -0.10, way, transform=ax.transAxes, ha="left", va="top", color=GREY, fontsize=9)
    title = "Transformer 在泛化、长攻击、抗填充和误报迁移上领先；Student 在长字段误报和 CPU 领先" if zh else "Transformer leads on generalization, long attacks, padding, and FPR transfer; Student leads on CPU & long-field FPR"
    cap = "深色柱为该项最优；3 个种子平均，误报预算 0.5%。" if zh else "Dark bars mark the winner per metric. 3-seed means at the 0.5% FPR budget."
    fig.suptitle(title, x=0.06, ha="left", fontsize=12.8, fontweight="bold", y=1.03)
    fig.text(0.06, -0.02, cap, ha="left", color=GREY, fontsize=9.2)
    save(fig, "overview/07-final-comparison", lang, title)


def classes(d: Reports, lang: str) -> None:
    zh = lang == "zh"
    labels = [CLASS_LABELS[lang][k] for k in CLASS_ORDER_KEYS]
    rows = {n: d.final["selection_half"][n][HIGH]["holdout_class"] for n in FINAL}
    order = np.argsort(rows["k2_splicehard"])
    grid = np.array(list(rows.values()))[:, order]
    counts = np.array([d.every["exam"]["held_out"]["by_class"][k] for k in d.every["classes"]])[order]
    fig, ax = plt.subplots(figsize=(15.0, 3.7))
    image = ax.imshow(grid, cmap="Blues", vmin=65, vmax=100, aspect="auto")
    best = grid.argmax(0)
    for (y, x), v in np.ndenumerate(grid):
        ax.text(x, y, f"{v:.1f}", ha="center", va="center", color="#ffffff" if v > 85 else INK, fontsize=10.8, fontweight="bold" if y == best[x] else "normal")
        if y == best[x]:
            ax.add_patch(plt.Rectangle((x - 0.44, y - 0.42), 0.88, 0.84, fill=False, ec=WARM, lw=2.4, zorder=5))
    unit = " 条" if zh else ""
    ax.set_xticks(range(len(order)), [f"{labels[i]}\n({n:,}{unit})" for i, n in zip(order, counts)], fontsize=9)
    ax.set_yticks(range(3), [v[0] for v in FINAL.values()])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(order)), minor=True)
    ax.set_yticks(np.arange(-0.5, 3), minor=True)
    ax.grid(which="minor", color="#ffffff", lw=2.5)
    ax.tick_params(which="minor", length=0)
    cbar = fig.colorbar(image, ax=ax, pad=0.015, aspect=14)
    cbar.set_label("检出率 %" if zh else "Recall %", color=SUBINK)
    cbar.outline.set_visible(False)
    title = "未见来源上 13 类攻击各自的检出率（%，误报预算 0.5%，橙框为该类最优）" if zh else "Unseen-source recall across all 13 attack classes (%, 0.5% FPR budget; amber outline = best)"
    ax.set_title(title, loc="left", fontsize=12.4, pad=12)
    save(fig, "overview/08-classes", lang, title)


def attention(d: Reports, lang: str) -> None:
    zh = lang == "zh"
    t = d.transformer
    diff, cpu = t["more_layers_or_heads"], t["cpu_ms"]
    alarm = lambda n: d.runs["transformer", n]["mean"][HIGH]["long_benign_alarm"]
    ratio = lambda n: cpu[n][3]
    fig, ax = plt.subplots(figsize=(10.8, 5.5))

    def mark(x, r, text, shape, color, text_color, at, ha, va="bottom"):
        sure = r["ci95"][0] > 0
        ax.plot([x, x], r["ci95"], color=color, lw=2.4, alpha=0.95 if sure else 0.45, solid_capstyle="round", zorder=3)
        ax.plot(x, r["delta"], shape, ms=8.5, mfc=color if sure else "#ffffff", mec=color, mew=1.8, zorder=4)
        ax.annotate(text, (x, r["ci95"][va == "bottom"]), (at, 7 if va == "bottom" else -7), textcoords="offset points", ha=ha, va=va, fontsize=9.4, color=text_color)

    ax.axvspan(1.5, 2.82, color=RED_SOFT, zorder=0)
    ax.axvline(1.5, color=RED, ls="--", lw=1.2, alpha=0.75, zorder=1)
    ax.text(2.78, -1.12, "超出 CPU 上限（起点的 1.5×）" if zh else "Over CPU budget (1.5× baseline)", color=RED, ha="right", va="bottom", fontsize=9.4, fontweight="bold")
    style_axes(ax, grid_axis="both", zero_y=True)
    ax.plot(ratio("k2_splicehard"), 0, "*", ms=18, color=BLUE, mec="#ffffff", mew=1.0, zorder=5)
    k2_txt = (
        f"k2：1 层注意力、4 头\n长字段误报 {alarm('k2_splicehard'):.3f}%"
        if zh
        else f"k2: 1 attn layer, 4 heads\nLong-field FPR {alarm('k2_splicehard'):.3f}%"
    )
    ax.annotate(k2_txt, (ratio("k2_splicehard"), 0), (10, 14), textcoords="offset points", ha="right", va="bottom", color=BLUE, fontweight="bold", fontsize=9.6)
    items = (
        [
            ("n3_h8", "1 层、8 头", 0, "center", "top"),
            ("n1_l3", "2 层、4 头", 0, "center", "bottom"),
            ("n2_l4", "3 层、4 头", 0, "center", "bottom"),
            ("n4_l4h8", "3 层、8 头", 10, "right", "bottom"),
        ]
        if zh
        else [
            ("n3_h8", "1 layer, 8 heads", 0, "center", "top"),
            ("n1_l3", "2 layers, 4 heads", 0, "center", "bottom"),
            ("n2_l4", "3 layers, 4 heads", 0, "center", "bottom"),
            ("n4_l4h8", "3 layers, 8 heads", 10, "right", "bottom"),
        ]
    )
    for name, label, at, ha, va in items:
        r = diff[f"{name} minus k2_splicehard"]
        fpr_s = f"长字段误报 {alarm(name):.3f}%" if zh else f"long FPR {alarm(name):.3f}%"
        mark(ratio(name), r, f"{label}\n{signed(r['delta'])} · {fpr_s}", "o", SUBINK, RED if alarm(name) > 0.1 else INK, at, ha, va)
    r = diff["two champions averaged minus k2_splicehard"]
    ens_txt = f"不改结构：两个 k2 平均\n{signed(r['delta'])}" if zh else f"Same arch: average 2 k2 seeds\n{signed(r['delta'])}"
    mark(2 * ratio("k2_splicehard"), r, ens_txt, "s", PURPLE, PURPLE, -10, "left")
    ax.set_xlim(0.78, 2.82)
    ax.set_ylim(-1.22, 1.55)
    ax.set_xlabel("CPU P95 相对起点的倍数" if zh else "CPU P95 relative to baseline (×)")
    ax.set_ylabel("封顶分相对 k2 的变化（95% 区间）" if zh else "Capped score vs k2 (95% CI)")
    title = "加注意力层与头大幅增加 CPU，收益和“两个 k2 平均”相近" if zh else "More layers or heads cost far more CPU for ~the same gain as averaging two k2 seeds"
    ax.set_title(title, loc="left", fontsize=11.4, pad=12)
    cap = "空心：区间含 0；红字：长字段误报超过 0.1% 上限；两个 k2 的 CPU 按 2× 计。" if zh else "Hollow: 95% CI crosses 0. Red text: long-field FPR exceeds 0.1% limit. Two k2 seeds counted as 2× CPU."
    fig.text(0.065, -0.03, cap, ha="left", color=GREY, fontsize=9.2)
    save(fig, "transformer-path/06-more-attention", lang, title)


def distill(d: Reports, lang: str) -> None:
    zh = lang == "zh"
    rows = (
        [
            ("a1_labelled", "a1：只在有标签数据上学老师"),
            ("b1_mixed", "b1：a1 + 拼接无标签内容"),
            ("b2_split", "b2：拼接内容只听老师"),
            ("b0_rule", "b0：同样拼接内容，不用老师"),
            ("b3_padded", "b3：b2 + 抗填充老师"),
            ("b4_patient", "b4：b3，训练量加倍"),
        ]
        if zh
        else [
            ("a1_labelled", "a1: teach on labeled data only"),
            ("b1_mixed", "b1: a1 + spliced unlabeled text"),
            ("b2_split", "b2: spliced text follows teacher only"),
            ("b0_rule", "b0: same spliced text, rule labels"),
            ("b3_padded", "b3: b2 + padding-aware teacher"),
            ("b4_patient", "b4: b3 with 2× budget & epochs"),
        ]
    )
    fig, (left, middle, right) = plt.subplots(1, 3, figsize=(14.0, 4.7), sharey=True, gridspec_kw=dict(width_ratios=(1.65, 1.05, 1.0), wspace=0.20))
    base = d.runs["student", "t2_pad3"]
    for y, (name, _) in enumerate(rows):
        r = d.runs["distill", name]
        color = RED if name == "b0_rule" else PURPLE
        interval(left, r["difference"]["same_seeds"], y, r["difference"]["ci95"], color, seeds=1, size=8.8)
        below = name == "b0_rule"
        left.text(r["difference"]["same_seeds"], y + (0.24 if below else -0.22), signed(r["difference"]["same_seeds"]), ha="center", va="top" if below else "bottom", color=color, fontsize=9.4, fontweight="bold")
        alarm = r["mean"][HIGH]["long_benign_alarm"]
        b_r = right.barh(y, alarm, 0.54, color=RED if alarm > 0.1 else OLD)
        mark_bars(b_r, "h")
        right.text(max(alarm, 0.1) + 0.008, y, f"{alarm:.3f}%", va="center", fontsize=9.2, color=RED if alarm > 0.1 else SUBINK, fontweight="bold" if alarm > 0.1 else "normal")
        if "hidden_in_padding" in r:
            v = r["hidden_in_padding"][HIGH]["worst"]
            good = v >= d.worst("student", "t2_pad3")
            b_m = middle.barh(y, v, 0.54, color=GREEN if good else OLD)
            mark_bars(b_m, "h")
            middle.text(v + 2.5 if good else v - 2.5, y, f"{v:.1f}%", va="center", ha="left" if good else "right", color=GREEN if good else "#ffffff", fontsize=9.2, fontweight="bold")
        else:
            middle.text(4, y, "未测" if zh else "n/a", va="center", color=GREY, fontsize=9)
    a, b = (d.runs["distill", n]["difference"]["same_seeds"] for n in ("b0_rule", "b2_split"))
    left.annotate("", (b, 2.45), (a, 2.45), arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=2))
    delta_txt = f"同内容加老师 {signed(b - a)}" if zh else f"Teacher adds {signed(b - a)} on same text"
    left.text((a + b) / 2, 2.55, delta_txt, color=GREEN, ha="center", va="top", fontsize=9.2, fontweight="bold")
    style_axes(left, grid_axis="x", zero_x=True)
    left.set_yticks(range(len(rows)), [r[1] for r in rows])
    left.set_ylim(5.65, -0.75)
    left.set_title("封顶分相对不蒸馏的变化" if zh else "Capped score vs no distillation", loc="left", fontsize=10.8)
    left.set_xlabel("95% 置信区间（空心表示不确定）" if zh else "95% CI (hollow = crosses 0)")

    middle.axvline(d.worst("student", "t2_pad3"), color=SUBINK, lw=1.3, ls="--")
    middle.set_title(f"最差填充检出（虚线 {d.worst('student', 't2_pad3'):.1f}%）" if zh else f"Worst padding recall (dashed {d.worst('student', 't2_pad3'):.1f}%)", loc="left", fontsize=10.4)
    middle.set_xlim(0, 114)
    right.axvline(0.1, color=RED, lw=1.3, ls="--")
    right.set_title("长字段误报（上限 0.1%）" if zh else "Long-field FPR (limit 0.1%)", loc="left", fontsize=10.4)
    right.set_xlim(0, 0.38)
    for ax in (middle, right):
        ax.set_xticks([])
        style_axes(ax, grid_axis=None, bottom_spine=False)
    title = "老师本身有效，但拼接无标签内容有害，两者相抵后持平" if zh else "Teacher labels help, synthetic spliced text hurts — netting to no gain over plain training"
    cap = (
        f"基线为不蒸馏 Student t2_pad3（封顶分 {base['mean']['caps']['10']:.2f}，3 种子均值）；6 个蒸馏做法各 1 个种子，误报预算 0.5%。"
        if zh
        else f"Baseline: plain Student t2_pad3 (capped {base['mean']['caps']['10']:.2f}, 3-seed mean). Each distillation trial uses 1 seed at 0.5% FPR budget."
    )
    fig.suptitle(title, x=0.06, ha="left", fontsize=13.0, fontweight="bold", y=1.03)
    fig.text(0.06, -0.05, cap, ha="left", color=GREY, fontsize=9.2)
    save(fig, "teacher-path/01-distillation", lang, title)


def teacher(d: Reports, lang: str) -> None:
    zh = lang == "zh"
    macro, t = d.every["teachers"]["select_macro_every_request"], d.final["teacher"]
    rows = (
        [
            ("deberta-v3-xsmall, one field of each benign request", "旧 xsmall", OLD, OLD_SOFT),
            ("t2_pad3", "Student", GREEN, GREEN_SOFT),
            ("deberta-v3-xsmall", "新 xsmall\n同大小，换喂法", PURPLE_LIGHT, PURPLE_SOFT),
            ("deberta-v3-base", "base\n2.6× 参数", PURPLE, PURPLE_SOFT),
        ]
        if zh
        else [
            ("deberta-v3-xsmall, one field of each benign request", "Old xsmall", OLD, OLD_SOFT),
            ("t2_pad3", "Student", GREEN, GREEN_SOFT),
            ("deberta-v3-xsmall", "New xsmall\nsame size, new feed", PURPLE_LIGHT, PURPLE_SOFT),
            ("deberta-v3-base", "base\n2.6× params", PURPLE, PURPLE_SOFT),
        ]
    )
    fig, (left, right) = plt.subplots(1, 2, figsize=(13.4, 4.8), gridspec_kw=dict(width_ratios=(1.25, 1), wspace=0.44))
    for i, (key, _, color, soft) in enumerate(rows):
        for x, b, is_low in ((i - 0.19, LOW, True), (i + 0.19, HIGH, False)):
            v = 100 - macro[key][b]
            bars = left.bar(x, v, 0.34, color=color if is_low else soft, edgecolor=color, lw=1.3)
            mark_bars(bars, "v")
            left.text(x, v + 0.35, f"{v:.1f}%", ha="center", color=GREY if color == OLD else color, fontsize=9.2, fontweight="bold" if is_low else "normal")
    left.set_xticks(range(len(rows)), [r[1] for r in rows])
    left.set_ylim(0, 20.0)
    left.set_ylabel("漏检率（13 类平均，%）" if zh else "Miss rate (13-class macro, %)")
    left.set_title("换喂法让漏检降至不足两成；加大模型收益很小" if zh else "New feeding cuts misses by >80%; scaling to base adds little", loc="left", fontsize=11.0)
    left.legend(
        handles=[
            pill_patch(SUBINK, label="误报预算 0.1%" if zh else "0.1% FPR budget"),
            pill_patch(OLD_SOFT, SUBINK, label="误报预算 0.5%" if zh else "0.5% FPR budget"),
        ],
        loc="upper right",
        frameon=False,
    )
    style_axes(left, grid_axis="y")

    pairs = (
        [("base-xsmall", "base 减 xsmall"), ("k2+base-k2+xsmall", "k2+base 减 k2+xsmall"), ("xsmall-k2_seed1", "xsmall 减 k2（种子 1）"), ("k2+xsmall-xsmall", "k2+xsmall 减 xsmall")]
        if zh
        else [("base-xsmall", "base − xsmall"), ("k2+base-k2+xsmall", "k2+base − k2+xsmall"), ("xsmall-k2_seed1", "xsmall − k2 (seed 1)"), ("k2+xsmall-xsmall", "k2+xsmall − xsmall")]
    )
    for y, (key, _) in enumerate(pairs):
        r = t["differences"][key]
        interval(right, r["delta"], y, r["interval95"], PURPLE, seeds=1, size=8.8)
        right.text(r["delta"], y - 0.18, signed(r["delta"]), ha="center", va="bottom", color=PURPLE, fontweight="bold", fontsize=9.5)
    style_axes(right, grid_axis="x", zero_x=True)
    right.set_yticks(range(4), [p[1] for p in pairs])
    right.set_ylim(3.6, -0.6)
    right.set_xlim(-1.5, 3.6)
    right.set_xlabel("四项平均分差值（95% 区间，空心为不确定）" if zh else "4-metric mean delta (95% CI; hollow = crosses 0)")
    right.set_title("仅在与 k2 合用时，优势跨过 0" if zh else "Only ensembling with k2 clears zero", loc="left", fontsize=11.0)
    cap = (
        "左：选拔集不封顶（旧 xsmall 为 2 种子合用，Student 为 3 种子均值，新 xsmall 与 base 各 1 种子）。右：选拔集 + 第 1 组未见来源，各 1 种子。"
        if zh
        else "Left: selection half, uncapped (old xsmall = 2-seed ensemble, Student = 3-seed mean, new xsmall & base = 1 seed). Right: selection + group 1 unseen, 1 seed."
    )
    title = "DeBERTa 老师对比：数据喂法带来飞跃，base 未证明优于 xsmall" if zh else "DeBERTa teachers: data feeding drives the leap; base does not clearly beat xsmall"
    fig.suptitle(title, x=0.06, ha="left", fontsize=13.0, fontweight="bold", y=1.02)
    fig.text(0.06, -0.06, cap, ha="left", color=GREY, fontsize=9.1)
    save(fig, "teacher-path/02-teacher", lang, title)


def dataset(d: Reports, lang: str) -> None:
    zh = lang == "zh"
    versions = read("data_versions")["versions"]
    alarms = {v: json.loads((ROOT / "reports/waf_attack_evaluation_v6.json").read_text())["models"][v]["budgets"]["0.5%"]["format_alarm_pct"] for v in ("v5", "v6")}
    percent = lambda v, k: 100 * versions[v]["formats_benign_attack"][k][1] / sum(versions[v]["formats_benign_attack"][k])
    held = (
        [("非 UTF-8 旧编码文字", "not UTF-8"), ("旧站点 %uXXXX 转义", "%uXXXX"), ("PHP 序列化数据", "PHP serialized"), ("含 DOCTYPE 文档", "DOCTYPE")]
        if zh
        else [("Legacy non-UTF-8 text", "not UTF-8"), ("Legacy %uXXXX escapes", "%uXXXX"), ("PHP serialized data", "PHP serialized"), ("DOCTYPE documents", "DOCTYPE")]
    )
    hits = (
        [("俄文 windows-1251", "text_cp1251"), ("俄文 KOI8-R", "text_koi8_r"), ("PHP 序列化数据", "php_serialized"), ("中文 GBK", "text_gbk"), ("旧站点 %uXXXX", "text_js_escape")]
        if zh
        else [("Russian windows-1251", "text_cp1251"), ("Russian KOI8-R", "text_koi8_r"), ("PHP serialized", "php_serialized"), ("Chinese GBK", "text_gbk"), ("Legacy %uXXXX", "text_js_escape")]
    )
    rare = (
        [("反序列化", "deser"), ("命令注入", "shell"), ("模板注入", "template"), ("Log4j/Lookup", "lookup"), ("NoSQL", "nosql"), ("代码注入", "code"), ("SSRF", "ssrf"), ("LDAP", "ldap"), ("XPath", "xpath")]
        if zh
        else [("Deserialization", "deser"), ("Shell", "shell"), ("Template", "template"), ("Lookup/Log4j", "lookup"), ("NoSQL", "nosql"), ("Code", "code"), ("SSRF", "ssrf"), ("LDAP", "ldap"), ("XPath", "xpath")]
    )
    panels = [
        ("训练集中该格式的攻击占比" if zh else "Attack share of format in train", [(n, percent("v3.1", k), percent("v3.2", k)) for n, k in held], "{:.0f}%", 122, ("v3.1", "v3.2")),
        ("对应正常格式的误报率" if zh else "Benign FPR on those formats", [(n, alarms["v5"][k], alarms["v6"][k]) for n, k in hits], "{:.1f}%", 44, ("v5 (v3.1)" if not zh else "v5（v3.1）", "v6 (v3.2)" if not zh else "v6（v3.2）")),
        ("稀有类别的不同写法数量" if zh else "Distinct shapes in rare classes", [(n, versions["v3.0"]["attack_shapes"][k], versions["v3.4"]["attack_shapes"][k]) for n, k in rare], "{:,.0f}", 4400, ("v3.0", "v3.4")),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 5.0), gridspec_kw=dict(wspace=0.64))
    for ax, (sub, rows, fmt, top, names) in zip(axes, panels):
        for y, (label, before, after) in enumerate(rows):
            for v, dy, color in ((before, -0.19, OLD), (after, 0.19, BLUE)):
                b = ax.barh(y + dy, v, 0.34, color=color)
                mark_bars(b, "h")
                ax.text(v + 0.018 * top, y + dy, fmt.format(v), va="center", fontsize=8.8, color=GREY if color == OLD else BLUE, fontweight="bold" if color == BLUE else "normal")
        ax.set_yticks(range(len(rows)), [r[0] for r in rows])
        ax.set_ylim(len(rows) - 0.45, -0.6)
        ax.set_xlim(0, top)
        ax.set_xticks([])
        style_axes(ax, grid_axis=None, bottom_spine=False)
        ax.set_title(sub, loc="left", fontsize=11.0)
        ax.legend(handles=[pill_patch(c, label=n) for c, n in zip((OLD, BLUE), names)], loc="upper center", bbox_to_anchor=(0.45, -0.02), ncol=2, frameon=False)
    title = "训练集缺了什么，模型就会把什么当成攻击或根本认不出来" if zh else "What training lacks directly causes false alarms and blind spots"
    cap = (
        "中图：v5 与 v6 模型结构与配方完全一致，仅换数据集；误报预算 0.5%，3 种子均值。单条攻击可同时属于多个类别。"
        if zh
        else "Center: v5 and v6 share the exact same model and recipe, differing only in training data (0.5% FPR budget, 3-seed mean). One attack can span multiple classes."
    )
    fig.suptitle(title, x=0.06, ha="left", fontsize=13.2, fontweight="bold", y=1.02)
    fig.text(0.06, -0.06, cap, ha="left", color=GREY, fontsize=9.2)
    save(fig, "data-path/01-what-train-held", lang, title)


def main():
    langs = [a for a in sys.argv[1:] if a in ("en", "zh")] or ["en", "zh"]
    reports = Reports()
    for lang in langs:
        configure(lang)
        for draw in (climb, steps, aligned, shell, padding, confirm, goals, classes, attention, distill, teacher, dataset):
            draw(reports, lang)


if __name__ == "__main__":
    main()
