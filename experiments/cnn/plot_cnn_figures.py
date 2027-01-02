"""Modern SVG charts for `docs/05-cnn-path.md` (English & Chinese).

    uv run --no-sync --with matplotlib python experiments/cnn/plot_cnn_figures.py

Reads committed reports (`reports/waf_attack_cnn_figures_v1.json` and
`reports/waf_attack_cnn_path_v1.json`) and writes English SVGs to
`docs/assets/cnn-path/` and Chinese SVGs to `docs/assets/zh/cnn-path/`.
Pass `--recompute` to rebuild the figures JSON from `OUT/runs`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "data"))
import paths  # noqa: F401

from svg_style import (
    BLUE,
    BLUE_MID,
    BLUE_SOFT,
    CLASS_LABELS,
    GREEN,
    GREY,
    INK,
    OLD,
    OLD_SOFT,
    RED,
    RED_SOFT,
    SPINE,
    SUBINK,
    WARM,
    configure,
    label_bars,
    mark_bars,
    pill_patch,
    save_svg,
    style_axes,
)

NEW, PALE = BLUE, BLUE_MID
ASSETS_EN = ROOT / "docs/assets/cnn-path"
ASSETS_ZH = ROOT / "docs/assets/zh/cnn-path"
REPORT = ROOT / "reports/waf_attack_cnn_path_v1.json"
NUMBERS = ROOT / "reports/waf_attack_cnn_figures_v1.json"
CHAMPION = json.loads(NUMBERS.read_text())["champion"]
STUDENT = "a3_freq"
EDGES = [0, 32, 64, 128, 256, 512, 1 << 40]
BINS = ["≤32", "33–64", "65–128", "129–256", "257–512", ">512"]

GROUPS_ZH = [
    ("起点和擂主", ["n0_start", "n1_feed", "j2_shape_slide"]),
    ("直接读字节", ["c1_native", "c3_native_dense", "c2_native_fold", "c5_byte_long", "c4_pretrained", "h2_bytes", "k2_bytes"]),
    ("每个位置各自判断", ["g1_local", "g3_local_whole", "g2_local_bag", "h6_whole"]),
    ("格子、位置、折叠", ["i4_noplace", "i5_slideplace", "h1_slide", "h5_shape", "q1_nolocal", "q2_shape_slideplace", "q3_shape_noplace"]),
    ("训练数据", ["h4_source", "i3_holes", "h3_splice", "i1_splice_even", "i2_slide_splice", "j1_all", "j3_all_holes"]),
    ("解码内容和容量", ["j4_views", "l3_limit1024", "l1_w80", "l2_w80_diff", "m3_w64l4", "m4_case", "l4_w80_splice", "l5_w80_holes", "l6_w80_class", "m1_spot_splice", "m2_spot"]),
    ("训练方法", ["i6_epochs", "i7_drop", "k1_pretrained", "n1_ema", "n2_lr", "n3_epochs", "n4_aux"]),
    ("语法标签", ["o1_syntax", "o2_syntax1", "p1_syntax", "p2_syntax_lr", "p3_syntax2", "p4_j2_syntax", "r1_holes", "r2_w80", "r3_splice", "r4_epochs"]),
]

GROUPS_EN = [
    ("Baseline & champions", ["n0_start", "n1_feed", "j2_shape_slide"]),
    ("Raw byte inputs", ["c1_native", "c3_native_dense", "c2_native_fold", "c5_byte_long", "c4_pretrained", "h2_bytes", "k2_bytes"]),
    ("Per-position local heads", ["g1_local", "g3_local_whole", "g2_local_bag", "h6_whole"]),
    ("Grid, position & folding", ["i4_noplace", "i5_slideplace", "h1_slide", "h5_shape", "q1_nolocal", "q2_shape_slideplace", "q3_shape_noplace"]),
    ("Training data", ["h4_source", "i3_holes", "h3_splice", "i1_splice_even", "i2_slide_splice", "j1_all", "j3_all_holes"]),
    ("Decoded views & capacity", ["j4_views", "l3_limit1024", "l1_w80", "l2_w80_diff", "m3_w64l4", "m4_case", "l4_w80_splice", "l5_w80_holes", "l6_w80_class", "m1_spot_splice", "m2_spot"]),
    ("Optimization", ["i6_epochs", "i7_drop", "k1_pretrained", "n1_ema", "n2_lr", "n3_epochs", "n4_aux"]),
    ("Syntax auxiliary labels", ["o1_syntax", "o2_syntax1", "p1_syntax", "p2_syntax_lr", "p3_syntax2", "p4_j2_syntax", "r1_holes", "r2_w80", "r3_splice", "r4_epochs"]),
]


def numbers():
    from cnn_model import OUT
    from paths import OUT as SHARED
    from student_model import BUDGETS, Referee

    referee = Referee()
    h = referee.h
    names = json.loads((SHARED / "data.json").read_text())["classes"]

    def load(folder):
        out = {}
        for path in sorted(folder.glob("seed?.npz")):
            with np.load(path) as f:
                out[path.stem[-1]] = {k: f[k] for k in ("val", "val_long", "val_fold", "hold")}
        return out

    runs = {STUDENT: load(SHARED / "runs" / STUDENT)}
    for folder in sorted((OUT / "runs").iterdir()):
        if folder.name != "w1_request" and list(folder.glob("seed1.npz")):
            runs[folder.name] = load(folder)
    doc = dict(
        model_family="waf_attack",
        artifact="cnn_figures",
        version=1,
        dataset_snapshot_id="20261231_v3.4",
        classes=names,
        champion=CHAMPION,
        note="Computed from the stored scores of the selection half and the source holdout. Rates are percentages.",
    )
    doc["runs"] = {}
    for name, seeds in runs.items():
        doc["runs"][name] = {}
        for s, x in seeds.items():
            plain, capped = referee.figures(x, None), referee.figures(x, 10)
            doc["runs"][name][s] = dict(
                score=plain["score"],
                capped=capped["score"],
                **{str(b): {k: plain[str(b)][k] for k in ("select_macro", "holdout_macro", "long_miss", "hold_long_miss", "long_benign_alarm", "alarm")} for b in BUDGETS},
            )

    avg = lambda rows: np.mean(rows, 0).round(2).tolist()
    bins = [(h["target"] > lo) & (h["target"] <= hi) for lo, hi in zip(EDGES, EDGES[1:])]
    shown = [n for n in (STUDENT, "n1_feed", CHAMPION) if n in runs]
    doc["length"] = dict(bins=BINS, count=[int(b.sum()) for b in bins])
    doc["class"], doc["source"], hits = {}, {}, {}
    for n in shown:
        hits[n] = [referee.hits(x, 0.005, None)[:2] for x in runs[n].values()]
        doc["length"][n] = avg([[100 * (~hold[b]).mean() for b in bins] for _, hold in hits[n]])
        doc["class"][n] = dict(
            selection=avg([100 * referee.weight[0].T @ seen for seen, _ in hits[n]]),
            holdout=avg([100 * referee.weight[1].T @ hold for _, hold in hits[n]]),
        )
        doc["source"][n] = {str(s): round(100 * float(np.mean([hold[h["source"] == s].mean() for _, hold in hits[n]])), 1) for s in np.unique(h["source"])}
    doc["source_count"] = {str(s): int((h["source"] == s).sum()) for s in np.unique(h["source"])}
    a, b = (np.mean([hold for _, hold in hits[n]], 0) for n in (STUDENT, CHAMPION))
    weight = referee.weight[1].mean(1)
    doc["lost"] = {k: round(float(100 * (weight * v).sum()), 2) for k, v in (("student", 1 - a), (CHAMPION, 1 - b), ("both", (1 - a) * (1 - b)))}

    rates = np.geomspace(2e-4, 5e-2, 40)
    doc["curve"] = dict(alarm=(100 * rates).round(4).tolist())
    for n in (STUDENT, CHAMPION):
        rows = np.array([[[100 * (w.T @ x).mean() for w, x in zip(referee.weight, referee.hits(run, r, None))] for r in rates] for run in runs[n].values()])
        doc["curve"][n] = {
            k: dict(mean=rows[:, :, i].mean(0).round(2).tolist(), low=rows[:, :, i].min(0).round(2).tolist(), high=rows[:, :, i].max(0).round(2).tolist())
            for i, k in enumerate(("selection", "holdout"))
        }
    return doc


def save(fig, name: str, lang: str, title: str, folder_en: Path = ASSETS_EN, folder_zh: Path = ASSETS_ZH) -> None:
    folder = folder_en if lang == "en" else folder_zh
    p = save_svg(fig, folder / f"{name}.svg", lang=lang, title=title)
    print(p.relative_to(ROOT), flush=True)


def mean(d, name, *keys, seeds=None):
    rows = [v for s, v in d["runs"][name].items() if seeds is None or s in seeds]
    for k in keys:
        rows = [r[k] for r in rows]
    return float(np.mean(rows))


def dots(ax, d, names, at, key):
    for x, n in zip(at, names):
        each = [r[key] for r in d["runs"][n].values()]
        ax.scatter([x] * len(each), each, s=24, color=INK, edgecolor="#ffffff", lw=0.9, zorder=5)


def ladder(d, _, lang: str) -> None:
    zh = lang == "zh"
    steps = (
        [
            ("n0_start", "n0 起点\n每条正常请求\n抽 1 个字段"),
            ("n1_feed", "n1 = n0 +\nStudent 的\n正常样本喂法"),
            ("g2_local_bag", "g2 = n1 +\n每个位置\n各自判断"),
            ("j2_shape_slide", "j2 = g2 + 折叠\n+ 格子随机对齐\n+ 去掉位置"),
        ]
        if zh
        else [
            ("n0_start", "n0 Baseline\n1 field per\nbenign request"),
            ("n1_feed", "n1 = n0 +\nStudent benign\nfeeding"),
            ("g2_local_bag", "g2 = n1 +\nper-position\nlocal heads"),
            ("j2_shape_slide", "j2 = g2 + fold\n+ shifted grid\n− pos. embed"),
        ]
    )
    fig, ax = plt.subplots(figsize=(9.8, 4.6))
    ax.set_ylim(0, 110)
    at = np.arange(len(steps))
    b1 = ax.bar(at - 0.19, [mean(d, n, "score") for n, _ in steps], 0.35, color=BLUE)
    b2 = ax.bar(at + 0.19, [mean(d, n, "capped") for n, _ in steps], 0.35, color=OLD_SOFT, edgecolor=SUBINK, lw=1.1)
    mark_bars(b1, "v")
    mark_bars(b2, "v")
    for side, key, color, fw in ((-0.19, "score", INK, "bold"), (0.19, "capped", GREY, "normal")):
        dots(ax, d, [n for n, _ in steps], at + side, key)
        for x, (n, _) in zip(at + side, steps):
            top = max(r[key] for r in d["runs"][n].values())
            ax.text(x, top + 1.8, f"{mean(d, n, key):.1f}", ha="center", va="bottom", fontsize=8.8, color=color, fontweight=fw)
    y_stu = mean(d, STUDENT, "score")
    ax.plot([-0.5, len(steps) - 0.45], [y_stu] * 2, color=GREEN, ls="--", lw=1.3, zorder=2)
    ax.text(len(steps) - 0.4, y_stu, "Student a3\n综合分" if zh else "Student a3\noverall", color=GREEN, va="center", fontsize=9.2, fontweight="bold")
    ax.set_xlim(-0.6, len(steps) + 0.35)
    ax.set_xticks(at, [t for _, t in steps])
    ax.set_ylabel("分数" if zh else "Score")
    title = "CNN 一步步怎么涨上来的（3 个种子平均，黑点为单种子）" if zh else "CNN progression step by step (3-seed mean; dots show seeds)"
    ax.set_title(title, loc="left", pad=12)
    handles = [
        pill_patch(BLUE, label="综合分" if zh else "Overall score"),
        pill_patch(OLD_SOFT, SUBINK, label="封顶 10（换擂主看它）" if zh else "Capped at 10 (selection metric)"),
    ]
    ax.legend(handles=handles, loc="upper left", ncols=2, frameon=False)
    style_axes(ax, grid_axis="y")
    save(fig, "01-ladder", lang, title)


def grid(d, _, lang: str) -> None:
    zh = lang == "zh"
    rows = (
        [
            ("g2_local_bag", "g2\n都不加"),
            ("i4_noplace", "i4\n去位置"),
            ("i5_slideplace", "i5\n错开"),
            ("h5_shape", "h5\n折叠"),
            ("h1_slide", "h1\n错开+去位置"),
            ("q2_shape_slideplace", "q2\n折叠+错开"),
            ("q3_shape_noplace", "q3\n折叠+去位置"),
            ("j2_shape_slide", "j2\n三个一起"),
        ]
        if zh
        else [
            ("g2_local_bag", "g2\nnone"),
            ("i4_noplace", "i4\nno pos"),
            ("i5_slideplace", "i5\nshift"),
            ("h5_shape", "h5\nfold"),
            ("h1_slide", "h1\nshift+nopos"),
            ("q2_shape_slideplace", "q2\nfold+shift"),
            ("q3_shape_noplace", "q3\nfold+nopos"),
            ("j2_shape_slide", "j2\nall three"),
        ]
    )
    names = [n for n, _ in rows]
    value = [mean(d, n, "capped") for n in names]
    fig, ax = plt.subplots(figsize=(10.2, 4.4))
    ax.set_ylim(91, 95.2)
    bars = ax.bar(range(len(rows)), value, 0.58, color=[OLD] + [BLUE_MID] * (len(rows) - 2) + [BLUE])
    mark_bars(bars, "v")
    dots(ax, d, names, range(len(rows)), "capped")
    for x, n in enumerate(names):
        top = max(r["capped"] for r in d["runs"][n].values())
        ax.text(x, top + 0.12, f"{value[x]:.2f}", ha="center", fontweight="bold", fontsize=9.2, color=BLUE if n == CHAMPION else INK)
    ax.axhline(value[0], color=SUBINK, ls="--", lw=1.1, zorder=1)
    ax.set_xticks(range(len(rows)), [t for _, t in rows])
    ax.set_ylabel("封顶分（纵轴从 91 起）" if zh else "Capped score (y starts at 91)")
    title = "折叠、格子错开、去位置三项交互：3 种子平均（黑点为单种子）" if zh else "2×2×2 ablation of shape folding, shifted grid, and removing position embeddings"
    ax.set_title(title, loc="left", pad=12)
    style_axes(ax, grid_axis="y")
    save(fig, "02-grid", lang, title)


def tradeoff(d, _, lang: str) -> None:
    zh = lang == "zh"
    fig, ax = plt.subplots(figsize=(9.2, 5.1))
    ax.axvspan(0.03, 0.19, color=RED_SOFT, lw=0, zorder=0)
    ax.axvline(0.03, color=RED, ls="--", lw=1.2, alpha=0.75, zorder=1)
    ax.text(0.11, 51.6, "长字段误报超出上限（0.03%）" if zh else "Long-field FPR over limit (0.03%)", color=RED, ha="center", fontweight="bold", fontsize=9.5)
    text = dict(
        n1_feed="n1",
        j2_shape_slide="j2",
        j4_views="j4",
        h3_splice="h3",
        i1_splice_even="i1",
        i2_slide_splice="i2",
        j1_all="j1",
        j3_all_holes="j3",
        m1_spot_splice="m1",
        l4_w80_splice="l4",
        l1_w80="l1",
        l5_w80_holes="l5",
        o2_syntax1="o2",
        p1_syntax="p1",
        m2_spot="m2",
        g2_local_bag="g2",
        r3_splice="r3",
        r4_epochs="r4",
    )
    embed = {"h3_splice", "i1_splice_even", "i2_slide_splice", "j1_all", "j3_all_holes", "m1_spot_splice", "l4_w80_splice", "r3_splice"}
    for n, name in text.items():
        if n not in d["runs"]:
            continue
        x, y = mean(d, n, "0.005", "long_benign_alarm"), mean(d, n, "0.005", "hold_long_miss")
        c = BLUE if n == CHAMPION else WARM if n in embed else SUBINK
        ax.scatter(x, y, s=68, color=c, edgecolor="#ffffff", lw=1.0, zorder=3)
        ax.annotate(name, (x, y), xytext=(6, 4), textcoords="offset points", fontsize=9, color=c if n == CHAMPION else INK, fontweight="bold" if n == CHAMPION else "normal")
    x, y = mean(d, STUDENT, "0.005", "long_benign_alarm"), mean(d, STUDENT, "0.005", "hold_long_miss")
    ax.scatter(x, y, s=82, marker="D", color=GREEN, edgecolor="#ffffff", lw=1.0, zorder=4)
    ax.annotate("Student a3", (x, y), xytext=(7, 4), textcoords="offset points", fontsize=9.2, color=GREEN, fontweight="bold")
    dot = lambda c, lbl: Line2D([], [], marker="o", ls="", color=c, ms=7, label=lbl)
    ax.legend(
        handles=[
            dot(BLUE, "擂主 j2" if zh else "Champion j2"),
            dot(WARM, "训练时把攻击嵌进长正常内容" if zh else "Spliced attacks into long benign text"),
            dot(SUBINK, "其他做法" if zh else "Other recipes"),
        ],
        loc="lower left",
        frameon=False,
    )
    ax.set(
        xlim=(-0.005, 0.185),
        ylim=(25, 53.5),
        xlabel="长字段正常请求被误报 %（误报预算 0.5%）" if zh else "Long-field benign FPR % (0.5% budget)",
        ylabel="留出来源长字段漏检 %" if zh else "Unseen long-field miss rate (%)",
    )
    title = "把攻击嵌进长正常内容可降漏检，但长字段误报同步飙升" if zh else "Splicing attacks into long benign fields cuts misses but spikes long-field FPR"
    ax.set_title(title, loc="left", pad=12)
    style_axes(ax, grid_axis="both")
    save(fig, "03-long-tradeoff", lang, title)


def length(d, _, lang: str) -> None:
    zh = lang == "zh"
    fig, ax = plt.subplots(figsize=(9.0, 4.4))
    names = [n for n in (STUDENT, "n1_feed", CHAMPION) if n in d["length"]]
    wide = 0.78 / len(names)
    at = np.arange(6)
    ax.set_ylim(0, 62)
    lbls = (
        {STUDENT: "Student a3", "n1_feed": "CNN n1", CHAMPION: f"CNN 擂主 {CHAMPION.split('_')[0]}"}
        if zh
        else {STUDENT: "Student a3", "n1_feed": "CNN n1", CHAMPION: f"CNN champion {CHAMPION.split('_')[0]}"}
    )
    for k, (n, color) in enumerate(zip(names, (GREEN, BLUE_MID, BLUE))):
        bars = ax.bar(at + (k - (len(names) - 1) / 2) * wide, d["length"][n], wide * 0.9, color=color, label=lbls[n])
        mark_bars(bars, "v")
        label_bars(ax, bars, fmt="{:.0f}", color=INK if n == CHAMPION else SUBINK, fontweight="bold" if n == CHAMPION else "normal")
    unit = " 条" if zh else ""
    ax.set_xticks(at, [f"{b}\n({c}{unit})" for b, c in zip(d["length"]["bins"], d["length"]["count"])])
    ax.set(xlabel="攻击字段长度（字节）" if zh else "Attack field length (bytes)", ylabel="漏检 %" if zh else "Miss rate (%)")
    title = "留出来源（误报 0.5%）：短字段少漏了，超长字段仍漏接近一半" if zh else "Unseen sources (0.5% FPR): shorter fields improve, >512B still misses nearly half"
    ax.set_title(title, loc="left", pad=12)
    ax.legend(frameon=False, loc="upper left")
    style_axes(ax, grid_axis="y")
    save(fig, "04-length", lang, title)


def cpu(d, r, lang: str) -> None:
    zh = lang == "zh"
    ratio = r["cpu_ms"]["ratio_to_start"]
    fig, ax = plt.subplots(figsize=(9.2, 4.9))
    ax.axvspan(1.5, 2.8, color=RED_SOFT, lw=0, zorder=0)
    ax.axvline(1.5, color=RED, ls="--", lw=1.2, alpha=0.75, zorder=1)
    ax.text(2.15, 95.3, "超出 CPU 上限（1.5×）" if zh else "Over CPU limit (1.5×)", color=RED, ha="center", fontweight="bold", fontsize=9.6)
    for n, (_, p95) in ratio.items():
        if n not in d["runs"]:
            continue
        y = mean(d, n, "capped")
        c = BLUE if n == CHAMPION else GREEN if n == STUDENT else SUBINK
        ax.scatter(p95, y, s=80, color=c, edgecolor="#ffffff", lw=1.2, zorder=4)
        offset = {"l3_limit1024": (-14, -13), "n1_feed": (-10, 8), "p1_syntax": (-4, 8)}.get(n, (7, 4))
        label = "Student a3" if n == STUDENT else n.split("_")[0] + ("" if len(d["runs"][n]) > 1 else "*")
        ax.annotate(label, (p95, y), xytext=offset, textcoords="offset points", fontsize=9.2, color=c if n in (CHAMPION, STUDENT) else INK, fontweight="bold" if n in (CHAMPION, STUDENT) else "normal")
    ax.set(
        xlim=(0.2, 2.8),
        ylim=(77, 96.8),
        xlabel="CPU P95（相对起点 n0 的倍数；* 表示仅种子 1）" if zh else "CPU P95 relative to n0 baseline (×; * = seed 1 only)",
        ylabel="封顶分" if zh else "Capped score",
    )
    title = "CNN 路径的封顶分与 CPU 耗时权衡" if zh else "CNN path: capped score vs single-thread CPU latency"
    ax.set_title(title, loc="left", pad=12)
    style_axes(ax, grid_axis="both")
    save(fig, "05-cpu", lang, title)


def trials(d, _, lang: str) -> None:
    zh = lang == "zh"
    groups_src = GROUPS_ZH if zh else GROUPS_EN
    groups = [(t, [n for n in g if n in d["runs"]]) for t, g in groups_src]
    names = [n for _, g in groups for n in g]
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 13.4), sharey=True, gridspec_kw=dict(wspace=0.08))
    xlabels = ("综合分", "封顶 10（换擂主看它）") if zh else ("Overall score", "Capped at 10 (selection metric)")
    for k, (ax, xl) in enumerate(zip(axes, xlabels)):
        key = ("score", "capped")[k]
        best = [v[key] for v in d["runs"][CHAMPION].values()]
        ax.axvspan(min(best), max(best), color=BLUE_SOFT, alpha=0.85, lw=0, zorder=0)
        ax.axvline(np.mean(best), color=BLUE, lw=1.2, zorder=1)
        ax.axvline(mean(d, STUDENT, key), color=GREEN, lw=1.2, ls="--", zorder=1)
        for y, n in enumerate(names):
            v = [s[key] for s in d["runs"][n].values()]
            color = BLUE if n == CHAMPION else SUBINK
            if len(v) > 1:
                ax.scatter(v, [y] * len(v), s=18, color=color, alpha=0.40, lw=0, zorder=2)
            ax.scatter(np.mean(v), y, s=50, color=color, marker="D" if len(v) > 1 else "o", facecolor=color if len(v) > 1 else "#ffffff", lw=1.5, zorder=3)
        for edge in np.cumsum([len(g) for _, g in groups])[:-1]:
            ax.axhline(edge - 0.5, color=SPINE, lw=0.9)
        ax.set(xlabel=xl, xlim=(38, 96) if k == 0 else (76, 96))
        style_axes(ax, grid_axis="x")
    y = 0
    for grp_title, g in groups:
        axes[0].text(0.015, y - 0.25, grp_title, transform=axes[0].get_yaxis_transform(), fontsize=9.8, fontweight="bold", va="top", color=INK)
        y += len(g)
    axes[0].set_yticks(range(len(names)), names, fontsize=8.8)
    axes[0].set_ylim(len(names) - 0.5, -0.6)
    handles = [
        Line2D([], [], marker="D", ls="", color=SUBINK, ms=6, label="3 种子均值（小点为单种子）" if zh else "3-seed mean (dots = seeds)"),
        Line2D([], [], marker="o", ls="", color=SUBINK, mfc="#ffffff", mew=1.4, ms=6, label="仅种子 1" if zh else "Seed 1 only"),
        Line2D([], [], color=BLUE, lw=2, label=f"擂主 {CHAMPION.split('_')[0]}" if zh else f"Champion {CHAMPION.split('_')[0]}"),
        Line2D([], [], color=GREEN, lw=2, ls="--", label="Student a3"),
    ]
    axes[1].legend(handles=handles, loc="lower left", frameon=True, facecolor="#ffffff", edgecolor=SPINE)
    title = "CNN 路径的全部 56 个主要做法总览" if zh else "All CNN path recipes: overall and capped scores"
    fig.suptitle(title, x=0.06, ha="left", y=0.915, fontsize=13.2, fontweight="bold")
    save(fig, "06-all-trials", lang, title)


def classes(d, _, lang: str) -> None:
    zh = lang == "zh"
    labels = CLASS_LABELS[lang]
    order = np.argsort(d["class"][CHAMPION]["holdout"])
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 5.2), sharey=True, gridspec_kw=dict(wspace=0.10))
    for ax, k, sub in zip(axes, ("selection", "holdout"), ("选拔集", "留出来源") if zh else ("Selection half", "Unseen sources")):
        for y, i in enumerate(order):
            a, b = d["class"][STUDENT][k][i], d["class"][CHAMPION][k][i]
            ax.plot([a, b], [y, y], color=SPINE, lw=3.0, solid_capstyle="round", zorder=1)
            ax.scatter(a, y, color=GREEN, s=56, edgecolor="#ffffff", lw=1.0, zorder=2)
            ax.scatter(b, y, color=BLUE, s=62, edgecolor="#ffffff", lw=1.0, zorder=3)
            (low, c1), (high, c2) = sorted([(a, GREEN), (b, BLUE)])
            ax.text(high + 1.0, y, f"{high:.0f}", va="center", color=c2, fontsize=9.2, fontweight="bold")
            ax.text(low - 1.0, y, f"{low:.0f}", va="center", ha="right", color=c1, fontsize=9.0)
        ax.set(xlim=(62, 105), xlabel="检出率 %（误报预算 0.5%）" if zh else "Recall % (0.5% FPR budget)")
        ax.set_title(sub, loc="left", fontsize=11.0)
        style_axes(ax, grid_axis="x")
    axes[0].set_yticks(range(13), [labels[d["classes"][i]] for i in order])
    dot_handles = [
        Line2D([], [], marker="o", ls="", color=GREEN, ms=7, label="Student a3"),
        Line2D([], [], marker="o", ls="", color=BLUE, ms=7, label=f"CNN 擂主 {CHAMPION.split('_')[0]}" if zh else f"CNN champion {CHAMPION.split('_')[0]}"),
    ]
    axes[0].legend(handles=dot_handles, frameon=False, loc="lower left")
    title = "13 类攻击检出率：CNN j2 对比 Student a3" if zh else "Per-class recall: CNN j2 vs Student a3"
    fig.suptitle(title, x=0.06, ha="left", fontsize=13.0, fontweight="bold", y=1.01)
    save(fig, "07-classes", lang, title)


def curve(d, _, lang: str) -> None:
    zh = lang == "zh"
    c = d["curve"]
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4), sharey=True, gridspec_kw=dict(wspace=0.10))
    subs = ("选拔集", "留出来源（训练时未见来源）") if zh else ("Selection half", "Unseen sources")
    for ax, k, sub in zip(axes, ("selection", "holdout"), subs):
        for n, color, name in ((CHAMPION, BLUE, f"CNN 擂主 {CHAMPION.split('_')[0]}" if zh else f"CNN champion {CHAMPION.split('_')[0]}"), (STUDENT, GREEN, "Student a3")):
            ax.plot(c["alarm"], c[n][k]["mean"], color=color, lw=2.3, label=name)
            ax.fill_between(c["alarm"], c[n][k]["low"], c[n][k]["high"], color=color, alpha=0.14, lw=0)
        for b in (0.1, 0.5):
            ax.axvline(b, color=WARM, ls="--", lw=1.2)
        ax.set_xscale("log")
        ax.set_xticks([0.02, 0.1, 0.5, 1, 5], ["0.02%", "0.1%", "0.5%", "1%", "5%"])
        ax.minorticks_off()
        ax.set(ylim=(60, 102), xlabel="允许的误报率（按整条正常请求）" if zh else "Allowed false-positive rate (per request)")
        ax.set_title(sub, loc="left", fontsize=11.0)
        style_axes(ax, grid_axis="y")
        ax.legend(frameon=False, loc="lower right")
    axes[0].set_ylabel("13 类平均检出率 %" if zh else "13-class macro recall (%)")
    title = "全误报率区间上 CNN j2 与 Student a3 的检出曲线" if zh else "Detection curves across FPR budgets: CNN j2 vs Student a3"
    fig.suptitle(title, x=0.06, ha="left", fontsize=13.0, fontweight="bold", y=1.02)
    save(fig, "08-detection-curve", lang, title)


def exams(_, r, lang: str) -> None:
    zh = lang == "zh"
    rows = (
        [("选拔集", "selection_half"), ("确认集\n（只看一次）", "confirmation_half"), ("选拔集\n更严数据规则", "selection_strict"), ("确认集\n更严数据规则", "confirmation_strict")]
        if zh
        else [("Selection half", "selection_half"), ("Confirmation\n(touched once)", "confirmation_half"), ("Selection\nstrict split", "selection_strict"), ("Confirmation\nstrict split", "confirmation_strict")]
    )
    rows = [(t, k) for t, k in rows if k in r["exams"]]
    fig, ax = plt.subplots(figsize=(8.8, 4.4))
    ax.set_ylim(0, 108)
    at = np.arange(len(rows))
    series = (
        (("n0_start", OLD, "起点 n0"), (STUDENT, GREEN, "Student a3"), (CHAMPION, BLUE, f"CNN 擂主 {CHAMPION.split('_')[0]}"))
        if zh
        else (("n0_start", OLD, "Baseline n0"), (STUDENT, GREEN, "Student a3"), (CHAMPION, BLUE, f"CNN {CHAMPION.split('_')[0]}"))
    )
    for k, (n, color, name) in enumerate(series):
        bars = ax.bar(at + (k - 1) * 0.27, [r["exams"][e][n] for _, e in rows], 0.24, color=color, label=name)
        mark_bars(bars, "v")
        label_bars(ax, bars, color=color if n != "n0_start" else GREY, fontweight="bold" if n == CHAMPION else "normal")
    ax.set_xticks(at, [t for t, _ in rows])
    ax.set_ylabel("综合分（3 个种子平均）" if zh else "Overall score (3-seed mean)")
    title = "四种考法下 CNN j2 对比起点 n0 与 Student a3" if zh else "How CNN j2 holds up across all four exam splits"
    ax.set_title(title, loc="left", pad=12)
    ax.legend(frameon=False, ncols=3, loc="upper right")
    style_axes(ax, grid_axis="y")
    save(fig, "09-exams", lang, title)


def external(_, r, lang: str) -> None:
    zh = lang == "zh"
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.5), sharey=True, gridspec_kw=dict(wspace=0.12))
    for ax, suite, sub in zip(axes, ("blazehttp", "httpparams"), ("BlazeHTTP", "HttpParams")):
        x = r["external"][suite]
        a3, top = x[f"{STUDENT} 0.001"], x[f"{CHAMPION} 0.001"]
        rows = (
            [("只用 a3", a3[0], a3[1], GREEN), ("只用 j2", top[0], top[1], BLUE), ("只用\nCRS+语义引擎", *x["waf"], SUBINK), ("引擎 + a3", a3[2], a3[3], GREEN), ("引擎 + j2", top[2], top[3], BLUE)]
            if zh
            else [("a3\nonly", a3[0], a3[1], GREEN), ("j2\nonly", top[0], top[1], BLUE), ("CRS + Semantic\nonly", *x["waf"], SUBINK), ("WAF +\na3", a3[2], a3[3], GREEN), ("WAF +\nj2", top[2], top[3], BLUE)]
        )
        ax.set_ylim(0, 114)
        bars = ax.bar(range(5), [v for _, v, _, _ in rows], 0.60, color=[c for *_, c in rows])
        mark_bars(bars, "v")
        label_bars(ax, bars, color=INK, fontweight="bold")
        for i, (_, _, alarm, _) in enumerate(rows):
            lbl = f"误报\n{alarm:.2f}%" if zh else f"FPR\n{alarm:.2f}%"
            ax.text(i, 5, lbl, ha="center", color="#ffffff", fontsize=8.5, fontweight="bold")
        ax.set_xticks(range(5), [t for t, *_ in rows], fontsize=8.8)
        ax.set_title(sub, loc="left", fontsize=11.2)
        style_axes(ax, grid_axis="y")
    axes[0].set_ylabel("检出率 %" if zh else "Recall (%)")
    title = "外部套件（误报预算 0.1%）：CNN j2 与 Student a3 单独及合用 WAF" if zh else "External suites (0.1% FPR budget): CNN j2 vs Student a3 standalone and with WAF"
    fig.suptitle(title, x=0.06, ha="left", y=1.02, fontsize=13.0, fontweight="bold")
    save(fig, "10-external", lang, title)


def gain(_, r, lang: str) -> None:
    zh = lang == "zh"
    g = r["gain_on_student_capped_10"]
    rows = (
        [("选拔集", "selection_half"), ("确认集", "confirmation_half"), ("选拔集，更严数据规则", "selection_strict"), ("确认集，更严数据规则", "confirmation_strict")]
        if zh
        else [("Selection half", "selection_half"), ("Confirmation half", "confirmation_half"), ("Selection (strict split)", "selection_strict"), ("Confirmation (strict split)", "confirmation_strict")]
    )
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 3.8), sharey=True, gridspec_kw=dict(wspace=0.10))
    for ax, b, sub in zip(axes, ("0.005", "0.001"), ("误报预算 0.5%", "误报预算 0.1%") if zh else ("0.5% FPR budget", "0.1% FPR budget")):
        for y, (_, k) in enumerate(rows):
            v = g[k]["by_budget"][b]
            low, high = v["ci95"]
            sure = low > 0
            color = BLUE if sure else GREY
            ax.plot([low, high], [y, y], color=color, lw=2.8, solid_capstyle="round", alpha=0.85 if sure else 0.45, zorder=3)
            ax.scatter(v["delta"], y, s=64, color=color, facecolor=color if sure else "#ffffff", lw=1.8, zorder=4)
            ax.annotate(f"{v['delta']:+.1f}".replace("-", "−"), (v["delta"], y), xytext=(0, 9), textcoords="offset points", ha="center", color=color, fontweight="bold", fontsize=9.2)
        ax.set(xlim=(-18, 10), xlabel="封顶分差值：CNN j2 减 Student a3" if zh else "Capped score delta: CNN j2 − Student a3")
        ax.set_title(sub, loc="left", fontsize=11.0)
        style_axes(ax, grid_axis="x", zero_x=True)
    axes[0].set_yticks(range(4), [t for t, _ in rows])
    axes[0].set_ylim(3.55, -0.65)
    handles = [
        Line2D([], [], marker="o", lw=2.4, color=BLUE, ms=7, label="95% 区间全部大于 0" if zh else "95% CI strictly > 0"),
        Line2D([], [], marker="o", lw=2.4, color=GREY, mfc="#ffffff", mew=1.8, ms=7, label="区间含 0（不确定）" if zh else "95% CI crosses 0"),
    ]
    axes[0].legend(handles=handles, frameon=False, loc="lower left")
    title = "各考法与误报预算下 CNN j2 相对 Student a3 的置信区间" if zh else "CNN j2 vs Student a3: 95% confidence intervals across exams and FPR budgets"
    fig.suptitle(title, x=0.06, ha="left", y=1.03, fontsize=12.8, fontweight="bold")
    save(fig, "11-gain", lang, title)


def with_waf(_, r, lang: str) -> None:
    zh = lang == "zh"
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.3), sharey=True, gridspec_kw=dict(wspace=0.14))
    for ax, k, sub in zip(axes, ("selection_half", "confirmation_half"), ("选拔集", "确认集") if zh else ("Selection half", "Confirmation half")):
        w = r["with_waf"][k]
        rows = (
            [("只用\nCRS+语义引擎", w["waf_missed"], SUBINK)]
            + [(t, w[f"{n} 0.005"][0], c) for t, n, c in (("引擎 +\nStudent a3", STUDENT, GREEN), ("引擎 +\nCNN j2", CHAMPION, BLUE))]
            if zh
            else [("CRS + Semantic\nonly", w["waf_missed"], SUBINK)]
            + [(t, w[f"{n} 0.005"][0], c) for t, n, c in (("WAF +\nStudent a3", STUDENT, GREEN), ("WAF +\nCNN j2", CHAMPION, BLUE))]
        )
        bars = ax.bar(range(3), [v for _, v, _ in rows], 0.54, color=[c for *_, c in rows])
        mark_bars(bars, "v")
        label_bars(ax, bars, fmt="{:.0f}", color=INK, fontweight="bold")
        ax.set_xticks(range(3), [t for t, *_ in rows])
        ax.set_ylim(0, 410)
        ax.set_title(f"{sub}（共 {w['attacks']:,} 条攻击）" if zh else f"{sub} ({w['attacks']:,} attacks)", loc="left", fontsize=11.0)
        style_axes(ax, grid_axis="y")
    axes[0].set_ylabel("仍然漏检的攻击数（条）" if zh else "Attacks still missed")
    title = "与现有 CRS + 语义引擎合用时剩余漏检（模型误报预算 0.5%）" if zh else "Remaining missed attacks when paired with CRS + Semantic engine (0.5% model FPR)"
    fig.suptitle(title, x=0.06, ha="left", y=1.02, fontsize=12.8, fontweight="bold")
    save(fig, "12-with-waf", lang, title)


def main():
    if "--recompute" in sys.argv:
        from cnn_model import OUT
        if (OUT / "runs").exists():
            NUMBERS.write_text(json.dumps(numbers(), indent=1, ensure_ascii=False) + "\n")
    langs = [a for a in sys.argv[1:] if a in ("en", "zh")] or ["en", "zh"]
    d = json.loads(NUMBERS.read_text())
    r = json.loads(REPORT.read_text()) if REPORT.exists() else None
    for lang in langs:
        configure(lang)
        for draw in (ladder, grid, tradeoff, length, trials, classes, curve, *((cpu, exams, external, gain, with_waf) if r else ())):
            draw(d, r, lang)


if __name__ == "__main__":
    main()
