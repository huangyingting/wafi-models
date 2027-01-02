"""Modern SVG charts for `docs/04-student-path.md` (English & Chinese).

    uv run --no-sync --with matplotlib python experiments/student/plot_student_figures.py

Reads committed reports (`reports/waf_attack_student_figures_v1.json` and
`reports/waf_attack_student_path_v1.json`) and generates English SVGs under
`docs/assets/student-path/` and Chinese SVGs under `docs/assets/zh/student-path/`.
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
    PANEL_BG,
    RED,
    RED_SOFT,
    SPINE,
    SUBINK,
    WARM,
    WARM_SOFT,
    configure,
    label_bars,
    mark_bars,
    pill_patch,
    save_svg,
    style_axes,
)

NEW, PALE = BLUE, BLUE_MID
ASSETS_EN = ROOT / "docs/assets/student-path"
ASSETS_ZH = ROOT / "docs/assets/zh/student-path"
REPORT = ROOT / "reports/waf_attack_student_path_v1.json"
NUMBERS = ROOT / "reports/waf_attack_student_figures_v1.json"
EDGES = [0, 32, 64, 128, 256, 512, 1 << 40]
BINS = ["≤32", "33–64", "65–128", "129–256", "257–512", ">512"]


def numbers():
    from paths import OUT
    from student_model import BUDGETS, Referee

    referee = Referee()
    e, h = referee.e, referee.h
    names = json.loads((OUT / "data.json").read_text())["classes"]
    runs = {}
    for folder in sorted((OUT / "runs").iterdir()):
        runs[folder.name] = {}
        for path in sorted(folder.glob("seed?.npz")):
            with np.load(path) as f:
                runs[folder.name][int(path.stem[-1])] = {k: f[k] for k in f.files if k not in ("recipe", "data_id")}
    doc = dict(
        model_family="waf_attack",
        artifact="student_figures",
        version=1,
        dataset_snapshot_id="20261231_v3.4",
        classes=names,
        note="Computed from the stored scores of the selection half and the source holdout. Rates are percentages.",
    )
    avg = lambda rows: np.mean(rows, 0).round(3).tolist()

    doc["scores"] = {}
    for name, seeds in runs.items():
        if name == "r1_request":
            continue
        if name.startswith("r"):
            seeds = {s: dict(x, key=runs["a3_again"][s]["val"]) for s, x in seeds.items()}
        if "moved" in next(iter(seeds.values())):
            seeds = {s: dict(x, hold=x["moved"]) for s, x in seeds.items()}
        doc["scores"][name] = {s: [referee.figures(x, None)["score"], referee.figures(x, 10)["score"]] for s, x in seeds.items()}

    main_runs = {n: [runs[n][s] for s in (1, 2, 3)] for n in ("s0_start", "a3_freq", "c1_views_weak", "d1_shape_diff", "e1_base")}
    cap_vals = (1, 3, 10, 30, 100, None)
    doc["caps"] = dict(
        caps=[str(c) for c in cap_vals],
        **{n: [round(float(np.mean([referee.figures(x, c)["score"] for x in main_runs[n]])), 2) for c in cap_vals] for n in ("s0_start", "a3_freq")},
    )

    doc["ranking"] = {}
    for n in ("s0_start", "a3_freq"):
        doc["ranking"][n] = []
        for x in main_runs[n]:
            _, count = np.unique(-x["val"][referee.benign], return_counts=True)
            doc["ranking"][n].append(count[:60].cumsum().tolist())
    doc["ranking"]["benign_requests"] = len(referee.benign)

    rates = np.geomspace(2e-4, 5e-2, 40)
    doc["curve"] = dict(alarm=(100 * rates).round(4).tolist())
    for n in ("s0_start", "a3_freq"):
        rows = []
        for x in main_runs[n]:
            seed = []
            for b in rates:
                seen, hold, _ = referee.hits(x, b, None)
                seed.append([100 * (referee.weight[0].T @ seen).mean(), 100 * (referee.weight[1].T @ hold).mean()])
            rows.append(seed)
        rows = np.array(rows)
        doc["curve"][n] = {
            k: dict(mean=rows[:, :, i].mean(0).round(2).tolist(), low=rows[:, :, i].min(0).round(2).tolist(), high=rows[:, :, i].max(0).round(2).tolist())
            for i, k in enumerate(("selection", "holdout"))
        }

    size = e["target"][referee.attack], h["target"]
    bins = [[(s > lo) & (s <= hi) for lo, hi in zip(EDGES, EDGES[1:])] for s in size]
    doc["length"] = dict(bins=BINS, selection_n=[int(b.sum()) for b in bins[0]], holdout_n=[int(b.sum()) for b in bins[1]])
    for n, seeds in main_runs.items():
        doc["length"][n] = {}
        for b in BUDGETS:
            hits = [referee.hits(x, b, None) for x in seeds]
            doc["length"][n][str(b)] = {
                k: avg([[100 * (~hit[i][use]).mean() for use in bins[i]] for hit in hits]) for i, k in enumerate(("selection", "holdout"))
            }
    with np.load(OUT / "train.npz") as f:
        label, sizes, mask = f["label"], f["lengths"][f["value"]], f["mask"]
        freq = f["freq"][label == 0]
    count = lambda y: [int(((label == y) & (sizes > lo) & (sizes <= hi)).sum()) for lo, hi in zip(EDGES, EDGES[1:])]
    doc["train_length"] = dict(attack=count(1), benign=count(0))
    doc["train_class"] = {c: [int((mask >> i & 1).sum()), int((mask >> i & 1)[sizes > 512].sum())] for i, c in enumerate(names)}
    doc["benign_frequency"] = dict(
        values=len(freq),
        fields=int(freq.sum()),
        once_pct=round(100 * float((freq == 1).mean()), 1),
        top_1000_pct_of_fields=round(100 * float(np.sort(freq)[-1000:].sum() / freq.sum()), 1),
        top_1000_pct_by_square_root=round(100 * float(np.sqrt(np.sort(freq)[-1000:]).sum() / np.sqrt(freq).sum()), 1),
    )

    doc["source"] = {}
    for n in ("s0_start", "a3_freq"):
        hold = np.mean([referee.hits(x, 0.005, None)[1] for x in main_runs[n]], 0)
        for s in np.unique(h["source"]):
            doc["source"].setdefault(str(s), [int((h["source"] == s).sum())]).append(round(100 * float(hold[h["source"] == s].mean()), 1))

    doc["request"] = {}
    fold = h["fold"]
    for n in ("r1_request_b", "r2_move", "r3_blind_move", "r4_move9"):
        x, old = runs[n][1], runs["a3_again"][1]
        row = {}
        for b in BUDGETS:
            cut = lambda run: np.array([referee.cutoff(v[referee.benign], b, None) for v in run["val_fold"]])[fold]
            share = lambda score, run: round(100 * float((score > cut(run)).mean()), 2)
            row[str(b)] = dict(as_is=share(x["hold"], x), stripped=share(x["stripped"], x), moved=share(x["moved"], x))
            doc["request"].setdefault("a3_again", {})[str(b)] = dict(
                as_is=share(old["hold"], old), stripped=share(x["field_stripped"], old), moved=share(x["field_moved"], old)
            )
        doc["request"][n] = row
    return doc


def save(fig, name: str, lang: str, title: str) -> None:
    folder = ASSETS_EN if lang == "en" else ASSETS_ZH
    p = save_svg(fig, folder / f"{name}.svg", lang=lang, title=title)
    print(p.relative_to(ROOT), flush=True)


def ladder(d, _, lang: str) -> None:
    zh = lang == "zh"
    steps = (
        [
            ("s0_start", "s0 起点\n每条正常请求\n只抽 1 个字段"),
            ("a1_all_benign", "a1\n正常请求的\n全部字段"),
            ("a2_hard", "a2 = a1 +\n20% 换成\n最易误报的值"),
            ("a3_freq", "a3 = a2 +\n按出现次数的\n平方根抽样"),
        ]
        if zh
        else [
            ("s0_start", "s0 Baseline\n1 field per\nbenign request"),
            ("a1_all_benign", "a1\nAll fields of\nbenign requests"),
            ("a2_hard", "a2 = a1 +\n20% hardest\nbenign values"),
            ("a3_freq", "a3 = a2 +\nsquare-root\nfrequency sampling"),
        ]
    )
    plain, capped = zip(*[d["scores"][n]["1"] for n, _ in steps])
    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    ax.set_ylim(0, 108)
    at = np.arange(4)
    b1 = ax.bar(at - 0.19, plain, 0.35, color=[OLD, BLUE_MID, BLUE_MID, BLUE])
    b2 = ax.bar(at + 0.19, capped, 0.35, color=OLD_SOFT, edgecolor=SUBINK, lw=1.1)
    mark_bars(b1, "v")
    mark_bars(b2, "v")
    label_bars(ax, b1, color=INK, fontweight="bold")
    label_bars(ax, b2, color=GREY)
    ax.set_xticks(at, [t for _, t in steps])
    ax.set_ylabel("分数" if zh else "Score")
    title = "三步改动，模型没变，只改正常样本怎么喂（种子 1）" if zh else "Three data-feeding steps, same model (seed 1)"
    ax.set_title(title, loc="left", pad=12)
    handles = [
        pill_patch(BLUE, label="综合分（每条误报都算）" if zh else "Overall score (all false alarms)"),
        pill_patch(OLD_SOFT, SUBINK, label="封顶 10（用于比较做法）" if zh else "Capped at 10 (recipe selection)"),
    ]
    ax.legend(handles=handles, loc="upper left", ncols=2, frameon=False)
    style_axes(ax, grid_axis="y")
    save(fig, "01-ladder", lang, title)


def ranking(d, _, lang: str) -> None:
    zh = lang == "zh"
    total = d["ranking"]["benign_requests"]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4), sharey=True, gridspec_kw=dict(wspace=0.14))
    specs = (
        [
            (axes[0], "s0_start", SUBINK, "起点：一个值就占 269 条"),
            (axes[1], "a3_freq", BLUE, "a3：重复值往后退，前面多为不同值"),
        ]
        if zh
        else [
            (axes[0], "s0_start", SUBINK, "Baseline: a single repeated value causes 269 alarms"),
            (axes[1], "a3_freq", BLUE, "a3: repeated values drop back; distinct values lead"),
        ]
    )
    for ax, n, color, sub in specs:
        for i, row in enumerate(d["ranking"][n]):
            ax.step(range(1, len(row) + 1), row, where="post", color=color, alpha=(1.0, 0.58, 0.32)[i], lw=2.0, label=(f"种子 {i + 1}" if zh else f"Seed {i + 1}"))
        for b in (0.001, 0.005):
            ax.axhline(total * b, color=WARM, ls="--", lw=1.2)
            lbl = f"预算 {100 * b:.1f}%\n{int(total * b)} 条" if zh else f"{100 * b:.1f}% budget\n{int(total * b)} reqs"
            ax.text(60.8, total * b, lbl, color=WARM, va="center", fontsize=8.5, fontweight="bold")
        ax.set(xlim=(0, 60), ylim=(0, 620), xlabel="按分数从高到低，第几个不同的正常值" if zh else "Rank of distinct benign value (highest score first)")
        ax.set_title(sub, loc="left", fontsize=10.8)
        ax.legend(frameon=False, loc="upper left")
        style_axes(ax, grid_axis="y")
    axes[0].set_ylabel("累计误报（正常请求数）" if zh else "Cumulative false alarms (benign requests)")
    title = "高频正常值如何主导误报预算" if zh else "How a few repeated benign values dominate the false-alarm budget"
    fig.suptitle(title, x=0.06, ha="left", fontsize=13.0, fontweight="bold", y=1.02)
    save(fig, "02-repeated-values", lang, title)


def caps(d, _, lang: str) -> None:
    zh = lang == "zh"
    fig, ax = plt.subplots(figsize=(8.2, 4.3))
    at = range(len(d["caps"]["caps"]))
    specs = (
        (("a3_freq", BLUE, "a3", 2.2), ("s0_start", SUBINK, "起点", -5.2))
        if zh
        else (("a3_freq", BLUE, "a3", 2.2), ("s0_start", SUBINK, "Baseline", -5.2))
    )
    for n, color, name, dy in specs:
        ax.plot(at, d["caps"][n], "o-", color=color, lw=2.3, ms=7, mec="#ffffff", mew=1.2)
        for x, y in zip(at, d["caps"][n]):
            ax.text(x, y + dy, f"{y:.1f}", ha="center", color=color, fontsize=9.2, fontweight="bold")
        ax.text(5.18, d["caps"][n][-1], name, color=color, va="center", fontweight="bold", fontsize=10)
    ax.set_xticks(at, ["1", "3", "10", "30", "100", "不封顶" if zh else "Uncapped"])
    ax.set(
        ylim=(45, 102),
        xlim=(-0.4, 5.95),
        xlabel="同一个正常值最多计几次误报" if zh else "Maximum false alarms counted per distinct benign value",
        ylabel="综合分（3 个种子平均）" if zh else "Score (3-seed mean)",
    )
    title = "起点的分数随计分方式大幅波动，a3 保持稳定" if zh else "Baseline swings wildly with the per-value cap; a3 stays steady"
    ax.set_title(title, loc="left", pad=12)
    style_axes(ax, grid_axis="y")
    save(fig, "03-caps", lang, title)


def curve(d, _, lang: str) -> None:
    zh = lang == "zh"
    c = d["curve"]
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4), sharey=True, gridspec_kw=dict(wspace=0.10))
    titles = (("选拔集", "留出来源（训练时未见过这些来源的攻击）") if zh else ("Selection half", "Unseen sources (held-out attack sources)"))
    for ax, k, sub in zip(axes, ("selection", "holdout"), titles):
        for n, color, name in (("a3_freq", BLUE, "a3"), ("s0_start", SUBINK, "起点" if zh else "Baseline")):
            ax.plot(c["alarm"], c[n][k]["mean"], color=color, lw=2.3, label=name)
            ax.fill_between(c["alarm"], c[n][k]["low"], c[n][k]["high"], color=color, alpha=0.14, lw=0)
        for b in (0.1, 0.5):
            ax.axvline(b, color=WARM, ls="--", lw=1.2)
        ax.set_xscale("log")
        ax.set_xticks([0.02, 0.1, 0.5, 1, 5], ["0.02%", "0.1%", "0.5%", "1%", "5%"])
        ax.minorticks_off()
        ax.set(ylim=(30, 102), xlabel="允许的误报率（按整条正常请求）" if zh else "Allowed false-positive rate (per request)")
        ax.set_title(sub, loc="left", fontsize=11.0)
        style_axes(ax, grid_axis="y")
        ax.legend(frameon=False, loc="lower right")
    axes[0].set_ylabel("13 类平均检出率 %" if zh else "13-class macro recall (%)")
    title = "全误报率区间上 a3 一致领先起点" if zh else "a3 leads the baseline across every false-positive budget"
    fig.suptitle(title, x=0.06, ha="left", fontsize=13.0, fontweight="bold", y=1.02)
    save(fig, "04-detection-curve", lang, title)


def classes(d, r, lang: str) -> None:
    zh = lang == "zh"
    labels = CLASS_LABELS[lang]
    half = r["selection_half"]
    hold = {n: half[n]["0.005"]["holdout_class"] for n in ("s0_start", "a3_freq")}
    seen = {n: half[n]["0.005"]["select_class"] for n in ("s0_start", "a3_freq")}
    get = lambda x, i, c: x[c] if isinstance(x, dict) else x[i]
    order = sorted(range(13), key=lambda i: get(hold["a3_freq"], i, d["classes"][i]))
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 5.2), sharey=True, gridspec_kw=dict(wspace=0.10))
    for ax, data, sub in zip(axes, (seen, hold), ("选拔集", "留出来源") if zh else ("Selection half", "Unseen sources")):
        for y, i in enumerate(order):
            a, b = (get(data[n], i, d["classes"][i]) for n in ("s0_start", "a3_freq"))
            ax.plot([a, b], [y, y], color=SPINE, lw=3.0, solid_capstyle="round", zorder=1)
            ax.scatter(a, y, color=OLD, s=56, edgecolor="#ffffff", lw=1.0, zorder=2)
            ax.scatter(b, y, color=BLUE, s=62, edgecolor="#ffffff", lw=1.0, zorder=3)
            ax.text(b + 1.8, y, f"{b:.0f}", va="center", color=BLUE, fontsize=9.2, fontweight="bold")
            ax.text(a - 1.8, y, f"{a:.0f}", va="center", ha="right", color=GREY, fontsize=9.0)
        ax.set(xlim=(18, 108), xlabel="检出率 %（误报预算 0.5%）" if zh else "Recall % (0.5% FPR budget)")
        ax.set_title(sub, loc="left", fontsize=11.0)
        style_axes(ax, grid_axis="x")
    axes[0].set_yticks(range(13), [labels[d["classes"][i]] for i in order])
    dot_handles = [
        Line2D([], [], marker="o", ls="", color=OLD, ms=7, label="起点" if zh else "Baseline"),
        Line2D([], [], marker="o", ls="", color=BLUE, ms=7, label="a3"),
    ]
    axes[0].legend(handles=dot_handles, frameon=False, loc="lower left")
    title = "13 类攻击检出率：a3 在各类上全面提升" if zh else "Per-class recall: a3 improves across all 13 attack classes"
    fig.suptitle(title, x=0.06, ha="left", fontsize=13.0, fontweight="bold", y=1.01)
    save(fig, "05-classes", lang, title)


def trials(d, _, lang: str) -> None:
    zh = lang == "zh"
    groups = (
        [
            ("起点与擂主", ["s0_start", "a1_all_benign", "a2_hard", "a5_hard40", "a4_augment", "a3_freq", "a3_again", "a6_freq_augment", "a7_freq1", "a8_freq_case"]),
            ("数据与输入", ["b1_epochs6", "b2_weak_classes", "b3_shape", "b4_views", "c1_views_weak", "c2_views_weak_long", "c3_all", "d1_shape_diff", "d2_shape_diff_3ep", "e1_base"]),
            ("训练与容量", ["e2_ema", "e3_drop2", "f1_buckets", "f2_six", "f3_wide", "h1_window", "h2_lr", "h3_focal0", "h4_overlap"]),
            ("整请求汇总（换背景计分）", ["r1_request_b", "r2_move", "r3_blind_move", "r4_move9", "g1_request"]),
        ]
        if zh
        else [
            ("Baseline & champion", ["s0_start", "a1_all_benign", "a2_hard", "a5_hard40", "a4_augment", "a3_freq", "a3_again", "a6_freq_augment", "a7_freq1", "a8_freq_case"]),
            ("Data & inputs", ["b1_epochs6", "b2_weak_classes", "b3_shape", "b4_views", "c1_views_weak", "c2_views_weak_long", "c3_all", "d1_shape_diff", "d2_shape_diff_3ep", "e1_base"]),
            ("Training & capacity", ["e2_ema", "e3_drop2", "f1_buckets", "f2_six", "f3_wide", "h1_window", "h2_lr", "h3_focal0", "h4_overlap"]),
            ("Whole-request (transplanted)", ["r1_request_b", "r2_move", "r3_blind_move", "r4_move9", "g1_request"]),
        ]
    )
    names = [n for _, g in groups for n in g]
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 9.6), sharey=True, gridspec_kw=dict(wspace=0.08))
    xlabels = ("综合分（每条误报都算）", "封顶 10（换擂主看它）") if zh else ("Overall score (all alarms)", "Capped at 10 (selection metric)")
    for k, (ax, xl) in enumerate(zip(axes, xlabels)):
        best = [v[k] for v in d["scores"]["a3_freq"].values()]
        ax.axvspan(min(best), max(best), color=BLUE_SOFT, alpha=0.85, lw=0, zorder=0)
        ax.axvline(np.mean(best), color=BLUE, lw=1.2, zorder=1)
        for y, n in enumerate(names):
            v = [s[k] for s in d["scores"][n].values()]
            color = BLUE if n == "a3_freq" else WARM if n in ("c3_all", "d1_shape_diff", "d2_shape_diff_3ep") else SUBINK
            if len(v) > 1:
                ax.scatter(v, [y] * len(v), s=20, color=color, alpha=0.40, lw=0, zorder=2)
            ax.scatter(np.mean(v), y, s=54, color=color, marker="D" if len(v) > 1 else "o", facecolor=color if len(v) > 1 else "#ffffff", lw=1.5, zorder=3)
        for edge in np.cumsum([len(g) for _, g in groups])[:-1]:
            ax.axhline(edge - 0.5, color=SPINE, lw=0.9)
        ax.set_xlabel(xl)
        style_axes(ax, grid_axis="x")
    y = 0
    for grp_title, g in groups:
        axes[0].text(0.015, y - 0.25, grp_title, transform=axes[0].get_yaxis_transform(), fontsize=9.8, fontweight="bold", va="top", color=INK)
        y += len(g)
    axes[0].set_yticks(range(len(names)), names, fontsize=9)
    axes[0].set_ylim(len(names) - 0.5, -0.7)
    axes[0].set_xlim(41, 95)
    marks = [
        Line2D([], [], marker="D", ls="", color=SUBINK, ms=6, label="多种子均值（小点为单种子）" if zh else "Multi-seed mean (dots = seeds)"),
        Line2D([], [], marker="o", ls="", color=SUBINK, mfc="#ffffff", mew=1.4, ms=6, label="仅跑种子 1" if zh else "Seed 1 only"),
        pill_patch(BLUE_SOFT, BLUE, label="a3 三个种子的范围" if zh else "a3 3-seed band"),
        Line2D([], [], marker="D", ls="", color=WARM, ms=6, label="CPU 超标" if zh else "Over CPU limit"),
    ]
    fig.legend(handles=marks, loc="upper center", ncols=4, frameon=False, bbox_to_anchor=(0.52, 0.94))
    title = "所有做法：封顶 10 上仅有三个 CPU 超标方案高出 a3 范围" if zh else "All Student recipes: only three over-budget CPU runs clear a3's capped band"
    fig.suptitle(title, x=0.06, ha="left", y=0.975, fontsize=13.0, fontweight="bold")
    save(fig, "06-all-trials", lang, title)


def length(d, _, lang: str) -> None:
    zh = lang == "zh"
    t = d["length"]
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.5), gridspec_kw=dict(wspace=0.22))
    at = np.arange(6)
    series = (
        (("s0_start", SUBINK, "起点"), ("a3_freq", BLUE, "a3"), ("d1_shape_diff", WARM, "d1（折叠随机串，CPU 超标）"))
        if zh
        else (("s0_start", SUBINK, "Baseline"), ("a3_freq", BLUE, "a3"), ("d1_shape_diff", WARM, "d1 (shape fold, over CPU)"))
    )
    for n, color, name in series:
        y = t[n]["0.005"]["holdout"]
        axes[0].plot(at, y, "o-", color=color, lw=2.2, ms=6.5, mec="#ffffff", mew=1.0, label=name)
        if n != "d1_shape_diff":
            for x, v in zip(at, y):
                axes[0].text(x, v + 2.4, f"{v:.0f}", ha="center", color=color, fontsize=9, fontweight="bold")
    unit = " 条" if zh else ""
    axes[0].set_xticks(at, [f"{b}\n({n}{unit})" for b, n in zip(t["bins"], t["holdout_n"])], fontsize=8.8)
    axes[0].set(ylim=(0, 84), xlabel="攻击字段字节数（请求数）" if zh else "Attack field length in bytes (count)", ylabel="漏检率 %（误报 0.5%）" if zh else "Miss rate % (0.5% FPR)")
    axes[0].set_title("留出来源：攻击越长，漏得越多" if zh else "Unseen sources: longer attacks are missed more often", loc="left", fontsize=11.0)
    axes[0].legend(frameon=False, loc="upper left")
    style_axes(axes[0], grid_axis="y")

    for k, (y_key, color, name) in enumerate((("attack", WARM, "攻击" if zh else "Attack"), ("benign", OLD, "正常" if zh else "Benign"))):
        n_arr = np.array(d["train_length"][y_key])
        share = 100 * n_arr / n_arr.sum()
        lbl = f"{name}（共 {n_arr.sum():,} 个值）" if zh else f"{name} ({n_arr.sum():,} values)"
        bars = axes[1].bar(at + (k - 0.5) * 0.4, share, 0.36, color=color, label=lbl)
        mark_bars(bars, "v")
        for b, v in zip(bars, share):
            axes[1].text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center", fontsize=8.5, color=SUBINK)
    axes[1].set_xticks(at, t["bins"], fontsize=9)
    axes[1].set(ylim=(0, 52), xlabel="字段字节数" if zh else "Field length (bytes)", ylabel="占同类训练样本 %" if zh else "Share of class in train (%)")
    n_long = d["train_length"]["attack"][-1]
    axes[1].set_title(f"训练集：超过 512 字节的攻击仅 {n_long} 个" if zh else f"Train set: only {n_long} attacks exceed 512 bytes", loc="left", fontsize=11.0)
    axes[1].legend(frameon=False)
    style_axes(axes[1], grid_axis="y")
    title = "长字段漏检高，与训练集中超长攻击稀缺直接相关" if zh else "High miss rates on long fields track the scarcity of >512B training attacks"
    fig.suptitle(title, x=0.06, ha="left", fontsize=13.0, fontweight="bold", y=1.02)
    save(fig, "07-length", lang, title)


def request(d, _, lang: str) -> None:
    zh = lang == "zh"
    rows = (
        [
            ("a3_again", "逐字段 Student\n（底座）"),
            ("r1_request_b", "r1 整请求汇总"),
            ("r2_move", "r2 训练时\n一半换背景"),
            ("r3_blind_move", "r3 换背景\n且不看字段名"),
            ("r4_move9", "r4 训练时\n九成换背景"),
        ]
        if zh
        else [
            ("a3_again", "Per-field Student\n(base)"),
            ("r1_request_b", "r1 Whole-request\nhead"),
            ("r2_move", "r2 Transplant\n50% in train"),
            ("r3_blind_move", "r3 Transplant +\ndrop field names"),
            ("r4_move9", "r4 Transplant\n90% in train"),
        ]
    )
    fig, ax = plt.subplots(figsize=(9.6, 4.6))
    at = np.arange(len(rows))
    moved = np.array([d["request"][n]["0.001"]["moved"] for n, _ in rows])
    as_is = np.array([d["request"][n]["0.001"]["as_is"] for n, _ in rows])
    b_low = ax.bar(at, moved, 0.52, color=[OLD] + [BLUE] * 4)
    b_top = ax.bar(at, as_is - moved, 0.52, bottom=moved, color=WARM_SOFT, edgecolor=WARM, lw=1.2)
    mark_bars(b_top, "v")
    for x, m, a in zip(at, moved, as_is):
        ax.text(x, m - 1.1, f"{m:.1f}", ha="center", color="#ffffff", fontweight="bold", fontsize=9.6)
        ax.text(x, a + 0.35, f"{a:.1f}", ha="center", color=WARM, fontweight="bold", fontsize=9.4)
    ax.axhline(moved[0], color=SUBINK, ls="--", lw=1.1, zorder=2)
    ax.set_xticks(at, [t for _, t in rows])
    ax.set(ylim=(70, 93), ylabel="留出来源检出率 %（纵轴从 70 起）" if zh else "Unseen-source recall % (y starts at 70)")
    title = "换掉请求背景后，r1 的提升少了一半（误报预算 0.1%，种子 1）" if zh else "Transplanting attacks into real benign traffic halves r1's gain (0.1% FPR, seed 1)"
    ax.set_title(title, loc="left", pad=12, fontsize=11.2)
    handles = [
        pill_patch(BLUE, label="换进真实正常请求后仍能检出" if zh else "Detected inside real benign traffic"),
        pill_patch(WARM_SOFT, WARM, label="原请求多检出的部分：靠背景近道" if zh else "Extra as-is recall (background shortcut)"),
    ]
    ax.legend(handles=handles, frameon=False, loc="upper left", ncols=2)
    style_axes(ax, grid_axis="y")
    save(fig, "08-request-background", lang, title)


def exams(_, r, lang: str) -> None:
    zh = lang == "zh"
    strict, sel, conf = r["without_benign_values_shared_with_validation"], r["selection_half"], r["confirmation_half"]
    rows = (
        [
            ("选拔集", lambda n: sel[n]["score"]),
            ("确认集\n（只看一次）", lambda n: conf[n]["score"]),
            ("选拔集\n更严数据规则", lambda n: strict["selection"][n][0]),
            ("确认集\n更严数据规则", lambda n: strict["confirmation"][n][0]),
        ]
        if zh
        else [
            ("Selection half", lambda n: sel[n]["score"]),
            ("Confirmation half\n(touched once)", lambda n: conf[n]["score"]),
            ("Selection half\nstrict no-overlap", lambda n: strict["selection"][n][0]),
            ("Confirmation half\nstrict no-overlap", lambda n: strict["confirmation"][n][0]),
        ]
    )
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    ax.set_ylim(0, 104)
    at = np.arange(4)
    for k, (n, color, name) in enumerate((("s0_start", OLD, "起点" if zh else "Baseline"), ("a3_freq", BLUE, "a3"))):
        bars = ax.bar(at + (k - 0.5) * 0.38, [f(n) for _, f in rows], 0.34, color=color, label=name)
        mark_bars(bars, "v")
        label_bars(ax, bars, color=GREY if color == OLD else BLUE, fontweight="bold" if color == BLUE else "normal")
    ax.set_xticks(at, [t for t, _ in rows])
    ax.set_ylabel("综合分（3 个种子平均）" if zh else "Overall score (3-seed mean)")
    title = "四种考法下 a3 都领先起点，但更严规则下绝对分会下降" if zh else "a3 beats the baseline under all four exams, though stricter splits lower absolute scores"
    ax.set_title(title, loc="left", pad=12)
    ax.legend(frameon=False, ncols=2, loc="upper right")
    style_axes(ax, grid_axis="y")
    save(fig, "09-exams", lang, title)


def external(_, r, lang: str) -> None:
    zh = lang == "zh"
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.4), sharey=True, gridspec_kw=dict(wspace=0.12))
    for ax, suite, sub in zip(axes, ("blazehttp", "httpparams"), ("BlazeHTTP", "HttpParams")):
        x = r["external"][suite]
        s0, a3 = x["s0_start 0.001"], x["a3_freq 0.001"]
        rows = (
            [("只用起点", s0[0], s0[1], OLD), ("只用 a3", a3[0], a3[1], BLUE), ("只用\nCRS+语义引擎", *x["waf"], SUBINK), ("CRS+语义引擎\n+ a3", a3[2], a3[3], WARM)]
            if zh
            else [("Baseline\nonly", s0[0], s0[1], OLD), ("a3\nonly", a3[0], a3[1], BLUE), ("CRS + Semantic\nonly", *x["waf"], SUBINK), ("CRS + Semantic\n+ a3", a3[2], a3[3], WARM)]
        )
        ax.set_ylim(0, 114)
        bars = ax.bar(range(4), [v for _, v, _, _ in rows], 0.56, color=[c for *_, c in rows])
        mark_bars(bars, "v")
        label_bars(ax, bars, color=INK, fontweight="bold")
        for i, (_, _, alarm, _) in enumerate(rows):
            lbl = f"误报\n{alarm:.2f}%" if zh else f"FPR\n{alarm:.2f}%"
            ax.text(i, 5, lbl, ha="center", color="#ffffff", fontsize=8.8, fontweight="bold")
        ax.set_xticks(range(4), [t for t, *_ in rows], fontsize=9)
        ax.set_title(sub, loc="left", fontsize=11.2)
        style_axes(ax, grid_axis="y")
    axes[0].set_ylabel("检出率 %" if zh else "Recall (%)")
    title = "外部套件（误报预算 0.1%）：单用不如现有 WAF，合用可补漏" if zh else "External suites (0.1% FPR budget): standalone trails WAF, combining closes gaps"
    fig.suptitle(title, x=0.06, ha="left", y=1.02, fontsize=13.0, fontweight="bold")
    save(fig, "10-external", lang, title)


def tradeoff(d, r, lang: str) -> None:
    zh = lang == "zh"
    cpu = r["cpu_ms"]["ratio_to_start"]
    long_miss = {n: d["length"][n]["0.005"]["holdout"][-1] for n in cpu if n in d["length"]}
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    ax.axvspan(1.5, 4.0, color=RED_SOFT, lw=0, zorder=0)
    ax.axvline(1.5, color=RED, ls="--", lw=1.2, alpha=0.75, zorder=1)
    ax.text(2.35, 76.5, "超出 CPU 上限（1.5×）" if zh else "Over CPU limit (1.5×)", color=RED, fontsize=9.8, fontweight="bold", ha="center")
    text = (
        {"s0_start": "起点", "a3_freq": "a3（最终）", "e1_base": "e1：解码内容\n+ 窗口少重叠", "c1_views_weak": "c1：解码内容", "d1_shape_diff": "d1：再加折叠随机串"}
        if zh
        else {"s0_start": "Baseline", "a3_freq": "a3 (winner)", "e1_base": "e1: decoded views\n+ less overlap", "c1_views_weak": "c1: decoded views", "d1_shape_diff": "d1: + shape folding"}
    )
    for n, name in text.items():
        x, y = cpu[n][1], long_miss[n]
        c = BLUE if n == "a3_freq" else OLD if n == "s0_start" else WARM
        ax.scatter(x, y, s=90, color=c, edgecolor="#ffffff", lw=1.4, zorder=4)
        ax.annotate(f"{name}\n{y:.1f}%", (x, y), xytext=(10, 4), textcoords="offset points", fontsize=9.2, color=INK, fontweight="bold" if n == "a3_freq" else "normal", va="bottom" if n != "c1_views_weak" else "top")
    ax.set(
        xlim=(0.8, 3.25),
        ylim=(35, 81),
        xlabel="CPU P95（相对起点的倍数）" if zh else "CPU P95 relative to baseline (×)",
        ylabel="留出来源长字段漏检 %（误报 0.5%）" if zh else "Unseen long-field miss % (0.5% FPR)",
    )
    title = "能降长字段漏检的 Student 改动，都明显更耗 CPU" if zh else "Every Student change that cuts long-field misses costs more CPU"
    ax.set_title(title, loc="left", pad=12)
    style_axes(ax, grid_axis="both")
    save(fig, "11-long-miss-cpu", lang, title)


def main():
    if "--recompute" in sys.argv:
        from paths import OUT
        if (OUT / "runs").exists():
            NUMBERS.write_text(json.dumps(numbers(), indent=1, ensure_ascii=False) + "\n")
    langs = [a for a in sys.argv[1:] if a in ("en", "zh")] or ["en", "zh"]
    d, r = json.loads(NUMBERS.read_text()), json.loads(REPORT.read_text())
    for lang in langs:
        configure(lang)
        for draw in (ladder, ranking, caps, curve, classes, trials, length, request, exams, external, tradeoff):
            draw(d, r, lang)


if __name__ == "__main__":
    main()
