"""Modern SVG charts for `docs/10-transformer-path.md` (English & Chinese).

    uv run --no-sync --with matplotlib python experiments/transformer/figures.py

Reads committed reports (`reports/waf_attack_transformer_figures_v1.json` and
`reports/waf_attack_transformer_path_v1.json`) and generates English SVGs under
`docs/assets/transformer-path/` and Chinese SVGs under
`docs/assets/zh/transformer-path/`. Pass `--recompute` to rebuild from `OUT/runs`.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "student")]

from svg_style import (
    BLUE,
    BLUE_MID,
    BLUE_SOFT,
    GREEN,
    GREY,
    INK,
    OLD,
    SPINE,
    SUBINK,
    WARM,
    configure,
    label_bars,
    mark_bars,
    save_svg,
    style_axes,
)

spec = importlib.util.spec_from_file_location("cnn_figures", HERE.parent / "cnn/figures.py")
cnn = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cnn)
mean, dots = cnn.mean, cnn.dots

ASSETS_EN = ROOT / "docs/assets/transformer-path"
ASSETS_ZH = ROOT / "docs/assets/zh/transformer-path"
REPORT = ROOT / "reports/waf_attack_transformer_path_v1.json"
NUMBERS = ROOT / "reports/waf_attack_transformer_figures_v1.json"
TOP = json.loads(NUMBERS.read_text())["champion"]
BEFORE = "g1_mix"
STUDENT, CNN = "t2_pad3", "j2_shape_slide"
OTHERS = {STUDENT: "student", CNN: "cnn"}

COLOR_ZH = {STUDENT: (GREEN, "Student t2"), CNN: (WARM, "CNN j2"), BEFORE: (BLUE_MID, "g1（加填充前）"), TOP: (BLUE, "Transformer k2")}
COLOR_EN = {STUDENT: (GREEN, "Student t2"), CNN: (WARM, "CNN j2"), BEFORE: (BLUE_MID, "g1 (before padding)"), TOP: (BLUE, "Transformer k2")}

KINDS_ZH = [
    ("real", "真实长文本\n（k2、t2 练过）"),
    ("words", "随机单词\n（t2 练过）"),
    ("form", "表单\n（t2 练过）"),
    ("run", "重复字符\n（t2 练过）"),
    ("letters", "随机字母\n（均未练过）"),
    ("json", "随机 JSON\n（均未练过）"),
]
KINDS_EN = [
    ("real", "Real long text\n(k2, t2 trained)"),
    ("words", "Random words\n(t2 trained)"),
    ("form", "Form pairs\n(t2 trained)"),
    ("run", "Repeated chars\n(t2 trained)"),
    ("letters", "Random letters\n(unseen)"),
    ("json", "Random JSON\n(unseen)"),
]

GROUPS_ZH = [
    ("起点和擂主", ["t0_start", "t3_fold", "d1_long6", "g1_mix", "k2_splicehard"]),
    ("喂法、位置、字节输入", ["t1_feed", "t2_rope", "t8_bias", "t6_cell", "t7_both"]),
    ("训练 3 轮时试的单项", ["d2_more", "d3_views", "d4_wide", "d6_syntax", "d7_hosted", "f2_attack2"]),
    ("训练更久", ["e1_both6", "e2_both10", "e3_views6", "e4_mix6", "f1_pre6", "f3_splice6"]),
    ("先卷积后注意力", ["g2_mixviews", "g3_hard", "g4_lr2", "g5_drop", "g6_lrhalf", "h1_premix", "i1_lr2", "i2_pre", "i4_prelr2", "i5_both", "j1_pre128", "k4_pre10", "k5_prelong"]),
    ("填充训练", ["i3_splice", "k1_splicelong", "k3_splicelonghard", "l1_pad1", "l2_pad3", "l3_pad6", "l4_pad3plain", "m1_pad1plain2", "m2_pad1plain1", "m3_pad1longplain2"]),
    ("从擂主去掉一项", ["x1_noinit", "x2_nosplice", "x3_nohard"]),
    ("擂主加层、加头", ["n1_l3", "n2_l4", "n3_h8", "n4_l4h8"]),
]
GROUPS_EN = [
    ("Baseline & champions", ["t0_start", "t3_fold", "d1_long6", "g1_mix", "k2_splicehard"]),
    ("Feeding, position & bytes", ["t1_feed", "t2_rope", "t8_bias", "t6_cell", "t7_both"]),
    ("3-epoch single changes", ["d2_more", "d3_views", "d4_wide", "d6_syntax", "d7_hosted", "f2_attack2"]),
    ("Longer training", ["e1_both6", "e2_both10", "e3_views6", "e4_mix6", "f1_pre6", "f3_splice6"]),
    ("Conv then attention", ["g2_mixviews", "g3_hard", "g4_lr2", "g5_drop", "g6_lrhalf", "h1_premix", "i1_lr2", "i2_pre", "i4_prelr2", "i5_both", "j1_pre128", "k4_pre10", "k5_prelong"]),
    ("Padded attack training", ["i3_splice", "k1_splicelong", "k3_splicelonghard", "l1_pad1", "l2_pad3", "l3_pad6", "l4_pad3plain", "m1_pad1plain2", "m2_pad1plain1", "m3_pad1longplain2"]),
    ("Ablations from champion", ["x1_noinit", "x2_nosplice", "x3_nohard"]),
    ("More layers / heads", ["n1_l3", "n2_l4", "n3_h8", "n4_l4h8"]),
]


def numbers():
    sys.path.insert(0, str(HERE))
    from close import find
    from common import OUT as SHARED
    from common import WORK
    from lib import BUDGETS, Referee

    referee = Referee()
    h = referee.h

    def load(name):
        run, folder, _ = find(name)
        out = {}
        for path in sorted((folder / run).glob("seed?.npz")):
            with np.load(path) as f:
                out[path.stem[-1]] = {k: f[k] for k in ("val", "val_long", "val_fold", "hold")}
        assert out, name
        return out

    runs = {n: load(f"{path}:{n}") for n, path in OTHERS.items()} | {n: load(n) for _, g in GROUPS_ZH for n in g}
    doc = dict(
        model_family="waf_attack",
        artifact="transformer_figures",
        version=1,
        dataset_snapshot_id="20261231_v3.4",
        classes=json.loads((SHARED / "data.json").read_text())["classes"],
        champion=TOP,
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
    bins = [(h["target"] > lo) & (h["target"] <= hi) for lo, hi in zip(cnn.EDGES, cnn.EDGES[1:])]
    sources = np.unique(h["source"])
    doc["length"] = dict(bins=cnn.BINS, count=[int(b.sum()) for b in bins])
    doc["class_count"] = dict(selection=(referee.weight[0] > 0).sum(0).tolist(), holdout=(referee.weight[1] > 0).sum(0).tolist())
    doc["class"], doc["source"], doc["source_count"], missed = {}, {}, {str(s): int((h["source"] == s).sum()) for s in sources}, {}
    for n in COLOR_EN:
        hits = [referee.hits(x, 0.005, None)[:2] for x in runs[n].values()]
        doc["length"][n] = avg([[100 * (~hold[b]).mean() for b in bins] for _, hold in hits])
        doc["class"][n] = dict(
            selection=avg([100 * referee.weight[0].T @ seen for seen, _ in hits]),
            holdout=avg([100 * referee.weight[1].T @ hold for _, hold in hits]),
        )
        doc["source"][n] = {str(s): round(100 * float(np.mean([hold[h["source"] == s].mean() for _, hold in hits])), 1) for s in sources}
        missed[n] = 1 - np.mean([hold for _, hold in hits], 0)
    weight = referee.weight[1].mean(1)
    doc["lost"] = {
        k: round(float(100 * (weight * v).sum()), 2)
        for k, v in {
            **{n: missed[n] for n in COLOR_EN},
            f"{TOP} and {CNN}": missed[TOP] * missed[CNN],
            f"{TOP} and {STUDENT}": missed[TOP] * missed[STUDENT],
            "all three": missed[TOP] * missed[CNN] * missed[STUDENT],
        }.items()
    }
    doc["padding"] = {}
    for n in COLOR_EN:
        m = json.loads((WORK / "hide" / f"{OTHERS.get(n, 'transformer')}.{n}.json").read_text())["mean"]["0.005"]
        doc["padding"][n] = {k: round(float(np.mean([v for name, v in m.items() if name.startswith(f"attack/{k}/")])), 1) for k, _ in KINDS_EN}
    return doc


def save(fig, name: str, lang: str, title: str) -> None:
    folder = ASSETS_EN if lang == "en" else ASSETS_ZH
    p = save_svg(fig, folder / f"{name}.svg", lang=lang, title=title)
    print(p.relative_to(ROOT), flush=True)


def ladder(d, _, lang: str) -> None:
    zh = lang == "zh"
    color_map = COLOR_ZH if zh else COLOR_EN
    steps = (
        [
            ("t0_start", "t0 起点\n以前的做法"),
            ("t1_feed", "t1\nStudent 的\n喂法"),
            ("t3_fold", "t3\n+ 相对位置\n+ 折叠、错开"),
            ("d1_long6", "d1\n训练 3 轮\n→ 6 轮"),
            ("g1_mix", "g1\n第一层换成\n卷积"),
            ("k2_splicehard", "k2\n+ 预训练\n+ 嵌入 + 难例"),
        ]
        if zh
        else [
            ("t0_start", "t0 Baseline\nprior recipe"),
            ("t1_feed", "t1\nStudent benign\nfeeding"),
            ("t3_fold", "t3\n+ RoPE\n+ fold & shift"),
            ("d1_long6", "d1\n3 → 6\nepochs"),
            ("g1_mix", "g1\nLayer 1 →\nconvolution"),
            ("k2_splicehard", "k2\n+ pre-train\n+ padding + hard"),
        ]
    )
    names = [n for n, _ in steps]
    value = [mean(d, n, "capped") for n in names]
    fig, ax = plt.subplots(figsize=(10.2, 4.6))
    ax.set_ylim(64, 98.5)
    bars = ax.bar(range(len(steps)), value, 0.58, color=[OLD] + [BLUE_MID] * (len(steps) - 2) + [BLUE])
    mark_bars(bars, "v")
    dots(ax, d, names, range(len(steps)), "capped")
    for x, n in enumerate(names):
        ax.text(
            x,
            max(r["capped"] for r in d["runs"][n].values()) + 0.85,
            f"{value[x]:.1f}",
            ha="center",
            fontweight="bold",
            fontsize=9.6,
            color=BLUE if n == TOP else INK,
        )
    for n, shift in ((CNN, 0.9), (STUDENT, -0.9)):
        color, label = color_map[n]
        y = mean(d, n, "capped")
        ax.axhline(y, color=color, ls="--", lw=1.2, zorder=1)
        ax.text(len(steps) - 0.42, y + shift, f"{label} {y:.1f}", color=color, va="center", fontsize=9.2, fontweight="bold")
    ax.set_xlim(-0.6, len(steps) + 0.72)
    ax.set_xticks(range(len(steps)), [t for _, t in steps])
    ax.set_ylabel("封顶分（纵轴从 64 起）" if zh else "Capped score (y starts at 64)")
    title = "Transformer 一步步怎么涨上来的（3 个种子均值，黑点为单种子）" if zh else "Transformer progression step by step (3-seed mean; dots show seeds)"
    ax.set_title(title, loc="left", pad=12)
    style_axes(ax, grid_axis="y")
    save(fig, "01-ladder", lang, title)


def padding(d, _, lang: str) -> None:
    zh = lang == "zh"
    color_map = COLOR_ZH if zh else COLOR_EN
    kinds = KINDS_ZH if zh else KINDS_EN
    fig, ax = plt.subplots(figsize=(11.6, 4.8))
    ax.set_ylim(0, 122)
    at = np.arange(len(kinds))
    for k, n in enumerate(color_map):
        bars = ax.bar(at + (k - 1.5) * 0.20, [d["padding"][n][kind] for kind, _ in kinds], 0.18, color=color_map[n][0], label=color_map[n][1])
        mark_bars(bars, "v")
        label_bars(ax, bars, fmt="{:.0f}", color=color_map[n][0] if n == TOP else SUBINK, fontweight="bold" if n == TOP else "normal", fontsize=8.4)
    ax.set_xticks(at, [t for _, t in kinds], fontsize=9.2)
    ax.set_ylabel("仍能检出的攻击 %（误报预算 0.5%）" if zh else "Attack recall % (0.5% FPR budget)")
    title = "同样 2,000 条短攻击藏进 6 种普通长内容中（单独放时检出率约 97%）" if zh else "Same 2,000 short attacks hidden inside 6 benign filler types (~97% recall unpadded)"
    ax.set_title(title, loc="left", pad=12)
    ax.legend(frameon=False, ncols=4, loc="upper left")
    style_axes(ax, grid_axis="y")
    save(fig, "02-padding", lang, title)


def length(d, _, lang: str) -> None:
    zh = lang == "zh"
    color_map = COLOR_ZH if zh else COLOR_EN
    fig, ax = plt.subplots(figsize=(9.4, 4.5))
    ax.set_ylim(0, 62)
    at = np.arange(6)
    shown = [STUDENT, CNN, TOP]
    for k, n in enumerate(shown):
        bars = ax.bar(at + (k - 1) * 0.26, d["length"][n], 0.23, color=color_map[n][0], label=color_map[n][1])
        mark_bars(bars, "v")
        label_bars(ax, bars, fmt="{:.0f}", color=color_map[n][0] if n == TOP else SUBINK, fontweight="bold" if n == TOP else "normal")
    unit = " 条" if zh else ""
    ax.set_xticks(at, [f"{b}\n({c}{unit})" for b, c in zip(d["length"]["bins"], d["length"]["count"])])
    ax.set(xlabel="攻击字段长度（字节）" if zh else "Attack field length (bytes)", ylabel="漏检 %" if zh else "Miss rate (%)")
    title = "未见来源上按字段长度分布的漏检率（误报预算 0.5%）" if zh else "Unseen-source miss rate by attack field length (0.5% FPR budget)"
    ax.set_title(title, loc="left", pad=12)
    ax.legend(frameon=False, loc="upper left")
    style_axes(ax, grid_axis="y")
    save(fig, "03-length", lang, title)


def gain(_, r, lang: str) -> None:
    zh = lang == "zh"
    rows = (
        [("选拔集", "selection_half"), ("确认集", "confirmation_half"), ("选拔集，更严数据规则", "selection_strict"), ("确认集，更严数据规则", "confirmation_strict")]
        if zh
        else [("Selection half", "selection_half"), ("Confirmation half", "confirmation_half"), ("Selection (strict split)", "selection_strict"), ("Confirmation (strict split)", "confirmation_strict")]
    )
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.1), sharey=True, gridspec_kw=dict(wspace=0.10))
    for ax, b, sub in zip(axes, ("0.005", "0.001"), ("误报预算 0.5%", "误报预算 0.1%") if zh else ("0.5% FPR budget", "0.1% FPR budget")):
        for y, (_, k) in enumerate(rows):
            for side, name, color in ((-0.17, f"cnn:{CNN}", WARM), (0.17, next(n for n in r["champion_minus"][k] if n.startswith("student")), GREEN)):
                v = r["champion_minus"][k][name]["by_budget"][b]
                low, high = v["ci95"]
                sure = low > 0
                ax.plot([low, high], [y + side] * 2, color=color, lw=2.8, solid_capstyle="round", alpha=0.85 if sure else 0.40, zorder=3)
                ax.scatter(v["delta"], y + side, s=60, color=color, facecolor=color if sure else "#ffffff", lw=1.8, zorder=4)
                ax.annotate(f"{v['delta']:+.1f}".replace("-", "−"), (high, y + side), xytext=(6, 0), textcoords="offset points", va="center", color=color, fontweight="bold", fontsize=9.2)
        ax.set(xlim=(-3.5, 38) if b == "0.001" else (-3.5, 9.5), xlabel="封顶分差值：k2 减对手" if zh else "Capped score delta: k2 − rival")
        ax.set_title(sub, loc="left", fontsize=11.0)
        style_axes(ax, grid_axis="x", zero_x=True)
    axes[0].set_yticks(range(4), [t for t, _ in rows])
    axes[0].set_ylim(3.55, -0.65)
    dot = lambda c, face, lbl: Line2D([], [], marker="o", ls="", color=c, mfc=face, mew=1.8, ms=7, label=lbl)
    axes[1].legend(
        handles=[
            dot(WARM, WARM, "减 CNN j2" if zh else "k2 − CNN j2"),
            dot(GREEN, GREEN, "减 Student（严规则用 a3）" if zh else "k2 − Student (a3 on strict)"),
            dot(GREY, "#ffffff", "空心：区间含 0（不确定）" if zh else "Hollow: 95% CI crosses 0"),
        ],
        frameon=False,
        loc="center right",
    )
    title = "Transformer k2 相对 CNN 与 Student 的置信区间（全考法与双预算）" if zh else "Transformer k2 vs CNN & Student: 95% confidence intervals across exams and FPR budgets"
    fig.suptitle(title, x=0.06, ha="left", y=1.03, fontsize=12.8, fontweight="bold")
    save(fig, "04-gain", lang, title)


def trials(d, _, lang: str) -> None:
    zh = lang == "zh"
    groups = GROUPS_ZH if zh else GROUPS_EN
    names = [n for _, g in groups for n in g]
    color_map = COLOR_ZH if zh else COLOR_EN
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 12.0), sharey=True, gridspec_kw=dict(wspace=0.08))
    specs = (
        (("score", "综合分", (54, 96)), ("capped", "封顶分（换擂主看它）", (67, 96)))
        if zh
        else (("score", "Overall score", (54, 96)), ("capped", "Capped at 10 (selection metric)", (67, 96)))
    )
    for ax, (key, xl, span) in zip(axes, specs):
        best = [v[key] for v in d["runs"][TOP].values()]
        ax.axvspan(min(best), max(best), color=BLUE_SOFT, alpha=0.85, lw=0, zorder=0)
        ax.axvline(np.mean(best), color=BLUE, lw=1.2, zorder=1)
        for n in OTHERS:
            ax.axvline(mean(d, n, key), color=color_map[n][0], lw=1.2, ls="--", zorder=1)
        for y, n in enumerate(names):
            v = [s[key] for s in d["runs"][n].values()]
            color = BLUE if n == TOP else SUBINK
            if len(v) > 1:
                ax.scatter(v, [y] * len(v), s=18, color=color, alpha=0.40, lw=0, zorder=2)
            ax.scatter(np.mean(v), y, s=50, color=color, marker="D" if len(v) > 1 else "o", facecolor=color if len(v) > 1 else "#ffffff", lw=1.5, zorder=3)
        for edge in np.cumsum([len(g) for _, g in groups])[:-1]:
            ax.axhline(edge - 0.5, color=SPINE, lw=0.9)
        ax.set(xlabel=xl, xlim=span)
        style_axes(ax, grid_axis="x")
    y = 0
    for grp_title, g in groups:
        axes[0].text(0.32 if y == 0 else 0.015, y - 0.25, grp_title, transform=axes[0].get_yaxis_transform(), fontsize=9.8, fontweight="bold", va="top", color=INK)
        y += len(g)
    axes[0].set_yticks(range(len(names)), names, fontsize=8.8)
    axes[0].set_ylim(len(names) - 0.5, -0.6)
    line = lambda c, lbl, **k: Line2D([], [], color=c, label=lbl, **k)
    axes[1].legend(
        handles=[
            line(SUBINK, "3 种子均值（小点为单种子）" if zh else "3-seed mean (dots = seeds)", marker="D", ls="", ms=6),
            line(SUBINK, "仅种子 1" if zh else "Seed 1 only", marker="o", ls="", mfc="#ffffff", mew=1.4, ms=6),
            line(BLUE, "擂主 k2" if zh else "Champion k2", lw=2),
            line(WARM, "CNN j2", lw=2, ls="--"),
            line(GREEN, "Student t2", lw=2, ls="--"),
        ],
        loc="lower left",
        frameon=True,
        facecolor="#ffffff",
        edgecolor=SPINE,
    )
    title = "Transformer 路径的全部 52 个做法总览" if zh else "All 52 Transformer path recipes: overall and capped scores"
    fig.suptitle(title, x=0.06, ha="left", y=0.915, fontsize=13.2, fontweight="bold")
    save(fig, "05-all-trials", lang, title)


def main():
    if "--recompute" in sys.argv:
        try:
            from transformer import OUT
            if (OUT / "runs").exists():
                NUMBERS.write_text(json.dumps(numbers(), indent=1, ensure_ascii=False) + "\n")
        except ImportError:
            pass
    langs = [a for a in sys.argv[1:] if a in ("en", "zh")] or ["en", "zh"]
    d, r = json.loads(NUMBERS.read_text()), json.loads(REPORT.read_text())
    for lang in langs:
        configure(lang)
        for draw in (ladder, padding, length, gain, trials):
            draw(d, r, lang)


if __name__ == "__main__":
    main()
