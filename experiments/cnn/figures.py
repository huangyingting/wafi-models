"""Charts of `docs/09-cnn-path.md`.

    uv run --no-sync --with matplotlib python experiments/cnn/figures.py

Works like the Student path's `figures.py`: numbers come from the stored scores when they exist and go to
`reports/waf_attack_cnn_figures_v1.json`. The confirmation half, the external suites, the WAF and CPU come from the path report.
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE.parent / "student")]
spec = importlib.util.spec_from_file_location("student_figures", HERE.parent / "student/figures.py")
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
plt, label_bars = base.plt, base.label_bars
OLD, NEW, WARM, PALE, INK, LABELS = base.OLD, base.NEW, base.WARM, base.PALE, base.INK, base.LABELS
GREY, GREEN = "#57606a", "#1a7f37"

ASSETS = ROOT / "docs/assets/cnn-path"
REPORT = ROOT / "reports/waf_attack_cnn_path_v1.json"
NUMBERS = ROOT / "reports/waf_attack_cnn_figures_v1.json"
CHAMPION = json.loads((HERE / "champion.json").read_text())["name"]
STUDENT = "a3_freq"
GROUPS = [
    ("起点和擂主", ["n0_start", "n1_feed", "j2_shape_slide"]),
    ("直接读字节", ["c1_native", "c3_native_dense", "c2_native_fold", "c5_byte_long", "c4_pretrained", "h2_bytes", "k2_bytes"]),
    ("每个位置各自判断", ["g1_local", "g3_local_whole", "g2_local_bag", "h6_whole"]),
    ("格子、位置、折叠", ["i4_noplace", "i5_slideplace", "h1_slide", "h5_shape", "q1_nolocal", "q2_shape_slideplace", "q3_shape_noplace"]),
    ("训练数据", ["h4_source", "i3_holes", "h3_splice", "i1_splice_even", "i2_slide_splice", "j1_all", "j3_all_holes"]),
    ("解码内容和容量", ["j4_views", "l3_limit1024", "l1_w80", "l2_w80_diff", "m3_w64l4", "m4_case", "l4_w80_splice", "l5_w80_holes", "l6_w80_class",
                 "m1_spot_splice", "m2_spot"]),
    ("训练方法", ["i6_epochs", "i7_drop", "k1_pretrained", "n1_ema", "n2_lr", "n3_epochs", "n4_aux"]),
    ("语法标签", ["o1_syntax", "o2_syntax1", "p1_syntax", "p2_syntax_lr", "p3_syntax2", "p4_j2_syntax", "r1_holes", "r2_w80", "r3_splice",
             "r4_epochs"]),
]


def numbers():
    from cnn import OUT
    from common import OUT as SHARED
    from lib import BUDGETS, Referee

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
    doc = dict(model_family="waf_attack", artifact="cnn_figures", version=1, dataset_snapshot_id="20261231_v3.4", classes=names, champion=CHAMPION,
               note="Computed from the stored scores of the selection half and the source holdout. Rates are percentages.")
    doc["runs"] = {}
    for name, seeds in runs.items():
        doc["runs"][name] = {}
        for s, x in seeds.items():
            plain, capped = referee.figures(x, None), referee.figures(x, 10)
            doc["runs"][name][s] = dict(score=plain["score"], capped=capped["score"], **{
                str(b): {k: plain[str(b)][k] for k in ("select_macro", "holdout_macro", "long_miss", "hold_long_miss", "long_benign_alarm", "alarm")}
                for b in BUDGETS})

    avg = lambda rows: np.mean(rows, 0).round(2).tolist()
    bins = [(h["target"] > lo) & (h["target"] <= hi) for lo, hi in zip(base.EDGES, base.EDGES[1:])]
    shown = [n for n in (STUDENT, "n1_feed", CHAMPION) if n in runs]
    doc["length"] = dict(bins=base.BINS, count=[int(b.sum()) for b in bins])
    doc["class"], doc["source"], hits = {}, {}, {}
    for n in shown:
        hits[n] = [referee.hits(x, 0.005, None)[:2] for x in runs[n].values()]
        doc["length"][n] = avg([[100 * (~hold[b]).mean() for b in bins] for _, hold in hits[n]])
        doc["class"][n] = dict(selection=avg([100 * referee.weight[0].T @ seen for seen, _ in hits[n]]),
                               holdout=avg([100 * referee.weight[1].T @ hold for _, hold in hits[n]]))
        doc["source"][n] = {str(s): round(100 * float(np.mean([hold[h["source"] == s].mean() for _, hold in hits[n]])), 1) for s in np.unique(h["source"])}
    doc["source_count"] = {str(s): int((h["source"] == s).sum()) for s in np.unique(h["source"])}
    a, b = (np.mean([hold for _, hold in hits[n]], 0) for n in (STUDENT, CHAMPION))
    weight = referee.weight[1].mean(1)
    doc["lost"] = {k: round(float(100 * (weight * v).sum()), 2) for k, v in (("student", 1 - a), (CHAMPION, 1 - b), ("both", (1 - a) * (1 - b)))}

    rates = np.geomspace(2e-4, 5e-2, 40)
    doc["curve"] = dict(alarm=(100 * rates).round(4).tolist())
    for n in (STUDENT, CHAMPION):
        rows = np.array([[[100 * (w.T @ x).mean() for w, x in zip(referee.weight, referee.hits(run, r, None))] for r in rates] for run in runs[n].values()])
        doc["curve"][n] = {k: dict(mean=rows[:, :, i].mean(0).round(2).tolist(), low=rows[:, :, i].min(0).round(2).tolist(),
                                   high=rows[:, :, i].max(0).round(2).tolist()) for i, k in enumerate(("selection", "holdout"))}
    return doc


def save(fig, name):
    fig.savefig(ASSETS / f"{name}.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def mean(d, name, *keys, seeds=None):
    rows = [v for s, v in d["runs"][name].items() if seeds is None or s in seeds]
    for k in keys:
        rows = [r[k] for r in rows]
    return float(np.mean(rows))


def dots(ax, d, names, at, key):
    for x, n in zip(at, names):
        each = [r[key] for r in d["runs"][n].values()]
        ax.scatter([x] * len(each), each, s=16, color=INK, edgecolor="white", lw=0.6, zorder=4)


def ladder(d, _):
    steps = [("n0_start", "n0 起点\n每条正常请求\n抽 1 个字段"), ("n1_feed", "n1 = n0 +\nStudent 的\n正常样本喂法"),
             ("g2_local_bag", "g2 = n1 +\n每个位置\n各自判断"), ("j2_shape_slide", "j2 = g2 + 折叠\n+ 格子随机对齐\n+ 去掉位置")]
    fig, ax = plt.subplots(figsize=(9.2, 4.4))
    ax.set_ylim(0, 108)
    at = np.arange(len(steps))
    label_bars(ax, ax.bar(at - 0.2, [mean(d, n, "score") for n, _ in steps], 0.38, color=NEW), weight="bold")
    label_bars(ax, ax.bar(at + 0.2, [mean(d, n, "capped") for n, _ in steps], 0.38, color="white", edgecolor=INK, hatch="///", lw=0.8), color=GREY)
    for side, key in ((-0.2, "score"), (0.2, "capped")):
        dots(ax, d, [n for n, _ in steps], at + side, key)
    ax.plot([-0.5, len(steps) - 0.5], [mean(d, STUDENT, "score")] * 2, color=WARM, ls="--", lw=1.2)
    ax.text(len(steps) - 0.45, mean(d, STUDENT, "score"), "Student a3\n综合分", color=WARM, va="center", fontsize=9)
    ax.set_xlim(-0.6, len(steps) + 0.15)
    ax.set_xticks(at, [t for _, t in steps])
    ax.set_ylabel("分数")
    ax.set_title("CNN 一步步怎么涨上来的（3 个种子平均，黑点是每个种子）")
    patch = base.matplotlib.patches.Patch
    ax.legend([patch(color=NEW), patch(facecolor="white", edgecolor=INK, hatch="///")], ["综合分", "封顶 10（换擂主看它）"], loc="upper left", ncols=2,
              frameon=False, fontsize=9)
    save(fig, "01-ladder")


def grid(d, _):
    rows = [("g2_local_bag", "g2\n都不加"), ("i4_noplace", "i4\n去位置"), ("i5_slideplace", "i5\n错开"), ("h5_shape", "h5\n折叠"), ("h1_slide", "h1\n错开+去位置"),
            ("q2_shape_slideplace", "q2\n折叠+错开"), ("q3_shape_noplace", "q3\n折叠+去位置"), ("j2_shape_slide", "j2\n三个一起")]
    names = [n for n, _ in rows]
    value = [mean(d, n, "capped") for n in names]
    fig, ax = plt.subplots(figsize=(9.6, 4.2))
    ax.set_ylim(91, 95)
    ax.bar(range(len(rows)), value, 0.62, color=[OLD] + [PALE] * (len(rows) - 2) + [NEW])
    dots(ax, d, names, range(len(rows)), "capped")
    for x, n in enumerate(names):
        top = max(r["capped"] for r in d["runs"][n].values())
        ax.text(x, top + 0.1, f"{value[x]:.1f}", ha="center", weight="bold")
    ax.axhline(value[0], color=GREY, ls="--", lw=1, zorder=0)
    ax.set_xticks(range(len(rows)), [t for _, t in rows])
    ax.set(ylabel="封顶分（纵轴从 91 起）", title="折叠、格子错开、去位置：3 个种子平均，黑点是每个种子")
    save(fig, "02-grid")


def tradeoff(d, _):
    fig, ax = plt.subplots(figsize=(8.8, 5))
    ax.axvspan(0.03, 0.19, color="#fbe9dc", lw=0)
    ax.text(0.115, 51.5, "误报超出上限（0.03%）", color=WARM, ha="center")
    text = dict(n1_feed="n1", j2_shape_slide="j2", j4_views="j4", h3_splice="h3", i1_splice_even="i1", i2_slide_splice="i2", j1_all="j1", j3_all_holes="j3",
                m1_spot_splice="m1", l4_w80_splice="l4", l1_w80="l1", l5_w80_holes="l5", o2_syntax1="o2", p1_syntax="p1", m2_spot="m2", g2_local_bag="g2", r3_splice="r3",
                r4_epochs="r4")
    embed = {"h3_splice", "i1_splice_even", "i2_slide_splice", "j1_all", "j3_all_holes", "m1_spot_splice", "l4_w80_splice", "r3_splice"}
    for n, name in text.items():
        if n not in d["runs"]:
            continue
        x, y = mean(d, n, "0.005", "long_benign_alarm"), mean(d, n, "0.005", "hold_long_miss")
        ax.scatter(x, y, s=60, color=NEW if n == CHAMPION else WARM if n in embed else GREY, zorder=3)
        ax.annotate(name, (x, y), xytext=(6, 4), textcoords="offset points", fontsize=9)
    x, y = mean(d, STUDENT, "0.005", "long_benign_alarm"), mean(d, STUDENT, "0.005", "hold_long_miss")
    ax.scatter(x, y, s=70, marker="D", color=GREEN, zorder=3)
    ax.annotate("Student a3", (x, y), xytext=(6, 4), textcoords="offset points", fontsize=9, color=GREEN)
    dot = lambda c, m="o": plt.Line2D([], [], marker=m, ls="", color=c)
    ax.legend([dot(NEW), dot(WARM), dot(GREY)], ["擂主", "训练时把攻击嵌进长正常内容", "其他做法"], loc="lower left", frameon=False)
    ax.set(xlim=(-0.005, 0.185), ylim=(25, 53), xlabel="长字段正常请求被误报 %（误报预算 0.5%）", ylabel="留出来源长字段漏检 %",
           title="嵌入长内容能少漏，但误报也跟着涨")
    ax.grid(color="#eaeef2")
    save(fig, "03-long-tradeoff")


def length(d, _):
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    names = [n for n in (STUDENT, "n1_feed", CHAMPION) if n in d["length"]]
    wide = 0.8 / len(names)
    at = np.arange(6)
    ax.set_ylim(0, 60)
    for k, (n, color) in enumerate(zip(names, (GREEN, PALE, NEW))):
        label_bars(ax, ax.bar(at + (k - (len(names) - 1) / 2) * wide, d["length"][n], wide * 0.94, color=color,
                              label={STUDENT: "Student a3", "n1_feed": "n1", CHAMPION: f"擂主 {CHAMPION.split('_')[0]}"}[n]), fmt="{:.0f}")
    ax.set_xticks(at, [f"{b}\n{c} 条" for b, c in zip(d["length"]["bins"], d["length"]["count"])])
    ax.set(xlabel="攻击字段的长度（字节）", ylabel="漏检 %", title="留出来源，误报 0.5%：短字段少漏了，长字段仍漏接近一半")
    ax.legend(frameon=False, loc="upper left")
    save(fig, "04-length")


def cpu(d, r):
    ratio = r["cpu_ms"]["ratio_to_start"]
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    ax.axvspan(1.5, 2.8, color="#fbe9dc", lw=0)
    ax.text(2.15, 95, "超出上限（1.5 倍）", color=WARM, ha="center")
    for n, (_, p95) in ratio.items():
        if n not in d["runs"]:
            continue
        y = mean(d, n, "capped")
        ax.scatter(p95, y, s=70, color=NEW if n == CHAMPION else GREEN if n == STUDENT else GREY, zorder=3)
        offset = {"l3_limit1024": (-14, -12), "n1_feed": (-10, 8), "p1_syntax": (-4, 8)}.get(n, (6, 4))
        label = "Student a3" if n == STUDENT else n.split("_")[0] + ("" if len(d["runs"][n]) > 1 else "*")
        ax.annotate(label, (p95, y), xytext=offset, textcoords="offset points", fontsize=9)
    ax.set(xlim=(0.2, 2.8), ylim=(77, 96.5), xlabel="CPU P95，相对起点 n0 的倍数（带 * 的只有种子 1）", ylabel="封顶分", title="分数和 CPU")
    ax.grid(color="#eaeef2")
    save(fig, "05-cpu")


def trials(d, _):
    groups = [(t, [n for n in g if n in d["runs"]]) for t, g in GROUPS]
    names = [n for _, g in groups for n in g]
    fig, axes = plt.subplots(1, 2, figsize=(11, 13), sharey=True)
    for k, (ax, title) in enumerate(zip(axes, ("综合分", "封顶 10（换擂主看它）"))):
        key = ("score", "capped")[k]
        best = [v[key] for v in d["runs"][CHAMPION].values()]
        ax.axvspan(min(best), max(best), color=PALE, alpha=0.45, lw=0)
        ax.axvline(np.mean(best), color=NEW, lw=1)
        ax.axvline(mean(d, STUDENT, key), color=GREEN, lw=1, ls="--")
        for y, n in enumerate(names):
            v = [s[key] for s in d["runs"][n].values()]
            color = NEW if n == CHAMPION else GREY
            if len(v) > 1:
                ax.scatter(v, [y] * len(v), s=16, color=color, alpha=0.45, lw=0)
            ax.scatter(np.mean(v), y, s=48, color=color, marker="D" if len(v) > 1 else "o", facecolor=color if len(v) > 1 else "white", lw=1.4)
        for edge in np.cumsum([len(g) for _, g in groups])[:-1]:
            ax.axhline(edge - 0.5, color="#d0d7de", lw=0.8)
        ax.set(xlabel=title, xlim=(38, 96) if k == 0 else (76, 96))
        ax.grid(axis="x", color="#eaeef2")
    y = 0
    for title, g in groups:
        axes[0].text(0.015, y - 0.3, title, transform=axes[0].get_yaxis_transform(), fontsize=10, weight="bold", va="top")
        y += len(g)
    axes[0].set_yticks(range(len(names)), names, fontsize=9)
    axes[0].set_ylim(len(names) - 0.5, -0.6)
    handles = [plt.Line2D([], [], marker="D", ls="", color=GREY), plt.Line2D([], [], marker="o", ls="", color=GREY, markerfacecolor="white"),
               plt.Line2D([], [], color=NEW), plt.Line2D([], [], color=GREEN, ls="--")]
    axes[1].legend(handles, ["3 个种子平均（小点是每个种子）", "只有种子 1", f"擂主 {CHAMPION.split('_')[0]}", "Student a3"], loc="lower left", fontsize=9)
    fig.suptitle("CNN 路径的全部做法", y=0.9)
    save(fig, "06-all-trials")


def classes(d, _):
    order = np.argsort(d["class"][CHAMPION]["holdout"])
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 5), sharey=True)
    for ax, k, title in zip(axes, ("selection", "holdout"), ("选拔集", "留出来源")):
        for y, i in enumerate(order):
            a, b = d["class"][STUDENT][k][i], d["class"][CHAMPION][k][i]
            ax.plot([a, b], [y, y], color="#d0d7de", lw=3, zorder=1)
            ax.scatter(a, y, color=GREEN, s=42, zorder=2)
            ax.scatter(b, y, color=NEW, s=42, zorder=3)
            (low, c1), (high, c2) = sorted([(a, GREEN), (b, NEW)])
            ax.text(high + 0.9, y, f"{high:.0f}", va="center", color=c2, fontsize=9)
            ax.text(low - 0.9, y, f"{low:.0f}", va="center", ha="right", color=c1, fontsize=9)
        ax.set(xlim=(62, 104), xlabel="检出率 %（误报 0.5%）", title=title)
        ax.grid(axis="x", color="#eaeef2")
    axes[0].set_yticks(range(13), [LABELS[d["classes"][i]] for i in order])
    dots = [plt.Line2D([], [], marker="o", ls="", color=c) for c in (GREEN, NEW)]
    axes[0].legend(dots, ["Student a3", f"擂主 {CHAMPION.split('_')[0]}"], frameon=False, loc="lower left")
    save(fig, "07-classes")


def curve(d, _):
    c = d["curve"]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.3), sharey=True)
    for ax, k, title in zip(axes, ("selection", "holdout"), ("选拔集", "留出来源（训练时没见过这些来源的攻击）")):
        for n, color, name in ((CHAMPION, NEW, f"擂主 {CHAMPION.split('_')[0]}"), (STUDENT, GREEN, "Student a3")):
            ax.plot(c["alarm"], c[n][k]["mean"], color=color, lw=2.2, label=name)
            ax.fill_between(c["alarm"], c[n][k]["low"], c[n][k]["high"], color=color, alpha=0.15, lw=0)
        for b in (0.1, 0.5):
            ax.axvline(b, color=WARM, ls="--", lw=1)
        ax.set_xscale("log")
        ax.set_xticks([0.02, 0.1, 0.5, 1, 5], ["0.02%", "0.1%", "0.5%", "1%", "5%"])
        ax.minorticks_off()
        ax.set(ylim=(60, 101), xlabel="允许的误报率（按整条正常请求）", title=title)
        ax.grid(axis="y", color="#eaeef2")
        ax.legend(frameon=False, loc="lower right")
    axes[0].set_ylabel("13 类平均检出率 %")
    save(fig, "08-detection-curve")


def exams(_, r):
    rows = [("选拔集", "selection_half"), ("确认集\n（只看一次）", "confirmation_half"), ("选拔集\n更严数据规则", "selection_strict"), ("确认集\n更严数据规则", "confirmation_strict")]
    rows = [(t, k) for t, k in rows if k in r["exams"]]
    fig, ax = plt.subplots(figsize=(8, 4.1))
    ax.set_ylim(0, 105)
    at = np.arange(len(rows))
    for k, (n, color, name) in enumerate((("n0_start", OLD, "起点 n0"), (STUDENT, GREEN, "Student a3"), (CHAMPION, NEW, f"擂主 {CHAMPION.split('_')[0]}"))):
        label_bars(ax, ax.bar(at + (k - 1) * 0.27, [r["exams"][e][n] for _, e in rows], 0.25, color=color, label=name))
    ax.set_xticks(at, [t for t, _ in rows])
    ax.set(ylabel="综合分（3 个种子平均）", title="换一份考卷，结论是否还成立")
    ax.legend(frameon=False, ncols=3, loc="upper right", fontsize=9)
    save(fig, "09-exams")


def external(_, r):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, suite, title in zip(axes, ("blazehttp", "httpparams"), ("BlazeHTTP", "HttpParams")):
        x = r["external"][suite]
        a3, top = x[f"{STUDENT} 0.001"], x[f"{CHAMPION} 0.001"]
        rows = [("只用 a3", a3[0], a3[1], GREEN), ("只用擂主", top[0], top[1], NEW), ("只用\nCRS+语义引擎", *x["waf"], GREY), ("引擎 + a3", a3[2], a3[3], GREEN),
                ("引擎 + 擂主", top[2], top[3], NEW)]
        ax.set_ylim(0, 112)
        label_bars(ax, ax.bar(range(5), [v for _, v, _, _ in rows], 0.64, color=[c for *_, c in rows]), weight="bold")
        for i, (_, _, alarm, _) in enumerate(rows):
            ax.text(i, 4, f"误报\n{alarm:.2f}%", ha="center", color="white", fontsize=9)
        ax.set_xticks(range(5), [t for t, *_ in rows], fontsize=9)
        ax.set_title(title)
    axes[0].set_ylabel("检出率 %")
    fig.suptitle("外部套件（误报预算 0.1%）", y=1.01, fontsize=13)
    save(fig, "10-external")


def gain(_, r):
    """Champion minus Student with its interval, on every exam and budget."""
    g = r["gain_on_student_capped_10"]
    rows = [("选拔集", "selection_half"), ("确认集", "confirmation_half"), ("选拔集，更严数据规则", "selection_strict"), ("确认集，更严数据规则", "confirmation_strict")]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.4), sharey=True)
    for ax, b, title in zip(axes, ("0.005", "0.001"), ("误报预算 0.5%", "误报预算 0.1%")):
        for y, (_, k) in enumerate(rows):
            v = g[k]["by_budget"][b]
            low, high = v["ci95"]
            color = NEW if low > 0 else GREY
            ax.plot([low, high], [y, y], color=color, lw=3, solid_capstyle="round", alpha=0.45)
            ax.scatter(v["delta"], y, s=60, color=color, zorder=3)
            ax.annotate(f"{v['delta']:+.1f}", (v["delta"], y), xytext=(0, 8), textcoords="offset points", ha="center", color=color, weight="bold")
        ax.axvline(0, color=INK, lw=1)
        ax.set(xlim=(-18, 10), xlabel="封顶分差距：擂主减 Student", title=title)
        ax.grid(axis="x", color="#eaeef2")
    axes[0].set_yticks(range(4), [t for t, _ in rows])
    axes[0].set_ylim(3.5, -0.6)
    dots = [plt.Line2D([], [], marker="o", color=c) for c in (NEW, GREY)]
    axes[0].legend(dots, ["95% 区间全部大于 0", "区间包含 0，不能确定"], frameon=False, loc="lower left", fontsize=9)
    save(fig, "11-gain")


def with_waf(_, r):
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4))
    for ax, k, title in zip(axes, ("selection_half", "confirmation_half"), ("选拔集", "确认集")):
        w = r["with_waf"][k]
        rows = [("只用\nCRS+语义引擎", w["waf_missed"], GREY)] + [(t, w[f"{n} 0.005"][0], c) for t, n, c in (("引擎 +\nStudent a3", STUDENT, GREEN), ("引擎 +\n擂主", CHAMPION, NEW))]
        label_bars(ax, ax.bar(range(3), [v for _, v, _ in rows], 0.6, color=[c for *_, c in rows]), fmt="{:.0f}", weight="bold")
        ax.set_xticks(range(3), [t for t, *_ in rows])
        ax.set(ylim=(0, 400), title=f"{title}，共 {w['attacks']:,} 条攻击")
    axes[0].set_ylabel("仍然漏掉的攻击（条）")
    fig.suptitle("和现有引擎一起用，还漏多少（模型的误报预算 0.5%）", y=1.02, fontsize=13)
    save(fig, "12-with-waf")


def main():
    base.font_manager.fontManager.addfont(base.FONT)
    plt.rcParams.update({"font.family": base.font_manager.FontProperties(fname=base.FONT).get_name(), "axes.unicode_minus": False, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#8c959f", "text.color": INK, "axes.axisbelow": True, "font.size": 10.5, "axes.titlesize": 12})
    from cnn import OUT
    if (OUT / "runs").exists():
        NUMBERS.write_text(json.dumps(numbers(), indent=1, ensure_ascii=False) + "\n")
    d = json.loads(NUMBERS.read_text())
    r = json.loads(REPORT.read_text()) if REPORT.exists() else None
    ASSETS.mkdir(parents=True, exist_ok=True)
    for draw in (ladder, grid, tradeoff, length, trials, classes, curve, *((cpu, exams, external, gain, with_waf) if r else ())):
        draw(d, r)
        print(draw.__name__, flush=True)


if __name__ == "__main__":
    main()
