"""Charts of `docs/10-transformer-path.md`.

    uv run --no-sync --with matplotlib python experiments/transformer/figures.py

Numbers come from the stored scores when they exist and go to `reports/waf_attack_transformer_figures_v1.json`. The confirmation
half comes from the path report. Helpers are those of `experiments/cnn/figures.py`.
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE.parent / "student")]
spec = importlib.util.spec_from_file_location("cnn_figures", HERE.parent / "cnn/figures.py")
cnn = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cnn)
base, plt, label_bars, mean, dots = cnn.base, cnn.plt, cnn.label_bars, cnn.mean, cnn.dots
OLD, NEW, WARM, PALE, INK, GREY, GREEN = cnn.OLD, cnn.NEW, cnn.WARM, cnn.PALE, cnn.INK, cnn.GREY, cnn.GREEN

ASSETS = cnn.ASSETS = ROOT / "docs/assets/transformer-path"
REPORT = ROOT / "reports/waf_attack_transformer_path_v1.json"
NUMBERS = ROOT / "reports/waf_attack_transformer_figures_v1.json"
TOP, BEFORE = json.loads((HERE / "champion.json").read_text())["name"], "g1_mix"
STUDENT, CNN = "t2_pad3", "j2_shape_slide"
OTHERS = {STUDENT: "student", CNN: "cnn"}
COLOR = {STUDENT: (GREEN, "Student t2"), CNN: (WARM, "CNN j2"), BEFORE: (PALE, "g1（换擂主之前）"), TOP: (NEW, "Transformer k2")}
KINDS = [("real", "真实长文本\n（k2、t2 练过）"), ("words", "随机单词\n（t2 练过）"), ("form", "表单\n（t2 练过）"), ("run", "重复字符\n（t2 练过）"),
         ("letters", "随机字母\n（都没练过）"), ("json", "随机 JSON\n（都没练过）")]
GROUPS = [
    ("起点和擂主", ["t0_start", "t3_fold", "d1_long6", "g1_mix", "k2_splicehard"]),
    ("喂法、位置、字节输入", ["t1_feed", "t2_rope", "t8_bias", "t6_cell", "t7_both"]),
    ("训练 3 轮时试的单项", ["d2_more", "d3_views", "d4_wide", "d6_syntax", "d7_hosted", "f2_attack2"]),
    ("训练更久", ["e1_both6", "e2_both10", "e3_views6", "e4_mix6", "f1_pre6", "f3_splice6"]),
    ("先卷积后注意力", ["g2_mixviews", "g3_hard", "g4_lr2", "g5_drop", "g6_lrhalf", "h1_premix", "i1_lr2", "i2_pre", "i4_prelr2", "i5_both", "j1_pre128", "k4_pre10",
                 "k5_prelong"]),
    ("填充训练", ["i3_splice", "k1_splicelong", "k3_splicelonghard", "l1_pad1", "l2_pad3", "l3_pad6", "l4_pad3plain", "m1_pad1plain2", "m2_pad1plain1",
              "m3_pad1longplain2"]),
    ("从擂主去掉一项", ["x1_noinit", "x2_nosplice", "x3_nohard"]),
    ("擂主加层、加头", ["n1_l3", "n2_l4", "n3_h8", "n4_l4h8"]),
]


def numbers():
    sys.path.insert(0, str(HERE))  # the other paths have a close.py too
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

    runs = {n: load(f"{path}:{n}") for n, path in OTHERS.items()} | {n: load(n) for _, g in GROUPS for n in g}
    doc = dict(model_family="waf_attack", artifact="transformer_figures", version=1, dataset_snapshot_id="20261231_v3.4",
               classes=json.loads((SHARED / "data.json").read_text())["classes"], champion=TOP,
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
    sources = np.unique(h["source"])
    doc["length"] = dict(bins=base.BINS, count=[int(b.sum()) for b in bins])
    doc["class_count"] = dict(selection=(referee.weight[0] > 0).sum(0).tolist(), holdout=(referee.weight[1] > 0).sum(0).tolist())
    doc["class"], doc["source"], doc["source_count"], missed = {}, {}, {str(s): int((h["source"] == s).sum()) for s in sources}, {}
    for n in COLOR:
        hits = [referee.hits(x, 0.005, None)[:2] for x in runs[n].values()]
        doc["length"][n] = avg([[100 * (~hold[b]).mean() for b in bins] for _, hold in hits])
        doc["class"][n] = dict(selection=avg([100 * referee.weight[0].T @ seen for seen, _ in hits]), holdout=avg([100 * referee.weight[1].T @ hold for _, hold in hits]))
        doc["source"][n] = {str(s): round(100 * float(np.mean([hold[h["source"] == s].mean() for _, hold in hits])), 1) for s in sources}
        missed[n] = 1 - np.mean([hold for _, hold in hits], 0)
    weight = referee.weight[1].mean(1)
    doc["lost"] = {k: round(float(100 * (weight * v).sum()), 2) for k, v in {
        **{n: missed[n] for n in COLOR}, f"{TOP} and {CNN}": missed[TOP] * missed[CNN], f"{TOP} and {STUDENT}": missed[TOP] * missed[STUDENT],
        "all three": missed[TOP] * missed[CNN] * missed[STUDENT]}.items()}
    doc["padding"] = {}
    for n in COLOR:
        m = json.loads((WORK / "hide" / f"{OTHERS.get(n, 'transformer')}.{n}.json").read_text())["mean"]["0.005"]
        doc["padding"][n] = {k: round(float(np.mean([v for name, v in m.items() if name.startswith(f"attack/{k}/")])), 1) for k, _ in KINDS}
    return doc


def ladder(d, _):
    steps = [("t0_start", "t0 起点\n以前的做法"), ("t1_feed", "t1\nStudent 的\n喂法"), ("t3_fold", "t3\n+ 相对位置\n+ 折叠、错开"), ("d1_long6", "d1\n训练 3 轮\n→ 6 轮"),
             ("g1_mix", "g1\n第一层换成\n卷积"), ("k2_splicehard", "k2\n+ 预训练\n+ 嵌入 + 难例")]
    names = [n for n, _ in steps]
    value = [mean(d, n, "capped") for n in names]
    fig, ax = plt.subplots(figsize=(9.6, 4.4))
    ax.set_ylim(64, 98)
    ax.bar(range(len(steps)), value, 0.6, color=[OLD] + [PALE] * (len(steps) - 2) + [NEW])
    dots(ax, d, names, range(len(steps)), "capped")
    for x, n in enumerate(names):
        ax.text(x, max(r["capped"] for r in d["runs"][n].values()) + 0.6, f"{value[x]:.1f}", ha="center", weight="bold",
                bbox=dict(facecolor="white", edgecolor="none", pad=0.8))
    for n, shift in ((CNN, 0.9), (STUDENT, -0.9)):
        color, label = COLOR[n]
        y = mean(d, n, "capped")
        ax.axhline(y, color=color, ls="--", lw=1, zorder=0)
        ax.text(len(steps) - 0.42, y + shift, f"{label} {y:.1f}", color=color, va="center", fontsize=9)
    ax.set_xlim(-0.6, len(steps) + 0.45)
    ax.set_xticks(range(len(steps)), [t for _, t in steps])
    ax.set(ylabel="封顶分（纵轴从 64 起）", title="Transformer 一步步怎么涨上来的（3 个种子平均，黑点是每个种子）")
    cnn.save(fig, "01-ladder")


def padding(d, _):
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.set_ylim(0, 122)
    at = np.arange(len(KINDS))
    for k, n in enumerate(COLOR):
        label_bars(ax, ax.bar(at + (k - 1.5) * 0.21, [d["padding"][n][kind] for kind, _ in KINDS], 0.2, color=COLOR[n][0], label=COLOR[n][1]), fmt="{:.0f}")
    ax.set_xticks(at, [t for _, t in KINDS])
    ax.set(ylabel="还能认出的攻击 %（误报预算 0.5%）", title="同样 2,000 条短攻击，藏进不同的普通内容里（单独放时都能认出约 97%）")
    ax.legend(frameon=False, ncols=4, loc="upper left")
    cnn.save(fig, "02-padding")


def length(d, _):
    fig, ax = plt.subplots(figsize=(9, 4.3))
    ax.set_ylim(0, 62)
    at = np.arange(6)
    shown = [STUDENT, CNN, TOP]
    for k, n in enumerate(shown):
        label_bars(ax, ax.bar(at + (k - 1) * 0.27, d["length"][n], 0.25, color=COLOR[n][0], label=COLOR[n][1]), fmt="{:.0f}")
    ax.set_xticks(at, [f"{b}\n{c} 条" for b, c in zip(d["length"]["bins"], d["length"]["count"])])
    ax.set(xlabel="攻击字段的长度（字节）", ylabel="漏检 %", title="没见过的来源，误报预算 0.5%")
    ax.legend(frameon=False, loc="upper left")
    cnn.save(fig, "03-length")


def gain(_, r):
    rows = [("选拔集", "selection_half"), ("确认集", "confirmation_half"), ("选拔集，更严数据规则", "selection_strict"), ("确认集，更严数据规则", "confirmation_strict")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, b, title in zip(axes, ("0.005", "0.001"), ("误报预算 0.5%", "误报预算 0.1%")):
        for y, (_, k) in enumerate(rows):
            for side, name, color in ((-0.17, f"cnn:{CNN}", WARM), (0.17, next(n for n in r["champion_minus"][k] if n.startswith("student")), GREEN)):
                v = r["champion_minus"][k][name]["by_budget"][b]
                low, high = v["ci95"]
                ax.plot([low, high], [y + side] * 2, color=color, lw=3, solid_capstyle="round", alpha=0.35)
                ax.scatter(v["delta"], y + side, s=50, color=color, zorder=3, facecolor=color if low > 0 else "white", lw=1.6)
                ax.annotate(f"{v['delta']:+.1f}", (high, y + side), xytext=(6, 0), textcoords="offset points", va="center", color=color, weight="bold", fontsize=9)
        ax.axvline(0, color=INK, lw=1)
        ax.set(xlim=(-3, 37) if b == "0.001" else (-3, 9), xlabel="封顶分差距：k2 减对手", title=title)
        ax.grid(axis="x", color="#eaeef2")
    axes[0].set_yticks(range(4), [t for t, _ in rows])
    axes[0].set_ylim(3.5, -0.6)
    dot = lambda c, face: plt.Line2D([], [], marker="o", ls="", color=c, markerfacecolor=face)
    axes[1].legend([dot(WARM, WARM), dot(GREEN, GREEN), dot(GREY, "white")], ["减 CNN j2", "减 Student（更严规则用 a3）", "空心：区间包含 0，不能确定"], frameon=False,
                   loc="center right", fontsize=9)
    cnn.save(fig, "04-gain")


def trials(d, _):
    names = [n for _, g in GROUPS for n in g]
    fig, axes = plt.subplots(1, 2, figsize=(11, 11.5), sharey=True)
    for ax, key, title, span in zip(axes, ("score", "capped"), ("综合分", "封顶分（换擂主看它）"), ((54, 96), (67, 96))):
        best = [v[key] for v in d["runs"][TOP].values()]
        ax.axvspan(min(best), max(best), color=PALE, alpha=0.45, lw=0)
        ax.axvline(np.mean(best), color=NEW, lw=1)
        for n in OTHERS:
            ax.axvline(mean(d, n, key), color=COLOR[n][0], lw=1, ls="--")
        for y, n in enumerate(names):
            v = [s[key] for s in d["runs"][n].values()]
            color = NEW if n == TOP else GREY
            if len(v) > 1:
                ax.scatter(v, [y] * len(v), s=16, color=color, alpha=0.45, lw=0)
            ax.scatter(np.mean(v), y, s=48, color=color, marker="D" if len(v) > 1 else "o", facecolor=color if len(v) > 1 else "white", lw=1.4)
        for edge in np.cumsum([len(g) for _, g in GROUPS])[:-1]:
            ax.axhline(edge - 0.5, color="#d0d7de", lw=0.8)
        ax.set(xlabel=title, xlim=span)
        ax.grid(axis="x", color="#eaeef2")
    y = 0
    for title, g in GROUPS:
        axes[0].text(0.3 if y == 0 else 0.015, y - 0.3, title, transform=axes[0].get_yaxis_transform(), fontsize=10, weight="bold", va="top")
        y += len(g)
    axes[0].set_yticks(range(len(names)), names, fontsize=9)
    axes[0].set_ylim(len(names) - 0.5, -0.6)
    line = lambda c, **k: plt.Line2D([], [], color=c, **k)
    axes[1].legend([line(GREY, marker="D", ls=""), line(GREY, marker="o", ls="", markerfacecolor="white"), line(NEW), line(WARM, ls="--"), line(GREEN, ls="--")],
                   ["3 个种子平均（小点是每个种子）", "只有种子 1", "擂主 k2", "CNN j2", "Student t2"], loc="lower left", fontsize=9)
    fig.suptitle("Transformer 路径的全部做法", y=0.905)
    cnn.save(fig, "05-all-trials")


def main():
    base.font_manager.fontManager.addfont(base.FONT)
    plt.rcParams.update({"font.family": base.font_manager.FontProperties(fname=base.FONT).get_name(), "axes.unicode_minus": False, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#8c959f", "text.color": INK, "axes.axisbelow": True, "font.size": 10.5, "axes.titlesize": 12})
    try:
        from transformer import OUT
        stored = (OUT / "runs").exists()
    except ImportError:
        stored = False
    if stored:
        NUMBERS.write_text(json.dumps(numbers(), indent=1, ensure_ascii=False) + "\n")
    d, r = json.loads(NUMBERS.read_text()), json.loads(REPORT.read_text())
    ASSETS.mkdir(parents=True, exist_ok=True)
    for draw in (ladder, padding, length, gain, trials):
        draw(d, r)
        print(draw.__name__, flush=True)


if __name__ == "__main__":
    main()
