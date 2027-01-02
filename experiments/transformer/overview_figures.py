"""Charts about more than one path, for `docs/10` to `docs/14`.

    uv run --no-sync --with matplotlib python experiments/transformer/overview_figures.py

Reads the reports of this repository only, so the charts can be drawn again without the experiment folder.
"""
import json
import re
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D

from every_run_tables import CHAMPIONS, LABELS, ORDER

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "docs/assets"
FONT = "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"
INK, GREY, OLD, RED = "#24292f", "#57606a", "#9aa3ad", "#cf222e"
GREEN, WARM, BLUE, PURPLE = "#1a7f37", "#d9730d", "#1f6feb", "#8250df"
PATHS = {"student": ("Student", GREEN), "cnn": ("CNN", WARM), "transformer": ("Transformer", BLUE)}
FINAL = {"student:t2_pad3": ("Student", GREEN), "cnn:u1_k2data": ("CNN", WARM), "k2_splicehard": ("Transformer", BLUE)}
LOW, HIGH = "0.001", "0.005"

read = lambda name: json.loads((ROOT / f"reports/waf_attack_{name}_v1.json").read_text())
signed = lambda v, d=2: f"{v:+.{d}f}".replace("-", "−")
span = lambda ci, d=2: f"[{ci[0]:.{d}f}, {ci[1]:.{d}f}]".replace("-", "−")


class Reports:
    def __init__(self):
        self.every, self.final, self.transformer = read("every_run"), read("final"), read("transformer_path")
        self.runs = {(r["path"], r["name"]): r for r in self.every["runs"] if r["judged"] == "as is"}
        self.moved = {(r["path"], r["name"]): r for r in self.every["runs"] if r["judged"] != "as is"}

    def capped(self, path, name):
        return self.runs[path, name]["mean"]["caps"]["10"]

    def worst(self, path, name):
        return self.runs[path, name]["hidden_in_padding"][HIGH]["worst"]


def save(fig, name):
    file = ASSETS / f"{name}.png"
    file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(file, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(file.relative_to(ROOT), flush=True)


def interval(ax, x, y, ci, color, sure=None, seeds=3, size=8):
    """A filled mark means that the interval leaves out 0."""
    sure = ci[0] > 0 or ci[1] < 0 if sure is None else sure
    ax.plot(ci, [y, y], color=color, lw=2.2, solid_capstyle="round", alpha=1 if sure else 0.55, zorder=3)
    ax.plot(x, y, "o" if seeds > 1 else "D", ms=size if seeds > 1 else size - 1.5, mfc=color if sure else "white", mec=color, mew=1.8, zorder=4)


def climb(d):
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 5), sharey=True, gridspec_kw=dict(wspace=0.06))
    notes = dict(
        student={"s0_start": "起点", "a3_freq": "换正常样本的喂法", "t2_pad3": "加填充样本"},
        cnn={"n0_start": "起点", "n1_feed": "照搬 Student 的喂法", "j2_shape_slide": "折叠 + 格子错开", "u1_k2data": "加填充样本"},
        transformer={"t0_start": "起点", "t3_fold": "照搬喂法和折叠", "d1_long6": "训练 6 轮", "g1_mix": "先卷积后注意力", "k2_splicehard": "加填充样本"})
    for ax, (path, (label, color)) in zip(axes, PATHS.items()):
        place = lambda n: next(i for i, k in sorted(enumerate(ORDER[path]), key=lambda x: -len(x[1])) if n.startswith(k))
        names = sorted((n for p, n in d.runs if p == path and n != "r1_request_b"), key=lambda n: (place(n), int(re.search(r"\d+", n)[0])))
        names = [n for n in names if n not in CHAMPIONS[path]]
        order = []  # a champion was followed by the runs that had to beat it
        for c in CHAMPIONS[path]:
            i = place(c)
            order += [n for n in names if n not in order and place(n) < i] + [n for n in names if n not in order and place(n) == i and int(re.search(r"\d+", n)[0]) < int(re.search(r"\d+", c)[0])] + [c]
        order += [n for n in names if n not in order]
        at = {n: i for i, n in enumerate(order)}
        for n in order:
            if n in CHAMPIONS[path]:
                continue
            y, many = d.capped(path, n), len(d.runs[path, n]["seeds"]) > 1
            request = (path, n) in d.moved
            if request:
                y2 = d.moved[path, n]["mean"]["caps"]["10"]
                ax.plot([at[n]] * 2, [y, y2], color=RED, lw=1, zorder=2)
                ax.plot(at[n], y, "x", color=RED, ms=6, mew=1.6, zorder=3)
                y = y2
            ax.plot(at[n], y, "o", ms=5, mfc=OLD if many else "white", mec=OLD, mew=1.2, zorder=3)
        champions = CHAMPIONS[path]
        for i, n in enumerate(champions):
            y, end = d.capped(path, n), at[champions[i + 1]] if i + 1 < len(champions) else len(order)
            ax.plot([at[n], end], [y, y], color=color, lw=2.6, zorder=4)
            if i + 1 < len(champions):
                ax.plot([end, end], [y, d.capped(path, champions[i + 1])], color=color, lw=2.6, zorder=4)
            ax.plot(at[n], y, "o", ms=8, color=color, mec="white", mew=1.2, zorder=5)
        lines = [f"{d.capped(path, n):.2f}  {notes[path][n]}" for n in champions]
        ax.text(0.97, 0.05, "擂主换过的样子\n" + "\n".join(lines), transform=ax.transAxes, ha="right", va="bottom", fontsize=10.5, color=INK, linespacing=1.6,
                bbox=dict(fc="white", ec="#d0d7de", boxstyle="round,pad=0.5"), zorder=6)
        ax.set_title(f"{label}：{len(order)} 个做法", color=color)
        ax.set_xlim(-2, len(order) + 1)
        ax.set_ylim(66, 98)
        ax.set_xlabel("第几个做法，大致按先后")
        ax.grid(axis="y", color="#eaeef2")
    axes[0].set_ylabel("封顶分")
    fig.legend(handles=[Line2D([], [], color=GREY, lw=2.6, marker="o", label="当时的擂主"), Line2D([], [], ls="", marker="o", mfc=OLD, mec=OLD, label="试过的做法，2–3 个种子"),
                        Line2D([], [], ls="", marker="o", mfc="white", mec=OLD, label="试过的做法，1 个种子"),
                        Line2D([], [], ls="", marker="x", color=RED, label="整条请求一起看：原来的分，连到换背景再考的分")], loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.07))
    fig.suptitle("换喂法一步涨十几到二十几分，后面上百个做法大多挤在 90–95 分", fontsize=14, y=0.99)
    save(fig, "overview/01-climb")


def steps(d):
    plain = lambda p, n: (d.runs[p, n]["difference"]["same_seeds"], d.runs[p, n]["difference"]["ci95"], len(d.runs[p, n]["seeds"]))

    def deeper(n):
        r = d.transformer["more_layers_or_heads"][f"{n} minus k2_splicehard"]
        return r["delta"], r["ci95"], len(d.runs["transformer", n]["seeds"])

    def removed(n):
        delta, ci, seeds = plain("transformer", n)
        return -delta, [-ci[1], -ci[0]], seeds

    groups = [
        ("正常样本的喂法", RED, [("Transformer：全部字段 + 平方根抽样 + 难例", plain("transformer", "t1_feed")), ("Student：同上", plain("student", "a3_freq")),
                          ("CNN：同上", plain("cnn", "n1_feed"))]),
        ("训练方式", PURPLE, [("Transformer：训练 3 轮 → 6 轮", plain("transformer", "d1_long6")), ("Transformer：难例 20% → 40%", removed("x3_nohard")),
                          ("Transformer：先用正常流量预训练", removed("x1_noinit"))]),
        ("输入怎么表示", WARM, [("CNN：折叠长数字 + 格子错开", plain("cnn", "j2_shape_slide")), ("Transformer：加解码后的内容", plain("transformer", "g2_mixviews")),
                          ("CNN：不用片段表，直接读字节", plain("cnn", "c1_native"))]),
        ("网络结构", BLUE, [("Transformer：第一层换成卷积", plain("transformer", "g1_mix")), ("Transformer：注意力 3 层、8 个头", deeper("n4_l4h8")),
                        ("Transformer：只多一层注意力", deeper("n1_l3")), ("Transformer：只加到 8 个头", deeper("n3_h8")),
                        ("CNN：只看各个位置，不看整个窗口", plain("cnn", "g1_local"))])]
    fig, ax = plt.subplots(figsize=(11.6, 7.2))
    y, ticks = 0, []
    for title, color, rows in groups:
        ax.text(-0.02, y, title, transform=ax.get_yaxis_transform(), ha="right", va="center", color=color, fontsize=11.5)
        y += 1
        for label, (delta, ci, seeds) in rows:
            interval(ax, delta, y, ci, color, seeds=seeds)
            ax.text(1.02, y, f"{signed(delta)}  {span(ci)}", transform=ax.get_yaxis_transform(), va="center", fontsize=10)
            ticks.append((y, label))
            y += 1
        y += 0.35
    ax.axvline(0, color=INK, lw=1)
    ax.set_yticks([t for t, _ in ticks], [s for _, s in ticks])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(y - 0.2, -0.8)
    ax.set_xlim(-18.5, 28)
    ax.set_xlabel("封顶分变了多少（横线是 95% 区间）")
    ax.text(1.02, -0.8, "差值  95% 区间", transform=ax.get_yaxis_transform(), va="center", color=GREY, fontsize=10)
    ax.grid(axis="x", color="#eaeef2")
    ax.legend(handles=[Line2D([], [], ls="", marker="o", color=GREY, label="实心：区间不含 0"), Line2D([], [], ls="", marker="o", mfc="white", mec=GREY, mew=1.8, label="空心：不能确定"),
                       Line2D([], [], ls="", marker="D", color=GREY, label="菱形：只有 1 个种子")], loc="lower right", frameon=True, edgecolor="#d0d7de")
    ax.set_title("换喂法值十几到二十几分，其他改动大多只值一分上下", fontsize=14, pad=12)
    save(fig, "overview/02-what-each-step-is-worth")


def aligned(d):
    p = d.every["pilots"]["input512"]
    own = {r["name"]: r for r in p["rows"] if r["budget"] == HIGH}
    models = {"teacher_local": ("DeBERTa", PURPLE), "student_raw": ("Student", GREEN), "cnn_local": ("CNN", WARM), "transformer_local": ("Transformer", BLUE)}
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.8), sharey=True, gridspec_kw=dict(wspace=0.08))
    for i, (name, (label, color)) in enumerate(models.items()):
        x, y = own[name]["fpr"], own[name]["unseen"]
        after = p["aligned_at_0_5"][name]["new_source"]
        for ax, xs, ys, middle in (axes[0], x, y, np.mean(x)), (axes[1], i + 0.16 * (np.arange(len(after)) - (len(after) - 1) / 2), after, i):
            ax.plot(xs, ys, "o", ms=5.5, color=color, alpha=0.5, mec="none", zorder=5)
            ax.plot(middle, np.mean(ys), "o", ms=12, color=color, mec="white", mew=1.5, zorder=4)
        up = name in ("teacher_local", "cnn_local")
        axes[0].annotate(f"{label} {np.mean(y):.1f}%\n误报 {np.mean(x):.3f}%", (np.mean(x), np.mean(y)), (0, 12 if up else -12), textcoords="offset points", color=color,
                         ha="center", va="bottom" if up else "top", fontsize=10.5)
        axes[1].annotate(f"{np.mean(after):.1f}%", (i, np.mean(after)), (20, 0), textcoords="offset points", color=color, va="center", fontsize=12)
    axes[0].set_title("各用各的阈值：CNN 看起来比 Student 好")
    axes[1].set_title("误报都对齐到 0.5%：CNN 的优势没了")
    axes[0].set_xlim(0.1, 1.0)
    axes[0].set_xlabel("实际误报率，%（大家的误报不一样多）")
    axes[1].set_xlim(-0.5, 3.7)
    axes[1].set_xticks(range(4), [m[0] for m in models.values()])
    axes[1].set_xlabel("误报率都是 0.5%")
    axes[0].set_ylabel("没见过的来源，认出多少，%")
    for ax in axes:
        ax.set_ylim(38, 103)
        ax.grid(color="#eaeef2")
    fig.text(0.5, -0.04, "大点是各种子的平均，小点是单个种子。CNN 有一个种子明显掉队。", ha="center", color=GREY)
    save(fig, "overview/03-same-false-alarms")


def shell(d):
    p = d.every["pilots"]
    pairs = p["shell_ablate"]["paired_at_0_5"]["pool"]
    rows = [("Student：片段表缩到 256 格", "tiny minus student", GREEN), ("Transformer：直接看到前 1–3 个字节", "shift minus transformer", BLUE), ("Transformer：加上片段表", "ngram_t minus transformer", BLUE),
            ("Transformer：注意力只看前后 16 字节", "near minus transformer", BLUE), ("Transformer：宽度加倍", "wide minus transformer", BLUE), ("Transformer：训练轮数加倍", "longer minus transformer", BLUE)]
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw=dict(width_ratios=(1.55, 1), wspace=0.28))
    for y, (label, key, color) in enumerate(rows):
        r = pairs[key]["recall"]
        interval(left, r["pp"], y, r["ci95"], color, seeds=1, size=9)
        left.text(1.01, y, signed(r["pp"], 1), transform=left.get_yaxis_transform(), va="center", color=color)
    left.axvline(0, color=INK, lw=1)
    left.set_yticks(range(len(rows)), [r[0] for r in rows])
    left.tick_params(axis="y", length=0)
    left.set_ylim(len(rows) - 0.4, -0.6)
    left.set_xlim(-50, 27)
    left.grid(axis="x", color="#eaeef2")
    left.set_xlabel("总检出变了多少个百分点（横线是 95% 区间，空心是不能确定）")
    left.set_title("认攻击靠相邻字节的组合")
    full = {r["model"]: r["matched_recall"] for r in p["shell_full"]["rows"] if r["scope"] == "single" and r["budget"] == float(HIGH)}
    bars = right.bar(range(3), [full[k] for k in ("blocked", "full", "nohost")], 0.55, color=[BLUE, OLD, OLD])
    for b in bars:
        right.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.1f}%", ha="center")
    right.set_xticks(range(3), ["注意力\n不能跨字段", "注意力\n可以跨字段", "可以跨字段，\n再遮住 Host"])
    right.set_ylim(0, 100)
    right.set_ylabel("总检出，%")
    right.set_xlabel("只算只有一个窗口的请求")
    right.set_title("能跨字段看，反而更差：它在记背景")
    fig.text(0.5, -0.12, "只用 Shell 一类，1 个种子，误报都对齐到 0.5%。适合找方向，不适合下结论。", ha="center", color=GREY)
    save(fig, "overview/04-shell-lessons")


def padding(d):
    pairs = [("student", "a3_freq", "t2_pad3"), ("cnn", "j2_shape_slide", "u1_k2data"), ("transformer", "g1_mix", "k2_splicehard")]
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.5), gridspec_kw=dict(wspace=0.16))
    for ax, get, title, unit in (axes[0], d.worst, "短攻击藏进长内容，最差认出多少", "%"), (axes[1], d.capped, "平时的总成绩（封顶分）", ""):
        for i, (path, before, after) in enumerate(pairs):
            color = PATHS[path][1]
            for x, v, c in (i - 0.19, get(path, before), OLD), (i + 0.19, get(path, after), color):
                ax.bar(x, v, 0.36, color=c)
                ax.text(x, v + 1.5, f"{v:.1f}{unit}", ha="center", color=GREY if c == OLD else c)
        ax.set_xticks(range(3), [PATHS[p][0] for p, _, _ in pairs])
        ax.set_ylim(0, 108)
        ax.set_title(title)
    axes[0].set_ylabel("认出，%（误报预算 0.5%）")
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=OLD, label="没有填充样本"), plt.Rectangle((0, 0), 1, 1, color=GREY, label="加了填充样本（彩色）")], loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.07))
    fig.suptitle("加填充样本以后，藏进长内容的攻击从几乎全漏变成大多认得出，平时的成绩不变", fontsize=13, y=1.0)
    save(fig, "overview/05-padding-is-data")


def confirm(d):
    names = {"k2_splicehard minus cnn:u1_k2data": "Transformer 比 CNN", "k2_splicehard minus student:t2_pad3": "Transformer 比 Student", "cnn:u1_k2data minus student:t2_pad3": "CNN 比 Student"}
    fig, ax = plt.subplots(figsize=(10.4, 4.2))
    for i, key in enumerate(names):
        for k, (half, color) in enumerate((("selection_half", OLD), ("confirmation_half", BLUE))):
            r = d.final[half]["pairs"][key]
            y = i + (k - 0.5) * 0.36
            interval(ax, r["delta"], y, r["ci95"], color, size=9)
            ax.text(12.1, y, f"{signed(r['delta'])}  {span(r['ci95'])}", va="center", fontsize=10, color=GREY if k == 0 else color)
    ax.axvline(0, color=INK, lw=1)
    ax.set_yticks(range(3), names.values())
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(2.6, -0.6)
    ax.set_xlim(-5, 12)
    ax.grid(axis="x", color="#eaeef2")
    ax.set_xlabel("封顶分高多少（横线是 95% 区间，空心是不能确定）")
    ax.legend(handles=[Line2D([], [], color=OLD, marker="o", lw=2.2, label="选拔集：挑模型用过"), Line2D([], [], color=BLUE, marker="o", lw=2.2, label="确认集：没参与挑选")], loc="upper center", ncol=2, frameon=False,
              bbox_to_anchor=(0.5, -0.18))
    ax.set_title("换一份没参与挑选的考卷，Transformer 仍然第一，CNN 对 Student 的优势没了", fontsize=13, pad=12)
    save(fig, "overview/06-selection-and-confirmation")


def goals(d):
    s, c = d.final["selection_half"], d.final["confirmation_half"]
    get = lambda f: [f(n) for n in FINAL]
    worst = {n: d.final["hidden_in_padding"][n][HIGH]["worst"] for n in FINAL}
    cpu = {n: d.final["cpu_ms"][n.split(":")[-1]] for n in FINAL}
    panels = [
        ("泛化：没见过的来源，认出多少", "越高越好 →", get(lambda n: s[n][HIGH]["holdout_macro"]), 100, "{:.1f}%", None),
        ("长攻击漏检：没见过的来源", "← 越低越好", get(lambda n: s[n][HIGH]["hold_long_miss"]), 60, "{:.1f}%", None),
        ("抗填充：藏进长内容，最差认出多少", "越高越好 →", get(lambda n: worst[n]), 100, "{:.1f}%", None),
        ("误报：选拔集的阈值用到确认集", "← 越低越好", get(lambda n: c[n]["cutoff_from_select"][HIGH]["alarm"]), 0.8, "{:.2f}%", (0.5, "预算 0.5%")),
        ("长字段误报", "← 越低越好", get(lambda n: s[n][HIGH]["long_benign_alarm"]), 0.12, "{:.3f}%", (0.1, "上限 0.1%")),
        ("CPU：每条请求，P95", "← 越低越好", get(lambda n: cpu[n][1]), 15, "{:.1f} 毫秒", None)]
    fig, axes = plt.subplots(2, 3, figsize=(13.4, 5.4), gridspec_kw=dict(hspace=0.62, wspace=0.12), sharey=True)
    for ax, (title, way, values, top, fmt, limit) in zip(axes.flat, panels):
        best = (np.argmax if "高" in way else np.argmin)(values)
        for y, ((label, color), v) in enumerate(zip(FINAL.values(), values)):
            ax.barh(y, v, 0.62, color=color, alpha=1 if y == best else 0.38)
            inside = v > 0.3 * top
            ax.text(v + (-0.015 if inside else 0.015) * top, y, fmt.format(v), va="center", ha="right" if inside else "left" if y == best else "normal",
                    color="white" if inside and y == best else INK)
        if limit:
            ax.axvline(limit[0], color=RED, lw=1.4, ls="--")
            ax.text(limit[0], -0.62, limit[1], color=RED, ha="center", va="bottom", fontsize=9)
        ax.set_yticks(range(3), [v[0] for v in FINAL.values()])
        ax.set_ylim(2.5, -0.6)
        ax.set_xlim(0, top)
        ax.tick_params(axis="y", length=0)
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
        ax.set_title(title, fontsize=11.5, pad=16)
        ax.text(0.5, -0.1, way, transform=ax.transAxes, ha="center", va="top", color=GREY, fontsize=9.5)
    fig.suptitle("Transformer 在泛化、长攻击、抗填充和误报上领先，Student 在长字段误报和 CPU 上领先", fontsize=14, y=1.03)
    fig.text(0.5, 0.0, "深色是这一项最好的。3 个种子平均，误报预算 0.5%。", ha="center", color=GREY)
    save(fig, "overview/07-final-comparison")


def classes(d):
    rows = {n: d.final["selection_half"][n][HIGH]["holdout_class"] for n in FINAL}
    order = np.argsort(rows["k2_splicehard"])
    grid = np.array(list(rows.values()))[:, order]
    counts = np.array([d.every["exam"]["held_out"]["by_class"][k] for k in d.every["classes"]])[order]
    fig, ax = plt.subplots(figsize=(14.4, 3.3))
    image = ax.imshow(grid, cmap="Blues", vmin=65, vmax=100, aspect="auto")
    best = grid.argmax(0)
    for (y, x), v in np.ndenumerate(grid):
        ax.text(x, y, f"{v:.1f}", ha="center", va="center", color="white" if v > 86 else INK, fontsize=11.5)
        if y == best[x]:
            ax.add_patch(plt.Rectangle((x - 0.45, y - 0.43), 0.9, 0.86, fill=False, ec=WARM, lw=2.6, zorder=5))
    ax.set_xticks(range(len(order)), [f"{LABELS[i]}\n{n:,} 条" for i, n in zip(order, counts)], fontsize=9.5)
    ax.set_yticks(range(3), [v[0] for v in FINAL.values()])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(order)), minor=True)
    ax.set_yticks(np.arange(-0.5, 3), minor=True)
    ax.grid(which="minor", color="white", lw=2)
    ax.tick_params(which="minor", length=0)
    fig.colorbar(image, ax=ax, pad=0.01, label="认出，%")
    ax.set_title("没见过的来源，各类攻击认出多少（%，误报预算 0.5%，橙框是这一类最好的）", pad=10)
    save(fig, "overview/08-classes")


def attention(d):
    t = d.transformer
    diff, cpu = t["more_layers_or_heads"], t["cpu_ms"]
    alarm = lambda n: d.runs["transformer", n]["mean"][HIGH]["long_benign_alarm"]
    ratio = lambda n: cpu[n][3]
    fig, ax = plt.subplots(figsize=(10.6, 5.4))

    def mark(x, r, text, shape, color, text_color, at, ha, va="bottom"):
        sure = r["ci95"][0] > 0
        ax.plot([x, x], r["ci95"], color=color, lw=2.2, alpha=1 if sure else 0.55, solid_capstyle="round")
        ax.plot(x, r["delta"], shape, ms=9, mfc=color if sure else "white", mec=color, mew=1.8, zorder=4)
        ax.annotate(text, (x, r["ci95"][va == "bottom"]), (at, 6 if va == "bottom" else -6), textcoords="offset points", ha=ha, va=va, fontsize=10, color=text_color)

    ax.axvspan(1.5, 2.8, color="#ffebe9", zorder=0)
    ax.text(2.78, -1.15, "超过 CPU 上限（起点的 1.5 倍）", color=RED, ha="right", va="bottom")
    ax.axhline(0, color=INK, lw=1)
    ax.plot(ratio("k2_splicehard"), 0, "*", ms=20, color=BLUE, mec="white", zorder=5)
    ax.annotate(f"k2：1 层注意力、4 个头\n长字段误报 {alarm('k2_splicehard'):.3f}%", (ratio("k2_splicehard"), 0), (10, 12), textcoords="offset points", ha="right", va="bottom", color=BLUE)
    for name, label, at, ha, va in (("n3_h8", "1 层注意力、8 个头", 0, "center", "top"), ("n1_l3", "2 层注意力、4 个头", 0, "center", "bottom"), ("n2_l4", "3 层注意力、4 个头", 0, "center", "bottom"),
                                    ("n4_l4h8", "3 层注意力、8 个头", 12, "right", "bottom")):
        r = diff[f"{name} minus k2_splicehard"]
        mark(ratio(name), r, f"{label}\n{signed(r['delta'])}，长字段误报 {alarm(name):.3f}%", "o", GREY, RED if alarm(name) > 0.1 else INK, at, ha, va)
    r = diff["two champions averaged minus k2_splicehard"]
    mark(2 * ratio("k2_splicehard"), r, f"不改结构：两个 k2 取平均\n{signed(r['delta'])}", "s", PURPLE, PURPLE, -12, "left")
    ax.set_xlim(0.8, 2.8)
    ax.set_ylim(-1.2, 1.5)
    ax.set_xlabel("CPU 的 P95 是起点的几倍")
    ax.set_ylabel("封顶分比 k2 高多少（竖线是 95% 区间）")
    ax.grid(color="#eaeef2", zorder=0)
    ax.set_title("加层加头要多花很多 CPU，提升和“两个 k2 取平均”差不多", fontsize=14, pad=12)
    fig.text(0.5, -0.03, "空心：不能确定比 k2 好。红字：长字段误报超过 0.1% 的上限。两个 k2 的 CPU 按一个的两倍算。", ha="center", color=GREY, fontsize=10)
    save(fig, "transformer-path/06-more-attention")


def distill(d):
    rows = [("a1_labelled", "a1：只在有标签的数据上学老师"), ("b1_mixed", "b1：a1 + 拼接内容"), ("b2_split", "b2：拼接内容只听老师"), ("b0_rule", "b0：同样的拼接内容，不用老师"),
            ("b3_padded", "b3：b2 + 抗填充的老师"), ("b4_patient", "b4：b3，训练量加倍")]
    fig, (left, middle, right) = plt.subplots(1, 3, figsize=(13.4, 4.4), sharey=True, gridspec_kw=dict(width_ratios=(1.7, 1, 1), wspace=0.1))
    base = d.runs["student", "t2_pad3"]
    for y, (name, _) in enumerate(rows):
        r = d.runs["distill", name]
        color = RED if name == "b0_rule" else PURPLE
        interval(left, r["difference"]["same_seeds"], y, r["difference"]["ci95"], color, seeds=1, size=9.5)
        below = name == "b0_rule"  # the arrow is above it
        left.text(r["difference"]["same_seeds"], y + (0.2 if below else -0.2), signed(r["difference"]["same_seeds"]), ha="center", va="top" if below else "bottom", color=color, fontsize=10)
        alarm = r["mean"][HIGH]["long_benign_alarm"]
        right.barh(y, alarm, 0.55, color=RED if alarm > 0.1 else OLD)
        right.text(max(alarm, 0.1) + 0.006, y, f"{alarm:.3f}%", va="center")
        if "hidden_in_padding" in r:
            v = r["hidden_in_padding"][HIGH]["worst"]
            good = v >= d.worst("student", "t2_pad3")
            middle.barh(y, v, 0.55, color=GREEN if good else OLD)
            middle.text(v + 2 if good else v - 2, y, f"{v:.1f}%", va="center", ha="left" if good else "right", color=GREEN if good else "white")
        else:
            middle.text(3, y, "没测", va="center", color=GREY)
    a, b = (d.runs["distill", n]["difference"]["same_seeds"] for n in ("b0_rule", "b2_split"))
    left.annotate("", (b, 2.42), (a, 2.42), arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=2))
    left.text((a + b) / 2, 2.47, f"同样的内容，加上老师 {signed(b - a)}", color=GREEN, ha="center", va="top", fontsize=10)
    left.axvline(0, color=INK, lw=1)
    left.set_yticks(range(len(rows)), [r[1] for r in rows])
    left.tick_params(axis="y", length=0)
    left.set_ylim(5.6, -0.7)
    left.set_title("封顶分比不蒸馏高多少")
    left.set_xlabel("横线是 95% 区间，空心是不能确定")
    left.grid(axis="x", color="#eaeef2")
    middle.axvline(d.worst("student", "t2_pad3"), color=INK, lw=1.4, ls="--")
    middle.set_title(f"最差填充的检出（虚线：不蒸馏 {d.worst('student', 't2_pad3'):.1f}%）", fontsize=11)
    right.axvline(0.1, color=RED, lw=1.4, ls="--")
    right.set_title("长字段误报（虚线：上限 0.1%）", fontsize=11)
    middle.set_xlim(0, 112)
    right.set_xlim(0, 0.36)
    for ax in middle, right:
        ax.tick_params(axis="y", length=0)
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
    fig.suptitle("老师有用，拼接出来的内容有害，一来一回打平", fontsize=14, y=1.03)
    fig.text(0.5, -0.06, f"虚线和 0 线是不蒸馏的 Student t2_pad3（封顶分 {base['mean']['caps']['10']:.2f}，3 个种子平均）；六个做法各 1 个种子。误报预算 0.5%。", ha="center", color=GREY)
    save(fig, "teacher-path/01-distillation")


def teacher(d):
    macro, t = d.every["teachers"]["select_macro_every_request"], d.final["teacher"]
    rows = [("deberta-v3-xsmall, one field of each benign request", "旧 xsmall", OLD), ("t2_pad3", "Student", GREEN), ("deberta-v3-xsmall", "新 xsmall\n同样大小，换喂法", "#a475f9"), ("deberta-v3-base", "base\n参数 2.6 倍", "#6639ba")]
    fig, (left, right) = plt.subplots(1, 2, figsize=(13.2, 4.6), gridspec_kw=dict(width_ratios=(1.25, 1), wspace=0.42))
    for i, (key, _, color) in enumerate(rows):
        for x, b, hatch in (i - 0.19, LOW, None), (i + 0.19, HIGH, "///"):
            v = 100 - macro[key][b]
            left.bar(x, v, 0.36, color=color if hatch is None else "white", edgecolor=color, hatch=hatch, lw=1.2)
            left.text(x, v + 0.3, f"{v:.1f}%", ha="center", color=GREY if color == OLD else color)
    left.set_xticks(range(len(rows)), [r[1] for r in rows])
    left.set_ylim(0, 19.5)
    left.set_ylabel("漏掉多少攻击，13 类平均，%")
    left.set_title("换喂法，漏检降到原来的两成以下；加大只再降一点")
    left.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=GREY, ec=GREY, label="误报预算 0.1%"), plt.Rectangle((0, 0), 1, 1, fc="white", ec=GREY, hatch="///", label="误报预算 0.5%")], frameon=False)
    pairs = [("base-xsmall", "base 比 xsmall"), ("k2+base-k2+xsmall", "k2 + base 比 k2 + xsmall"), ("xsmall-k2_seed1", "xsmall 比 k2（种子 1）"), ("k2+xsmall-xsmall", "k2 + xsmall 比 xsmall")]
    for y, (key, _) in enumerate(pairs):
        r = t["differences"][key]
        interval(right, r["delta"], y, r["interval95"], PURPLE, seeds=1, size=9.5)
        right.text(r["delta"], y - 0.16, f"{signed(r['delta'])}", ha="center", va="bottom", color=PURPLE)
    right.axvline(0, color=INK, lw=1)
    right.set_yticks(range(4), [p[1] for p in pairs])
    right.tick_params(axis="y", length=0)
    right.set_ylim(3.6, -0.6)
    right.set_xlim(-1.5, 3.6)
    right.grid(axis="x", color="#eaeef2")
    right.set_xlabel("平均分高多少（横线是 95% 区间，空心是不能确定）")
    right.set_title("只有和 k2 合用，能确定更好")
    fig.text(0.5, -0.07, "左图：选拔集，每条误报都算；旧 xsmall 是 2 个种子合用，Student 是 3 个种子平均，新 xsmall 和 base 各 1 个种子。右图：选拔集和第 1 组没见过的来源，各 1 个种子。", ha="center", color=GREY, fontsize=9.5)
    save(fig, "teacher-path/02-teacher")


def dataset(d):
    versions = read("data_versions")["versions"]
    alarms = {v: json.loads((ROOT / "reports/waf_attack_evaluation_v6.json").read_text())["models"][v]["budgets"]["0.5%"]["format_alarm_pct"] for v in ("v5", "v6")}
    percent = lambda v, k: 100 * versions[v]["formats_benign_attack"][k][1] / sum(versions[v]["formats_benign_attack"][k])
    held = [("老编码的文字（不是 UTF-8）", "not UTF-8"), ("老网站的 %uXXXX", "%uXXXX"), ("PHP 序列化数据", "PHP serialized"), ("带 DOCTYPE 的文档", "DOCTYPE")]
    hits = [("俄文，windows-1251", "text_cp1251"), ("俄文，KOI8-R", "text_koi8_r"), ("PHP 序列化数据", "php_serialized"), ("中文，GBK", "text_gbk"), ("老网站的 %uXXXX", "text_js_escape")]
    rare = [("反序列化", "deser"), ("命令注入", "shell"), ("模板注入", "template"), ("Log4j 等查找", "lookup"), ("NoSQL", "nosql"), ("代码注入", "code"), ("SSRF", "ssrf"), ("LDAP", "ldap"), ("XPath", "xpath")]
    panels = [
        ("训练集里，这种格式有多少是攻击", "%", [(n, percent("v3.1", k), percent("v3.2", k)) for n, k in held], "{:.0f}%", 118, ("v3.1 数据", "v3.2 数据")),
        ("于是正常内容被误报多少", "%", [(n, alarms["v5"][k], alarms["v6"][k]) for n, k in hits], "{:.1f}%", 42, ("用 v3.1 训练的 v5", "用 v3.2 训练的 v6")),
        ("较少见的攻击，有多少种不同写法", "种", [(n, versions["v3.0"]["attack_shapes"][k], versions["v3.4"]["attack_shapes"][k]) for n, k in rare], "{:,.0f}", 4300, ("v3.0 数据", "v3.4 数据"))]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), gridspec_kw=dict(wspace=0.62))
    for ax, (title, unit, rows, fmt, top, names) in zip(axes, panels):
        for y, (label, before, after) in enumerate(rows):
            for v, dy, color in (before, -0.19, OLD), (after, 0.19, BLUE):
                ax.barh(y + dy, v, 0.36, color=color)
                ax.text(v + 0.015 * top, y + dy, fmt.format(v), va="center", fontsize=9, color=GREY if color == OLD else BLUE)
        ax.set_yticks(range(len(rows)), [r[0] for r in rows])
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(len(rows) - 0.45, -0.6)
        ax.set_xlim(0, top)
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
        ax.set_title(title)
        ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c, label=n) for c, n in zip((OLD, BLUE), names)], loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=2, frameon=False, fontsize=9.5)
    fig.text(0.5, -0.05, "中图：v5 和 v6 的模型、训练配方完全相同，只换数据；误报预算 0.5%，3 个种子平均。一条攻击可以同时算进几类。", ha="center", color=GREY, fontsize=9.5)
    save(fig, "data-path/01-what-train-held")


if __name__ == "__main__":
    font_manager.fontManager.addfont(FONT)
    plt.rcParams.update({"font.family": [font_manager.FontProperties(fname=FONT).get_name(), "DejaVu Sans"], "axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#8c959f", "text.color": INK, "axes.axisbelow": True, "font.size": 10.5, "axes.titlesize": 12})
    reports = Reports()
    for draw in climb, steps, aligned, shell, padding, confirm, goals, classes, attention, distill, teacher, dataset:
        draw(reports)
