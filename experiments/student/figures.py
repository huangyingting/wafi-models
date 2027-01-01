"""Charts of `docs/08-student-path.md`.

    uv run --no-sync --with matplotlib python experiments/student/figures.py

Numbers come from the stored scores under `OUT/runs` and go to `reports/waf_attack_student_figures_v1.json`. Without those
scores the charts are drawn again from that file. Only the selection half and the source holdout are read here: the
confirmation half was looked at once, and its figures come from the student path report.
"""
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

from common import OUT

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "docs/assets/student-path"
REPORT = ROOT / "reports/waf_attack_student_path_v1.json"
NUMBERS = ROOT / "reports/waf_attack_student_figures_v1.json"
FONT = "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"
OLD, NEW, WARM, PALE, INK = "#9aa3ad", "#1f6feb", "#d9730d", "#a9c7f7", "#24292f"
EDGES = [0, 32, 64, 128, 256, 512, 1 << 40]
BINS = ["≤32", "33–64", "65–128", "129–256", "257–512", ">512"]
LABELS = {"sql": "SQL", "lookup": "表达式/Log4j", "path": "路径", "xss": "XSS", "shell": "Shell", "template": "模板", "nosql": "NoSQL",
          "ssrf": "SSRF", "xml": "XML", "deser": "反序列化", "ldap": "LDAP", "xpath": "XPath", "code": "代码"}


def numbers():
    from lib import BUDGETS, Referee

    referee = Referee()
    e, h = referee.e, referee.h
    names = json.loads((OUT / "data.json").read_text())["classes"]
    runs = {}
    for folder in sorted((OUT / "runs").iterdir()):
        runs[folder.name] = {}
        for path in sorted(folder.glob("seed?.npz")):
            with np.load(path) as f:
                runs[folder.name][int(path.stem[-1])] = {k: f[k] for k in f.files if k not in ("recipe", "data_id")}
    doc = dict(model_family="waf_attack", artifact="student_figures", version=1, dataset_snapshot_id="20261231_v3.4", classes=names,
               note="Computed from the stored scores of the selection half and the source holdout. Rates are percentages.")
    avg = lambda rows: np.mean(rows, 0).round(3).tolist()

    doc["scores"] = {}
    for name, seeds in runs.items():
        if name == "r1_request":  # first try of r1, before a code change
            continue
        if name.startswith("r"):  # stored without the field scores that tell repeated values
            seeds = {s: dict(x, key=runs["a3_again"][s]["val"]) for s, x in seeds.items()}
        if "moved" in next(iter(seeds.values())):  # judged inside benign requests, as in the records
            seeds = {s: dict(x, hold=x["moved"]) for s, x in seeds.items()}
        doc["scores"][name] = {s: [referee.figures(x, None)["score"], referee.figures(x, 10)["score"]] for s, x in seeds.items()}

    main = {n: [runs[n][s] for s in (1, 2, 3)] for n in ("s0_start", "a3_freq", "c1_views_weak", "d1_shape_diff", "e1_base")}
    caps = (1, 3, 10, 30, 100, None)
    doc["caps"] = dict(caps=[str(c) for c in caps],
                       **{n: [round(float(np.mean([referee.figures(x, c)["score"] for x in main[n]])), 2) for c in caps] for n in ("s0_start", "a3_freq")})

    doc["ranking"] = {}
    for n in ("s0_start", "a3_freq"):
        doc["ranking"][n] = []
        for x in main[n]:
            _, count = np.unique(-x["val"][referee.benign], return_counts=True)
            doc["ranking"][n].append(count[:60].cumsum().tolist())
    doc["ranking"]["benign_requests"] = len(referee.benign)

    rates = np.geomspace(2e-4, 5e-2, 40)
    doc["curve"] = dict(alarm=(100 * rates).round(4).tolist())
    for n in ("s0_start", "a3_freq"):
        rows = []
        for x in main[n]:
            seed = []
            for b in rates:
                seen, hold, _ = referee.hits(x, b, None)
                seed.append([100 * (referee.weight[0].T @ seen).mean(), 100 * (referee.weight[1].T @ hold).mean()])
            rows.append(seed)
        rows = np.array(rows)
        doc["curve"][n] = {k: dict(mean=rows[:, :, i].mean(0).round(2).tolist(), low=rows[:, :, i].min(0).round(2).tolist(),
                                   high=rows[:, :, i].max(0).round(2).tolist()) for i, k in enumerate(("selection", "holdout"))}

    size = e["target"][referee.attack], h["target"]
    bins = [[(s > lo) & (s <= hi) for lo, hi in zip(EDGES, EDGES[1:])] for s in size]
    doc["length"] = dict(bins=BINS, selection_n=[int(b.sum()) for b in bins[0]], holdout_n=[int(b.sum()) for b in bins[1]])
    for n, seeds in main.items():
        doc["length"][n] = {}
        for b in BUDGETS:
            hits = [referee.hits(x, b, None) for x in seeds]
            doc["length"][n][str(b)] = {k: avg([[100 * (~hit[i][use]).mean() for use in bins[i]] for hit in hits])
                                        for i, k in enumerate(("selection", "holdout"))}
    with np.load(OUT / "train.npz") as f:
        label, sizes, mask = f["label"], f["lengths"][f["value"]], f["mask"]
        freq = f["freq"][label == 0]
    count = lambda y: [int(((label == y) & (sizes > lo) & (sizes <= hi)).sum()) for lo, hi in zip(EDGES, EDGES[1:])]
    doc["train_length"] = dict(attack=count(1), benign=count(0))
    doc["train_class"] = {c: [int((mask >> i & 1).sum()), int((mask >> i & 1)[sizes > 512].sum())] for i, c in enumerate(names)}
    doc["benign_frequency"] = dict(values=len(freq), fields=int(freq.sum()), once_pct=round(100 * float((freq == 1).mean()), 1),
                                   top_1000_pct_of_fields=round(100 * float(np.sort(freq)[-1000:].sum() / freq.sum()), 1),
                                   top_1000_pct_by_square_root=round(100 * float(np.sqrt(np.sort(freq)[-1000:]).sum() / np.sqrt(freq).sum()), 1))

    doc["source"] = {}
    for n in ("s0_start", "a3_freq"):
        hold = np.mean([referee.hits(x, 0.005, None)[1] for x in main[n]], 0)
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
                as_is=share(old["hold"], old), stripped=share(x["field_stripped"], old), moved=share(x["field_moved"], old))
        doc["request"][n] = row
    return doc


def save(fig, name):
    fig.savefig(ASSETS / f"{name}.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def label_bars(ax, bars, fmt="{:.1f}", **kw):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + ax.get_ylim()[1] * 0.008, fmt.format(b.get_height()), ha="center", va="bottom",
                fontsize=9, **kw)


def ladder(d, _):
    steps = [("s0_start", "s0 起点\n每条正常请求\n只抽 1 个字段"), ("a1_all_benign", "a1\n正常请求的\n全部字段"),
             ("a2_hard", "a2 = a1 +\n20% 换成\n最易误报的值"), ("a3_freq", "a3 = a2 +\n按出现次数的\n平方根抽样")]
    plain, capped = zip(*[d["scores"][n]["1"] for n, _ in steps])
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    ax.set_ylim(0, 105)
    at = np.arange(4)
    label_bars(ax, ax.bar(at - 0.2, plain, 0.38, color=[OLD, PALE, PALE, NEW], label="综合分（每条误报都算）"), weight="bold")
    label_bars(ax, ax.bar(at + 0.2, capped, 0.38, color="white", edgecolor=INK, hatch="///", lw=0.8, label="封顶 10（只用来比较做法）"), color="#57606a")
    ax.set_xticks(at, [t for _, t in steps])
    ax.set_ylabel("分数")
    ax.set_title("三步改动，模型没变，只改正常样本怎么喂（种子 1）")
    handles = [matplotlib.patches.Patch(color=NEW), matplotlib.patches.Patch(facecolor="white", edgecolor=INK, hatch="///")]
    ax.legend(handles, ["综合分（每条误报都算）", "封顶 10（只用来比较做法）"], loc="upper left", ncols=2, frameon=False, fontsize=9)
    save(fig, "01-ladder")


def ranking(d, _):
    total = d["ranking"]["benign_requests"]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2), sharey=True)
    for ax, n, color, title in ((axes[0], "s0_start", "#57606a", "起点：一个值就占 269 条"), (axes[1], "a3_freq", NEW, "a3：重复的值往后退，前面多是不同的值")):
        for i, row in enumerate(d["ranking"][n]):
            ax.step(range(1, len(row) + 1), row, where="post", color=color, alpha=(1, 0.6, 0.35)[i], lw=1.8, label=f"种子 {i + 1}")
        for b in (0.001, 0.005):
            ax.axhline(total * b, color=WARM, ls="--", lw=1)
            ax.text(60.8, total * b, f"预算 {100 * b:.1f}%\n{int(total * b)} 条", color=WARM, va="center", fontsize=8.5)
        ax.set(xlim=(0, 60), ylim=(0, 620), xlabel="按分数从高到低，第几个不同的正常值", title=title)
        ax.legend(frameon=False, fontsize=9, loc="upper left")
    axes[0].set_ylabel("累计误报（正常请求数）")
    save(fig, "02-repeated-values")


def caps(d, _):
    fig, ax = plt.subplots(figsize=(7.6, 4))
    at = range(len(d["caps"]["caps"]))
    for n, color, name, dy in (("a3_freq", NEW, "a3", 2), ("s0_start", "#57606a", "起点", -6)):
        ax.plot(at, d["caps"][n], "o-", color=color, lw=2)
        for x, y in zip(at, d["caps"][n]):
            ax.text(x, y + dy, f"{y:.1f}", ha="center", color=color, fontsize=9)
        ax.text(5.18, d["caps"][n][-1], name, color=color, va="center", weight="bold")
    ax.set_xticks(at, ["1", "3", "10", "30", "100", "不封顶"])
    ax.set(ylim=(45, 102), xlim=(-0.4, 5.7), xlabel="同一个值最多计几次误报", ylabel="综合分（3 个种子平均）", title="起点的分数随计分方式大幅变化，a3 稳定")
    save(fig, "03-caps")


def curve(d, _):
    c = d["curve"]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.3), sharey=True)
    for ax, k, title in zip(axes, ("selection", "holdout"), ("选拔集", "留出来源（训练时没见过这些来源的攻击）")):
        for n, color, name in (("a3_freq", NEW, "a3"), ("s0_start", "#57606a", "起点")):
            ax.plot(c["alarm"], c[n][k]["mean"], color=color, lw=2.2, label=name)
            ax.fill_between(c["alarm"], c[n][k]["low"], c[n][k]["high"], color=color, alpha=0.15, lw=0)
        for b in (0.1, 0.5):
            ax.axvline(b, color=WARM, ls="--", lw=1)
        ax.set_xscale("log")
        ax.set_xticks([0.02, 0.1, 0.5, 1, 5], ["0.02%", "0.1%", "0.5%", "1%", "5%"])
        ax.minorticks_off()
        ax.set(ylim=(30, 101), xlabel="允许的误报率（按整条正常请求）", title=title)
        ax.grid(axis="y", color="#eaeef2")
        ax.legend(frameon=False, loc="lower right")
    axes[0].set_ylabel("13 类平均检出率 %")
    save(fig, "04-detection-curve")


def classes(d, r):
    half = r["selection_half"]
    hold = {n: half[n]["0.005"]["holdout_class"] for n in ("s0_start", "a3_freq")}
    seen = {n: half[n]["0.005"]["select_class"] for n in ("s0_start", "a3_freq")}
    get = lambda x, i, c: x[c] if isinstance(x, dict) else x[i]
    order = sorted(range(13), key=lambda i: get(hold["a3_freq"], i, d["classes"][i]))
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 5), sharey=True)
    for ax, data, title in zip(axes, (seen, hold), ("选拔集", "留出来源")):
        for y, i in enumerate(order):
            a, b = (get(data[n], i, d["classes"][i]) for n in ("s0_start", "a3_freq"))
            ax.plot([a, b], [y, y], color="#d0d7de", lw=3, zorder=1)
            ax.scatter(a, y, color=OLD, s=42, zorder=2)
            ax.scatter(b, y, color=NEW, s=42, zorder=2)
            ax.text(b + 1.8, y, f"{b:.0f}", va="center", color=NEW, fontsize=9)
            ax.text(a - 1.8, y, f"{a:.0f}", va="center", ha="right", color="#57606a", fontsize=9)
        ax.set(xlim=(20, 107), xlabel="检出率 %（误报 0.5%）", title=title)
        ax.grid(axis="x", color="#eaeef2")
    axes[0].set_yticks(range(13), [LABELS[d["classes"][i]] for i in order])
    dots = [plt.Line2D([], [], marker="o", ls="", color=c) for c in (OLD, NEW)]
    axes[0].legend(dots, ["起点", "a3"], frameon=False, loc="lower left")
    save(fig, "05-classes")


def trials(d, _):
    groups = [
        ("起点与擂主", ["s0_start", "a1_all_benign", "a2_hard", "a5_hard40", "a4_augment", "a3_freq", "a3_again", "a6_freq_augment", "a7_freq1", "a8_freq_case"]),
        ("数据与输入", ["b1_epochs6", "b2_weak_classes", "b3_shape", "b4_views", "c1_views_weak", "c2_views_weak_long", "c3_all", "d1_shape_diff", "d2_shape_diff_3ep", "e1_base"]),
        ("训练与容量", ["e2_ema", "e3_drop2", "f1_buckets", "f2_six", "f3_wide", "h1_window", "h2_lr", "h3_focal0", "h4_overlap"]),
        ("整请求汇总（换背景计分）", ["r1_request_b", "r2_move", "r3_blind_move", "r4_move9", "g1_request"]),
    ]
    names = [n for _, g in groups for n in g]
    fig, axes = plt.subplots(1, 2, figsize=(11, 9), sharey=True)
    for k, (ax, title) in enumerate(zip(axes, ("综合分（每条误报都算）", "封顶 10（换擂主看它）"))):
        best = [v[k] for v in d["scores"]["a3_freq"].values()]
        ax.axvspan(min(best), max(best), color=PALE, alpha=0.45, lw=0)
        ax.axvline(np.mean(best), color=NEW, lw=1)
        for y, n in enumerate(names):
            v = [s[k] for s in d["scores"][n].values()]
            color = NEW if n == "a3_freq" else WARM if n in ("c3_all", "d1_shape_diff", "d2_shape_diff_3ep") else "#57606a"
            if len(v) > 1:
                ax.scatter(v, [y] * len(v), s=16, color=color, alpha=0.45, lw=0)
            ax.scatter(np.mean(v), y, s=48, color=color, marker="D" if len(v) > 1 else "o", facecolor=color if len(v) > 1 else "white", lw=1.4)
        for edge in np.cumsum([len(g) for _, g in groups])[:-1]:
            ax.axhline(edge - 0.5, color="#d0d7de", lw=0.8)
        ax.set(xlabel=title)
        ax.grid(axis="x", color="#eaeef2")
    y = 0
    for title, g in groups:
        axes[0].text(0.015, y - 0.3, title, transform=axes[0].get_yaxis_transform(), fontsize=10, weight="bold", va="top")
        y += len(g)
    axes[0].set_yticks(range(len(names)), names, fontsize=9)
    axes[0].set_ylim(len(names) - 0.5, -0.7)
    axes[0].set_xlim(41, 94)
    marks = [plt.Line2D([], [], marker="D", ls="", color="#57606a"), plt.Line2D([], [], marker="o", ls="", color="#57606a", markerfacecolor="white"),
             matplotlib.patches.Patch(color=PALE, alpha=0.45), plt.Line2D([], [], marker="D", ls="", color=WARM)]
    fig.legend(marks, ["多个种子的平均（小点是单个种子）", "只跑了种子 1", "a3 三个种子的范围", "CPU 超标"], loc="upper center", ncols=4, frameon=False, bbox_to_anchor=(0.52, 0.935))
    fig.suptitle("所有做法：封顶 10 的分数，只有 CPU 超标的三个高出 a3 的范围", y=0.955, fontsize=13)
    save(fig, "06-all-trials")


def length(d, _):
    t = d["length"]
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.3))
    at = np.arange(6)
    for n, color, name in (("s0_start", "#57606a", "起点"), ("a3_freq", NEW, "a3"), ("d1_shape_diff", WARM, "d1（折叠随机串，CPU 超标）")):
        y = t[n]["0.005"]["holdout"]
        axes[0].plot(at, y, "o-", color=color, lw=2, label=name)
        if n != "d1_shape_diff":
            for x, v in zip(at, y):
                axes[0].text(x, v + 2, f"{v:.0f}", ha="center", color=color, fontsize=9)
    axes[0].set_xticks(at, [f"{b}\n({n} 条)" for b, n in zip(t["bins"], t["holdout_n"])], fontsize=9)
    axes[0].set(ylim=(0, 82), xlabel="攻击字段的字节数（请求数）", ylabel="漏检率 %（误报 0.5%）", title="留出来源：攻击越长，漏得越多")
    axes[0].legend(frameon=False, loc="upper left", fontsize=9)
    for k, (y, color, name) in enumerate((("attack", WARM, "攻击"), ("benign", OLD, "正常"))):
        n = np.array(d["train_length"][y])
        share = 100 * n / n.sum()
        bars = axes[1].bar(at + (k - 0.5) * 0.4, share, 0.38, color=color, label=f"{name}（共 {n.sum():,} 个值）")
        for b, v in zip(bars, share):
            axes[1].text(b.get_x() + b.get_width() / 2, v + 0.7, f"{v:.1f}", ha="center", fontsize=8.5)
    axes[1].set_xticks(at, t["bins"], fontsize=9)
    axes[1].set(ylim=(0, 50), xlabel="字段的字节数", ylabel="占同类训练样本的 %", title=f"训练集：超过 512 字节的攻击只有 {d['train_length']['attack'][-1]} 个")
    axes[1].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    save(fig, "07-length")


def request(d, _):
    rows = [("a3_again", "逐字段 Student\n（底座）"), ("r1_request_b", "r1 整请求汇总"), ("r2_move", "r2 训练时\n一半换背景"),
            ("r3_blind_move", "r3 换背景\n且不看字段名"), ("r4_move9", "r4 训练时\n九成换背景")]
    fig, ax = plt.subplots(figsize=(8.8, 4.3))
    at = np.arange(len(rows))
    moved = np.array([d["request"][n]["0.001"]["moved"] for n, _ in rows])
    as_is = np.array([d["request"][n]["0.001"]["as_is"] for n, _ in rows])
    ax.bar(at, moved, 0.55, color=[OLD] + [NEW] * 4)
    ax.bar(at, as_is - moved, 0.55, bottom=moved, color="#f6d3b3", edgecolor=WARM, hatch="///", lw=0.8)
    for x, m, a in zip(at, moved, as_is):
        ax.text(x, m - 1.1, f"{m:.1f}", ha="center", color="white", weight="bold")
        ax.text(x, a + 0.3, f"{a:.1f}", ha="center", color=WARM)
    ax.axhline(moved[0], color="#57606a", ls="--", lw=1)
    ax.set_xticks(at, [t for _, t in rows])
    ax.set(ylim=(70, 92), ylabel="留出来源的攻击检出率 %，纵轴从 70 开始", title="换掉请求背景后，r1 的提升少了一半（误报 0.1%，种子 1）")
    patch = matplotlib.patches.Patch
    ax.legend([patch(color=NEW), patch(facecolor="#f6d3b3", edgecolor=WARM, hatch="///")], ["攻击字段换进真实正常请求后仍能检出", "放在原请求里多检出的部分：靠背景"], frameon=False, loc="upper left", ncols=2, fontsize=9)
    save(fig, "08-request-background")


def exams(_, r):
    strict, sel, conf = r["without_benign_values_shared_with_validation"], r["selection_half"], r["confirmation_half"]
    rows = [("选拔集", lambda n: sel[n]["score"]), ("确认集\n（只看一次）", lambda n: conf[n]["score"]),
            ("选拔集\n更严数据规则", lambda n: strict["selection"][n][0]), ("确认集\n更严数据规则", lambda n: strict["confirmation"][n][0])]
    fig, ax = plt.subplots(figsize=(8, 4.1))
    ax.set_ylim(0, 100)
    at = np.arange(4)
    for k, (n, color, name) in enumerate((("s0_start", OLD, "起点"), ("a3_freq", NEW, "a3"))):
        label_bars(ax, ax.bar(at + (k - 0.5) * 0.38, [f(n) for _, f in rows], 0.36, color=color, label=name))
    ax.set_xticks(at, [t for t, _ in rows])
    ax.set(ylabel="综合分（3 个种子平均）", title="四种考法下 a3 都更好，但分数会降")
    ax.legend(frameon=False, ncols=2, loc="upper right")
    save(fig, "09-exams")


def external(_, r):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.1), sharey=True)
    for ax, suite, title in zip(axes, ("blazehttp", "httpparams"), ("BlazeHTTP", "HttpParams")):
        x = r["external"][suite]
        s0, a3 = x["s0_start 0.001"], x["a3_freq 0.001"]
        rows = [("只用起点", s0[0], s0[1], OLD), ("只用 a3", a3[0], a3[1], NEW), ("只用\nCRS+语义引擎", *x["waf"], "#57606a"), ("CRS+语义引擎\n+ a3", a3[2], a3[3], WARM)]
        ax.set_ylim(0, 112)
        label_bars(ax, ax.bar(range(4), [v for _, v, _, _ in rows], 0.6, color=[c for *_, c in rows]), weight="bold")
        for i, (_, v, alarm, _) in enumerate(rows):
            ax.text(i, 4, f"误报\n{alarm:.2f}%", ha="center", color="white", fontsize=9)
        ax.set_xticks(range(4), [t for t, *_ in rows], fontsize=9)
        ax.set_title(title)
    axes[0].set_ylabel("检出率 %")
    fig.suptitle("外部套件（误报预算 0.1%）：单用不如现有 WAF，合用能补漏", y=1.01, fontsize=13)
    save(fig, "10-external")


def tradeoff(d, r):
    cpu = r["cpu_ms"]["ratio_to_start"]
    long = {n: d["length"][n]["0.005"]["holdout"][-1] for n in cpu if n in d["length"]}
    fig, ax = plt.subplots(figsize=(7.8, 4.4))
    ax.axvspan(1.5, 4, color="#fbe9dc", lw=0)
    ax.text(2.75, 76, "超出上限（1.5 倍）", color=WARM, fontsize=10, ha="center")
    text = {"s0_start": "起点", "a3_freq": "a3（最终）", "e1_base": "e1：解码内容\n+ 窗口少重叠", "c1_views_weak": "c1：解码内容", "d1_shape_diff": "d1：再加折叠随机串"}
    for n, name in text.items():
        x, y = cpu[n][1], long[n]
        ax.scatter(x, y, s=80, color=NEW if n == "a3_freq" else OLD if n == "s0_start" else WARM, zorder=3)
        ax.annotate(f"{name}\n{y:.1f}%", (x, y), xytext=(9, 4), textcoords="offset points", fontsize=9, va="bottom" if n != "c1_views_weak" else "top")
    ax.set(xlim=(0.8, 3.2), ylim=(35, 80), xlabel="CPU P95，相对起点的倍数", ylabel="留出来源长字段漏检 %（误报 0.5%）", title="能降长字段漏检的做法，都更耗 CPU")
    ax.grid(color="#eaeef2")
    save(fig, "11-long-miss-cpu")


def main():
    font_manager.fontManager.addfont(FONT)
    plt.rcParams.update({"font.family": font_manager.FontProperties(fname=FONT).get_name(), "axes.unicode_minus": False, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#8c959f", "text.color": INK, "axes.axisbelow": True, "font.size": 10.5, "axes.titlesize": 12})
    if (OUT / "runs").exists():
        NUMBERS.write_text(json.dumps(numbers(), indent=1, ensure_ascii=False) + "\n")
    d, r = json.loads(NUMBERS.read_text()), json.loads(REPORT.read_text())
    ASSETS.mkdir(parents=True, exist_ok=True)
    for draw in (ladder, ranking, caps, curve, classes, trials, length, request, exams, external, tradeoff):
        draw(d, r)
        print(draw.__name__, flush=True)


if __name__ == "__main__":
    main()
