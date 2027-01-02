"""Turn `reports/waf_attack_every_run_v1.json` and the closing reports into the tables of `docs/data/`.

    every_run_tables.py

Reads files of this repository only, so the tables can be rebuilt without the experiment folder.
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs/data"
REPORTS = ROOT / "reports"
LOW, HIGH = "0.001", "0.005"
LABELS = "SQL 表达式/Log4j 路径 XSS Shell 模板 NoSQL SSRF XML 反序列化 LDAP XPath 代码".split()
NOTE = "> 本文由 `experiments/transformer/every_run_tables.py` 生成，**不要手改**。每一列的意思见[数据表说明](README.md)。\n"
CHAMPIONS = dict(student=["s0_start", "a3_freq", "t2_pad3"], cnn=["n0_start", "n1_feed", "j2_shape_slide", "u1_k2data"], transformer=["t0_start", "t3_fold", "d1_long6", "g1_mix", "k2_splicehard"], distill=[])
AGAIN = {"r1_request_b"}  # the same recipe run twice, counted once

# Rounds in the order they were run.
ORDER = dict(student="s a b c d e f r g h t u".split(), cnn="n0 n1_feed c g h i j k l m n o p r w q s u".split(), transformer="t d e f g h i j k l m x n".split(),
             distill="a1 b1 b2 b0 b3 b4".split())
WHAT = {
    "student": dict(
        s0_start="起点：每个抽到的正常请求只随机取 1 个字段", a1_all_benign="正常请求的全部字段，每轮 60 万个", a2_hard="a1 + 每轮 20% 是当前最容易误报的值",
        a3_freq="a2 + 按“多少请求发过它”的平方根抽正常值", a4_augment="a2 + 改写样本", a5_hard40="a2，难例提到 40%", a6_freq_augment="a3 + 改写样本",
        a7_freq1="a3，但按真实次数抽", a8_freq_case="a3 + 保留大小写", a3_again="a3 原样重跑一遍，看波动有多大", b1_epochs6="a3，训练 6 轮",
        b2_weak_classes="a3 + 稀有类别多抽，最多 8 倍", b3_shape="a3 + 折叠长数字和随机串", b4_views="a3 + 解码后的内容也打分", c1_views_weak="b2 + b4",
        c2_views_weak_long="c1 + 训练 6 轮", c3_all="c2 + 折叠", d1_shape_diff="c3 的省算力版：只多看折叠后有变化的片段，窗口重叠 64", d2_shape_diff_3ep="d1，只训练 3 轮",
        e1_base="c1，窗口重叠 64", e2_ema="e1 + 权重平均", e3_drop2="e1，随机丢弃片段 40% → 20%", f1_buckets="e1，片段表 4 倍大", f2_six="e1，片段最长 6 字节",
        f3_wide="e1，网络加宽（96 / 192）", r1_request="整条请求一起判断，底座 a3_again；训练时随机遮住 30% 请求的字段名和位置", r1_request_b="r1 原样重跑，只为补考“换背景”",
        r2_move="r1 + 训练时一半攻击搬进别的正常请求", r3_blind_move="r2，完全不看字段名和位置", r4_move9="r2，搬动比例提到 90%", g1_request="整条请求一起判断，底座 e1_base",
        h1_window="a3，窗口 256，重叠 64", h2_lr="a3，学习率减半", h3_focal0="a3，普通交叉熵损失", h4_overlap="a3，窗口重叠 64", t1_pad1="a3 + 填充样本约 3%",
        t2_pad3="a3 + 填充样本约 9%", t3_pad3hard="t2，难例 40%", u1_k2data="Transformer 擂主 k2 的数据：嵌入同类型正常内容约 3%，难例 40%"),
    "cnn": dict(
        n0_start="起点：以前的 CNN，每条正常请求只取 1 个字段", n1_feed="n0 + Student a3 的喂法，批大小 1,024", c1_native="直接读字节，三层粒度，一次最多看 4,096 字节",
        c2_native_fold="c1 + 折叠长数字和随机串", c3_native_dense="c2 + 要求攻击里每个位置都判成攻击", c4_pretrained="c2，先用正常流量预训练", c5_byte_long="c2 缩小，训练 8 轮",
        g1_local="n1，每格各自判断取最高，去掉整窗口汇总", g2_local_bag="n1 + 每格各自判断，保留整窗口汇总", g3_local_whole="g1，窗口 4,096", h1_slide="g2 + 格子错开 + 去掉位置",
        h2_bytes="h1 + 每 4 字节一格的字节输入", h3_splice="g2 + 把攻击嵌进长正常内容（30%）", h4_source="g2 + 小来源多抽", h5_shape="g2 + 折叠", h6_whole="g2，窗口 4,096",
        i1_splice_even="g2 + 嵌入（40%），正常值也同样嵌入", i2_slide_splice="h1 + 嵌入（40%）", i3_holes="g2 + 随机挖掉连续片段（15%）", i4_noplace="g2 + 去掉位置",
        i5_slideplace="g2 + 格子错开，保留位置", i6_epochs="g2，训练 5 轮", i7_drop="g2，随机丢弃片段 25% → 40%", j1_all="j2 + 嵌入（40%）+ 长值多抽",
        j2_shape_slide="g2 + 折叠 + 格子错开 + 去掉位置", j3_all_holes="j1，嵌入降到 20%，加挖片段", j4_views="j2 + 解码内容（最长 2,048），窗口 2,048",
        k1_pretrained="j2，先用正常流量预训练", k2_bytes="j2 + 每 4 字节一格的字节输入", l1_w80="j4，宽 96 → 80", l2_w80_diff="l1，折叠后没变化的部分不重复看",
        l3_limit1024="j4，解码内容最长 1,024", l4_w80_splice="l1 + 嵌入（15%）", l5_w80_holes="l1 + 挖片段", l6_w80_class="l1 + 稀有类别多抽",
        m1_spot_splice="m2 + 嵌入（40%）", m2_spot="l1 + 远离攻击的位置必须判正常", m3_w64l4="j4，宽 64、四层", m4_case="l1 + 保留大小写", n1_ema="j4 + 权重平均",
        n2_lr="j4，学习率加倍", n3_epochs="j4，训练 5 轮", n4_aux="j4，类别损失的权重 0.3 → 1", o1_syntax="j4 + 语法标签，权重 0.3", o2_syntax1="j4 + 语法标签，权重 1",
        p1_syntax="l3 + 语法标签，权重 1", p2_syntax_lr="p1，学习率加倍", p3_syntax2="p1，语法标签权重 2", p4_j2_syntax="j2 + 语法标签，不加解码内容", r1_holes="p1 + 挖片段",
        r2_w80="p1，宽 96 → 80", r3_splice="p1 + 嵌入（15%）", r4_epochs="p1，训练 5 轮", w1_request="整条请求一起判断，底座 j2", q1_nolocal="j2 去掉逐格判断",
        q2_shape_slideplace="j2 恢复位置信息", q3_shape_noplace="j2 去掉格子错开", s1_pad1="j2 + 填充样本约 3%", s2_pad3="j2 + 填充样本约 9%", s3_pad3hard="s2，难例 40%",
        s4_pad3hardplain="s3，最后一轮不填充", s5_pad3plain="s2，最后一轮不填充", s6_pad1plain="s1，最后一轮不填充", u1_k2data="j2 + Transformer 擂主 k2 的数据：嵌入约 3%，难例 40%"),
    "transformer": dict(
        t0_start="起点：以前的 Transformer，每条正常请求只取 1 个字段", t1_feed="t0 + Student 的喂法，批大小 1,024", t2_rope="t1，绝对位置换成相对位置（旋转位置编码）",
        t3_fold="t2 + 折叠 + 格子错开", t6_cell="t3，不用片段表，直接读字节，8 字节一格", t7_both="t3，片段表和字节一起用", t8_bias="t3，相对位置换一种写法（距离偏置）",
        d1_long6="t3，训练 6 轮", d2_more="t3，每轮正常样本加倍", d3_views="t3 + 解码内容", d4_wide="t3，窗口 2,048", d6_syntax="t3 + 语法标签", d7_hosted="t3 + 嵌入约 15%",
        e1_both6="t7，训练 6 轮", e2_both10="t7，训练 10 轮", e3_views6="e1 + 解码内容", e4_mix6="e1，第一层换成卷积", f1_pre6="e1 + 预训练", f2_attack2="t3，攻击样本重复两遍",
        f3_splice6="e1 + 嵌入约 6%", g1_mix="d1，第一层注意力换成卷积", g2_mixviews="g1 + 解码内容", g3_hard="g1，难例 40%", g4_lr2="g1，学习率加倍", g5_drop="g1，多丢片段",
        g6_lrhalf="g1，学习率减半", h1_premix="g1 + 预训练", i1_lr2="g2，学习率加倍", i2_pre="g2 + 预训练", i3_splice="g2 + 嵌入约 3%", i4_prelr2="i2，学习率加倍", i5_both="g2 + 字节输入",
        j1_pre128="i2，解码内容最长 128", k1_splicelong="h1 + 嵌入约 3% + 长值多抽", k2_splicehard="g1 + 预训练 + 嵌入约 3% + 难例 40%", k3_splicelonghard="k2 + 长值多抽",
        k4_pre10="h1，训练 10 轮", k5_prelong="h1，预训练时多看长内容", l1_pad1="k2，嵌入改成四种填充，约 3%", l2_pad3="k2，四种填充，约 9%", l3_pad6="k2，四种填充，约 18%",
        l4_pad3plain="l2，最后两轮不填充", m1_pad1plain2="l1，最后两轮不填充", m2_pad1plain1="l1，最后一轮不填充", m3_pad1longplain2="m1 + 长值多抽", x1_noinit="k2 去掉预训练",
        x2_nosplice="k2 去掉嵌入", x3_nohard="k2 难例回到 20%", n1_l3="k2，注意力 1 层 → 2 层", n2_l4="k2，注意力 1 层 → 3 层", n3_h8="k2，4 个头 → 8 个头", n4_l4h8="k2，注意力 3 层、8 个头"),
    "distill": dict(
        a1_labelled="老师只在有标签的数据上教", b1_mixed="a1 + 每轮 30 万条拼接内容，由老师判断", b2_split="有标签的听标签，拼接内容听老师", b0_rule="b2 的对照：拼接内容不用老师，按规则打标签",
        b3_padded="b2，老师换成抗填充的（k2 + s1），30% 拼接内容做成填充版", b4_patient="b3，轮数和拼接内容都加倍"),
}
# What a recipe option does, for `docs/data/README.md`.
OPTIONS = dict(
    benign="`base`：每个抽到的正常请求取 1 个字段；`all`：正常请求的全部字段", benign_per_epoch="每轮抽多少个正常值", hard_share="每轮正常值里，有多大比例是模型当前最容易误报的",
    freq_power="抽正常值的机会正比于（发过它的请求数）的几次方；0 是每个值机会相同，1 是按真实次数", length_power="再乘上长度的几次方，长值多抽", attack_repeat="每轮把攻击重复几遍",
    class_power="稀有攻击类别多抽，数字越大补得越多", source_power="样本少的攻击来源多抽", augment="一个样本换成加工副本的概率；之后还有筛选，实际换掉的更少",
    copies="用哪种加工副本：`augmented` 改写，`spliced` 嵌入长正常内容，`hosted` 嵌入同类型的长正常内容，`padded` 四种填充", even_copies="攻击和正常值按同样的比例换成副本",
    plain_last="最后几轮只用原始样本", window="一个窗口多少字节", overlap="相邻窗口重叠多少字节", lowercase="先转成小写", shape="多看一份“长数字和随机串折叠后”的片段", shape_diff="折叠后没有变化的片段不再重复看",
    views="解码后的内容（URL、Base64 等）也打分", view_limit="解码内容最长多少字节", max_n="片段最长几个字节", buckets="片段表的大小", dim="每个片段的向量宽度", hidden="中间层宽度",
    epochs="训练几轮", batch="每步多少样本", lr="学习率", drop="训练时随机丢掉多大比例的片段", focal="焦点损失的强度；0 就是普通交叉熵", aux="“是哪一类攻击”这个辅助任务的权重", ema="用训练过程中的权重平均",
    net="`patch`：片段按格输入；`byte`：直接读字节的卷积网络", front="输入用片段（`gram`）、字节（`byte`）还是两个都用（`both`）", cell="字节输入时，几个字节合成一格", layers="层数", width="每格向量的宽度",
    kernel="卷积一次看几格", head="`pool`：整窗口汇总后判断；`local`：每格各自判断取最高；`both`：两个都要", bag="再加一个不看顺序的整窗口片段汇总", slide="训练时，格子的起点随机错开", place="输入里加入位置信息",
    holes="训练时随机挖掉连续的片段，占多大比例", spot="要求看不到攻击的位置判正常，损失权重", dense="要求攻击里每个位置都判成攻击，损失权重", byte_fold="字节输入也折叠一份", stem="字节网络的起始宽度", fine="字节网络细粒度层数",
    syntax="训练时多问一句“这段内容符合哪些攻击语言的语法”，损失权重", init="从哪个预训练模型开始", heads="注意力头数", near="注意力怎么知道距离：空是只靠位置向量，`rope` 是旋转位置编码，`bias` 是距离偏置",
    plan="每层用什么：`c` 卷积，`a` 注意力；空是全部用注意力", request="整条请求模型：每轮多少条请求", move="训练时，多大比例的攻击搬进别的正常请求", hide="训练时，随机遮住多大比例请求的字段名和位置",
    teacher="`k2_j2`：Transformer k2 和 CNN j2 平均；`k2_s1`：k2 和 CNN s1 平均；`rule`：没有老师，按规则打标签", soft="有标签的数据上，老师的权重（标签是 1）", free="每轮加多少条没有标签的拼接内容", heat="温度：比较前分数先除以它",
    repeat_cap="一个攻击样本每轮最多重复几遍", min_n="片段最短几个字节", decay="权重衰减，防止权重过大", smooth="标签平滑；0 是不用", attack_weight="攻击样本在损失里的权重", patch="一格多少字节",
    grow="卷积每深一层，看的间隔扩大几倍", byte_dim="每个字节的向量宽度", dropout="训练时随机关掉多大比例的中间值", coarse="字节网络粗粒度层数", shift="字节网络训练时，格子的起点随机错开",
    lag="每字节一个位置时，每个位置直接看到前几个字节")
PILOT = dict(
    input512=dict(student_raw="Student，只看原值", student_decode="Student + 解码内容", student_type="Student + 解码内容 + 字段类型", student_local="Student + 解码内容 + 类型 + 局部结构",
                  cnn_local="CNN，输入同上一行", transformer_local="Transformer，输入同上", teacher_local="DeBERTa xsmall，输入同上"),
    shell_pilot=dict(metadata_attention="只看字段名和请求结构，不看内容", cnn_max="CNN，取最可疑字段的分数", cnn_pool="CNN + 整请求简单汇总", cnn_attention="CNN + 整请求注意力汇总",
                     cnn_syntax_pool="CNN + 语法辅助任务 + 简单汇总", cnn_syntax_attention="CNN + 语法辅助任务 + 注意力汇总", transformer_max="Transformer，取最可疑字段的分数",
                     transformer_attention="Transformer + 注意力汇总", transformer_syntax_attention="Transformer + 语法辅助任务 + 注意力汇总"),
    shell_full=dict(blocked="整条请求一次输入，注意力不能跨字段", full="整条请求一次输入，注意力可以跨字段", nohost="full，把 Host 的值遮掉", transformer_attention="对照：逐字段 Transformer + 注意力汇总",
                    cnn_syntax_pool="对照：CNN + 语法辅助 + 简单汇总", cnn_syntax_attention="对照：CNN + 语法辅助 + 注意力汇总"),
    shell_train=dict(base="底座：CNN + 语法辅助 + 简单汇总", hard="难的正常样本加大权重", rank="加排序损失：攻击要排在难的正常样本前面", mask="30% 的请求遮住字段名和结构", focal="焦点损失",
                     **{"continue": "base 再训练 2 轮，字段模型不动"}, joint="再训练 2 轮，字段模型一起微调", joint_targets="joint + 告诉它攻击在哪个字段", mask_continue="mask 再训练 2 轮，字段模型不动",
                     mask_joint="mask 再训练 2 轮，字段模型一起微调"),
    shell_ablate=dict(student="Student：2–5 字节的片段表，转小写", tiny="Student，片段表缩到 256 格", medium="Student，片段表缩到 4,096 格", nodrop="Student，训练时不丢片段", case="Student，保留大小写",
                      unigram="Student，只看单个字节", fastlr="Student，学习率加倍", student_syntax="Student + 语法辅助任务", cnn="CNN", cnn_syntax="CNN + 语法辅助任务", cnn_lower="CNN，转小写",
                      transformer="Transformer：一个字节一个位置", transformer_syntax="Transformer + 语法辅助任务", t_lower="Transformer，转小写", rope="Transformer，旋转位置编码",
                      near="Transformer，注意力只看前后 16 字节", rope_near="rope + near", wide="Transformer，宽 32 → 64", longer="Transformer，训练 7 → 14 轮", sqrt="Transformer，平均改成除以 √长度",
                      ngram_t="Transformer + 片段表输入", frozen_t="ngram_t，但片段表不训练", shift="Transformer，每个位置直接看到前 1–3 个字节，不加参数"),
)
SUITES = dict(blaze_white="BlazeHTTP 正常请求", csic_normal="CSIC 正常请求", params_normal="HttpParams 正常请求", params_shell="HttpParams 里的 Shell 攻击", temporal_shell="之后时间段新出现的 Shell 攻击",
              normal_total="三个正常集合计", normal_over512="其中有字段超过 512 字节的正常请求", normal_parse_incomplete="其中没能完整解析的正常请求", params_unseen="HttpParams Shell，去掉和训练字段重复的",
              temporal_minimal_probe="新时间段里，只有极简探测的", temporal_strong_construct="新时间段里，有明显 Shell 写法的")


def num(x, digits=2):
    """Numbers with a real minus sign, text as it is."""
    return "" if x is None else x if isinstance(x, str) else str(x).replace("-", "−") if isinstance(x, int) else f"{round(x, digits) + 0.0:.{digits}f}".replace("-", "−")


def signed(x, digits=2):
    return ("+" if round(x, digits) > 0 else "") + num(float(x), digits)


def span(x):
    return f"[{num(x[0])}, {num(x[1])}]"


def table(head, rows, left=1):
    """Markdown table; the first `left` columns hold text."""
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * left + "---:|" * (len(head) - left)]
    return "\n".join(lines + ["| " + " | ".join(num(c) for c in r) + " |" for r in rows]) + "\n"


def fold(title, text):
    return f"<details>\n<summary>{title}</summary>\n\n{text}\n</details>\n"


def code(path, name):
    return f"**`{name}`**" if name in CHAMPIONS[path] else f"`{name}`"


def place(path, name):
    keys = ORDER[path]
    hit = max((k for k in keys if name.startswith(k)), key=len, default=None)
    order = ("a1 a2 a5 a4 a3_f a6 a7 a8 a3_a".split() if path == "student" and name[0] == "a" else [])
    return keys.index(hit), next((i for i, k in enumerate(order) if name.startswith(k)), 0), name


class Runs:
    def __init__(self, doc):
        self.doc = doc
        self.runs = doc["runs"]
        self.first = {(r["path"], r["name"]): r for r in reversed(self.runs)}

    def of(self, path):
        return sorted((r for r in self.runs if r["path"] == path), key=lambda r: (place(path, r["name"]), r["judged"] != "as is"))

    def recipe(self, path, name):
        row = self.first[path, name]
        return row["recipe"] if "recipe" in row else self.recipe("student" if path == "distill" else path, row["against"]) | row["changes"]

    def changes(self, row):
        """Options that differ from the champion, old and new."""
        if "changes" not in row:
            return ""
        old = self.recipe("student" if row["path"] == "distill" else row["path"], row["against"])
        show = lambda v: "空" if v == "" else str(v).replace("../distill/mixed_padded", "拼接+填充").replace("../distill/mixed", "拼接")
        return "<br>".join(f"`{k}` {show(old[k]) + ' → ' if k in old else ''}{show(v)}" for k, v in row["changes"].items()) or "没有改动"


def title(row):
    return code(row["path"], row["name"]) + ("（换背景）" if row["judged"] != "as is" else "")


BUDGET_HEAD = "选拔 13 类平均, 没见过的来源 13 类平均, 选拔 总检出, 选拔里的新来源, 和训练都不像的攻击, 没见过的来源 总检出, 选拔 长攻击漏检, 没见过的来源 长攻击漏检, 实际误报, 长字段误报, 长请求误报, 真实站点误报, 其他正常误报".split(", ")
BUDGET_KEYS = "select_macro holdout_macro detected new_source novel hold_detected long_miss hold_long_miss alarm long_benign_alarm long_request_alarm real_site_alarm other_alarm".split()
SHORT_HEAD = "选拔 13 类, 新来源 13 类, 选拔长漏检, 新来源长漏检, 误报, 长字段误报".split(", ")
SHORT_KEYS = "select_macro holdout_macro long_miss hold_long_miss alarm long_benign_alarm".split()
ALARMS = {"alarm", "long_benign_alarm", "long_request_alarm", "real_site_alarm", "other_alarm"}


def figures(x, keys):
    return [num(float(x[k]), 3 if k in ALARMS else 2) if k in x else "" for k in keys]


def main_tables(doc, path):
    rows, text = doc.of(path), []
    text.append("## 1. 改了什么，比擂主好多少\n\n**粗体是当过擂主的做法。**“参数”是和当时擂主不同的地方，旧值 → 新值。“比擂主”是封顶分之差，只比相同的种子；方括号是 95% 置信区间，"
                "区间含 0 就不能说更好。**只跑 1 个种子的，只用来筛选**：擂主的种子 1 可能偏弱或偏强，所以多给一列“比擂主 3 种子平均”。\n")
    body = []
    for r in rows:
        d = r.get("difference")
        body.append([title(r), WHAT[path][r["name"]], doc.changes(r), " ".join(r["seeds"]), r["mean"]["score"], r["mean"]["caps"]["10"], " / ".join(num(s["caps"]["10"]) for s in r["seeds"].values()),
                     f"`{r['against']}`" if d else "", f"{signed(d['same_seeds'])} {span(d['ci95'])}" if d else "", " / ".join(signed(x) for x in d["per_seed"]) if d else "", signed(d["to_champion_average"]) if d else ""])
    text.append(table("做法 改了什么 参数 种子 综合分 封顶分 每个种子的封顶分 当时的擂主 比擂主，同种子 每个种子的差 比擂主平均".split(), body, 3))
    bases = [r for r in rows if "field_model" in r]
    if bases:
        text.append("**整条请求的模型，和自己的底座比。**“换背景”是把没见过的攻击搬进真实的正常请求再考，底座也同样搬一遍。直接计分的涨幅里，有一部分只是认出了请求来自哪里。\n")
        text.append(table(["做法", "底座", "底座综合分", "底座封顶分", "这个做法的封顶分", "比底座，封顶分"], [[title(r), f"`{b['name']}`", b["score"], b["caps"]["10"], r["mean"]["caps"]["10"],
                          f"{signed(b['gain_same_seeds'])} {span(b['ci95'])}"] for r in bases for b in [r["field_model"]]], 2))
    for i, (b, name) in enumerate(((LOW, "0.1%"), (HIGH, "0.5%")), 2):
        text.append(f"## {i}. 误报预算 {name} 的全部指标\n\n几个种子的平均，单位 %。检出越高越好，漏检和误报越低越好。\n")
        text.append(table(["做法", *BUDGET_HEAD], [[title(r), *figures(r["mean"][b], BUDGET_KEYS)] for r in rows]))
    text.append("## 4. 换一种封顶，结论变不变\n\n综合分，同一个值最多算 3、10、30 次，或者不封顶。\n")
    text.append(table("做法 最多3次 最多10次 最多30次 不封顶 不封顶时比擂主的95%区间".split(), [[title(r), *[r["mean"]["caps"][c] for c in ("3", "10", "30", "None")],
                      span(r["difference"]["every_request_ci95"]) if "difference" in r else ""] for r in rows]))
    text.append("## 5. 每个种子的数据\n\n表头的 0.1%、0.5% 是误报预算。\n")
    text.append(fold("展开", table(["做法", "种子", "综合分", "封顶分", *[f"0.1% {h}" for h in SHORT_HEAD], *[f"0.5% {h}" for h in SHORT_HEAD]],
                                 [[title(r), s, x["score"], x["caps"]["10"], *figures(x[LOW], SHORT_KEYS), *figures(x[HIGH], SHORT_KEYS)] for r in rows for s, x in r["seeds"].items()])))
    text.append("## 6. 13 类攻击各检出多少\n\n几个种子的平均，单位 %。选拔集里 XPath、反序列化、LDAP、NoSQL 都不到 100 条，差几个百分点可能只是一两条攻击。\n")
    for b, name in ((HIGH, "0.5%"), (LOW, "0.1%")):
        for key, where in (("select_class", "选拔集"), ("holdout_class", "没见过的来源")):
            text.append(fold(f"{where}，误报预算 {name}", table(["做法", *LABELS], [[title(r), *[num(x, 1) for x in r["mean"][b][key]]] for r in rows])))
    hidden = [r for r in rows if "hidden_in_padding" in r]
    if hidden:
        text.append("## 7. 短攻击藏进长内容，还能认出多少\n\n2,000 条没训练过的短攻击，单独考一遍，再塞进 6 种长内容里各考一遍，单位 %。`real`、`words`、`form`、`run` 是训练里可能出现过的填充，`letters`、`json` 从没训练过。"
                    "“正常值误报”是把正常短值同样塞进去；“纯重复字符误报”是一长串同一个字符被当成攻击。没列出的做法没有测。\n")
        kinds = "real words form run letters json".split()
        for b, name in ((HIGH, "0.5%"), (LOW, "0.1%")):
            head = ["做法", "种子数", "单独", *[f"{k} 1K" for k in kinds], *[f"{k} 8K" for k in kinds[1:]], "练过的平均", "没练过的平均", "最差", "正常值误报", "纯重复字符误报"]
            keys = ["attack/alone/0", *[f"attack/{k}/1024" for k in kinds], *[f"attack/{k}/8192" for k in kinds[1:]], "trained", "new", "worst", "benign", "padding/every byte/0"]
            text.append(f"误报预算 {name}：\n\n" + table(head, [[title(r), len(r["seeds"]), *[num(float(r["hidden_in_padding"][b][k]), 2 if k == "benign" else 1) for k in keys]] for r in hidden]))
    return text


def cost(path, n):
    """CPU as far as it was measured. Each report is one session, milliseconds of different sessions differ a little."""
    text = [f"## {n}. CPU\n\n单线程，处理一条已经解析好的请求，单位毫秒。**只测了擂主、起点和少数候选**，其他做法没有测。不同批次的毫秒数会差一点，比较时看同一张表里的倍数。\n"]
    if path == "distill":
        return [text[0] + "\n学生的结构和 `t2_pad3` 完全一样，所以耗时相同：P50 0.86、P95 3.45。老师只离线用，没有按同样的方法测。\n"]
    c = json.loads((REPORTS / f"waf_attack_{path}_path_v1.json").read_text())["cpu_ms"]
    rows = []
    for name in dict.fromkeys([*[k for k in c if isinstance(c[k], list) and k != "columns"], *c.get("ratio_to_start", {})]):
        v = c.get(name, [])
        ratio = v[2:] or c.get("ratio_to_start", {}).get(name, [])
        rows.append([code(path, name), *(v[:2] or ["", ""]), *(ratio or ["", ""])])
    text.append(table(["做法", "P50", "P95", "P50 是起点的几倍", "P95 是起点的几倍"], rows))
    if path == "student":
        text.append("这张表是最早测的，用的是另一段计时代码，毫秒数不能和 CNN、Transformer 的表直接比；同一段代码测出来 `a3_freq` 是 P50 0.86、P95 3.48。\n")
    return text


def training(doc, path, n):
    rows = [r for r in doc.of(path) if r["judged"] == "as is"]
    text = [f"## {n}. 每轮的训练损失和耗时\n\n每个种子训练 4 个模型：一个用全部数据，三个各去掉一组来源（用来考“没见过的来源”）。箭头从第 1 轮到最后一轮。**损失低不代表成绩好**，混入填充、难例后题目变难，损失本来就会高。"
            "耗时是 4 个模型加打分的总时间；很多训练是同时在一张显卡上跑的，只能看个大概。\n"]
    body = []
    arrow = lambda x: " → ".join(f"{v:.4f}" for v in x or [])
    for r in rows:
        for s in r["seeds"]:
            loss, time = (r["loss"] or {}).get(s) or {}, (r["seconds"] or {}).get(s)
            if loss or time:
                body.append([title(r), s, arrow(loss.get("all")), *[arrow(loss.get(f"without group {k}")) for k in (1, 2, 3)], time])
    if body:
        text.append(fold("展开", table("做法 种子 全部数据 去掉第1组 去掉第2组 去掉第3组 耗时（秒）".split(), body, 6)))
    lost = [f"`{r['name']}`" for r in rows if not r["loss"]]
    if lost:
        text.append(f"**没留下训练日志的**（只有最后的成绩）：{'、'.join(lost)}。\n")
    for name, x in doc.doc["unfinished"].items():
        if name.startswith(path + ":"):
            runs = "；".join(f"种子 {s}：{arrow(v.get('all'))}" for s, v in (x["loss"] or {}).items())
            text.append(f"**没跑完、没有成绩**：`{name.split(':')[1]}`，全部数据的损失 {runs}。\n")
    return text


EXAM_HEAD = "13 类平均, 没见过的来源 13 类平均, 长攻击漏检, 没见过的来源 长攻击漏检, 实际误报, 长字段误报".split(", ")


def exam_table(named):
    body = []
    if all(isinstance(x, list) for _, x in named):
        return table(["做法", "综合分", "封顶分"], [[name, *x[:2]] for name, x in named])
    for name, x in named:
        if isinstance(x, list):
            body.append([name, *x[:2], *[""] * 12])
        else:
            body.append([name, x["score"], x.get("score_capped_10", x.get("caps", {}).get("10")), *figures(x[LOW], SHORT_KEYS), *figures(x[HIGH], SHORT_KEYS)])
    return table(["做法", "综合分", "封顶分", *[f"0.1% {h}" for h in EXAM_HEAD], *[f"0.5% {h}" for h in EXAM_HEAD]], body)


def only(x):
    return [(f"`{k}`", v) for k, v in x.items() if isinstance(v, dict) and "score" in v or isinstance(v, list) and k != "columns"]


def differences(x):
    """Every entry with a paired difference, whatever the nesting."""
    return [[f"`{k}`", signed(v["delta"]), span(v["ci95"]), " / ".join(signed(d) for d in v["per_seed"]), *[f"{signed(v['by_budget'][b]['delta'])} {span(v['by_budget'][b]['ci95'])}" if "by_budget" in v else "" for b in (LOW, HIGH)]]
            for k, v in x.items() if isinstance(v, dict) and "delta" in v]


DIFF = "谁减谁 封顶分之差 95%区间 每个种子 0.1%档 0.5%档".split()


def changed(x):
    wide = [k for k in ("ci98_75", "ci95_seeds_drawn_too") if any(k in v for v in x.values() if isinstance(v, dict))]
    if not wide:
        return table(DIFF, differences(x))
    names = dict(ci98_75="98.75% 区间（一次比 4 个，要更严）", ci95_seeds_drawn_too="95% 区间，种子也一起重抽")
    return table([*DIFF[:4], *[names[k] for k in wide]], [r[:4] + [span(x[r[0].strip("`")][k]) if k in x[r[0].strip("`")] else "" for k in wide] for r in differences(x)])


def outside(x):
    text = []
    for suite, rows in x.items():
        if suite == "note":
            continue
        body = [["现在的 WAF", *rows["waf"], "", ""]] if "waf" in rows else []
        body += [[f"`{k.rsplit(' ', 1)[0]}`，预算 {float(k.rsplit(' ', 1)[1]) * 100:.1f}%", *v, *[""] * (4 - len(v))] for k, v in rows.items() if k != "waf"]
        if not any(row[3] for row in body):
            body = [row[:3] for row in body]
        text.append(f"{dict(blazehttp='BlazeHTTP', httpparams='HttpParams', csic='CSIC').get(suite, suite)}：\n\n" + table(["做法", "检出 %", "误报 %", "和 WAF 合用 检出 %", "和 WAF 合用 误报 %"][: len(body[0])], body))
    return text


def classes(x):
    get = lambda v: list(v.values()) if isinstance(v, dict) else v
    return table(["做法", "预算", *LABELS], [[name, p, *[num(float(c), 1) for c in get(v[b][key])]] for name, v in only(x) if isinstance(v, dict) for b, p in ((LOW, "0.1%"), (HIGH, "0.5%"))
                                          for key in ("select_class",)], 2)


def closing(path, n):
    """The tests that only champions took, from the report of the path."""
    d = json.loads((REPORTS / f"waf_attack_{path}_path_v1.json").read_text())
    text = [f"## {n}. 只有擂主和对照才做的测试\n\n这些测试不参与挑选。来源：`reports/waf_attack_{path}_path_v1.json`。\n", f"### {n}.1 选拔集和确认集\n\n确认集的题目和选拔集不重复，定下擂主后才打开。\n", "选拔集：\n\n" + exam_table(only(d["selection_half"])),
            "确认集：\n\n" + exam_table(only(d["confirmation_half"])), fold("确认集，13 类攻击各检出多少", classes(d["confirmation_half"]))]
    moved = [(k, v["cutoff_from_selection_half"]) for k, v in d["confirmation_half"].items() if isinstance(v, dict) and "cutoff_from_selection_half" in v]
    if moved:
        text.append("把选拔集上定的阈值直接用到确认集，实际误报和检出：\n\n" + carried(moved))
    strict = d["without_benign_values_shared_with_validation"]
    text.append(f"### {n}.2 更严的数据规则\n\n验证集里出现过的正常值，一个都不许出现在训练里；全部重新训练。\n\n选拔集：\n\n" + exam_table(only(strict["selection"])) + "\n确认集：\n\n" + exam_table(only(strict["confirmation"])))
    k = 3
    if "gain_capped_10" in d["confirmation_half"]:
        text.append(f"### {n}.{k} 擂主减起点\n\n确认集，封顶分：\n\n" + table(DIFF[:4], [r[:4] for r in differences({"a3_freq − s0_start": d["confirmation_half"]["gain_capped_10"]})]))
        k += 1
    minus = d.get("champion_minus") or {e: {"student:a3_freq": v} for e, v in d.get("gain_on_student_capped_10", {}).items() if isinstance(v, dict)}
    if minus:
        exams = dict(selection_half="选拔集", confirmation_half="确认集", selection_strict="选拔集，更严规则", confirmation_strict="确认集，更严规则")
        rows = [[label, *r] for e, label in exams.items() for r in differences({f"{d['champion']['name']} − {o}": v for o, v in minus[e].items()})]
        text.append(f"### {n}.{k} 和对手的差距\n\n" + table(["考卷", *DIFF], rows, 2))
        k += 1
    for key, label in (("ablation", "从擂主里逐项去掉"), ("more_layers_or_heads", "加注意力层、加头")):
        if key in d:
            text.append(f"### {n}.{k} {label}\n\n" + ("擂主 `k2_splicehard` 减去“少了这一项”的模型，**正数说明这一项有用**。\n\n" if key == "ablation" else "") + changed(d[key]))
            k += 1
    if "harmless_fields_do_not_count" in d:
        text.append(f"### {n}.{k} 只靠正常字段碰巧报警的，不算认出\n\n一条攻击请求里，如果只是正常请求也有的字段报了警，就算漏掉。\n\n" + clean(d["harmless_fields_do_not_count"]))
        k += 1
    if "with_waf" in d:
        w = d["with_waf"]
        text.append(f"### {n}.{k} 和现在的 WAF 一起用\n\n只作参考，挑选模型时不看它。\n")
        for half, label in (("selection_half", "选拔集"), ("confirmation_half", "确认集")):
            x = w[half]
            text.append(f"{label}：{x['attacks']:,} 条攻击，WAF 单独漏 {x['waf_missed']} 条（长的 {x['waf_missed_long']} 条），13 类平均检出 {x['waf_macro']}%，误报 {x['waf_alarm']}%。\n\n" + table(
                ["做法", "合用后还漏几条", "其中长攻击", "合用 13 类平均检出 %", "多出来的误报 %"], [[f"`{a.rsplit(' ', 1)[0]}`，预算 {float(a.rsplit(' ', 1)[1]) * 100:.1f}%", num(v[0], 1), num(v[1], 1), v[2], num(v[3], 3)]
                                                                                    for a, v in x.items() if isinstance(v, list)]))
        k += 1
    text.append(f"### {n}.{k} 外部套件\n\n三套公开数据，训练和挑选都没用过。\n")
    return text + outside(d["external"])


def carried(moved):
    """Cutoffs of the selection half used as they are on the confirmation half."""
    keys = ["macro", "detected", "long_miss", "alarm"]
    row = lambda v: [num(float(x), 3 if k == "alarm" else 2) for k, x in zip(keys, [v[k] for k in keys] if isinstance(v, dict) else v)]
    return table(["做法", *[f"{b} {h}" for b in ("0.1%", "0.5%") for h in ("13 类平均", "总检出", "长攻击漏检", "实际误报")]], [[f"`{k}`", *row(v[LOW]), *row(v[HIGH])] for k, v in moved])


def clean(x):
    if "select" not in x:
        return table(["做法", "照常算 封顶分", "不算碰巧 封顶分", "擂主减它，照常算", "擂主减它，不算碰巧"], [[f"`{k}`", v["as_is"]["score_capped_10"], v["clean"]["score_capped_10"], *[
            f"{signed(d['delta'])} {span(d['ci95'])}" if (d := v[w]["first_minus_this"]) else "" for w in ("as_is", "clean")]] for k, v in x.items() if isinstance(v, dict)])
    head = ["做法", "照常算 综合分", "照常算 封顶分", "不算碰巧 综合分", "不算碰巧 封顶分", "比擂主，不算碰巧"]
    rows = lambda y: [[f"`{k}`", *v["as_is"], *v["clean"], f"{signed(d['delta'])} {span(d['ci95'])}" if (d := v.get("clean_difference")) else ""] for k, v in y.items()]
    source = x["by_source"]
    names = list(next(iter(source.values()))["as_is"])
    return "确认集：\n\n" + table(head, rows(x["confirm"])) + "\n" + fold("选拔集，Student 和 CNN 的所有做法", table(head, rows(x["select"]))) + "\n" + fold(
        "没见过的 18 个来源，每个种子各检出多少（预算 0.5%）", table(["来源", *[f"`{k}`{w}" for k in source for w in ("", "，不算碰巧")]], [
            [f"`{s}`", *[" / ".join(num(float(y), 1) for y in source[k][w][s]) for k in source for w in ("as_is", "clean")]] for s in names]))


def final_part(n):
    """The last comparison between the paths."""
    d = json.loads((REPORTS / "waf_attack_final_v1.json").read_text())
    text = [f"## {n}. 三条路径的最终对比\n\n来源：`reports/waf_attack_final_v1.json`。规则在打开 CNN 的确认集成绩之前就定好：默认选 `k2_splicehard`，除非 CNN 在确认集上更好而且区间大于 0。\n"]
    for key, label in (("selection_half", "选拔集"), ("confirmation_half", "确认集")):
        text.append(f"{label}：\n\n" + exam_table(only(d[key])) + "\n" + table(DIFF[:4], [r[:4] for r in differences(d[key]["pairs"])]))
        text.append(fold(f"{label}，13 类攻击各检出多少", classes(d[key])))
    text.append("耗时，单线程，毫秒：\n\n" + table(["做法", "P50", "P95", "P99"], [[f"`{k}`", *v] for k, v in d["cpu_ms"].items() if isinstance(v, list) and k != "columns"]))
    return text + outside(d["external"])


def teacher_part(doc, n):
    d = json.loads((REPORTS / "waf_attack_final_v1.json").read_text())["teacher"]
    t = doc.doc["teachers"]
    text = [f"## {n}. DeBERTa 老师\n\n老师训练一次要几小时，所以只跑种子 1、只考选拔集和第 1 组没见过的来源，**分数不能和上面的综合分直接比**。`k2` 用同样的考法重新算了一遍。同一个值最多算 10 次。\n"]
    text.append(table("模型, 选拔 0.1%, 第 1 组 0.1%, 选拔 0.5%, 第 1 组 0.5%, 四项平均, 长字段误报 0.5%".split(", "), [[f"`{k}`", *v] for k, v in d.items() if isinstance(v, list) and k not in ("columns",)]))
    text.append("`+` 是两个模型的分数取平均。`k2_splicehard` 是 3 个种子的平均。\n\n" + table(["谁减谁", "四项平均之差", "95% 区间（不含种子之间的波动）"], [[f"`{k}`", signed(v["delta"]), span(v["interval95"])] for k, v in d["differences"].items()]))
    head = ["模型", "预算", "选拔 长攻击漏检", "第 1 组 长攻击漏检", "长字段误报"]
    text.append(table(head, [[f"`{k}`", p, x[b]["long_miss"], x[b]["group1_long_miss"], x[b]["long_benign_alarm"]] for k, x in t["scores"].items() for b, p in ((LOW, "0.1%"), (HIGH, "0.5%"))], 2))
    for key, where in (("select_class", "选拔集"), ("group1_class", "第 1 组没见过的来源")):
        text.append(f"{where}，13 类攻击各检出多少：\n\n" + table(["模型", "预算", *LABELS], [[f"`{k}`", p, *[num(float(c), 1) for c in x[b][key]]] for k, x in t["scores"].items() for b, p in ((LOW, "0.1%"), (HIGH, "0.5%"))], 2))
    names = dict(deberta_pad="deberta-v3-xsmall", deberta_base="deberta-v3-base")
    arrow = lambda x: " → ".join(f"{v:.4f}" for v in x)
    text.append("每轮的训练损失：\n\n" + table(["模型", "种子", "训练数据", "损失"], [[f"`{names.get(k, k)}`", s, "全部" if g == "all" else f"去掉第 {g[-1]} 组", arrow(v)] for k, x in t["loss"].items() for s, y in x.items() for g, v in y.items()], 4))
    return text


PILOT_HEAD = dict(
    budget="误报预算 %", fpr="实际误报", recall="检出", unseen="新来源检出", long_miss="长攻击漏检", matched_recall="同误报 检出", matched_unseen="同误报 新来源", matched_long_miss="同误报 长漏检", technical_fpr="技术类正常请求误报",
    oof_fpr="五折 误报", fold_recall="五折 检出", fold_unseen="五折 新来源", fold_long_miss="五折 长漏检", cpu_p50_ms="CPU P50 毫秒", cpu_p95_ms="CPU P95 毫秒", matched_novel="同误报 不像训练的", matched_short="同误报 ≤128 字节",
    matched_mid="同误报 129–512 字节", head="怎么汇总", scope="哪些请求", seed="种子", calibration_budget_pct="误报预算 %", recall_pct="检出", false_positive_pct="实际误报", unseen_recall_pct="新来源检出", long_request_miss_pct="长攻击漏检",
    matched_recall_pct="同误报 检出", matched_unseen_recall_pct="同误报 新来源", matched_long_miss_pct="同误报 长漏检", n="请求数", reviewed="送复核", review_pct="送复核 %", student_flags="Student 报警", student_pct="Student 报警 %",
    cascade_flags="级联报警", cascade_pct="级联报警 %", not_reviewed="没送复核", stage2_not_flagged="复核后放行", total_p50_ms="P50 毫秒", total_p95_ms="P95 毫秒", total_p99_ms="P99 毫秒")
VALUES = dict(max="取最可疑字段", pool="整请求简单汇总", all="全部", single="只有一个窗口的", multi="要切成多个窗口的")


def pilot_table(rows, key, names):
    fields = [k for k in rows[0] if k not in (key, "seed")]
    first = [k for k in ("head", "scope") if k in fields]
    rest = [k for k in fields if k not in first]
    show = lambda k, v: f"{v * 100:.1f}" if k == "budget" else VALUES.get(v, v) if isinstance(v, str) else None if v is None else num(float(v), 3 if "ms" in k or "fpr" in k or "false" in k else 2) if k not in (
        "n", "reviewed", "student_flags", "cascade_flags", "not_reviewed", "stage2_not_flagged") else f"{int(v):,}"
    return table(["做法", "改了什么", *[PILOT_HEAD[k] for k in first + rest]], [[f"`{r[key]}`", names[r[key]], *[show(k, r[k]) for k in first + rest]] for r in rows], 2 + len(first))


def shell_page(doc):
    p = doc.doc["pilots"]
    parts = {"recall": "检出", "unseen": "新来源", "mid_recall": "129–512 字节", "long_recall": "长攻击检出", "fpr": "误报", "attacks": "检出", "benign": "误报", "new_source": "新来源", "novel": "不像训练的"}
    text = ["# 数据：正式比较之前的小规模探索\n", NOTE,
            "时间：2026-12-31 晚到 2027-01-01 凌晨。先用全部类别比较了 512 字节窗口的几种输入，再**只拿 Shell 这一类**快速试模型和训练方法，因为规模小，一轮只要几分钟。为什么这么做、得出了什么，见 [13 篇第 1、2 节](../13-how-we-got-here.md#1-起点四种模型一起比却比不清楚)。\n",
            "**这里的数字不能和四条路径的表直接比**：考卷、正常流量、计分方法都不同，Shell 部分还只有 1 个种子。\n",
            "“同误报”是事后把各模型调到完全相同的误报率再比，只用来比较模型，不能当上线成绩。CPU 含请求切窗口和模型，不含 HTTP 解析；不同小节的计时方法不同，只在同一张表里比。\n"]
    x = p["input512"]
    text.append("## 1. 全部类别，512 字节窗口：换输入，还是换模型\n\n训练 222,079 个字段，其中攻击 53,034 个。考卷 21,066 条攻击、13,251 条正常请求；另外 7,083 条正常请求定阈值。长攻击 213 条。每格是各个种子的成绩。\n")
    each = lambda v, d=2: " / ".join(num(float(y), d) for y in v)
    text.append(table("做法, 改了什么, 种子, 误报预算 %, 检出, 实际误报, 新来源检出, 不像训练的攻击, 长攻击漏检, CPU P50 毫秒, CPU P95 毫秒".split(", "), [[f"`{r['name']}`", PILOT["input512"][r["name"]], " ".join(map(str, r["seeds"])), num(float(r["budget"]) * 100, 1),
                      each(r["recall"]), each(r["fpr"], 3), each(r["unseen"]), each(r["novel"]), each(r["long_miss"]), num(r["cpu_p50_ms"], 3), num(r["cpu_p95_ms"], 3)] for r in x["rows"]], 3))
    text.append("两两比较，误报预算 0.5%，单位百分点，方括号是 95% 区间：\n\n" + table(["谁减谁", *[parts[k] for k in ("attacks", "new_source", "novel", "benign")]], [[f"`{k}`", *[f"{signed(v[m]['mean_pp'])} {span(v[m]['ci95_pp'])}" for m in (
        "attacks", "new_source", "novel", "benign")]] for k, v in x["paired_at_0_5"].items()]))
    text.append("把误报都对齐到 0.5% 再比，每格是各个种子的成绩，括号里是平均。对应的图在 [13 篇第 1 节](../13-how-we-got-here.md#1-起点四种模型一起比却比不清楚)。\n\n" + table(["做法", "种子", *[parts[k] for k in ("attacks", "new_source", "novel")]], [
        [f"`{r['name']}`", " ".join(map(str, r["seeds"])), *[f"{each(v[k])}（{num(sum(v[k]) / len(v[k]))}）" for k in ("attacks", "new_source", "novel")]] for r in x["rows"] if float(r["budget"]) == 0.005 for v in [x["aligned_at_0_5"][r["name"]]]], 2))
    text.append("## 2. Shell：看最可疑的字段，还是看整条请求\n\n从这里开始只有 Shell 对正常，种子 71。训练 14,490 条请求，其中攻击 2,490 条；考卷 1,415 条攻击、13,251 条正常请求，另外 7,083 条正常请求定阈值。新来源攻击 408 条，长攻击 71 条。\n")
    text.append(pilot_table(p["shell_pilot"]["rows"], "model", PILOT["shell_pilot"]))
    text.append("## 3. Shell：注意力能不能跨字段看\n\n同一个小 Transformer，只改注意力的边界。一个窗口 1,024 个 token。\n")
    text.append(pilot_table(p["shell_full"]["rows"], "model", PILOT["shell_full"]))
    text.append("## 4. Shell：10 种训练方式\n\n“五折”是把定阈值的正常请求轮流换 5 次再平均。\n")
    text.append(pilot_table(p["shell_train"]["rows"], "method", PILOT["shell_train"]))
    text.append("两两比较的 95% 区间，误报预算 0.5%，单位百分点：\n\n" + table(["谁比谁", *[parts[k] for k in ("recall", "unseen", "long_recall", "fpr")]], [[f"`{k}`", *[span(v[m]) for m in ("recall", "unseen", "long_recall", "fpr")]] for k, v in p[
        "shell_train"]["paired_at_0_5"].items()]))
    text.append("## 5. Shell：为什么更复杂的模型不如 Student\n\n23 种字段模型，训练样本和顺序完全一样，每次只改一处。\n")
    text.append(pilot_table(p["shell_ablate"]["rows"], "encoder", PILOT["shell_ablate"]))
    for head, label in (("pool", "整请求简单汇总"), ("max", "取最可疑字段")):
        text.append(fold(f"两两比较，{label}，同样误报 0.5%，单位百分点", table(["谁减谁", *[parts[k] for k in ("recall", "unseen", "mid_recall", "long_recall")]], [[f"`{k}`", *[f"{signed(v[m]['pp'])} {span(v[m]['ci95'])}" for m in (
            "recall", "unseen", "mid_recall", "long_recall")]] for k, v in p["shell_ablate"]["paired_at_0_5"][head].items()])))
    text.append("## 6. Shell：Student 先筛，Transformer 复核\n\nStudent 把最可疑的约 5% 请求交给 `shift` 复核。**先锁定阈值，再拿从没用过的外部数据考。** 正常请求看误报，攻击看检出。\n")
    text.append(pilot_table(p["shell_cascade"]["rows"], "suite", SUITES).replace("| 做法 | 改了什么 |", "| 集合 | 内容 |"))
    return "\n".join(text)


PAGES = dict(student=("student", "Student", "08-student-path.md", "08 篇"), cnn=("cnn", "CNN", "09-cnn-path.md", "09 篇"), transformer=("transformer", "Transformer", "10-transformer-path.md", "10 篇"),
             distill=("distillation", "蒸馏和 DeBERTa 老师", "11-distillation-and-teacher.md", "11 篇"))


def start_recipe(doc, path, names):
    keep = lambda r: {k: v for k, v in r.items()}
    rows = {n: keep(doc.recipe(path, n)) for n in names}
    keys = list(dict.fromkeys(k for r in rows.values() for k in r))
    return fold("起点和各任擂主的完整参数", table(["参数", *[f"`{n}`" for n in names]], [[f"`{k}`", *[("空" if r.get(k) == "" else str(r.get(k, "")).replace("../distill/mixed_padded", "拼接+填充").replace("../distill/mixed", "拼接")) for r in rows.values()]] for k in keys]))


def page(doc, path):
    file, label, guide, short = PAGES[path]
    rows = doc.of(path)
    text = [f"# 数据：{label} 每次测试的全部数字\n", NOTE,
            f"这里有 {len({r['name'] for r in rows} - AGAIN)} 个做法、{sum(len(r['seeds']) for r in rows if r['judged'] == 'as is')} 次训练（每个种子算一次）的全部成绩，按实际先后排列。**每一轮为什么这么试，见[逐轮记录](../rounds/{file}.md)；从数据里看出了什么，见 [{short}](../{guide})。**用词和算分见 [00 篇](../00-terms-and-scoring.md)。\n"]
    text += main_tables(doc, path)
    n = 8 if any("hidden_in_padding" in r for r in rows) else 7
    text += cost(path, n) + training(doc, path, n + 1)
    if path == "distill":
        text.append("擂主 `t2_pad3` 的成绩见 [Student 的数据](student.md)。\n")
        text += teacher_part(doc, n + 2)
    else:
        text.insert(3, start_recipe(doc, path, CHAMPIONS[path]))
        text += closing(path, n + 2)
        if path == "transformer":
            text += final_part(n + 3)
    return "\n".join(text)


def readme(doc):
    e = doc.doc["exam"]
    s, h = e["selection"], e["held_out"]
    runs = doc.runs
    total = sum(len(r["seeds"]) for r in runs if r["judged"] == "as is")
    text = ["# 每次测试的全部数据\n", "> 本目录由 `experiments/transformer/every_run_tables.py` 生成，**不要手改**。原始数字在 `reports/waf_attack_every_run_v1.json`。\n",
            f"四条路径一共 {len({(r['path'], r['name']) for r in runs if r['name'] not in AGAIN})} 个做法、{total} 次训练。`r1_request_b` 是 `r1_request` 的原样重跑，算同一个做法，所以 JSON 里有 161 个名字。**这里只有数据；怎么想的、得出了什么，在 08–13 篇和逐轮记录。**\n",
            table(["数据", "内容", "分析过程"], [["[Student](student.md)", "每个做法改了什么、逐个种子的成绩、13 类检出、填充、CPU、训练损失、确认集、外部套件", "[08 篇](../08-student-path.md)、[逐轮记录](../rounds/student.md)"], ["[CNN](cnn.md)", "同上，另有和 WAF 合用", "[09 篇](../09-cnn-path.md)、[逐轮记录](../rounds/cnn.md)"],
                  ["[Transformer](transformer.md)", "同上，另有逐项去掉、加层加头、三条路径最终对比", "[10 篇](../10-transformer-path.md)、[逐轮记录](../rounds/transformer.md)"], ["[蒸馏和老师](distillation.md)", "6 个学生、DeBERTa xsmall 和 base", "[11 篇](../11-distillation-and-teacher.md)、[逐轮记录](../rounds/distillation.md)"],
                  ["[小规模探索](shell.md)", "正式比较之前，512 字节窗口和 Shell 单类的 5 组试验", "[13 篇第 1、2 节](../13-how-we-got-here.md#1-起点四种模型一起比却比不清楚)"]], 3),
            "## 1. 这些数字怎么来的\n",
            "- **全部用同一份代码重算了一遍**，不是抄当时的记录。重算结果和当时的记录、三份路径报告对了 207 处，全部一致。\n- 95% 区间是把考卷按站点、请求组整组重抽 200 次算出来的；“加注意力层、加头”那组重抽了 2,000 次，末位会和第 1 节的表差一点。\n- 每个种子训练 4 个模型：一个用全部训练数据，考选拔集；另外三个各去掉一组来源，考这组“没见过的来源”。\n- 阈值只由正常请求决定：让误报正好不超过预算，再看能认出多少攻击。\n- 确认集、外部套件只在定下擂主后用，**不参与挑选**，所以大多数做法没有这些数字。\n",
            "## 2. 每一列的意思\n",
            table(["列", "意思"], [["综合分", "0.1% 和 0.5% 两档误报预算下，选拔集和没见过的来源各自的 13 类平均检出率，四个数再平均"], ["**封顶分**", "和综合分一样，但同一个正常值最多算 10 次误报。**挑选模型看这一列**，因为一个常见的词碰巧越线就能让综合分掉很多"], ["种子", "同样的做法换一组随机数再训练一遍。只有 1 个种子的成绩会有约 1 分的波动"],
                  ["13 类平均", "13 类攻击各算各的检出率，再平均。数量少的类别和数量多的一样重要"], ["选拔集", "挑选模型用的考题"], ["没见过的来源", "这个来源的攻击完全没有参加训练，看的是泛化能力"], ["选拔里的新来源", "选拔集里 3 个训练时没有的采集点：`internet_noise`、`indonesia_web_logs`、`http_tarpit`"],
                  ["和训练都不像的攻击", "选拔集里，和任何一条训练样本的相似度都低于 0.5 的攻击"], ["长攻击漏检", "攻击所在的字段超过 512 字节，没认出来的比例。选拔集只有 58 条，一条就是 1.7 个百分点"], ["实际误报", "不封顶，全部正常请求里报警的比例"], ["长字段误报", "有字段超过 512 字节的正常请求里，**由长字段引起**的误报"],
                  ["长请求误报", "同样这些请求，任何字段引起的误报都算"], ["真实站点误报", "`openappsec_legit` 里的真实网站流量"], ["其他正常误报", "其余来源的正常请求"]], 2),
            "## 3. 考卷有多大\n", table(["考卷", "正常请求", "其中有长字段", "攻击请求", "其中长攻击"], [["选拔集", f"{s['benign']:,}", f"{s['benign_long']:,}", f"{s['attack']:,}", s["attack_long"]], ["没见过的来源", "用选拔集的正常请求", "", f"{h['attack']:,}", h["attack_long"]]]),
            "每类攻击的数量，一条请求可以同时属于几类：\n", table(["考卷", *LABELS], [["选拔集", *s["by_class"].values()], ["没见过的来源", *h["by_class"].values()]]),
            "没见过的来源分成三组，每次去掉一组：\n", table(["组", "来源（攻击数）"], [[k, "、".join(f"`{x}`（{h['sources'][x]:,}）" for x in v)] for k, v in h["groups"].items()], 2),
            fold("选拔集的正常请求来自哪里", table(["来源", "请求数"], [[f"`{k}`", f"{v:,}"] for k, v in sorted(s["benign_sources"].items(), key=lambda x: -x[1])])),
            "## 4. 参数的意思\n", "“参数”一列写的是训练代码里的名字，方便照着重跑：\n", table(["参数", "意思"], [[f"`{k}`", v] for k, v in OPTIONS.items()], 2),
            "## 5. 没有留下的数据\n", "- **Student 早期的训练日志**没有保存，所以没有每轮损失和耗时；成绩是完整的。CNN 有几个做法也是这样，在各页注明。\n- **CPU 只测了擂主、起点和少数候选。**\n- **抗填充测试是后来才有的**，更早的做法大多没有补测。\n- 中途停掉的 4 个训练没有成绩，只有损失：CNN `s7_pad3plain4`，Transformer `t4_byte`、`t5_lag`（太慢）、`h2_premixboth`。\n- 更早的 `v1`–`v6` 用的是另一套数据和考卷，成绩在 [04 篇](../04-iterations-and-lessons.md)和 [`reports/`](../../reports/README.md)。\n"]
    return "\n".join(text)


def main():
    doc = Runs(json.loads((REPORTS / "waf_attack_every_run_v1.json").read_text()))
    for path, names in WHAT.items():
        have = {r["name"] for r in doc.runs if r["path"] == path}
        assert have == set(names), have ^ set(names)
    used = {k for r in doc.runs for k in r.get("changes", {})}
    assert used <= set(OPTIONS), used - set(OPTIONS)
    OUT.mkdir(exist_ok=True)
    pages = {PAGES[p][0]: page(doc, p) for p in PAGES} | {"shell": shell_page(doc), "README": readme(doc)}
    for name, text in pages.items():
        text = re.sub(r"\n{3,}", "\n\n", text).rstrip() + "\n"
        (OUT / f"{name}.md").write_text(text)
        print(f"{name}.md {len(text.encode()) / 1000:.0f} KB, {text.count(chr(10))} lines")


if __name__ == "__main__":
    main()
