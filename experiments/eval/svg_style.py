"""Shared modern visual theme and SVG post-processor for all WaFi Models charts.

Produces crisp, standalone, deterministic SVGs with:
- A unified Slate + Blue/Emerald/Amber/Violet/Red palette
- Left-aligned editorial titles, muted subtitles, and subtle captions
- Geometrically true rounded bar tips (rounded in SVG point space, flat on the baseline)
- Modern system font stacks for both English and Chinese
- Rounded white card framing so diagrams read cleanly on GitHub light and dark themes
"""

from __future__ import annotations

import io
import re
from pathlib import Path
from xml.etree import ElementTree as ET

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Patch

# ── Palette (modern Tailwind/Primer-inspired, colorblind-aware) ───────────────
BG = "#ffffff"
CARD_BORDER = "#e2e8f0"
PANEL_BG = "#f8fafc"

INK = "#0f172a"        # Primary text (Slate-900)
SUBINK = "#334155"     # Secondary text / zero lines (Slate-700)
GREY = "#64748b"       # Muted text / ticks / captions (Slate-500)
OLD = "#94a3b8"        # Baseline / prior series (Slate-400)
OLD_SOFT = "#e2e8f0"   # Subtle neutral fill (Slate-200)
GRID = "#e2e8f0"       # Hairline gridlines (Slate-200)
SPINE = "#cbd5e1"      # Subtle axis baseline (Slate-300)

BLUE = "#2563eb"       # Transformer / primary highlight
BLUE_SOFT = "#dbeafe"
BLUE_MID = "#93c5fd"

GREEN = "#059669"      # Student / positive
GREEN_SOFT = "#d1fae5"

WARM = "#d97706"       # CNN / amber highlight
WARM_SOFT = "#fef3c7"

PURPLE = "#7c3aed"     # Teacher / distillation
PURPLE_SOFT = "#ede9fe"
PURPLE_LIGHT = "#a78bfa"

RED = "#dc2626"        # Threshold / limit / alert
RED_SOFT = "#fef2f2"
RED_BORDER = "#fca5a5"

# Legacy aliases used across figure scripts
NEW = BLUE
PALE = BLUE_MID

# ── Fonts ─────────────────────────────────────────────────────────────────────
EN_FONT_PATH = "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"
EN_FONT_BOLD = "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"
ZH_FONT_PATH = "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"

EN_STACK = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', 'Helvetica Neue', 'Liberation Sans', Arial, sans-serif"
ZH_STACK = "'PingFang SC', 'Hiragino Sans GB', 'Microsoft YaHei', 'Noto Sans CJK SC', 'WenQuanYi Zen Hei', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"

CLASS_LABELS = {
    "en": {
        "sql": "SQL",
        "lookup": "Lookup/Log4j",
        "path": "Path",
        "xss": "XSS",
        "shell": "Shell",
        "template": "Template",
        "nosql": "NoSQL",
        "ssrf": "SSRF",
        "xml": "XML",
        "deser": "Deser",
        "ldap": "LDAP",
        "xpath": "XPath",
        "code": "Code",
    },
    "zh": {
        "sql": "SQL",
        "lookup": "表达式/Log4j",
        "path": "路径",
        "xss": "XSS",
        "shell": "Shell",
        "template": "模板",
        "nosql": "NoSQL",
        "ssrf": "SSRF",
        "xml": "XML",
        "deser": "反序列化",
        "ldap": "LDAP",
        "xpath": "XPath",
        "code": "代码",
    },
}

_FONTS_REGISTERED = False


def configure(lang: str = "en") -> None:
    """Configure matplotlib rcParams for a clean modern SVG layout."""
    global _FONTS_REGISTERED
    if not _FONTS_REGISTERED:
        for path in (EN_FONT_PATH, EN_FONT_BOLD, ZH_FONT_PATH):
            if Path(path).exists():
                font_manager.fontManager.addfont(path)
        _FONTS_REGISTERED = True

    en_name = font_manager.FontProperties(fname=EN_FONT_PATH).get_name() if Path(EN_FONT_PATH).exists() else "DejaVu Sans"
    zh_name = font_manager.FontProperties(fname=ZH_FONT_PATH).get_name() if Path(ZH_FONT_PATH).exists() else en_name
    family = [en_name, "DejaVu Sans"] if lang == "en" else [zh_name, en_name, "DejaVu Sans"]

    plt.rcParams.update(
        {
            "font.family": family,
            "axes.unicode_minus": False,
            "axes.facecolor": BG,
            "figure.facecolor": BG,
            "savefig.facecolor": BG,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.edgecolor": SPINE,
            "axes.linewidth": 0.9,
            "axes.grid": False,
            "axes.axisbelow": True,
            "axes.labelcolor": SUBINK,
            "axes.titlecolor": INK,
            "axes.titleweight": "bold",
            "axes.titlesize": 11.5,
            "axes.titlepad": 10,
            "axes.labelpad": 6,
            "xtick.color": GREY,
            "ytick.color": SUBINK,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "xtick.major.pad": 6,
            "ytick.major.pad": 6,
            "text.color": INK,
            "font.size": 10,
            "legend.frameon": False,
            "legend.fontsize": 9.2,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "grid.alpha": 0.9,
            "svg.fonttype": "none",
            "svg.hashsalt": "wafi-models",
        }
    )


def mark_bars(bars, orient: str = "v") -> None:
    """Tag bar rectangles so the SVG post-processor rounds their outer corners."""
    tag = "bar-v" if orient == "v" else "bar-h"
    for b in bars:
        b.set_gid(tag)


def style_axes(ax, grid_axis: str | None = "y", zero_x: bool = False, zero_y: bool = False, left_spine: bool = False, bottom_spine: bool = True) -> None:
    """Apply clean modern axes styling."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(left_spine)
    ax.spines["bottom"].set_visible(bottom_spine)
    if bottom_spine:
        ax.spines["bottom"].set_color(SPINE)
        ax.spines["bottom"].set_linewidth(0.9)
    if left_spine:
        ax.spines["left"].set_color(SPINE)
        ax.spines["left"].set_linewidth(0.9)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.8, linestyle="-", zorder=0)
    else:
        ax.grid(False)
    if zero_x:
        ax.axvline(0, color=SUBINK, linewidth=1.1, zorder=2)
    if zero_y:
        ax.axhline(0, color=SUBINK, linewidth=1.1, zorder=2)


def pill_patch(facecolor: str, edgecolor: str | None = None, label: str = "", lw: float = 1.2) -> Patch:
    """Modern legend swatch without coarse hatches."""
    return Patch(facecolor=facecolor, edgecolor=edgecolor or facecolor, linewidth=lw, label=label)


def set_header(fig, title: str, subtitle: str | None = None, x: float = 0.015, y: float = 1.02) -> None:
    """Draw a clean left-aligned editorial title + optional muted subtitle."""
    fig.text(x, y, title, ha="left", va="bottom", fontsize=13.5, fontweight="bold", color=INK)
    if subtitle:
        fig.text(x, y - 0.045, subtitle, ha="left", va="top", fontsize=9.8, color=GREY)


def label_bars(ax, bars, fmt: str = "{:.1f}", color: str = SUBINK, offset_frac: float = 0.012, **kw) -> None:
    """Place crisp value labels above vertical bars."""
    lo, hi = ax.get_ylim()
    span = hi - lo
    for b in bars:
        h = b.get_height()
        ax.text(
            b.get_x() + b.get_width() / 2,
            h + span * offset_frac,
            fmt.format(h),
            ha="center",
            va="bottom",
            fontsize=kw.pop("fontsize", 8.8),
            color=color,
            **kw,
        )


# ── SVG Post-Processing ───────────────────────────────────────────────────────
_SVG_NS = "http://www.w3.org/2000/svg"
ET.register_namespace("", _SVG_NS)
ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")

_RECT_PATH_RE = re.compile(
    r"^\s*M\s+([-\d.]+)\s+([-\d.]+)\s+L\s+([-\d.]+)\s+([-\d.]+)\s+L\s+([-\d.]+)\s+([-\d.]+)\s+L\s+([-\d.]+)\s+([-\d.]+)\s+z\s*$"
)


def _rounded_rect_path(x0: float, y0: float, x1: float, y1: float, orient: str, radius: float = 4.0) -> str:
    """Build an SVG path with flat baseline corners and circular rounded outer tips."""
    left, right = min(x0, x1), max(x0, x1)
    top, bottom = min(y0, y1), max(y0, y1)
    w, h = right - left, bottom - top
    if w <= 0.5 or h <= 0.5:
        return f"M {left:.2f} {top:.2f} H {right:.2f} V {bottom:.2f} H {left:.2f} Z"
    if orient == "bar-v":
        r = min(radius, w * 0.42, h * 0.45)
        # Flat bottom, rounded top-left & top-right
        return (
            f"M {left:.2f} {bottom:.2f} "
            f"L {left:.2f} {top + r:.2f} "
            f"A {r:.2f} {r:.2f} 0 0 1 {left + r:.2f} {top:.2f} "
            f"L {right - r:.2f} {top:.2f} "
            f"A {r:.2f} {r:.2f} 0 0 1 {right:.2f} {top + r:.2f} "
            f"L {right:.2f} {bottom:.2f} Z"
        )
    # bar-h: flat left, rounded top-right & bottom-right
    r = min(radius, h * 0.42, w * 0.45)
    return (
        f"M {left:.2f} {top:.2f} "
        f"L {right - r:.2f} {top:.2f} "
        f"A {r:.2f} {r:.2f} 0 0 1 {right:.2f} {top + r:.2f} "
        f"L {right:.2f} {bottom - r:.2f} "
        f"A {r:.2f} {r:.2f} 0 0 1 {right - r:.2f} {bottom:.2f} "
        f"L {left:.2f} {bottom:.2f} Z"
    )


def _round_tagged_bars(root: ET.Element) -> None:
    """Find groups tagged bar-v / bar-h and round their rectangular bar paths."""
    for elem in root.iter():
        gid = elem.attrib.get("id", "")
        if gid not in ("bar-v", "bar-h"):
            continue
        # Remove duplicate ids so SVG remains valid
        del elem.attrib["id"]
        for child in elem.iter(f"{{{_SVG_NS}}}path"):
            d = child.attrib.get("d", "")
            m = _RECT_PATH_RE.match(d)
            if not m:
                continue
            coords = [float(v) for v in m.groups()]
            xs = coords[0::2]
            ys = coords[1::2]
            if len(set(round(x, 2) for x in xs)) == 2 and len(set(round(y, 2) for y in ys)) == 2:
                child.attrib["d"] = _rounded_rect_path(min(xs), min(ys), max(xs), max(ys), gid)


def _rewrite_fonts(svg_text: str, lang: str) -> str:
    """Replace matplotlib internal font names with crisp modern system font stacks."""
    stack = EN_STACK if lang == "en" else ZH_STACK
    svg_text = re.sub(r"font-family:[^;\"]+", f"font-family: {stack}", svg_text)
    svg_text = re.sub(r'font-family="[^"]+"', f'font-family="{stack}"', svg_text)
    return svg_text


def _add_card_frame(root: ET.Element, title_text: str | None) -> None:
    """Wrap chart content in a clean padded rounded white card (light + dark GitHub friendly)."""
    vb = root.attrib.get("viewBox", "")
    parts = [float(v) for v in vb.split()]
    if len(parts) != 4:
        return
    vx, vy, vw, vh = parts
    pad = 22.0
    new_w = vw + 2 * pad
    new_h = vh + 2 * pad

    root.attrib["viewBox"] = f"0 0 {new_w:.2f} {new_h:.2f}"
    root.attrib["width"] = f"{new_w * 1.25:.0f}px"
    root.attrib["height"] = f"{new_h * 1.25:.0f}px"
    root.attrib["role"] = "img"

    # Shift the figure group inside the padded card and drop matplotlib's opaque raw backdrop rect
    fig_idx = None
    for idx, child in enumerate(list(root)):
        tag = child.tag.split("}")[-1]
        if tag == "g" and child.attrib.get("id") == "figure_1":
            fig_idx = idx
            for sub in list(child):
                if sub.attrib.get("id") == "patch_1":
                    child.remove(sub)
                    break
            child.attrib["transform"] = f"translate({pad - vx:.2f}, {pad - vy:.2f})"
            break

    card = ET.Element(
        f"{{{_SVG_NS}}}rect",
        {
            "x": "0.5",
            "y": "0.5",
            "width": f"{new_w - 1.0:.2f}",
            "height": f"{new_h - 1.0:.2f}",
            "rx": "12",
            "ry": "12",
            "fill": BG,
            "stroke": CARD_BORDER,
            "stroke-width": "1",
        },
    )
    root.insert(0 if fig_idx is None else fig_idx, card)
    if title_text:
        t = ET.Element(f"{{{_SVG_NS}}}title")
        t.text = title_text
        root.insert(0, t)


def save_svg(fig, out_path: Path, lang: str = "en", title: str | None = None, pad_inches: float = 0.16) -> Path:
    """Render a matplotlib figure to a clean, modern, deterministic SVG file."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    fig.savefig(buf, format="svg", bbox_inches="tight", pad_inches=pad_inches, facecolor=BG)
    plt.close(fig)

    raw = buf.getvalue()
    # Drop XML/DOCTYPE header noise and parse
    start = raw.find("<svg")
    root = ET.fromstring(raw[start:])
    # Remove verbose matplotlib metadata block
    for child in list(root):
        if child.tag.split("}")[-1] == "metadata":
            root.remove(child)
    _round_tagged_bars(root)
    _add_card_frame(root, title)

    xml_str = ET.tostring(root, encoding="unicode")
    xml_str = _rewrite_fonts(xml_str, lang)
    # Remove redundant matplotlib font-weight/style glitches & ensure crisp rendering
    out_path.write_text('<?xml version="1.0" encoding="UTF-8"?>\n' + xml_str + "\n", encoding="utf-8")
    return out_path
