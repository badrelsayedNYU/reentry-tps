"""House figure style: one look for every figure in the repository, README, papers, slides and LinkedIn.

Base reference: AIAA journal figure guidelines (aiaa.org, "Guidelines for Journal Figures and
Tables"): 3.25 in column width, lettering at least 8 pt at final size, lines at least 0.28 pt,
line art at 600 dpi, uniform lettering across figures, SI or dual units, and no title inside the
figure that repeats the caption. Colour rules, which AIAA leaves open, follow Paul Tol's "muted"
colour-blind-safe palette for lines (house default since 2026-12-17; TOL_MUTED / SERIES) and
perceptually uniform colormaps (viridis, cividis, RdBu)
for one-sided fields; Mach-type fields use the "sonic split" map (mach_split) with the sonic line
drawn as a key iso-line (KEY_LINE), or turbo where the split hides detail (blunt bodies);
jet, rainbow and hsv are refused.

Usage
-----
    import house_style as hs
    hs.use("web")                                  # README / GitHub figure
    fig, ax = plt.subplots(figsize=hs.figsize("web", aspect=0.6))
    ax.set_ylabel(hs.axis_label("Pressure", "p", "Pa"))
    hs.save(fig, "figures/pressure", "web")        # writes figures/pressure.png

Presets
-------
    paper         AIAA single column, 3.25 in wide, 8 pt, 600 dpi (PNG + vector PDF)
    paper_double  AIAA full page width, 7.0 in wide, 8 pt, 600 dpi (PNG + vector PDF)
    web           README / GitHub, 7.0 in wide, 9 pt, 200 dpi (about 1400 px wide)
    slides        16:9 slide, 13.33 x 7.5 in, 18 pt, 150 dpi (2000 x 1125 px)
    linkedin      4:5 portrait, 1080 x 1350 px, 15 pt (readable on a phone)
    linkedin_sq   1:1 square, 1080 x 1080 px, 15 pt
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt

STYLE_FILE = Path(__file__).with_name("house.mplstyle")

# Line/series colours: Paul Tol's "muted" qualitative scheme (personal.sron.nl/~pault, 2021),
# distinct for the common colour-vision deficiencies and in print. SERIES is the default order
# (also the matplotlib colour cycle in house.mplstyle): dark, saturated colours first; the light
# sand and pale cyan last, for the 8th and 9th series only.
TOL_MUTED = {
    "indigo": "#332288",
    "teal": "#44AA99",
    "wine": "#882255",
    "green": "#117733",
    "rose": "#CC6677",
    "olive": "#999933",
    "purple": "#AA4499",
    "cyan": "#88CCEE",
    "sand": "#DDCC77",
}
SERIES = [TOL_MUTED[k] for k in ("indigo", "teal", "wine", "green", "rose", "olive", "purple", "cyan", "sand")]

# Okabe & Ito (2008), "Color Universal Design". Former line default, kept so older scripts run.
OKABE_ITO = {
    "black": "#000000",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
}
REFERENCE = OKABE_ITO["black"]   # exact / analytical / experimental reference curve
GREY = "#6E6E6E"                 # secondary annotations

# Field colormaps (all perceptually uniform; cividis also optimized for colour-vision deficiency).
CMAP_SEQUENTIAL = "viridis"
CMAP_SEQUENTIAL_CVD = "cividis"
CMAP_DIVERGING = "RdBu_r"
FORBIDDEN_CMAPS = {"jet", "rainbow", "hsv", "gist_rainbow", "nipy_spectral", "gist_ncar"}
# turbo is allowed for Mach fields where the sonic split hides detail (e.g. blunt bodies with a
# fast free stream). Draw the sonic line in white on a black casing over it: turbo is cyan near M = 1.
KEY_LINE_TURBO = "white"


@dataclass(frozen=True)
class Preset:
    width_in: float        # figure width
    height_in: float       # default height (figsize() can override by aspect)
    font_pt: float         # base font size; titles are +1 pt
    dpi: int
    line_scale: float      # multiplies line widths and marker sizes
    vector: bool           # also write a PDF
    titles: bool           # draw in-figure titles (off for journals: the caption carries it)


PRESETS = {
    "paper": Preset(3.25, 2.6, 8, 600, 1.0, True, False),
    "paper_double": Preset(7.0, 4.5, 8, 600, 1.0, True, False),
    "web": Preset(7.0, 4.6, 9, 200, 1.15, False, True),
    "slides": Preset(13.333, 7.5, 18, 150, 2.0, False, True),
    "linkedin": Preset(7.2, 9.0, 15, 150, 1.8, False, True),
    "linkedin_sq": Preset(7.2, 7.2, 15, 150, 1.8, False, True),
}

_current = "paper"


def _apply(font_pt: float, line_scale: float):
    f, s = font_pt, line_scale
    mpl.rcParams.update({
        "font.size": f, "axes.labelsize": f, "xtick.labelsize": f, "ytick.labelsize": f,
        "legend.fontsize": f - (1 if f >= 12 else 0), "axes.titlesize": f + 1,
        "figure.titlesize": f + 1,
        "lines.linewidth": 1.0 * s, "lines.markersize": 3.5 * s, "lines.markeredgewidth": 0.8 * s,
        "axes.linewidth": 0.6 * s, "grid.linewidth": 0.4 * s,
        "xtick.major.width": 0.6 * s, "ytick.major.width": 0.6 * s,
        "xtick.minor.width": 0.4 * s, "ytick.minor.width": 0.4 * s,
        "xtick.major.size": 3 * s, "ytick.major.size": 3 * s,
        "xtick.minor.size": 1.5 * s, "ytick.minor.size": 1.5 * s,
    })


def use(preset: str = "paper") -> Preset:
    """Apply the house style scaled for one output preset."""
    global _current
    p = PRESETS[preset]
    mpl.rcParams.update(mpl.rcParamsDefault)
    plt.style.use(STYLE_FILE)
    _apply(p.font_pt, p.line_scale)
    mpl.rcParams["savefig.dpi"] = p.dpi
    _current = preset
    return p


def current() -> Preset:
    return PRESETS[_current]


def figsize(preset: str | None = None, aspect: float | None = None,
            width: float | None = None) -> tuple[float, float]:
    """Figure size in inches; aspect = height / width. Social presets keep their fixed canvas."""
    p = PRESETS[preset or _current]
    w = width or p.width_in
    if aspect is None or preset in ("linkedin", "linkedin_sq", "slides"):
        return (w, p.height_in if width is None else w * p.height_in / p.width_in)
    return (w, w * aspect)


def fs(width: float, height: float, preset: str | None = None) -> tuple[float, float]:
    """Keep a legacy figsize (width, height) but scale lettering and lines to it.

    Figures wider than the preset width get proportionally larger text (k = (width/preset)^0.6,
    at most 1.6x), so a wide multi-panel figure shrunk to README width still reads like the rest.
    Call it right before creating the figure: the scaling applies to everything drawn after it.
    """
    p = PRESETS[preset or _current]
    k = min(max((width / p.width_in) ** 0.6, 1.0), 1.6)
    _apply(p.font_pt * k, p.line_scale * k)
    return (width, height)


def axis_label(name: str, symbol: str | None = None, unit: str | None = None) -> str:
    """AIAA-style axis label: 'Name, symbol, unit' -> e.g. 'Pressure p, Pa'.

    `symbol` is mathtext without $...$; `unit` in SI, written as mathtext-safe text ('kg/m$^3$').
    Leave unit None for nondimensional quantities.
    """
    out = name
    if symbol:
        out += f" ${symbol}$"
    if unit:
        out += f", {unit}"
    return out


def cmap(name: str = CMAP_SEQUENTIAL):
    """Return a colormap, refusing rainbow-type maps (not perceptually uniform)."""
    if name.removesuffix("_r") in FORBIDDEN_CMAPS:
        raise ValueError(f"colormap {name!r} is not perceptually uniform; use "
                         f"{CMAP_SEQUENTIAL!r}, {CMAP_SEQUENTIAL_CVD!r} or {CMAP_DIVERGING!r}")
    return mpl.colormaps[name]


# Mach-type fields (and any field with a physical threshold): the "sonic split" map, the house default
# since 2026-12-17. Subsonic is blue (dark navy at rest, light blue just below M = 1); supersonic runs
# cream just above M = 1, a calm peach at the free stream and deep red at the highest Mach number.
# The hard break at the threshold shows where the flow goes subsonic without reading the colour bar,
# and the calm free stream keeps the eye on the shock layer and wake. One-sided fields with no
# threshold (pressure, density, temperature) keep CMAP_SEQUENTIAL.
SPLIT_SUB = ("#08306B", "#2F7EBC", "#A9D0EA")      # 0 -> threshold
SPLIT_SUP = ("#FFF1C9", "#F6B48A", "#A50F15")      # threshold -> free stream -> max
SPLIT_SUP_TOP = SPLIT_SUP[1]                        # free stream is always peach, also when it is the max


def mach_split(vmax: float, free_stream: float | None = None, vmin: float = 0.0,
               threshold: float = 1.0, n: int = 1024):
    """Return (cmap, norm) for a Mach-type field on [vmin, vmax], split at `threshold`.

    `free_stream` puts the calm peach tone at that value (default: middle of the supersonic range);
    if it is at or near vmax (blunt bodies), the ramp ends at that same peach, so the free stream has
    the same colour in every figure: cream just above M = 1, peach at the free stream, red only for
    flow faster than the free stream.
    """
    from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb
    span = vmax - vmin
    t = (threshold - vmin) / span
    eps = 1e-6
    sub = [(0.0, SPLIT_SUB[0]), (0.6 * t, SPLIT_SUB[1]), (t - eps, SPLIT_SUB[2])]
    fs = free_stream if free_stream is not None else 0.5 * (threshold + vmax)
    if fs >= vmax - 0.05 * span:
        sup = [(t, SPLIT_SUP[0]), (1.0, SPLIT_SUP_TOP)]
    else:
        sup = [(t, SPLIT_SUP[0]), ((fs - vmin) / span, SPLIT_SUP[1]), (1.0, SPLIT_SUP[2])]
    stops = [(x, to_rgb(c)) for x, c in sub + sup]
    cm = LinearSegmentedColormap.from_list("mach_split", stops, N=n)
    return cm, Normalize(vmin, vmax)


# Key iso-line (sonic line, stall boundary, zero crossing): bright cyan core on a black casing, so it
# reads on both the dark and the light end of any colour map. Pair it with a direct text label.
KEY_LINE = "#2EE6FF"


def key_line(width: float = 1.2):
    """Path effects for a key iso-line drawn with color=KEY_LINE and linewidth=width."""
    return [pe.Stroke(linewidth=width + 1.5, foreground="black"), pe.Normal()]


def halo(width: float = 2.5, color: str = "white"):
    """Path effect that outlines a line or text so it stays visible on top of a colour field."""
    return [pe.Stroke(linewidth=width, foreground=color), pe.Normal()]


def title(fig_or_ax, text: str, **kw):
    """In-figure title, only for presets that use one (journal figures carry it in the caption)."""
    if not current().titles:
        return
    if hasattr(fig_or_ax, "suptitle"):
        fig_or_ax.suptitle(text, **kw)
    else:
        fig_or_ax.set_title(text, **kw)


def panel_labels(axes, start: str = "a", loc=(0.02, 0.97), **kw):
    """Label subplots a), b), c) ... as AIAA multipart figures require."""
    for i, ax in enumerate(getattr(axes, "flat", axes)):
        ax.text(*loc, f"{chr(ord(start) + i)})", transform=ax.transAxes, va="top", ha="left",
                fontweight="bold", **kw)


def save(fig, path, preset: str | None = None, close: bool = True) -> list[Path]:
    """Save at the preset's resolution; social presets keep their exact pixel canvas."""
    p = PRESETS[preset or _current]
    base = Path(path).with_suffix("")
    base.parent.mkdir(parents=True, exist_ok=True)
    exact = (preset or _current) in ("linkedin", "linkedin_sq", "slides")
    kw = {"dpi": p.dpi}
    if exact:
        kw["bbox_inches"] = None       # keep 1080 x 1350 etc. exactly
    out = [base.with_suffix(".png")]
    fig.savefig(out[0], **kw)
    if p.vector:
        out.append(base.with_suffix(".pdf"))
        fig.savefig(out[-1], **kw)
    if close:
        plt.close(fig)
    for o in out:
        print(f"wrote {o}")
    return out
