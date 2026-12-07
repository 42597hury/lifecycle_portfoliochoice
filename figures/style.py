"""
figures/style.py — single source of truth for all thesis figure aesthetics.

Usage:
    from figures.style import apply, COLORS, TEXTWIDTH_IN, HEIGHT_STD, HEIGHT_LC
    apply()  # call once before any plt.subplots()
"""
import os
import matplotlib

# ── TeX on PATH ───────────────────────────────────────────────────────────────
# Figures use text.usetex, so a TeX installation must be reachable. Set
# LIFECYCLE_TEX_BIN to the TeX bin directory if it is not already on PATH.
_TEX_BIN = os.environ.get("LIFECYCLE_TEX_BIN", "")
if _TEX_BIN and os.path.isdir(_TEX_BIN) and _TEX_BIN not in os.environ.get("PATH", ""):
    os.environ["PATH"] = _TEX_BIN + os.pathsep + os.environ.get("PATH", "")

# ── canvas dimensions ─────────────────────────────────────────────────────────
TEXTWIDTH_IN = 6.5        # US Letter, 1in margins
HEIGHT_STD   = TEXTWIDTH_IN * 0.618   # 4.02in — tables, VAR figures
HEIGHT_LC    = TEXTWIDTH_IN * 0.70    # 4.55in — lifecycle (taller for age axis)

# ── palette ───────────────────────────────────────────────────────────────────
# Hue  = asset class — matplotlib tab10 defaults.
# Alpha = theta intensity (transparent → opaque).
COLORS = {
    "stocks": "tab:blue",    # #1f77b4
    "bonds":  "tab:red",     # #d62728
    "bills":  "tab:green",   # #2ca02c
}
THETAS      = [0.0, 0.5, 1.0]
THETA_ALPHA = [0.35, 0.65, 1.00]
THETA_LBLS  = [r"$\theta=0$", r"$\theta=0.5$", r"$\theta=1$"]

# ── rcParams ──────────────────────────────────────────────────────────────────
_RC = {
    "text.usetex"         : True,
    "text.latex.preamble" : r"\usepackage[T1]{fontenc}",
    "font.family"         : "serif",
    "font.size"           : 10,
    "axes.labelsize"      : 10,
    "axes.titlesize"      : 10,
    "legend.fontsize"     : 8.5,
    "xtick.labelsize"     : 9,
    "ytick.labelsize"     : 9,
    "axes.spines.top"     : False,
    "axes.spines.right"   : False,
    "axes.linewidth"      : 0.7,
    "axes.grid"           : False,    # enabled per-axis in each plot via ax.yaxis.grid()
    "grid.color"          : "#EEEEEE",
    "grid.linewidth"      : 0.4,
    "axes.axisbelow"      : True,
    "lines.linewidth"     : 1.8,
    "lines.solid_capstyle": "round",
    "patch.linewidth"     : 0.7,
    "savefig.dpi"         : 300,
    "savefig.bbox"        : "tight",
    "savefig.pad_inches"  : 0.03,
    "figure.dpi"          : 150,
}


def apply() -> None:
    """Apply thesis rcParams. Call once at the top of every plot script."""
    matplotlib.rcParams.update(_RC)
