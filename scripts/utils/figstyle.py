"""Style and layout helpers for the main-text figures (185, 186): final size in millimetres
(two-column width, 183 mm), Arial, PDF with embedded TrueType fonts."""
import shutil
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

try:
    from .paths import ROOT
    PACK = ROOT / 'share' / 'career_results_pack_v2'
    FIGS = ROOT / 'paper' / 'fig'          # the fig/ folder of the manuscript
except ImportError:                        # the copy inside the results pack (9_figures/): tables one folder up, figures next to the script
    PACK = Path(__file__).resolve().parent.parent
    FIGS = Path(__file__).resolve().parent
FONT = 'Arial' if any(f.name == 'Arial' for f in font_manager.fontManager.ttflist) else 'Liberation Sans'
plt.rcParams.update({
    'font.family': FONT, 'font.size': 7,
    'axes.labelsize': 7.2, 'xtick.labelsize': 6, 'ytick.labelsize': 6,
    'legend.fontsize': 6, 'legend.frameon': False, 'legend.handlelength': 1.6,
    'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
    'xtick.minor.width': 0.4, 'ytick.minor.width': 0.4,
    'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'xtick.minor.size': 1.5, 'ytick.minor.size': 1.5,
    'axes.spines.top': False, 'axes.spines.right': False,
    'lines.linewidth': 1.0, 'lines.markersize': 3.6, 'lines.markeredgewidth': 0.7,
    'mathtext.fontset': 'custom', 'mathtext.rm': FONT,
    'mathtext.it': FONT + ':italic', 'mathtext.bf': FONT + ':bold',
    'pdf.fonttype': 42, 'savefig.dpi': 300, 'savefig.facecolor': 'white',
})
# black = observed; blue = reference; orange = fitted law; grey = secondary
OBS = '#111111'; HIST = '#004488'; FIT = '#D55E00'; GREY = '#8C8C8C'; LIGHT = '#C9C9C9'
MM = 1 / 25.4


def canvas(w, h):
    return plt.figure(figsize=(w * MM, h * MM)), w, h


def label(fig, W, H, x, y, letter, title=None):
    fig.text(x / W, y / H, letter, fontsize=8, fontweight='bold', va='top', ha='left')
    if title:
        fig.text((x + 3.4) / W, (y - 0.25) / H, title, fontsize=6.5, va='top', ha='left')


def ax_mm(fig, W, H, x, y, w, h, letter=None, dx=-9, dy=4.6, title=None):
    a = fig.add_axes([x / W, y / H, w / W, h / H])
    if letter:
        label(fig, W, H, x + dx, y + h + dy, letter, title)
    return a


def val(ax, x, y, s, dx=0, dy=0, **kw):
    """small value label next to a data point (offset in points)."""
    ax.annotate(s, (x, y), xytext=(dx, dy), textcoords='offset points', fontsize=5.6, **{'ha': 'center', 'va': 'center', **kw})


def logticks(ax, axis, vals):
    (ax.set_xticks if axis == 'x' else ax.set_yticks)(vals)
    (ax.set_xticklabels if axis == 'x' else ax.set_yticklabels)([f'{v:g}' for v in vals])
    ax.minorticks_off()


def save(fig, name, script=None):
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / f'{name}.pdf')
    fig.savefig(FIGS / f'{name}.png', dpi=200)
    plt.close(fig)
    if script:                                 # a copy in the results pack: the figure, the script that drew it, this file
        d = PACK / '9_figures'
        d.mkdir(exist_ok=True)
        for q in (FIGS / f'{name}.pdf', FIGS / f'{name}.png', Path(script), Path(__file__)):
            if q.resolve() != (d / q.name).resolve():
                shutil.copy(q, d / q.name)
    return FIGS / f'{name}.pdf'
