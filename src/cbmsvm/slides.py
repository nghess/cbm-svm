"""The slide format of every cbm figure (the user, Dec 23, 2026; d:/code/CLAUDE.md). **cbm-qc's `qc/slides.py` is the master**: change it there, then copy
the file as it is into a project's package. Nothing in it needs editing, and projects don't import it from cbm-qc.

    from <package> import slides
    slides.use()
    fig, axes = slides.figure(1, 3, sharey=True)
    ...
    slides.finish(fig, 'Slide title', 'nb1_file_name', key='What the marks mean.')

Every figure is one 16:9 slide of the same size, so text looks the same size in all of them: a left-aligned title, an optional footer key, and a PNG in the
repo's output/slides/. cbm-qc nb4 (the style guide) shows an example.

**The text sizes are set here and nowhere else**: slide title 24, panel titles 18, axis and color-bar labels 15, text and legends 14, tick labels and the
footer 13. A label that does not fit gets a better layout, not a smaller size.

History: from cbm-classify, copied on to cbm-decode, cbm-emd, cbm-remapping, cbm-sr, cbm-direction and cbm-rotate-decoder, and moved here on Dec 23, 2026.
"""
from pathlib import Path

import matplotlib.pyplot as plt

INK, MUTED, GRID_COLOR, PAPER = '#0b0b0b', '#52514e', '#e4e3df', '#ffffff'
SLIDE = (13.33, 7.5)                                  # inches: a 16:9 slide
REPO = next(p for p in Path(__file__).resolve().parents if (p / 'README.md').exists())      # the repo this copy is in
OUT_DIR = REPO / 'output' / 'slides'
MARGINS = dict(top=0.83, bottom=0.15, left=0.08, right=0.97)
STYLE = {
    'figure.facecolor': PAPER, 'axes.facecolor': PAPER, 'savefig.facecolor': PAPER,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': MUTED,
    'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED, 'text.color': INK,
    'font.family': 'Arial', 'font.size': 14, 'axes.titlesize': 18, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left',
    'axes.labelsize': 15, 'xtick.labelsize': 13, 'ytick.labelsize': 13, 'legend.fontsize': 14,
    'legend.title_fontsize': 14, 'legend.frameon': False, 'figure.dpi': 80, 'savefig.dpi': 200,
}


def use():
    """Apply the slide style to every figure drawn after this; notebooks show figures at double resolution, and whole:
    Jupyter otherwise trims each figure's margins, which gives every slide its own size again."""
    plt.rcParams.update(STYLE)
    try:
        from matplotlib_inline.backend_inline import set_matplotlib_formats
        set_matplotlib_formats('retina', bbox_inches=None)
    except Exception:                                  # not in a notebook
        pass


def figure(nrows=1, ncols=1, wspace=0.25, hspace=0.6, squeeze=True, width_ratios=None, **margins_and_kw):
    """plt.subplots on a slide, leaving room at the top and bottom for finish's title and key. Margins (top, bottom, left, right; figure
    fractions) override MARGINS; other keywords go to plt.subplots."""
    margins = {k: margins_and_kw.pop(k) for k in list(margins_and_kw) if k in MARGINS}
    grid = {**MARGINS, **margins, 'wspace': wspace, 'hspace': hspace}
    return plt.subplots(nrows, ncols, figsize=SLIDE, squeeze=squeeze, width_ratios=width_ratios, gridspec_kw=grid, **margins_and_kw)


def _wrap(text, width):
    """Break a figure text between words so no line is wider than `width` (pixels)."""
    renderer = text.figure.canvas.get_renderer()
    lines = ['']
    for word in text.get_text().split(' '):
        trial = f'{lines[-1]} {word}' if lines[-1] else word
        text.set_text(trial)
        if lines[-1] and text.get_window_extent(renderer).width > width:
            lines.append(word)
        else:
            lines[-1] = trial
    text.set_text('\n'.join(lines))


def finish(fig, title, name, key=None, left=None):
    """Title and footer key, both starting at `left` (figure fraction; default: the left edge of the leftmost panel); then save to
    OUT_DIR/<name>.png and show."""
    left = min(ax.get_position().x0 for ax in fig.axes) if left is None else left
    fig.suptitle(title, x=left, y=0.98, ha='left', va='top', fontsize=24, fontweight='bold')
    if key:
        _wrap(fig.text(left, 0.015, key, ha='left', va='bottom', fontsize=13, color=MUTED), (0.99 - left) * fig.bbox.width)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / f'{name}.png')
    plt.show()
