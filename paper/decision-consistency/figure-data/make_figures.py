"""Figures of the paper "A Gold-Standard Test for Decision Hallucinations in Riichi Mahjong AI".

Every plotted number is read from the CSV files next to this program; nothing is estimated here.
Style: Times New Roman from the system font folders, muted colors that stay apart for color-blind readers, series told
apart by color, line style and marker together.

Usage: python make_figures.py [--out DIR] [--only NAME ...] [--check]
"""
import argparse
import csv
import os
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager as fm  # noqa: E402
from matplotlib.legend_handler import HandlerTuple  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Patch, Rectangle  # noqa: E402
from matplotlib.text import Text  # noqa: E402
from matplotlib.ticker import FixedLocator, NullFormatter  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA = HERE

for folder in ('C:/Windows/Fonts', '/mnt/c/Windows/Fonts', '/usr/share/fonts/truetype/msttcorefonts', '/Library/Fonts',
               '/System/Library/Fonts/Supplemental'):
    for name in ('times.ttf', 'timesbd.ttf', 'timesi.ttf', 'timesbi.ttf', 'Times_New_Roman.ttf', 'Times_New_Roman_Bold.ttf',
                 'Times New Roman.ttf', 'Times New Roman Bold.ttf'):
        path = os.path.join(folder, name)
        if os.path.exists(path):
            fm.fontManager.addfont(path)

plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'Nimbus Roman', 'DejaVu Serif'], 'mathtext.fontset': 'stix',
    'font.size': 8.5, 'axes.labelsize': 8.5, 'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8,
    'axes.linewidth': 0.7, 'axes.edgecolor': 'black', 'axes.labelcolor': 'black', 'text.color': 'black',
    'xtick.color': 'black', 'ytick.color': 'black', 'xtick.direction': 'in', 'ytick.direction': 'in',
    'xtick.major.size': 2.8, 'ytick.major.size': 2.8, 'xtick.major.width': 0.7, 'ytick.major.width': 0.7,
    'xtick.minor.size': 1.6, 'ytick.minor.size': 1.6, 'axes.labelpad': 2.5, 'xtick.major.pad': 2.5, 'ytick.major.pad': 2.5,
    'legend.frameon': False, 'legend.handlelength': 2.2, 'legend.borderpad': 0.2, 'legend.labelspacing': 0.3,
    'lines.linewidth': 1.1, 'lines.markersize': 4.2, 'errorbar.capsize': 1.8, 'patch.linewidth': 0.6, 'hatch.linewidth': 0.6,
    'savefig.dpi': 300, 'figure.dpi': 300,
})

INK, GREY = '#1f1f1f', '#777777'
HUMAN, PUBLIC = '#2c4b7c', '#cf8a2e'                     # human games and public games
MEAN = '#5e3c74'                                         # the mean and its interval in Figure 3
ARROWS = ('#9c3d30', '#1f4e79', '#9a7a1c', '#2e7572')    # the exchanges in Figure 1


# ------------------------------------------------------------------------------------------ helpers
def read(name):
    with open(DATA / name, encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def num(s):
    return float(s) if s not in ('', None) else None


def figure(width, height):
    return plt.figure(figsize=(width, height))


def axes(fig, x, y, w, h, **kw):
    """Axes placed in inches from the lower left corner."""
    width, height = fig.get_size_inches()
    return fig.add_axes([x / width, y / height, w / width, h / height], **kw)


def label(fig, x, y, text, **kw):
    """Figure text placed in inches."""
    width, height = fig.get_size_inches()
    kw.setdefault('va', 'baseline')
    return fig.text(x / width, y / height, text, **kw)


def panel(fig, x, y, letter, text=''):
    """Bold panel letter followed by a short heading on the same baseline."""
    first = label(fig, x, y, f'({letter})', fontsize=9, fontweight='bold', ha='left')
    if text:
        renderer = fig.canvas.get_renderer()
        width = first.get_window_extent(renderer).width / fig.dpi
        label(fig, x + width + 0.045, y, text, fontsize=9, ha='left')


def yerr(values, lows, highs):
    return [[v - lo for v, lo in zip(values, lows)], [hi - v for v, hi in zip(values, highs)]]


def check_layout(fig, name):
    """Report text that leaves the canvas or overlaps other text."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    box = fig.bbox
    texts = []
    for t in fig.findobj(Text):
        if not t.get_visible() or not t.get_text().strip():
            continue
        e = t.get_window_extent(renderer)
        if e.width <= 0 or e.height <= 0:
            continue
        if e.x0 < box.x0 - 1 or e.y0 < box.y0 - 1 or e.x1 > box.x1 + 1 or e.y1 > box.y1 + 1:
            print(f'  [{name}] outside the canvas: {t.get_text()!r}')
        if t.get_fontsize() < 7.99:
            print(f'  [{name}] smaller than 8 pt: {t.get_text()!r} ({t.get_fontsize()})')
        texts.append((t.get_text(), e))
    for i, (a, ea) in enumerate(texts):
        for b, eb in texts[i + 1:]:
            dx = min(ea.x1, eb.x1) - max(ea.x0, eb.x0)
            dy = min(ea.y1, eb.y1) - max(ea.y0, eb.y0)
            if dx > 3 and dy > 3:
                print(f'  [{name}] overlap: {a!r} / {b!r}')


def save(fig, folder, stem, check):
    folder.mkdir(parents=True, exist_ok=True)
    if check:
        check_layout(fig, stem)
    fig.savefig(folder / (stem + '.png'), facecolor='white')
    plt.close(fig)
    print('wrote', stem)


# -------------------------------------------------------------------------------------- figures
def fig1(out, check):
    W, H = 7.0, 4.42
    fig = figure(W, H)
    ax = axes(fig, 0, 0, W, H)
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis('off')
    MAN, PIN, SOU, HON = '#e8d5cf', '#d3dfec', '#dce8dc', '#ebebeb'
    RED = '#b3261e'
    size, gap = 0.215, 0.026

    def tile(x, y, text, color, w=size, fontsize=8, ink=INK):
        ax.add_patch(Rectangle((x, y), w, size + 0.04, facecolor=color, edgecolor=ink, lw=0.7, zorder=2))
        ax.text(x + w / 2, y + (size + 0.04) / 2, text, ha='center', va='center', fontsize=fontsize, color=ink, zorder=3)

    def row(x, y, suit, color):
        names = ['E', 'S', 'W', 'N', 'P', 'F', 'C'] if suit == 'z' else [f'{n}{suit}' for n in range(1, 10)]
        for i, name in enumerate(names):
            tile(x + i * (size + gap), y, name, color)
        if suit != 'z':                                          # the red five, set apart from the nine ordinary kinds
            tile(x + 9 * (size + gap) + 0.05, y, f'5{suit}', color, ink=RED)

    panel(fig, 0.04, 4.20, 'a', 'Interchange of characters and circles')
    left, right, span = 0.88, 4.46, 10 * size + 9 * gap + 0.05
    ax.text(left + span / 2, 3.92, 'original position', ha='center', va='bottom', fontsize=8.5, fontstyle='italic')
    ax.text(right + span / 2, 3.92, 'transformed position', ha='center', va='bottom', fontsize=8.5, fontstyle='italic')
    ys = [3.59, 3.25, 2.91, 2.57]
    for y, name in zip(ys, ('Characters', 'Circles', 'Bamboos', 'Honours')):
        ax.text(left - 0.1, y + 0.12, name, ha='right', va='center', fontsize=8.5)
    for y, suit, color in zip(ys, 'mpsz', (MAN, PIN, SOU, HON)):
        row(left, y, suit, color)
    for y, suit, color in zip(ys, 'pmsz', (PIN, MAN, SOU, HON)):   # the image of every tile stands in the same row
        row(right, y, suit, color)
    x_from, x_to = left + span + 0.08, right - 0.08
    for y, color, lw, ls in ((ys[0], ARROWS[0], 1.1, '-'), (ys[1], ARROWS[1], 1.1, (0, (4, 2))), (ys[2], GREY, 0.8, '-'), (ys[3], GREY, 0.8, '-')):
        ax.add_patch(FancyArrowPatch((x_from, y + 0.12), (x_to, y + 0.12), arrowstyle='-|>', mutation_scale=9, lw=lw, color=color, ls=ls,
                                     zorder=1))
    ax.text(3.50, 2.30, 'Applied to hands, draws, discards, open melds, dora indicators and legal moves; bamboos and honours are unchanged.',
            ha='center', va='center', fontsize=8)

    panel(fig, 0.04, 1.94, 'b', 'Exchange of two forced discards after three riichi')
    cols = [1.33, 2.75, 4.17, 6.02]
    heads = ['Player to the right\n(in riichi)', 'Player across\n(in riichi)', 'Player to the left\n(in riichi)', 'Observer']
    for x, head in zip(cols, heads):
        ax.text(x + (0 if head == 'Observer' else 0.14), 1.56, head, ha='center', va='center', fontsize=8.5, linespacing=1.15)
    fill = {'x': '#efdcb0', 'y': '#cfe0de', 'z': HON}
    for name, y, tiles in (('original', 0.98, 'xyz'), ('exchanged', 0.42, 'yxz')):
        ax.text(0.56, y + 0.12, name, ha='center', va='center', fontsize=8.5, fontstyle='italic')
        for x, t in zip(cols[:3], tiles):
            tile(x - 0.12, y, f'${t}$', fill[t], w=0.24, fontsize=10)
            ax.text(x + 0.17, y + 0.12, 'drawn and\ndiscarded', ha='left', va='center', fontsize=8, color='#555555', linespacing=1.05)
        ax.text(cols[3], y + 0.12, 'draw, then choice of move', ha='center', va='center', fontsize=8.5)
        for x1, x2 in ((cols[0] + 0.74, cols[1] - 0.2), (cols[1] + 0.74, cols[2] - 0.2), (cols[2] + 0.74, cols[3] - 0.76)):
            ax.add_patch(FancyArrowPatch((x1, y + 0.12), (x2, y + 0.12), arrowstyle='-|>', mutation_scale=7, lw=0.7, color=GREY, zorder=1))
    ax.add_patch(FancyArrowPatch((cols[0], 0.96), (cols[1], 0.70), arrowstyle='-|>', mutation_scale=9, lw=1.0, color=ARROWS[2], zorder=1))
    ax.add_patch(FancyArrowPatch((cols[1], 0.96), (cols[0], 0.70), arrowstyle='-|>', mutation_scale=9, lw=1.0, color=ARROWS[3], ls=(0, (4, 2)), zorder=1))
    ax.text(3.50, 0.13, 'In both versions no player has a choice before the turn of the observer, and the waits of every opponent are the same.', ha='center', va='center', fontsize=8)
    save(fig, out, 'fig1_transforms', check)


def fig2(out, check):
    rows = read('fig2.csv')
    W, H = 7.0, 5.98
    fig = figure(W, H)
    color = {'human': HUMAN, 'public': PUBLIC}
    hatch = {'human': None, 'public': '/////'}
    line = {'human': ('o', '-'), 'public': ('s', (0, (4, 2)))}

    def share_bars(ax, sel, models, xmax):
        """Grouped horizontal bars: one group per program, one bar per set of games, with the count beside each bar."""
        h = 0.36
        for k, model in enumerate(models):
            for off, games in ((-h / 2, 'human'), (h / 2, 'public')):
                r = next(r for r in sel if r['model'] == model and r['games'] == games)
                v, lo, hi = num(r['share']), num(r['ci99_low']), num(r['ci99_high'])
                ax.barh([k + off], [v], h, color=color[games], edgecolor='white', hatch=hatch[games], linewidth=0.5, zorder=2)
                ax.errorbar([v], [k + off], xerr=[[v - lo], [hi - v]], fmt='none', ecolor=INK, elinewidth=0.7, capsize=1.8, capthick=0.7,
                            zorder=3)
                ax.text(hi + xmax * 0.015, k + off, f'{int(r["changed"])}/{int(r["questions"]):,}', ha='left', va='center', fontsize=8)
        ax.set_yticks(range(len(models)))
        ax.set_yticklabels([{'our model': 'Our model', 'PXR, calibrated': 'PXR,\ncalibrated'}.get(m, m) for m in models], linespacing=1.0)
        ax.tick_params(axis='y', length=0)
        ax.set_ylim(len(models) - 0.45, -0.55)
        ax.set_xlim(0, xmax)

    a = [r for r in rows if r['panel'] == 'a']
    ax = axes(fig, 0.62, 3.43, 2.33, 2.12)
    panel(fig, 0.04, 5.64, 'a', 'Interchange of two suits')
    share_bars(ax, a, ['Miai', 'Mortal', 'PXR'], 9)
    ax.set_xticks([0, 2, 4, 6, 8])
    ax.set_xlabel('First choice changed (%)')

    b = [r for r in rows if r['panel'] == 'b']
    ax = axes(fig, 4.18, 3.43, 2.7, 2.12)
    panel(fig, 3.42, 5.64, 'b', 'Exchange of two forced discards')
    share_bars(ax, b, ['Mortal', 'Miai', 'PXR', 'PXR, calibrated', 'our model'], 36)
    ax.set_xticks([0, 10, 20, 30])
    ax.set_xlabel('Danger value changed by 5 points or more (%)')

    c = [r for r in rows if r['panel'] == 'c']
    ax = axes(fig, 0.95, 0.83, 5.93, 1.73)
    panel(fig, 0.04, 2.68, 'c', 'Switch rate of Miai by margin')
    bins = sorted({(int(num(r['margin_low'])), int(num(r['margin_high']))) for r in c})
    for games, dx in (('human', -0.07), ('public', 0.07)):
        sel = [next(r for r in c if r['games'] == games and int(num(r['margin_low'])) == lo) for lo, _ in bins]
        x = [i + dx for i in range(len(bins))]
        v = [num(r['share']) for r in sel]
        marker, ls = line[games]
        ax.errorbar(x, v, yerr=yerr(v, [num(r['ci99_low']) for r in sel], [num(r['ci99_high']) for r in sel]), color=color[games],
                    marker=marker, ls=ls, ms=4.2, elinewidth=0.8, capsize=2.2, capthick=0.7, zorder=3)
    ax.set_xlim(-0.5, len(bins) - 0.5)
    ax.set_xticks(range(len(bins)))
    ax.set_xticklabels([f'{lo}\u2013{hi}' for lo, hi in bins])
    ax.set_ylim(-1.8, 65)
    ax.set_yticks([0, 20, 40, 60])
    ax.set_ylabel('Switch rate (%)')
    # changed / asked under each group, one row per set of positions
    for games, row_y in (('human', 0.49), ('public', 0.34)):
        for i, (lo, _) in enumerate(bins):
            r = next(r for r in c if r['games'] == games and int(num(r['margin_low'])) == lo)
            px = 0.95 + 5.93 * (i + 0.5) / len(bins)
            label(fig, px, row_y, f'{int(r["changed"])}/{int(r["questions"]):,}', ha='center', fontsize=8, color=color[games])
    label(fig, 0.86, 0.49, 'human', ha='right', fontsize=8, color=HUMAN)
    label(fig, 0.86, 0.34, 'public', ha='right', fontsize=8, color=PUBLIC)
    label(fig, 0.95 + 5.93 / 2, 0.09, 'Margin of the first choice over the second (percentage points)', ha='center', fontsize=8.5)

    handles = [(Patch(facecolor=HUMAN, edgecolor='white'), Line2D([], [], color=HUMAN, marker='o', ls='-')),
               (Patch(facecolor=PUBLIC, edgecolor='white', hatch='/////'), Line2D([], [], color=PUBLIC, marker='s', ls=(0, (4, 2))))]
    fig.legend(handles, ['Human games', 'Public games between programs'], loc='upper center', ncol=2,
               bbox_to_anchor=(0.5, 1.0), handler_map={tuple: HandlerTuple(ndivide=None, pad=0.6)}, handlelength=4.2, columnspacing=2.5)
    save(fig, out, 'fig2_results', check)


def fig3(out, check):
    rows = read('fig3.csv')
    W, H = 7.0, 5.24
    fig = figure(W, H)
    sets = {}
    for games in ('human', 'public'):
        sel = [r for r in rows if r['games'] == games]
        sets[games] = ([(int(r['bin_low_or_item']), int(r['bin_high']), int(float(r['value']))) for r in sel if r['kind'] == 'bin'],
                       {r['bin_low_or_item']: float(r['value']) for r in sel if r['kind'] == 'summary'})
    used = [(lo, hi) for bins, _ in sets.values() for lo, hi, n in bins if n]
    xmin, xmax = min(lo for lo, _ in used), max(hi for _, hi in used)
    heads = {'human': 'Human games', 'public': 'Public games between programs'}
    for games, letter, y in (('human', 'a', 2.97), ('public', 'b', 0.64)):
        bins, summary = sets[games]
        big = HUMAN if games == 'human' else PUBLIC
        ax = axes(fig, 0.55, y, 6.35, 1.93)
        panel(fig, 0.04, y + 2.01, letter, f'{heads[games]}: {int(summary["cells"]):,} comparisons from {int(summary["games"])} games')
        for lo, hi, n in bins:
            if n == 0:
                continue
            color = big if (lo >= 5 or hi <= -5) else '#c4c4c4'
            ax.bar([(lo + hi) / 2], [n], hi - lo, color=color, edgecolor='white', linewidth=0.5, zorder=2,
                   hatch='/////' if games == 'public' and color == big else None)
            if lo >= 5 or n >= 100:
                shift = 0.4 if lo == 1 else 0                    # clear of the mean line and its band
                ax.text((lo + hi) / 2 + shift, n * 1.15, f'{n:,}', ha='center', va='bottom', fontsize=8, zorder=4,
                        bbox=dict(facecolor='white', edgecolor='none', pad=0.4))
        for x in (-5, 5):
            ax.axvline(x, color=GREY, lw=0.7, ls=(0, (1, 1.3)), zorder=1)
        ax.axvline(0, color=INK, lw=0.8, zorder=3)
        mean = summary['mean difference in points, averaged by game']
        ax.axvspan(summary['99% interval of the mean, low'], summary['99% interval of the mean, high'], color=MEAN, alpha=0.22, lw=0,
                   zorder=2.5)
        ax.axvline(mean, color=MEAN, lw=1.1, ls=(0, (4, 2)), zorder=3)
        ax.annotate(f'mean +{mean:.2f}', xy=(mean, 1100), xytext=(5.6, 1100), fontsize=8, va='center', color=MEAN,
                    arrowprops=dict(arrowstyle='-', lw=0.7, color=MEAN, shrinkA=1, shrinkB=0))
        ax.set_yscale('log')
        ax.set_ylim(0.8, 2500)
        ax.yaxis.set_major_locator(FixedLocator([1, 10, 100, 1000]))
        ax.set_yticklabels(['1', '10', '100', '1,000'])
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xlim(xmin - 0.3, xmax + 0.3)
        ax.set_xticks(range(-5, xmax + 1, 5))
        ax.set_xticks(range(xmin, xmax + 1), minor=True)
        ax.set_ylabel('Comparisons (log scale)')
        ax.text(18.5, 200, f'{int(summary["cells changed by 5 points or more"])} comparisons differ by 5 points or more,\n'
                           f'all {int(summary["of these, higher when another player discarded the tile"])} in the same direction',
                ha='center', va='center', fontsize=8.5, color=INK)
    label(fig, 0.55 + 6.35 / 2, 0.10, 'Danger value when another player discarded the suji counterpart, minus its value\n'
                                      'when the opponent concerned discarded it (percentage points)',
          ha='center', fontsize=8.5, linespacing=1.15)
    save(fig, out, 'fig3_direction', check)


FIGURES = {'fig1': fig1, 'fig2': fig2, 'fig3': fig3}


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--out', type=Path, default=HERE.parent / 'figures')
    p.add_argument('--only', nargs='*', default=None, help='figure names such as fig2')
    p.add_argument('--check', action='store_true', help='report overlapping, clipped or small text')
    a = p.parse_args()
    for name, fn in FIGURES.items():
        if a.only and name not in a.only:
            continue
        fn(a.out, a.check)


if __name__ == '__main__':
    main()
