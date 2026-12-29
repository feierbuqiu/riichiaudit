"""Figures of the paper "Tile Reading in Riichi Mahjong".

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
from matplotlib.patches import FancyArrowPatch, Patch, Polygon, Rectangle  # noqa: E402
from matplotlib.text import Text  # noqa: E402
from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator  # noqa: E402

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

# One thing, one color, in every figure.
INK, GREY, PALE = '#1f1f1f', '#777777', '#d9d9d9'
JADE, THRONE = '#1f4e79', '#c0702a'                      # the two rooms: deep blue, burnt ochre
RIICHI, OPEN_LATE, OPEN_EARLY = '#5e3c74', '#2e7572', '#8a6a4a'   # opponents: plum, teal, brown
OURS, MIAI, PXR, MORTAL = '#2e6b45', '#9a7a1c', '#9c3d30', '#6b6b6b'
ROOM = {'Jade': JADE, 'Throne': THRONE, 'both rooms': INK}
ROOM_MARK = {'Jade': 'o', 'Throne': 's', 'both rooms': 'D'}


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


def rooms_legend_handles():
    return ([(Patch(facecolor=JADE, edgecolor=JADE), Line2D([], [], color=JADE, marker='o', ls='-')),
             (Patch(facecolor=THRONE, edgecolor='white', hatch='/////'), Line2D([], [], color=THRONE, marker='s', ls=(0, (4, 2))))],
            ['Jade Room', 'Throne Room'])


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


# ------------------------------------------------------------------------------------- eight questions
def eight_dimensions(out, check):
    d = {(r['panel'], r['room'], r['category']): r for r in read('fig03_eight_dimensions.csv')}
    W, H = 7.0, 5.42
    fig = figure(W, H)
    label(fig, 0.04, H - 0.18, 'Present discard', fontsize=9.5, fontweight='bold')
    label(fig, 0.04, 2.66, 'Following turns', fontsize=9.5, fontweight='bold')
    handles, names = rooms_legend_handles()
    fig.legend(handles, names, loc='upper right', bbox_to_anchor=(1.0, 1.005), ncol=2, handler_map={tuple: HandlerTuple(ndivide=None, pad=0.6)},
               handlelength=3.4, columnspacing=1.6)
    rooms = ('Jade', 'Throne')

    def cell(panel_key, room, cat, key='value'):
        return num(d[(panel_key, room, cat)][key])

    def bars(ax, key, cats, fmt, pad, width=0.34, ci=True):
        for i, room in enumerate(rooms):
            xs = [j + (i - 0.5) * (width + 0.02) for j in range(len(cats))]
            vs = [cell(key, room, c) for c in cats]
            ax.bar(xs, vs, width, color=ROOM[room], edgecolor=ROOM[room] if i == 0 else 'white', hatch=None if i == 0 else '/////', linewidth=0.5, zorder=2)
            if ci:
                lo, hi = [cell(key, room, c, 'ci99_low') for c in cats], [cell(key, room, c, 'ci99_high') for c in cats]
                ax.errorbar(xs, vs, yerr=yerr(vs, lo, hi), fmt='none', ecolor=INK, elinewidth=0.7, capsize=1.5, capthick=0.7, zorder=3)
            if room == 'Jade':
                for x, c, v in zip(xs, cats, vs):
                    top = cell(key, room, c, 'ci99_high') if ci else v
                    ax.text(x, top + pad, fmt.format(v), ha='center', va='bottom', fontsize=8, zorder=5)
        ax.set_xticks(range(len(cats)))
        ax.tick_params(axis='x', length=0)

    def lines(ax, key, cats):
        for room, ls in (('Jade', '-'), ('Throne', (0, (4, 2)))):
            vs = [cell(key, room, c) for c in cats]
            xs = [j + (-0.07 if room == 'Jade' else 0.07) for j in range(len(cats))]
            ax.plot(xs, vs, color=ROOM[room], marker=ROOM_MARK[room], ls=ls, ms=4.2 if room == 'Jade' else 3.6,
                    zorder=4 if room == 'Jade' else 3, mfc=ROOM[room] if room == 'Jade' else 'white', mew=0.9)
        ax.set_xticks(range(len(cats)))

    xs1 = [0.0, 1.75, 3.5, 5.25]
    y1, h1 = 3.44, 1.42
    ty1 = y1 + h1 + 0.12

    # (a) is he ready
    ax = axes(fig, xs1[0] + 0.43, y1, 1.24, h1)
    panel(fig, xs1[0] + 0.02, ty1, 'a', 'Tenpai status')
    bars(ax, 'a', ['discard from the hand', '4+ drawn tiles in a row'], '{:.0f}', 0.8)
    ax.set_xticklabels(['Discard\nfrom hand', '4+ drawn\nin a row'])
    ax.set_ylim(0, 78)
    ax.set_yticks([0, 25, 50, 75])
    ax.set_ylabel('Tenpai rate (%)')

    # (b) is this his tile
    ax = axes(fig, xs1[1] + 0.43, y1, 1.24, h1)
    panel(fig, xs1[1] + 0.02, ty1, 'b', 'Deal-in probability')
    bars(ax, 'b', ['discarded by another player after the riichi', 'discarded only before the riichi'], '{:.1f}', 0.15)
    ax.set_xticklabels(['After the\nriichi', 'Only before\nthe riichi'])
    for room, ls in (('Jade', (0, (4, 2))), ('Throne', (0, (1, 1.2)))):
        ax.axhline(cell('b', room, 'no suji'), color=ROOM[room], lw=1.0, ls=ls, zorder=4)
    ax.text(-0.02, 8.25, 'no suji', ha='center', va='bottom', fontsize=8, fontstyle='italic')
    ax.set_xlim(-0.55, 1.55)
    ax.set_ylim(0, 11.2)
    ax.set_yticks([0, 2, 4, 6, 8, 10])
    ax.set_ylabel('Deal-in rate (%)')
    ax.set_xlabel('Suji discarded by others')

    # (c) what will it cost
    ax = axes(fig, xs1[2] + 0.43, y1, 1.24, h1)
    panel(fig, xs1[2] + 0.02, ty1, 'c', 'Deal-in cost')
    cats = ['0', '1', '2', '3+']
    lines(ax, 'c', cats)
    ax.set_xticklabels(cats)
    for i, c in enumerate(cats):
        v = cell('c', 'Jade', c)
        ax.text(i - (0.12 if i else -0.06), v + 14, f'{v:.0f}', ha='center', va='bottom', fontsize=8)
    ax.set_xlim(-0.4, 3.4)
    ax.set_ylim(0, 330)
    ax.set_yticks([0, 100, 200, 300])
    ax.set_ylabel('Expected cost (points)')
    ax.set_xlabel('Visible dora')

    # (d) will he call it
    ax = axes(fig, xs1[3] + 0.43, y1, 1.27, h1)
    panel(fig, xs1[3] + 0.02, ty1, 'd', 'Claims into tenpai')
    bars(ax, 'd', ['concealed hand', 'one open meld', 'two open melds'], '{:.0f}', 1.0, width=0.37)
    ax.set_xticklabels(['0', '1', '2'])
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel('Claim rate, sequence only (%)')
    ax.set_xlabel('Open melds')

    y2, h2 = 0.62, 1.55
    ty2 = y2 + h2 + 0.14
    # (e) is it still in the wall
    ax = axes(fig, 0.43, y2, 1.12, h2)
    panel(fig, 0.02, ty2, 'e', 'Wall content')
    cats = ['0', '1', '2', '3', '4']
    lines(ax, 'e', cats)
    ax.set_xticklabels(cats)
    for i, off in ((0, -3.9), (4, 1.4)):
        v = cell('e', 'Jade', str(i))
        ax.text(i + (0.15 if i == 0 else -0.15), v + off, f'{v:.0f}', ha='center', va='bottom', fontsize=8)
    ax.set_xlim(-0.35, 4.35)
    ax.set_ylim(35, 70)
    ax.set_yticks([40, 50, 60, 70])
    ax.set_ylabel('Share in the wall (%)')
    ax.set_xlabel('Neighbouring\nranks discarded')

    # (f) will he let it go
    ax = axes(fig, 2.45, y2, 1.20, h2)
    panel(fig, 1.64, ty2, 'f', 'Release probability')
    cats = ['visible honour', 'safe tile', 'suji', 'no suji 1289', 'no suji 37', 'no suji 456']
    names_f = ['Visible honour', 'Safe tile', 'Suji', '1289, no suji', '37, no suji', '456, no suji']
    hgt = 0.38
    for i, room in enumerate(rooms):
        ys = [len(cats) - 1 - j + (0.5 - i) * (hgt + 0.02) for j in range(len(cats))]
        vs = [cell('f', room, c) for c in cats]
        ax.barh(ys, vs, hgt, color=ROOM[room], edgecolor=ROOM[room] if i == 0 else 'white', hatch=None if i == 0 else '/////', linewidth=0.5, zorder=2)
        if room == 'Jade':
            for y, c, v in zip(ys, cats, vs):
                ax.text(max(v, cell('f', 'Throne', c)) + 2.0, y - 0.04, f'{v:.0f}', ha='left', va='center', fontsize=8)
    ax.set_yticks(range(len(cats)))
    ax.set_yticklabels(names_f[::-1])
    ax.tick_params(axis='y', length=0)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 50, 100])
    ax.set_ylim(-0.6, len(cats) - 0.4)
    ax.set_xlabel('Discarded within\nfive turns (%)')

    # (g) is he still pushing
    ax = axes(fig, 4.13, y2, 0.91, h2)
    panel(fig, 3.72, ty2, 'g', 'Push/fold stance')
    bars(ax, 'g', ['safe tile, from hand', 'no suji 456, drawn'], '{:.0f}', 0.8)
    ax.set_xticklabels(['Safe,\nfrom\nhand', '456,\ndrawn\ntile'])
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel('Tenpai rate (%)')
    ax.set_xlabel('Tile discarded')
    ax.text(0.04, 0.965, 'one open\nmeld', transform=ax.transAxes, va='top', fontsize=8, linespacing=1.1)

    # (h) what does one safe tile say
    ax = axes(fig, 5.6, y2, 1.35, h2)
    panel(fig, 5.2, ty2, 'h', 'Updating after a passage')
    cats = ['same suit, three ranks apart', 'another suit']
    for j, cat in enumerate(cats):
        for i, room in enumerate(rooms):
            x = j + (i - 0.5) * 0.36
            before, after = cell('h', room, cat + ' | before'), cell('h', room, cat + ' | after')
            ax.add_patch(FancyArrowPatch((x, before), (x, after), arrowstyle='-|>', mutation_scale=6.5, shrinkA=2.6, shrinkB=2.6,
                                         color=ROOM[room], lw=1.0, ls='-' if i == 0 else (0, (3, 1.5)), zorder=2))
            ax.plot([x], [before], marker=ROOM_MARK[room], mfc='white', mec=ROOM[room], mew=1.0, ls='none', ms=4.6, zorder=3)
            ax.plot([x], [after], marker=ROOM_MARK[room], color=ROOM[room], ls='none', ms=4.6, zorder=3)
    for j, cat in enumerate(cats):
        before, after = cell('h', 'Jade', cat + ' | before'), cell('h', 'Jade', cat + ' | after')
        x = j - 0.18
        ax.text(x - 0.08, before + (0.05 if before > after else -0.1), f'{before:.1f}', ha='right', va='bottom' if before > after else 'top', fontsize=8)
        ax.text(x - 0.08, after - (0.05 if before > after else -0.1), f'{after:.1f}', ha='right', va='top' if before > after else 'bottom', fontsize=8)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['Suji\ncounterpart', 'Another\nsuit'])
    ax.tick_params(axis='x', length=0)
    ax.set_xlim(-0.62, 1.52)
    ax.set_ylim(0, 13.2)
    ax.set_yticks([0, 2, 4, 6, 8, 10, 12])
    ax.set_ylabel('Danger (%)')
    ax.legend(handles=[Line2D([], [], marker='o', mfc='white', mec=INK, ls='none', ms=4.4), Line2D([], [], marker='o', color=INK, ls='none', ms=4.4)],
              labels=['before', 'after'], loc='upper center', ncol=2, handlelength=0.8, handletextpad=0.3, columnspacing=0.8, borderaxespad=0.2)
    save(fig, out, 'fig03_eight_dimensions', check)


# --------------------------------------------------------------------- selective effects of the clues
CLUE_NAMES = ['Earlier discard, 1 rank away', 'Earlier discard, 2 ranks away', 'Earlier discard, 4 ranks away', 'Dora 2 (8): 3 (7)',
              'Dora 1 (9): 2, 3 (8, 7)', 'Red five discarded: 3, 7', 'Red five discarded: 1, 9']
CLUE_KEYS = ['early discard, 1 rank away', 'early discard, 2 ranks away', 'early discard, 4 ranks away', 'dora is 2 (8): the 3 (7)',
             'dora is 1 (9): the 2, 3 (8, 7)', 'red five discarded: 3 and 7', 'red five discarded: 1 and 9']


def clue_effects(out, check):
    d = {(r['clue'], r['player'], r['room'], r['wait_type']): r for r in read('fig05_clue_effects.csv')}
    W, H = 7.0, 4.08
    fig = figure(W, H)
    lo_x, hi_x = 0.2, 2.5
    offsets = {('riichi', 'Jade'): 0.27, ('riichi', 'Throne'): 0.09, ('open', 'Jade'): -0.09, ('open', 'Throne'): -0.27}
    marks = {'riichi': 'o', 'open': '^'}
    for k, (letter, block, title) in enumerate((('a', 'two-sided', 'Two-sided waits'), ('b', 'gukei wait', 'Gukei waits'))):
        x0 = 1.66 + k * 2.69
        ax = axes(fig, x0, 0.43, 2.55, 3.18)
        panel(fig, x0, 3.69, letter, title)
        n = len(CLUE_KEYS)
        for i, clue in enumerate(CLUE_KEYS):
            y = n - 1 - i
            if i:
                ax.axhline(y + 0.5, color=PALE, lw=0.6, zorder=0)
            off_scale = []
            for (player, room), off in offsets.items():
                r = d[(clue, player, room, block)]
                v, lo, hi = num(r['ratio']), num(r['ci99_low']), num(r['ci99_high'])
                fill = ROOM[room]
                if v < lo_x:
                    off_scale.append(v)
                    ax.plot([lo_x * 1.05], [y + off], marker=marks[player], color=fill, ms=4.0, ls='none', zorder=3)
                    continue
                ax.errorbar([v], [y + off], xerr=[[v - lo], [hi - v]], fmt=marks[player], color=fill, ms=4.0, mew=0.6,
                            ecolor=fill, elinewidth=0.8, capsize=1.4, capthick=0.7, zorder=3)
            if off_scale:
                ax.text(lo_x * 1.14, y, f'\u2190 beyond the axis: {min(off_scale):.2f}\u2013{max(off_scale):.2f}', ha='left', va='center', fontsize=8)
        ax.axvline(1.0, color=GREY, lw=0.8, ls=(0, (4, 3)), zorder=1)
        ax.set_xscale('log')
        ax.set_xlim(lo_x, hi_x)
        ax.xaxis.set_major_locator(FixedLocator([0.25, 0.5, 1, 2]))
        ax.set_xticklabels(['0.25', '0.5', '1', '2'])
        ax.xaxis.set_minor_locator(FixedLocator([0.3, 0.4, 0.6, 0.7, 0.8, 0.9, 1.5]))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_ylim(-0.5, n - 0.5)
        if k == 0:
            ax.set_yticks(range(n))
            ax.set_yticklabels(CLUE_NAMES[::-1])
        else:
            ax.set_yticks([])
        ax.tick_params(axis='y', length=0)
    label(fig, 1.66 + (2.69 + 2.55) / 2, 0.12, 'Danger from the given type of wait, relative to matched tiles without the clue (ratio)', ha='center', fontsize=8.5)
    handles = [Line2D([], [], marker='o', color=JADE, ls='none'), Line2D([], [], marker='o', color=THRONE, ls='none'),
               Line2D([], [], marker='^', color=JADE, ls='none'), Line2D([], [], marker='^', color=THRONE, ls='none')]
    fig.legend(handles, ['Riichi, Jade Room', 'Riichi, Throne Room', 'Open hand, Jade Room', 'Open hand, Throne Room'],
               loc='upper center', bbox_to_anchor=(0.5, 1.0), ncol=4, handletextpad=0.2, columnspacing=1.4, handlelength=1.0)
    save(fig, out, 'fig05_clue_effects', check)


# ---------------------------------------------------------------------------------------- the ladder
STEP_LABELS = ['safe tiles, situation', '+ tile type', '+ suji', '+ kabe', '+ visible copies', '+ open melds', '+ passed tiles',
               '+ live suji', '+ copies per pattern', '+ discards, order', '+ origin of discards', '+ dora', '+ scores, round']
LINES = {'riichi': dict(color=RIICHI, marker='o', ls='-', off=-0.2, name='Riichi'),
         'open, late': dict(color=OPEN_LATE, marker='^', ls=(0, (4, 2)), off=0.0, name='Open hand, late'),
         'open, early': dict(color=OPEN_EARLY, marker='v', ls=(0, (1, 1.3)), off=0.2, name='Open hand, early'),
         }


def ladder(out, check):
    rows = read('fig06_ladder.csv')
    W, H = 7.0, 5.45
    fig = figure(W, H)
    x_reader = {'pattern count only': 13.4, 'pattern count + overall danger': 14.2, 'PXR': 15.0, 'Miai': 15.8, 'our model': 16.6}
    x0, width = 0.55, 6.40
    ax_a = axes(fig, x0, 2.92, width, 2.17)
    ax_b = axes(fig, x0, 0.77, width, 1.85)
    for ax, key, lo_key, hi_key in ((ax_a, 'share', 'share_low', 'share_high'), (ax_b, 'dealin', 'dealin_low', 'dealin_high')):
        for line, st in LINES.items():
            steps = sorted((r for r in rows if r['line'] == line and r['kind'] == 'step'), key=lambda r: int(r['step']))
            xs = [int(r['step']) for r in steps]
            vs = [num(r[key]) for r in steps]
            lo, hi = [num(r[lo_key]) for r in steps], [num(r[hi_key]) for r in steps]
            ax.errorbar(xs, vs, yerr=yerr(vs, lo, hi), color=st['color'], marker=st['marker'], ls=st['ls'], ms=4.0, lw=1.1,
                        elinewidth=0.6, capsize=1.3, capthick=0.6, zorder=3)
            wanted = tuple(x_reader) if key == 'share' else ('PXR', 'Miai', 'our model')
            for r in rows:
                if r['line'] == line and r['kind'] == 'model' and r['label'] in wanted:
                    v, l, h = num(r[key]), num(r[lo_key]), num(r[hi_key])
                    ax.errorbar([x_reader[r['label']] + st['off']], [v], yerr=[[v - l], [h - v]], fmt=st['marker'], color=st['color'],
                                ms=4.4, mfc='white', mew=1.0, elinewidth=0.7, capsize=1.3, capthick=0.6, zorder=3)
        ax.axvline(12.75, color=GREY, lw=0.7, zorder=1)
        ax.set_xlim(-0.5, 17.1)
        ax.set_xticks(list(range(13)) + sorted(x_reader.values()))
    ax_a.axhline(100, color=OURS, lw=0.8, ls=(0, (4, 3)), zorder=1)
    ax_a.text(0.0, 101.5, 'our model = 100', ha='left', va='bottom', fontsize=8, color=OURS)
    ax_a.set_ylim(-6, 112)
    ax_a.set_yticks([0, 25, 50, 75, 100])
    ax_a.set_ylabel('Information recovered (%)')
    ax_a.set_xticklabels([])
    ax_b.set_yscale('log')
    ax_b.set_ylim(0.03, 15)
    ax_b.yaxis.set_major_locator(FixedLocator([0.1, 0.3, 1, 3, 10]))
    ax_b.set_yticklabels(['0.1', '0.3', '1', '3', '10'])
    ax_b.yaxis.set_minor_formatter(NullFormatter())
    ax_b.set_ylabel('Deal-in rate of the tile\nrated safest (%)')
    short = {'pattern count only': 'pattern count', 'pattern count + overall danger': '+ overall danger', 'our model': 'our model'}
    labels = STEP_LABELS + [short.get(n, n) for n, _ in sorted(x_reader.items(), key=lambda kv: kv[1])]
    ax_b.set_xticklabels(labels, rotation=40, ha='right', rotation_mode='anchor')
    for ax in (ax_a, ax_b):
        ax.tick_params(axis='x', which='both', top=False)
    ax_b.text((x_reader['pattern count only'] + x_reader['pattern count + overall danger']) / 2, 0.55, 'not evaluated', rotation=90, ha='center', va='center', fontsize=8, fontstyle='italic', color=GREY)
    panel(fig, 0.03, 5.15, 'a')
    panel(fig, 0.03, 2.68, 'b')
    label(fig, x0 + width * (6 + 0.5) / 17.6, 5.15, 'Clues added successively', ha='center', fontsize=8.5)
    label(fig, x0 + width * (15.0 + 0.5) / 17.6, 5.15, 'Models', ha='center', fontsize=8.5)
    handles = [Line2D([], [], color=s['color'], marker=s['marker'], ls=s['ls']) for s in LINES.values()]
    fig.legend(handles, [s['name'] for s in LINES.values()], loc='upper center', bbox_to_anchor=(0.5, 1.0), ncol=3, columnspacing=2.0, handlelength=2.8)
    save(fig, out, 'fig06_ladder', check)


# --------------------------------------------------------------------------- the other seven questions
def seven_dimensions(out, check):
    rows = read('fig07_seven_dimensions.csv')
    d = {(r['panel'], r['series'], r['category']): r for r in rows}
    W, H = 7.0, 9.02
    fig = figure(W, H)

    def cell(p, s, c, key='value'):
        return num(d[(p, s, c)][key])

    def series(ax, p, s, cats, color, marker, ls, ci=True, filled=True, xs=None, **kw):
        xs = list(range(len(cats))) if xs is None else xs
        vs = [cell(p, s, c) for c in cats]
        err = yerr(vs, [cell(p, s, c, 'ci99_low') for c in cats], [cell(p, s, c, 'ci99_high') for c in cats]) if ci else None
        ax.errorbar(xs, vs, yerr=err, color=color, marker=marker, ls=ls, ms=4.0, mfc=color if filled else 'white', mew=0.9,
                    elinewidth=0.7, capsize=1.3, capthick=0.6, zorder=3, **kw)

    # (a) is he ready: three turn bands
    bands = (('7-9', '7th\u20139th discard'), ('10-12', '10th\u201312th discard'), ('13-15', '13th\u201315th discard'))
    cats = ['0', '1', '2', '3', '4+']
    top, h = 8.68, 1.38
    panel(fig, 0.04, top + 0.13, 'a', 'Tenpai status (hands with one open meld)')
    for k, (band, title) in enumerate(bands):
        ax = axes(fig, 0.5 + k * 2.18, top - h, 1.98, h)
        series(ax, 'a', f'no riichi | {band}', cats, GREY, 's', (0, (4, 2)), filled=False)
        series(ax, 'a', f'one riichi | {band}', cats, RIICHI, 'o', '-')
        ax.set_xticks(range(len(cats)))
        ax.set_xticklabels(cats)
        ax.set_xlim(-0.35, 4.35)
        ax.set_ylim(0, 80)
        ax.set_yticks([0, 20, 40, 60, 80])
        ax.text(0.04, 0.96, title, transform=ax.transAxes, va='top', fontsize=8.5)
        if k == 0:
            ax.set_ylabel('Tenpai rate (%)')
        else:
            ax.set_yticklabels([])
    label(fig, 3.7, top - h - 0.36, 'Consecutive discards of the drawn tile', ha='center')
    fig.legend([Line2D([], [], color=GREY, marker='s', mfc='white', ls=(0, (4, 2))), Line2D([], [], color=RIICHI, marker='o')],
               ['no riichi', 'another player in riichi'], loc='upper right', bbox_to_anchor=(0.996, (top + 0.31) / H), ncol=2)

    # (b) value, (c) calls, (d) wall
    y, h = 5.0, 1.45
    ty = y + h + 0.13
    ax = axes(fig, 0.5, y, 1.60, h)
    panel(fig, 0.04, ty, 'b', 'Deal-in cost')
    cats = ['0', '1', '2', '3+']
    series(ax, 'b', 'non-dealer', cats, INK, 'o', '-', ci=False)
    series(ax, 'b', 'dealer', cats, OPEN_EARLY, 's', (0, (4, 2)), ci=False)
    ax.set_xticks(range(4))
    ax.set_xticklabels(cats)
    ax.set_xlim(-0.3, 3.3)
    ax.set_ylim(0, 500)
    ax.set_yticks([0, 100, 200, 300, 400, 500])
    ax.set_ylabel('Expected cost (points)')
    ax.set_xlabel('Visible dora')
    ax.legend([Line2D([], [], color=INK, marker='o'), Line2D([], [], color=OPEN_EARLY, marker='s', ls=(0, (4, 2)))], ['non-dealer', 'dealer'], loc='upper left')

    ax = axes(fig, 2.75, y, 1.55, h)
    panel(fig, 2.3, ty, 'c', 'Claim probability')
    cats = ['concealed hand', 'one open meld', 'two open melds']
    series(ax, 'c', 'chi', cats, INK, 'o', '-')
    series(ax, 'c', 'pon', cats, OPEN_LATE, 's', (0, (4, 2)))
    ax.set_xticks(range(3))
    ax.set_xticklabels(['0', '1', '2'])
    ax.set_xlim(-0.3, 2.3)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel('Claim rate into tenpai (%)')
    ax.set_xlabel('Open melds')
    ax.legend([Line2D([], [], color=INK, marker='o'), Line2D([], [], color=OPEN_LATE, marker='s', ls=(0, (4, 2)))], ['sequence only', 'triplet possible'], loc='lower right')

    ax = axes(fig, 5.0, y, 1.93, h)
    panel(fig, 4.53, ty, 'd', 'Wall content')
    cats = ['0', '1', '2', '3', '4']
    styles = (('0 opponents without a discard in this suit', '#123f3d', 'o', '-'), ('1 opponents without a discard in this suit', '#3f8a86', 's', (0, (4, 2))),
              ('2 opponents without a discard in this suit', '#86bab6', '^', (0, (1, 1.3))))
    for s, c, m, ls in styles:
        series(ax, 'd', s, cats, c, m, ls, ci=False)
    ax.set_xticks(range(5))
    ax.set_xticklabels(cats)
    ax.set_xlim(-0.3, 4.3)
    ax.set_ylim(38, 72)
    ax.set_yticks([40, 50, 60, 70])
    ax.set_ylabel('Share in the wall (%)')
    ax.set_xlabel('Neighbouring ranks discarded')
    ax.legend([Line2D([], [], color=c, marker=m, ls=ls) for _, c, m, ls in styles], ['0', '1', '2'], loc='upper left',
              title='opponents without a\ndiscard in the suit', title_fontsize=8)

    # (e) release and (f) tenpai by class, horizontal
    cats = ['visible honour', 'safe tile', 'unseen honour', 'suji', 'no suji 1289', 'no suji 37', 'no suji 456']
    names = ['Visible honour', 'Safe tile', 'Unseen honour', 'Suji', '1289, no suji', '37, no suji', '456, no suji']
    y, h = 2.45, 1.72
    ty = y + h + 0.13

    def dots(ax, p, series_list, cats, order_names):
        n = len(cats)
        for k, (s, color, marker, off, filled) in enumerate(series_list):
            vs = [cell(p, s, c) for c in cats]
            lo, hi = [cell(p, s, c, 'ci99_low') for c in cats], [cell(p, s, c, 'ci99_high') for c in cats]
            ys = [n - 1 - j + off for j in range(n)]
            ax.errorbar(vs, ys, xerr=yerr(vs, lo, hi), fmt=marker, color=color, mfc=color if filled else 'white', mew=0.9, ms=4.2,
                        elinewidth=0.7, capsize=1.2, capthick=0.6, zorder=3)
        ax.set_yticks(range(n))
        ax.set_yticklabels(order_names[::-1])
        ax.tick_params(axis='y', length=0)
        ax.set_ylim(-0.55, n - 0.45)
        for j in range(n - 1):
            ax.axhline(j + 0.5, color=PALE, lw=0.5, zorder=0)

    ax = axes(fig, 0.98, y, 2.35, h)
    panel(fig, 0.04, ty, 'e', 'Release probability (after a riichi)')
    dots(ax, 'e', [('not dora', INK, 'o', 0.13, True), ('dora', MIAI, 'D', -0.13, False)], cats, names)
    ax.set_xlim(0, 90)
    ax.set_xticks([0, 20, 40, 60, 80])
    ax.set_xlabel('Discarded within five turns (%)')
    ax.legend([Line2D([], [], color=INK, marker='o', ls='none'), Line2D([], [], color=MIAI, marker='D', mfc='white', ls='none')], ['not dora', 'dora'],
              loc='lower right', handlelength=1.0, frameon=True, facecolor='white', edgecolor='none', framealpha=1)

    ax = axes(fig, 4.58, y, 2.35, h)
    panel(fig, 3.62, ty, 'f', 'Push/fold stance: discard of a 4, 5 or 6 without suji')
    cats_f = ['1-6', '7-9', '10-12', '13+']
    styles_f = (('one open meld | drawn tile', OPEN_LATE, 's', (0, (4, 2)), False), ('one open meld | from hand', OPEN_LATE, 'o', '-', True),
                ('concealed hand | drawn tile', GREY, 's', (0, (4, 2)), False), ('concealed hand | from hand', GREY, 'o', '-', True))
    for name, color, marker, ls, filled in styles_f:
        series(ax, 'f', name, cats_f, color, marker, ls, filled=filled)
    ax.set_xticks(range(4))
    ax.set_xticklabels(['1\u20136', '7\u20139', '10\u201312', '13+'])
    ax.set_xlim(-0.3, 3.3)
    ax.set_ylim(0, 139)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_ylabel('Tenpai rate (%)')
    ax.set_xlabel('Discard number')
    ax.legend([Line2D([], [], color=c, marker=m, ls=ls, mfc=c if fill else 'white') for _, c, m, ls, fill in styles_f],
              ['one open meld, drawn tile', 'one open meld, from the hand', 'concealed hand, drawn tile', 'concealed hand, from the hand'],
              loc='upper left', handlelength=2.6, labelspacing=0.25)

    # (g) one passed tile and the next
    cats = ['same suit, 3 ranks apart', 'same suit, 2 ranks apart', 'same suit, 1 rank apart', 'another suit', 'same suit, 4+ ranks apart', 'number and honour', 'two honours']
    names_g = ['Same suit, 3 ranks', 'Same suit, 2 ranks', 'Same suit, 1 rank', 'Another suit', 'Same suit, 4+ ranks', 'Number and honour',
               'Two honours']
    y, h = 0.47, 1.33
    ty = y + h + 0.13
    ax = axes(fig, 1.32, y, 4.72, h)
    panel(fig, 0.04, ty, 'g', 'Updating after a safe passage (at the moment of riichi)')
    n = len(cats)
    for j, c in enumerate(cats):
        yy = n - 1 - j
        before, after = cell('g', 'before', c), cell('g', 'after', c)
        if abs(after - before) >= 0.1:
            ax.add_patch(FancyArrowPatch((before, yy), (after, yy), arrowstyle='-|>', mutation_scale=7, shrinkA=2.4, shrinkB=2.4, color=RIICHI, lw=1.0, zorder=2))
        ax.plot([before], [yy], marker='o', mfc='white', mec=RIICHI, mew=1.0, ms=4.4, ls='none', zorder=3)
        ax.plot([after], [yy], marker='o', color=RIICHI, ms=4.4, ls='none', zorder=3)
        ax.text(1.02, yy, f'{before:.1f} \u2192 {after:.1f}', transform=ax.get_yaxis_transform(), ha='left', va='center', fontsize=8)
        ax.axhline(yy - 0.5, color=PALE, lw=0.5, zorder=0)
    ax.set_yticks(range(n))
    ax.set_yticklabels(names_g[::-1])
    ax.tick_params(axis='y', length=0)
    ax.set_ylim(-0.55, n - 0.45)
    ax.set_xlim(0, 10)
    ax.set_xticks([0, 2, 4, 6, 8, 10])
    ax.set_xlabel('Danger of the second tile (%)')
    ax.legend([Line2D([], [], marker='o', mfc='white', mec=RIICHI, ls='none'), Line2D([], [], marker='o', color=RIICHI, ls='none')],
              ['before the first tile passes', 'after the first tile has passed'], loc='center left', bbox_to_anchor=(0.02, 0.57), handlelength=1.0,
              frameon=True, facecolor='white', edgecolor='none', framealpha=1)
    save(fig, out, 'fig07_seven_dimensions', check)


# ------------------------------------------------------------------------------- how far reading goes
def limits(out, check):
    rows = read('fig10_limits.csv')
    W, H = 7.0, 3.05
    fig = figure(W, H)
    a = [r for r in rows if r['panel'] == 'a']
    ax = axes(fig, 1.38, 0.47, 1.78, 2.2)
    panel(fig, 0.04, 2.83, 'a', 'Hit rates on human riichi')
    names = {'average frequencies only': 'Average\nfrequencies', 'suji, kabe and visible copies': 'Suji, kabe and\nvisible copies',
             'remaining suji and five features added': 'Remaining suji,\nfive features', 'our model': 'Our model', 'PXR': 'PXR', 'backward-inference program': 'Backward\ninference', 'four models combined': 'Four models\ncombined'}
    colors = {'average frequencies only': GREY, 'suji, kabe and visible copies': INK, 'remaining suji and five features added': OPEN_LATE, 'our model': OURS, 'PXR': PXR, 'backward-inference program': OPEN_EARLY, 'four models combined': RIICHI}
    marks = {'average frequencies only': 's', 'suji, kabe and visible copies': 'D', 'remaining suji and five features added': 'P', 'our model': 'o', 'PXR': '>', 'backward-inference program': 'v', 'four models combined': '^'}
    for i, r in enumerate(a):
        y = len(a) - 1 - i
        v, lo, hi = num(r['value']), num(r['ci99_low']), num(r['ci99_high'])
        ax.errorbar([v], [y], xerr=[[v - lo], [hi - v]], fmt=marks[r['series']], color=colors[r['series']], ms=5, elinewidth=0.9, capsize=2.0, capthick=0.8)
        ax.text(v, y + 0.2, f'{v:.1f}', ha='center', va='bottom', fontsize=8)
    ax.set_yticks(range(len(a)))
    ax.set_yticklabels([names[r['series']] for r in a][::-1])
    ax.tick_params(axis='y', length=0)
    ax.set_ylim(-0.5, len(a) - 0.4)
    ax.set_xlim(6, 19)
    ax.set_xticks([6, 9, 12, 15, 18])
    ax.set_xlabel('Hit rate, one kind named (%)')

    b, ci = {}, {}
    for r in rows:
        if r['panel'] == 'b':
            b.setdefault(r['series'], {})[int(r['kinds_named'])] = num(r['value'])
            if r['ci99_low']:
                ci.setdefault(r['series'], {})[int(r['kinds_named'])] = (num(r['ci99_low']), num(r['ci99_high']))
    ax = axes(fig, 3.93, 0.47, 3.0, 2.2)
    panel(fig, 3.45, 2.83, 'b', 'Limit at a table with known habits')
    ks = list(range(1, 9))
    low = [b['limit, lower estimate'][k] for k in ks]
    high = [b['limit, upper estimate'][k] for k in ks]
    ax.fill_between(ks, low, high, color=RIICHI, alpha=0.25, lw=0, zorder=2)
    for series, values, mark, ls in (('limit, lower estimate', low, 'o', '-'), ('limit, upper estimate', high, '^', (0, (4, 2)))):
        lo99, hi99 = [ci[series][k][0] for k in ks], [ci[series][k][1] for k in ks]
        ax.errorbar(ks, values, yerr=yerr(values, lo99, hi99), color=RIICHI, marker=mark, ls=ls, ms=3.6, elinewidth=0.7, capsize=1.6,
                    capthick=0.6, zorder=3)
    floor = [b['safe tiles, tile type and copies only'][k] for k in ks]
    ax.plot(ks, floor, color=INK, marker='D', mfc='white', ls=(0, (6, 2, 1, 2)), ms=3.6, zorder=3)
    rand = [b['34 kinds at random'][k] for k in ks]
    ax.plot(ks, rand, color=GREY, marker='s', mfc='white', ls=(0, (1, 1.3)), ms=3.4, zorder=3)
    ax.text(8.4, 3, f'limit:\n{low[0]:.1f}\u2013{high[0]:.1f}% for 1 kind,\n{low[-1]:.1f}\u2013{high[-1]:.1f}% for 8 kinds',
            ha='right', va='bottom', fontsize=8, linespacing=1.25)
    ax.set_xlim(0.6, 8.55)
    ax.set_ylim(0, 100)
    ax.set_xticks(ks)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel('Number of kinds named')
    ax.set_ylabel('Hit rate (%)')
    ax.legend([(Patch(facecolor=RIICHI, alpha=0.25, lw=0), Line2D([], [], color=RIICHI, marker='o', ms=3.6)),
               Line2D([], [], color=RIICHI, marker='^', ls=(0, (4, 2)), ms=3.6),
               Line2D([], [], color=INK, marker='D', mfc='white', ls=(0, (6, 2, 1, 2)), ms=3.6),
               Line2D([], [], color=GREY, marker='s', mfc='white', ls=(0, (1, 1.3)), ms=3.4)],
              ['limit, lower estimate', 'limit, upper estimate', 'safe tiles, type, visible copies', 'random choice'],
              loc='upper left', handler_map={tuple: HandlerTuple(ndivide=None, pad=0.0)}, handlelength=2.6)
    save(fig, out, 'fig10_limits', check)


# ------------------------------------------------------------------------------ what reading is worth
def value(out, check):
    rows = read('fig11_value.csv')
    W, H = 7.0, 6.2
    fig = figure(W, H)
    x0, width = 2.82, 2.72

    def signed(v, fmt):
        return fmt.format(v).replace('-', '\u2212')

    def group(panel_key, labels, ax, xlim, fmt='{:.0f}', offsets=None):
        data = [r for r in rows if r['panel'] == panel_key]
        keys = [k for k, _ in labels]
        n = len(keys)
        for r in data:
            y = n - 1 - keys.index(r['label'])
            v, lo, hi = num(r['value']), num(r['ci99_low']), num(r['ci99_high'])
            off = 0.0
            if offsets and r['label'] in offsets:
                off = offsets[r['label']][r['room']]
            own = panel_key == 'c'                                    # a table of four copies of PXR belongs to neither room
            ax.errorbar([v], [y + off], xerr=[[v - lo], [hi - v]], fmt='^' if own else ROOM_MARK[r['room']], color=PXR if own else ROOM[r['room']], ms=4.4,
                        elinewidth=0.9, capsize=1.8, capthick=0.8, zorder=3)
            ax.text(1.02, y + off, f'{signed(v, fmt)} ({signed(lo, fmt)} to {signed(hi, fmt)})', transform=ax.get_yaxis_transform(),
                    ha='left', va='center', fontsize=8)
        ax.set_yticks(range(n))
        ax.set_yticklabels([text for _, text in labels][::-1])
        ax.tick_params(axis='y', length=0)
        ax.set_ylim(-0.6, n - 0.4)
        ax.set_xlim(*xlim)

    ax = axes(fig, x0, 4.46, width, 1.38)
    panel(fig, 0.04, 5.9, 'a', 'Single decisions')
    group('a', [('our model vs. suji, kabe and visible copies', 'Our model, against suji, kabe, copies'),
                ('our earlier model, dangerous tiles only, open hands', 'Combined model, dangerous tiles: open hand'),
                ('our earlier model, overall danger only, open hands', 'Combined model, overall danger: open hand'),
                ('our earlier model, dangerous tiles only, riichi', 'Combined model, dangerous tiles: riichi'),
                ('our earlier model, overall danger only, riichi', 'Combined model, overall danger: riichi')],
          ax, (-50, 750), offsets={'our model vs. suji, kabe and visible copies': {'Jade': 0.23, 'Throne': -0.23}})
    ax.axvline(0, color=GREY, lw=0.8, ls=(0, (4, 3)), zorder=1)
    ax.set_xticks([0, 200, 400, 600])
    ax.set_xlabel('Points per player and game', labelpad=1.5)

    ax = axes(fig, x0, 1.64, width, 2.24)
    panel(fig, 0.04, 3.96, 'b', 'Remainder of the hand')
    sw = 'suji, kabe, copies \u2192 '
    group('b', [('human-like player | suji, kabe and visible copies to ten clues', 'Human-like player:\n' + sw + 'ten clues'),
                ('human-like player | suji, kabe and visible copies to our earlier network', 'Human-like player:\n' + sw + 'earlier network'),
                ('human-like player | suji, kabe and visible copies to our model', 'Human-like player:\n' + sw + 'our model'),
                ('decision-rule player | suji, kabe and visible copies to our earlier model', 'Decision-rule player:\n' + sw + 'combined model'),
                ('imitation of PXR | suji, kabe and visible copies to our earlier model', 'Imitation of PXR:\n' + sw + 'combined model'),
                ('imitation of PXR | suji, kabe and visible copies to the estimates of PXR', 'Imitation of PXR:\n' + sw + 'estimates of PXR'),
                ('PXR | suji, kabe and visible copies to its own estimates', 'PXR:\n' + sw + 'own estimates'),
                ('PXR | ten clues to its own estimates', 'PXR:\nten clues \u2192 own estimates')], ax, (-50, 1100))
    ax.axvline(0, color=GREY, lw=0.8, ls=(0, (4, 3)), zorder=1)
    ax.set_xticks([0, 200, 400, 600, 800, 1000])
    ax.set_xlabel('Points per player and game', labelpad=1.5)

    ax = axes(fig, x0, 0.44, width, 0.6)
    panel(fig, 0.04, 1.11, 'c', 'Whole game: four copies of PXR (Saint 1, Jade Room)')
    group('c', [('estimates shifted towards suji, kabe and visible copies', 'Shifted towards suji, kabe, copies'),
                ('control alteration towards noisy true waits', 'Control alteration'),
                ('difference', 'Difference')], ax, (-14, 1), fmt='{:.1f}')
    ax.axvline(0, color=GREY, lw=0.8, ls=(0, (4, 3)), zorder=1)
    ax.set_xticks([-12, -9, -6, -3, 0])
    ax.set_xlabel('Rank points per game', labelpad=1.5)
    handles = [Line2D([], [], marker=ROOM_MARK[k], color=ROOM[k], ls='none') for k in ('Jade', 'Throne', 'both rooms')]
    fig.legend(handles, ['Jade Room', 'Throne Room', 'mean of both rooms'], loc='upper right', bbox_to_anchor=(0.996, 1.004), ncol=3,
               handletextpad=0.2, columnspacing=1.4, handlelength=1.0)
    save(fig, out, 'fig11_value', check)


# ------------------------------------------------------------------------------------ beyond reading
def beyond(out, check):
    rows = read('fig14_beyond.csv')
    W, H = 7.0, 3.55
    fig = figure(W, H)
    a = [r for r in rows if r['panel'] == 'a']
    ax = axes(fig, 0.48, 0.8, 2.15, 2.35)
    panel(fig, 0.04, 3.28, 'a', 'Probability of a win by self-draw')
    ks = list(range(1, 17))
    exact = {int(r['category']): num(r['value']) for r in a if r['series'] == 'exact'}
    linear = {int(r['category']): num(r['value']) for r in a if r['series'] != 'exact'}
    ax.plot(ks, [exact[k] for k in ks], color=INK, marker='o', ms=3.4, ls='-', zorder=3)
    ax.plot(ks, [linear[k] for k in ks], color=PXR, marker='^', ms=3.4, ls=(0, (4, 2)), zorder=2)
    for k in (4, 8):
        ax.plot([k, k], [0, exact[k]], color=GREY, lw=0.7, ls=(0, (1, 1.3)), zorder=1)
        ax.text(k + 0.35, exact[k] - 1.5, f'{exact[k]:.1f}%', ha='left', va='top', fontsize=8)
    ax.set_xlim(0.5, 16.5)
    ax.set_ylim(0, 100)
    ax.set_xticks([1, 4, 8, 12, 16])
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel('Waiting tiles among 122 unseen')
    ax.set_ylabel('Probability (%)')
    ax.legend([Line2D([], [], color=INK, marker='o', ms=3.4), Line2D([], [], color=PXR, marker='^', ms=3.4, ls=(0, (4, 2)))],
              ['exact, 18 draws', 'tiles \u00d7 single-tile value'], loc='lower right')

    b = [r for r in rows if r['panel'] == 'b']
    tiers = ['1300 or less', '1301-2000', '2001-2600', '2601-3900', '3901-5200', '5201-7700', 'mangan', 'haneman', 'baiman or more']
    short = ['\u2264 1300', '1301\u20132000', '2001\u20132600', '2601\u20133900', '3901\u20135200', '5201\u20137700', 'mangan', 'haneman', 'baiman+']
    ax = axes(fig, 3.55, 0.8, 3.38, 2.35)
    panel(fig, 2.98, 3.28, 'b', 'Riichi and dama (non-dealer)')
    styles = {'two-sided': (OPEN_LATE, 'o', '-', -0.16), 'gukei wait': (OPEN_EARLY, 's', (0, (4, 2)), 0.0), 'honour wait': (RIICHI, '^', (0, (1, 1.3)), 0.16)}
    for name, (color, mark, ls, off) in styles.items():
        for split in ('test', 'train'):
            sel = {r['category']: r for r in b if r['series'] == name and r['split'] == split}
            vs = [num(sel[t]['value']) for t in tiers]
            if split == 'test':
                lo, hi = [num(sel[t]['ci99_low']) for t in tiers], [num(sel[t]['ci99_high']) for t in tiers]
                ax.errorbar([i + off for i in range(9)], vs, yerr=yerr(vs, lo, hi), color=color, marker=mark, ls=ls, ms=4.0,
                            elinewidth=0.6, capsize=1.3, capthick=0.6, zorder=3)
            else:
                ax.plot([i + off for i in range(9)], vs, marker=mark, mfc='white', mec=color, mew=0.7, alpha=0.7, ls='none', ms=3.0, zorder=4)
    ax.axhline(0, color=GREY, lw=0.8, zorder=1)
    ax.set_xlim(-0.55, 8.55)
    ax.set_ylim(-3800, 3300)
    ax.set_yticks([-3000, -2000, -1000, 0, 1000, 2000, 3000])
    ax.set_xticks(range(9))
    ax.set_xticklabels(short, rotation=40, ha='right', rotation_mode='anchor')
    ax.set_ylabel('Gain of riichi over dama (points)')
    ax.set_xlabel('Value of the hand in dama (points)')
    handles = [Line2D([], [], color=c, marker=m, ls=ls) for c, m, ls, _ in styles.values()]
    handles.append(Line2D([], [], marker='o', mfc='white', mec=GREY, ls='none', ms=3.2))
    ax.legend(handles, ['two-sided wait', 'gukei wait', 'wait on an honour', 'hollow: first half of the data'], loc='lower left', ncol=2, columnspacing=1.0)
    save(fig, out, 'fig14_beyond', check)


# ------------------------------------------------------------------------------ how a claim is judged
def procedure(out, check):
    W, H = 7.0, 7.05
    fig = figure(W, H)
    ax = axes(fig, 0, 0, W, H)
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis('off')
    TINT = {'claim': '#e9eef5', 'evidence': '#f4eee2', 'check': '#e8f0ea', 'verdict': '#f0eaf3', 'side': '#f2f2f2'}

    def box(cx, cy, w, h, text, tint, fontsize=8.5, weight='normal', edge=INK):
        ax.add_patch(Rectangle((cx - w / 2, cy - h / 2), w, h, facecolor=TINT[tint], edgecolor=edge, lw=0.8, zorder=2))
        ax.text(cx, cy, text, ha='center', va='center', fontsize=fontsize, fontweight=weight, zorder=3, linespacing=1.25)

    def arrow(p0, p1, ls='-', color=INK):
        ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle='-|>', mutation_scale=9, lw=0.9, color=color, ls=ls, shrinkA=0, shrinkB=0, zorder=1))

    def path(points, ls='-', color=INK):
        xs, ys = zip(*points[:-1])
        ax.plot(xs, ys, color=color, lw=0.9, ls=ls, zorder=1, solid_capstyle='butt')
        arrow(points[-2], points[-1], ls=ls, color=color)

    cx = 3.25
    box(cx, 6.75, 3.6, 0.36, 'Strategic claim (strong player, book or AI system)', 'claim')
    arrow((cx, 6.57), (cx, 6.34))
    # the formal claim with its six parts
    ax.add_patch(Rectangle((cx - 2.45, 5.32), 4.9, 1.02, facecolor=TINT['claim'], edgecolor=INK, lw=0.8, zorder=2))
    ax.text(cx, 6.19, 'Formalisation: six elements', ha='center', va='center', fontsize=8.5, fontweight='bold', zorder=3)
    parts = ['observer', 'moment', 'quantity', 'comparison', 'refutation', 'scope']
    for i, text in enumerate(parts):
        col, row = i % 3, i // 3
        x = cx - 1.6 + col * 1.6
        y = 5.87 - row * 0.32
        w = 1.57
        ax.add_patch(Rectangle((x - w / 2, y - 0.13), w, 0.26, facecolor='white', edgecolor=GREY, lw=0.6, zorder=3))
        ax.text(x, y, text, ha='center', va='center', fontsize=8, zorder=4)
    arrow((cx, 5.32), (cx, 5.13))
    # answerability
    ax.add_patch(Polygon([(cx, 5.13), (cx + 1.25, 4.83), (cx, 4.53), (cx - 1.25, 4.83)], closed=True, facecolor=TINT['claim'], edgecolor=INK, lw=0.8, zorder=2))
    ax.text(cx, 4.83, 'Answerable from the\nrules or the records', ha='center', va='center', fontsize=8.5, zorder=3)
    arrow((cx + 1.25, 4.83), (5.28, 4.83))
    ax.text(4.72, 4.9, 'no', ha='center', va='bottom', fontsize=8, fontstyle='italic')
    box(5.98, 4.83, 1.4, 0.42, 'Reported as\nunknown', 'side')
    arrow((cx, 4.53), (cx, 4.28))
    ax.text(cx + 0.09, 4.40, 'yes', ha='left', va='center', fontsize=8, fontstyle='italic')
    # the question chooses the evidence
    ax.text(cx - 0.1, 4.40, 'Evidence by type of question', ha='right', va='center', fontsize=8.5, fontweight='bold')
    for i, (head, body) in enumerate((('Consequence\nof the rules', 'proof or complete\nenumeration'),
                                      ('Human\nbehaviour', 'frequencies in\nrecorded games'),
                                      ('Comparison\nof decisions', 'matched replays: same\nhand, same wall'))):
        x = cx - 1.72 + i * 1.72
        ax.add_patch(Rectangle((x - 0.78, 3.38), 1.56, 0.9, facecolor=TINT['evidence'], edgecolor=INK, lw=0.8, zorder=2))
        ax.text(x, 4.05, head, ha='center', va='center', fontsize=8.5, fontweight='bold', zorder=3, linespacing=1.2)
        ax.text(x, 3.62, body, ha='center', va='center', fontsize=8.5, zorder=3, linespacing=1.2)
        arrow((x, 3.38), (cx if i == 1 else cx + (i - 1) * 0.9, 3.18))
    # checks
    steps = [(3.02, 'Exploration and definitions on one part of the games'),
             (2.56, 'Test rules fixed in writing'),
             (2.10, 'Single test on the other part of the games'),
             (1.64, 'Independent recount by a second program'),
             (1.18, 'Review by an AI system not involved in the analysis')]
    for i, (y, text) in enumerate(steps):
        box(cx, y, 3.6, 0.3, text, 'check')
        if i:
            arrow((cx, steps[i - 1][0] - 0.15), (cx, y + 0.15))
    ax.text(cx - 1.9, 2.33, '(frequencies and replays;\nproofs require no games)', ha='right', va='center', fontsize=8, fontstyle='italic')
    # verdicts
    arrow((cx, 1.03), (cx, 0.82))
    ax.plot([0.93, 5.57], [0.82, 0.82], color=INK, lw=0.9, zorder=1)
    verdicts = [(0.93, 'confirmed'), (2.34, 'confirmed under\nstated conditions'), (4.16, 'refuted'), (5.57, 'undetermined')]
    for x, text in verdicts:
        arrow((x, 0.82), (x, 0.62))
        box(x, 0.38, 1.28, 0.46, text, 'verdict', weight='bold')
    # withdrawn: a claim reported as holding is found wrong later
    box(6.15, 1.64, 1.3, 0.72, 'Withdrawal,\npublished with\nthe reason', 'side')
    ax.plot([0.93, 0.93, 6.55], [0.15, 0.05, 0.05], color=INK, lw=0.9, ls=(0, (4, 2)), zorder=1)
    ax.plot([2.34, 2.34], [0.15, 0.05], color=INK, lw=0.9, ls=(0, (4, 2)), zorder=1)
    arrow((6.55, 0.05), (6.55, 1.28), ls=(0, (4, 2)))
    ax.text(6.47, 0.78, 'error found\nlater', ha='right', va='center', fontsize=8, fontstyle='italic')
    save(fig, out, 'fig01_procedure', check)


# ------------------------------------------------------------------------------ remaining suji
def remaining_suji(out, check):
    rows = read('fig04_remaining_suji.csv'); get = lambda s: [(float(r['x']), num(r['value'])) for r in rows if r['panel'] == 'a' and r['series'] == s]
    fig = figure(7.0, 2.95); ax = axes(fig, 0.5, 0.47, 3.3, 2.1); panel(fig, 0.04, 2.73, 'a', 'Tiles without suji against a riichi')
    xs = [k / 10 for k in range(35, 186)]
    for c, s, col, mark, ls in ((150, '4 and 6 without suji', RIICHI, 'o', '-'), (80, '1 and 9 without suji', OPEN_EARLY, 's', (0, (5, 2)))):
        ax.plot(xs, [c / x for x in xs], color=col, ls=ls, lw=1.0, alpha=.75, zorder=2); p = get(s); ax.plot([a for a, _ in p], [b for _, b in p], color=col, marker=mark, ls='none', ms=4.6, zorder=4); q = get(s + ', book'); ax.plot([a for a, _ in q], [b for _, b in q], color=INK, marker='x', ls='none', ms=5.2, mew=1.2, zorder=5)
    ax.text(8.6, 21.5, '150% divided by the number', color=RIICHI, fontsize=8, ha='right'); ax.text(7.6, 4.6, '80% divided by the number', color=OPEN_EARLY, fontsize=8, ha='center')
    ax.set_xlim(18.8, 3.2); ax.set_ylim(0, 40); ax.set_xticks([18, 16, 14, 12, 10, 8, 6, 4]); ax.set_yticks([0, 10, 20, 30, 40]); ax.set_xlabel('Number of remaining suji'); ax.set_ylabel('Deal-in rate (%)')
    ax.legend([Line2D([], [], color=RIICHI, marker='o', ls='none', ms=4.6), Line2D([], [], color=OPEN_EARLY, marker='s', ls='none', ms=4.6), Line2D([], [], color=INK, marker='x', ls='none', ms=5.2, mew=1.2)], ['4 and 6 without suji', '1 and 9 without suji', 'Tenhou, 2009\u20132015'], loc='upper left', handlelength=1.2)
    ax = axes(fig, 4.5, 0.47, 2.42, 2.1); panel(fig, 4.02, 2.73, 'b', 'Share in all remaining suji'); labs = [r['x'] for r in rows if r['panel'] == 'b' and r['series'] == 'riichi']
    for s, col, mark, ls, dy in (('riichi', RIICHI, 'o', '-', 6), ('open hand, tenpai', OPEN_LATE, '^', (0, (4, 2)), -10)):
        v = [num(r['value']) for r in rows if r['panel'] == 'b' and r['series'] == s]; ax.plot(range(len(v)), v, color=col, marker=mark, ls=ls)
        for i in (0, len(v) - 1): ax.annotate(f'{v[i]:.1f}', (i, v[i]), xytext=(0, dy), textcoords='offset points', ha='center', fontsize=8, color=col)
    ax.set_xticks(range(len(labs))); ax.set_xticklabels([{'below 10': '< 10', '60 or more': '≥ 60'}.get(x, x) for x in labs]); ax.set_xlim(-.45, len(labs) - .5); ax.set_ylim(0, 40); ax.set_yticks([0, 10, 20, 30, 40]); ax.set_xlabel('Share of the tile (%)'); ax.set_ylabel('Deal-in rate (%)')
    ax.legend([Line2D([], [], color=RIICHI, marker='o'), Line2D([], [], color=OPEN_LATE, marker='^', ls=(0, (4, 2)))], ['riichi', 'open hand, tenpai'], loc='upper left'); save(fig, out, 'fig04_remaining_suji', check)


# ------------------------------------------------------------------------------ four sets of matched replays
def replays(out, check):
    rows = read('fig12_replays.csv')
    fig = figure(7.0, 5.55)

    def curves(ax, key, order, styles):
        cats = list(dict.fromkeys(r['category'] for r in rows if r['panel'] == key))
        for k, (series, (color, mark, ls, *face)) in enumerate(zip(order, styles)):
            sel = {r['category']: r for r in rows if r['panel'] == key and r['series'] == series}
            xs = [i + (k - (len(order) - 1) / 2) * 0.13 for i, c in enumerate(cats) if c in sel]
            v, lo, hi = ([num(sel[c][f]) for c in cats if c in sel] for f in ('value', 'ci99_low', 'ci99_high'))
            ax.errorbar(xs, v, yerr=yerr(v, lo, hi), color=color, marker=mark, ls=ls, ms=4.2, mfc=face[0] if face else color, elinewidth=0.7, capsize=1.6, capthick=0.6, zorder=3)
        ax.axhline(0, color=GREY, lw=0.8, zorder=1)
        ax.set_xticks(range(len(cats)))
        ax.set_xticklabels(cats)
        ax.set_xlim(-0.45, len(cats) - 0.55)
        return [Line2D([], [], color=c, marker=m, ls=ls, mfc=face[0] if face else c) for c, m, ls, *face in styles]

    plum = [(GREY, 'o', (0, (1, 1.3))), ('#a184b8', 's', (0, (4, 2))), (RIICHI, '^', '-')]
    both = [(RIICHI, 'o', '-'), (RIICHI, 'o', (0, (4, 2)), 'white'), (OPEN_LATE, 's', '-'), (OPEN_LATE, 's', (0, (4, 2)), 'white')]
    ax = axes(fig, 0.62, 3.25, 2.75, 1.85)
    panel(fig, 0.04, 5.3, 'a', 'One step from tenpai against a riichi')
    h = curves(ax, 'a', ['no dora', '1 dora', '2 or more dora'], plum)
    ax.set_xlabel('Danger of the tile (%)')
    ax.set_ylabel('Gain of pushing (points)')
    ax.legend(h, ['no dora', '1 dora', '2 or more dora'], loc='upper right')
    ax = axes(fig, 4.17, 3.25, 2.75, 1.85)
    panel(fig, 3.6, 5.3, 'b', 'One and two steps from tenpai')
    four = ['riichi, one step', 'riichi, two steps', 'open hand, one step', 'open hand, two steps']
    h = curves(ax, 'b', four, both)
    ax.set_xlabel('Danger of the tile (%)')
    ax.set_ylabel('Gain of pushing (points)')
    ax.legend(h, four, loc='upper right')
    ax.set_ylim(-1150, 1650)

    def dots(ax, key, colors, text_x):
        sel = [r for r in rows if r['panel'] == key]
        cats = list(dict.fromkeys(r['category'] for r in sel))
        series = list(dict.fromkeys(r['series'] for r in sel))
        for k, name in enumerate(series):
            for r in sel:
                if r['series'] == name:
                    y = len(cats) - 1 - cats.index(r['category']) - (k - (len(series) - 1) / 2) * 0.3
                    v, lo, hi = num(r['value']), num(r['ci99_low']), num(r['ci99_high'])
                    ax.errorbar([v], [y], xerr=[[v - lo], [hi - v]], color=colors[name][0], marker=colors[name][1], ms=4.4, elinewidth=0.8, capsize=1.8, capthick=0.7, ls='none', zorder=3)
        ax.axvline(0, color=GREY, lw=0.8, ls=(0, (4, 2)), zorder=1)
        ax.set_yticks(range(len(cats)))
        ax.set_yticklabels(cats[::-1])
        ax.tick_params(axis='y', length=0)
        ax.set_ylim(-0.6, len(cats) - 0.4)
        return series

    rooms = {'Jade Room': (JADE, 'o'), 'Throne Room': (THRONE, 's')}
    ax = axes(fig, 1.32, 0.47, 2.05, 1.95)
    panel(fig, 0.04, 2.62, 'c', 'Cost of a tile that is claimed')
    dots(ax, 'c', rooms, None)
    ax.set_xlabel('Gain of the discarder (points)')
    ax = axes(fig, 4.95, 0.47, 1.97, 1.95)
    panel(fig, 3.6, 2.62, 'd', 'Choice between two waits')
    dots(ax, 'd', rooms, None)
    ax.set_xlabel('Gain of the wait chosen (points)')
    fig.legend([Line2D([], [], color=JADE, marker='o', ls='none'), Line2D([], [], color=THRONE, marker='s', ls='none')], ['Jade Room', 'Throne Room'], loc='upper right',
               bbox_to_anchor=(1.0, 2.86 / 5.55), ncol=2, handlelength=1.0, columnspacing=1.2)
    save(fig, out, 'fig12_replays', check)


# ------------------------------------------------------------------------------ what players chose, and simple procedures
def choices(out, check):
    rows = read('fig13_choices.csv')
    fig = figure(7.0, 2.85)
    ax = axes(fig, 0.55, 0.60, 2.95, 1.54)
    panel(fig, 0.04, 2.67, 'a', 'Choices of players in the positions of the replays')
    look = (('same tile', RIICHI, None, 'push, the tile of the replays'), ('another tile', '#cdbfdb', '////', 'push, another tile'), ('not kept', '#eceae6', None, 'no push'))
    cats = list(dict.fromkeys(r['category'] for r in rows if r['panel'] == 'a'))
    xs = [i + (0.7 if c.startswith('two') else 0.0) for i, c in enumerate(cats)]
    base = [0.0] * len(cats)
    for name, color, hatch, _ in look:
        v = [num(next(r for r in rows if r['panel'] == 'a' and r['series'] == name and r['category'] == c)['value']) for c in cats]
        ax.bar(xs, v, width=0.74, bottom=base, color=color, hatch=hatch, edgecolor=RIICHI, linewidth=0.5, zorder=2)
        base = [a + b for a, b in zip(base, v)]
    ax.set_xticks(xs)
    ax.set_xticklabels([c.split('|')[1] for c in cats], fontsize=7.5)
    ax.tick_params(axis='x', length=0)
    ax.set_xlim(-0.55, xs[-1] + 0.55)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel('Share of positions (%)')
    ax.text((xs[0] + xs[4]) / 2, -13.5, 'one step from tenpai', ha='center', va='top', fontsize=8, clip_on=False)
    ax.text((xs[5] + xs[9]) / 2, -13.5, 'two steps from tenpai', ha='center', va='top', fontsize=8, clip_on=False)
    fig.text((0.55 + 1.475) / 7.0, 0.06 / 2.85, 'Danger of the tile pushed in the replays (%)', ha='center', va='bottom', fontsize=8.5)
    fig.legend([Patch(facecolor=c, hatch=h, edgecolor=RIICHI, linewidth=0.5) for _, c, h, _ in look], [n for *_, n in look], loc='upper left', bbox_to_anchor=(0.075, 0.908), ncol=1, fontsize=7, labelspacing=0.22, handlelength=1.5, handleheight=0.75, borderaxespad=0, frameon=False)
    ax = axes(fig, 5.12, 0.60, 1.80, 1.54)
    panel(fig, 3.72, 2.67, 'b', 'Procedures for the decision')
    cats = list(dict.fromkeys(r['category'] for r in rows if r['panel'] == 'b'))
    for k, (name, color, mark) in enumerate((('Jade Room', JADE, 'o'), ('Throne Room', THRONE, 's'))):
        for r in rows:
            if r['panel'] == 'b' and r['series'] == name:
                y = len(cats) - 1 - cats.index(r['category']) - (k - 0.5) * 0.3
                v, lo, hi = num(r['value']), num(r['ci99_low']), num(r['ci99_high'])
                ax.errorbar([v], [y], xerr=[[v - lo], [hi - v]], color=color, marker=mark, ms=4.4, elinewidth=0.8, capsize=1.8, capthick=0.7, ls='none', zorder=3)
    ax.axvline(0, color=GREY, lw=0.8, ls=(0, (4, 2)), zorder=1)
    ax.set_yticks(range(len(cats)))
    ax.set_yticklabels(cats[::-1])
    ax.tick_params(axis='y', length=0)
    ax.set_ylim(-0.6, len(cats) - 0.4)
    ax.set_xlim(-110, 222)
    ax.set_xticks([-100, 0, 100, 200])
    ax.set_xlabel('Gain over always stepping back (points)')
    fig.legend([Line2D([], [], color=JADE, marker='o', ls='none'), Line2D([], [], color=THRONE, marker='s', ls='none')], ['Jade Room', 'Throne Room'], loc='upper right',
               bbox_to_anchor=(0.995, 0.885), ncol=2, handlelength=1.0, columnspacing=1.0)
    save(fig, out, 'fig13_choices', check)


# ------------------------------------------------------------------------------ how much can be read in each dimension
def readability(out, check):
    rows = read('fig09_readability.csv')
    names = list(dict.fromkeys(r['row'] for r in rows))
    H = 0.85 + 0.33 * len(names)
    fig = figure(7.0, H)
    ax = axes(fig, 2.02, 0.47, 4.88, H - 0.85)
    for name, color, mark, face, dy in (('table', INK, 'D', 'white', 0.14), ('our model', OURS, 'o', OURS, -0.14)):
        for r in rows:
            if r['series'] == name:
                y = len(names) - 1 - names.index(r['row']) + dy
                v, lo, hi = num(r['value']), num(r['ci99_low']), num(r['ci99_high'])
                ax.barh([y], [v], height=0.25, color=face if face != 'white' else PALE, edgecolor=color, linewidth=0.6, zorder=2)
                ax.errorbar([v], [y], xerr=[[v - lo], [hi - v]], fmt='none', ecolor=INK, elinewidth=0.7, capsize=1.5, capthick=0.6, zorder=3)
                ax.text(hi + 0.7, y, f'{v:.1f}'.replace('-', '−'), ha='left', va='center', fontsize=8)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names[::-1])
    ax.tick_params(axis='y', length=0)
    ax.set_ylim(-0.55, len(names) - 0.45)
    ax.set_xlim(-3, 1.12 * max(num(r['ci99_high']) for r in rows))
    ax.axvline(0, color=INK, lw=0.7, zorder=4)
    ax.set_xlabel('Share of the uncertainty removed (%)')
    fig.legend([Patch(facecolor=PALE, edgecolor=INK), Patch(facecolor=OURS, edgecolor=OURS)], ['frequency table', 'our model'], loc='upper right', bbox_to_anchor=(0.99, 0.995), ncol=2, columnspacing=1.4)
    save(fig, out, 'fig09_readability', check)


# ------------------------------------------------------------------------------ replication of the reading rules
def replication(out, check):
    rows = read('fig02_replication.csv')
    S = 2.62
    fig = figure(7.0, 6.72)
    three = [('danger', RIICHI), ('remaining suji', OPEN_EARLY), ('wall and tenpai', OPEN_LATE)]

    def scatter(x0, y0, letter, title, fx, fy, groups, unit, lin, ticks, xlabel, ylabel, lim=None):
        ax = axes(fig, x0, y0, S, S)
        panel(fig, x0 - 0.58, y0 + S + 0.13, letter, title)
        lim = lim or ticks[-1] * 1.25
        out_of_range = sum(1 for r in rows if r['group'] in dict(groups) and r[fx] and r[fy] and max(abs(num(r[fx])), abs(num(r[fy]))) > lim)
        assert not out_of_range, (letter, out_of_range)          # every cell must lie inside the panel
        ax.plot([-lim, lim], [-lim, lim], color=GREY, lw=0.8, zorder=1)
        ax.axhline(0, color=PALE, lw=0.6, zorder=0)
        ax.axvline(0, color=PALE, lw=0.6, zorder=0)
        for g, color in groups:
            pts = [(num(r[fx]), num(r[fy])) for r in rows if r['group'] == g and r[fx] and r[fy]]
            ax.plot([a for a, _ in pts], [b for _, b in pts], ls='none', marker='o', ms=1.7, mew=0, color=color, alpha=0.35, zorder=2)
        ax.set_xscale('symlog', linthresh=lin, linscale=0.7)
        ax.set_yscale('symlog', linthresh=lin, linscale=0.7)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        labels = [('\u2212' if t < 0 else '') + f'{abs(t):g}' for t in ticks]
        ax.set_xticks(ticks, labels)
        ax.set_yticks(ticks, labels)
        ax.minorticks_off()
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        return ax

    pp, pt = [-50, -10, -1, 0, 1, 10, 50], [-10000, -1000, -100, 0, 100, 1000, 10000]
    a = scatter(0.68, 3.74, 'a', 'Two halves of the data, probabilities', 'first_half', 'second_half', three, '', 1, pp, 'First half (percentage points)', 'Second half (percentage points)', lim=100)
    scatter(4.25, 3.74, 'b', 'Two halves of the data, hand value', 'first_half', 'second_half', [('hand value', JADE)], '', 100, pt, 'First half (points)', 'Second half (points)')
    scatter(0.68, 0.45, 'c', 'Two rooms, probabilities', 'jade', 'throne', three, '', 1, pp, 'Jade Room (percentage points)', 'Throne Room (percentage points)', lim=100)
    scatter(4.25, 0.45, 'd', 'Two platforms, probabilities', 'second_half', 'tenhou', three, '', 1, pp, 'Mahjong Soul (percentage points)', 'Tenhou (percentage points)', lim=100)
    a.legend([Line2D([], [], color=c, marker='o', ls='none', ms=3.6) for _, c in three], ['danger of tiles', 'remaining suji, passed tiles', 'wall content, tenpai status'], loc='upper left', handlelength=1.0)
    save(fig, out, 'fig02_replication', check)


# ------------------------------------------------------------------------------ complete waits after a riichi
def waits(out, check):
    rows = read('fig08_waits.csv')
    ys, y, last = [], 0.0, rows[0]['group']
    for r in rows:
        y += 0.45 if r['group'] != last else 0.0
        last = r['group']
        ys.append(y)
        y += 1.0
    H = 0.86 + 0.235 * y
    fig = figure(7.0, H)
    ax = axes(fig, 2.42, 0.45, 4.45, H - 0.86)
    draw_c, others_c = RIICHI, '#cdbfdb'
    for r, y0 in zip(rows, ys):
        a, b = num(r['drawn']), num(r['by_others'])
        ax.barh([y0], [a], height=0.62, color=draw_c, edgecolor=draw_c, linewidth=0.5, zorder=2)
        ax.barh([y0], [b], left=[a], height=0.62, color=others_c, edgecolor=draw_c, linewidth=0.5, zorder=2)
        t, lo, hi = num(r['total']), num(r['total_low']), num(r['total_high'])
        ax.errorbar([t], [y0], xerr=[[t - lo], [hi - t]], fmt='none', ecolor=INK, elinewidth=0.7, capsize=1.6, capthick=0.6, zorder=3)
        w = num(r['win'])
        ax.plot([w], [y0], ls='none', marker='D', ms=4.2, color='white', mec=INK, mew=0.9, zorder=4)
        ax.text(79.2, y0, f'{t:.1f}', ha='right', va='center', fontsize=7.5)
        ax.text(84.6, y0, f'{w:.1f}', ha='right', va='center', fontsize=7.5)
    ax.text(79.2, -0.95, 'within 5', ha='right', va='center', fontsize=7)
    ax.text(84.6, -0.95, 'win', ha='right', va='center', fontsize=7)
    ax.set_yticks(ys)
    ax.set_yticklabels([r['row'] for r in rows])
    ax.tick_params(axis='y', length=0)
    ax.set_ylim(ys[-1] + 0.6, -1.45)
    ax.set_xlim(0, 86)
    ax.set_xticks(range(0, 81, 10))
    ax.set_xlabel('Probability (%)')
    fig.legend([Patch(facecolor=draw_c, edgecolor=draw_c), Patch(facecolor=others_c, edgecolor=draw_c), Line2D([], [], color='white', marker='D', mec=INK, mew=0.9, ms=4.2, ls='none')],
               ['drawn within five turns', 'discarded by others within five turns', 'final win rate'], loc='upper right', bbox_to_anchor=(0.99, 0.998), ncol=3, columnspacing=1.4)
    save(fig, out, 'fig08_waits', check)


FIGURES = {
    'procedure': procedure,
    'replication': replication,
    'eight_dimensions': eight_dimensions,
    'remaining_suji': remaining_suji,
    'clue_effects': clue_effects,
    'ladder': ladder,
    'seven_dimensions': seven_dimensions,
    'waits': waits,
    'readability': readability,
    'limits': limits,
    'value': value,
    'replays': replays,
    'choices': choices,
    'beyond': beyond,
}


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--out', type=Path, default=HERE.parent / 'figures')
    p.add_argument('--only', nargs='*', default=None, help='figure names such as ladder or waits')
    p.add_argument('--check', action='store_true', help='report overlapping, clipped or small text')
    a = p.parse_args()
    for name, draw in FIGURES.items():
        if not a.only or name in a.only:
            draw(a.out, a.check)


if __name__ == '__main__':
    main()
