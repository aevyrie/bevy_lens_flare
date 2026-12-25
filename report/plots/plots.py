"""Draws the GPU cost charts of the Bevy pull request from perf.json. Needs Pillow and macOS's fonts.

perf.json holds, for each screen size and setting, the median GPU time in ms of every 120 samples of
every run. The GPU changes its clock between and within runs, which only ever adds time, so each
setting is compared by its fastest readings: the median of its lowest five.
"""
import json
from pathlib import Path
from statistics import median

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).parent
X = 2
INK, GRAY, GRID, AXIS = '#191919', '#666666', '#e6e6e6', '#8a8a8a'
OLD, NEW = '#338ced', '#0aac23'
SIZES = ['1280x720', '1920x1080', '2560x1440', '3840x2160']

data = json.load(open(HERE / 'perf.json'))
mid = {s: {c: median(sorted(x for r in v for x in r)[:5]) for c, v in d.items()} for s, d in data.items()}
cost = {s: {c: v - d['off'] for c, v in d.items()} for s, d in mid.items()}


class Plot:
    def __init__(self, width, height, title, note, legend):
        self.image = Image.new('RGB', (width * X, height * X), 'white')
        self.draw = ImageDraw.Draw(self.image)
        self.text(40, 24, title, 24, bold=True)
        self.text(40, 58, note, 14, GRAY)
        x = 40
        for color, hollow, label in legend:
            self.dot(x + 6, 101, color, 6, hollow=hollow)
            self.text(x + 18, 101, label, 15, bold=True, anchor='lm')
            x += 60 + self.width(label, 15)

    def font(self, size, bold):
        return ImageFont.truetype('/System/Library/Fonts/HelveticaNeue.ttc', size * X, index=int(bold))

    def width(self, text, size):
        return self.draw.textlength(text, font=self.font(size, True)) / X

    def text(self, x, y, text, size, color=INK, bold=False, anchor='la'):
        self.draw.text((x * X, y * X), text, font=self.font(size, bold), fill=color, anchor=anchor)

    def line(self, points, color, width=1):
        self.draw.line([(x * X, y * X) for x, y in points], fill=color, width=width * X, joint='curve')

    def dot(self, x, y, color, r=5, ring=0, hollow=False):
        circles = [(r + ring, 'white'), (r, color)] + ([(r - 2, 'white')] if hollow else [])
        for radius, fill in circles:
            self.draw.ellipse([(x - radius) * X, (y - radius) * X, (x + radius) * X, (y + radius) * X], fill=fill)


NOTE = 'GPU time per frame added by the effect, in ms. Lower is better.'
FOOT = 'Apple M5, no TAA. Fastest readings of 5 runs (median of the lowest five), less the time without either effect.'


def by_size():
    plot = Plot(1100, 690, 'GPU time by screen size', NOTE,
                [(OLD, False, 'Bloom'), (NEW, False, 'LensFlare'), (NEW, True, 'LensFlare with ghosts')])
    x0, y0, x1, y1 = 90, 140, 960, 590
    top = max(cost[s][c] for s in SIZES for c in ('bloom', '1024', '1024g'))
    step = 0.25 if top <= 1.5 else 0.5
    limit = step * (int(top / step) + 1)
    pixels = lambda s: int(s.split('x')[0]) * int(s.split('x')[1]) / 1e6
    px = lambda s: x0 + (x1 - x0) * pixels(s) / pixels(SIZES[-1])
    py = lambda v: y1 - (y1 - y0) * v / limit
    for i in range(int(limit / step) + 1):
        plot.line([(x0, py(i * step)), (x1, py(i * step))], GRID if i else AXIS)
        plot.text(x0 - 8, py(i * step), f'{i * step:g}', 14, GRAY, anchor='rm')
    for s in SIZES:
        plot.text(px(s), y1 + 8, {'1280x720': '720p', '1920x1080': '1080p', '2560x1440': '1440p', '3840x2160': '4K'}[s], 14, GRAY, anchor='ma')
    for color, c, hollow in ((OLD, 'bloom', False), (NEW, '1024', False), (NEW, '1024g', True)):
        points = [(px(s), py(cost[s][c])) for s in SIZES]
        plot.line(points, color, 2)
        for x, y in points:
            plot.dot(x, y, color, 6, ring=2, hollow=hollow)
    # Labels at the right end, moved apart where they would overlap.
    last = -100
    for c in sorted(('bloom', '1024', '1024g'), key=lambda c: -cost[SIZES[-1]][c]):
        last = max(py(cost[SIZES[-1]][c]), last + 17)
        plot.text(x1 + 14, last, f'{cost[SIZES[-1]][c]:.2f}  ' + {'bloom': 'Bloom', '1024': 'LensFlare', '1024g': 'with ghosts'}[c], 13, anchor='lm')
    plot.text((x0 + x1) / 2, 624, 'Screen size, spaced by number of pixels', 14, GRAY, anchor='mm')
    plot.text(40, 650, FOOT + ' Default grid, 1024.', 13, GRAY)
    plot.image.save(HERE / 'cost_by_size.png', optimize=True)


def by_grid():
    d = cost['1920x1080']
    rows = [('Bloom', 'bloom', None, OLD), ('LensFlare, 512 grid', '512', '512g', NEW),
            ('LensFlare, 1024 grid (default)', '1024', '1024g', NEW), ('LensFlare, 2048 grid', '2048', '2048g', NEW)]
    top, step = 178, 56
    bottom = top + step * len(rows)
    plot = Plot(1100, bottom + 96, 'GPU time by grid size, at 1080p', NOTE,
                [(OLD, False, 'Bloom'), (NEW, False, 'LensFlare'), (NEW, True, 'LensFlare with ghosts')])
    limit = 0.5 * (int(max(d.values()) / 0.5) + 1)
    px = lambda v: 310 + 710 * v / limit
    for i in range(int(limit / 0.5) + 1):
        plot.line([(px(i * 0.5), top - 14), (px(i * 0.5), bottom + 4)], GRID if i else AXIS)
        plot.text(px(i * 0.5), bottom + 18, f'{i * 0.5:g}', 13, GRAY, anchor='mm')
    for i, (name, a, b, color) in enumerate(rows):
        y = top + step * (i + 0.5) - 6
        plot.text(40, y, name, 15, anchor='lm', bold='default' in name)
        if b:
            lo, hi = sorted((d[a], d[b]))
            plot.line([(px(lo), y), (px(hi), y)], '#cfcfcf', 3)
            plot.dot(px(d[b]), y, color, 7, hollow=True)
            plot.text(px(hi) + 13, y, f'{hi:.2f}', 14, anchor='lm')
        plot.dot(px(d[a]), y, color, 7)
        plot.text(px(d[a]) - 13 if b else px(d[a]) + 13, y, f'{d[a]:.2f}', 14, anchor='rm' if b else 'lm')
    plot.text(40, bottom + 50, FOOT, 13, GRAY)
    plot.image.save(HERE / 'cost_by_grid.png', optimize=True)


by_size()
by_grid()
print(json.dumps(cost, indent=1))
