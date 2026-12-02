"""Original editable vector illustrations for the Figure 1C organ column."""
import re

from matplotlib.path import Path
from matplotlib.patches import Circle, Ellipse, PathPatch, FancyBboxPatch
from matplotlib.transforms import Affine2D


def _path(d):
    tokens = re.findall(r'[MLCQZ]|[-+]?(?:\d*\.\d+|\d+)', d)
    vertices, codes = [], []
    i, first = 0, None
    while i < len(tokens):
        cmd = tokens[i]
        i += 1
        if cmd == 'Z':
            vertices.append(first)
            codes.append(Path.CLOSEPOLY)
            continue
        n, code = {'M': (1, Path.MOVETO), 'L': (1, Path.LINETO), 'C': (3, Path.CURVE4), 'Q': (2, Path.CURVE3)}[cmd]
        for _ in range(n):
            point = (float(tokens[i]), float(tokens[i + 1]))
            i += 2
            if first is None or cmd == 'M': first = point
            vertices.append(point)
            codes.append(code)
    return Path(vertices, codes)


def draw_icon(ax, name, x, y, size=27, gid='organ'):
    """Draw a medical schematic in a 100-unit square; all marks remain vectors."""
    transform = Affine2D().scale(size / 100).translate(x - size / 2, y - size / 2) + ax.transData
    index = 0

    def add(p):
        nonlocal index
        p.set_transform(transform)
        p.set_gid(f'{gid}-{index}')
        p.set_zorder(4)
        p.set_clip_on(False)
        ax.add_patch(p)
        index += 1

    def shape(d, fill, stroke='none', width=0.55):
        add(PathPatch(_path(d), facecolor=fill, edgecolor=stroke, lw=width, joinstyle='round', capstyle='round'))

    def line(d, stroke, width=0.65): shape(d, 'none', stroke, width)

    def oval(cx, cy, w, h, fill, stroke='none', angle=0, width=0.5):
        add(Ellipse((cx, cy), w, h, angle=angle, facecolor=fill, edgecolor=stroke, lw=width))

    if name == 'Liver':
        shape('M 9 36 C 22 19 57 18 88 32 C 98 36 92 48 81 53 C 69 59 61 59 53 64 C 41 68 40 84 29 83 C 13 81 5 58 9 36 Z', '#bc635c', '#934843')
        shape('M 12 38 C 30 25 48 24 59 28 C 49 39 51 55 42 64 C 35 71 26 73 20 69 C 12 61 10 48 12 38 Z', '#d88b7c')
        shape('M 61 29 C 75 28 87 33 90 37 C 92 44 79 51 65 55 C 62 44 62 37 61 29 Z', '#df9c88')
        line('M 57 28 C 52 39 57 47 51 60', '#9c524e', 0.6)
        line('M 55 44 C 45 45 36 50 27 60 M 45 48 L 36 39 M 39 52 L 25 50', '#8b4e58', 0.65)
        line('M 57 45 C 68 39 76 40 84 38', '#835663', 0.55)
        oval(54, 64, 10, 18, '#75998a', '#54786a', -25)
        line('M 56 56 L 59 46', '#54786a', 0.55)
        line('M 17 36 C 27 29 39 27 49 28', '#efc1aa', 0.65)
    elif name == 'Brain':
        shape('M 48 78 C 50 86 57 92 64 91 L 65 81 C 61 77 60 74 60 70 Z', '#dbc2a0', '#aa9275')
        shape('M 13 60 C 3 52 7 39 15 35 C 13 25 24 18 33 20 C 37 10 50 10 57 16 C 68 11 80 17 81 26 C 91 28 96 41 88 49 C 94 58 88 69 78 71 C 74 83 61 85 53 77 C 43 83 31 79 29 73 C 18 77 9 70 13 60 Z', '#dfa395', '#a96f6b')
        shape('M 16 38 C 20 26 38 17 53 21 C 70 18 83 28 84 39 C 78 43 72 39 65 42 C 48 39 40 47 30 46 C 24 42 21 42 16 45 Z', '#f0c2ad')
        for d in ['M 20 30 C 29 27 30 35 25 40 C 18 44 18 52 24 55', 'M 36 24 C 43 30 39 36 36 40 C 32 47 40 52 45 47', 'M 51 20 C 45 29 53 35 58 32 C 63 29 70 33 68 39', 'M 77 29 C 72 40 81 44 83 50 C 86 55 79 61 74 58', 'M 15 60 C 25 60 30 54 34 59 C 39 64 30 70 35 74', 'M 46 74 C 42 67 46 60 53 62 C 61 64 61 56 57 52', 'M 64 75 C 60 67 72 67 75 71', 'M 47 39 C 47 44 52 48 49 53']:
            line(d, '#b77c75', 0.65)
        shape('M 66 67 C 76 61 86 65 83 74 C 81 83 70 85 64 79 Z', '#cf9b8a', '#a96f6b')
        for y0 in [70, 74, 78]: line(f'M 68 {y0} Q 75 {y0-3} 80 {y0}', '#ab776e', 0.45)
    elif name == 'Pancreas':
        shape('M 19 34 C 2 36 3 76 22 81 C 34 83 40 70 34 62 C 31 72 21 76 17 66 C 12 53 15 43 24 43 Z', '#dba092', '#ad756d')
        shape('M 22 48 C 30 36 41 46 48 39 C 55 33 61 41 68 32 C 75 26 84 29 93 24 C 97 39 83 46 71 51 C 64 61 51 57 44 64 C 34 72 26 64 21 58 Z', '#e1b66d', '#b58c51')
        for cx, cy, w in [(29,49,13),(39,49,13),(48,46,14),(58,44,13),(68,38,12),(78,35,12),(86,31,10),(31,59,11),(44,57,13),(57,52,12),(70,46,10)]:
            oval(cx, cy, w, 12, '#edcd8d', '#cea463', width=0.32)
        line('M 21 62 C 38 53 49 53 62 45 C 74 39 83 37 91 30', '#71978a', 0.75)
        for d in ['M 35 55 L 31 47','M 47 52 L 45 43','M 58 48 L 58 39','M 70 42 L 72 35']: line(d, '#71978a', 0.45)
    elif name == 'Colon':
        shape('M 24 77 L 20 37 C 17 19 36 14 49 21 C 59 16 80 20 80 35 L 77 61 C 77 73 60 67 58 80 L 58 92 L 47 92 L 47 78 C 48 63 65 60 66 55 L 69 36 C 68 31 57 34 49 34 C 41 35 34 29 32 38 L 35 75 Z', '#d89388', '#a86762')
        line('M 26 74 L 26 39 C 23 25 40 24 49 28 C 61 23 75 28 74 37 L 71 56 C 69 66 52 65 53 80 L 53 89', '#efbfb0', 2.0)
        for d in ['M 20 44 L 31 43','M 21 55 L 33 54','M 22 66 L 34 64','M 30 23 L 33 32','M 43 22 L 43 33','M 57 22 L 56 33','M 69 23 L 66 33','M 69 44 L 79 45','M 67 54 L 77 57','M 61 62 L 66 70']:
            line(d, '#af6e65', 0.45)
        shape('M 26 76 C 28 85 18 84 20 91 C 17 88 16 83 21 78 Z', '#c17b75')
        line('M 43 45 C 59 36 62 53 43 56 C 33 58 43 69 49 62', '#dfb197', 0.7)
    elif name == 'Breast':
        shape('M 26 13 C 26 31 40 34 55 38 C 74 43 83 54 86 66 L 92 69 L 88 74 C 80 90 47 93 25 86 Z', '#e8b59e', '#b18375')
        shape('M 31 27 C 43 38 61 42 74 55 C 79 64 81 72 73 80 C 60 88 42 88 31 82 Z', '#efd2ae')
        shape('M 24 13 L 29 14 L 29 86 L 24 86 Z', '#b59091')
        for cx, cy in [(40,42),(50,49),(43,62),(58,64),(51,77),(69,72)]:
            for dx,dy in [(-4,0),(3,-4),(4,3),(-2,5)]: oval(cx+dx,cy+dy,9,8,'#d9959b','#b77585',width=0.3)
            oval(cx,cy,6,6,'#b97587')
            line(f'M {cx+4} {cy} Q 73 63 85 70', '#9b7889', 0.35)
        oval(88,70,6,9,'#b67b77')
        line('M 35 34 C 52 38 68 44 78 57', '#f8e2ca', 0.8)
    elif name == 'Lung':
        shape('M 43 25 C 33 16 19 31 13 51 C 6 71 13 86 31 83 L 43 76 Z', '#dca4a0', '#a6747a')
        shape('M 58 25 C 71 16 82 32 89 51 C 97 73 85 88 67 82 L 57 74 Z', '#cd8d94', '#a6747a')
        shape('M 43 30 C 28 29 21 44 18 57 C 15 68 19 74 26 74 L 39 67 Z', '#edc4b6')
        shape('M 60 29 C 73 30 82 45 85 58 C 86 67 83 73 78 76 L 62 66 Z', '#e7b3a9')
        shape('M 47 9 L 54 9 L 54 38 L 67 50 L 62 56 L 50 43 L 36 57 L 31 51 L 47 37 Z', '#809eaa', '#587b8a', 0.45)
        for yy in [16,22,28]: line(f'M 48 {yy} L 53 {yy}', '#c3d3d5', 0.65)
        for d in ['M 35 52 L 26 59 L 24 69','M 32 55 L 35 68','M 62 52 L 76 60 L 80 69','M 67 56 L 65 70','M 28 57 L 21 51','M 73 59 L 81 53']:
            line(d,'#6f93a1',0.7)
        line('M 17 66 Q 28 70 40 64 M 62 64 Q 75 70 88 64', '#b7858b', 0.45)
    elif name == 'Ovary':
        shape('M 17 43 C 24 19 60 19 77 36 C 95 53 75 82 49 82 C 23 85 9 66 17 43 Z', '#d6a2a5', '#a47588')
        shape('M 24 44 C 30 27 59 26 72 39 C 83 53 67 74 49 75 C 28 78 18 63 24 44 Z', '#edc7b5')
        for cx,cy,size0 in [(32,43,11),(46,36,8),(61,40,13),(35,63,9),(58,60,20)]:
            oval(cx,cy,size0,size0,'#f8e6d0','#bf8e90',width=0.5)
            oval(cx,cy,size0*.42,size0*.42,'#d99b9b')
            oval(cx-1,cy-1,size0*.15,size0*.15,'#a97489')
        line('M 78 55 C 89 62 94 69 93 77', '#799b95', 1.2)
        line('M 75 59 C 83 64 86 72 87 80', '#c1848b', 0.7)
    elif name == 'Cervix':
        shape('M 33 28 C 28 17 19 18 11 28 M 67 28 C 72 17 81 18 89 28', 'none', '#bc8384', 1.3)
        oval(12,35,14,19,'#e6c38c','#b99872',-25)
        oval(88,35,14,19,'#e6c38c','#b99872',25)
        shape('M 31 25 C 37 21 44 24 50 26 C 57 23 64 21 69 26 C 72 44 61 51 59 64 L 59 75 L 42 75 L 42 63 C 40 51 28 45 31 25 Z', '#dba09a', '#a7757c')
        shape('M 38 30 C 45 33 54 33 62 30 C 59 42 53 46 51 59 C 47 48 42 42 38 30 Z', '#f1c7b6')
        shape('M 42 62 C 46 59 54 59 59 63 L 59 77 C 56 84 45 84 41 77 Z', '#b3708b', '#8f5577')
        shape('M 45 80 L 42 93 L 59 93 L 55 80 Z', '#d3a6ad', '#a7757c')
        line('M 50 57 L 50 79', '#f5d6cb', 1.0)
        oval(50,77,9,3,'#82536f')
    elif name == 'Slide':
        add(FancyBboxPatch((9,28),82,43,boxstyle='round,pad=0,rounding_size=4',fc='#edf4f3',ec='#77919a',lw=0.5))
        shape('M 12 31 L 29 31 L 29 68 L 12 68 Z', '#b8cbd6')
        add(FancyBboxPatch((39,32),39,35,boxstyle='round,pad=0,rounding_size=2',fc='#fafafa',ec='#b9cbc9',lw=0.35))
        shape('M 49 42 C 56 34 69 42 68 50 C 75 58 62 63 56 58 C 44 61 43 49 49 42 Z', '#d4a2b0')
        oval(60,48,8,10,'#a87b9b')
        line('M 16 39 L 25 39 M 16 45 L 25 45', '#7893a2', 0.45)
        line('M 34 32 L 85 32', 'white', 0.7)
    else:
        raise ValueError(f'Unknown organ: {name}')
