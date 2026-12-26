"""An original monoline hand. Coordinates in tenths of an x-height, y up.
A slash lifts the pen. Lowercase bodies share entry/exit tangents, so joins
belong to the letters themselves. Crossbars and accents follow the whole word.
"""

import itertools
import unicodedata
from dataclasses import dataclass
from functools import cache
from math import dist, sin
from random import Random

# Advance and knots. Q and C are quadratic and cubic pen movements.
OVAL = "0 2 Q 4 10 8 10 C 3 12 -1 0 4 0 Q 7 0 8 9 "
STEM = "Q 7 -4 12 2"
LOWER = {
    "a": (12, OVAL + STEM),
    "b": (12, "0 2 C 14 19 2 27 3 5 C 3 -6 13 3 8 8 C 5 11 4 0 12 2"),
    "c": (10, "0 2 Q 4 10 7 10 Q 9 10 8 8 C 5 15 -3 -6 10 2"),
    "d": (12, OVAL + "L 9 19 Q 6 -5 12 2"),
    "e": (10, "0 2 C 14 10 4 14 2 6 C 0 0 4 -2 10 2"),
    "f": (10, "0 2 C 14 20 4 26 4 12 L 4 -6 C 4 -12 12 1 4 4 Q 7 1 10 2"),
    "g": (12, OVAL + "L 8 -4 C 8 -15 -6 -9 12 2"),
    "h": (13, "0 2 C 13 21 3 25 3 12 L 3 0 C 4 10 11 14 9 5 Q 8 -3 13 2"),
    "i": (7, "0 2 Q 2 4 3 10 Q 1 -4 7 2 / 3 14 L 3.5 15"),
    "j": (8, "0 2 Q 3 5 4 10 L 4 -5 C 3 -15 -7 -8 8 2 / 4 14 L 4.5 15"),
    "k": (12, "0 2 C 13 22 3 24 3 12 L 3 0 C 3 13 15 13 4 5 Q 8 -3 12 2"),
    "l": (8, "0 2 C 13 21 3 25 2.7 11 Q 2 -4 8 2"),
    "m": (
        19,
        "0 2 Q 2 5 3 10 L 3 0 C 4 11 10 14 9 4 L 9 0 C 11 12 16 13 15 5 Q 14 -3 19 2",
    ),
    "n": (13, "0 2 Q 2 5 3 10 L 3 0 C 5 12 11 13 9 5 Q 8 -3 13 2"),
    "o": (11, "0 2 Q 3 10 7 10 C 1 11 0 -2 6 0 C 11 2 9 13 6 9 C 5 7 8 6 11 6"),
    "p": (12, "0 2 Q 3 6 3 10 L 3 -9 L 3 4 C 9 19 14 3 5 1 Q 7 -2 12 2"),
    "q": (12, OVAL + "L 8 -8 Q 11 -3 8 1 Q 10 0 12 2"),
    "r": (10, "0 2 Q 5 10 3 11 Q 1 8 8 9 Q 4 -3 10 2"),
    "s": (10, "0 2 Q 4 6 6 11 C 4 8 12 -1 3 0 Q 0 2 3 1 Q 6 -1 10 2"),
    "t": (8, "0 2 Q 4 9 4 16 Q 0 -5 8 2 / 0 10 Q 4 11 8 11"),
    "u": (13, "0 2 Q 2 4 3 10 C 0 -5 7 -2 9 10 Q 7 -4 13 2"),
    "v": (12, "0 2 Q 2 5 2 10 Q 3 -6 7 2 C 11 10 7 13 8 8 Q 8 4 12 2"),
    "w": (
        18,
        "0 2 Q 2 4 2 10 C 0 -4 6 -2 8 9 C 6 -4 13 -2 14 8 C 14 12 11 8 14 6 Q 16 5 18 6",
    ),
    "x": (12, "0 2 Q 4 15 6 6 Q 8 -3 12 2 / 10 10 L 2 0"),
    "y": (12, "0 2 Q 2 4 3 10 C 0 -5 7 -2 9 10 L 8 -4 C 7 -15 -6 -9 12 2"),
    "z": (11, "0 2 Q 3 11 9 9 L 4 3 C 14 6 6 -13 2 -9 Q -1 -6 11 2"),
    "ß": (
        14,
        "0 2 L 3 8 L 3 -2 L 3 11 C 4 22 15 21 8 11 C 5 7 16 2 9 0 Q 6 0 6 2 Q 9 -1 14 2",
    ),
}
CAPS = {
    "A": (15, "0 0 L 7 18 Q 9 20 12 0 / 1 6 L 13 7"),
    "B": (15, "2 0 L 3 17 / 0 16 C 13 23 16 11 4 9 C 17 11 15 -2 2 0"),
    "C": (15, "12 14 C 14 26 -3 12 2 2 Q 5 -3 13 3"),
    "D": (16, "2 0 L 3 17 / 0 17 C 17 22 20 -1 1 0"),
    "E": (14, "11 16 C 3 22 -2 9 8 10 C -2 10 -2 -5 12 2"),
    "F": (14, "0 16 Q 8 19 14 18 / 5 17 L 4 0 / 1 8 L 11 10"),
    "G": (16, "13 14 C 13 24 -1 15 2 3 Q 5 -4 12 6 L 12 0 L 12 8 L 7 7"),
    "H": (17, "3 17 L 2 0 / 14 18 L 13 0 / 0 8 L 15 10"),
    "I": (9, "0 17 L 8 18 / 4 17 L 3 0 / 0 0 L 7 1"),
    "J": (12, "1 17 L 11 18 L 8 18 Q 10 -7 0 2"),
    "K": (15, "3 18 L 2 0 / 13 18 L 3 8 L 13 0"),
    "L": (14, "0 6 C 12 20 5 24 4 13 Q 4 1 0 0 Q 4 2 12 0"),
    "M": (20, "0 0 L 3 18 L 9 3 L 16 18 L 17 0"),
    "N": (17, "1 0 L 2 18 L 13 0 L 14 18"),
    "O": (17, "9 18 C -1 19 -3 -3 8 0 C 17 2 16 20 8 17"),
    "P": (14, "2 0 L 3 17 / 0 16 C 16 24 17 7 3 8"),
    "Q": (17, "9 18 C -1 19 -3 -3 8 0 C 17 2 16 20 8 17 / 8 5 L 16 -2"),
    "R": (15, "2 0 L 3 17 / 0 16 C 16 24 16 8 4 9 L 13 0"),
    "S": (14, "12 15 C 10 23 -6 14 6 9 C 19 4 5 -5 0 3"),
    "T": (15, "0 16 Q 9 19 15 17 / 7 17 L 6 0"),
    "U": (16, "2 17 C -1 -6 13 -6 13 12 L 14 18"),
    "V": (15, "0 17 L 6 0 L 14 18"),
    "W": (21, "0 17 L 4 0 L 10 15 L 14 0 L 20 18"),
    "X": (15, "1 17 L 13 0 / 13 18 L 0 0"),
    "Y": (15, "0 17 L 6 8 L 14 18 L 6 8 L 5 0"),
    "Z": (15, "0 17 L 13 18 L 1 0 L 13 1"),
}
EXTRA = {
    "0": (12, "6 16 C -1 16 -1 -2 6 0 C 12 1 12 17 6 16"),
    "1": (9, "0 11 L 6 16 L 5 0"),
    "2": (12, "0 12 C 6 22 17 14 0 0 L 10 1"),
    "3": (12, "0 14 C 10 21 13 11 4 9 C 14 10 10 -5 0 2"),
    "4": (12, "8 17 L 0 5 L 11 6 / 8 11 L 8 0"),
    "5": (12, "10 16 L 2 16 L 1 9 C 14 13 10 -5 0 2"),
    "6": (12, "9 17 C -1 15 -2 -3 6 0 C 13 3 8 13 1 7"),
    "7": (12, "0 15 L 10 16 L 3 0 / 1 8 L 9 9"),
    "8": (12, "6 8 C -7 17 16 20 6 8 C -7 -1 17 -4 6 8"),
    "9": (12, "10 11 C 9 21 -3 14 2 8 Q 7 5 10 13 L 8 0"),
    ".": (5, "1 0 L 1.6 1"),
    ",": (5, "2 1 Q 2 -1 0 -3"),
    ":": (5, "1 0 L 1.5 1 / 1 8 L 1.5 9"),
    ";": (5, "2 1 L 0 -3 / 1 8 L 1.5 9"),
    "'": (5, "2 17 L 1 13"),
    '"': (8, "2 17 L 1 13 / 6 17 L 5 13"),
    "-": (10, "1 6 L 8 6.5"),
    "_": (10, "0 -2 L 9 -2"),
    "!": (6, "2 17 L 1 5 / 1 0 L 1.5 1"),
    "?": (11, "0 14 C 4 22 16 15 6 9 Q 4 8 4 5 / 4 0 L 4.5 1"),
    "(": (8, "6 18 Q -3 10 6 -3"),
    ")": (8, "1 18 Q 10 10 1 -3"),
    "/": (10, "0 -2 L 9 17"),
    "+": (12, "1 7 L 10 7 / 6 12 L 5 2"),
    "=": (12, "1 5 L 10 5 / 1 9 L 10 9"),
    "%": (
        15,
        "1 0 L 13 16 / 3 16 C -1 16 0 9 3 11 C 6 12 6 16 3 16 / 11 5 C 7 5 7 -1 11 0 C 14 1 14 5 11 5",
    ),
    "€": (14, "12 14 C 9 22 -1 12 4 2 Q 7 -2 12 2 / 0 10 L 10 10 / 0 7 L 9 7"),
    "&": (15, "13 0 C -7 19 16 22 6 11 C -9 -1 9 -5 13 9"),
}
GLYPHS = LOWER | CAPS | EXTRA
for ch in "äöüÄÖÜ":
    base = unicodedata.normalize("NFD", ch)[0]
    width, shape = GLYPHS[base]
    x, y = (5, 21) if ch.isupper() else (3, 14)
    GLYPHS[ch] = (
        width,
        shape + f" / {x} {y} L {x + 0.5} {y + 1} / {x + 5} {y} L {x + 5.5} {y + 1}",
    )

PUNCT = str.maketrans(
    {
        "…": "...",
        "–": "-",
        "—": "-",
        "’": "'",
        "‘": "'",
        "„": '"',
        "“": '"',
        "”": '"',
        "ẞ": "SS",
    }
)


def normalize(text):
    for c in unicodedata.normalize("NFC", text).translate(PUNCT):
        if c not in GLYPHS:
            c = unicodedata.normalize("NFKD", c)[0]
        yield c if c in GLYPHS else "?"


@cache
def strokes(ch):
    paths = []
    for part in GLYPHS[ch][1].split("/"):
        tokens = iter(part.split())

        def point(tokens=tokens):
            return float(next(tokens)), float(next(tokens))

        path = [point()]
        for op in tokens:
            controls = [path[-1]] + [point() for _ in range("LQC".index(op) + 1)]
            if op == "L":
                path.append(controls[-1])
                continue
            # de Casteljau subdivision, reduced to machine resolution below.
            for k in range(1, 17):
                p = controls
                t = k / 16
                while len(p) > 1:
                    p = [
                        (x + (a - x) * t, y + (b - y) * t)
                        for (x, y), (a, b) in itertools.pairwise(p)
                    ]
                path.append(p[0])
        paths.append(path)
    return paths


def simplify(points, tolerance=0.038):
    """Keep sharp reversals, discard redundant points on smooth pen motions."""
    a, b = points[0], points[-1]
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = dx * dx + dy * dy
    best, split = tolerance**2, None
    for i, (x, y) in enumerate(points[1:-1], 1):
        u, v = x - a[0], y - a[1]
        t = min(1, max(0, (u * dx + v * dy) / length)) if length else 0
        err = (u - dx * t) ** 2 + (v - dy * t) ** 2
        if err > best:
            best, split = err, i
    if split is None:
        return [a, b]
    return simplify(points[: split + 1])[:-1] + simplify(points[split:])


def connect(left, right, scale):
    """Blend the exit and entry along their tangents with a short cubic."""
    # Trim just the connecting strokes, keeping loops and stems intact.
    while (
        len(left) > 3
        and left[-1][0] > left[-2][0]
        and left[-1][0] > right[0][0] - 1.4 * scale
    ):
        left.pop()
    i = 1
    while (
        i < len(right) - 2
        and right[i][0] < right[0][0] + 1.2 * scale
        and right[i + 1][0] > right[i][0]
    ):
        i += 1
    a, b = left[-1], right[i]
    reach = min(dist(a, b) * 0.36, scale * 2.6)

    def handle(p, q):
        k = reach / max(dist(p, q), 1e-6)
        return tuple(v + k * (v - w) for v, w in zip(p, q))

    c, d = handle(a, left[-2]), handle(b, right[i + 1])
    for t in (0.2, 0.4, 0.6, 0.8):
        u = 1 - t
        left.append(
            tuple(
                u**3 * x + 3 * u * u * t * y + 3 * u * t * t * z + t**3 * w
                for x, y, z, w in zip(a, c, d, b)
            )
        )
    left.extend(right[i:])


def write_word(text, height, rng):
    bodies, marks = [], []
    cursor, join = 0, False
    lean, phase = rng.uniform(0.185, 0.228), rng.uniform(0, 6.28)
    scale = height / 10
    for i, ch in enumerate(normalize(text)):
        lower = ch.islower()
        width = GLYPHS[ch][0]
        sx = scale * rng.uniform(0.86, 0.93)
        sy = scale * rng.uniform(0.972, 1.032)
        skew = lean + rng.uniform(-0.017, 0.017)
        offset = scale * (0.18 * sin(i * 0.88 + phase) + rng.uniform(-0.09, 0.09))
        bend = rng.uniform(-0.014, 0.014)
        for j, stroke in enumerate(strokes(ch)):
            path = [
                (cursor + sx * (x + skew * y + bend * y * y / 12), offset - sy * y)
                for x, y in stroke
            ]
            if j:
                marks.append(path)
            elif lower and join:
                connect(bodies[-1], path, scale)
            else:
                bodies.append(path)
        cursor += width * sx
        join = lower
    # Return along the word only for marks, taking the closest endpoint first.
    while marks:
        pos = bodies[-1][-1]
        _, i, end = min(
            (dist(pos, p[k]), i, k) for i, p in enumerate(marks) for k in (0, -1)
        )
        p = marks.pop(i)
        bodies.append(p[::-1] if end else p)
    return cursor, [simplify(p, min(0.035, height * 0.014)) for p in bodies]


@dataclass
class Word:
    text: str
    page: int
    baseline: float
    paths: list


class Book:
    margin = 13
    default_height = 1.9

    def __init__(self, height=default_height, seed=None):
        self.height = height
        self.pitch = height * 3.9
        self.top = self.margin + height * 2.35
        self.x, self.y, self.page = self.margin, self.top, 1
        self.words = []
        self.rng = Random(seed)

    def chunks(self, text):
        limit = int(175 / (self.height * 2.15))
        for token in text.split():
            for i in range(0, len(token), limit):
                yield token[i : i + limit]

    def append(self, text):
        for chunk in self.chunks(text):
            self.place(chunk, write_word(chunk, self.height, self.rng)[1])

    def place(self, chunk, paths):
        # Both preview and machine read these final, bounded coordinates.
        xs = [x for path in paths for x, _ in path]
        left, width = min(xs), max(xs) - min(xs)
        scale = min(1.0, (210 - 2 * self.margin) / max(0.01, width))
        advance = width * scale
        if self.x + advance > 210 - self.margin:
            self.x = self.margin
            self.y += self.pitch
            if self.y + self.height * 1.25 > 297 - self.margin:
                self.page += 1
                self.y = self.top
        paths = [
            [
                (round(self.x + (x - left) * scale, 2), round(self.y + y * scale, 2))
                for x, y in path
            ]
            for path in paths
        ]
        self.words.append(Word(chunk, self.page, self.y, paths))
        self.x += advance + self.height * self.rng.uniform(1.0, 1.17)
