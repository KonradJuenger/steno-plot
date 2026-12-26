"""Sample a fresh trajectory for each word, in a single off-UI worker.

Model and normalization from Evgenii Dolotov's Handwriting Synthesis Toolkit,
Epoch 52 (see handwriting-LICENSE.txt). Coordinates returned here are mm,
relative to the word's baseline. The layout engine owns the final placement.
"""

import re
from math import dist, sqrt
from pathlib import Path
from queue import Queue
from random import Random

import numpy as np
from PySide6.QtCore import QThread, Signal

from hand import normalize, simplify, write_word

MODEL = Path(__file__).resolve().parent / "models/hand/synthesis.onnx"
ALPHABET = (
    "\0 !\"#%'()+,-./0123456789:;?ABCDEFGHIJKLMNOPQRSTUVWXYZ[abcdefghijklmnopqrstuvwxyz"
)
ONE_HOT = np.eye(len(ALPHABET), dtype=np.float32)
BASE = str.maketrans("äöüÄÖÜ", "aouAOU")
PRIMER = "writing "


class Pen:
    def __init__(self, seed=None):
        import onnxruntime as rt

        options = rt.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.net = rt.InferenceSession(
            str(MODEL), options, providers=["CPUExecutionProvider"]
        )
        self.states = self.net.get_inputs()[2:-1]
        self.rng = Random(seed)
        # Keep the recurrent state at a word boundary. These two generated
        # lead-ins favor a connected, looped hand. No priming ink is plotted.
        self.primes = []
        for style in (185, 94):
            points, state = self._sample(PRIMER, 0.56, Random(style))
            if points and points[-1][2]:
                self.primes.append(state)
        if not self.primes:
            raise RuntimeError("Handwriting primer failed")

    def _sample(self, text, bias, rng, prime=None):
        # The trailing context keeps short words away from the network's
        # end-of-line behavior. Stop when attention reaches the delimiter.
        codes = [ALPHABET.index(ch) for ch in text + " a little"]
        feed = {"c": ONE_HOT[codes][None], "bias": np.array([bias], "f")}
        if prime is None:
            feed.update({s.name: np.zeros(s.shape, "f") for s in self.states})
            feed["x"] = np.zeros((1, 1, 3), "f")
        else:
            feed.update(prime)
            feed["x"] = prime["x"].copy()
        start = 0 if prime is None else len(PRIMER)
        points = []
        x = y = 0.0
        for _ in range(40 * (len(text) - start) + 24):
            pi, means, sigmas, rhos, eos, *state, attention = self.net.run(None, feed)
            for spec, value in zip(self.states, state):
                feed[spec.name] = value
            # Choose a mixture component, then sample its correlated x/y offsets.
            i = min(len(pi) - 1, int(pi.cumsum().searchsorted(rng.random())))
            j = i + len(pi)
            a, b = rng.gauss(), rng.gauss()
            dx = means[i] + sigmas[i] * a
            rho = rhos[i]
            dy = means[j] + sigmas[j] * (rho * a + sqrt(max(0.0, 1.0 - rho * rho)) * b)
            lift = bool(eos[0] > (0.5 if prime is None else 0.30))
            feed["x"][0, 0] = dx, dy, lift
            x += dx * 42.349262 + 8.217162
            y += dy * 37.073479 + 0.121236
            pos = int(attention.argmax())
            if pos >= len(text):
                return [], None
            points.append((float(x), float(y), lift, pos - start))
            if pos == len(text) - 1 and lift:
                return points, {k: v for k, v in feed.items() if k not in ("bias", "c")}
        return [], None

    def letters(self, word, height):
        base = word.translate(BASE)
        # Retry stalled attention, then try a second cursive lead-in. Never allow a
        # runaway loop, a partial network sample or NaNs to enter the planner.
        for prime in [self.primes[0], *self.primes]:
            points, _ = self._sample(
                PRIMER + base + " ", self.rng.uniform(1.30, 1.60), self.rng, prime
            )
            if not points:
                continue
            # A dot or cross from the primer can arrive after the initial
            # pen lift. Drop that stroke before computing the word bounds.
            first = next((i for i, p in enumerate(points) if p[3] >= 0), len(points))
            if first > 18:
                continue
            cut = max((i + 1 for i, p in enumerate(points[:first]) if p[2]), default=0)
            points = points[cut:]
            xy = np.array([p[:2] for p in points])
            if len(points) < 6 or not np.isfinite(xy).all() or np.ptp(xy[:, 1]) < 35:
                continue
            expected = sum(
                72 if c in "ilI" else 178 if c in "mwWM" else 128 for c in word
            )
            if (
                len(word) > 1
                and not 0.78 * expected < np.ptp(xy[:, 0]) < 1.65 * expected
            ):
                continue
            return self._fit(word, points, xy, height)
        return None

    def _fit(self, word, points, xy, height):
        x, y = xy.T
        # Estimate the baseline away from descenders. Retain the natural
        # slope, but limit ascenders and descenders to a ruled line.
        # Fit the lower envelope of ordinary letters, leaving descenders
        # free. Remove most of the slope while keeping small local changes.
        index = np.array([p[3] for p in points])
        body = np.isin(index, [i for i, c in enumerate(word) if c not in "gjpqy"])
        if len(word) >= 4 and body.sum() >= 16:
            centers = []
            for group in np.array_split(np.flatnonzero(body)[np.argsort(x[body])], 4):
                centers.append((np.mean(x[group]), np.percentile(y[group], 90)))
            u, v = np.array(centers).T
            u -= np.mean(u)
            slope = (u @ v) / max(1, u @ u)
            y -= x * np.clip(slope, -0.15, 0.15) * 0.88
        baseline = np.percentile(y[body], 93) if body.any() else np.percentile(y, 63)
        y -= baseline
        span = np.ptp(y)
        tall = any(c.isupper() or c in "bdfhkltij" for c in word)
        desc = any(c in "gjpqy" for c in word)
        target = (1.96 if tall else 1.12) + (0.85 if desc else 0)
        factor = height * np.clip(target / span, 1 / 235, 1 / 83)
        y *= factor
        y *= min(1.0, 2.11 * height / max(0.01, -min(y)))
        below = y > 0
        y[below] *= min(1.0, 1.24 * height / max(0.01, max(y)))
        x *= height * self.rng.uniform(1.03, 1.07) / 140
        x -= self.rng.uniform(0.14, 0.19) * y
        x -= min(x)
        paths, stroke = [], []
        for px, py, (_, _, up, _) in zip(x, y, points):
            stroke.append((float(px), float(py)))
            if up:
                if len(stroke) == 1 or (
                    len(stroke) < 5 and dist(stroke[0], stroke[-1]) < 0.09
                ):
                    stroke = [stroke[0], (float(px + 0.09), float(py - 0.13))]
                # Do not cycle the servo when two ends already touch within
                # half a fine pen stroke. Leave dots and crossbars separate.
                if paths and len(stroke) > 3 and dist(paths[-1][-1], stroke[0]) < 0.13:
                    stroke = paths.pop() + stroke
                paths.append(simplify(stroke, 0.034))
                stroke = []
        # Attention gives the horizontal position of a vowel even in a
        # continuous cursive stroke. Add the dots after the main gesture.
        for i, ch in reversed(list(enumerate(word))):
            if ch not in "äöüÄÖÜ":
                continue
            hits = [px for px, pt in zip(x, points) if pt[3] == i]
            if not hits:
                return None
            center = float(np.median(hits))
            top = -(2.22 if ch.isupper() else 1.38) * height
            for side in (1, -1):
                px = center + height * (side * 0.20 + self.rng.uniform(0.01, 0.1))
                py = top + height * self.rng.uniform(-0.05, 0.05)
                paths.append([(px, py), (px + 0.05, py - 0.10 * height)])
        return paths

    def write(self, text, height):
        # Keep punctuation, numerals and ß literal. The model was trained
        # on English handwriting and is unreliable on isolated symbols.
        paths = []
        cursor = 0.0
        parts = re.findall(
            r"[a-zA-ZäöüÄÖÜ]+|[^a-zA-ZäöüÄÖÜ]+", "".join(normalize(text))
        )
        for part in parts:
            strokes = None
            if len(part) > 1 and part[0].isalpha() and part[0] != "ß":
                strokes = self.letters(part, height)
            if not strokes:
                _, strokes = write_word(part, height, self.rng)
            left = min(x for p in strokes for x, y in p)
            right = max(x for p in strokes for x, y in p)
            paths.extend([[(x - left + cursor, y) for x, y in p] for p in strokes])
            cursor += right - left + height * 0.14
        return paths


class Writer(QThread):
    written = Signal(object, str, object)
    warning = Signal(str)

    def __init__(self):
        super().__init__()
        self.jobs = Queue()
        self.current = None
        self.freehand = False

    def submit(self, book, tokens):
        self.current = book
        for token in tokens:
            self.jobs.put((book, token, self.freehand))
        if not self.isRunning():
            self.start()

    def close(self):
        self.requestInterruption()
        self.jobs.put(None)
        self.wait()

    def run(self):
        fallback = Random()
        pen = None
        unavailable = False
        while not self.isInterruptionRequested():
            job = self.jobs.get()
            if job is None:
                break
            book, token, freehand = job
            if book is not self.current:
                continue
            if freehand and pen is None and not unavailable:
                try:
                    pen = Pen()
                except Exception as exc:  # noqa: BLE001 - optional model must not block writing
                    unavailable = True
                    self.warning.emit(f"Using cursive. Freehand unavailable ({exc}).")
            try:
                paths = pen.write(token, book.height) if freehand and pen else None
            except Exception as exc:  # noqa: BLE001 - keep recording after an inference failure
                self.warning.emit(f"Using cursive for this word ({exc}).")
                paths = None
            if not paths:
                _, paths = write_word(token, book.height, fallback)
            self.written.emit(book, token, paths)
