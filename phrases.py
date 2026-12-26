"""Streaming speech boundaries in the original sample timeline, without transcript offsets."""

from collections import deque
from pathlib import Path

import numpy as np
import onnxruntime as rt

from whisper import RATE

VAD = Path(__file__).resolve().parent / "models/whisper/vad.onnx"
FRAME = 512


class Voice:
    """Silero VAD v6, 32 ms frames, retaining recurrent and convolution context."""

    def __init__(self):
        cfg = rt.SessionOptions()
        cfg.intra_op_num_threads = cfg.inter_op_num_threads = 1
        self.model = rt.InferenceSession(
            str(VAD), cfg, providers=["CPUExecutionProvider"]
        )
        self.state = np.zeros((2, 1, 128), np.float32)
        self.context = np.zeros(64, np.float32)
        self.rate = np.array(RATE, np.int64)

    def __call__(self, frame):
        audio = np.concatenate((self.context, frame))
        out, self.state = self.model.run(
            None, {"input": audio[None, :], "state": self.state, "sr": self.rate}
        )
        self.context = frame[-64:].copy()
        return float(out[0, 0])


class Phrases:
    """Keep the original PCM through pauses. Never send the same frame twice."""

    def __init__(self, loose=True, voice=None):
        self.voice = voice or Voice()
        self.threshold = 0.32 if loose else 0.52
        self.pending = np.empty(0, np.float32)
        self.recent = deque(maxlen=16)
        self.frames = []
        self.total = self.voiced = self.quiet = 0

    def feed(self, samples):
        data = np.concatenate((self.pending, samples))
        stop = len(data) // FRAME * FRAME
        self.pending = data[stop:].copy()
        for frame in data[:stop].reshape(-1, FRAME):
            yield from self.push(frame)

    def push(self, frame):
        self.total += FRAME
        prob = self.voice(frame)
        if not self.frames:
            self.recent.append(frame)
            self.voiced = self.voiced + 1 if prob >= self.threshold else 0
            if self.voiced >= 4:
                self.frames = list(self.recent)
                self.recent.clear()
                self.quiet = 0
            return
        self.frames.append(frame)
        self.quiet = self.quiet + 1 if prob < self.threshold * 0.65 else 0
        # After ~12 seconds, accept shorter pauses. During unbroken speech
        # choose a local energy minimum well inside the model's 30 s limit.
        n = len(self.frames)
        if self.quiet >= (9 if n >= 375 else 31):
            yield self.take(n - self.quiet + 7)
            self.recent.extend(self.frames)
            self.frames.clear()
        elif n >= 625:
            energy = np.mean(np.square(self.frames[-90:-10]), axis=1)
            cut = n - 89 + int(np.argmin(np.convolve(energy, [1, 2, 1], "valid")))
            yield self.take(cut)

    def take(self, count):
        start = self.total - len(self.frames) * FRAME
        samples = np.concatenate(self.frames[:count])
        self.frames = self.frames[count:]
        self.voiced = self.quiet = 0
        return start / RATE, samples

    def finish(self):
        if self.pending.size:
            yield from self.push(np.pad(self.pending, (0, FRAME - len(self.pending))))
            self.pending = np.empty(0, np.float32)
        if self.frames:
            yield self.take(len(self.frames))
