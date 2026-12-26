"""Local microphone capture. Only complete phrases reach the writing queue."""

from collections import deque
from contextlib import ExitStack
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Event

import numpy as np
import sherpa_onnx
import sounddevice as sd
import soxr
from moonshine_voice import ModelArch, Transcriber
from moonshine_voice.transcriber import Error, LineCompleted, LineSpeakersChanged
from PySide6.QtCore import QThread, Signal

from phrases import Phrases
from whisper import RATE, Whisper

MODELS = Path(__file__).resolve().parent / "models"


def microphones():
    """Use the Windows mixer at the endpoint's native rate, avoiding MME aliases."""
    hosts = sd.query_hostapis()
    devices = sd.query_devices()
    for index in [i for i, h in enumerate(hosts) if h["name"] == "Windows WASAPI"] + [
        sd.default.hostapi
    ]:
        names = {
            d["name"]: i
            for i, d in enumerate(devices)
            if d["hostapi"] == index and d["max_input_channels"]
        }
        if names:
            default = hosts[index]["default_input_device"]
            return names, next(
                (name for name, i in names.items() if i == default), next(iter(names))
            )
    return {}, ""


class Parakeet:
    def __init__(self):
        root = MODELS / "parakeet"
        self.model = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=str(root / "encoder.int8.onnx"),
            decoder=str(root / "decoder.int8.onnx"),
            joiner=str(root / "joiner.int8.onnx"),
            tokens=str(root / "tokens.txt"),
            model_type="nemo_transducer",
            num_threads=5,
        )

    def decode(self, audio, language):
        stream = self.model.create_stream()
        stream.accept_waveform(RATE, audio)
        self.model.decode_stream(stream)
        return stream.result.text.strip()


def recognize(language):
    """Optional voice labels only. Its text never feeds the pen."""
    root = MODELS / "download.moonshine.ai/model"
    config = next(
        (root / f"small-streaming-{language}").glob("*/streaming_config.json")
    )
    return Transcriber(
        config.parent,
        ModelArch.SMALL_STREAMING,
        update_interval=0.8,
        options={
            "vad_max_segment_duration": 15,
            "identify_speakers": "true",
            "decode_incomplete_lines": "false",
            "diarization_model_dir": str(root / "diarization-community1"),
        },
    )


def looping(text):
    words = [w.casefold().strip(".,!?;:") for w in text.split()]
    return any(
        words[-size:] * 4 == words[-4 * size :]
        for size in range(1, min(6, len(words) // 4) + 1)
    )


class LiveStream:
    """One clock for speech boundaries, recognition and optional speaker labels."""

    def __init__(
        self, emit, language, decoder, loose=True, labels=None, warn=None, phrases=None
    ):
        self.emit, self.language, self.decoder = emit, language, decoder
        self.warn = warn or (lambda text: None)
        self.resampler = None
        self.phrases = phrases or Phrases(loose)
        self.line = 0
        self.labels = labels
        self.voices = {}
        self.recent = deque()
        if labels:
            labels.add_listener(self.event)
            labels.start()

    def speaker(self, start, end):
        best = 0.0
        voice = None
        for a, b, v in self.voices.values():
            overlap = min(b, end) - max(a, start)
            if overlap > best:
                best, voice = overlap, v
        return voice

    def event(self, event):
        if isinstance(event, Error):
            self.warn(f"Speaker grouping failed. {event.error}")
            return
        if not isinstance(event, (LineCompleted, LineSpeakersChanged)):
            return
        line = event.line
        if not line.speaker_spans:
            return
        voice = max(line.speaker_spans, key=lambda s: s.duration).speaker_index
        self.voices[line.line_id] = (
            line.start_time,
            line.start_time + line.duration,
            voice,
        )
        for i, start, end in self.recent:
            if start < line.start_time + line.duration and end > line.start_time:
                self.emit(i, [], self.speaker(start, end))

    def commit(self, start, samples):
        end = start + len(samples) / RATE
        text = self.decoder.decode(samples, self.language)
        if isinstance(self.decoder, Whisper) and looping(text):
            retry = self.decoder.decode(samples, self.language, greedy=True)
            if retry and not looping(retry):
                text = retry
        if not text.strip():
            return
        self.line += 1
        if self.labels:
            self.recent.append((self.line, start, end))
            while self.recent and self.recent[0][2] < start - 125:
                self.recent.popleft()
            self.voices = {k: v for k, v in self.voices.items() if v[1] >= start - 125}
        self.emit(self.line, text.split(), self.speaker(start, end))

    def send(self, samples):
        if not len(samples):
            return
        if self.labels:
            self.labels.add_audio(samples.tolist(), RATE)
        for start, audio in self.phrases.feed(samples):
            self.commit(start, audio)

    def feed(self, samples, rate):
        if rate != RATE:
            if self.resampler is None:
                self.resampler = soxr.ResampleStream(rate, RATE, 1)
            samples = self.resampler.resample_chunk(samples)
        self.send(samples)

    def stop(self):
        if self.resampler is not None:
            self.send(self.resampler.resample_chunk(np.empty(0, np.float32), last=True))
            self.resampler = None
        if self.labels:
            self.labels.stop()
        for start, audio in self.phrases.finish():
            self.commit(start, audio)


class Listener(QThread):
    changed = Signal(object, object, object)
    failed = Signal(str)
    started_mic = Signal()

    def __init__(self, language, speakers=False, device="", loose=True):
        super().__init__()
        self.language, self.speakers, self.device = language, speakers, device
        self.stop_requested = Event()
        self.loose = loose

    def run(self):
        audio = Queue(maxsize=900)
        overrun = Event()

        def callback(data, frames, timing, status):
            try:
                if status.input_overflow:
                    overrun.set()
                audio.put_nowait(data[:, 0].copy())
            except Full:
                overrun.set()

        try:
            with ExitStack() as stack:
                devices, default = microphones()
                if not devices:
                    raise OSError("No microphone found")
                if self.device and self.device not in devices:
                    raise OSError(
                        "Selected microphone unavailable. Choose a microphone in Settings."
                    )
                device = devices[self.device or default]
                rate = int(sd.query_devices(device, "input")["default_samplerate"])
                try:
                    sd.check_input_settings(
                        device=device, channels=1, samplerate=rate, dtype="float32"
                    )
                except sd.PortAudioError:
                    if self.device:
                        raise
                    device = None
                    rate = int(sd.query_devices(kind="input")["default_samplerate"])
                labels = None
                if self.speakers:
                    model = stack.enter_context(recognize(self.language))
                    labels = stack.enter_context(model.create_stream())
                if self.language == "de":
                    decoder = Parakeet()
                else:
                    try:
                        decoder = Whisper()
                        stack.callback(decoder.close)
                    except (OSError, RuntimeError) as exc:
                        decoder = Parakeet()
                        self.failed.emit(f"Using Parakeet. {exc}")
                live = LiveStream(
                    self.changed.emit,
                    self.language,
                    decoder,
                    self.loose,
                    labels,
                    self.failed.emit,
                )
                if self.stop_requested.is_set():
                    live.stop()
                    return
                with sd.InputStream(
                    device=device,
                    channels=1,
                    samplerate=rate,
                    dtype="float32",
                    blocksize=rate // 20,
                    callback=callback,
                ) as mic:
                    self.started_mic.emit()
                    while not self.stop_requested.is_set():
                        try:
                            chunk = audio.get(timeout=0.2)
                        except Empty:
                            if not mic.active:
                                raise OSError("Microphone disconnected")
                            continue
                        if overrun.is_set():
                            self.failed.emit(
                                "Microphone dropped audio. Try disabling speaker detection."
                            )
                            overrun.clear()
                        live.feed(chunk, rate)
                while not audio.empty():
                    live.feed(audio.get(), rate)
                live.stop()
        except Exception as exc:  # noqa: BLE001 - expose device and native library failures in the UI
            self.failed.emit(str(exc))
