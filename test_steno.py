from random import Random
from threading import Event
from time import monotonic, sleep
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest

from app import QApplication, QInputDialog, Window, application
from hand import GLYPHS, Book, write_word
from paper import Paper
from phrases import FRAME, Phrases
from plotter import SIM, Controller, Settings
from speech import RATE, LiveStream, looping, microphones
from writer import MODEL, Pen


def test_only_complete_phrases_are_written():
    emitted = []

    def decode(audio, language):
        assert language == "de"
        assert np.count_nonzero(audio) == 80 * FRAME
        return "ja ja jetzt hier"

    vad = Phrases(voice=lambda x: float(x.max()))
    live = LiveStream(
        lambda *args: emitted.append(args),
        "de",
        SimpleNamespace(decode=decode),
        phrases=vad,
    )
    live.feed(np.ones(80 * FRAME, dtype="f"), RATE)
    assert not emitted
    live.feed(np.zeros(33 * FRAME, dtype="f"), RATE)
    live.stop()
    assert emitted == [(1, ["ja", "ja", "jetzt", "hier"], None)]


def test_silence_and_short_noise_are_ignored():
    vad = Phrases(voice=lambda x: float(x.max()))
    assert not list(vad.feed(np.zeros(RATE * 10, dtype="f")))
    assert not list(vad.feed(np.ones(FRAME * 2, dtype="f")))
    assert not list(vad.finish())


def test_continuous_audio_crosses_boundaries_once():
    vad = Phrases(voice=lambda x: 1)
    data = np.arange(1380 * FRAME, dtype="f")
    clips = []
    for i in range(0, len(data), 777):
        clips.extend(vad.feed(data[i : i + 777]))
    clips.extend(vad.finish())
    assert len(clips) >= 3
    cursor = 0
    for start, clip in clips:
        assert start == pytest.approx(cursor / RATE)
        assert np.array_equal(data[cursor : cursor + len(clip)], clip)
        cursor += len(clip)
    assert cursor == len(data)


def test_native_input(monkeypatch):
    monkeypatch.setattr(
        "speech.sd.query_hostapis",
        lambda: [
            {"name": "MME", "default_input_device": 0},
            {"name": "Windows WASAPI", "default_input_device": 1},
        ],
    )
    monkeypatch.setattr(
        "speech.sd.query_devices",
        lambda: [
            {"name": "old", "hostapi": 0, "max_input_channels": 2},
            {"name": "array", "hostapi": 1, "max_input_channels": 2},
        ],
    )
    assert microphones() == ({"array": 1}, "array")


def test_loop_check():
    assert looping("hallo du hallo du hallo du hallo du")
    assert not looping("ja ja das ist richtig")


@pytest.mark.parametrize("rate", [44100, 48000])
def test_microphone_resampling(rate):
    vad = Phrases(voice=lambda x: 0)
    live = LiveStream(lambda *args: pytest.fail(), "de", None, phrases=vad)
    for _ in range(20):
        live.feed(np.zeros(rate // 20, dtype="f"), rate)
    live.stop()
    assert RATE <= vad.total < RATE + FRAME


@pytest.mark.skipif(not MODEL.exists(), reason="Run uv run fetch_models.py")
def test_sampled_strokes():
    pen = Pen(seed=3)
    book = Book(seed=1)
    for token in ("hallo", "hallo", "hallo", "Grüße!", "Über", "Straße", "42"):
        paths = pen.write(token, book.height)
        assert paths and all(len(p) >= 2 for p in paths)
        book.place(token, paths)
        assert Settings().commands(book.words[-1].paths)
    assert len({sum(map(len, w.paths)) for w in book.words[:3]}) > 1


def test_animation_timeline():
    settings = Settings(10, 20, 200)
    paths = [[(20, 0), (30, 0)], [(30, 10), (30, 15)]]
    first, second = settings.timeline(paths, (0, 0))
    assert first == pytest.approx((1.21, 2.21))
    assert second == pytest.approx((3.13, 3.63))
    assert settings.duration(paths, (0, 0)) == pytest.approx(3.84)


def test_ink_retraces_preview(monkeypatch):
    app = QApplication.instance() or application()
    book = Book()
    book.place("line", [[(0, 0), (100, 0)]])
    paper = Paper(book)
    paper.setAttribute(Qt.WA_DontShowOnScreen)
    paper.resize(1100, 500)
    paper.rules = False
    paper.show()
    app.processEvents()
    now = 100.0
    monkeypatch.setattr("paper.monotonic", lambda: now)

    def samples():
        image = paper.viewport().grab().toImage()
        x, y, scale = paper.geometry_mm()
        ratio = image.devicePixelRatio()
        row = round((y + scale * book.top) * ratio)
        return [
            min(
                image.pixelColor(round((x + scale * col) * ratio), row + j).red()
                for j in (-1, 0, 1)
            )
            for col in (30, 95)
        ]

    paper.preview()
    now += paper.grey_times[0][1] / 2
    left, right = samples()
    assert 165 <= left < 220 and right == 255
    now += 1
    paper.tick()
    assert paper.grey == 1
    paper.trace(Settings(), (13, book.top))
    now += sum(paper.black_times[0]) / 2
    left, right = samples()
    assert left < 100 and 165 <= right < 220
    paper.close()


@pytest.mark.parametrize("height", [1.6, 2.4, 4])
def test_pages(height):
    b = Book(height, seed=1)
    b.append(" ".join(GLYPHS))
    b.append("W" * 1300)
    b.append("Hören, Grüße und Füße! " * 100)
    assert b.page > 1
    assert {w.page for w in b.words} == set(range(1, b.page + 1))
    for w in b.words:
        assert all(12 <= x <= 198 and 10 <= y <= 287 for p in w.paths for x, y in p)


def test_single_stroke():
    rng = Random(23)
    a = write_word("hello", 2.4, rng)[1]
    b = write_word("hello", 2.4, rng)[1]
    assert a != b and len(a) == len(b) == 1
    assert len(write_word("für", 2.4, rng)[1]) == 3


def test_gcode():
    cfg = Settings()
    assert cfg.zero()[-1] == "G10 L20 P1 X0 Y0"
    assert cfg.commands([[(13, 15), (14, 20)]]) == [
        "G1 X15.00 Y197.00 F7200",
        "G4 P0.01",
        "M3 S1000",
        "G4 P0.2",
        "G1 X20.00 Y196.00 F7200",
        "G4 P0.01",
        "M5",
        "G4 P0.2",
    ]
    with pytest.raises(ValueError):
        cfg.commands([[(233, 30), (19, 20)]])
    with pytest.raises(ValueError):
        Settings(150)


class Serial:
    def __init__(self, status):
        self.status = status
        self.data = b""
        self.waiting = []
        self.polls = 0

    @property
    def in_waiting(self):
        return min(2, len(self.data))

    def write(self, data):
        if data == b"?":
            assert not self.waiting
            self.polls += 1
            self.data += self.status
        else:
            if data.startswith(b"G10"):
                assert not self.waiting
            self.waiting.append(len(data))
            assert sum(self.waiting) <= 120
            self.data += b"ok\r\n"
        return len(data)

    def read(self, n):
        data, self.data = self.data[:n], self.data[n:]
        if self.waiting and b"\n" in data:
            self.waiting.pop(0)
        return data


@pytest.mark.parametrize("status", [b"<Idle|MPos:0,0,0>\r\n", b"<Idle,MPos:0,0,0>\r\n"])
def test_stream(status):
    port = Serial(status)
    link = Controller(port, Event())
    link.send(Settings().zero())
    book = Book(seed=2)
    book.append("Hallo")
    link.send(Settings().commands(book.words[0].paths))
    assert port.polls == 2
    for line in ["Grbl 1.1", "error:1", "ALARM:2", "<Hold:1>"]:
        with pytest.raises(OSError):
            link.check(line)
    link.abort.set()
    with pytest.raises(InterruptedError):
        link.send(["M5"])


def test_controller_waits_for_motion():
    port = Serial(b"<Run|MPos:12,10,0>\n<Idle|MPos:12,10,0>\n")
    Controller(port, Event()).send(["G4 P0.1"])
    assert not port.data
    with pytest.raises(OSError):
        Controller(Serial(b"<Run|MPos:12,10,0>\n"), Event()).idle(opening=True)


def wait_for(predicate):
    deadline = monotonic() + 12
    while not predicate() and monotonic() < deadline:
        QApplication.processEvents()
        sleep(0.005)
    assert predicate()


def test_window(monkeypatch):
    app = QApplication.instance() or application()
    window = Window()
    window.setAttribute(Qt.WA_DontShowOnScreen)
    window.show()
    app.processEvents()
    monkeypatch.setattr(window, "prefs", SimpleNamespace(setValue=lambda *a: None))
    window.rules(False)
    blank = window.paper.viewport().grab().toImage()
    window.rules(True)
    assert window.paper.viewport().grab().toImage() != blank
    assert not hasattr(window, "draft")
    wait_for(window.dock.isHidden)
    QTest.keyClick(window, Qt.Key_F11)
    assert window.isFullScreen() and window.dock.isVisible()
    QTest.keyClick(window, Qt.Key_F11)
    assert not window.isFullScreen()
    QTest.keyClick(window, Qt.Key_T, Qt.ControlModifier)
    window.entry.setText("hello")
    QTest.keyClick(window.entry, Qt.Key_Return)
    assert window.text() == "hello"
    monkeypatch.setattr(QInputDialog, "getItem", lambda *a: (SIM, True))
    window.cfg = Settings(133, 133, 0)
    window.connection()
    try:
        wait_for(lambda: window.online)
        assert not window.homed and not window.armed
        window.toggle()
        wait_for(lambda: window.homed)
        assert window.done == 0
        window.toggle()
        wait_for(lambda: window.paper.black_start is not None)
        assert window.paper.grey == 1 and window.done == 0
        wait_for(lambda: window.done == 1)
        window.reveal()
        assert window.stop.isVisible()
        window.book.page = 2
        window.add("Wort", (1, 2))
        wait_for(lambda: window.paper.grey == 2)
        assert not window.armed and window.done == 1
        window.toggle()
        wait_for(lambda: window.homed)
        assert window.sheet == 2
        window.toggle()
        window.show_notes()
        QTest.keyClick(window.notes_window, Qt.Key_Escape)
        wait_for(lambda: window.driver is None)
        assert window.done == 1 and not window.homed and not window.armed
        window.notes_window.close()
    finally:
        if window.driver:
            window.driver.abort.set()
            window.driver.wait()
        window.writer.close()
        window.transcript.clear()
        window.close()
