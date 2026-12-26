"""Steno Plot — live dictation to A4, entirely on the local machine."""

import sys
from pathlib import Path

from PySide6.QtCore import QEvent, QPoint, QPropertyAnimation, QSettings, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QPainter, QPalette
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGraphicsOpacityEffect,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)
from serial.tools import list_ports

from hand import Book
from paper import INK, Paper, button, icon
from plotter import HOME, SERVOS, SIM, Plotter, Settings
from speech import Listener, LiveStream, Parakeet, microphones, recognize
from whisper import RATE, Whisper
from writer import Pen, Writer

STYLE = """
QWidget { color:#393939; font: 14px "Segoe UI"; }
QDialog, QWidget#bar, QWidget#main { background:#f8f8f8; }
QLabel { background:transparent; }
QWidget#bar {background:white; border:1px solid #e6e6e6; border-radius:16px;}
QWidget#bar QPushButton, QWidget#bar QComboBox {border:none; background:white; padding:0 7px;}
QWidget#bar QPushButton:hover, QWidget#bar QComboBox:hover {background:#f1f1f1;}
QWidget#bar QPushButton#primary {background:#222; color:white; padding:0 13px;}
QWidget#bar QPushButton#primary:hover {background:#444;}
QWidget#bar QPushButton:focus, QWidget#bar QComboBox:focus {border:1px solid #999;}
QWidget#bar QComboBox {padding-right:14px;}
QPushButton#stop {background:white; border:1px solid #ddd;}
QLabel#meta { color:#646464; font-size:13px; }
QLabel#notice { color:#515151; background:#f4f4f4; padding:7px; }
QPushButton, QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit {
  padding:0 12px; min-height:36px; border-radius:9px;
  background:#ffffff; border:1px solid #ebebeb;
}
QPushButton { font-weight:600; }
QPushButton:hover, QComboBox:hover {background:#f5f5f5;}
QPushButton:pressed {background:#eaeaea;}
QPushButton#flat {border:1px solid transparent; background:transparent; padding:0 4px; }
QPushButton#flat:hover {background:#ededed;}
QPushButton#primary {background:#515151; border-color:#515151; color:white; padding:0 18px; font-weight:600; }
QPushButton#primary:hover {background:#414141;}
QPushButton#danger {color:#616161;}
QPushButton#danger:hover {background:#f3f3f3;}
QPushButton:disabled {background:#f1f1f1; color:#848484;}
QPushButton#flat:disabled {background:transparent;}
QPushButton:focus, QComboBox:focus, QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus {border:1px solid #868686;}
QComboBox {padding:0 8px; }
QComboBox::drop-down {width:23px;border:0;}
QSpinBox::up-button, QDoubleSpinBox::up-button, QSpinBox::down-button, QDoubleSpinBox::down-button {width:24px; border:0; background:#f2f2f2;}
QComboBox QAbstractItemView, QMenu {background:white; border:1px solid #e5e5e5; padding:5px;}
QMenu::item {padding:8px 18px;}
QMenu::item:selected {background:#f0f0f0; color:#454545;}
QMenu::separator {height:1px; background:#eaeaea;}
QScrollBar:vertical {background:#f1f1f1; width:10px;}
QScrollBar::handle:vertical {background:#d3d3d3; border-radius:4px; min-height:25px;}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {height:0;}
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {background:transparent;}
QPlainTextEdit {background:white; padding:14px; border:0; font-size:16px;}
"""


def row(*items):
    layout = QHBoxLayout()
    layout.setSpacing(10)
    for w in items:
        if w is None:
            layout.addStretch()
        else:
            layout.addWidget(w)
    return layout


def bar(layout):
    widget = QWidget()
    widget.setObjectName("bar")
    widget.setLayout(layout)
    layout.setContentsMargins(7, 7, 7, 7)
    layout.setSpacing(4)
    return widget


class Dropdown(QComboBox):
    def paintEvent(self, event):
        super().paintEvent(event)
        p = QPainter(self)
        icon("down").paint(p, self.width() - 23, self.height() // 2 - 7, 14, 14)
        p.end()


def combo(items, index=0):
    c = Dropdown()
    c.addItems(items)
    c.setCurrentIndex(index)
    return c


class Arrows:
    def paintEvent(self, event):
        super().paintEvent(event)
        p = QPainter(self)
        for y, symbol in [(self.height() // 4, "up"), (self.height() * 3 // 4, "down")]:
            icon(symbol).paint(p, self.width() - 20, y - 7, 14, 14)
        p.end()


class Whole(Arrows, QSpinBox):
    pass


class Decimal(Arrows, QDoubleSpinBox):
    pass


def spin(value, limits, unit, step=1):
    w = Whole() if step == 1 else Decimal()
    if step != 1:
        w.setDecimals(1)
    w.setRange(*limits)
    w.setSuffix(" " + unit)
    w.setSingleStep(step)
    w.setValue(value)
    return w


def label(text, role="meta"):
    w = QLabel(text)
    w.setTextFormat(Qt.PlainText)
    w.setObjectName(role)
    return w


class Window(QWidget):
    def __init__(self):
        super().__init__()
        self.setObjectName("main")
        self.setWindowTitle("Steno Plot")
        self.setWindowIcon(icon("logo", INK))
        available = self.screen().availableGeometry()
        self.resize(
            min(1190, available.width() - 52), min(810, available.height() - 78)
        )
        self.setMinimumSize(860, 450)
        self.prefs = QSettings("StenoPlot", "Settings")
        self.cfg = Settings(
            *(self.prefs.value(k, v, type=int) for k, v in vars(Settings()).items())
        )
        self.baud = self.prefs.value("baud", 115200, type=int)
        self.device = self.prefs.value("microphone", "", type=str)
        self.speakers = False
        self.loose = self.prefs.value("loose", True, type=bool)
        self.listener = self.driver = None
        self.online = self.homed = self.armed = False
        self.busy = ""
        self.run_id = 0
        self.source = None
        self.transcript = {}
        self.voices = {}
        self.names = {}
        self.times = []
        self.pending = 0
        self.pos = HOME
        self.sheet = 1
        self.interrupted = False
        self.paper = Paper(
            Book(self.prefs.value("height", Book.default_height, type=float))
        )
        self.book = self.paper.book
        self.paper.rules = self.prefs.value("rules", True, type=bool)
        self.paper.previewed.connect(self.pump)
        self.writer = Writer()
        self.writer.freehand = self.prefs.value("freehand", False, type=bool)
        self.writer.written.connect(self.place)
        self.writer.warning.connect(self.message)
        self.generating = 0

        self.lang = combo(["DE", "EN"], self.prefs.value("language", 0, type=int))
        self.lang.setToolTip("Spoken language · Deutsch / English")
        self.lang.setAccessibleName("Spoken language")
        self.lang.currentIndexChanged.connect(
            lambda i: self.prefs.setValue("language", i)
        )
        self.mic = button("Listen", self.listen, "mic", "primary")
        self.connect_button = button("Connect", self.connection, "plotter", "control")
        self.start = button("Plot", self.toggle, "play", "control")
        self.stop = button(
            "Stop", self.halt, "stop", "stop", "Stop plotter and reset connection (Esc)"
        )
        self.full = button("", self.fullscreen, "fit", "flat", "Fullscreen (F11)")
        self.connect_button.setToolTip(
            "Connect a USB plotter or choose Simulation. Click again to disconnect."
        )
        self.notice = label("", "notice")
        self.notice.setParent(self)
        self.notice.setAlignment(Qt.AlignCenter)
        self.notice.setWordWrap(True)
        self.notice.hide()
        self.prev = button("", lambda: self.page(-1), "left", "flat", "Previous page")
        self.next = button("", lambda: self.page(1), "right", "flat", "Next page")
        self.pages = label("")
        self.entry = QLineEdit(self)
        self.entry.setPlaceholderText("Type a line")
        self.entry.setMaxLength(2000)
        self.entry.returnPressed.connect(self.typed)
        self.entry.addAction(
            icon("enter"), QLineEdit.TrailingPosition
        ).triggered.connect(self.typed)
        self.entry.hide()
        self.count = label("")
        self.more = button("", self.menu, "more", "flat", "Session options")
        self.paper.setParent(self)
        self.paper.lower()
        self.paper.viewport().setMouseTracking(True)
        self.paper.setFocusPolicy(Qt.StrongFocus)
        self.paper.setFocus()
        self.dock = bar(
            row(
                self.lang,
                self.mic,
                self.connect_button,
                self.start,
                self.stop,
                self.count,
                self.prev,
                self.pages,
                self.next,
                self.full,
                self.more,
            )
        )
        self.dock.setParent(self)
        self.opacity = QGraphicsOpacityEffect(self.dock)
        self.opacity.setOpacity(1)
        self.dock.setGraphicsEffect(self.opacity)
        self.fade = QPropertyAnimation(self.opacity, b"opacity", self)
        self.fade.setDuration(240)
        self.fade.setEndValue(0.0)
        self.fade.finished.connect(self.dock.hide)
        self.last_pointer = None
        self.idle = QTimer(self)
        self.idle.setSingleShot(True)
        self.idle.timeout.connect(self.hide_controls)
        self.idle.start(2200)
        QApplication.instance().installEventFilter(self)
        self.refresh()

    def resizeEvent(self, event):
        self.paper.setGeometry(self.rect())
        self.position_controls()

    def position_controls(self):
        w, h = self.width(), self.height()
        self.dock.layout().invalidate()
        self.dock.layout().activate()
        self.dock.adjustSize()
        self.dock.move((w - self.dock.width()) // 2, h - self.dock.height() - 21)
        self.notice.setGeometry(
            120, 10, w - 240, max(36, self.notice.heightForWidth(w - 240))
        )
        self.entry.setGeometry((w - 480) // 2, h - 128, 480, 38)

    def fullscreen(self):
        if self.isFullScreen():
            self.showMaximized() if self.was_maximized else self.showNormal()
        else:
            self.was_maximized = self.isMaximized()
            self.showFullScreen()
        self.full.setIcon(icon("exit" if self.isFullScreen() else "fit"))
        self.full.setToolTip(
            "Exit fullscreen (F11)" if self.isFullScreen() else "Fullscreen (F11)"
        )
        self.reveal()

    def reveal(self):
        self.fade.stop()
        self.opacity.setOpacity(1)
        self.dock.show()
        self.unsetCursor()
        self.position_controls()
        self.idle.start(1650)

    def hide_controls(self):
        if (
            self.entry.isVisible()
            or QApplication.activePopupWidget()
            or QApplication.activeModalWidget()
        ):
            self.idle.start(1200)
            return
        if self.isFullScreen():
            self.setCursor(Qt.BlankCursor)
        self.paper.setFocus()
        self.fade.start()

    def type_line(self):
        self.entry.show()
        self.entry.setFocus()
        self.reveal()

    def eventFilter(self, obj, event):
        if event.type() == QEvent.KeyPress:
            key = event.key()
            if key == Qt.Key_Escape and self.driver and (self.busy or self.armed):
                self.halt()
                return True
            if isinstance(obj, QWidget) and obj.window() == self:
                if key == Qt.Key_F11:
                    self.fullscreen()
                    return True
                if key == Qt.Key_Escape:
                    if self.entry.isVisible():
                        self.entry.hide()
                        self.paper.setFocus()
                    elif self.isFullScreen():
                        self.fullscreen()
                    elif self.driver:
                        self.halt()
                    return True
                if key == Qt.Key_T and event.modifiers() == Qt.ControlModifier:
                    self.type_line()
                    return True
                self.reveal()
        elif (
            event.type() in (QEvent.MouseMove, QEvent.MouseButtonPress, QEvent.Wheel)
            and isinstance(obj, QWidget)
            and obj.window() == self
        ):
            pos = event.globalPosition().toPoint()
            if event.type() == QEvent.MouseMove and pos == self.last_pointer:
                return super().eventFilter(obj, event)
            self.last_pointer = pos
            if obj == self.paper.viewport() and event.type() == QEvent.MouseButtonPress:
                self.entry.hide()
                self.paper.setFocus()
            if self.dock.isHidden() or self.fade.state() == QPropertyAnimation.Running:
                self.reveal()
            else:
                self.idle.start(1650)
        return super().eventFilter(obj, event)

    def message(self, text=""):
        self.notice.setText(text)
        self.notice.setVisible(bool(text))
        self.position_controls()

    def refresh(self):
        sim = self.driver and self.driver.device == SIM
        ready = self.online and not self.busy
        self.connect_button.setText(
            self.driver.device
            if self.online
            else "Connecting…"
            if self.driver
            else "Connect"
        )
        self.connect_button.setEnabled(
            not self.driver or bool(ready and not self.armed)
        )
        self.stop.setVisible(bool(self.online and (self.armed or self.busy)))
        self.start.setVisible(bool(self.online))
        self.setWindowTitle("Steno Plot · Listening" if self.listener else "Steno Plot")
        for widget in (self.prev, self.next, self.pages):
            widget.setVisible(self.book.page > 1)
        changing = (
            self.done < len(self.book.words)
            and self.book.words[self.done].page != self.sheet
        )
        if self.armed:
            title, sym = "Pause", "pause"
        elif not self.online:
            title, sym = "Plot", "play"
        elif not self.homed or changing:
            title, sym = ("Next sheet" if changing else "Set home"), "home"
        else:
            title, sym = ("Simulate" if sim else "Plot"), "play"
        self.start.setText(title)
        self.start.setToolTip(
            "Pause at the end of the word"
            if self.armed
            else "Write queued and future words"
            if self.homed
            else "Set the top right of the page as zero"
            if self.online
            else "Connect first"
        )
        self.start.setIcon(icon(sym))
        self.start.setEnabled(bool(self.online and (self.armed or ready)))
        self.prev.setEnabled(self.paper.page > 1)
        self.next.setEnabled(self.paper.page < self.book.page)
        self.pages.setText(f"A4   ·   {self.paper.page} / {self.book.page}")
        n = len(self.book.words) - self.done + self.generating
        estimate = max(0, round(self.pending))
        self.count.setText(
            f"{n} queued"
            + (f"   ·   ~{estimate // 60}:{estimate % 60:02d}" if estimate else "")
        )
        self.count.setVisible(n > 0)
        self.position_controls()
        self.count.setToolTip(
            "Ideal travel and servo time, excluding acceleration and USB latency"
        )
        self.paper.refresh()

    @property
    def done(self):
        return self.paper.done

    def zoom(self):
        self.paper.fit = not self.paper.fit
        self.paper.refresh()

    def page(self, delta):
        self.paper.page = min(self.book.page, max(1, self.paper.page + delta))
        self.paper.verticalScrollBar().setValue(0)
        self.refresh()

    def typed(self):
        self.add(self.entry.text().strip(), ("typed", len(self.transcript)))
        self.entry.clear()
        self.entry.hide()
        self.paper.setFocus()

    def estimate(self, first):
        pos = (
            self.pos if first == self.done else self.book.words[first - 1].paths[-1][-1]
        )
        previous = self.sheet if first == self.done else self.book.words[first - 1].page
        for word in self.book.words[first:]:
            seconds = self.cfg.duration(
                word.paths, pos if word.page == previous else HOME
            )
            self.times.append(seconds)
            self.pending += seconds
            pos, previous = word.paths[-1][-1], word.page

    def reestimate(self):
        self.times = [0] * self.done
        self.pending = 0
        self.estimate(self.done)

    def add(self, text, key):
        if not text.strip():
            return
        self.transcript[key] = (self.transcript.get(key, "") + " " + text).strip()
        tokens = list(self.book.chunks(text))
        self.generating += len(tokens)
        self.writer.submit(self.book, tokens)
        self.refresh()

    def place(self, book, token, paths):
        if book is not self.book:
            return
        self.generating -= 1
        self.book.place(token, paths)
        self.estimate(len(self.book.words) - 1)
        self.paper.preview()
        self.refresh()

    def listen(self):
        if self.listener:
            self.listener.stop_requested.set()
            self.mic.setText("Finishing…")
            self.position_controls()
            self.mic.setEnabled(False)
            return
        self.message()
        self.run_id += 1
        worker = Listener(
            ("de", "en")[self.lang.currentIndex()],
            self.speakers,
            self.device,
            self.loose,
        )
        self.listener = worker
        self.lang.setEnabled(False)
        self.mic.setText("Loading…")
        self.mic.setIcon(icon("stop", "white"))
        worker.started_mic.connect(self.listening)
        worker.changed.connect(self.received)
        worker.failed.connect(self.message)
        worker.finished.connect(self.silent)
        worker.start()
        self.refresh()

    def listening(self):
        self.mic.setText("Stop listening")
        self.position_controls()

    def received(self, line, words, speaker):
        key = (self.run_id, line)
        if speaker is not None:
            self.voices[key] = (self.run_id, speaker)
        if words:
            self.add(" ".join(words), key)

    def silent(self):
        self.listener = None
        self.lang.setEnabled(True)
        self.mic.setEnabled(True)
        self.mic.setText("Listen")
        self.mic.setIcon(icon("mic", "white"))
        self.refresh()

    def connection(self):
        if self.driver:
            self.driver.disconnect.set()
            self.online = False
            self.refresh()
            return
        ports = list(list_ports.comports())
        choices = [f"{p.device}  —  {p.description}" for p in ports] + [SIM]
        choice, ok = QInputDialog.getItem(
            self, "Connect plotter", "Serial port", choices, 0, False
        )
        if not ok:
            return
        device = SIM if choice == SIM else ports[choices.index(choice)].device
        if self.source and self.source != device and self.done:
            if (
                QMessageBox.question(
                    self,
                    "Change plotter",
                    "Restart the queue from page 1 on this output?",
                )
                != QMessageBox.Yes
            ):
                return
            self.paper.done = 0
            self.sheet = 1
            self.pos = HOME
            self.reestimate()
        self.source = device
        self.message()
        self.driver = Plotter(device, self.baud, self.cfg)
        self.driver.ready.connect(self.connected)
        self.driver.completed.connect(self.completed)
        self.driver.failed.connect(self.message)
        self.driver.finished.connect(self.disconnected)
        self.driver.start()
        self.refresh()

    def connected(self):
        self.online = True
        self.refresh()

    def disconnected(self):
        self.paper.black_start = None
        if self.busy == "word":
            self.interrupted = True
        self.driver = None
        self.online = self.homed = self.armed = False
        self.busy = ""
        self.refresh()

    def halt(self):
        if self.driver:
            self.paper.black_start = None
            self.armed = self.online = self.homed = False
            self.driver.abort.set()
            self.message("Stopped. Check the pen and set home again before continuing.")
            self.refresh()

    def toggle(self):
        if self.armed:
            self.armed = False
            self.message("Pausing after this word." if self.busy else "")
        elif self.online and not self.busy:
            page = (
                self.book.words[self.done].page
                if self.done < len(self.book.words)
                else self.sheet
            )
            if not self.homed or page != self.sheet:
                if self.driver.device != SIM:
                    msg = f"Position the raised pen at the top right of A4 sheet {page}.\nX+ moves down, Y+ moves left. Set this point as zero?"
                    if self.interrupted:
                        msg += "\nThe interrupted word will be retraced."
                    if (
                        QMessageBox.question(
                            self,
                            "Set home",
                            msg,
                            QMessageBox.Yes | QMessageBox.Cancel,
                            QMessageBox.Cancel,
                        )
                        != QMessageBox.Yes
                    ):
                        return
                if not self.online:
                    return
                self.sheet = page
                self.busy = "home"
                self.driver.submit("home")
            else:
                self.message()
                self.armed = True
                self.pump()
        self.refresh()

    def pump(self):
        if (
            not (self.armed and self.online and self.homed)
            or self.busy
            or self.done >= self.paper.grey
        ):
            return
        word = self.book.words[self.done]
        if word.page != self.sheet:
            self.armed = self.homed = False
            self.reveal()
            self.message(
                f"Load A4 sheet {word.page} and set home. The queue will wait."
            )
            return
        self.busy = "word"
        self.paper.trace(self.cfg, self.pos)
        self.driver.submit("word", word.paths, self.pos)

    def completed(self, kind):
        if not self.online:
            return
        self.busy = ""
        if kind == "home":
            self.message()
            self.homed = True
            self.interrupted = False
            self.pos = HOME
            self.reestimate()
        elif kind == "word":
            self.paper.black_start = None
            self.pos = self.book.words[self.done].paths[-1][-1]
            self.pending -= self.times[self.done]
            self.paper.done += 1
            if not self.armed:
                self.message()
        self.pump()
        self.refresh()

    def settings(self):
        d = QDialog(self)
        d.setWindowTitle("Settings")
        form = QFormLayout(d)
        form.setContentsMargins(25, 20, 25, 24)
        form.setSpacing(13)
        devices, default = microphones()
        names = [""] + list(devices)
        mic = combo(["System default"] + names[1:])
        if self.device in names:
            mic.setCurrentIndex(names.index(self.device))
        mic.setToolTip(default or "Windows default microphone")
        style = combo(["Cursive", "Freehand"], int(self.writer.freehand))
        style.setEnabled(not self.transcript)
        speakers = QCheckBox("Group voices in transcript")
        speakers.setChecked(self.speakers)
        loose = QCheckBox("Pick up quieter voices")
        loose.setChecked(self.loose)
        loose.setToolTip("Lower the speech threshold for brief or distant voices.")
        height = spin(self.book.height, (1.6, 4), "mm", 0.1)
        height.setEnabled(not self.transcript)
        height.setToolTip("Lowercase height. Start a new session to change.")
        speed = spin(self.cfg.speed, (1, 133), "mm/s")
        travel = spin(self.cfg.travel, (1, 133), "mm/s")
        delay = spin(self.cfg.dwell, (0, 2000), "ms")
        servo = combo([f"{up}   /   {down}" for up, down in SERVOS], self.cfg.servo)
        bauds = [115200, 57600, 38400, 19200, 9600, 250000]
        baud = combo(list(map(str, bauds)), bauds.index(self.baud))
        for title, control in [
            ("Microphone", mic),
            ("Noisy rooms", loose),
            ("Speakers", speakers),
            ("Handwriting", style),
            ("Letter height", height),
            ("Write", speed),
            ("Travel", travel),
            ("Servo delay", delay),
            ("Pen up / down", servo),
            ("Baud rate", baud),
        ]:
            form.addRow(title, control)
        form.addRow(
            row(
                None,
                button("Cancel", d.reject),
                button("Apply", d.accept, role="primary"),
            )
        )
        if d.exec():
            self.device = names[mic.currentIndex()]
            self.prefs.setValue("microphone", self.device)
            self.writer.freehand = bool(style.currentIndex())
            self.prefs.setValue("freehand", self.writer.freehand)
            self.speakers = speakers.isChecked()
            self.loose = loose.isChecked()
            self.prefs.setValue("loose", self.loose)
            self.cfg = Settings(
                speed.value(), travel.value(), delay.value(), servo.currentIndex()
            )
            self.baud = int(baud.currentText())
            for k, v in vars(self.cfg).items():
                self.prefs.setValue(k, v)
            self.prefs.setValue("baud", self.baud)
            if not self.transcript:
                self.book = Book(height.value())
                self.paper.reset(self.book)
                self.prefs.setValue("height", height.value())
            self.reestimate()
            self.refresh()

    def text(self):
        lines = []
        for key, text in self.transcript.items():
            voice = self.voices.get(key)
            name = self.names.get(voice, f"Speaker {voice[1] + 1}") if voice else ""
            lines.append((name + " — " if name else "") + text)
        return "\n".join(lines)

    def show_notes(self):
        if getattr(self, "notes_window", None):
            self.notes_window.raise_()
            return
        d = QDialog(self)
        self.notes_window = d
        d.setWindowTitle("Transcript")
        d.resize(590, 480)
        layout = QVBoxLayout(d)
        notes = QPlainTextEdit()
        notes.setReadOnly(True)
        notes.setPlaceholderText("No words yet")
        notes.setPlainText(self.text())
        layout.addWidget(notes)

        def rename():
            voices = sorted(set(self.voices.values()))
            labels = [
                f"Take {i}  ·  " + self.names.get((i, v), f"Speaker {v + 1}")
                for i, v in voices
            ]
            choice, ok = QInputDialog.getItem(
                d, "Name speaker", "Voice", labels, 0, False
            )
            if ok:
                name, ok = QInputDialog.getText(d, "Name speaker", "Name")
                if ok and name.strip():
                    self.names[voices[labels.index(choice)]] = name.strip()
                    notes.setPlainText(self.text())

        names = button("Name speaker", rename)
        names.setEnabled(bool(self.voices))
        layout.addLayout(
            row(names, None, button("Save text", self.save), button("Close", d.accept))
        )
        timer = QTimer(d)

        def update():
            if notes.toPlainText() != self.text():
                notes.setPlainText(self.text())
                notes.verticalScrollBar().setValue(notes.verticalScrollBar().maximum())
            names.setEnabled(bool(self.voices))

        timer.timeout.connect(update)
        timer.start(800)

        def closed():
            self.notes_window = None
            d.deleteLater()

        d.finished.connect(closed)
        d.show()

    def save(self):
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save transcript",
            "Transcript.txt",
            "Text (*.txt)",
            options=QFileDialog.DontUseNativeDialog,
        )
        if path:
            try:
                Path(path).write_text(self.text(), encoding="utf-8")
            except OSError as exc:
                QMessageBox.warning(self, "Save failed", str(exc))

    def rules(self, visible):
        self.paper.rules = visible
        self.prefs.setValue("rules", visible)
        self.paper.viewport().update()

    def menu(self):
        m = QMenu(self)
        m.addAction("Type a line    Ctrl+T", self.type_line)
        m.addAction("Transcript and speakers…", self.show_notes)
        m.addAction("Fit width" if self.paper.fit else "Fit A4 page", self.zoom)
        lines = m.addAction("Show baselines")
        lines.setCheckable(True)
        lines.setChecked(self.paper.rules)
        lines.toggled.connect(self.rules)
        settings = m.addAction("Settings…", self.settings)
        settings.setEnabled(not (self.driver or self.listener))
        if not settings.isEnabled():
            settings.setText("Settings · disconnect and stop listening first")
        m.addSeparator()
        m.addAction("Queue handwriting sample", self.sample).setEnabled(
            not (self.armed or self.busy)
        )
        m.addAction("Save transcript…", self.save).setEnabled(bool(self.transcript))
        m.addSeparator()
        m.addAction("New session…", self.reset).setEnabled(
            not (self.listener or self.armed or self.busy)
        )
        m.exec(
            self.more.mapToGlobal(self.more.rect().topRight())
            - QPoint(m.sizeHint().width(), m.sizeHint().height() + 8)
        )
        m.deleteLater()

    def sample(self):
        self.add(
            "Über den Dächern wird es langsam hell. Die Straße ist noch still."
            if self.lang.currentIndex() == 0
            else "The first light falls across the windows. The street is still quiet.",
            ("sample", len(self.transcript)),
        )

    def reset(self):
        if (
            self.transcript
            and QMessageBox.question(
                self,
                "New session",
                "Clear all pages, transcript and queued words?",
                QMessageBox.Yes | QMessageBox.Cancel,
                QMessageBox.Cancel,
            )
            != QMessageBox.Yes
        ):
            return
        self.book = Book(self.book.height)
        self.writer.current = self.book
        self.generating = 0
        self.sheet = 1
        self.paper.reset(self.book)
        self.homed = self.interrupted = False
        self.transcript.clear()
        self.voices.clear()
        self.names.clear()
        self.reestimate()
        self.message()
        self.refresh()

    def closeEvent(self, event):
        if self.listener or self.busy or self.armed:
            self.message("Stop listening and pause or stop plotting before closing.")
            event.ignore()
            return
        if (
            self.transcript
            and QMessageBox.question(
                self,
                "Close",
                "Close this session and discard the in-memory transcript?",
                QMessageBox.Yes | QMessageBox.Cancel,
                QMessageBox.Cancel,
            )
            != QMessageBox.Yes
        ):
            event.ignore()
            return
        if self.driver:
            self.driver.disconnect.set()
            if not self.driver.wait(500):
                event.ignore()
                return
        self.writer.close()
        event.accept()


def application():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setFont(QFont("Segoe UI", 10))
    palette = app.palette()
    for role, colour in [
        (QPalette.Window, "#f8f8f8"),
        (QPalette.Base, "#ffffff"),
        (QPalette.Text, "#393939"),
        (QPalette.PlaceholderText, "#767676"),
        (QPalette.Highlight, INK),
        (QPalette.HighlightedText, "#ffffff"),
    ]:
        palette.setColor(role, QColor(colour))
    app.setPalette(palette)
    app.setStyleSheet(STYLE)
    return app


if __name__ == "__main__":
    app = application()
    window = Window()
    if "--check" in sys.argv:
        # Exercise the frozen Qt plugins and native model libraries without
        # touching the microphone or opening a port.
        for language in ("de", "en"):
            with recognize(language) as model, model.create_stream() as stream:
                stream.start()
                stream.add_audio([0.0] * 16000)
                stream.stop()
        import numpy as np

        german = Parakeet()
        german.decode(np.zeros(RATE, dtype="f"), "de")
        live = LiveStream(lambda *args: None, "de", german)
        live.feed(np.zeros(48000, dtype="f"), 48000)
        live.stop()
        decoder = Whisper()
        try:
            for language in ("de", "en"):
                decoder.decode([0.0] * RATE, language)
        finally:
            decoder.close()
        word = Pen(seed=3).write("Hören", window.book.height)
        window.book.place("Hören", word)
        window.paper.preview()
        if window.grab().isNull() or not word:
            sys.exit(1)
        sys.exit(0)
    window.show()
    sys.exit(app.exec())
