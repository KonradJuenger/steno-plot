"""Print-scale preview. No fonts or raster conversion in the plot path."""

from time import monotonic

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (
    QAbstractScrollArea,
    QFrame,
    QGraphicsDropShadowEffect,
    QPushButton,
)

INK = "#1c1c1c"
QUEUED = "#aeaeae"
RULE = "#f3f3f3"
SLATE = "#333333"
ICONS = {
    "exit": "M8 3V8H3M16 3V8H21M3 16H8V21M21 16H16V21",
    "up": "M5 15L12 8L19 15",
    "down": "M5 9L12 16L19 9",
    "logo": "M1 17C12 17 20 -4 12 3C6 8 2 24 11 19C21 13 14 8 12 15Q11 20 17 15Q19 13 19 16L23 14",
    "mic": "M9 5a3 3 0 0 1 6 0v7a3 3 0 0 1 -6 0ZM5 11v1a7 7 0 0 0 14 0v-1M12 19v3",
    "stop": "M5 5H19V19H5Z",
    "play": "M6 4L20 12L6 20Z",
    "pause": "M8 5V19M16 5V19",
    "plotter": "M4 16H2V6H22V16H20M8 6V3H16V6M12 6V10M10 10H14L12 13ZM7 13L5 21H19L17 13",
    "left": "M15 6L9 12L15 18",
    "right": "M9 6L15 12L9 18",
    "fit": "M3 9V4H8M16 4H21V9M21 15V20H16M8 20H3V15",
    "width": "M3 5V19M21 5V19M6 12H18M9 9L6 12L9 15M15 9L18 12L15 15",
    "settings": "M3 6H7M11 6H21M3 17H13M17 17H21M7 6a2 2 0 1 0 4 0a2 2 0 1 0 -4 0M13 17a2 2 0 1 0 4 0a2 2 0 1 0 -4 0",
    "add": "M12 5V19M5 12H19",
    "enter": "M20 5V15H4M10 9L4 15L10 21",
    "transcript": "M4 4H20M4 9H17M4 14H20M4 19H13",
    "home": "M4 10V4H10M14 4H20V10M20 14V20H14M10 20H4V14M9 12H15M12 9V15",
    "more": "M5 12h.2M12 12h.2M19 12h.2",
}


def icon(name, color=SLATE):
    fill = color if name in ("play", "stop") else "none"
    weight = 3 if name in ("more", "pause") else 1.8
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><path d="{ICONS[name]}" stroke="{color}" fill="{fill}" stroke-width="{weight}" stroke-linecap="round" stroke-linejoin="round"/></svg>'
    pix = QPixmap(72, 72)
    pix.fill(Qt.transparent)
    p = QPainter(pix)
    QSvgRenderer(svg.encode()).render(p)
    p.end()
    return QIcon(pix)


def raised(widget):
    fx = QGraphicsDropShadowEffect(widget)
    fx.setOffset(2, 3)
    fx.setBlurRadius(10)
    fx.setColor(QColor(40, 40, 40, 42))
    widget.setGraphicsEffect(fx)


def button(label, action, symbol=None, role="", tip=""):
    b = QPushButton(label)
    b.setObjectName(role)
    b.setCursor(Qt.PointingHandCursor)
    b.setAutoDefault(False)
    b.setIconSize(QSize(18, 18))
    b.clicked.connect(action)
    if symbol:
        b.setIcon(
            icon(symbol, {"primary": "white", "danger": "#333333"}.get(role, SLATE))
        )
    if not label:
        b.setFixedWidth(36)
    if tip:
        b.setAccessibleName(tip)
        b.setToolTip(tip)
    if not role or role == "stop":
        raised(b)
    return b


class Paper(QAbstractScrollArea):
    previewed = Signal()

    def __init__(self, book):
        super().__init__()
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.PreciseTimer)
        self.timer.setInterval(16)
        self.timer.timeout.connect(self.tick)
        self.rules = True
        self.fit = False
        self.setFrameShape(QFrame.NoFrame)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.reset(book)

    def reset(self, book):
        self.timer.stop()
        self.book = book
        self.cache = {}
        self.done = self.grey = 0
        self.page = 1
        self.grey_start = self.black_start = None
        self.verticalScrollBar().setValue(0)
        self.refresh()

    def paths(self, i):
        if i not in self.cache:
            strokes = []
            for points in self.book.words[i].paths:
                path = QPainterPath()
                path.setCachingEnabled(True)
                path.moveTo(*points[0])
                for point in points[1:]:
                    path.lineTo(*point)
                strokes.append(path)
            self.cache[i] = strokes
        return self.cache[i]

    def preview(self):
        if self.grey_start is None and self.grey < len(self.book.words):
            word = self.book.words[self.grey]
            lengths = [max(p.length(), 0.3) for p in self.paths(self.grey)]
            # Keep the draft moving at conversation speed, even when the
            # recognizer emits a burst. Each lift gets a short beat.
            total = sum(lengths)
            backlog = len(self.book.words) - self.grey
            duration = min(0.52, max(0.17, total / 150)) / min(
                2, 1 + 0.12 * (backlog - 1)
            )
            self.grey_times = []
            t = 0.0
            for length in lengths:
                end = t + duration * length / total
                self.grey_times.append((t, end))
                t = end + 0.014
            self.grey_start = monotonic()
            if self.black_start is None:
                self.refresh(word)
            self.timer.start()

    def trace(self, settings, pos):
        word = self.book.words[self.done]
        self.black_times = list(settings.timeline(word.paths, pos))
        self.black_start = monotonic()
        self.refresh(word)
        self.timer.start()

    def tick(self):
        if (
            self.grey_start is not None
            and monotonic() - self.grey_start >= self.grey_times[-1][1]
        ):
            self.grey += 1
            self.grey_start = None
            self.previewed.emit()
            self.preview()
        if self.grey_start is None and (
            self.black_start is None
            or monotonic() - self.black_start >= self.black_times[-1][1]
        ):
            self.timer.stop()
        self.viewport().update()

    def draw_pass(self, p, i, color, width, elapsed=None, times=None):
        p.setPen(QPen(QColor(color), width, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        for j, path in enumerate(self.paths(i)):
            if elapsed is not None:
                start, end = times[j]
                if elapsed <= start:
                    break
                if elapsed < end:
                    # Trim by arc length. Lifts are separate paths, so the
                    # invisible pen never leaves a diagonal between strokes.
                    p.drawPath(path.trimmed(0.0, (elapsed - start) / (end - start)))
                    break
            p.drawPath(path)

    def geometry_mm(self):
        w, h = self.viewport().width(), self.viewport().height()
        scale = (w - 80) / 210
        if self.fit:
            scale = min(scale, (h - 46) / 297)
        scale = max(0.5, scale)
        return (w - 210 * scale) / 2, max(22, (h - 297 * scale) / 2), scale

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.refresh()

    def scrollContentsBy(self, *_):
        self.viewport().update()

    def refresh(self, follow=None):
        _, top, s = self.geometry_mm()
        h = self.viewport().height()
        bar = self.verticalScrollBar()
        bar.setPageStep(h)
        bar.setSingleStep(round(self.book.pitch * s))
        bar.setRange(0, max(0, round(top + 297 * s + (20 if self.fit else 116) - h)))
        if follow:
            if follow.page != self.page:
                self.page = follow.page
                bar.setValue(0)
            y = top + follow.baseline * s
            if y > bar.value() + h - 144 or y < bar.value() + 30:
                bar.setValue(int(y - h * 0.68))
        self.viewport().update()

    def paintEvent(self, event):
        p = QPainter(self.viewport())
        p.fillRect(self.viewport().rect(), QColor("#f7f7f7") if self.fit else Qt.white)
        p.setRenderHint(QPainter.Antialiasing)
        x, y, s = self.geometry_mm()
        y -= self.verticalScrollBar().value()
        p.translate(x, y)
        sheet = QRectF(0, 0, 210 * s, 297 * s)
        for k in range(15 if self.fit else 0, 0, -1):
            p.fillRect(
                sheet.adjusted(-k, 4 - k, k, k + 4),
                QColor(35, 35, 35, 1 + (15 - k) // 3),
            )
        p.fillRect(sheet, Qt.white)
        p.scale(s, s)
        p.setPen(QPen(QColor(RULE), 0.135))
        row = self.book.top
        while self.rules and row + self.book.height * 1.25 <= 297 - self.book.margin:
            p.drawLine(QPointF(12, row), QPointF(198, row))
            row += self.book.pitch
        width = max(0.32, 0.95 / s)
        now = monotonic()
        for i, w in enumerate(self.book.words):
            if i > self.grey:
                break
            if (
                w.page != self.page
                or not -70 < y + s * w.baseline < self.viewport().height() + 70
            ):
                continue
            if i < self.done:
                self.draw_pass(p, i, INK, width)
            elif i == self.grey and self.grey_start is not None:
                self.draw_pass(
                    p, i, QUEUED, width, now - self.grey_start, self.grey_times
                )
            elif i < self.grey:
                self.draw_pass(p, i, QUEUED, width)
                if i == self.done and self.black_start is not None:
                    self.draw_pass(
                        p, i, INK, width, now - self.black_start, self.black_times
                    )
        p.end()
