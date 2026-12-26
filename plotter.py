"""GRBL 0.9/1.1 driver. One outstanding word, bounded receive buffer."""

import itertools
import re
from collections import deque
from dataclasses import dataclass
from math import dist
from queue import Empty, Queue
from threading import Event
from time import monotonic

import serial
from PySide6.QtCore import QThread, Signal

HOME = (210, 0)
SIM = "Simulation"
SERVOS = [
    ("M5", "M3 S1000"),
    ("M5", "M3 S50"),
    ("M5", "M3 S500"),
    ("M3 S200", "M3 S500"),
    ("M3 S0", "M3 S255"),
    ("M5", "M4 S1000"),
    ("M9", "M8"),
]


@dataclass(frozen=True)
class Settings:
    speed: int = 120
    travel: int = 120
    dwell: int = 200
    servo: int = 0

    def __post_init__(self):
        if not (
            1 <= self.speed <= 133
            and 1 <= self.travel <= 133
            and 0 <= self.dwell <= 2000
            and 0 <= self.servo < len(SERVOS)
        ):
            raise ValueError("Invalid machine settings")

    @property
    def lift(self):
        return [SERVOS[self.servo][0], f"G4 P{self.dwell / 1000:g}"]

    def zero(self):
        return ["G21", "G90", "G54", *self.lift, "G10 L20 P1 X0 Y0"]

    def commands(self, paths):
        lines = []
        for path in paths:
            for i, (x, y) in enumerate(path):
                if not (0 <= x <= 210 and 0 <= y <= 297):
                    raise ValueError("Outside A4")
                # Page is viewed upright. Positive X runs down, Y to the left.
                move = f"G1 X{y:.2f} Y{210 - x:.2f}"
                if i == 0:
                    lines.extend(
                        [
                            f"{move} F{60 * self.travel}",
                            "G4 P0.01",
                            SERVOS[self.servo][1],
                            f"G4 P{self.dwell / 1000:g}",
                        ]
                    )
                elif i == 1:
                    lines.append(f"{move} F{60 * self.speed}")
                else:
                    lines.append(move)
            lines.extend(["G4 P0.01", *self.lift])
        return lines

    def timeline(self, paths, pos):
        """Seconds since word start for each pen-down interval, in stroke order."""
        seconds = 0
        for path in paths:
            start = (
                seconds + dist(pos, path[0]) / self.travel + 0.01 + self.dwell / 1000
            )
            seconds = start
            seconds += sum(dist(a, b) for a, b in itertools.pairwise(path)) / self.speed
            yield start, seconds
            seconds += 0.01 + self.dwell / 1000
            pos = path[-1]

    def duration(self, paths, pos):
        return (
            max(end for _, end in self.timeline(paths, pos)) + 0.01 + self.dwell / 1000
        )


class Controller:
    def __init__(self, port, abort):
        self.port = port
        self.abort = abort
        self.buffer = b""

    def read(self):
        if self.abort.is_set():
            raise InterruptedError
        if b"\n" not in self.buffer:
            self.buffer += self.port.read(max(1, self.port.in_waiting))
        if len(self.buffer) > 8192:
            raise OSError("Invalid serial data")
        if b"\n" not in self.buffer:
            return ""
        line, self.buffer = self.buffer.split(b"\n", 1)
        return line.strip().decode("ascii", "replace")

    def idle(self, opening=False):
        deadline = monotonic() + 6
        poll = 0
        while monotonic() < deadline:
            if monotonic() > poll:
                self.port.write(b"?")
                poll = monotonic() + 0.2
            line = self.read()
            if re.match(r"^<Idle[,|>]", line):
                return
            if not opening and re.match(r"^<Run[,|>]", line):
                continue
            if line.startswith(("<", "ALARM", "error")):
                raise OSError(f"Plotter not idle — {line[:55]}")
            if not opening:
                self.check(line)
        raise TimeoutError("No idle response. Check USB and baud rate.")

    @staticmethod
    def check(line):
        if line.startswith(("Grbl", "ALARM", "error", "<Alarm", "<Hold", "<Door")):
            raise OSError(f"Plotter stopped — {line[:65]}")

    def send(self, lines, timeout=30):
        # Keep EEPROM writes separate and wait for every preceding response.
        pending = deque()
        lines = deque((line + "\n").encode("ascii") for line in lines)
        deadline = monotonic() + timeout
        while lines or pending:
            while lines and sum(pending) + len(lines[0]) <= 120:
                if self.abort.is_set():
                    raise InterruptedError
                if lines[0].startswith(b"G10") and pending:
                    break
                data = lines.popleft()
                if self.port.write(data) != len(data):
                    raise OSError("Incomplete USB write")
                pending.append(len(data))
            reply = self.read()
            self.check(reply)
            if reply == "ok":
                pending.popleft()
                deadline = monotonic() + timeout
            elif monotonic() > deadline:
                raise TimeoutError("Plotter did not acknowledge a command")
        # 'ok' means accepted. Only confirm ink after the planner drains.
        self.idle()


class Plotter(QThread):
    ready = Signal()
    completed = Signal(str)
    failed = Signal(str)

    def __init__(self, device, baud, settings):
        super().__init__()
        self.device, self.baud, self.settings = device, baud, settings
        self.jobs = Queue()
        self.abort = Event()
        self.disconnect = Event()

    def submit(self, kind, paths=None, pos=HOME):
        self.jobs.put((kind, paths, pos))

    def run(self):
        port = None
        homed = False
        active = False
        try:
            if self.device != SIM:
                port = serial.Serial(
                    self.device, self.baud, timeout=0.025, write_timeout=0.3
                )
                link = Controller(port, self.abort)
                link.idle(opening=True)
            self.ready.emit()
            while not (self.abort.is_set() or self.disconnect.is_set()):
                try:
                    kind, paths, pos = self.jobs.get(timeout=0.05)
                except Empty:
                    if port and port.in_waiting:
                        link.check(link.read())
                    continue
                if kind == "home":
                    commands = self.settings.zero()
                elif kind == "word" and homed:
                    commands = self.settings.commands(paths)
                else:
                    raise ValueError("Set home before writing")
                active = True
                if port:
                    # A dwell synchronized to a slow diagonal move can block
                    # the next acknowledgement for the entire travel time.
                    link.send(commands, max(30, 10 + 365 / self.settings.travel))
                elif self.abort.wait(
                    self.settings.duration(paths, pos) if paths else 0.15
                ):
                    break
                active = False
                homed |= kind == "home"
                self.completed.emit(kind)
        except InterruptedError:
            pass
        except Exception as exc:  # noqa: BLE001 - report worker failures to the operator
            self.failed.emit(str(exc))
        finally:
            if port:
                if active or self.abort.is_set():
                    try:
                        port.write(b"\x18")
                    except serial.SerialException:
                        pass
                port.close()
