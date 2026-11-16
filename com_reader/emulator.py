"""Synthetic device on the OTHER end of a virtual serial-port pair.

This is not the real firmware and is not a way to inject RX into a physical COM
port. ACKs and framing implement the client's current protocol assumptions.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
import math
import re
import sys
import threading
import time

from .config import SerialSettings
from .device import DeviceError, SerialTransport, open_serial

_HEX = re.compile(rb"[0-9a-fA-F]+")
TERMINATORS = {"ascii10": b"10", "crlf": b"\r\n", "lf": b"\n"}


class CommandParser:
    """Accumulate fixed-size commands, including the binary filter argument."""

    def __init__(self):
        self.buffer = bytearray()
        self.discarded_bytes = 0

    def feed(self, data: bytes) -> list[bytes]:
        self.buffer.extend(data)
        commands = []
        while self.buffer:
            start = self.buffer.find(b":")
            if start < 0:
                self.discarded_bytes += len(self.buffer)
                self.buffer.clear()
                break
            if start:
                self.discarded_bytes += start
                del self.buffer[:start]
            if len(self.buffer) < 2:
                break
            size = {ord("2"): 99, ord("3"): 3, ord("4"): 3, ord("5"): 3}.get(self.buffer[1])
            if size is None:
                self.discarded_bytes += 1
                del self.buffer[0]
                continue
            # ':' cannot occur inside any supported command payload.
            next_start = self.buffer.find(b":", 1)
            if 0 < next_start < size:
                self.discarded_bytes += next_start
                del self.buffer[:next_start]
                continue
            if len(self.buffer) < size:
                break
            commands.append(bytes(self.buffer[:size]))
            del self.buffer[:size]
        return commands


def encode_frame(values: tuple[int, ...], terminator: bytes = b"10") -> bytes:
    if not values or len(values) > 32:
        raise ValueError("A frame needs 1..32 values")
    if any(type(v) is not int or not -32768 <= v <= 32767 for v in values):
        raise ValueError("Values must be signed int16")
    if terminator not in TERMINATORS.values():
        raise ValueError("Unsupported terminator")
    return b":100" + "".join(f"{value & 0xFFFF:04X}" for value in values).encode("ascii") + terminator


class EmulatedInstrument:
    """Pure protocol engine: accepts commands, emits ACKs and synthetic Single frames."""

    def __init__(self, *, period: float = 0.25, terminator: bytes = b"10",
                 report: Callable[[str], None] | None = None):
        if not math.isfinite(period) or period <= 0:
            raise ValueError("Period must be positive and finite")
        if terminator not in TERMINATORS.values():
            raise ValueError("Unsupported terminator")
        self.period = period
        self.terminator = terminator
        self.report = report or (lambda message: None)
        self.parser = CommandParser()
        self.channels: tuple[int, ...] = ()
        self.streaming = False
        self.counter = 0
        self.next_frame = 0.0
        self.filter_code: int | None = None
        self.configuration: bytes | None = None

    def _reject(self, message: str) -> bytes:
        self.report(f"Команда отклонена: {message}")
        return b":E\n"  # Emulator-only error response, not a claimed firmware code.

    def receive(self, data: bytes, now: float) -> list[bytes]:
        replies = []
        for command in self.parser.feed(data):
            self.report(f"RX {command.hex()}")
            if command == b":4\n":
                self.streaming = False
                replies.append(b":C\n")
            elif command == b":3\n":
                if not self.channels:
                    replies.append(self._reject("сначала настройте каналы"))
                else:
                    self.streaming = True
                    self.next_frame = now + self.period
                    replies.append(b":B\n")
            elif command[:2] == b":5":
                if command[2] in (1, 2, 3):
                    self.filter_code = command[2]
                    # The real filter ACK is unknown. This is a test convention.
                    replies.append(b":A\n")
                else:
                    replies.append(self._reject("неизвестный код фильтра"))
            elif command[:2] == b":2":
                if command[-1:] != b"\n" or not _HEX.fullmatch(command[2:-1]):
                    replies.append(self._reject("настройки должны содержать 96 hex-символов и LF"))
                    continue
                mask = int(command[66:74], 16)
                reference_mask = int(command[74:82], 16)
                if not mask or reference_mask or command[86:98] != b"0" * 12:
                    replies.append(self._reject("нужны включённые каналы, Single и нулевые резервные поля"))
                    continue
                self.streaming = False
                self.channels = tuple(i + 1 for i in range(32) if mask & (1 << i))
                self.configuration = command
                self.counter = 0
                self.report("Single, физические каналы: " + ", ".join(map(str, self.channels)))
                replies.append(b":A\n")
            else:
                replies.append(self._reject("неверная команда или окончание"))
        return replies

    def poll(self, now: float) -> bytes | None:
        if not self.streaming or now < self.next_frame:
            return None
        self.counter += 1
        # Distinct physical channel IDs and both signs make ordering/sign bugs visible.
        values = tuple((channel * 100 + self.counter % 100) * (1 if channel % 2 else -1)
                       for channel in self.channels)
        self.next_frame = now + self.period
        return encode_frame(values, self.terminator)


def serve(port: SerialTransport, instrument: EmulatedInstrument, *, stop: threading.Event | None = None,
          duration: float | None = None, fragment_size: int = 0,
          report: Callable[[str], None] | None = None) -> int:
    """Own an already opened endpoint, close it on every exit; never echo RX."""
    report = report or (lambda message: None)
    stop = stop if stop is not None else threading.Event()
    frames = 0

    def send(data: bytes):
        size = fragment_size or len(data)
        report(f"TX {data.hex()}")
        for offset in range(0, len(data), size):
            piece = data[offset:offset + size]
            if port.write(piece) != len(piece):
                raise DeviceError("Эмулятор: неполная запись в порт")

    try:
        if duration is not None and (not math.isfinite(duration) or duration <= 0):
            raise ValueError("Duration must be positive and finite")
        if type(fragment_size) is not int or fragment_size < 0:
            raise ValueError("Fragment size must be a nonnegative integer")
        deadline = time.monotonic() + duration if duration is not None else None
        while not stop.is_set():
            if deadline is not None and time.monotonic() >= deadline:
                break
            data = port.read(max(1, min(port.in_waiting, 4096)))
            now = time.monotonic()
            for reply in instrument.receive(data, now):
                send(reply)
            if stop.is_set():
                break
            frame = instrument.poll(now)
            if frame is not None:
                send(frame)
                frames += 1
        return frames
    finally:
        port.close()


def _positive(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("ожидается положительное конечное число")
    return number


def _fragment(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("ожидается целое неотрицательное число")
    return number


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Синтетический прибор на втором конце виртуальной COM-пары; не используйте порт реального прибора.")
    parser.add_argument("--port", required=True, help="Порт ЭМУЛЯТОРА, например COM11 в паре COM10 ↔ COM11")
    parser.add_argument("--baudrate", type=int, default=128000)
    parser.add_argument("--period", type=_positive, default=0.25, help="Период синтетических наборов, секунды (не интервал из конфигурации клиента)")
    parser.add_argument("--terminator", choices=TERMINATORS, default="ascii10")
    parser.add_argument("--fragment-size", type=_fragment, default=0, help="Максимум байт на один write; 0 — целый пакет")
    parser.add_argument("--duration", type=_positive, help="Завершить через заданное число секунд; иначе Ctrl+C")
    parser.add_argument("--yes", action="store_true", help="Подтвердить без вопроса, что выбран виртуальный порт эмулятора")
    args = parser.parse_args(argv)

    def report(message):
        print(message, file=sys.stderr, flush=True)

    try:
        if not args.port.strip() or args.baudrate <= 0:
            raise ValueError("Укажите непустой порт и положительную скорость")
        report("ЭМУЛЯТОР: все показания синтетические. Это не прошивка прибора и не проверка его совместимости.")
        report(f"Будет открыт {args.port}. Клиент должен открыть ДРУГОЙ конец связанной виртуальной пары.")
        report("Не указывайте COM3 физического прибора: запись в него уйдёт прибору, а не в RX клиента.")
        if not args.yes:
            report("Выбран именно виртуальный порт эмулятора? Введите yes для открытия:")
            if sys.stdin.readline().strip().lower() != "yes":
                report("Отменено; порт не открывался.")
                return 0
        instrument = EmulatedInstrument(period=args.period, terminator=TERMINATORS[args.terminator], report=report)
        port = open_serial(SerialSettings(port=args.port.strip(), baudrate=args.baudrate), 0.02, 2.0)
        report("Порт открыт. Ожидаю STOP / фильтр / настройки / START. Ctrl+C — выход.")
        frames = serve(port, instrument, duration=args.duration, fragment_size=args.fragment_size, report=report)
        report(f"Эмулятор завершён; отправлено наборов: {frames}.")
        return 0
    except KeyboardInterrupt:
        report("Эмулятор остановлен по Ctrl+C.")
        return 130
    except (OSError, ValueError, DeviceError) as exc:
        report(f"Ошибка эмулятора: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
