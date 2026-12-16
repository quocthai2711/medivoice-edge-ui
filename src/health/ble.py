"""Optional Bluetooth LE vitals (watch / BP cuff / pulse oximeter) via bleak.

Usable from a synchronous FastAPI handler: BleVitals owns a private asyncio
loop running in a daemon thread; every public method is blocking and
thread-safe. Degrades gracefully: no bleak, no adapter, Bluetooth off, or
no device -> available() is False / scan() returns [] / connect() raises
BleError with a Vietnamese message; nothing crashes the server.

Only the standard SIG profiles are supported (most cheap watches use a
proprietary protocol and will NOT show up as heart_rate):
  Heart Rate 0x180D / 0x2A37, Blood Pressure 0x1810 / 0x2A35,
  Pulse Oximeter 0x1822 / 0x2A5F (continuous) + 0x2A5E (spot check).

Readings are NOT stored automatically; the caller decides what to save
(HealthStore.add_reading(kind, reading, source="ble")).

Demo without hardware: MEDIVOICE_BLE_SIMULATE=1 (or BleVitals(simulate=True))
exposes one clearly labelled simulated device; its readings carry
"simulated": True and go through the same byte parsers.
"""

from __future__ import annotations

import asyncio
import collections
import logging
import os
import random
import sys
import threading
import time
from typing import Callable

from . import gatt

log = logging.getLogger(__name__)

SIM_ADDRESS = "SIM:00:00:00:00:01"


class BleError(RuntimeError):
    """Raised with a user-facing Vietnamese message in .message_vi."""

    def __init__(self, message_vi: str, detail: str = ""):
        super().__init__(f"{message_vi} {detail}".strip())
        self.message_vi = message_vi
        self.detail = detail


def _bleak():
    try:
        import bleak  # noqa: F401
        return bleak
    except Exception:  # pragma: no cover - depends on install
        return None


async def _adapter_present() -> bool:
    if sys.platform == "win32":
        try:
            from winrt.windows.devices.bluetooth import BluetoothAdapter
            from winrt.windows.devices.radios import RadioState
        except Exception:
            return True  # cannot tell; let scan() find out
        adapter = await BluetoothAdapter.get_default_async()
        if adapter is None:
            return False
        try:
            radio = await adapter.get_radio_async()
            return radio is None or radio.state == RadioState.ON
        except Exception:
            return True
    if sys.platform.startswith("linux"):
        try:
            return bool(os.listdir("/sys/class/bluetooth"))
        except OSError:
            return False
    return True


class BleVitals:
    def __init__(self, simulate: bool | None = None, history: int = 200):
        if simulate is None:
            simulate = os.environ.get("MEDIVOICE_BLE_SIMULATE", "").strip() in ("1", "true", "yes")
        self.simulate = bool(simulate)
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._callbacks: list[Callable[[dict], None]] = []
        self._client = None
        self._address: str | None = None
        self._name: str | None = None
        self._subscribed: list[str] = []
        self._sim_task = None
        self._available: bool | None = None
        self._available_at = 0.0
        self.last_error: str | None = None
        self.readings: collections.deque = collections.deque(maxlen=history)

    # ------------------------------------------------------------ loop plumbing
    def _ensure_loop(self):
        with self._lock:
            if self._loop is None:
                self._loop = asyncio.new_event_loop()
                self._thread = threading.Thread(target=self._loop.run_forever, name="ble-vitals", daemon=True)
                self._thread.start()
        return self._loop

    def _run(self, coro, timeout: float):
        loop = self._ensure_loop()
        fut = asyncio.run_coroutine_threadsafe(coro, loop)
        try:
            return fut.result(timeout)
        except TimeoutError:
            fut.cancel()
            raise

    def close(self):
        try:
            self.disconnect()
        except Exception:
            pass
        with self._lock:
            if self._loop is not None:
                self._loop.call_soon_threadsafe(self._loop.stop)
                self._loop = None

    # ------------------------------------------------------------ public API
    def available(self) -> bool:
        """True if a Bluetooth LE adapter is usable (cached 30 s)."""
        if self.simulate:
            return True
        if self._available is not None and time.time() - self._available_at < 30:
            return self._available
        ok = False
        if _bleak() is not None:
            try:
                ok = bool(self._run(_adapter_present(), timeout=5))
            except Exception as e:  # noqa: BLE001
                self.last_error = f"adapter check failed: {e}"
                ok = False
        if not ok and self.last_error is None:
            self.last_error = ("bleak not installed" if _bleak() is None
                               else "no Bluetooth LE adapter, or Bluetooth is turned off")
        self._available, self._available_at = ok, time.time()
        return ok

    def scan(self, timeout_s: float = 6.0) -> list[dict]:
        """Nearby devices: [{address, name, rssi, services:[...], supported}] strongest first."""
        if self.simulate:
            return [{"address": SIM_ADDRESS, "name": "Thiết bị mô phỏng (demo, không phải số đo thật)",
                     "rssi": -40, "services": ["heart_rate", "blood_pressure"], "supported": True,
                     "simulated": True}]
        if not self.available():
            return []
        bleak = _bleak()

        async def _scan():
            found = await bleak.BleakScanner.discover(timeout=timeout_s, return_adv=True)
            out = []
            for addr, (dev, adv) in found.items():
                services = sorted({gatt.SERVICES[u.lower()] for u in (adv.service_uuids or [])
                                   if u.lower() in gatt.SERVICES})
                name = adv.local_name or dev.name
                if not name and not services:
                    continue
                out.append({"address": addr, "name": name or "(không tên)", "rssi": adv.rssi,
                            "services": services, "supported": bool(services)})
            out.sort(key=lambda d: (not d["supported"], -(d["rssi"] or -999)))
            return out

        try:
            return self._run(_scan(), timeout=timeout_s + 10)
        except Exception as e:  # noqa: BLE001
            self.last_error = f"scan failed: {e}"
            log.warning("BLE scan failed: %s", e)
            return []

    def connect(self, address: str) -> None:
        if self._address is not None:
            self.disconnect()
        if self.simulate and address == SIM_ADDRESS:
            self._address, self._name = address, "simulated"
            self._subscribed = ["heart_rate", "blood_pressure"]
            self._sim_task = asyncio.run_coroutine_threadsafe(self._simulate(), self._ensure_loop())
            return
        if not self.available():
            raise BleError("Máy này không có Bluetooth hoặc Bluetooth đang tắt.")
        bleak = _bleak()

        async def _connect():
            client = bleak.BleakClient(address, disconnected_callback=self._on_disconnect, timeout=15)
            await client.connect()
            subscribed = []
            for service in client.services:
                for char in service.characteristics:
                    uuid = char.uuid.lower()
                    parser = gatt.PARSERS.get(uuid)
                    if parser is None or not ({"notify", "indicate"} & set(char.properties)):
                        continue
                    await client.start_notify(char, self._make_handler(parser, address, client))
                    subscribed.append(gatt.SERVICES.get(service.uuid.lower(), uuid))
            if not subscribed:
                await client.disconnect()
                raise BleError("Thiết bị này không dùng chuẩn Bluetooth y tế (nhịp tim / huyết áp / SpO2) "
                               "nên chưa đọc được.")
            return client, subscribed

        try:
            client, subscribed = self._run(_connect(), timeout=30)
        except BleError:
            raise
        except Exception as e:  # noqa: BLE001
            self.last_error = f"connect failed: {e}"
            raise BleError("Không kết nối được thiết bị. Bật thiết bị, để gần máy và thử lại.", str(e)) from e
        self._client, self._address, self._subscribed = client, address, subscribed
        self._name = getattr(client, "name", None) or address

    def disconnect(self) -> None:
        if self._sim_task is not None:
            self._sim_task.cancel()
            self._sim_task = None
            try:  # let the loop process the cancellation before anyone stops it
                self._run(asyncio.sleep(0.05), timeout=2)
            except Exception:
                pass
        client = self._client
        self._client, self._address, self._subscribed = None, None, []
        if client is not None:
            try:
                self._run(client.disconnect(), timeout=10)
            except Exception as e:  # noqa: BLE001
                self.last_error = f"disconnect failed: {e}"

    def subscribe(self, callback: Callable[[dict], None]) -> None:
        """callback(reading) is called from the BLE thread for every parsed reading."""
        with self._lock:
            self._callbacks.append(callback)

    def unsubscribe(self, callback: Callable[[dict], None]) -> None:
        with self._lock:
            if callback in self._callbacks:
                self._callbacks.remove(callback)

    def latest(self, kind: str | None = None) -> dict | None:
        for r in reversed(self.readings):
            if kind is None or r["kind"] == kind:
                return r
        return None

    def status(self) -> dict:
        avail = self.available()
        return {"available": avail, "connected": self._address is not None, "address": self._address,
                "message_vi": None if avail else ("Máy này không có Bluetooth hoặc Bluetooth đang tắt. "
                                                  "Có thể chụp ảnh máy đo hoặc nhập số bằng tay."),
                "name": self._name, "subscribed": list(self._subscribed), "simulated": self.simulate,
                "last_error": self.last_error, "last_reading": self.latest()}

    # ------------------------------------------------------------ internals
    def _on_disconnect(self, _client):
        self._client, self._address, self._subscribed = None, None, []

    def _make_handler(self, parser, address: str, client):
        def handler(_char, data: bytearray):
            try:
                reading = parser(bytes(data))
            except Exception as e:  # noqa: BLE001
                self.last_error = f"parse failed: {e}"
                return
            reading["ts"] = time.time()
            reading["source"] = "ble"
            reading["device"] = address
            self._emit(reading)
        return handler

    def _emit(self, reading: dict):
        self.readings.append(reading)
        with self._lock:
            cbs = list(self._callbacks)
        for cb in cbs:
            try:
                cb(reading)
            except Exception as e:  # noqa: BLE001
                log.warning("BLE callback failed: %s", e)

    async def _simulate(self):
        rnd = random.Random(7)
        t = 0
        while True:
            bpm = 72 + int(4 * rnd.uniform(-1, 1))
            hr = gatt.parse_heart_rate(bytes([0x10, bpm]) + int(60000 / bpm * 1.024).to_bytes(2, "little"))
            self._emit({**hr, "ts": time.time(), "source": "ble", "device": SIM_ADDRESS, "simulated": True})
            if t == 3:
                payload = bytes([0x04]) + b"".join(
                    gatt.encode_sfloat(v).to_bytes(2, "little") for v in (128, 82, 97, 74))
                bp = gatt.parse_blood_pressure(payload)
                self._emit({**bp, "ts": time.time(), "source": "ble", "device": SIM_ADDRESS, "simulated": True})
            t += 1
            await asyncio.sleep(1.0)
