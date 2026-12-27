"""Live capture from several Kinect v2 through k2bridge.dll (libfreenect2 + libusb/UsbDk)."""
import ctypes as C
import os
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np

from .camera import DH, DW, CamModel
from .i18n import T
from .frames import MAX_CAMS, Frame


class KinectError(Exception):
    pass


_lib = None
_gpu = False


def _load():
    """GPU (OpenCL) build first; without an OpenCL driver fall back to the CPU build."""
    global _lib, _gpu
    if _lib is not None:
        return _lib
    if os.name != "nt":
        raise KinectError(T("Kinectの取り込みはWindowsでのみ動作します。"))
    err = []
    for name, gpu in (("k2bridge.dll", True), ("k2bridge_cpu.dll", False)):
        try:
            d = C.CDLL(str(Path(__file__).parent / "bin" / name))
        except OSError as e:
            err.append(f"{name}: {e}")
            continue
        d.kb_serial.argtypes = [C.c_int, C.c_char_p, C.c_int]
        d.kb_open.argtypes = [C.c_char_p, C.c_int, C.c_float, C.c_float]
        d.kb_open.restype = C.c_void_p
        d.kb_start.argtypes = [C.c_void_p]
        d.kb_params.argtypes = [C.c_void_p, C.POINTER(C.c_float), C.POINTER(C.c_float)]
        d.kb_params.restype = None
        d.kb_exposure.argtypes = [C.c_void_p, C.c_float]
        d.kb_exposure.restype = None
        d.kb_read.argtypes = [C.c_void_p, C.c_int, C.c_void_p, C.c_int, C.POINTER(C.c_int), C.POINTER(C.c_int64),
                              C.POINTER(C.c_uint32), C.POINTER(C.c_uint32), C.POINTER(C.c_float)]
        d.kb_dropped.argtypes = [C.c_void_p]
        d.kb_dropped.restype = C.c_uint32
        d.kb_close.argtypes = [C.c_void_p]
        d.kb_close.restype = None
        d.kb_shutdown.restype = None
        d.kb_log.argtypes = [C.c_char_p, C.c_int]
        d.kb_init()
        _lib, _gpu = d, gpu
        return d
    raise KinectError(T("k2bridge.dll を読み込めません。\n") + "\n".join(err))


def drain_log():
    out = []
    if _lib is not None:
        b = C.create_string_buffer(600)
        while _lib.kb_log(b, 600) > 0:
            out.append(b.value.decode("utf-8", "replace"))
    return out


def list_serials():
    d = _load()
    n = d.kb_enumerate()
    out = []
    for i in range(max(n, 0)):
        b = C.create_string_buffer(64)
        if d.kb_serial(i, b, 64) == 0:
            out.append(b.value.decode())
    return sorted(out)                                   # stable camera numbers between runs


class _Clock:
    """Sensor ticks -> PC time. The smallest recent delay is the one without USB/scheduler jitter."""

    def __init__(self):
        self.off = deque(maxlen=300)
        self.base = None
        self.last = None

    def __call__(self, ticks, host):
        s = ticks * 0.000125
        if self.last is not None and abs(s - self.last) > 5:   # sensor restarted / counter wrapped
            self.off.clear()
        self.last = s
        self.off.append(host - s)
        return s + min(self.off)


class KinectRig:
    """Opens every connected sensor. `on_frame(Frame)` is called from one thread per sensor."""
    kind = "kinect"

    def __init__(self, on_frame, max_cams=MAX_CAMS, exposure_ms=16.0, status=None, min_m=0.5, max_m=5.5):
        self.on_frame = on_frame
        self.lib = _load()
        self.gpu = _gpu
        self.h, self.serials, self.cams, self.failed = [], [], [], []
        self.stop = False
        self.exp, self.min_m, self.max_m = exposure_ms, min_m, max_m
        self.usb = threading.Lock()                        # open / close / enumerate one at a time
        say = status or (lambda s: None)
        ser = list_serials()
        if not ser:
            raise KinectError(T("Kinect v2が見つかりません。"))
        self.found = len(ser)
        for i, s in enumerate(ser):
            if len(self.h) >= max_cams:                    # enough; a sensor that fails is replaced by the next one
                break
            say(T("Kinect {v0}/{v1} ({s}) を起動しています…", v0=i + 1, v1=len(ser), s=s))
            h = None
            for attempt in range(3):
                h = self.lib.kb_open(s.encode(), 1 if self.gpu else 0, min_m, max_m)
                if h and self.lib.kb_start(h) == 0:
                    break
                if h:
                    self.lib.kb_close(h)
                h = None
                time.sleep(1.5)
                self.lib.kb_enumerate()
            if not h:
                self.failed.append(s)
                continue
            c, ir = (C.c_float * 26)(), (C.c_float * 9)()
            self.lib.kb_params(h, c, ir)
            self.lib.kb_exposure(h, exposure_ms)
            self.h.append(h)
            self.serials.append(s)
            self.cams.append(CamModel(list(c), list(ir)))
        if not self.h:
            raise KinectError(T("Kinectは見つかりましたが、起動できませんでした。"))
        n = len(self.h)
        self.seen = [time.perf_counter()] * n
        self.state = [""] * n                              # shown on the camera picture
        self.breaks = [0] * n
        self.events = []
        self.th = [threading.Thread(target=self._run, args=(i,), daemon=True) for i in range(len(self.h))]
        for t in self.th:
            t.start()

    def set_exposure(self, ms):
        self.exp = float(ms)
        if self.usb.acquire(timeout=.2):                   # a sensor being reconnected picks up self.exp itself
            try:
                for h in self.h:
                    if h:
                        self.lib.kb_exposure(h, self.exp)
            finally:
                self.usb.release()

    def _event(self, i, s):
        self.events.append(time.strftime("%H:%M:%S ") + f"カメラ{i + 1} ({self.serials[i]}): {s}")

    def _run(self, i):
        """Capture until the stream stalls, then reconnect the same sensor, for as long as the rig is open."""
        try:
            while not self.stop:
                self._capture(i)
                if not self.stop:
                    self._reconnect(i)
        except Exception as e:
            self.state[i] = T("停止しました")
            self._event(i, f"取り込みスレッドのエラー {e!r}")

    def _reconnect(self, i):
        t0 = time.perf_counter()
        self.breaks[i] += 1
        self.state[i] = T("切断: 再接続中")
        self._event(i, "映像が途絶えたため再接続します")
        with self.usb:
            h, self.h[i] = self.h[i], None
            if h:
                self.lib.kb_close(h)
        wait = 1.0
        while not self.stop:
            time.sleep(wait)
            with self.usb:
                if self.stop:
                    return
                h = None
                if self.serials[i] in list_serials():
                    h = self.lib.kb_open(self.serials[i].encode(), 1 if self.gpu else 0, self.min_m, self.max_m)
                    if h and self.lib.kb_start(h) != 0:
                        self.lib.kb_close(h)
                        h = None
                if h:
                    self.lib.kb_exposure(h, self.exp)
                    self.h[i] = h
                    self.state[i] = ""
                    self._event(i, f"再接続しました({time.perf_counter() - t0:.1f}秒)")
                    return
            wait = min(wait * 1.4, 4.0)

    def _capture(self, i):
        h = self.h[i]
        alive = time.perf_counter() + 2.0                  # grace period for the first pictures
        cap = 4 << 20
        buf = C.create_string_buffer(cap)
        ty, host, dts, seq, ex = C.c_int(), C.c_int64(), C.c_uint32(), C.c_uint32(), C.c_float()
        ck = (_Clock(), _Clock())
        depth, pend = deque(maxlen=8), deque()
        # host_us is steady_clock; shift to time.perf_counter so that all threads and the UI share a clock
        shift = time.perf_counter() - self.lib_now()
        while not self.stop:
            n = self.lib.kb_read(h, 100, buf, cap, C.byref(ty), C.byref(host), C.byref(dts), C.byref(seq), C.byref(ex))
            if n <= 0:
                if time.perf_counter() - alive > 2.0:
                    return                                  # nothing for 2 s: the sensor is gone
                continue
            if ty.value == 0:
                alive = max(alive, time.perf_counter())
            elif time.perf_counter() - alive > 5.0:
                return                                      # depth still runs but colour has died
            hs = host.value * 1e-6 + shift
            t = ck[ty.value](dts.value, hs)
            data = C.string_at(buf, n)
            if ty.value == 1:
                if n == DW * DH * 2:
                    depth.append((t, np.frombuffer(data, np.uint16).reshape(DH, DW)))
            else:
                pend.append((t, hs, data))
            while pend and depth:
                tc, hc, j = pend[0]
                if depth[-1][0] < tc - .004 and time.perf_counter() - hc < .06:
                    break                               # the matching depth picture is still on its way
                d = min(depth, key=lambda e: abs(e[0] - tc))[1]
                pend.popleft()
                self.seen[i] = time.perf_counter()
                self.on_frame(Frame(i, tc, j, d))

    def lib_now(self):
        self.lib.kb_now_us.restype = C.c_int64
        return self.lib.kb_now_us() * 1e-6

    def dropped(self):
        return [int(self.lib.kb_dropped(h)) if h else 0 for h in self.h]

    def close(self):
        self.stop = True
        for i, t in enumerate(self.th):
            t.join(20)                                      # a reconnect in progress may take a while
            if not t.is_alive() and self.h[i]:
                self.lib.kb_close(self.h[i])
                self.h[i] = None
