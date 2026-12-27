"""Microphone input through the Windows multimedia API (winmm), so nothing extra has to be installed.

Mic(device, on_samples) calls on_samples(mono float32 array, perf_counter time of the first sample) from its own
thread, roughly every 30 ms.  A Recording writes the same samples to a WAV file next to a take."""
import ctypes
import json
import os
import threading
import time
import wave
from ctypes import wintypes

import numpy as np

RATE = 16000
CHUNK = 480                                              # 30 ms at 16 kHz
WAVE_MAPPER = 0xFFFFFFFF
WHDR_DONE = 1


class WAVEFORMATEX(ctypes.Structure):
    _layout_ = "ms"                                      # Windows layout (Python 3.14+ wants it said; older ignore it)
    _pack_ = 1
    _fields_ = [("wFormatTag", wintypes.WORD), ("nChannels", wintypes.WORD), ("nSamplesPerSec", wintypes.DWORD),
                ("nAvgBytesPerSec", wintypes.DWORD), ("nBlockAlign", wintypes.WORD), ("wBitsPerSample", wintypes.WORD),
                ("cbSize", wintypes.WORD)]


class WAVEHDR(ctypes.Structure):
    pass


WAVEHDR._fields_ = [("lpData", ctypes.c_void_p), ("dwBufferLength", wintypes.DWORD), ("dwBytesRecorded", wintypes.DWORD),
                    ("dwUser", ctypes.c_size_t), ("dwFlags", wintypes.DWORD), ("dwLoops", wintypes.DWORD),
                    ("lpNext", ctypes.POINTER(WAVEHDR)), ("reserved", ctypes.c_size_t)]


class WAVEINCAPSW(ctypes.Structure):
    _fields_ = [("wMid", wintypes.WORD), ("wPid", wintypes.WORD), ("vDriverVersion", wintypes.UINT),
                ("szPname", wintypes.WCHAR * 32), ("dwFormats", wintypes.DWORD), ("wChannels", wintypes.WORD),
                ("wReserved1", wintypes.WORD)]


def _winmm():
    if os.name != "nt":
        return None
    try:
        return ctypes.WinDLL("winmm")
    except OSError:
        return None


def devices():
    """[(device id, name)] of the microphones; WAVE_MAPPER is the Windows default."""
    w = _winmm()
    if w is None:
        return []
    out = []
    for i in range(w.waveInGetNumDevs()):
        caps = WAVEINCAPSW()
        if w.waveInGetDevCapsW(ctypes.c_size_t(i), ctypes.byref(caps), ctypes.sizeof(caps)) == 0:
            out.append((i, caps.szPname))
    return out


class Mic:
    """Captures 16 kHz mono 16-bit audio from one device until close()."""

    def __init__(self, device, on_samples, nbuf=8):
        self.w = _winmm()
        if self.w is None:
            raise RuntimeError("winmm")
        self.on = on_samples
        fmt = WAVEFORMATEX(1, 1, RATE, RATE * 2, 2, 16, 0)
        self.h = wintypes.HANDLE()
        dev = WAVE_MAPPER if device is None or device < 0 else int(device)
        r = self.w.waveInOpen(ctypes.byref(self.h), ctypes.c_uint(dev), ctypes.byref(fmt), ctypes.c_size_t(0),
                              ctypes.c_size_t(0), wintypes.DWORD(0))
        if r != 0:
            raise RuntimeError(f"waveInOpen {r}")
        self.bufs = [ctypes.create_string_buffer(CHUNK * 2) for _ in range(nbuf)]
        self.hdrs = [WAVEHDR() for _ in range(nbuf)]
        for b, h in zip(self.bufs, self.hdrs):
            h.lpData = ctypes.cast(b, ctypes.c_void_p)
            h.dwBufferLength = CHUNK * 2
            self.w.waveInPrepareHeader(self.h, ctypes.byref(h), ctypes.sizeof(h))
            self.w.waveInAddBuffer(self.h, ctypes.byref(h), ctypes.sizeof(h))
        self.stop = False
        self.got = 0                                      # samples delivered so far
        self.t0 = None                                    # perf_counter time of sample 0
        self.w.waveInStart(self.h)
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def _run(self):
        i = 0
        n = len(self.hdrs)
        while not self.stop:
            h = self.hdrs[i]
            if not h.dwFlags & WHDR_DONE:
                time.sleep(.004)
                continue
            now = time.perf_counter()
            k = h.dwBytesRecorded // 2
            x = np.frombuffer(ctypes.string_at(h.lpData, k * 2), "<i2").astype(np.float32) / 32768
            if self.t0 is None:
                self.t0 = now - k / RATE
            # keep the clock honest: the buffer just finished, so its last sample is about "now"
            t = self.t0 + self.got / RATE
            drift = (now - k / RATE) - t
            if abs(drift) > .25:                          # lost buffers (a stall): re-anchor
                self.t0 += drift
                t = self.t0 + self.got / RATE
            self.got += k
            try:
                self.on(x, t)
            except Exception:
                pass
            h.dwFlags &= ~WHDR_DONE
            self.w.waveInAddBuffer(self.h, ctypes.byref(h), ctypes.sizeof(h))
            i = (i + 1) % n

    def close(self):
        self.stop = True
        self.th.join(1)
        try:
            self.w.waveInReset(self.h)
            for h in self.hdrs:
                self.w.waveInUnprepareHeader(self.h, ctypes.byref(h), ctypes.sizeof(h))
            self.w.waveInClose(self.h)
        except Exception:
            pass


class Recording:
    """voice.wav + voice.json (time of the first sample, on the same clock as the camera frames)."""

    def __init__(self, folder):
        self.dir = folder
        self.wf = wave.open(str(folder / "voice.wav"), "wb")
        self.wf.setnchannels(1)
        self.wf.setsampwidth(2)
        self.wf.setframerate(RATE)
        self.t0 = None
        self.n = 0
        self.lock = threading.Lock()

    def add(self, x, t):
        with self.lock:
            if self.wf is None:
                return
            if self.t0 is None:
                self.t0 = t
            gap = int(round((t - self.t0) * RATE)) - self.n
            if gap > 0:                                   # keep the file in step with the clock
                self.wf.writeframes(np.zeros(gap, "<i2").tobytes())
                self.n += gap
            self.wf.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
            self.n += len(x)

    def close(self):
        with self.lock:
            if self.wf is None:
                return
            self.wf.close()
            self.wf = None
            if self.t0 is not None:
                (self.dir / "voice.json").write_text(json.dumps({"t0": self.t0, "rate": RATE}), encoding="utf-8")
            else:
                (self.dir / "voice.wav").unlink(missing_ok=True)
