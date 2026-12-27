"""Frame container, raw recording and playback."""
import json
import queue
import struct
import threading
import time
from pathlib import Path

import numpy as np
import zstandard

from .camera import DH, DW, CamModel

MAX_CAMS = 8                                 # software limit; USB bandwidth is usually reached earlier
HEAD = struct.Struct("<4sBxxxdIII")          # magic, cam, time, jpeg bytes, depth bytes, extra bytes


class Frame:
    """One colour picture with the depth picture closest in time, exactly as the sensor sent them (mirrored)."""
    __slots__ = ("cam", "t", "jpeg", "depth_raw", "extra")

    def __init__(self, cam, t, jpeg, depth_raw, extra=b""):
        self.cam, self.t, self.jpeg, self.depth_raw, self.extra = cam, t, jpeg, depth_raw, extra

    @property
    def depth(self):
        return np.ascontiguousarray(self.depth_raw[:, ::-1])


class RemoteFrame(Frame):
    """Preview frame from a sub PC: shown and tracked live, but recorded on the sub PC itself."""
    __slots__ = ()


class Recorder:
    """Writes frames from all cameras into one folder; compression runs off the capture threads."""

    def __init__(self, folder, cams, serials, kind="kinect"):
        self.dir = Path(folder)
        self.dir.mkdir(parents=True, exist_ok=False)
        self.meta = {"version": 1, "kind": kind, "serials": serials, "cams": [c.to_dict() for c in cams],
                     "created": time.strftime("%Y-%m-%d %H:%M:%S")}
        (self.dir / "take.json").write_text(json.dumps(self.meta, indent=1), encoding="utf-8")
        self.q = [queue.Queue(maxsize=120) for _ in cams]
        self.count = [0] * len(cams)
        self.lost = 0
        self.bytes = 0
        self.error = None
        self.th = [threading.Thread(target=self._run, args=(i,), daemon=True) for i in range(len(cams))]
        for t in self.th:
            t.start()

    def add(self, f):
        try:
            self.q[f.cam].put_nowait(f)
        except queue.Full:
            self.lost += 1

    def _run(self, i):
        z = zstandard.ZstdCompressor(level=1)
        try:
            with open(self.dir / f"cam{i}.bin", "wb", buffering=1 << 20) as fh:
                while True:
                    f = self.q[i].get()
                    if f is None:
                        break
                    d = z.compress(f.depth_raw.tobytes())
                    fh.write(HEAD.pack(b"KFRM", i, f.t, len(f.jpeg), len(d), len(f.extra)))
                    fh.write(f.jpeg)
                    fh.write(d)
                    fh.write(f.extra)
                    self.count[i] += 1
                    self.bytes += HEAD.size + len(f.jpeg) + len(d) + len(f.extra)
        except OSError as e:
            self.error = str(e)
            while self.q[i].get() is not None:
                pass

    def close(self):
        for q in self.q:
            q.put(None)
        for t in self.th:
            t.join()


class Take:
    """Random access to a recording."""

    def __init__(self, folder):
        self.dir = Path(folder)
        self.meta = json.loads((self.dir / "take.json").read_text(encoding="utf-8"))
        self.cams = [CamModel(c["color"], c["ir"]) for c in self.meta["cams"]]
        self.index = []
        for i in range(len(self.cams)):
            idx = []
            p = self.dir / f"cam{i}.bin"
            size = p.stat().st_size if p.exists() else 0
            if size:
                with open(p, "rb") as fh:
                    pos = 0
                    while pos + HEAD.size <= size:
                        fh.seek(pos)
                        m, _, t, a, b, c = HEAD.unpack(fh.read(HEAD.size))
                        end = pos + HEAD.size + a + b + c
                        if m != b"KFRM" or end > size:
                            break                       # truncated tail (e.g. power loss)
                        idx.append((t, pos, a, b, c))
                        pos = end
            self.index.append(idx)
        self._fh = {}

    @property
    def kind(self):
        return self.meta.get("kind", "kinect")

    def times(self, cam):
        return np.array([e[0] for e in self.index[cam]])

    @property
    def span(self):
        a = [i for i in self.index if i]
        if not a:
            return 0., 0.
        return max(i[0][0] for i in a), min(i[-1][0] for i in a)

    def read(self, cam, k, want_depth=True):
        t, pos, a, b, c = self.index[cam][k]
        key = (threading.get_ident(), cam)
        fh = self._fh.get(key)
        if fh is None:
            fh = self._fh[key] = open(self.dir / f"cam{cam}.bin", "rb")
        fh.seek(pos + HEAD.size)
        buf = fh.read(a + b + c)
        d = None
        if want_depth:
            d = np.frombuffer(zstandard.ZstdDecompressor().decompress(buf[a:a + b], max_output_size=DW * DH * 2),
                              np.uint16).reshape(DH, DW)
        return Frame(cam, t, buf[:a], d, buf[a + b:])

    def close(self):
        for f in self._fh.values():
            f.close()
        self._fh = {}
