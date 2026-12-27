"""Several PCs working together.

A sub PC records its own Kinects at full quality on its own disk and streams a light preview
(960x540 JPEG + half-resolution depth) to the main PC.  After a recording the main PC pulls the
full files.  Every network path between the two PCs (wired LAN, Wi-Fi, a direct cable) is
measured; the fastest one carries the data and another takes over when it fails.
"""
import ipaddress
import json
import os
import shutil
import socket
import struct
import subprocess
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import zstandard

from . import __version__
from .camera import DH, DW, CamModel
from .frames import HEAD, Recorder, RemoteFrame
from .i18n import T

PORT_UDP, PORT_TCP = 39600, 39601
MAGIC = b"MKM1"
MSG = struct.Struct("<BI")
HELLO, FRAME, PING, PONG, CMD, STATUS, FILE, DATA, END = range(1, 10)
FR = struct.Struct("<BdIII")                               # cam, sub time, jpeg, depth, extra
CHUNK = 1 << 20
SKEW = float(os.environ.get("MKM_CLOCK_SKEW") or 0)        # tests: pretend the sub PC clock is off


def sub_clock():
    return time.perf_counter() + SKEW


# ------------------------------------------------------------------ framing
def _recv_exact(sock, n):
    buf = bytearray(n)
    view, got = memoryview(buf), 0
    while got < n:
        k = sock.recv_into(view[got:], n - got)
        if not k:
            raise ConnectionError("closed")
        got += k
    return bytes(buf)


def recv(sock):
    typ, n = MSG.unpack(_recv_exact(sock, MSG.size))
    return typ, _recv_exact(sock, n) if n else b""


def _env_map(name):
    """MKM_THROTTLE="127.0.0.2=3000000" style test settings."""
    out = {}
    for x in (os.environ.get(name) or "").split(","):
        if "=" in x:
            k, v = x.split("=", 1)
            out[k.strip()] = v.strip()
    return out


class Link:
    """A socket with a write lock (and the test-only throttle of a slow Wi-Fi)."""

    def __init__(self, sock):
        self.sock = sock
        self.lock = threading.Lock()
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        try:
            local = sock.getsockname()[0]
        except OSError:
            local = ""
        self.rate = float(_env_map("MKM_THROTTLE").get(local, 0))
        self.t_free = 0.

    def send(self, typ, *parts):
        n = sum(len(p) for p in parts)
        with self.lock:
            if self.rate:
                now = time.perf_counter()
                self.t_free = max(self.t_free, now) + (n + 5) / self.rate
                if self.t_free > now:
                    time.sleep(self.t_free - now)
            self.sock.sendall(MSG.pack(typ, n))
            for p in parts:
                self.sock.sendall(p)

    def json(self, typ, obj):
        self.send(typ, json.dumps(obj).encode())

    def close(self):
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.sock.close()


def _connect(ip, role, timeout=2.5, **kw):
    s = socket.create_connection((ip, PORT_TCP), timeout=timeout)
    s.settimeout(timeout)
    k = Link(s)
    k.json(CMD, dict(role=role, **kw))
    return k


# ------------------------------------------------------------------ network adapters
_IF = None
_PS = r"""
$ErrorActionPreference='SilentlyContinue'
[Console]::OutputEncoding=[Text.Encoding]::UTF8
$o=@()
foreach($a in Get-NetIPAddress -AddressFamily IPv4){
  if($a.IPAddress -like '127.*'){continue}
  $n=Get-NetAdapter -InterfaceIndex $a.InterfaceIndex
  if($n -and $n.Status -ne 'Up'){continue}
  $o+=[pscustomobject]@{ip=$a.IPAddress;prefix=[int]$a.PrefixLength;name="$($a.InterfaceAlias)";media="$($n.PhysicalMediaType)";desc="$($n.InterfaceDescription)"}
}
ConvertTo-Json -Compress -InputObject @($o)
"""


def interfaces(refresh=False):
    """This PC's IPv4 addresses: [{ip, prefix, name, media}] (media: wired / wifi / "")."""
    global _IF
    if _IF is not None and not refresh:
        return _IF
    fake = os.environ.get("MKM_FAKE_IPS")
    out = []
    if fake:
        for x in fake.split(","):
            ip, m = x.split("=")
            out.append(dict(ip=ip, prefix=8, name=m, media=m))
    elif os.name == "nt":
        try:
            import base64
            r = subprocess.run(["powershell", "-NoProfile", "-EncodedCommand", base64.b64encode(_PS.encode("utf-16-le")).decode()],
                               capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=20,
                               creationflags=0x08000000)
            for a in json.loads(r.stdout.strip().splitlines()[-1]):
                m = (a.get("media") or "") + " " + (a.get("desc") or "")
                kind = "wifi" if ("802.11" in m or "Wireless" in m or "Wi-Fi" in m) else "wired" if "802.3" in m else ""
                virtual = any(w in m for w in ("VirtualBox", "Hyper-V", "VMware", "Virtual", "TAP-", "WireGuard"))
                out.append(dict(ip=a["ip"], prefix=int(a.get("prefix") or 24), name=a.get("name") or "",
                                media="" if virtual else kind, virtual=virtual))
        except Exception:
            out = []
    if not out:
        ips = set()
        try:
            for a in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
                ips.add(a[4][0])
        except OSError:
            pass
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect(("10.255.255.255", 1))                 # no packet is sent
            ips.add(s.getsockname()[0])
            s.close()
        except OSError:
            pass
        out = [dict(ip=i, prefix=24, name="", media="") for i in sorted(ips) if not i.startswith("127.")]
    _IF = out
    return out


def _net(a):
    return ipaddress.ip_network(f"{a['ip']}/{a['prefix']}", strict=False)


def _label(media):
    return {"wired": T("有線LAN"), "wifi": T("Wi-Fi")}.get(media, T("ネットワーク"))


# ------------------------------------------------------------------ discovery
def discover(extra=(), timeout=1.6):
    """Sub PCs on every network this PC is on. {id: info} with info["reached"] = addresses that answered."""
    mine = interfaces()
    own = {a["ip"] for a in mine}
    targets = set(x.strip() for x in extra if x.strip()) | {"255.255.255.255"}
    for a in mine:
        n = _net(a)
        if n.prefixlen < 31:
            targets.add(str(n.broadcast_address))
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
    s.bind(("", 0))
    s.settimeout(.1)
    found = {}
    end = time.time() + timeout
    k = 0
    while time.time() < end:
        if k < 3 and time.time() > end - timeout + k * timeout / 3:
            k += 1
            for t in targets:
                try:
                    s.sendto(MAGIC + b"?", (t, PORT_UDP))
                except OSError:
                    pass
        try:
            d, (ip, _) = s.recvfrom(65535)
        except (socket.timeout, OSError):
            continue
        if not d.startswith(MAGIC + b"!"):
            continue
        try:
            info = json.loads(d[5:].decode())
        except ValueError:
            continue
        if ip in own and not os.environ.get("MKM_FAKE_IPS"):
            continue                                         # our own answer
        f = found.setdefault(info["id"], info)
        f.setdefault("reached", set()).add(ip)
    s.close()
    return found


# ------------------------------------------------------------------ sub PC
def _preview(f):
    """Light version of one frame for the live view: half-size JPEG and half-resolution depth."""
    img = cv2.imdecode(np.frombuffer(f.jpeg, np.uint8), cv2.IMREAD_REDUCED_COLOR_2)
    j = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 72])[1].tobytes() if img is not None else b""
    d = f.depth_raw[::2, ::2].astype(np.int32)
    d = np.diff(d, axis=1, prepend=0).astype("<i2")          # neighbours differ little: compresses well
    return j, zstandard.ZstdCompressor(level=1).compress(d.tobytes())


def _unpreview(z):
    d = np.frombuffer(zstandard.ZstdDecompressor().decompress(z, max_output_size=DW * DH), "<i2").reshape(DH // 2, DW // 2)
    d = np.cumsum(d, axis=1, dtype=np.int32).astype(np.uint16)
    return np.repeat(np.repeat(d, 2, 0), 2, 1)


class SubServer:
    """Runs on the sub PC next to a Live object without pose estimation."""

    def __init__(self, data, sid, name=None):
        self.dir = Path(data) / "sub_takes"
        self.id, self.name = sid, name or socket.gethostname()
        self.live = None
        self.slots, self.sent = {}, {}
        self.ev = threading.Event()
        self.conn, self.main, self.since = None, None, 0.
        self.rec, self.rec_id, self.stopped = None, None, {}
        self.last_main = time.perf_counter()
        self.stop = False
        self.t0 = time.perf_counter()
        self.error = None
        self.tcp = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.tcp.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.udp.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            self.tcp.bind(("", PORT_TCP))
            self.tcp.listen(8)
            self.udp.bind(("", PORT_UDP))
        except OSError as e:
            self.tcp.close()
            self.udp.close()
            raise OSError(T("ポート{p}を使えません。MultiKinectMocapが2つ起動していないか確認してください。", p=PORT_TCP)) from e
        self.tcp.settimeout(.5)
        self.udp.settimeout(.5)

    def attach(self, live):
        self.live = live
        self.rate = [0.] * len(live.rig.cams)
        for f in (self._udp_loop, self._accept_loop, self._status_loop):
            threading.Thread(target=f, daemon=True).start()

    def push(self, f):
        self.slots[f.cam] = f
        self.ev.set()

    def hello(self):
        r = self.live.rig
        return dict(id=self.id, name=self.name, version=__version__, kind=r.kind, serials=r.serials,
                    cams=[c.to_dict() for c in r.cams], ips=[dict(ip=a["ip"], media=a["media"]) for a in interfaces()])

    def _killed(self, ip):
        """Test hook: MKM_KILL="127.0.0.1=20-40" cuts that path from 20 s to 40 s after start."""
        w = _env_map("MKM_KILL").get(ip)
        if not w:
            return False
        a, b = map(float, w.split("-"))
        return a <= time.perf_counter() - self.t0 < b

    def _udp_loop(self):
        while not self.stop:
            try:
                d, addr = self.udp.recvfrom(1024)
            except (socket.timeout, OSError):
                continue
            if d == MAGIC + b"?":
                h = self.hello()
                h.pop("cams")
                try:
                    self.udp.sendto(MAGIC + b"!" + json.dumps(h).encode(), addr)
                except OSError:
                    pass

    def _accept_loop(self):
        while not self.stop:
            try:
                s, addr = self.tcp.accept()
            except (socket.timeout, OSError):
                continue
            if self._killed(s.getsockname()[0]):
                s.close()
                continue
            threading.Thread(target=self._serve, args=(s,), daemon=True).start()

    def _serve(self, s):
        k = None
        try:
            s.settimeout(10)
            k = Link(s)
            typ, p = recv(s)
            req = json.loads(p.decode())
            role = req.get("role")
            if role == "live":
                self._serve_live(k, req)
            elif role == "clock":
                while not self.stop:
                    typ, p = recv(s)
                    if typ == PING:
                        k.send(PONG, p + struct.pack("<d", sub_clock()))
            elif role == "probe":
                n = min(int(req.get("bytes", 0)), 64 << 20)
                z = bytes(min(n, CHUNK))
                while n > 0:
                    k.send(DATA, z[:min(n, CHUNK)])
                    n -= CHUNK
                k.json(END, {})
            elif role == "pull":
                self._serve_pull(k, str(req.get("take", "")))
        except (OSError, ValueError, ConnectionError):
            pass
        finally:
            if k is not None and k is not self.conn:
                k.close()

    def _serve_live(self, k, req):
        old, self.conn = self.conn, k
        if old:
            old.close()                                     # the main PC came back on another path
        local = k.sock.getsockname()[0]
        media = next((a["media"] for a in interfaces() if a["ip"] == local), "")
        self.main = dict(name=req.get("name", "?"), link=media, ip=k.sock.getpeername()[0])
        self.since = self.last_main = time.perf_counter()
        k.json(HELLO, self.hello())
        threading.Thread(target=self._send_loop, args=(k,), daemon=True).start()
        k.sock.settimeout(5)
        try:
            while not self.stop and self.conn is k:
                try:
                    typ, p = recv(k.sock)
                except socket.timeout:
                    if self.conn is k and time.perf_counter() - self.last_main > 6:
                        break
                    continue
                self.last_main = time.perf_counter()
                if typ == CMD:
                    self._command(k, json.loads(p.decode()))
        finally:
            if self.conn is k:
                self.conn, self.main = None, None
            k.close()

    def _command(self, k, c):
        r = self.live.rig
        if "exposure" in c:
            r.set_exposure(float(c["exposure"]))
        if "record" in c:
            self._start_rec(str(c["record"]))
        if "stop" in c:
            self._stop_rec(str(c["stop"]))
        if "delete" in c:
            d = self.dir / Path(str(c["delete"])).name
            if d.parent == self.dir and d.exists():
                shutil.rmtree(d, ignore_errors=True)
        self._status(k)

    def _start_rec(self, rid):
        if self.rec_id == rid:
            return
        if self.rec_id:
            self._stop_rec(self.rec_id)
        d = self.dir / Path(rid).name
        if d.exists():
            shutil.rmtree(d, ignore_errors=True)            # an earlier attempt of the same take
        self.dir.mkdir(parents=True, exist_ok=True)
        r = self.live.rig
        self.rec = Recorder(d, r.cams, r.serials, r.kind)
        self.rec_id = rid
        self.live.record(self.rec)

    def _stop_rec(self, rid):
        if self.rec_id != rid:
            return
        rec, self.rec, self.rec_id = self.rec, None, None
        self.live.stop_record()
        self.stopped[rid] = dict(frames=list(rec.count), lost=rec.lost, error=rec.error)

    def _status(self, k):
        r = self.live.rig
        now = time.perf_counter()
        k.json(STATUS, dict(ok=[now - x < 1.0 for x in r.seen], breaks=list(r.breaks),
                            state=["reconnect" if s else "" for s in r.state], rec=self.rec_id, stopped=self.stopped,
                            fps=[round(self.live.fps_cam[i].fps, 1) for i in range(len(r.cams))]))

    def _status_loop(self):
        while not self.stop:
            time.sleep(.5)
            k = self.conn
            if k and self._killed(k.sock.getsockname()[0]):
                k.close()
                continue
            try:
                if k:
                    self._status(k)
            except OSError:
                pass
            if self.rec_id and time.perf_counter() - self.last_main > 120:
                self._stop_rec(self.rec_id)                 # main PC gone for good: protect the disk

    def _send_loop(self, k):
        last = {}
        while not self.stop and self.conn is k:
            if not self.ev.wait(.3):
                continue
            self.ev.clear()
            for c, f in list(self.slots.items()):
                if f is None or last.get(c) is f:
                    continue
                last[c] = f
                j, d = _preview(f)
                try:
                    k.send(FRAME, FR.pack(c, f.t, len(j), len(d), len(f.extra)), j, d, f.extra)
                except OSError:
                    return
                self.sent[c] = time.perf_counter()

    def _serve_pull(self, k, rid):
        d = self.dir / Path(rid).name
        files = sorted(d.glob("cam*.bin")) if d.is_dir() and rid != self.rec_id else []
        if not files:
            k.json(END, dict(error="missing"))
            return
        k.json(FILE, dict(files=[[int(f.stem[3:]), f.stat().st_size] for f in files]))
        for f in files:
            with open(f, "rb") as fh:
                while True:
                    b = fh.read(CHUNK)
                    if not b:
                        break
                    k.send(DATA, struct.pack("<B", int(f.stem[3:])), b)
        k.json(END, dict(done=True))

    def status_text(self):
        m = self.main
        if not m:
            ips = ", ".join(a["ip"] for a in interfaces() if not a.get("virtual"))
            return T("メインPCからの接続を待っています。\nこのPCの名前: {name}\nIPアドレス: {ips}", name=self.name, ips=ips)
        fps = [self.live.fps_cam[i].fps for i in range(len(self.live.rig.cams))]
        t = T("メインPC「{name}」に接続中({link})", name=m["name"], link=_label(m["link"]))
        t += "\n" + T("送信 {fps} fps", fps=" / ".join(f"{x:.0f}" for x in fps))
        if self.rec_id:
            t += "\n" + T("録画中(このPCに保存)")
        return t

    def close(self):
        self.stop = True
        if self.conn:
            self.conn.close()
        if self.rec_id:
            self._stop_rec(self.rec_id)
        self.tcp.close()
        self.udp.close()


# ------------------------------------------------------------------ main PC side
class Clock:
    """Offset between the sub PC clock and ours from ping round trips (sub = main + offset)."""

    def __init__(self):
        self.s = deque(maxlen=6000)

    def add(self, t0, t1, t3):
        self.s.append(((t0 + t3) / 2, t1 - (t0 + t3) / 2, t3 - t0))

    def ready(self):
        return len(self.s) >= 3

    def now(self):
        r = list(self.s)[-40:]
        m = min(x[2] for x in r)
        return float(np.median([x[1] for x in r if x[2] <= m * 1.5 + .0005]))

    def fit(self, a, b):
        """(c0, c1, ref): offset at main time t is c0 + c1 * (t - ref), from the samples around [a, b]."""
        r = [x for x in self.s if a - 15 <= x[0] <= b + 15] or list(self.s)
        pts = {}
        for x in r:                                          # the quickest round trip of every 5 s
            k = int(x[0] // 5)
            if k not in pts or x[2] < pts[k][2]:
                pts[k] = x
        p = np.array(sorted(pts.values()))
        if len(p) >= 4 and p[-1, 0] - p[0, 0] > 20:
            c1, c0 = np.polyfit(p[:, 0] - a, p[:, 1], 1)
            return [float(c0), float(c1), float(a)]
        return [float(np.median(p[:, 1])), 0., float(a)]


def to_main(fit, ts):
    c0, c1, ref = fit
    tm = ts - c0
    return ts - (c0 + c1 * (tm - ref))


class RemoteSub:
    """Connection to one sub PC, over the best of its paths."""

    def __init__(self, info, main_name):
        self.id, self.name, self.info = info["id"], info["name"], info
        self.main_name = main_name
        media = {a["ip"]: a.get("media", "") for a in info.get("ips", [])}
        mine = interfaces()
        own = {a["ip"] for a in mine}
        nets = [_net(a) for a in mine]
        # every address of the sub PC on a network we share (a broadcast may only have left by one adapter)
        cand = {ip for ip in media if ip not in own or os.environ.get("MKM_FAKE_IPS")}
        cand = {ip for ip in cand if ip in info.get("reached", ()) or any(ipaddress.ip_address(ip) in n for n in nets)}
        if not media:
            cand = set(info.get("reached", ()))
        self.paths = []
        for ip in sorted(cand):
            m = media.get(ip, "")
            loc = next((a for a in mine if ipaddress.ip_address(ip) in _net(a)), None)
            mm = loc["media"] if loc else ""
            kind = "wifi" if "wifi" in (m, mm) else "wired" if m == mm == "wired" or (m == "wired" and not mm) else m or mm
            self.paths.append(dict(ip=ip, media=kind, speed=0., failed=0.))
        self.cams, self.serials, self.kind = [], [], "kinect"
        self.base, self.on_frame = 0, None
        self.link = self.cur = None
        self.clock = Clock()
        self.stat = {}
        self.stat_t = 0.
        self.want_rec, self.rec_t = None, None
        self.exposure = None
        self.events = []
        self.stop = False
        self.down_since = None

    # ---- paths
    def probe(self, p, nbytes=2 << 20):
        t = time.perf_counter()
        try:
            k = _connect(p["ip"], "probe", 2.0, bytes=nbytes)
            n = 0
            while True:
                typ, d = recv(k.sock)
                if typ == END:
                    break
                n += len(d)
            k.close()
        except (OSError, ConnectionError, ValueError):
            p["failed"] = time.perf_counter()
            return 0.
        p["speed"] = n / max(time.perf_counter() - t, 1e-3) / 1e6
        p["failed"] = 0.
        return p["speed"]

    def ranked(self):
        now = time.perf_counter()
        return sorted(self.paths, key=lambda p: (now - p["failed"] < 8, -p["speed"]))

    def connect(self, timeout=6.):
        """Measures every path, then opens the live connection on the fastest. False when none works."""
        for p in self.paths:
            self.probe(p)
        if not any(p["speed"] for p in self.paths):
            return False
        self.cur = self.ranked()[0]
        try:
            self._open(self.cur)
        except (OSError, ConnectionError, ValueError):
            return False
        for f in (self._live_loop, self._clock_loop, self._upgrade_loop):
            threading.Thread(target=f, daemon=True).start()
        end = time.perf_counter() + timeout
        while not self.clock.ready() and time.perf_counter() < end:
            time.sleep(.05)
        return True

    def _open(self, p):
        k = _connect(p["ip"], "live", 3.0, name=self.main_name)
        typ, d = recv(k.sock)
        h = json.loads(d.decode())
        if typ != HELLO or h["id"] != self.id:
            k.close()
            raise ValueError("not this sub PC")
        if not self.cams:
            self.cams = [CamModel(c["color"], c["ir"]) for c in h["cams"]]
            self.serials, self.kind = list(h["serials"]), h["kind"]
            self.stat = dict(ok=[True] * len(self.cams), breaks=[0] * len(self.cams), state=[""] * len(self.cams))
        k.sock.settimeout(3.0)
        self.link, self.cur = k, p
        if self.exposure is not None:
            k.json(CMD, dict(exposure=self.exposure))
        self._sync_rec()

    @property
    def link_text(self):
        if self.link is None or self.cur is None:
            return T("再接続中")
        return _label(self.cur["media"])

    def _event(self, m):
        self.events.append(time.strftime("%H:%M:%S ") + f"sub {self.name}: {m}")

    # ---- threads
    def _live_loop(self):
        while not self.stop:
            k = self.link
            if k is None:
                for p in self.ranked():
                    if self.stop:
                        return
                    try:
                        self._open(p)
                        self._event(f"connected via {p['ip']} ({p['media'] or 'network'})")
                        self.down_since = None
                        break
                    except (OSError, ConnectionError, ValueError):
                        p["failed"] = time.perf_counter()
                if self.link is None:
                    time.sleep(1.)
                continue
            try:
                typ, d = recv(k.sock)
            except (OSError, ConnectionError):
                if self.link is k:
                    self.cur["failed"] = time.perf_counter() if not self.stop else 0.
                    self._event(f"path {self.cur['ip']} lost")
                    self.link = None
                    self.down_since = self.down_since or time.perf_counter()
                k.close()
                continue
            if typ == FRAME:
                self._frame(d)
            elif typ == STATUS:
                self.stat = json.loads(d.decode())
                self.stat_t = time.perf_counter()
                self._sync_rec()

    def _frame(self, d):
        if self.on_frame is None or not self.clock.ready():
            return
        c, ts, a, b, e = FR.unpack_from(d)
        o = FR.size
        j, z, x = d[o:o + a], d[o + a:o + a + b], d[o + a + b:o + a + b + e]
        if not j:
            return
        self.on_frame(RemoteFrame(self.base + c, ts - self.clock.now(), j, _unpreview(z), x))

    def _clock_loop(self):
        k = None
        while not self.stop:
            p = self.cur
            if k is None or p is None or k.ip != p["ip"]:
                if k:
                    k.close()
                k = None
                if p is None:
                    time.sleep(.3)
                    continue
                try:
                    k = _connect(p["ip"], "clock", 2.0)
                    k.ip = p["ip"]
                except OSError:
                    time.sleep(.5)
                    continue
            try:
                t0 = time.perf_counter()
                k.send(PING, struct.pack("<d", t0))
                typ, d = recv(k.sock)
                t3 = time.perf_counter()
                a, t1 = struct.unpack("<dd", d)
                if a == t0:
                    self.clock.add(t0, t1, t3)
            except (OSError, ConnectionError, struct.error):
                k.close()
                k = None
                continue
            if time.perf_counter() - getattr(self, "_alive", 0) > 1.:
                self._alive = time.perf_counter()
                self._cmd(alive=1)                           # keeps the sub PC from thinking we left
            time.sleep(.05 if len(self.clock.s) < 20 else .3)

    def _upgrade_loop(self):
        """Go back to the faster path (e.g. the cable was plugged in again)."""
        while not self.stop:
            for _ in range(30):
                if self.stop:
                    return
                time.sleep(.5)
            cur = self.cur
            best = max(self.paths, key=lambda p: p["speed"])
            for p in self.paths:
                if p is not cur and (p["failed"] or p is best):
                    self.probe(p, 1 << 20)
            better = max(self.paths, key=lambda p: p["speed"] if not p["failed"] else 0)
            if (self.link is not None and cur is not None and better is not cur and not better["failed"]
                    and better["speed"] > 1.5 * max(cur["speed"], .1)):
                self._event(f"switching to {better['ip']}")
                k, self.link = self.link, None
                k.close()

    # ---- commands
    def _cmd(self, **c):
        k = self.link
        if k is None:
            return False
        try:
            k.json(CMD, c)
            return True
        except OSError:
            return False

    def set_exposure(self, ms):
        self.exposure = float(ms)
        self._cmd(exposure=self.exposure)

    def _sync_rec(self):
        """The sub PC records exactly when we want it to, also after a reconnection."""
        cur = self.stat.get("rec")
        if self.want_rec and cur != self.want_rec and self.want_rec not in self.stat.get("stopped", {}):
            self._cmd(record=self.want_rec)
        elif cur and cur != self.want_rec:
            self._cmd(stop=cur)

    def record(self, rid):
        self.want_rec, self.rec_t = rid, [time.perf_counter(), None]
        self._cmd(record=rid)

    def stop_record(self, rid, timeout=20.):
        """Returns the sub PC's report of the recording, or None when it cannot be reached."""
        self.want_rec = None
        if self.rec_t:
            self.rec_t[1] = time.perf_counter()
        end = time.perf_counter() + timeout
        while time.perf_counter() < end:
            st = self.stat.get("stopped", {})
            if rid in st:
                return st[rid]
            self._cmd(stop=rid)
            time.sleep(.3)
        return None

    def fit(self):
        a, b = self.rec_t if self.rec_t else (time.perf_counter(), time.perf_counter())
        return self.clock.fit(a, b or time.perf_counter())

    def pull(self, rid, folder, base, fit, progress=None, cancelled=None):
        """Copies the sub PC's files of take `rid` into folder as cam{base+k}.bin, on main PC time."""
        last = None
        for attempt in range(4):
            p = self.cur or (self.ranked()[0] if self.paths else None)
            if p is None:
                time.sleep(1)
                continue
            try:
                return self._pull(p, rid, Path(folder), base, fit, progress, cancelled)
            except (OSError, ConnectionError, ValueError) as e:
                last = e
                p["failed"] = time.perf_counter()
                time.sleep(1.)
        raise ConnectionError(T("サブPC「{name}」から録画を受け取れませんでした: {e}", name=self.name, e=last))

    def _pull(self, p, rid, folder, base, fit, progress, cancelled):
        k = _connect(p["ip"], "pull", 10.0, take=rid)
        k.sock.settimeout(20)
        typ, d = recv(k.sock)
        h = json.loads(d.decode())
        if typ == END:
            k.close()
            raise ValueError(h.get("error", "missing"))
        total = sum(s for _, s in h["files"]) or 1
        fh, got, t0 = {}, 0, time.perf_counter()
        try:
            while True:
                if cancelled and cancelled():
                    raise ConnectionError("cancelled")
                typ, d = recv(k.sock)
                if typ == END:
                    break
                c = d[0]
                if c not in fh:
                    fh[c] = open(folder / f"cam{base + c}.part", "wb")
                fh[c].write(memoryview(d)[1:])
                got += len(d) - 1
                if progress:
                    mb = got / max(time.perf_counter() - t0, 1e-3) / 1e6
                    progress(T("サブPC「{name}」から録画を受け取り中 {a:.0f}/{b:.0f} MB({mbs:.0f} MB/s・{link})",
                               name=self.name, a=got / 1e6, b=total / 1e6, mbs=mb, link=_label(p["media"])), got / total)
        finally:
            for f in fh.values():
                f.close()
            k.close()
        for c, size in h["files"]:
            part = folder / f"cam{base + c}.part"
            if not part.exists() or part.stat().st_size != size:
                raise ValueError("incomplete")
            _retime(part, base + c, fit)
            os.replace(part, folder / f"cam{base + c}.bin")
        self._cmd(delete=rid)
        return True

    def close(self):
        self.stop = True
        k, self.link = self.link, None
        if k:
            k.close()


def _retime(path, cam, fit):
    """Rewrite every frame time of a sub PC file onto the main PC clock."""
    with open(path, "r+b") as fh:
        size, pos = os.fstat(fh.fileno()).st_size, 0
        while pos + HEAD.size <= size:
            fh.seek(pos)
            m, _, t, a, b, c = HEAD.unpack(fh.read(HEAD.size))
            if m != b"KFRM":
                break
            fh.seek(pos)
            fh.write(HEAD.pack(m, cam, to_main(fit, t), a, b, c))
            pos += HEAD.size + a + b + c


class CombinedRig:
    """This PC's Kinects followed by those of the sub PCs, behind the interface of one rig."""

    def __init__(self, on_frame, local, subs):
        self.local, self.subs = local, subs
        self.cams = list(local.cams) if local else []
        self.serials = list(local.serials) if local else []
        self.kinds = [local.kind] * len(self.cams) if local else []
        for s in subs:
            s.base = len(self.cams)
            self.cams += s.cams
            self.serials += s.serials
            self.kinds += [s.kind] * len(s.cams)
            s.on_frame = on_frame
        self.kind = local.kind if local else subs[0].kind
        self.failed = list(local.failed) if local else []
        self.gpu = local.gpu if local else False
        self.found = getattr(local, "found", 0)

    def _all(self, attr, remote):
        out = list(getattr(self.local, attr)) if self.local else []
        for s in self.subs:
            out += remote(s)
        return out

    @property
    def breaks(self):
        return self._all("breaks", lambda s: list(s.stat.get("breaks", [0] * len(s.cams))))

    @property
    def seen(self):
        now = time.perf_counter()

        def rem(s):
            fresh = now - s.stat_t < 2.5 and s.link is not None
            return [now if fresh and ok else 0. for ok in s.stat.get("ok", [False] * len(s.cams))]
        return self._all("seen", rem)

    @property
    def state(self):
        def rem(s):
            if s.link is None:
                return [T("サブPCとの接続が切れました: 再接続中")] * len(s.cams)
            return [T("切断: 再接続中") if x else "" for x in s.stat.get("state", [""] * len(s.cams))]
        return self._all("state", rem)

    @property
    def events(self):
        return self._all("events", lambda s: list(s.events))

    @events.setter
    def events(self, v):
        if self.local:
            self.local.events = []
        for s in self.subs:
            s.events = []

    def is_local(self, i):
        return i < (len(self.local.cams) if self.local else 0)

    def set_exposure(self, ms):
        if self.local:
            self.local.set_exposure(ms)
        for s in self.subs:
            s.set_exposure(ms)

    def dropped(self):
        out = self.local.dropped() if self.local else []
        return out + [0] * (len(self.cams) - len(out))

    def close(self):
        for s in self.subs:
            s.close()
        if self.local:
            self.local.close()
