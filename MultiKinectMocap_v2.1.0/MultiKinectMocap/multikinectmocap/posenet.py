"""2D pose estimation (YOLOX person detector + RTMPose body+feet, 26 points) on ONNX Runtime."""
import io
import os
import threading
import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np

from .i18n import T
from .skeleton import NJ

MODELS = Path(os.environ.get("MULTIKINECTMOCAP_MODELS", Path(__file__).parent.parent / "models"))
BASE = ["https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/",
        "https://huggingface.co/Tau-J/RTMPose/resolve/main/rtmposev1/onnx_sdk/"]
DET = ("yolox_m_8xb8-300e_humanart-c2c7a14a", (640, 640))
POSE = {"fast": ("rtmpose-m_simcc-body7_pt-body7-halpe26_700e-256x192-4d3e73dd_20230605", (192, 256)),
        "best": ("rtmpose-x_simcc-body7_pt-body7-halpe26_700e-384x288-7fb6e239_20230606", (288, 384))}


def fetch(name, progress=None):
    """Returns the local .onnx path, downloading the model archive on first use."""
    dst = MODELS / f"{name}.onnx"
    if dst.exists():
        return dst
    MODELS.mkdir(parents=True, exist_ok=True)
    err = []
    for b in BASE:
        try:
            req = urllib.request.Request(b + name + ".zip", headers={"User-Agent": "MultiKinectMocap"})
            with urllib.request.urlopen(req, timeout=30) as r:
                total = int(r.headers.get("Content-Length") or 0)
                buf = io.BytesIO()
                while True:
                    c = r.read(1 << 18)
                    if not c:
                        break
                    buf.write(c)
                    if progress and total:
                        progress(T("AIモデルをダウンロード中 {v0:.0f}/{v1:.0f} MB", v0=buf.tell() / 1000000.0, v1=total / 1000000.0), buf.tell() / total)
            with zipfile.ZipFile(buf) as z:
                n = [i for i in z.namelist() if i.endswith(".onnx")][0]
                tmp = dst.with_suffix(".part")
                tmp.write_bytes(z.read(n))
                tmp.replace(dst)
            return dst
        except Exception as e:                           # try the mirror, then report both
            err.append(f"{b}: {e}")
    raise RuntimeError(T("AIモデルをダウンロードできませんでした。インターネット接続を確認してください。\n") + "\n".join(err))


def _session(path):
    import onnxruntime as ort
    if hasattr(ort, "preload_dlls") and "CUDAExecutionProvider" in ort.get_available_providers():
        try:
            ort.preload_dlls()
        except Exception:
            pass
    so = ort.SessionOptions()
    so.log_severity_level = 3
    av = ort.get_available_providers()
    prov = [p for p in ("CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider") if p in av]
    if "DmlExecutionProvider" in prov:
        so.enable_mem_pattern = False
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    s = ort.InferenceSession(str(path), so, providers=prov)
    return s, s.get_providers()[0].replace("ExecutionProvider", "")


class PoseNet:
    """Shared by all camera threads; GPU calls are serialised."""
    mean = np.array([123.675, 116.28, 103.53], np.float32)
    std = np.array([58.395, 57.12, 57.375], np.float32)

    def __init__(self, mode="fast", progress=None, det_path=None, pose_path=None):
        name, self.size = POSE[mode]
        self.det, _ = _session(det_path or fetch(DET[0], progress))
        self.pose, self.device = _session(pose_path or fetch(name, progress))
        self.lock = threading.Lock()

    def detect(self, img):
        """Person boxes [N,5] (x0 y0 x1 y1 score) in pixels of img."""
        H, W = DET[1]
        r = min(H / img.shape[0], W / img.shape[1])
        pad = np.full((H, W, 3), 114, np.uint8)
        s = cv2.resize(img, (int(img.shape[1] * r), int(img.shape[0] * r)))
        pad[:s.shape[0], :s.shape[1]] = s
        x = pad.transpose(2, 0, 1)[None].astype(np.float32)
        with self.lock:
            o = self.det.run(None, {self.det.get_inputs()[0].name: x})[0]
        d = o[0]
        d = d[d[:, 4] > .4].copy()
        d[:, :4] /= r
        return d

    def keypoints(self, img, box):
        """RTMPose on one box. Returns uv [26,2] in pixels of img and scores [26]."""
        w, h = self.size
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        bw, bh = max(box[2] - box[0], 8) * 1.25, max(box[3] - box[1], 8) * 1.25
        if bw / bh > w / h:
            bh = bw * h / w
        else:
            bw = bh * w / h
        sx, sy = w / bw, h / bh
        M = np.array([[sx, 0, w / 2 - cx * sx], [0, sy, h / 2 - cy * sy]], np.float32)
        c = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR)
        x = (c[:, :, ::-1].astype(np.float32) - self.mean) / self.std
        with self.lock:
            a, b = self.pose.run(None, {self.pose.get_inputs()[0].name: x.transpose(2, 0, 1)[None]})[:2]
        a, b = a[0], b[0]
        s = (a.max(1) + b.max(1)) / 2
        uv = np.stack([_peak(a) / 2 / sx + cx - bw / 2, _peak(b) / 2 / sy + cy - bh / 2], 1)
        return uv, np.clip(s, 0, 1)


def _peak(a):
    """Arg-max refined with the centroid of the neighbouring bins."""
    i = a.argmax(1)
    k = np.arange(-2, 3)
    j = np.clip(i[:, None] + k, 0, a.shape[1] - 1)
    v = np.take_along_axis(a, j, 1)
    v = np.maximum(v - v.min(1, keepdims=True), 0)
    return i + (v * (j - i[:, None])).sum(1) / np.maximum(v.sum(1), 1e-6)


def _iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x1 - x0) * max(0, y1 - y0)
    return i / max((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i, 1e-6)


class ViewTracker:
    """Follows the performer in one view; the detector only runs when needed."""

    def __init__(self, net, redetect=30):
        self.net, self.every = net, redetect
        self.box, self.n = None, 0

    def __call__(self, img, frame=None):
        """Returns uv in full-resolution colour pixels and scores."""
        k = 1920 / img.shape[1]
        self.n += 1
        if self.box is None or self.n % self.every == 0:
            d = self.net.detect(img)
            if len(d):
                area = (d[:, 2] - d[:, 0]) * (d[:, 3] - d[:, 1])
                sc = area / area.max()
                if self.box is not None:
                    sc = sc * .3 + np.array([_iou(self.box, b) for b in d])
                self.box = d[sc.argmax(), :4]
            elif self.box is None:
                return np.full((NJ, 2), np.nan), np.zeros(NJ)
        uv, s = self.net.keypoints(img, self.box)
        ok = s > .35
        if ok.sum() < 6:
            self.box = None
        else:
            a, b = uv[ok].min(0), uv[ok].max(0)
            m = .06 * (b - a) + 4
            self.box = np.r_[a - m, b + m]
        return uv * k, s


class MultiViewTracker:
    """Follows up to maxp people in one view. Returns [(track number, uv, scores)] (numbers stay with a person
    while the view keeps them; the people matcher copes when they do not)."""

    def __init__(self, net, maxp=4, redetect=8):
        self.net, self.maxp, self.every = net, maxp, redetect
        self.tracks, self.n, self.next = [], 0, 0          # track: [number, box]
        self.found, self.again = 0, True                   # people the detector saw last time; look again soon

    def __call__(self, img, frame=None):
        k = 1920 / img.shape[1]
        self.n += 1
        # look for newcomers often while fewer than the maximum are followed (someone may step out from behind)
        every = self.every if len(self.tracks) >= self.maxp else max(2, self.every // 2)
        if self.again or self.n % every == 0 or len(self.tracks) < self.found:
            d = self.net.detect(img)
            self.again = False
            self.found = min(len(d), self.maxp)
            if len(d):
                d = d[np.argsort(-(d[:, 2] - d[:, 0]) * (d[:, 3] - d[:, 1]))]
                used = set()
                for tr in self.tracks:                     # refresh boxes of the people we follow
                    io = [(_iou(tr[1], b), j) for j, b in enumerate(d) if j not in used]
                    if io:
                        v, j = max(io)
                        if v > .3:
                            used.add(j)
                            if v < .6:
                                tr[1] = d[j, :4]
                for j, b in enumerate(d):                  # and start on newcomers
                    if j in used or len(self.tracks) >= self.maxp:
                        continue
                    if any(_iou(tr[1], b) > .85 for tr in self.tracks):
                        continue                           # overlapping people are told apart by their keypoints below
                    self.tracks.append([self.next, b[:4].copy()])
                    self.next += 1
        out, keep = [], []
        for tr in self.tracks:
            uv, s = self.net.keypoints(img, tr[1])
            ok = s > .35
            if ok.sum() < 6:
                self.again = True                          # lost someone: run the detector on the next picture
                continue
            a, b = uv[ok].min(0), uv[ok].max(0)
            m = .06 * (b - a) + 4
            tr[1] = np.r_[a - m, b + m]
            # two tracks that slid onto the same person: keep the first
            if any(np.median(np.linalg.norm(uv[ok & (o[2] > .35)] - o[1][ok & (o[2] > .35)], axis=1)) < .05 * max(b - a)
                   for o in out if (ok & (o[2] > .35)).sum() >= 6):
                self.again = True
                continue
            keep.append(tr)
            out.append((tr[0], uv, s))
        self.tracks = keep
        return [(i, uv * k, s) for i, uv, s in out]


class DemoMultiTracker:
    """Reads the simulated multi-person detections stored with every demo frame."""

    def __call__(self, img, frame):
        from .demo import unpack_people
        if len(frame.extra) == NJ * 3 * 4:                 # recorded with one demo performer
            a = np.frombuffer(frame.extra, np.float32).reshape(NJ, 3)
            return [(0, a[:, :2].astype(float), a[:, 2].astype(float))]
        return unpack_people(frame.extra)


class DemoTracker:
    """Reads the simulated detections stored with every demo frame."""

    def __call__(self, img, frame):
        if len(frame.extra) != NJ * 3 * 4:                 # several demo performers: follow the first one
            from .demo import unpack_people
            ps = unpack_people(frame.extra)
            if not ps:
                return np.full((NJ, 2), np.nan), np.zeros(NJ)
            k, uv, c = min(ps, key=lambda q: q[0])
            return uv, c
        a = np.frombuffer(frame.extra, np.float32).reshape(NJ, 3)
        return a[:, :2].astype(float), a[:, 2].astype(float)


def weight(score):
    return np.clip((np.asarray(score) - .25) / .45, 0, 1)
