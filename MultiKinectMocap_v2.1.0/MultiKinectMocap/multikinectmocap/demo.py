"""Virtual rig: a moving mannequin seen by three simulated Kinects.

Lets every step run without hardware, and provides ground truth for the tests."""
import threading
import time

import cv2
import numpy as np
from numba import njit

from . import camera
from .camera import CH, CW, CamModel
from .frames import Frame
from .skeleton import (B, BONES, DEFAULT_BODY, FLIP, I, NJ, RADIUS, Motion, fk, frame_xy, hip_height, rest_offsets,
                       smooth01, unit)

BODY = dict(DEFAULT_BODY, hip_w=.21, thigh=.42, shin=.41, torso=.52, sho_x=.18, uarm=.28, farm=.25)
LOOP = 44.0


def ry(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _theta(t):
    """Progress along the walking circle."""
    return 2 * np.pi * (smooth01(t, 4, 16) + smooth01(t, 30, 41))


def _path(t):
    a = _theta(t)
    return np.array([-.75 + .75 * np.cos(a), 0, .75 * np.sin(a)]), -a


def _foot(t, s):
    """Ankle position / pitch of one foot; planted for one step, then swings to the next spot."""
    Ts = .55
    ph = t / Ts - (0 if s > 0 else 1)
    k = np.floor(ph / 2)
    u = ph - 2 * k                              # 0..1 stance, 1..2 swing

    def spot(k):
        tm = (2 * k + .5 + (0 if s > 0 else 1)) * Ts
        p, h = _path(max(tm, 0))
        return p + ry(h) @ np.array([s * BODY["hip_w"] / 2, 0, 0]), h
    p0, h0 = spot(k)
    if u <= 1:
        return p0, h0, 0.
    p1, h1 = spot(k + 1)
    e = smooth01(u - 1, 0, 1)
    m = np.linalg.norm(p1 - p0)
    lift = .10 * np.sin(np.pi * (u - 1)) * min(m / .3, 1)
    return p0 + (p1 - p0) * e + np.array([0, lift, 0]), h0 + (h1 - h0) * e, .5 * np.sin(np.pi * (u - 1)) * min(m / .3, 1)


def pose(t):
    """Root position and global bone rotations at time t."""
    t = t % LOOP
    off = rest_offsets(BODY)
    p, h = _path(t)
    v = np.linalg.norm(_path(t + .05)[0] - _path(t - .05)[0]) / .1
    walk = min(v / .6, 1)
    sq = smooth01(t, 17, 17.3) * (1 - smooth01(t, 22.7, 23)) * (.5 - .5 * np.cos(2 * np.pi * (t - 17) / 2))
    st = 2 * np.pi * t / 1.1
    Rh = ry(h + .10 * walk * np.sin(st)) @ rx(.45 * sq + .03 * walk) @ rz(.03 * walk * np.sin(st))
    Rc = ry(h - .14 * walk * np.sin(st)) @ rx(.50 * sq + .06 * walk)
    R = np.tile(np.eye(3), (len(BONES), 1, 1))
    R[B["Hips"]], R[B["Chest"]] = Rh, Rc
    R[B["Spine"]] = frame_xy(Rh[:, 0] + Rc[:, 0], Rh[:, 1] + Rc[:, 1])
    look = ry(.5 * np.sin(t * .9) * (1 - walk)) @ rx(.15 * np.sin(t * .7))
    R[B["Head"]] = ry(h) @ rx(.25 * sq) @ look
    R[B["Neck"]] = frame_xy(Rc[:, 0] + R[B["Head"]][:, 0], Rc[:, 1] + R[B["Head"]][:, 1])
    root = p + np.array([0, hip_height(BODY) - .035 - .34 * sq + .012 * walk * np.cos(2 * st), 0]) + Rh @ np.array([0, 0, -.16 * sq])
    g = smooth01(t, 23.5, 24.2) * (1 - smooth01(t, 29, 29.7))
    for s, L in ((1, "Left"), (-1, "Right")):
        R[B[L + "Shoulder"]] = Rc
        down = 1.25 - .55 * sq
        sw = .55 * walk * np.sin(st) * s
        bend = .35 + .25 * walk + .5 * sq
        if s > 0:
            down = down * (1 - g) + g * (-.2 - .9 * np.sin((t - 24) * 2.1))
            bend = bend * (1 - g) + g * (.7 + .5 * np.sin((t - 24) * 4.2))
        else:
            down = down * (1 - g) + g * .2
            sw = sw * (1 - g) + g * (.9 + .4 * np.sin((t - 24) * 3))
            bend = bend * (1 - g) + g * (1.2 + .7 * np.cos((t - 24) * 3))
        # T-pose arm along +-X: lower it, swing it forward, bend the elbow forward
        Ru = Rc @ rx(-sw if s > 0 else -sw) @ rz(-s * down)
        R[B[L + "UpperArm"]] = Ru
        R[B[L + "LowerArm"]] = R[B[L + "Hand"]] = Ru @ ry(-s * bend)
        # legs: two-bone IK onto the planted foot
        f, fh, pitch = _foot(t, s)
        Rf = ry(fh + s * .12) @ rx(pitch)
        an = f + np.array([0, BODY["ankle"], 0])
        hip = root + Rh @ off[B[L + "UpperLeg"]]
        d = an - hip
        l = min(np.linalg.norm(d), BODY["thigh"] + BODY["shin"] - .002)
        d = unit(d)
        a, b = BODY["thigh"], BODY["shin"]
        ca = np.clip((a * a + l * l - b * b) / (2 * a * l), -1, 1)
        fw = Rf[:, 2] * .7 + Rh[:, 2] * .3
        fw = unit(fw - d * (fw @ d))
        kn = hip + a * (d * ca + fw * np.sqrt(1 - ca * ca))
        x = unit(np.cross(d, -fw))
        for n, v_ in (("UpperLeg", kn - hip), ("LowerLeg", an - kn)):
            y = -unit(v_)
            R[B[L + n]] = np.stack([x, y, np.cross(x, y)], 1)
        R[B[L + "Foot"]] = Rf
    return root, R


OFF = rest_offsets(BODY)
# extra performers: the same routine started later and turned about the middle of the room, so the paths cross
CENTRE = np.array([-.35, 0, 0])
PEOPLE = [(0., 0.), (11., np.pi), (22., np.pi / 2), (33., -np.pi / 2)]       # (time shift, turn)


def pose_of(k, t):
    """Root and rotations of performer k (0 = the original performer)."""
    dt, a = PEOPLE[k]
    root, R = pose(t + dt)
    if a == 0:
        return root, R
    Q = ry(a)
    return CENTRE + Q @ (root - CENTRE), np.einsum("ij,bjk->bik", Q, R)


def keypoints(root, R):
    P = fk(root, R, OFF)
    X = np.zeros((NJ, 3))
    Hd, Rh = P[B["Head"]], R[B["Head"]]
    for n, o in (("nose", (0, .015, .115)), ("leye", (.032, .055, .095)), ("reye", (-.032, .055, .095)),
                 ("lear", (.075, .035, 0)), ("rear", (-.075, .035, 0)), ("head", (0, .16, .01))):
        X[I[n]] = Hd + Rh @ np.array(o)
    X[I["hip"]], X[I["neck"]] = root, P[B["Neck"]]
    for L, l, s in (("Left", "l", 1), ("Right", "r", -1)):
        for n, b in (("sho", "UpperArm"), ("elb", "LowerArm"), ("wri", "Hand"), ("hip", "UpperLeg"),
                     ("knee", "LowerLeg"), ("ank", "Foot")):
            X[I[l + n]] = P[B[L + b]]
        F, a = R[B[L + "Foot"]], P[B[L + "Foot"]]
        X[I[l + "heel"]] = a + F @ np.array([0, -BODY["ankle"] + .02, -.05])
        X[I[l + "btoe"]] = a + F @ np.array([-s * .025, -BODY["ankle"] + .02, .15])
        X[I[l + "stoe"]] = a + F @ np.array([s * .04, -BODY["ankle"] + .02, .11])
    return X


CAPS = [("hip", "neck", .115), ("lsho", "rsho", .07), ("lhip", "rhip", .10), ("neck", "nose", .055),
        ("lsho", "lelb", .045), ("rsho", "relb", .045), ("lelb", "lwri", .035), ("relb", "rwri", .035),
        ("lhip", "lknee", .075), ("rhip", "rknee", .075), ("lknee", "lank", .05), ("rknee", "rank", .05),
        ("lheel", "lbtoe", .03), ("rheel", "rbtoe", .03), ("lheel", "lstoe", .03), ("rheel", "rstoe", .03),
        ("lear", "rear", .085)]
CA, CB = np.array([I[c[0]] for c in CAPS]), np.array([I[c[1]] for c in CAPS])
CR = np.array([c[2] for c in CAPS], np.float32)
TINT = np.array([[1, 1, 1], [.55, 1.15, .7], [1.2, .7, 1.1], [.6, .8, 1.25]], np.float32)   # tell performers apart
COL = np.array([[196, 120, 70], [196, 120, 70], [120, 80, 60], [150, 180, 225], [80, 170, 235], [90, 200, 120],
                [150, 180, 225], [150, 180, 225], [120, 80, 60], [120, 80, 60], [90, 60, 45], [90, 60, 45],
                [235, 235, 235], [235, 235, 235], [235, 235, 235], [235, 235, 235], [150, 180, 225]], np.float32)


@njit(cache=True, nogil=True, fastmath=True)
def _cast(o, dirs, A, Bp, rad, n, h, col, depth, rgb):
    """Ray-cast capsules + floor plane. dirs need not be unit length; depth is the ray parameter."""
    H, W = dirs.shape[0], dirs.shape[1]
    for i in range(H):
        for j in range(W):
            dx, dy, dz = dirs[i, j, 0], dirs[i, j, 1], dirs[i, j, 2]
            dd = dx * dx + dy * dy + dz * dz
            best = np.float32(1e9)
            sh = np.float32(0)
            hit = -1
            for c in range(A.shape[0]):
                bx, by, bz = Bp[c, 0] - A[c, 0], Bp[c, 1] - A[c, 1], Bp[c, 2] - A[c, 2]
                ox, oy, oz = o[0] - A[c, 0], o[1] - A[c, 1], o[2] - A[c, 2]
                r = rad[c]
                # cheap bounding sphere test
                mx, my, mz = ox - bx * .5, oy - by * .5, oz - bz * .5
                bb = bx * bx + by * by + bz * bz
                R_ = np.sqrt(bb) * .5 + r
                q = -(mx * dx + my * dy + mz * dz) / dd
                px, py, pz = mx + q * dx, my + q * dy, mz + q * dz
                if px * px + py * py + pz * pz > R_ * R_:
                    continue
                bd = bx * dx + by * dy + bz * dz
                bo = bx * ox + by * oy + bz * oz
                od = ox * dx + oy * dy + oz * dz
                oo = ox * ox + oy * oy + oz * oz
                a = bb * dd - bd * bd
                b = bb * od - bo * bd
                cc = bb * oo - bo * bo - r * r * bb
                disc = b * b - a * cc
                t = np.float32(-1)
                y = np.float32(0)
                if disc >= 0 and a > 1e-9:
                    t = (-b - np.sqrt(disc)) / a
                    y = bo + t * bd
                    if not (0 < y < bb):
                        t = np.float32(-1)
                if t < 0:
                    for e in range(2):
                        ex, ey, ez = (ox, oy, oz) if e == 0 else (ox - bx, oy - by, oz - bz)
                        k = ex * dx + ey * dy + ez * dz
                        c2 = ex * ex + ey * ey + ez * ez - r * r
                        ds = k * k - dd * c2
                        if ds >= 0:
                            t2 = (-k - np.sqrt(ds)) / dd
                            if t2 > 0 and (t < 0 or t2 < t):
                                t = t2
                                y = np.float32(0) if e == 0 else bb
                if t > 0 and t < best:
                    best = t
                    hit = c
                    f = y / max(bb, 1e-9)
                    nx, ny, nz = ox + t * dx - f * bx, oy + t * dy - f * by, oz + t * dz - f * bz
                    sh = -(nx * dx + ny * dy + nz * dz) / (r * np.sqrt(dd))
            dn = dx * n[0] + dy * n[1] + dz * n[2]
            on = o[0] * n[0] + o[1] * n[1] + o[2] * n[2] + h
            if abs(dn) > 1e-6:
                t = -on / dn
                if t > 0 and t < best:
                    best = t
                    hit = -2
                    if rgb.shape[0] > 1:
                        x1 = o[0] + t * dx
                        z1 = o[2] + t * dz
                        sh = np.float32(.5 if (int(np.floor(x1 * 2)) + int(np.floor(z1 * 2))) % 2 == 0 else .56)
            if depth.shape[0] > 1:
                depth[i, j] = best if best < 60 else 0
            if rgb.shape[0] > 1:
                for c in range(3):
                    if hit >= 0:
                        rgb[i, j, c] = np.uint8(col[hit, c] * (.35 + .65 * max(sh, np.float32(0))))
                    elif hit == -2:
                        rgb[i, j, c] = np.uint8(150 * sh + 6 * c * 0)
                    else:
                        rgb[i, j, c] = np.uint8(58 + i * 30 // H)


class VirtualRig:
    """Ground-truth geometry shared by the live demo and the tests."""

    def __init__(self, n=3, seed=0, people=1):
        self.people = people
        self.cams, self.Rv, self.tv = [], [], []
        rng = np.random.default_rng(seed)
        for i in range(n):
            col = list(camera.TYPICAL_COLOR)
            ir = list(camera.TYPICAL_IR)
            col[2] += rng.normal(0, 4)
            col[3] += rng.normal(0, 4)
            ir[2] += rng.normal(0, 2)
            self.cams.append(CamModel(col, ir))
            a = np.deg2rad([0, 118, -122][i] if n <= 3 else 360 / n * i + 5 * (i % 2))
            c = np.array([np.sin(a) * 2.75 - .35, [1.25, 1.55, 1.4, 1.5][i % 4], np.cos(a) * 2.75])
            z = unit(np.array([-.35, .88, 0]) - c)
            x = unit(np.cross(z, [0, 1, 0]))
            R = np.stack([x, np.cross(z, x), z])            # world -> camera (X right, Y down)
            self.Rv.append(R)
            self.tv.append(-R @ c)
        self.Rv, self.tv = np.array(self.Rv), np.array(self.tv)
        gx, gy = np.meshgrid((np.arange(480) + .5) * 4, (np.arange(270) + .5) * 4)
        self.cdirs = [np.dstack([c.normalize(np.stack([gx, gy], -1).reshape(-1, 2)).reshape(270, 480, 2),
                                 np.ones((270, 480))]).astype(np.float32) for c in self.cams]
        self.rng = np.random.default_rng(seed + 1)
        self.bias = np.zeros((n, 4, NJ, 2))
        self.perm = [list(range(4)) for _ in range(n)]       # simulated per-view track numbers (they get mixed up)

    def render(self, v, t, color=True):
        """Returns (jpeg as the sensor would send it, raw depth uint16, keypoints in camera coordinates).
        With several performers the keypoints are [people, NJ, 3]."""
        cam = self.cams[v]
        Xs = [keypoints(*pose_of(k, t)) @ self.Rv[v].T + self.tv[v] for k in range(self.people)]
        X = Xs[0] if self.people == 1 else np.array(Xs)
        A = np.concatenate([x[CA] for x in Xs]).astype(np.float32)
        Bp = np.concatenate([x[CB] for x in Xs]).astype(np.float32)
        rad = np.tile(CR, self.people)
        col = np.concatenate([np.clip(COL * TINT[k], 0, 255) for k in range(self.people)]).astype(np.float32)
        n = self.Rv[v][:, 1].astype(np.float32)
        h = np.float32(-(n @ self.tv[v]))
        dep = np.zeros((424, 512), np.float32)
        _cast(cam.tf, cam.rays, A, Bp, rad, n, h, col, dep, np.zeros((1, 1, 3), np.uint8))
        z = dep * 1000
        z[(z < 500) | (z > 5500)] = 0
        z = np.where(z > 0, z + self.rng.normal(0, 1, z.shape) * (2 + z * .0015), 0)
        raw = np.ascontiguousarray(z[:, ::-1]).astype(np.uint16)
        jpg = b""
        if color:
            rgb = np.zeros((270, 480, 3), np.uint8)
            _cast(np.zeros(3, np.float32), self.cdirs[v], A, Bp, rad, n, h, col, np.zeros((1, 1), np.float32), rgb)
            big = cv2.flip(cv2.resize(rgb, (CW, CH), interpolation=cv2.INTER_LINEAR), 1)
            jpg = cv2.imencode(".jpg", big, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
        return jpg, raw, X

    def detect(self, v, X, depth_raw, k=0):
        """What a pose network would report: noise, slowly drifting bias, occlusion, rare blunders."""
        cam, r = self.cams[v], self.rng
        uv = cam.project(X)
        zm = cam.zmap(np.ascontiguousarray(depth_raw[:, ::-1]))
        ui = np.clip((uv / 4).astype(int), 0, [479, 269])
        zs = zm[ui[:, 1], ui[:, 0]]
        hid = (zs > 0) & (X[:, 2] - zs > RADIUS + .13)
        self.bias[v, k] = .93 * self.bias[v, k] + r.normal(0, 1.1, (NJ, 2))
        c = np.clip(r.normal(.86, .05, NJ), 0, 1)
        uv = uv + self.bias[v, k] + r.normal(0, 1.8, (NJ, 2))
        uv[hid] += r.normal(0, 16, (hid.sum(), 2))
        c[hid] = r.uniform(.15, .5, hid.sum())
        bad = r.random(NJ) < .004
        uv[bad] += r.normal(0, 90, (bad.sum(), 2))
        c[bad] *= .7
        out = (uv[:, 0] < 0) | (uv[:, 0] >= CW) | (uv[:, 1] < 0) | (uv[:, 1] >= CH)
        c[out] = 0
        if self.people > 1:
            self.hidden = float(hid.mean())
        return uv, c

    def detect_all(self, v, Xs, depth_raw):
        """Several performers: [(track number, uv, conf)] as a multi-person tracker would give them.
        A performer mostly hidden behind another one is not found; now and then the numbers get swapped."""
        r = self.rng
        if r.random() < .003:
            a, b = r.choice(self.people, 2, replace=False)
            p = self.perm[v]
            p[a], p[b] = p[b], p[a]
        out = []
        for k in range(self.people):
            uv, c = self.detect(v, Xs[k], depth_raw, k)
            if self.hidden > .6 or (c > .3).sum() < 6:
                continue
            out.append((self.perm[v][k], uv, c))
        return out


class DemoRig:
    """Same interface as KinectRig, driven by VirtualRig in real time."""
    kind = "demo"

    def __init__(self, on_frame, n=3, status=None, fps=30.0, which=None, total=None, people=1):
        """`which` of a world with `total` cameras: a sub PC can provide some of the same virtual scene."""
        total = total or n
        self.idx = list(range(n)) if which is None else list(which)
        n = len(self.idx)
        self.rig = VirtualRig(total, people=people)
        self.people = people
        self.cams = [self.rig.cams[v] for v in self.idx]
        self.serials = [f"DEMO{v + 1}" if total <= 3 else f"DEMO{total}-{v + 1}" for v in self.idx]
        self.failed, self.gpu = [], True
        self.on_frame, self.stop, self.fps = on_frame, False, fps
        self.seen = [0.0] * n
        self.state, self.breaks, self.events = [""] * n, [0] * n, []
        self.t0 = time.perf_counter()
        self.th = [threading.Thread(target=self._run, args=(i,), daemon=True) for i in range(n)]
        for t in self.th:
            t.start()

    def _run(self, i):
        k = 0
        ph = (i * .011) % .033
        while not self.stop:
            t = self.t0 + k / self.fps + ph
            now = time.perf_counter()
            if now < t:
                time.sleep(t - now)
            elif now - t > .2:                          # slow PC: skip rather than lag behind
                k += int((now - t) * self.fps)
                continue
            v = self.idx[i]
            t = time.perf_counter()                     # the moment the picture is "taken", like a sensor stamp
            j, d, X = self.rig.render(v, time.time())     # wall clock: the same scene on every PC
            if self.people == 1:
                uv, c = self.rig.detect(v, X, d)
                extra = np.concatenate([uv, c[:, None]], 1).astype(np.float32).tobytes()
            else:
                extra = pack_people(self.rig.detect_all(v, X, d))
            self.seen[i] = time.perf_counter()
            self.on_frame(Frame(i, t, j, d, extra))
            k += 1

    def set_exposure(self, ms):
        pass

    def dropped(self):
        return [0] * len(self.cams)

    def close(self):
        self.stop = True
        for t in self.th:
            t.join(2)


def pack_people(dets):
    """[(track number, uv [NJ,2], conf [NJ])] -> bytes stored with a demo frame."""
    a = np.zeros((len(dets), 1 + NJ * 3), np.float32)
    for i, (k, uv, c) in enumerate(dets):
        a[i, 0] = k
        a[i, 1:] = np.concatenate([uv, c[:, None]], 1).ravel()
    return a.tobytes()


def unpack_people(b):
    a = np.frombuffer(b, np.float32).reshape(-1, 1 + NJ * 3)
    return [(int(x[0]), x[1:].reshape(NJ, 3)[:, :2].astype(float), x[1:].reshape(NJ, 3)[:, 2].astype(float)) for x in a]


def ground_truth(ts, k=0):
    p = [pose_of(k, t) for t in ts]
    return Motion(30, np.array([a for a, _ in p]), np.array([b for _, b in p]), dict(BODY),
                  np.array([keypoints(a, b) for a, b in p]))
