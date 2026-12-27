"""Hands and fingers.

Per camera, the MediaPipe hand landmark model (through OpenCV, CPU) looks at a crop around each wrist and gives
21 points of the hand in metres.  Those are turned into the world frame with the camera's pose, averaged over the
cameras that see the hand, and become the wrist rotation (relative to the forearm) and 15 finger joint rotations.

Hand frame (identity = the T-pose hand, palm down): x toward the fingers times the side sign (+1 left, -1 right),
z toward the thumb side, y = z cross x (the back of the hand)."""
import math
import threading
from pathlib import Path

import cv2
import numpy as np

from .skeleton import (HAND_BASE, NF, B, I, finger_rest, mat2quat, quat2mat, relaxed_fingers, rz, shortest,
                       unit)

RES = Path(__file__).with_name("res")
MODEL_FULL = RES / "hand_landmark_full.tflite"
MODEL_LITE = RES / "hand_landmark_lite.tflite"
SIDE = (1, -1)                                      # left, right
WRI, ELB = ("lwri", "rwri"), ("lelb", "relb")
HAND_M = .25                                        # side of the square looked at, in metres at the hand's distance
MIN_PX = 40                                         # smaller hands than this (far away) are not looked at


def available():
    return MODEL_FULL.exists() and MODEL_LITE.exists()


class HandNet:
    """One per thread."""

    def __init__(self, lite=False):
        self.net = cv2.dnn.readNetFromTFLite(str(MODEL_LITE if lite else MODEL_FULL))
        self.out = self.net.getUnconnectedOutLayersNames()

    @staticmethod
    def _affine(roi):
        c, size, ang = roi
        a = -math.pi / 2 - ang                     # turn the hand's direction to point up in the crop
        k = 224. / size
        R2 = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        M = np.zeros((2, 3))
        M[:, :2] = k * R2
        M[:, 2] = 112 - k * R2 @ np.asarray(c, float)
        return M, R2

    def run(self, img, roi):
        """uv [21,2] in image pixels, hand points [21,3] in metres (image axes: x right, y down, z away), score."""
        M, R2 = self._affine(roi)
        x = cv2.warpAffine(img, M.astype(np.float32), (224, 224), flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT)
        x = cv2.cvtColor(x, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.
        self.net.setInput(np.ascontiguousarray(x.transpose(2, 0, 1)[None]))
        L, p, _, W = self.net.forward(self.out)
        p = float(np.ravel(p)[0])
        score = p if 0 <= p <= 1 else 1 / (1 + math.exp(-p))
        L = L.reshape(21, 3)[:, :2].astype(float)
        Mi = cv2.invertAffineTransform(M)
        uv = L @ Mi[:, :2].T + Mi[:, 2]
        W = W.reshape(21, 3).astype(float)
        W[:, :2] = W[:, :2] @ R2                    # crop axes -> image axes (R2^T applied to each row)
        return uv, W, score


def roi_from_arm(cam, Pw, Pe):
    """Crop around the hand from the wrist and elbow positions in the camera frame, or None when not useful."""
    if not (np.isfinite(Pw).all() and np.isfinite(Pe).all()) or Pw[2] < .3:
        return None
    d = unit(Pw - Pe, [0, 1., 0])
    c3 = Pw + d * .085
    if c3[2] < .3:
        return None
    a, b = cam.project(np.stack([c3, c3 + d * .1]))
    size = cam.f * HAND_M / c3[2]
    if size < MIN_PX:
        return None
    v = b - a
    if np.hypot(*v) < 1e-3:
        v = np.array([0, -1.])
    return a, size, math.atan2(v[1], v[0])


_SUB = [0, 1, 2, 3, 5, 6, 9, 10, 13, 14, 17, 18]


def roi_from_landmarks(uv):
    """MediaPipe's tracking crop: turned by the wrist -> middle of the fingers, twice the palm's size."""
    u = ((uv[6] + uv[14]) / 2 + uv[10]) / 2 - uv[0]
    ang = math.atan2(u[1], u[0])
    a = -math.pi / 2 - ang
    R2 = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    p = uv[_SUB] @ R2.T
    lo, hi = p.min(0), p.max(0)
    c = (lo + hi) / 2
    w, h = hi - lo
    c = c + np.array([0, -.1 * h])                # a little toward the fingers
    size = max(w, h) * 2.0
    return R2.T @ c, size, ang


def to_world(W, cam, c_uv, Rc):
    """Hand points from image axes to the world frame (camera pose Xcam = Rc X + t)."""
    n = cam.normalize(np.asarray(c_uv, float)[None])[0]
    ray = unit(np.array([n[0], n[1], 1.]))
    Wc = W @ shortest(np.array([0, 0, 1.]), ray).T
    return Wc @ Rc


def hand_frame(W, s):
    x = s * unit(W[9] - W[0], [s, 0, 0])
    lat = W[5] - W[17]
    z = unit(lat - x * (lat @ x), [0, 0, 1.])
    return np.stack([x, np.cross(z, x), z], 1)


def hand_rotations(W, s):
    """World hand points [21,3] -> global hand rotation [3,3] and the 15 local finger rotations [15,3,3]."""
    Gh = hand_frame(W, s)
    D, _ = finger_rest(s)
    loc = np.empty((NF, 3, 3))
    for f in range(5):
        Gp = Gh
        for k in range(3):
            i = 3 * f + k
            b = HAND_BASE[f] + k
            dl = unit(Gp.T @ (W[b + 1] - W[b]), D[i])
            if f == 0:
                L = shortest(D[i], dl)
            elif k == 0:                            # knuckle: bend and a little spread, no bending backwards
                dl = dl.copy()
                dl[1] = min(dl[1], .34)
                dl[2] = float(np.clip(dl[2], -.42, .42))
                L = shortest(D[i], unit(dl, D[i]))
            else:                                   # the other finger joints are hinges
                a = math.atan2(-dl[1], s * dl[0])
                L = rz(-s * float(np.clip(a, -.09, 2.0)))
            loc[i] = L
            Gp = Gp @ L
    return Gh, loc


def clamp_wrist(L):
    """Keeps a wrist rotation (relative to the forearm) inside what a wrist can do."""
    q = mat2quat(L)
    tw = np.array([q[0], 0, 0, q[3]])
    n = np.linalg.norm(tw)
    tw = tw / n if n > 1e-6 else np.array([0, 0, 0, 1.])
    a = 2 * math.atan2(abs(tw[0]), abs(tw[3]))
    if a > 2.1:                                     # twist about the forearm: at most ~120 degrees
        h = math.copysign(math.sin(1.05), tw[0] * tw[3])
        tw = np.array([h, 0, 0, math.cos(1.05)])
    Tw = quat2mat(tw)
    S = L @ Tw.T                                    # swing (applied after the twist)
    c = float(np.clip((np.trace(S) - 1) / 2, -1, 1))
    ang = math.acos(c)
    if ang > 1.48:
        qs = mat2quat(S)
        axis = unit(qs[:3], [0, 0, 1.])
        h = 1.48 / 2
        S = quat2mat(np.r_[axis * math.sin(h), math.cos(h)])
    return S @ Tw


def _qalign(q, ref):
    return np.where((np.sum(q * ref, -1) < 0)[..., None], -q, q)


def _slerp_q(a, b, w):
    b = _qalign(b, a)
    q = a * (1 - w) + b * w
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def wrist_angles(L):
    """(twist about the forearm, swing) in radians of a wrist rotation relative to the forearm."""
    q = mat2quat(L)
    tw = 2 * math.atan2(abs(q[0]), abs(q[3]))
    Tw = quat2mat(np.array([q[0], 0, 0, q[3]]) / max(math.hypot(q[0], q[3]), 1e-9))
    S = L @ Tw.T
    return tw, math.acos(float(np.clip((np.trace(S) - 1) / 2, -1, 1)))


def plausible(Gh, La):
    """0..1: could a wrist on this forearm turn the hand like that? (a hand seen mirrored fails this)"""
    if La is None:
        return 1.
    tw, sw = wrist_angles(La.T @ Gh)
    return float(np.clip((2.4 - tw) / .5, 0, 1) * np.clip((1.85 - sw) / .4, 0, 1))


def fuse(obs, s, La=None):
    """Several cameras' views of one hand [(world points [21,3], weight, viewing ray)] ->
    (hand rotation, locals, weight) or None.  La: the forearm's rotation (rules out impossible wrists)."""
    if not obs:
        return None
    G, w = [], []
    for W, wt, ray in obs:
        g = hand_frame(W, s)
        face = .35 + .65 * abs(float(g[:, 1] @ ray)) if ray is not None else 1.
        G.append(g)
        w.append(wt * face * plausible(g, La))
    w = np.array(w)
    if w.sum() < .05:
        return None
    if len(obs) > 2:                                # drop views that disagree with the others about the palm
        M = sum(wi * g for wi, g in zip(w, G))
        U, _, Vt = np.linalg.svd(M)
        ref = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
        ok = np.array([np.trace(ref.T @ g) > 1 + 2 * math.cos(math.radians(50)) for g in G])
        if (ok & (w > 0)).any():
            w = w * ok
    W = sum(wi * (o[0] - o[0][0]) for o, wi in zip(obs, w)) / w.sum()
    Gh, loc = hand_rotations(W, s)
    return Gh, loc, float(min(1., w.sum()))


# ------------------------------------------------------------------------------------------------ demo performers

def demo_hand(t, side, k=0):
    """Made-up finger motion for the demo (the virtual performers have no fingers to look at)."""
    s = SIDE[side]
    ph = (t * .45 + .37 * side + .21 * k) % 4.0
    # open hand -> fist -> open -> peace sign
    fist = float(np.clip(min(ph, 2 - ph) * 2.2 - .3, 0, 1)) if ph < 2 else 0.
    peace = float(np.clip(min(ph - 2, 4 - ph) * 2.2 - .3, 0, 1)) if ph >= 2 else 0.
    L = np.tile(np.eye(3), (NF, 1, 1))
    rel = relaxed_fingers(s)
    for f in range(5):
        c = fist if f else fist * .7
        if f in (3, 4, 0):
            c = max(c, peace * (.6 if f == 0 else 1))
        for j in range(3):
            i = 3 * f + j
            if f == 0:
                L[i] = shortest(np.array([1., 0, 0]) * s, unit(np.array([s, -c * .6, -c * .5 * j]))) if j else \
                    shortest(np.array([s, 0, 0.]), unit(np.array([s, -.3 * c, -.25 * c])))
            else:
                a = c * (1.35 if j == 0 else 1.6 if j == 1 else 1.0)
                L[i] = rz(-s * a) @ (rel[i] if c < .05 else np.eye(3))
    if peace > .05:                                 # spread the two raised fingers
        L[3] = rz(-s * .02) @ shortest(np.array([s, 0, 0.]), unit(np.array([s, 0, .25 * peace])))
        L[6] = shortest(np.array([s, 0, 0.]), unit(np.array([s, 0, -.2 * peace])))
    return np.eye(3), L


# ------------------------------------------------------------------------------------------------ recorded takes

def solve_hands(take, det, motion, calib, progress=None, cancel=None, threads=4, cache=None):
    """Wrist and finger motion of a solved take, written into motion (R[...Hand], fingers, hand_conf).
    cache: file that keeps what the cameras saw, so solving again with other settings is quick."""
    from .camera import decode
    from .i18n import T
    say = progress or (lambda s, f: None)
    T_ = len(motion)
    times = motion_times(take, motion)
    if take.kind == "demo":
        loc = np.zeros((T_, 2, NF, 4), np.float32)
        for i, t in enumerate(times):
            for side in (0, 1):
                loc[i, side] = mat2quat(demo_hand(float(t), side)[1])
        motion.fingers, motion.hand_conf = loc, np.ones((T_, 2), np.float32)
        return motion
    if not available():
        return motion
    c = calib.select(take.meta["serials"]) if calib is not None else None
    if c is None:
        return motion
    La = {0: motion.R[:, B["LeftLowerArm"]], 1: motion.R[:, B["RightLowerArm"]]}
    if cache is not None and Path(cache).exists():
        try:
            d = np.load(cache)
            if len(d["times"]) == T_ and np.allclose(d["times"], times, atol=1e-4):
                obs = [[[] for _ in range(2)] for _ in range(T_)]
                for i, side, W, w, ray in zip(d["i"], d["side"], d["W"], d["w"], d["ray"]):
                    obs[int(i)][int(side)].append((W, float(w), ray))
                apply_hand_track(motion, [[fuse(obs[i][sd], SIDE[sd], La[sd][i]) for sd in (0, 1)] for i in range(T_)])
                return motion
        except Exception:
            pass
    P = motion.X if motion.X is not None and len(motion.X) == T_ else None
    if P is None:
        pos = motion.positions()
        Xw = {0: pos[:, B["LeftHand"]], 1: pos[:, B["RightHand"]]}
        Xe = {0: pos[:, B["LeftLowerArm"]], 1: pos[:, B["RightLowerArm"]]}
    else:
        Xw = {0: P[:, I["lwri"]], 1: P[:, I["rwri"]]}
        Xe = {0: P[:, I["lelb"]], 1: P[:, I["relb"]]}
    V = len(take.cams)
    obs = [[[] for _ in range(2)] for _ in range(T_)]
    lock = threading.Lock()
    done = [0]
    total = V * T_

    def run(v):
        net = HandNet()
        cam = take.cams[v]
        tv = take.times(v)
        if not len(tv):
            return
        dv = det[v] if v < len(det) else None
        k_of = np.clip(np.searchsorted(tv, times + c.dt[v]), 0, len(tv) - 1)
        track = [None, None]                        # last good landmarks per hand: the next crop follows them
        for i in range(T_):
            if cancel and cancel():
                return
            k = int(k_of[i])
            if abs(tv[k] - times[i] - c.dt[v]) > .05:
                track = [None, None]
                continue
            jobs = []
            for side in (0, 1):
                pw = c.R[v] @ Xw[side][i] + c.t[v]
                pe = c.R[v] @ Xe[side][i] + c.t[v]
                roi = roi_from_arm(cam, pw, pe)
                if roi is None:
                    track[side] = None
                    continue
                if dv is not None and len(dv[0]):
                    kk = min(int(np.searchsorted(dv[0], tv[k])), len(dv[0]) - 1)
                    if dv[2][kk][I[WRI[side]]] < .2:            # this camera does not see that wrist
                        track[side] = None
                        continue
                jobs.append((side, roi, pw))
            if jobs:
                img = decode(take.read(v, k, want_depth=False).jpeg, half=False)
                if img is not None:
                    for side, roi, pw in jobs:
                        r = look(net, img, cam, roi, track[side], cam.project(pw))
                        if r is None:
                            track[side] = None
                            continue
                        uv, W, sc, size = r
                        track[side] = uv
                        ray = unit(c.R[v].T @ pw)
                        with lock:
                            obs[i][side].append((to_world(W, cam, uv[[0, 5, 9, 13, 17]].mean(0), c.R[v]),
                                                 sc * min(1., size / 140.), ray))
            with lock:
                done[0] += 1
                if done[0] % 20 == 0:
                    say(T("指の動きを解析中"), done[0] / total)
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max(1, min(threads, V))) as ex:
        list(ex.map(run, range(V)))
    if cancel and cancel():
        return None
    if cache is not None:
        rows = [(i, sd, W, w, ray) for i in range(T_) for sd in (0, 1) for W, w, ray in obs[i][sd]]
        try:
            np.savez_compressed(cache, times=times, i=np.array([r[0] for r in rows], np.int32),
                                side=np.array([r[1] for r in rows], np.int8),
                                W=np.array([r[2] for r in rows], np.float32).reshape(-1, 21, 3),
                                w=np.array([r[3] for r in rows], np.float32),
                                ray=np.array([r[4] for r in rows], np.float32).reshape(-1, 3))
        except OSError:
            pass
    apply_hand_track(motion, [[fuse(obs[i][side], SIDE[side], La[side][i]) for side in (0, 1)] for i in range(T_)])
    return motion


def motion_times(take, motion):
    return take.span[0] + motion.t0 + np.arange(len(motion)) / motion.fps


def look(net, img, cam, roi, prev=None, wrist=None):
    """One hand in one picture: (uv, points, score, crop size) or None, in full-resolution (1920) pixels.
    prev: last landmarks to follow; wrist: where the body says the wrist is."""
    h, w = img.shape[:2]
    k = w / 1920.                                    # a smaller picture (a sub PC's preview): scale the crop
    c, size, ang = roi
    c, size = np.asarray(c, float) * k, size * k
    if size < MIN_PX * .8:
        return None
    if not (-size * .3 < c[0] < w + size * .3 and -size * .3 < c[1] < h + size * .3):
        return None
    roi = (c, size, ang)
    if prev is not None:
        r2 = roi_from_landmarks(np.asarray(prev) * k)
        if np.hypot(*(r2[0] - c)) < size * .6 and .5 * size < r2[1] < 2 * size:
            roi = r2
    uv, W, sc = net.run(img, roi)
    if sc < .5:
        return None
    uv = uv / k
    if wrist is not None and np.hypot(*(uv[0] - np.ravel(wrist)[:2])) > roi[1] / k * .45:     # found some other hand
        return None
    return uv, W, sc, roi[1] / k


def apply_hand_track(motion, track, sigma=1.4):
    """track[i][side] = (hand rotation world, locals, weight) or None -> smoothed wrist / fingers in motion."""
    from scipy.ndimage import gaussian_filter1d
    T_ = len(motion)
    fingers = np.zeros((T_, 2, NF, 4))
    conf = np.zeros((T_, 2))
    for side, name in ((0, "Left"), (1, "Right")):
        s = SIDE[side]
        la = motion.R[:, B[name + "LowerArm"]]
        w = np.zeros(T_)
        qw = np.tile([0, 0, 0, 1.], (T_, 1))
        qf = np.tile(mat2quat(relaxed_fingers(s)), (T_, 1, 1))
        for i in range(T_):
            r = track[i][side]
            if r is None:
                continue
            Gh, loc, wt = r
            qw[i] = mat2quat(clamp_wrist(la[i].T @ Gh))
            qf[i] = mat2quat(loc)
            w[i] = wt
        # short gaps: hold the neighbours (filled after smoothing by the weights below)
        ref_w, ref_f = np.array([0, 0, 0, 1.]), mat2quat(relaxed_fingers(s))
        for i in range(T_):
            qw[i] = _qalign(qw[i], ref_w)
            qf[i] = _qalign(qf[i], ref_f)
            if w[i] > 0:
                ref_w, ref_f = qw[i], qf[i]
        num_w = gaussian_filter1d(qw * w[:, None], sigma, axis=0, mode="nearest")
        num_f = gaussian_filter1d(qf * w[:, None, None], sigma, axis=0, mode="nearest")
        den = gaussian_filter1d(w, sigma, mode="nearest")
        hold = gaussian_filter1d(w, 6., mode="nearest")
        got = den > 1e-3
        qw_s = np.where(got[:, None], num_w / np.maximum(den, 1e-6)[:, None], [0, 0, 0, 1.])
        qf_s = np.where(got[:, None, None], num_f / np.maximum(den, 1e-6)[:, None, None], qf)
        # where nothing was seen for a while: hold the last result, then relax
        last_w, last_f = np.array([0, 0, 0, 1.]), mat2quat(relaxed_fingers(s))
        rel = mat2quat(relaxed_fingers(s))
        c_ = np.clip(den / max(float(np.percentile(den[got], 50)) if got.any() else 1, 1e-3) * 1.5, 0, 1)
        h_ = np.clip(hold * 8, 0, 1)
        for i in range(T_):
            if got[i]:
                last_w, last_f = qw_s[i] / np.linalg.norm(qw_s[i]), qf_s[i] / np.linalg.norm(qf_s[i], axis=-1, keepdims=True)
            a = max(c_[i], h_[i])
            qw_s[i] = _slerp_q(np.array([0, 0, 0, 1.]), last_w, a)
            qf_s[i] = _slerp_q(rel, last_f, a)
        conf[:, side] = np.maximum(c_, h_)
        motion.R[:, B[name + "Hand"]] = np.einsum("tij,tjk->tik", la, quat2mat(qw_s))
        fingers[:, side] = qf_s
    motion.fingers = fingers.astype(np.float32)
    motion.hand_conf = conf.astype(np.float32)
    return motion


# ------------------------------------------------------------------------------------------------ real time

class HandFollower:
    """Both hands of one performer in real time, from the camera that sees each hand best."""

    def __init__(self, lite=True):
        self.lite = lite
        self.net = None
        self.cam = [-1, -1]
        self.prev = [None, None]                    # landmarks of the last success, for the next crop
        self.t_ok = [-1e9, -1e9]
        self.qh = [None, None]                      # world hand rotation (quaternion), filtered
        self.qf = [mat2quat(relaxed_fingers(1)), mat2quat(relaxed_fingers(-1))]
        self.conf = [0., 0.]

    def update(self, now, views, X, calib, cams, pics, La=None):
        """views {camera: (uv [NJ,2], conf [NJ], jpeg, t)}, X world keypoints [NJ,3], pics: decode cache,
        La: the forearms' rotations (left, right) when known."""
        from .camera import decode
        if self.net is None:
            self.net = HandNet(self.lite)
        for side in (0, 1):
            s = SIDE[side]
            best, cand = None, {}
            for v, (uv, sc, jpeg, t) in views.items():
                if now - t > .4 or v >= len(cams) or v >= len(calib.R) or sc[I[WRI[side]]] < .25:
                    continue
                pw = calib.R[v] @ X[I[WRI[side]]] + calib.t[v]
                pe = calib.R[v] @ X[I[ELB[side]]] + calib.t[v]
                roi = roi_from_arm(cams[v], pw, pe)
                if roi is None:
                    continue
                cand[v] = (roi, jpeg, sc[I[WRI[side]]] * roi[1], cams[v].project(pw))
            order = []
            if cand:
                cur = self.cam[side]
                b = max(cand, key=lambda v: cand[v][2])
                first = cur if cur in cand and now - self.t_ok[side] < .5 and cand[cur][2] > .5 * cand[b][2] else b
                order = [first] + sorted((v for v in cand if v != first), key=lambda v: -cand[v][2])
            got = None
            for best in order[:2]:                       # the best view; if it finds nothing, the next one
                roi, jpeg, _, wuv = cand[best]
                if id(jpeg) not in pics:
                    pics[id(jpeg)] = decode(jpeg, half=False)
                img = pics[id(jpeg)]
                if img is None:
                    continue
                prev = self.prev[side] if best == self.cam[side] and now - self.t_ok[side] < .3 else None
                r = look(self.net, img, cams[best], roi, prev, wuv)
                if r is None and prev is not None:
                    r = look(self.net, img, cams[best], roi, None, wuv)
                if r is None:
                    continue
                uv, W, sc, _ = r
                Gh, loc = hand_rotations(to_world(W, cams[best], uv[[0, 5, 9, 13, 17]].mean(0), calib.R[best]), s)
                if La is not None and plausible(Gh, La[side]) <= .3:
                    continue
                got = (Gh, loc)
                self.prev[side], self.t_ok[side], self.cam[side] = uv, now, best
                break
            if got is None:
                if now - self.t_ok[side] > .4:
                    self.conf[side] *= .85
                    self.qf[side] = _slerp_q(self.qf[side], mat2quat(relaxed_fingers(s)), .08)
                    self.prev[side] = None
                continue
            qh, qf = mat2quat(got[0]), mat2quat(got[1])
            a = .6
            self.qh[side] = qh if self.qh[side] is None or self.conf[side] < .1 else _slerp_q(self.qh[side], qh, a)
            self.qf[side] = _slerp_q(self.qf[side], qf, a)
            self.conf[side] = min(1., self.conf[side] * .5 + .6)
        return self.state()

    def state(self):
        return [(None if self.qh[k] is None else quat2mat(self.qh[k]), quat2mat(self.qf[k]), self.conf[k])
                for k in (0, 1)]


def apply_live(G, hands):
    """Puts the followed hands onto a solved pose: G [B,3,3] (changed in place), returns fingers [2,15,4]."""
    out = np.zeros((2, NF, 4))
    for side, name in ((0, "Left"), (1, "Right")):
        s = SIDE[side]
        rel = mat2quat(relaxed_fingers(s))
        if hands is None:
            out[side] = rel
            continue
        Gh, loc, c = hands[side]
        if Gh is not None and c > .02:
            la = G[B[name + "LowerArm"]]
            wl = mat2quat(clamp_wrist(la.T @ Gh))
            G[B[name + "Hand"]] = la @ quat2mat(_slerp_q(np.array([0, 0, 0, 1.]), wl, min(1., c)))
        out[side] = _slerp_q(rel, mat2quat(loc), min(1., c))
    return out
