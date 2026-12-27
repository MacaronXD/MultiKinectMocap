"""Recorded take -> 2D poses -> calibration or finished motion."""
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .camera import CamModel, decode, lift
from .geometry import CalibError, calibrate, find_floor, foot_contacts, refine, to_world, triangulate
from .i18n import T as msg
from .posenet import DemoMultiTracker, DemoTracker, MultiViewTracker, PoseNet, ViewTracker, weight
from .skeleton import DEFAULT_BODY, I, LEGS, NJ, RADIUS, legs_from_height, measure_body, plant_legs, solve_take


class Calib:
    """Camera poses in the world frame, tied to sensor serial numbers."""

    def __init__(self, serials, R, t, dt, stats, body=None):
        self.serials, self.R, self.t, self.dt = list(serials), np.asarray(R, float), np.asarray(t, float), np.asarray(dt, float)
        self.stats, self.body = stats, body or dict(DEFAULT_BODY)

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps({"serials": self.serials, "R": self.R.tolist(), "t": self.t.tolist(),
                                          "dt": self.dt.tolist(), "stats": self.stats, "body": self.body,
                                          "created": time.strftime("%Y-%m-%d %H:%M")}, indent=1), encoding="utf-8")

    @staticmethod
    def load(path):
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return Calib(d["serials"], d["R"], d["t"], d["dt"], d["stats"], d.get("body"))

    def select(self, serials):
        """Reorder for the given sensors; None when one of them was never calibrated."""
        if any(s not in self.serials for s in serials):
            return None
        i = [self.serials.index(s) for s in serials]
        return Calib(serials, self.R[i], self.t[i], self.dt[i], self.stats, self.body)


def detect_take(take, quality="best", progress=None, cancel=None, net=None):
    """2D poses + joint depths of every frame. Cached next to the recording."""
    say = progress or (lambda s, f: None)
    cache = take.dir / f"pose2d_{quality}.npz"
    if cache.exists():
        d = np.load(cache)
        if all(len(d[f"t{i}"]) == len(take.index[i]) for i in range(len(take.cams))):
            return [(d[f"t{i}"], d[f"uv{i}"], d[f"s{i}"], d[f"z{i}"]) for i in range(len(take.cams))]
    demo = take.kind == "demo"
    if not demo and net is None:
        net = PoseNet(quality, say)
    n = [len(i) for i in take.index]
    done = [0] * len(n)

    def run(v):
        tr = DemoTracker() if demo else ViewTracker(net)
        cam = take.cams[v]
        T = take.times(v)
        uv, s, z = np.full((n[v], NJ, 2), np.nan), np.zeros((n[v], NJ)), np.zeros((n[v], NJ))
        for k in range(n[v]):
            if cancel and cancel():
                return None
            f = take.read(v, k)
            img = None if demo else decode(f.jpeg, half=False)
            if demo or img is not None:
                uv[k], s[k] = tr(img, f)
                z[k] = lift(cam.zmap(f.depth), uv[k], RADIUS)
            done[v] += 1
            if k % 5 == 0:
                say(msg("映像から関節を検出中"), sum(done) / max(sum(n), 1))
        return T, uv, s, z
    with ThreadPoolExecutor(len(n)) as ex:
        out = list(ex.map(run, range(len(n))))
    if any(o is None for o in out):
        return None
    np.savez_compressed(cache, **{f"{k}{i}": a for i, o in enumerate(out) for k, a in zip(("t", "uv", "s", "z"), o)})
    return out


MAXK = 8                                                   # tracks kept per view and frame


def detect_take_multi(take, quality="best", progress=None, cancel=None, net=None, maxp=4):
    """Several performers: every view's people per frame [(tv, track [n,K], uv [n,K,NJ,2], s, z)]. Cached."""
    say = progress or (lambda s, f: None)
    cache = take.dir / f"pose2d_multi_{quality}.npz"
    V = len(take.cams)
    if cache.exists():
        d = np.load(cache)
        if all(len(d[f"t{i}"]) == len(take.index[i]) for i in range(V)):
            return [(d[f"t{i}"], d[f"l{i}"], d[f"uv{i}"], d[f"s{i}"], d[f"z{i}"]) for i in range(V)]
    demo = take.kind == "demo"
    if not demo and net is None:
        net = PoseNet(quality, say)
    n = [len(i) for i in take.index]
    done = [0] * V

    def run(v):
        tr = DemoMultiTracker() if demo else MultiViewTracker(net, maxp)
        cam = take.cams[v]
        lid = np.full((n[v], MAXK), -1, np.int32)
        uv = np.full((n[v], MAXK, NJ, 2), np.nan, np.float32)
        s, z = np.zeros((n[v], MAXK, NJ), np.float32), np.zeros((n[v], MAXK, NJ), np.float32)
        for k in range(n[v]):
            if cancel and cancel():
                return None
            f = take.read(v, k)
            img = None if demo else decode(f.jpeg, half=False)
            if demo or img is not None:
                ds = tr(img, f)[:MAXK]
                if ds:
                    zm = cam.zmap(f.depth)
                    for j, (l, u, sc) in enumerate(ds):
                        lid[k, j], uv[k, j], s[k, j], z[k, j] = l, u, sc, lift(zm, u, RADIUS)
            done[v] += 1
            if k % 5 == 0:
                say(msg("映像から関節を検出中"), sum(done) / max(sum(n), 1))
        return take.times(v), lid, uv, s, z
    with ThreadPoolExecutor(V) as ex:
        out = list(ex.map(run, range(V)))
    if any(o is None for o in out):
        return None
    np.savez_compressed(cache, **{f"{k}{i}": a for i, o in enumerate(out) for k, a in zip(("t", "l", "uv", "s", "z"), o)})
    return out


def track_people(take, mdet, c, fps=30., maxp=4, progress=None, cancel=None, upper=False):
    """Follows everyone through the take. Returns times, {person: (uv, w, z) [V,T,...]}, matches per step."""
    from .people import PeopleTracker
    say = progress or (lambda s, f: None)
    a, b = take.span
    times = np.arange(a, b, 1 / fps)
    T, V = len(times), len(mdet)
    steps = [dict() for _ in range(T)]
    for v, (tv, lid, uv, s, z) in enumerate(mdet):
        if len(tv) < 2:
            continue
        q = times + c.dt[v]
        for l in np.unique(lid[lid >= 0]):
            k, j = np.nonzero(lid == l)
            k0, k1 = int(k.min()), int(k.max())
            if k1 - k0 < 1:
                continue
            P = np.full((k1 - k0 + 1, NJ, 2), np.nan)
            S, Z = np.zeros((k1 - k0 + 1, NJ)), np.zeros((k1 - k0 + 1, NJ))
            P[k - k0], S[k - k0], Z[k - k0] = uv[k, j], s[k, j], z[k, j]
            sel = np.flatnonzero((q >= tv[k0] - .02) & (q <= tv[k1] + .02))
            if not len(sel):
                continue
            u2, w2, z2, _ = _resample_one(take.cams[v], tv[k0:k1 + 1], P, S, Z, q[sel])
            if upper:
                w2[:, LEGS] = 0
            for i_, ii in enumerate(sel):
                if w2[i_].max() > .05:
                    steps[ii].setdefault(v, []).append((int(l), u2[i_], w2[i_], z2[i_]))
    tr = PeopleTracker(c.R, c.t, maxp)
    out, assign = {}, []
    for i in range(T):
        if cancel and cancel():
            return None
        res = tr.solve(times[i], tr.step(times[i], steps[i]), V)
        for pid, (X, sup, g) in res.items():
            if pid not in out:
                out[pid] = (np.full((V, T, NJ, 2), np.nan), np.zeros((V, T, NJ)), np.zeros((V, T, NJ)))
            U, W, Z = out[pid]
            for v, d in g.items():
                U[v, i], W[v, i], Z[v, i] = d[1], d[2], d[3]
        assign.append({pid: {v: d[0] for v, d in g.items()} for pid, (X, sup, g) in res.items()})
        if i % 30 == 0:
            say(msg("人物を見分けています"), i / T)
    return times, out, assign


def person_det(mdet, c, times, assign, pid, fps):
    """One person's keypoints at every camera frame, in the single-person form (for the expressions)."""
    det = []
    for v, (tv, lid, uv, s, z) in enumerate(mdet):
        U, S, Z = np.full((len(tv), NJ, 2), np.nan), np.zeros((len(tv), NJ)), np.zeros((len(tv), NJ))
        if len(tv):
            idx = np.clip(np.round((tv - c.dt[v] - times[0]) * fps).astype(int), 0, len(times) - 1)
            for k in range(len(tv)):
                l = assign[idx[k]].get(pid, {}).get(v)
                if l is None:
                    continue
                j = np.flatnonzero(lid[k] == l)
                if len(j):
                    U[k], S[k], Z[k] = uv[k, j[0]], s[k, j[0]], z[k, j[0]]
        det.append((tv, U, S, Z))
    return det


def solve_people(take, mdet, calib, fps=30.0, smooth=1.0, contacts=True, progress=None, cancel=None, maxp=4,
                 upper=False, height=1.65, legs="stand"):
    """Everyone's motion: [(motion, person's detections)] in order of appearance, all the same length."""
    say = progress or (lambda s, f: None)
    c = calib.select(take.meta["serials"])
    if c is None:
        raise CalibError(msg("この録画のKinectは、現在のキャリブレーションに含まれていません。"))
    r = track_people(take, mdet, c, fps, maxp, say, cancel, upper)
    if r is None:
        return None
    times, arrs, assign = r
    pids = [p for p in sorted(arrs) if (arrs[p][1] > .2).sum(2).max(0).__gt__(8).sum() >= 2 * fps]
    if not pids:
        raise CalibError(msg("人物を検出できませんでした。"))
    res = []
    for n_, pid in enumerate(pids):
        uv, w, z = arrs[pid]
        m = solve_arrays(c, uv, w, z, times, fps, smooth, contacts,
                         lambda s, f, n_=n_: say(msg("{v0}人目を解析中", v0=n_ + 1) + " - " + s, (n_ + f) / len(pids)),
                         upper=upper, height=height, legs=legs)
        m.t0 = float(times[0] + m.t0 - take.span[0])
        res.append((m, person_det(mdet, c, times, assign, pid, fps)))
    def order(x):                                          # who came first; together: left to right in camera 1
        m = x[0]
        q = c.R[0] @ m.root[0] + c.t[0]
        return round(m.t0, 1), float(q[0] / max(q[2], 1e-3))
    res.sort(key=order)
    a = min(m.t0 for m, _ in res)
    b = max(m.t0 + len(m) / fps for m, _ in res)
    out = []
    for m, d in res:                                       # same start and length for everyone (MMD loads them together)
        before = int(round((m.t0 - a) * fps))
        after = max(0, int(round((b - a) * fps)) - before - len(m))
        out.append((m.pad(before, after), d))
    return out


def resample(take, det, times, dt=None):
    """Bring the free-running cameras onto common time stamps."""
    V, T = len(det), len(times)
    uv, w = np.full((V, T, NJ, 2), np.nan), np.zeros((V, T, NJ))
    z, duv = np.zeros((V, T, NJ)), np.zeros((V, T, NJ, 2))
    for v, (tv, p, s, d) in enumerate(det):
        if len(tv) < 2:
            continue
        q = times + (0 if dt is None else dt[v])
        uv[v], w[v], z[v], duv[v] = _resample_one(take.cams[v], tv, p, s, d, q)
    return uv, w, z, duv


def _resample_one(cam, tv, p, s, d, q):
    """One camera's 2D track at the times q (on that camera's clock)."""
    T = len(q)
    uv, w = np.full((T, NJ, 2), np.nan), np.zeros((T, NJ))
    z, duv = np.zeros((T, NJ)), np.zeros((T, NJ, 2))
    if True:
        n = cam.normalize(np.nan_to_num(p))
        c = weight(s) * np.isfinite(p).all(-1)
        b = np.clip(np.searchsorted(tv, q), 1, len(tv) - 1)
        a = b - 1
        g = tv[b] - tv[a]
        f = np.clip((q - tv[a]) / np.maximum(g, 1e-4), -.3, 1.3)
        ok = (q > tv[0] - .02) & (q < tv[-1] + .02) & (g < .14)
        ca, cb = c[a], c[b]
        # when only one neighbour is trustworthy use it alone
        fa = np.where(cb < .1, 0., np.where(ca < .1, 1., f[:, None]))
        uv = n[a] * (1 - fa[..., None]) + n[b] * fa[..., None]
        solo = np.where((ca < .1) | (cb < .1), .5, 1.)
        w = np.where(ok[:, None], np.where(fa == 0, ca, np.where(fa == 1, cb, np.minimum(ca, cb) * .5 + np.maximum(ca, cb) * .5)) * solo, 0)
        za, zb = d[a], d[b]
        both = (za > 0) & (zb > 0) & (np.abs(za - zb) < .25)
        z = np.where(both, za * (1 - fa) + zb * fa, np.where(f[:, None] < .5, za, zb))
        # image velocity over ~5 frames: single-frame differences would be mostly detector noise
        p0, p1 = np.maximum(a - 2, 0), np.minimum(b + 2, len(tv) - 1)
        gg = tv[p1] - tv[p0]
        ok2 = (np.minimum(np.minimum(ca, cb), np.minimum(c[p0], c[p1])) > .3) & (gg < .3)[:, None]
        duv = np.where(ok2[..., None], (n[p1] - n[p0]) / np.maximum(gg, 1e-3)[:, None, None], 0)
    return uv, w, z, duv


def calibrate_take(take, det, progress=None, upper=False, height=1.65):
    """upper: the legs are out of view; the floor is then taken from the depth picture or from the height."""
    say = progress or (lambda s, f: None)
    a, b = take.span
    if b - a < 5:
        raise CalibError(msg("録画が短すぎます。20秒以上歩いてください。"))
    times = np.arange(a + .1, b - .1, .1)
    uv, w, z, duv = resample(take, det, times)
    R, t, dt, st = calibrate(uv, w, z, duv, lambda f: say(msg("カメラ位置を計算中"), f))
    uv, w, z, _ = resample(take, det, times, dt)
    V, T = w.shape[:2]
    X, sup = triangulate(R, t, uv.reshape(V, -1, 2), w.reshape(V, -1), z.reshape(V, -1))
    X = X.reshape(T, NJ, 3)
    up = X[:, I["neck"]] - X[:, I["hip"]]
    up = np.nanmedian(up / np.linalg.norm(up, axis=1, keepdims=True), 0)
    up /= np.linalg.norm(up)
    feet = X[:, [I[n] for n in ("lheel", "rheel", "lbtoe", "rbtoe")]].reshape(-1, 3)
    feet = feet[np.isfinite(feet).all(1)]
    guess = None
    if upper:
        feet = feet[:0]
        # hips of someone standing tall sit at 0.525 x height; walking bends the knees a little
        guess = float(np.nanpercentile(X[:, I["hip"]] @ up, 90)) - .525 * height * .985
    elif len(feet) < 50:
        raise CalibError(msg("足がほとんど写っていません。足先まで全カメラに入るように、Kinectの向きか距離を調整してください。"))
    cloud = []
    for v in range(V):
        k = np.linspace(0, len(take.index[v]) - 1, 6).astype(int)
        for i in k:
            p = take.cams[v].points(take.read(v, i).depth, 5)
            cloud.append((p - t[v]) @ R[v])
    n, d, ok = find_floor(np.concatenate(cloud), up, feet, guess)
    hip = np.nanmedian(X[:, I["hip"]], 0)
    R, t, Rw, o = to_world(R, t, n, d, hip)
    X = (X - o) @ Rw.T
    st.update(floor=bool(ok), dt_ms=[float(x * 1e3) for x in dt], used=float((sup > .5).mean()),
              cams=[(-R[v].T @ t[v]).tolist() for v in range(V)], upper=bool(upper), height=float(height))
    body = measure_body(X)
    if upper:
        body.update(legs_from_height(height))
    return Calib(take.meta["serials"], R, t, dt, st, body)


def solve_motion(take, det, calib, fps=30.0, smooth=1.0, contacts=True, start=None, end=None, progress=None, block=1800,
                 upper=False, height=1.65, legs="stand"):
    """Full-quality motion of one take."""
    say = progress or (lambda s, f: None)
    c = calib.select(take.meta["serials"])
    if c is None:
        raise CalibError(msg("この録画のKinectは、現在のキャリブレーションに含まれていません。"))
    a, b = take.span
    if start is not None:
        a, b = a + start, min(b, a + (end if end is not None else 1e9))
    times = np.arange(a, b, 1 / fps)
    if len(times) < 10:
        raise CalibError(msg("録画が短すぎます。"))
    uv, w, z, _ = resample(take, det, times, c.dt)
    m = solve_arrays(c, uv, w, z, times, fps, smooth, contacts, say, block, upper, height, legs)
    m.t0 = float(times[0] + m.t0 - take.span[0])
    return m


def solve_arrays(c, uv, w, z, times, fps=30.0, smooth=1.0, contacts=True, say=None, block=1800, upper=False,
                 height=1.65, legs="stand"):
    """Motion from 2D tracks already on common time stamps. m.t0 is relative to times[0]."""
    say = say or (lambda s, f: None)
    T = len(times)
    seen = (w > .2).sum(2).max(0) > 8                        # trim the parts without a performer
    if seen.sum() < 10:
        raise CalibError(msg("人物を検出できませんでした。"))
    i0, i1 = np.flatnonzero(seen)[[0, -1]]
    uv, w, z = uv[:, i0:i1 + 1], w[:, i0:i1 + 1], z[:, i0:i1 + 1]
    T = i1 - i0 + 1
    N, ov = block, 60                                          # solve long takes in overlapping blocks
    X = np.zeros((T, NJ, 3))
    acc = np.zeros((T, 1, 1))
    st = list(range(0, max(T - ov, 1), N - ov))
    for k, s in enumerate(st):
        e = min(s + N, T)
        x = refine(c.R, c.t, uv[:, s:e], w[:, s:e], z[:, s:e], fps, smooth, contacts and not upper,
                   lambda f: say(msg("動き全体を最適化中"), (k + f) / len(st)), ignore=LEGS if upper else ())
        g = np.ones(e - s)
        if s > 0:
            g[:ov] = np.linspace(1e-3, 1, ov)
        if e < T:
            g[-ov:] = np.linspace(1, 1e-3, ov)
        X[s:e] += x * g[:, None, None]
        acc[s:e] += g[:, None, None]
    X /= acc
    if upper:                                              # legs out of view: stand them under the hips
        body = measure_body(X)
        body.update(legs_from_height(height))
        X = plant_legs(X, body, legs)
    say(msg("骨の回転を計算中"), .5)
    m = solve_take(X, fps, smooth * .8)
    m.t0 = float(times[i0] - times[0])
    if contacts and not (upper and legs == "straight"):     # planted feet stay exactly in place
        from .edit import lock_feet
        lock_feet(m)
    return m
