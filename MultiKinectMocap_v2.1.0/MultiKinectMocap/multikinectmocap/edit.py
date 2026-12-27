"""Clean-up and simple edits of solved motions: planted feet, smoothing part of a take."""
import numpy as np

from .skeleton import B, mat2quat, quat2mat, shortest, unit


# ------------------------------------------------------------------------------------------------ planted feet

def _runs(c):
    """(start, end) of the True stretches of a boolean array, end exclusive."""
    d = np.diff(np.r_[0, c.astype(int), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def _chordal_mean(Rs):
    U, _, Vt = np.linalg.svd(np.sum(Rs, 0))
    return U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt


def foot_points(m, P=None):
    """Heel and toe of each foot in the world [T,2,2,3] (side, heel/toe), from the solved pose."""
    P = m.positions() if P is None else P
    b = m.body
    out = np.zeros((len(m), 2, 2, 3))
    for k, L in enumerate(("Left", "Right")):
        A, Rf = P[:, B[L + "Foot"]], m.R[:, B[L + "Foot"]]
        out[:, k, 0] = A + Rf @ np.array([0, -b["ankle"] + .02, -b["heel"]])
        out[:, k, 1] = A + Rf @ np.array([0, -b["ankle"] + .02, b["foot"] * .8])
    return out


def contacts(m, P=None):
    """Boolean [T,2]: the foot stands still on the floor."""
    F = foot_points(m, P)
    T_ = len(m)
    out = np.zeros((T_, 2), bool)
    for k in range(2):
        low = F[:, k, :, 1].min(1)
        floor = max(float(np.percentile(low, 8)), -.05)
        # speed of the lower of heel / toe, along the floor
        lo = np.where((F[:, k, 0, 1] < F[:, k, 1, 1])[:, None], F[:, k, 0], F[:, k, 1])
        v = np.linalg.norm(np.gradient(lo[:, [0, 2]], axis=0), axis=1) * m.fps
        v = np.convolve(v, np.ones(3) / 3, "same")
        c = (low < floor + .045) & (v < .30)
        c = np.convolve(c.astype(float), np.ones(5), "same") >= 3        # no flicker
        r = _runs(c)
        for (a0, e0), (a1, e1) in zip(r, r[1:]):                         # one stance, briefly lost: join it
            if a1 - e0 <= 4 and np.linalg.norm(lo[a1] - lo[e0 - 1]) < .05:
                c[e0:a1] = True
        for a, e in _runs(c):
            if e - a < 4:                                                # too short to be a step
                c[a:e] = False
        out[:, k] = c
    return out


def lock_feet(m, ramp=5):
    """Feet that stand on the floor stay exactly where they are (no sliding); the legs bend to reach them.
    Changes m.R (legs and feet) in place and returns m."""
    if len(m) < 8:
        return m
    P = m.positions()
    con = contacts(m, P)
    T_ = len(m)
    for k, L in enumerate(("Left", "Right")):
        iu, il, ifo = B[L + "UpperLeg"], B[L + "LowerLeg"], B[L + "Foot"]
        L1, L2 = float(np.linalg.norm(m.off[il])), float(np.linalg.norm(m.off[ifo]))
        A = P[:, ifo].copy()
        target, w = A.copy(), np.zeros(T_)
        Rlock = m.R[:, ifo].copy()
        for a, e in _runs(con[:, k]):
            spot = np.median(A[a:e], 0)
            Rm = _chordal_mean(m.R[a:e, ifo])
            lo, hi = max(0, a - ramp), min(T_, e + ramp)
            for t in range(lo, hi):
                # outside the stretch the offset of its first / last frame fades out (no jump, no rush)
                if t < a:
                    x, dlt = (t - lo + 1) / (a - lo + 1), spot - A[a]
                elif t >= e:
                    x, dlt = (hi - t) / (hi - e + 1), spot - A[e - 1]
                else:
                    x, dlt = 1., spot - A[t]
                x = x * x * (3 - 2 * x)
                if x > w[t]:
                    w[t] = x
                    target[t] = A[t] + dlt * (1. if a <= t < e else x)
                    Rlock[t] = Rm
        for t in np.flatnonzero(w > 0):
            H = P[t, iu]                                   # hip joint (head of the thigh)
            K = P[t, il]                                   # knee
            d = target[t] - H
            n = float(np.linalg.norm(d))
            n = min(max(n, abs(L1 - L2) + 1e-3), (L1 + L2) * .9995)
            dh = unit(d)
            bend = (K - H) - dh * ((K - H) @ dh)
            bh = unit(bend, m.R[t, iu][:, 2])
            ca = np.clip((L1 * L1 + n * n - L2 * L2) / (2 * L1 * n), -1, 1)
            K2 = H + L1 * (dh * ca + bh * np.sqrt(1 - ca * ca))
            A2 = H + dh * n
            u0, u1 = m.R[t, iu] @ [0, -1., 0], unit(K2 - H)
            S = shortest(u0, u1)
            Ru = S @ m.R[t, iu]
            Rl = S @ m.R[t, il]
            v0, v1 = Rl @ [0, -1., 0], unit(A2 - K2)
            Rl = shortest(v0, v1) @ Rl
            m.R[t, iu], m.R[t, il] = Ru, Rl
            if w[t] > 0:
                qa, qb = mat2quat(m.R[t, ifo]), mat2quat(Rlock[t])
                if qa @ qb < 0:
                    qb = -qb
                q = qa * (1 - w[t]) + qb * w[t]
                m.R[t, ifo] = quat2mat(q / np.linalg.norm(q))
    return m


# ------------------------------------------------------------------------------------------------ edits

def _smooth_q(q, sigma):
    from scipy.ndimage import gaussian_filter1d
    q = q.copy()
    s = np.sign(np.sum(q[1:] * q[:-1], -1))
    s[s == 0] = 1
    q[1:] *= np.cumprod(s, 0)[..., None]
    q = gaussian_filter1d(q, sigma, axis=0, mode="nearest")
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def smooth_range(m, a, b, strength=2.0, edge=8):
    """Extra smoothing of frames a..b (inclusive), fading in and out over `edge` frames. Returns a new motion."""
    from scipy.ndimage import gaussian_filter1d
    out = m.copy()
    T_ = len(m)
    a, b = max(0, int(a)), min(T_ - 1, int(b))
    if b - a < 2:
        return out
    sigma = float(strength)
    w = np.zeros(T_)
    w[a:b + 1] = 1
    for i in range(1, edge + 1):
        x = 1 - i / (edge + 1)
        x = x * x * (3 - 2 * x)
        if a - i >= 0:
            w[a - i] = max(w[a - i], x)
        if b + i < T_:
            w[b + i] = max(w[b + i], x)
    q = mat2quat(m.R)
    qs = _smooth_q(q, sigma)
    q = np.where((np.sum(q * qs, -1) < 0)[..., None], -q, q)
    qn = q * (1 - w)[:, None, None] + qs * w[:, None, None]
    out.R = quat2mat(qn / np.linalg.norm(qn, axis=-1, keepdims=True))
    rs = gaussian_filter1d(m.root, sigma, axis=0, mode="nearest")
    out.root = m.root * (1 - w)[:, None] + rs * w[:, None]
    if m.fingers is not None:
        f = m.fingers.astype(float)
        fs = _smooth_q(f, sigma)
        f = np.where((np.sum(f * fs, -1) < 0)[..., None], -f, f)
        fn = f * (1 - w)[:, None, None, None] + fs * w[:, None, None, None]
        out.fingers = (fn / np.linalg.norm(fn, axis=-1, keepdims=True)).astype(np.float32)
    if m.face is not None:
        fc = gaussian_filter1d(m.face.astype(float), sigma * .5, axis=0, mode="nearest")
        out.face = (m.face * (1 - w)[:, None] + fc * w[:, None]).astype(np.float32)
    return out
