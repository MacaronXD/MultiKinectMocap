"""Multi-view fusion: triangulation, body-based calibration, floor, whole-take refinement.

Observation arrays: uv [V,N,2] normalised image coordinates, w [V,N] confidence 0..1,
z [V,N] joint depth from the sensor (0 = none).  Cameras: R [V,3,3], t [V,3] with Xcam = R X + t.
"""
import numpy as np
from scipy.linalg import solveh_banded

from .i18n import T as msg
from .skeleton import FLIP, I, MIRROR_PAIR, NJ, RIGID

F = 1070.0          # focal length in px, turns normalised residuals into colour pixels
SIG_PX = 4.0
SIG_Z = 0.045


def _residuals(R, t, X, uv, z):
    Xc = np.einsum("vij,nj->vni", R, X) + t[:, None]
    zc = np.where(Xc[..., 2] > .15, Xc[..., 2], np.nan)
    p = Xc[..., :2] / zc[..., None]
    return Xc, zc, (p - uv) * (F / SIG_PX), (zc - z) / SIG_Z


def triangulate(R, t, uv, w, z, prior=None, sig_prior=.15, iters=6):
    """Robust point fusion. Returns X [N,3] (NaN when unsupported) and support [N] (sum of weights)."""
    V, N = w.shape
    w = np.where(np.isfinite(uv).all(-1), w, 0.)
    uv = np.nan_to_num(uv)
    hz = (z > 0) & (w > 0)
    # start: weighted mean of the depth-lifted points, otherwise linear triangulation
    ray = np.concatenate([uv, np.ones((V, N, 1))], -1)
    P = np.einsum("vji,vnj->vni", R, ray * z[..., None] - t[:, None])
    C = -np.einsum("vji,vj->vi", R, t)
    d = np.einsum("vji,vnj->vni", R, ray)
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    M = np.eye(3) - d[..., :, None] * d[..., None, :]
    A = np.einsum("vn,vnij->nij", w, M)
    b = np.einsum("vn,vnij,vj->ni", w, M, C)
    # depth only fixes the component along the ray
    wz = w * hz
    along = np.einsum("vni,vni->vn", P, d)
    A += np.einsum("vn,vni,vnj->nij", wz * .05, d, d)
    b += np.einsum("vn,vn,vni->ni", wz * .05, along, d)
    if prior is not None:
        ok = np.isfinite(prior).all(1)
        A[ok] += np.eye(3) * 1e-3
        b[ok] += 1e-3 * prior[ok]
    nv = (w > .05).sum(0)
    good = (nv >= 2) | (hz.any(0))
    A += np.eye(3) * 1e-9
    X = np.linalg.solve(A, b[..., None])[..., 0]
    for it in range(iters):
        Xc, zc, r, rz = _residuals(R, t, X, uv, z)
        c = [16., 10., 6., 4., 3., 3.][min(it, 5)]
        e2 = np.nan_to_num((r**2).sum(-1), nan=1e6)
        wr = w / (1 + e2 / c**2)**2
        wd = np.where(hz, w, 0) / (1 + np.nan_to_num(rz, nan=1e3)**2 / c**2)**2
        iz = np.nan_to_num(1 / zc, nan=0.)
        J = np.zeros((V, N, 3, 3))
        pu = Xc[..., :2] * iz[..., None]
        k = F / SIG_PX
        J[..., 0, :] = k * iz[..., None] * (R[:, None, 0] - pu[..., 0:1] * R[:, None, 2])
        J[..., 1, :] = k * iz[..., None] * (R[:, None, 1] - pu[..., 1:2] * R[:, None, 2])
        J[..., 2, :] = R[:, None, 2] / SIG_Z
        W = np.stack([wr, wr, wd], -1)
        e = np.nan_to_num(np.concatenate([r, rz[..., None]], -1))
        H = np.einsum("vnki,vnk,vnkj->nij", J, W, J)
        g = np.einsum("vnki,vnk,vnk->ni", J, W, e)
        if prior is not None:
            H[ok] += np.eye(3) / sig_prior**2 * .2
            g[ok] += (X[ok] - prior[ok]) / sig_prior**2 * .2
        H += np.eye(3) * 1e-6
        s = np.linalg.solve(H, g[..., None])[..., 0]
        n = np.linalg.norm(s, axis=1, keepdims=True)
        X = X - s * np.minimum(1, .5 / np.maximum(n, 1e-9))
    sup = wr.sum(0) + .5 * wd.sum(0)
    good &= sup > .12
    X[~good] = np.nan
    return X, np.where(good, sup, 0)


def fix_swaps(R, t, uv, w, z, pred):
    """Undo whole-body left/right mix-ups of single views, judged against a predicted pose [J,3]."""
    Xc = np.einsum("vij,nj->vni", R, pred) + t[:, None]
    p = Xc[..., :2] / np.maximum(Xc[..., 2:], .2)
    side = np.arange(NJ) != FLIP
    side &= np.isfinite(pred).all(1)
    for v in range(len(R)):
        e = lambda q, ww: (np.minimum(np.linalg.norm(q - p[v], axis=-1) * F, 80) * ww)[side].sum() / max(ww[side].sum(), 1e-6)
        if w[v][side].sum() < 2:
            continue
        a, b = e(uv[v], w[v]), e(uv[v][FLIP], w[v][FLIP])
        if b + 12 < a and b < .6 * a:
            uv[v], w[v], z[v] = uv[v][FLIP].copy(), w[v][FLIP].copy(), z[v][FLIP].copy()


# ---------------------------------------------------------------- calibration
def kabsch(A, C, w=None):
    """R,t with C ~ R A + t."""
    w = np.ones(len(A)) if w is None else w
    w = w / w.sum()
    ma, mc = w @ A, w @ C
    U, _, Vt = np.linalg.svd((A - ma).T @ ((C - mc) * w[:, None]))
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, mc - R @ ma


def _ransac(A, C, rng, thr=.12, n=400):
    best = None
    for _ in range(n):
        i = rng.choice(len(A), 4, replace=False)
        R, t = kabsch(A[i], C[i])
        m = np.linalg.norm(A @ R.T + t - C, axis=1) < thr
        if best is None or m.sum() > best.sum():
            best = m
    for _ in range(3):
        R, t = kabsch(A[best], C[best])
        best = np.linalg.norm(A @ R.T + t - C, axis=1) < thr
    return R, t, best


def rodrigues(r):
    th = np.linalg.norm(r)
    K = np.array([[0, -r[2], r[1]], [r[2], 0, -r[0]], [-r[1], r[0], 0]])
    if th < 1e-9:
        return np.eye(3) + K
    return np.eye(3) + np.sin(th) / th * K + (1 - np.cos(th)) / th**2 * K @ K


class CalibError(Exception):
    pass


CAL_J = np.array([I[n] for n in ("nose", "lsho", "rsho", "lelb", "relb", "lwri", "rwri", "lhip", "rhip", "lknee",
                                 "rknee", "lank", "rank", "neck", "hip", "lbtoe", "rbtoe", "lheel", "rheel")])


def calibrate(uv, w, z, duv=None, progress=None):
    """Relative camera poses from a person moving through the shared volume.

    uv [V,T,J,2], w/z [V,T,J], duv = d(uv)/dt [V,T,J,2] (enables per-camera clock offsets).
    Returns R [V,3,3], t [V,3] (camera 0 = identity), dt [V] seconds, stats dict."""
    V, T, _ = w.shape
    if V == 1:                                           # nothing to align; the floor is found afterwards
        return np.eye(3)[None], np.zeros((1, 3)), np.zeros(1), {"px": [0.], "points": 0, "depth_mm": 0.}
    uv, w, z = uv[:, :, CAL_J], w[:, :, CAL_J].copy(), z[:, :, CAL_J]
    J = uv.shape[2]
    w[w < .45] = 0
    P = np.concatenate([uv, np.ones((V, T, J, 1))], -1) * z[..., None]
    rng = np.random.default_rng(0)
    pair = {}
    for a in range(V):
        for b in range(a + 1, V):
            m = (w[a] > 0) & (w[b] > 0) & (z[a] > 0) & (z[b] > 0)
            if m.sum() < 60 or m.any(1).sum() < 10:
                continue
            A, C = P[a][m], P[b][m]
            if len(A) > 5000:
                i = rng.choice(len(A), 5000, replace=False)
                A, C = A[i], C[i]
            R, t, inl = _ransac(A, C, rng)
            if inl.mean() > .35:
                pair[(a, b)] = (R, t, int(inl.sum()))
    Rv, tv, done = np.tile(np.eye(3), (V, 1, 1)), np.zeros((V, 3)), {0}
    while len(done) < V:
        c = [(n, a, b, R, t) for (a, b), (R, t, n) in pair.items() if (a in done) != (b in done)]
        if not c:
            miss = [str(i + 1) for i in range(V) if i not in done]
            raise CalibError(msg("カメラ{v0}と他のカメラに、同時に体が写っている場面が足りません。全カメラから全身が見える中央付近で、もう一度ゆっくり歩いてください。", v0=', '.join(miss)))
        n, a, b, R, t = max(c, key=lambda q: q[0])
        if a in done:
            Rv[b], tv[b] = R @ Rv[a], R @ tv[a] + t
            done.add(b)
        else:
            Rv[a], tv[a] = R.T @ Rv[b], R.T @ (tv[b] - t)
            done.add(a)
    # bundle adjustment, points eliminated (Schur complement)
    N = T * J
    u, ww, zz = uv.reshape(V, N, 2), w.reshape(V, N), z.reshape(V, N)
    du = None if duv is None else np.nan_to_num(duv[:, :, CAL_J].reshape(V, N, 2))
    keep = (ww > 0).sum(0) >= 2
    u, ww, zz = np.nan_to_num(u[:, keep]), ww[:, keep], zz[:, keep]
    du = np.zeros_like(u) if du is None else du[:, keep]
    if u.shape[1] > 12000:
        i = np.sort(rng.choice(u.shape[1], 12000, replace=False))
        u, ww, zz, du = u[:, i], ww[:, i], zz[:, i], du[:, i]
    dt = np.zeros(V)
    X, _ = triangulate(Rv, tv, u, ww, zz)
    X = np.where(np.isfinite(X), X, 0)
    k = F / SIG_PX
    np_ = 7 * V
    for it in range(40):
        ut = u + du * dt[:, None, None]
        Xc, zc, r, rz = _residuals(Rv, tv, X, ut, zz)
        c = max(3., 14. * .8**it)
        wr = ww / (1 + np.nan_to_num((r**2).sum(-1), nan=1e6) / c**2)**2
        wd = .6 * np.where(zz > 0, ww, 0) / (1 + np.nan_to_num(rz, nan=1e3)**2 / c**2)**2
        W = np.stack([wr, wr, wd], -1)
        iz = np.nan_to_num(1 / zc)
        pu = Xc[..., :2] * iz[..., None]
        n = u.shape[1]
        Jc = np.zeros((V, n, 3, 3))                     # d residual / d Xcam
        Jc[..., 0, 0] = Jc[..., 1, 1] = k * iz
        Jc[..., 0, 2], Jc[..., 1, 2] = -k * iz * pu[..., 0], -k * iz * pu[..., 1]
        Jc[..., 2, 2] = 1 / SIG_Z
        Jx = np.einsum("vnij,vjk->vnik", Jc, Rv)
        RX = Xc - tv[:, None]
        S = np.zeros((V, n, 3, 3))                      # -[RX]x
        S[..., 0, 1], S[..., 0, 2], S[..., 1, 2] = RX[..., 2], -RX[..., 1], RX[..., 0]
        S[..., 1, 0], S[..., 2, 0], S[..., 2, 1] = -RX[..., 2], RX[..., 1], -RX[..., 0]
        Jp = np.zeros((V, n, 3, 7))
        Jp[..., :3] = np.einsum("vnij,vnjk->vnik", Jc, S)
        Jp[..., 3:6] = Jc
        Jp[..., :2, 6] = -du * k
        e = np.nan_to_num(np.concatenate([r, rz[..., None]], -1))
        Hx = np.einsum("vnki,vnk,vnkj->nij", Jx, W, Jx) + np.eye(3) * 1e-3
        gx = np.einsum("vnki,vnk,vnk->ni", Jx, W, e)
        Hi = np.linalg.inv(Hx)
        E = np.einsum("vnki,vnk,vnkj->vnij", Jp, W, Jx)
        H = np.zeros((np_, np_))
        g = np.zeros(np_)
        Ei = np.einsum("vnij,njk->vnik", E, Hi)
        for a in range(V):
            sa = slice(7 * a, 7 * a + 7)
            H[sa, sa] += np.einsum("nki,nk,nkj->ij", Jp[a], W[a], Jp[a])
            g[sa] += np.einsum("nki,nk,nk->i", Jp[a], W[a], e[a]) - np.einsum("nij,nj->i", Ei[a], gx)
            for b in range(V):
                H[sa, 7 * b:7 * b + 7] -= np.einsum("nik,njk->ij", Ei[a], E[b])
        H[np.arange(np_), np.arange(np_)] += 1e-6 + 1e-6 * np.diag(H)
        for a in range(V):
            H[7 * a + 6, 7 * a + 6] += 1 / .02**2        # clocks agree within ~20 ms a priori
            g[7 * a + 6] += dt[a] / .02**2
        fr = np.r_[np.arange(7, np_)]                    # camera 0 is the reference
        s = np.zeros(np_)
        s[fr] = np.linalg.solve(H[np.ix_(fr, fr)], g[fr])
        dx = np.einsum("nij,nj->ni", Hi, gx - np.einsum("vnij,vi->nj", E, s.reshape(V, 7)))
        X -= np.clip(dx, -.3, .3)
        for a in range(1, V):
            p = s[7 * a:7 * a + 7]
            Rv[a] = rodrigues(-p[:3]) @ Rv[a]
            tv[a] -= p[3:6]
            dt[a] = np.clip(dt[a] - p[6], -.06, .06)
        if progress:
            progress((it + 1) / 40)
        if it > 18 and np.abs(s).max() < 1e-6:
            break
    ut = u + du * dt[:, None, None]
    _, _, r, rz = _residuals(Rv, tv, X, ut, zz)
    e = np.linalg.norm(r, axis=-1) * SIG_PX
    px = [float(np.nanmedian(e[v][ww[v] > 0])) for v in range(V)]
    return Rv, tv, dt, {"px": px, "points": int(n), "depth_mm": float(np.nanmedian(np.abs(rz[(zz > 0) & (ww > 0)])) * SIG_Z * 1e3)}


def find_floor(cloud, up, feet, guess=None):
    """Plane n.x + d = 0 (n up) below the performer. cloud [N,3], up unit vector, feet [M,3] heel/toe points."""
    rng = np.random.default_rng(0)
    lo = np.percentile(feet @ up, 10) if len(feet) else guess    # guess: floor height along up, legs out of view
    c = cloud[np.abs(cloud @ up - lo) < .25]
    best, bs = None, 0
    if len(c) > 200:
        for _ in range(600):
            p = c[rng.choice(len(c), 3, replace=False)]
            n = np.cross(p[1] - p[0], p[2] - p[0])
            l = np.linalg.norm(n)
            if l < .02:
                continue
            n = n / l * np.sign(n @ up)
            if n @ up < .9:
                continue
            s = (np.abs((c - p[0]) @ n) < .02).sum()
            if s > bs:
                best, bs = (n, p[0]), s
    if best is not None and bs > .15 * len(c):
        n, p = best
        for _ in range(4):
            q = c[np.abs((c - p) @ n) < .02]
            p = q.mean(0)
            n = np.linalg.svd(q - p, full_matrices=False)[2][2]
            n = n * np.sign(n @ up)
        return n, -float(n @ p), True
    return up, -float(lo - .02), False             # fall back to the feet


def to_world(Rv, tv, n, d, center):
    """Re-express cameras in the floor frame: Y up, origin under `center`, +Z towards camera 0."""
    c0 = -Rv[0].T @ tv[0]
    z = c0 - center
    z = z - n * (z @ n)
    z /= np.linalg.norm(z)
    x = np.cross(n, z)
    Rw = np.stack([x, n, z])                        # old -> world
    o = center - n * (n @ center + d)
    R2 = Rv @ Rw.T
    return R2, tv + np.einsum("vij,j->vi", Rv, o), Rw, o


# ---------------------------------------------------------------- whole-take refinement
def _fill(X):
    X = X.copy()
    T = np.arange(len(X))
    for j in range(X.shape[1]):
        ok = np.isfinite(X[:, j, 0])
        if not ok.any():
            X[:, j] = np.nan
            continue
        for c in range(3):
            X[:, j, c] = np.interp(T, T[ok], X[ok, j, c])
    m = np.isnan(X[:, :, 0])
    if m.any():
        X[m] = np.repeat(np.nanmean(X, 1)[:, None], X.shape[1], 1)[m]
    return X


def foot_contacts(X, fps):
    """Boolean [T,J] for heel/toe points standing still on the floor."""
    out = np.zeros(X.shape[:2], bool)
    for n in ("lheel", "rheel", "lbtoe", "rbtoe", "lstoe", "rstoe"):
        p = X[:, I[n]]
        v = np.linalg.norm(np.gradient(p, axis=0), axis=1) * fps
        v = np.convolve(v, np.ones(3) / 3, "same")
        low = p[:, 1] < max(np.percentile(p[:, 1], 15), 0) + .035
        c = low & (v < .22)
        c = np.convolve(c, np.ones(5), "same") >= 3
        out[:, I[n]] = c & low
    return out


def refine(R, t, uv, w, z, fps, smooth=1.0, contacts=True, progress=None, ignore=()):
    """Solve the whole take at once: reprojection + depth + constant bone lengths + smooth motion + planted feet.

    uv [V,T,J,2], w/z [V,T,J].  Returns X [T,J,3]."""
    V, T, J = w.shape
    w = np.where(np.isfinite(uv).all(-1), w, 0.)
    if len(ignore):
        w[:, :, list(ignore)] = 0
    X, sup = triangulate(R, t, uv.reshape(V, -1, 2), w.reshape(V, -1), z.reshape(V, -1))
    X = X.reshape(T, J, 3)
    # second look at left/right mix-ups, now against the consensus of all views
    Xs = _fill(X)
    if T > 9:
        from scipy.ndimage import median_filter
        Xs = median_filter(Xs, (9, 1, 1), mode="nearest")
        uv, w, z = uv.copy(), w.copy(), z.copy()
        for f in range(T):
            a, b, c = uv[:, f].copy(), w[:, f].copy(), z[:, f].copy()
            fix_swaps(R, t, a, b, c, Xs[f])
            uv[:, f], w[:, f], z[:, f] = a, b, c
        X, sup = triangulate(R, t, uv.reshape(V, -1, 2), w.reshape(V, -1), z.reshape(V, -1), prior=Xs.reshape(-1, 3),
                             sig_prior=.3)
        X = X.reshape(T, J, 3)
    seen = np.isfinite(X[..., 0])
    X = _fill(X)
    uv0 = np.nan_to_num(uv)
    acc = np.full(J, .010 / smooth)
    for n in ("lwri", "rwri", "lbtoe", "rbtoe", "lstoe", "rstoe"):
        acc[I[n]] = .016 / smooth
    for n in ("hip", "lhip", "rhip", "neck", "lsho", "rsho"):
        acc[I[n]] = .006 / smooth
    for n in ("nose", "leye", "reye", "lear", "rear", "head"):
        acc[I[n]] = .005 / smooth
    acc *= (30 / fps)**2
    keep = [i for i, r in enumerate(RIGID) if r[0] not in ignore and r[1] not in ignore]   # joints not solved here
    ra, rb = np.array([RIGID[i][0] for i in keep]), np.array([RIGID[i][1] for i in keep])
    rs = np.array([RIGID[i][2] for i in keep])
    back = {k: j for j, k in enumerate(keep)}
    mir = np.array([back.get(MIRROR_PAIR.get(k, k), j) for j, k in enumerate(keep)])
    both = seen[:, ra] & seen[:, rb]
    D = 3 * J
    n = T * D
    bw = 2 * D + 3
    con = np.zeros((T, J), bool)
    idx = np.arange(n).reshape(T, J, 3)
    nit = 14
    for it in range(nit):
        if contacts and it >= 7 and it in (7, 10):
            con = foot_contacts(X, fps)
        ab = np.zeros((bw, n))
        g = np.zeros(n)
        Xf = X.reshape(-1, 3)
        Xc, zc, r, rz = _residuals(R, t, Xf, uv0.reshape(V, -1, 2), z.reshape(V, -1))
        c = [8, 6, 5, 4][min(it, 3)]
        wf = w.reshape(V, -1)
        wr = wf / (1 + np.nan_to_num((r**2).sum(-1), nan=1e6) / c**2)**2
        wd = np.where(z.reshape(V, -1) > 0, wf, 0) / (1 + np.nan_to_num(rz, nan=1e3)**2 / c**2)**2
        iz = np.nan_to_num(1 / zc)
        pu = Xc[..., :2] * iz[..., None]
        k = F / SIG_PX
        Jx = np.empty((V, T * J, 3, 3))
        Jx[..., 0, :] = k * iz[..., None] * (R[:, None, 0] - pu[..., 0:1] * R[:, None, 2])
        Jx[..., 1, :] = k * iz[..., None] * (R[:, None, 1] - pu[..., 1:2] * R[:, None, 2])
        Jx[..., 2, :] = R[:, None, 2] / SIG_Z
        W = np.stack([wr, wr, wd], -1)
        H = np.einsum("vnki,vnk,vnkj->nij", Jx, W, Jx) + np.eye(3) * 1e-4
        g += np.einsum("vnki,vnk,vnk->ni", Jx, W, np.nan_to_num(np.concatenate([r, rz[..., None]], -1))).ravel()
        base = np.arange(T * J) * 3
        for a in range(3):
            for b in range(a + 1):
                ab[a - b, base + b] += H[:, a, b]
        # constant bone lengths, left = right
        d = X[:, rb] - X[:, ra]
        l = np.linalg.norm(d, axis=-1)
        L = np.array([np.median(l[both[:, i], i]) if both[:, i].sum() > 10 else np.median(l[:, i]) for i in range(len(ra))])
        L = (L + L[mir]) / 2
        dh = d / np.maximum(l, 1e-6)[..., None]
        s2 = 1 / rs**2 * min(1, .1 + it * .2)
        rr = (l - L)
        wh = s2 / (1 + (rr / .05)**2)
        O = dh[..., :, None] * dh[..., None, :] * wh[..., None, None]
        for i in range(len(ra)):
            A, Bj = idx[:, ra[i], 0], idx[:, rb[i], 0]
            hi, lo = (A, Bj) if ra[i] > rb[i] else (Bj, A)
            for a in range(3):
                for b in range(3):
                    if a >= b:
                        ab[a - b, A + b] += O[:, i, a, b]
                        ab[a - b, Bj + b] += O[:, i, a, b]
                    ab[(hi - lo)[0] + a - b, lo + b] -= O[:, i, a, b]
                q = wh[:, i] * rr[:, i] * dh[:, i, a]
                g[Bj + a] += q
                g[A + a] -= q
        # smooth motion (second differences)
        if T > 2:
            ia = np.repeat(1 / acc**2, 3)
            q = (X[2:] - 2 * X[1:-1] + X[:-2]).reshape(T - 2, D) * ia
            G = g.reshape(T, D)
            G[:-2] += q
            G[1:-1] -= 2 * q
            G[2:] += q
            dg = ab[0].reshape(T, D)
            dg[:-2] += ia
            dg[1:-1] += 4 * ia
            dg[2:] += ia
            o1, o2 = ab[D].reshape(T, D), ab[2 * D].reshape(T, D)
            o1[:-2] -= 2 * ia
            o1[1:-1] -= 2 * ia
            o2[:-2] += ia
        # planted feet: no sliding, constant height
        if con.any():
            pair = con[1:] & con[:-1]
            sv = 1 / .0015**2
            for j in np.flatnonzero(con.any(0)):
                f = np.flatnonzero(pair[:, j])
                for a in range(3):
                    p, q = idx[f, j, a], idx[f + 1, j, a]
                    e = (X[f + 1, j, a] - X[f, j, a]) * sv
                    np.add.at(g, q, e)
                    np.add.at(g, p, -e)
                    ab[0, p] += sv
                    ab[0, q] += sv
                    ab[D, p] -= sv
                f = np.flatnonzero(con[:, j])
                h = np.median(X[f, j, 1])
                ab[0, idx[f, j, 1]] += 1 / .01**2
                g[idx[f, j, 1]] += (X[f, j, 1] - h) / .01**2
        s = solveh_banded(ab, g, lower=True, overwrite_ab=True, check_finite=False)
        s = np.clip(s, -.2, .2)
        X = X - s.reshape(T, J, 3)
        if progress:
            progress((it + 1) / nit)
    return X
