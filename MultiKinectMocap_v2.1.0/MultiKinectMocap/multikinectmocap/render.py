"""Draws a character model in the pose of the app's skeleton. Software rasteriser (numba), so no GPU driver is needed.

Retargeting: the app's skeleton gives a global rotation per bone, identity = T-pose facing +Z.  A model bone mapped
to an app bone gets G = R_app @ C^T, where C turns the app's T-pose bone direction into the model's rest direction
(this also undoes the MMD A-pose).  Bones without a mapping move with their parent."""
import time

import numba as nb
import numpy as np

from .skeleton import BONES, DEFAULT_BODY, NF, B, finger_rest, full_rotations, hip_height


def _arc(a, b):
    """Rotation taking unit vector a onto unit vector b along the shortest arc."""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v, c = np.cross(a, b), float(a @ b)
    if c < -.9999:
        p = np.cross(a, [1., 0, 0]) if abs(a[0]) < .9 else np.cross(a, [0, 1., 0])
        p /= np.linalg.norm(p)
        return 2 * np.outer(p, p) - np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


def _quat(M):
    t = np.trace(M)
    if t > 0:
        s = np.sqrt(t + 1) * 2
        q = np.array([(M[2, 1] - M[1, 2]) / s, (M[0, 2] - M[2, 0]) / s, (M[1, 0] - M[0, 1]) / s, s / 4])
    else:
        i = int(np.argmax(np.diag(M)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = np.sqrt(1 + M[i, i] - M[j, j] - M[k, k]) * 2
        q = np.zeros(4)
        q[i], q[j], q[k], q[3] = s / 4, (M[j, i] + M[i, j]) / s, (M[k, i] + M[i, k]) / s, (M[k, j] - M[j, k]) / s
    return q / np.linalg.norm(q)


def _slerp(A, B, w):
    """Rotation between A (w = 0) and B (w = 1)."""
    if w >= .999:
        return B
    if w <= .001:
        return A
    a, b = _quat(A), _quat(B)
    if a @ b < 0:
        b = -b
    d = np.clip(a @ b, -1, 1)
    th = np.arccos(d)
    q = a if th < 1e-6 else (np.sin((1 - w) * th) * a + np.sin(w * th) * b) / np.sin(th)
    x, y, z, w_ = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w_), 2 * (x * z + y * w_)],
                     [2 * (x * y + z * w_), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w_)],
                     [2 * (x * z - y * w_), 2 * (y * z + x * w_), 1 - 2 * (x * x + y * y)]])


class Rig:
    """Maps the app's skeleton onto one model."""

    def __init__(self, model):
        m = self.m = model
        K = len(m.P)
        self.src = np.full(K, -1)                        # app bone driving each model bone (-1: follow the parent)
        self.C = np.repeat(np.eye(3)[None], K, 0)
        ank = DEFAULT_BODY.get("ankle", .07)
        d_app = {"Hand": None, "Foot": np.array([0, -(ank - .02), .134])}
        for s, x in (("Left", 1.), ("Right", -1.)):
            for b, child in (("Shoulder", "UpperArm"), ("UpperArm", "LowerArm"), ("LowerArm", "Hand"),
                             ("UpperLeg", "LowerLeg"), ("LowerLeg", "Foot"), ("Hand", None), ("Foot", None)):
                k = m.hum.get(s + b)
                if k is None:
                    continue
                if b == "Hand":
                    t = m.hand.get(s)
                    da = np.array([x, 0, 0])
                elif b == "Foot":
                    t = m.toe.get(s)
                    da = d_app["Foot"]
                else:
                    t = m.hum.get(s + child)
                    da = np.array([x, 0, 0]) if "Arm" in b or b == "Shoulder" else np.array([0, -1., 0])
                if t is not None and np.linalg.norm(m.P[t] - m.P[k]) > 1e-4:
                    self.C[k] = _arc(da, m.P[t] - m.P[k])
                elif b == "Hand" and s + "LowerArm" in m.hum:
                    self.C[k] = self.C[m.hum[s + "LowerArm"]]
        # fingers: driven by the app's finger joints (index len(BONES) + 15 side + joint)
        nb = len(BONES)
        fing = getattr(m, "fing", {})
        for side in (0, 1):
            sg = 1. if side == 0 else -1.
            D, _ = finger_rest(sg)
            hk = m.hum.get(("Left", "Right")[side] + "Hand")
            for i in range(NF):
                k = fing.get((side, i))
                if k is None:
                    continue
                f, j = divmod(i, 3)
                t = fing.get((side, i + 1)) if j < 2 else getattr(m, "ftip", {}).get((side, f))
                if t is None:
                    ch = np.flatnonzero(np.asarray(m.parent) == k)
                    t = int(ch[0]) if len(ch) else None
                if t is not None and np.linalg.norm(m.P[t] - m.P[k]) > 1e-5:
                    self.C[k] = _arc(D[i], m.P[t] - m.P[k])
                elif (side, i - 1) in fing and j > 0:
                    pk = fing[(side, i - 1)]
                    self.C[k] = self.C[pk] @ _arc(D[i - 1], D[i]).T if np.linalg.norm(D[i] - D[i - 1]) > 1e-6 else self.C[pk]
                elif hk is not None:
                    self.C[k] = self.C[hk]
                self.src[k] = nb + NF * side + i
        for name, k in m.hum.items():
            self.src[k] = B[name]
        for k, name in m.extra.items():
            self.src[k] = B[name]
            self.C[k] = self.C[m.hum[name]]
        # parents before children
        depth = np.zeros(K, int)
        for k in range(K):
            p, n = m.parent[k], 0
            while 0 <= p < K and n < K:
                p, n = m.parent[p], n + 1
            depth[k] = n
        self.order = np.argsort(depth, kind="stable")
        self.cons = [c for c in getattr(m, "cons", []) if self.src[c[0]] < 0]
        self.CT = self.C.transpose(0, 2, 1).copy()
        self.lul, self.rul = m.hum["LeftUpperLeg"], m.hum["RightUpperLeg"]

    def skin(self, root, R, body):
        """Per-bone affine (A [K,3,3], t [K,3]) for the pose: v' = A v + t."""
        G, Pw, s = self.pose(root, R, body)
        A, t = self.affine(G, Pw, s)
        return A, t, Pw

    def affine(self, G, Pw, s):
        A = s * G
        t = Pw - np.einsum("kij,kj->ki", A, self.m.P)
        return A.astype(np.float32), t.astype(np.float32)

    def pose(self, root, R, body):
        """Global delta rotations G [K,3,3], bone heads Pw [K,3] and the model scale for the pose."""
        m = self.m
        K = len(m.P)
        if len(R) == len(BONES):                          # no finger data: a relaxed hand
            R = full_rotations(np.asarray(R))
        s = hip_height(body) / max(m.pivot[1], 1e-3)
        G = np.empty((K, 3, 3))
        Pw = np.empty((K, 3))
        par, P, src = m.parent, m.P, self.src
        fixed = {}
        for rnd in range(2 if self.cons else 1):
            for k in self.order:
                p = par[k]
                if k in fixed:
                    G[k] = fixed[k]
                elif src[k] >= 0:
                    G[k] = R[src[k]] @ self.CT[k]
                elif 0 <= p < K:
                    G[k] = G[p]
                else:
                    G[k] = np.eye(3)
                if 0 <= p < K:
                    Pw[k] = Pw[p] + s * G[p] @ (P[k] - P[p])
                else:
                    Pw[k] = s * (P[k] - m.pivot)
            if rnd == 0:                                  # VRM 1.0 constraints, from the first pass
                for k, kind, so, w in self.cons:
                    p = par[k]
                    Gp = G[p] if 0 <= p < K else np.eye(3)
                    if kind == "aim":
                        d0, d = Gp @ (P[so] - P[k]), Pw[so] - Pw[k]
                        if np.linalg.norm(d0) < 1e-6 or np.linalg.norm(d) < 1e-6:
                            continue
                        Gt = _arc(d0, d) @ Gp
                    else:                                 # rotation / roll: follow the source part of the way
                        Gt = G[so]
                    fixed[k] = _slerp(Gp, Gt, w)
        Pw += np.asarray(root, float) - (Pw[self.lul] + Pw[self.rul]) / 2
        return G, Pw, s


# ------------------------------------------------------------------------------------------------------ kernels

@nb.njit(parallel=True, fastmath=True, cache=True)
def _skin(V, N, J, W, A, t, cam, eye, L, cx, cy, k, sx, sy, iz, shF, shB):
    for i in nb.prange(V.shape[0]):
        px = py = pz = nx = ny = nz = 0.0
        for j in range(4):
            w = W[i, j]
            if w == 0.0:
                continue
            b = J[i, j]
            px += w * (A[b, 0, 0] * V[i, 0] + A[b, 0, 1] * V[i, 1] + A[b, 0, 2] * V[i, 2] + t[b, 0])
            py += w * (A[b, 1, 0] * V[i, 0] + A[b, 1, 1] * V[i, 1] + A[b, 1, 2] * V[i, 2] + t[b, 1])
            pz += w * (A[b, 2, 0] * V[i, 0] + A[b, 2, 1] * V[i, 1] + A[b, 2, 2] * V[i, 2] + t[b, 2])
            nx += w * (A[b, 0, 0] * N[i, 0] + A[b, 0, 1] * N[i, 1] + A[b, 0, 2] * N[i, 2])
            ny += w * (A[b, 1, 0] * N[i, 0] + A[b, 1, 1] * N[i, 1] + A[b, 1, 2] * N[i, 2])
            nz += w * (A[b, 2, 0] * N[i, 0] + A[b, 2, 1] * N[i, 1] + A[b, 2, 2] * N[i, 2])
        qx, qy, qz = px - eye[0], py - eye[1], pz - eye[2]
        x = cam[0, 0] * qx + cam[0, 1] * qy + cam[0, 2] * qz
        y = cam[1, 0] * qx + cam[1, 1] * qy + cam[1, 2] * qz
        z = cam[2, 0] * qx + cam[2, 1] * qy + cam[2, 2] * qz
        if z > .05:
            iz[i] = 1.0 / z
            sx[i] = cx + x / z * k
            sy[i] = cy - y / z * k
        else:
            iz[i] = -1.0
            sx[i] = 0.0
            sy[i] = 0.0
        nn = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-9
        d = (nx * L[0] + ny * L[1] + nz * L[2]) / nn
        # soft two-tone shading in the MMD spirit
        shF[i] = .80 + .20 * min(1.0, max(0.0, (d + .15) * 2.5))
        shB[i] = .80 + .20 * min(1.0, max(0.0, (-d + .15) * 2.5))


@nb.njit(fastmath=True, inline="always")
def _tex(td, off, w, h, u, v, out):
    u = (u - np.floor(u)) * w - .5
    v = (v - np.floor(v)) * h - .5
    x0 = int(np.floor(u))
    y0 = int(np.floor(v))
    fx = u - x0
    fy = v - y0
    x1 = (x0 + 1) % w
    y1 = (y0 + 1) % h
    x0 %= w
    y0 %= h
    for c in range(4):
        a = td[off + (y0 * w + x0) * 4 + c] * (1 - fx) + td[off + (y0 * w + x1) * 4 + c] * fx
        b = td[off + (y1 * w + x0) * 4 + c] * (1 - fx) + td[off + (y1 * w + x1) * 4 + c] * fx
        out[c] = (a * (1 - fy) + b * fy) * (1.0 / 255.0)


@nb.njit(parallel=True, fastmath=True, cache=True)
def _raster(sx, sy, iz, uv, shF, shB, F, fm, mtex, mcol, mmode, mcut, mcull, toff, tw, th, td, out, zb, nbands):
    H, Wd = zb.shape
    bh = (H + nbands - 1) // nbands
    for bi in nb.prange(nbands):
        y0b = bi * bh
        y1b = min(H, y0b + bh)
        tx = np.empty(4, np.float32)
        for f in range(F.shape[0]):
            a, b, c = F[f, 0], F[f, 1], F[f, 2]
            za, zbb, zc = iz[a], iz[b], iz[c]
            if za <= 0 or zbb <= 0 or zc <= 0:
                continue
            ax, ay, bx, by, cx, cy = sx[a], sy[a], sx[b], sy[b], sx[c], sy[c]
            ymin = max(y0b, int(np.floor(min(ay, min(by, cy)))))
            ymax = min(y1b - 1, int(np.ceil(max(ay, max(by, cy)))))
            if ymin > ymax:
                continue
            xmin = max(0, int(np.floor(min(ax, min(bx, cx)))))
            xmax = min(Wd - 1, int(np.ceil(max(ax, max(bx, cx)))))
            if xmin > xmax:
                continue
            area = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
            if abs(area) < 1e-9:
                continue
            front = area < 0
            m = fm[f]
            if mcull[m] and not front:
                continue
            ia = 1.0 / area
            sh_a = shF[a] if front else shB[a]
            sh_b = shF[b] if front else shB[b]
            sh_c = shF[c] if front else shB[c]
            ti = mtex[m]
            mode = mmode[m]
            for y in range(ymin, ymax + 1):
                py = y + .5
                for x in range(xmin, xmax + 1):
                    px = x + .5
                    w0 = ((bx - px) * (cy - py) - (cx - px) * (by - py)) * ia
                    w1 = ((cx - px) * (ay - py) - (ax - px) * (cy - py)) * ia
                    w2 = 1.0 - w0 - w1
                    if w0 < 0 or w1 < 0 or w2 < 0:
                        continue
                    z = w0 * za + w1 * zbb + w2 * zc
                    if z <= zb[y, x]:
                        continue
                    q0 = w0 * za / z
                    q1 = w1 * zbb / z
                    q2 = 1.0 - q0 - q1
                    s = q0 * sh_a + q1 * sh_b + q2 * sh_c
                    if ti >= 0:
                        u = q0 * uv[a, 0] + q1 * uv[b, 0] + q2 * uv[c, 0]
                        v = q0 * uv[a, 1] + q1 * uv[b, 1] + q2 * uv[c, 1]
                        _tex(td, toff[ti], tw[ti], th[ti], u, v, tx)
                    else:
                        tx[0] = tx[1] = tx[2] = tx[3] = 1.0
                    al = tx[3] * mcol[m, 3]
                    if mode == 0:
                        al = 1.0
                    elif mode == 1:
                        if al < mcut[m]:
                            continue
                        al = 1.0
                    elif al < .04:
                        continue
                    r = tx[0] * mcol[m, 0] * s
                    g = tx[1] * mcol[m, 1] * s
                    bb = tx[2] * mcol[m, 2] * s
                    if al >= .999:
                        out[y, x, 0] = r
                        out[y, x, 1] = g
                        out[y, x, 2] = bb
                        out[y, x, 3] = 1.0
                        zb[y, x] = z
                    else:
                        k = 1.0 - al
                        out[y, x, 0] = r * al + out[y, x, 0] * k
                        out[y, x, 1] = g * al + out[y, x, 1] * k
                        out[y, x, 2] = bb * al + out[y, x, 2] * k
                        out[y, x, 3] = al + out[y, x, 3] * k
                        if al > .1:
                            zb[y, x] = z


@nb.njit(parallel=True, fastmath=True, cache=True)
def _to8(out, img):
    for y in nb.prange(out.shape[0]):
        for x in range(out.shape[1]):
            for c in range(4):
                v = out[y, x, c] * 255.0 + .5
                img[y, x, c] = 255 if v > 255 else (0 if v < 0 else int(v))


# ------------------------------------------------------------------------------------------------------ physics

@nb.njit(fastmath=True, cache=True)
def _arcm(a, b, out):
    """out = rotation taking direction a onto direction b (shortest arc)."""
    na = np.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]) + 1e-12
    nb_ = np.sqrt(b[0] * b[0] + b[1] * b[1] + b[2] * b[2]) + 1e-12
    ax, ay, az = a[0] / na, a[1] / na, a[2] / na
    bx, by, bz = b[0] / nb_, b[1] / nb_, b[2] / nb_
    vx, vy, vz = ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx
    c = ax * bx + ay * by + az * bz
    if c < -.9999:
        for i in range(3):
            for j in range(3):
                out[i, j] = 1.0 if i == j else 0.0
        return
    k = 1.0 / (1.0 + c)
    out[0, 0] = 1 - (vy * vy + vz * vz) * k
    out[0, 1] = -vz + vx * vy * k
    out[0, 2] = vy + vx * vz * k
    out[1, 0] = vz + vx * vy * k
    out[1, 1] = 1 - (vx * vx + vz * vz) * k
    out[1, 2] = -vx + vy * vz * k
    out[2, 0] = -vy + vx * vz * k
    out[2, 1] = vx + vy * vz * k
    out[2, 2] = 1 - (vx * vx + vy * vy) * k


@nb.njit(fastmath=True, cache=True)
def _phys(order, parent, kind, P, s, G, Pw, sj, tail0, stiff, drag, grav, hit, cone, cptr, cidx,
          cbone, cpos, cax, crad, cur, prev, dt, reset):
    """One time step over the whole bone tree. kind: 0 = pose given, 1 = follows its parent, 2 = spring."""
    Rm = np.empty((3, 3))
    d0 = np.empty(3)
    nx = np.empty(3)
    for q in range(order.shape[0]):
        k = order[q]
        p = parent[k]
        if p < 0:
            continue
        for i in range(3):
            Pw[k, i] = Pw[p, i] + s * (G[p, i, 0] * (P[k, 0] - P[p, 0]) + G[p, i, 1] * (P[k, 1] - P[p, 1])
                                       + G[p, i, 2] * (P[k, 2] - P[p, 2]))
        if kind[k] == 1:
            G[k] = G[p]
        elif kind[k] == 2:
            j = sj[k]
            for i in range(3):
                d0[i] = s * (G[p, i, 0] * tail0[j, 0] + G[p, i, 1] * tail0[j, 1] + G[p, i, 2] * tail0[j, 2])
            L = np.sqrt(d0[0] * d0[0] + d0[1] * d0[1] + d0[2] * d0[2])
            if L < 1e-6:
                G[k] = G[p]
                continue
            if reset:
                for i in range(3):
                    cur[j, i] = Pw[k, i] + d0[i]
                    prev[j, i] = cur[j, i]
            for i in range(3):                         # Verlet step as in VRM SpringBone
                nx[i] = cur[j, i] + (cur[j, i] - prev[j, i]) * (1 - drag[j]) + d0[i] / L * stiff[j] * s * dt \
                    + grav[j, i] * s * dt
            for it in range(2):
                ln = 0.0
                for i in range(3):
                    nx[i] -= Pw[k, i]
                    ln += nx[i] * nx[i]
                ln = np.sqrt(ln) + 1e-12
                for i in range(3):
                    nx[i] = Pw[k, i] + nx[i] / ln * L
                if it == 1:
                    break
                for ci in range(cptr[j], cptr[j + 1]):    # push the tail out of the body
                    c = cidx[ci]
                    b = cbone[c]
                    cc = np.empty(3)
                    ca = np.empty(3)
                    for i in range(3):
                        cc[i] = Pw[b, i] + s * (G[b, i, 0] * (cpos[c, 0] - P[b, 0]) + G[b, i, 1] * (cpos[c, 1] - P[b, 1])
                                                + G[b, i, 2] * (cpos[c, 2] - P[b, 2]))
                        ca[i] = s * (G[b, i, 0] * cax[c, 0] + G[b, i, 1] * cax[c, 1] + G[b, i, 2] * cax[c, 2])
                    aa = ca[0] * ca[0] + ca[1] * ca[1] + ca[2] * ca[2]
                    u = 0.0
                    if aa > 1e-12:
                        u = ((nx[0] - cc[0]) * ca[0] + (nx[1] - cc[1]) * ca[1] + (nx[2] - cc[2]) * ca[2]) / aa
                        u = min(1.0, max(-1.0, u))
                    dx, dy, dz = nx[0] - cc[0] - ca[0] * u, nx[1] - cc[1] - ca[1] * u, nx[2] - cc[2] - ca[2] * u
                    dd = np.sqrt(dx * dx + dy * dy + dz * dz)
                    r = (crad[c] + hit[j]) * s
                    if dd < r:
                        # out on the side the part rests on, so a leg passing through a skirt does not fold it over
                        rx = Pw[k, 0] + d0[0] - cc[0] - ca[0] * u
                        ry = Pw[k, 1] + d0[1] - cc[1] - ca[1] * u
                        rz = Pw[k, 2] + d0[2] - cc[2] - ca[2] * u
                        if dx * rx + dy * ry + dz * rz < 0 or dd < 1e-9:
                            dx, dy, dz = rx, ry, rz
                            dd2 = np.sqrt(dx * dx + dy * dy + dz * dz)
                            if dd2 < 1e-9:
                                continue
                            nx[0] = cc[0] + ca[0] * u
                            nx[1] = cc[1] + ca[1] * u
                            nx[2] = cc[2] + ca[2] * u
                            dd = 0.0
                            dx, dy, dz = dx / dd2, dy / dd2, dz / dd2
                            nx[0] += dx * r
                            nx[1] += dy * r
                            nx[2] += dz * r
                            continue
                        nx[0] += dx / dd * (r - dd)
                        nx[1] += dy / dd * (r - dd)
                        nx[2] += dz / dd * (r - dd)
            if cone[j] > 0:                             # MMD joint limit: stay within a cone round the rest direction
                ux, uy, uz = d0[0] / L, d0[1] / L, d0[2] / L
                vx, vy, vz = (nx[0] - Pw[k, 0]) / L, (nx[1] - Pw[k, 1]) / L, (nx[2] - Pw[k, 2]) / L
                cth = ux * vx + uy * vy + uz * vz
                if cth < np.cos(cone[j]):
                    wx, wy, wz = vx - ux * cth, vy - uy * cth, vz - uz * cth
                    wn = np.sqrt(wx * wx + wy * wy + wz * wz) + 1e-12
                    cs, sn = np.cos(cone[j]), np.sin(cone[j])
                    nx[0] = Pw[k, 0] + L * (ux * cs + wx / wn * sn)
                    nx[1] = Pw[k, 1] + L * (uy * cs + wy / wn * sn)
                    nx[2] = Pw[k, 2] + L * (uz * cs + wz / wn * sn)
            for i in range(3):
                prev[j, i] = cur[j, i]
                cur[j, i] = nx[i]
                nx[i] -= Pw[k, i]
            _arcm(d0, nx, Rm)
            G[k] = Rm @ G[p]


class Physics:
    """Swaying parts (hair, skirt, chest ...) of one model, simulated on top of the tracked pose."""

    def __init__(self, rig):
        m = rig.m
        K = len(m.P)
        self.kind = np.where(rig.src >= 0, 0, 1).astype(np.int8)
        for c in rig.cons:
            self.kind[c[0]] = 0
        par = np.asarray(m.parent)
        sp = [x for x in m.springs if self.kind[x["bone"]] == 1 and 0 <= par[x["bone"]] < K]
        self.n = len(sp)
        self.sj = np.full(K, -1, np.int64)
        self.tail0 = np.zeros((max(1, self.n), 3))
        self.stiff, self.drag, self.hit, self.cone = (np.zeros(max(1, self.n)) for _ in range(4))
        self.grav = np.zeros((max(1, self.n), 3))
        cl = m.colliders
        self.cbone = np.array([c["bone"] for c in cl] or [0], np.int64)
        self.cpos = np.array([c["c"] for c in cl] or [[0, 0, 0]], float)
        self.cax = np.array([c["ax"] for c in cl] or [[0, 0, 0]], float)
        self.crad = np.array([c["r"] for c in cl] or [0], float)
        ptr, idx = [0], []
        for j, x in enumerate(sp):
            k = x["bone"]
            self.kind[k] = 2
            self.sj[k] = j
            self.tail0[j] = np.asarray(x["tail"]) - m.P[k]
            self.stiff[j], self.drag[j], self.hit[j], self.cone[j] = x["stiff"], x["drag"], x["hit"], x["cone"]
            self.grav[j] = x["grav"]
            if self.cone[j] <= 0:
                self.cone[j] = 1.4                       # VRM has no limit; 80 degrees keeps parts from folding over
            tail = np.asarray(x["tail"])
            for c in x["coll"]:                          # skip a collider the bone already rests inside
                if 0 <= c < len(cl):
                    cc, ax, r = self.cpos[c], self.cax[c], self.crad[c] + x["hit"]
                    aa = ax @ ax
                    u = np.clip((tail - cc) @ ax / aa, -1, 1) if aa > 1e-12 else 0
                    if np.linalg.norm(tail - cc - ax * u) > r * .98:
                        idx.append(c)
            ptr.append(len(idx))
        self.cptr, self.cidx = np.array(ptr, np.int64), np.array(idx or [0], np.int64)
        self.cur, self.prev = np.zeros((max(1, self.n), 3)), np.zeros((max(1, self.n), 3))
        self.order = rig.order.astype(np.int64)
        self.parent = par.astype(np.int64)
        self.P = np.ascontiguousarray(m.P, float)
        self.started = False

    def step(self, G, Pw, s, dt, reset=False):
        """Moves G / Pw (in place) by dt seconds; reset puts every spring back at rest first."""
        reset = reset or not self.started
        self.started = True
        n = max(1, int(np.ceil(dt / (1 / 60.))))
        h = dt / n
        for i in range(n):
            _phys(self.order, self.parent, self.kind, self.P, float(s), G, Pw, self.sj, self.tail0, self.stiff,
                  self.drag, self.grav, self.hit, self.cone, self.cptr, self.cidx, self.cbone, self.cpos, self.cax,
                  self.crad, self.cur, self.prev, h, reset and i == 0)


class ModelView:
    """A loaded model, ready to draw."""

    def __init__(self, model):
        m = self.m = model
        self.rig = Rig(m)
        nm = len(m.mats)
        self.fm = np.zeros(len(m.F), np.int32)
        self.mtex = np.zeros(nm, np.int32)
        self.mcol = np.zeros((nm, 4), np.float32)
        self.mmode = np.zeros(nm, np.int32)
        self.mcut = np.zeros(nm, np.float32)
        self.mcull = np.zeros(nm, np.bool_)
        for i, ma in enumerate(m.mats):
            self.fm[ma["start"]:ma["start"] + ma["count"]] = i
            self.mtex[i], self.mcol[i], self.mmode[i] = ma["tex"], ma["color"], ma["mode"]
            self.mcut[i], self.mcull[i] = ma["cutoff"], ma["cull"]
        keep = self.mcol[self.fm, 3] > .003                # fully transparent materials (often hidden parts)
        self.F, self.fm = np.ascontiguousarray(m.F[keep]), np.ascontiguousarray(self.fm[keep])
        offs, ws, hs, data, o = [], [], [], [], 0
        for t in m.tex:
            offs.append(o)
            hs.append(t.shape[0])
            ws.append(t.shape[1])
            data.append(t.reshape(-1))
            o += t.size
        self.toff = np.array(offs or [0], np.int64)
        self.tw, self.th = np.array(ws or [1], np.int64), np.array(hs or [1], np.int64)
        self.td = np.concatenate(data) if data else np.zeros(4, np.uint8)
        n = len(m.V)
        self.sx, self.sy, self.iz = np.zeros(n, np.float32), np.zeros(n, np.float32), np.zeros(n, np.float32)
        self.shF, self.shB = np.zeros(n, np.float32), np.zeros(n, np.float32)
        self.V, self.N = np.ascontiguousarray(m.V), np.ascontiguousarray(m.N)
        self.J, self.W, self.UV = np.ascontiguousarray(m.J), np.ascontiguousarray(m.W), np.ascontiguousarray(m.UV)
        self.buf = None
        self.feet = None
        self.phys = Physics(self.rig) if self.rig.m.springs else None
        from .face import mmd_table, vrm_table
        names = list(m.morphs)
        self.table = vrm_table(names) if m.kind in ("vrm",) or any(k.startswith("vrm:") for k in names) else \
            mmd_table(set(names) | set(m.groups))
        self.face_key = None
        self.Vm = self.V
        self.physics = True                              # swaying parts on / off
        self.last = None                                 # (pose key, time, A, t, Pw) of the last pose drawn

    def _posed(self, root, R, body):
        """Affine per bone for this pose, with the swaying parts stepped once per new pose (not per repaint)."""
        Ra = np.asarray(R)
        key = (float(root[0]), float(root[1]), float(root[2]), float(Ra[0, 0, 0]), float(Ra[0, 1, 2]), float(Ra[6, 0, 1]),
               len(Ra), float((Ra[:, :, 0] * np.arange(1, len(Ra) + 1)[:, None]).sum()))
        now = time.perf_counter()
        if self.last is not None and self.last[0] == key:
            return self.last[2:]
        G, Pw, s = self.rig.pose(root, R, body)
        if self.phys is not None and self.physics:
            reset = self.last is None or now - self.last[1] > .5 or np.linalg.norm(Pw[0] - self.last[4][0]) > .5
            dt = 1 / 30. if self.last is None else float(np.clip(now - self.last[1], 1 / 120., 1 / 15.))
            self.phys.step(G, Pw, s, dt, reset)
        A, t = self.rig.affine(G, Pw, s)
        self.last = (key, now, A, t, Pw)
        return A, t, Pw

    def reset_physics(self):
        self.last = None

    def set_face(self, w):
        """Expression channel weights (face.CHANNELS) -> morphed rest mesh."""
        from .face import morph_weights
        mw = morph_weights(self.table, w or {})
        key = tuple(sorted((k, round(v, 3)) for k, v in mw.items()))
        if key == self.face_key:
            return
        self.face_key = key
        if not mw:
            self.Vm = self.V
            return
        V = self.V.copy()
        g = self.m.groups
        for nm, wt in mw.items():
            for sub, k in (g[nm] if nm in g else [(nm, 1.0)]):
                d = self.m.morphs.get(sub)
                if d is not None:
                    V[d[0]] += d[1] * (wt * k)
        self.Vm = V

    def render(self, root, R, body, cam, eye, k, w, h):
        """RGBA (premultiplied) uint8 [h,w,4] of the posed model. cam: rows = right, up, forward."""
        if self.buf is None:
            self.buf = Canvas()
        self.buf.begin(w, h)
        self.draw(self.buf, root, R, body, cam, eye, k)
        return self.buf.finish()

    def draw(self, cv, root, R, body, cam, eye, k):
        """Adds the posed model to a canvas shared with other models (one depth buffer: who is in front shows)."""
        w, h = cv.w, cv.h
        A, t, Pw = self._posed(root, R, body)
        self.feet = Pw[[self.rig.lul, self.rig.rul]]
        cam = np.asarray(cam, np.float32)
        L = cam[0] * -.35 + cam[1] * .55 - cam[2] * .75      # key light from the upper left of the viewer
        L = (L / np.linalg.norm(L)).astype(np.float32)
        _skin(self.Vm, self.N, self.J, self.W, A, t, cam, np.asarray(eye, np.float32), L, np.float32(w / 2),
              np.float32(h / 2), np.float32(k), self.sx, self.sy, self.iz, self.shF, self.shB)
        out, zb = cv.out, cv.zb
        _raster(self.sx, self.sy, self.iz, self.UV, self.shF, self.shB, self.F, self.fm, self.mtex, self.mcol, self.mmode,
                self.mcut, self.mcull, self.toff, self.tw, self.th, self.td, out, zb, max(1, nb.get_num_threads() * 3))

    def copy(self):
        """Another view of the same model (its own pose, physics and expression)."""
        v = ModelView.__new__(ModelView)
        v.__dict__.update(self.__dict__)
        v.rig = self.rig
        v.phys = Physics(self.rig) if self.rig.m.springs else None
        n = len(self.m.V)
        v.sx, v.sy, v.iz = np.zeros(n, np.float32), np.zeros(n, np.float32), np.zeros(n, np.float32)
        v.shF, v.shB = np.zeros(n, np.float32), np.zeros(n, np.float32)
        v.buf, v.last, v.face_key, v.Vm = None, None, None, self.V
        return v


class Canvas:
    """Colour + depth buffers several models are drawn into."""

    def __init__(self):
        self.w = self.h = 0
        self.out = self.zb = self.img = None

    def begin(self, w, h):
        if self.out is None or self.out.shape[:2] != (h, w):
            self.out, self.zb = np.zeros((h, w, 4), np.float32), np.zeros((h, w), np.float32)
            self.img = np.zeros((h, w, 4), np.uint8)
        self.w, self.h = w, h
        self.out.fill(0)
        self.zb.fill(0)

    def finish(self):
        _to8(self.out, self.img)
        return self.img


def tpose(body=None):
    """root, R, body of the app's skeleton standing in the T-pose (for previews and warm-up)."""
    body = dict(DEFAULT_BODY if body is None else body)
    return np.array([0, hip_height(body), 0]), np.repeat(np.eye(3)[None], len(BONES), 0), body
