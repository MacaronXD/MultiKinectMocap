"""Several performers: which detection in which camera belongs to which person, kept steady over time.

Each camera reports an unordered list of 2D skeletons (with the depth at each joint).  Every person is predicted
into each camera and matched there (Hungarian), so two people who cross keep their numbers; detections nobody
claims are lifted into the room with the depth picture and start a new person."""
import numpy as np
from scipy.optimize import linear_sum_assignment

from .geometry import triangulate
from .skeleton import I, NJ

CORE = [I[q] for q in ("lsho", "rsho", "lhip", "rhip", "neck", "hip")]
MAXP = 4


def lift_world(R, t, uv, w, z):
    """Joints of one detection placed in the room with their depth (NaN where unknown)."""
    X = np.full((NJ, 3), np.nan)
    ok = (w > .3) & (z > .3)
    if ok.any():
        c = np.concatenate([uv[ok] * z[ok, None], z[ok, None]], 1)
        X[ok] = (c - t) @ R
    return X


def torso(R, t, d):
    """Room position of a detection's torso from the depth picture, or None when unreliable."""
    X = lift_world(R, t, d[1], d[2], d[3])
    c = X[CORE]
    c = c[np.isfinite(c).all(1)]
    if len(c) < 3:
        return None, X
    r = np.median(c, 0)
    if np.linalg.norm(c - r, axis=1).max() > .55:        # depth partly from someone in front
        return None, X
    return r, X


def project(R, t, X):
    """Normalised image coordinates and depth of world points in one camera."""
    c = X @ R.T + t
    with np.errstate(invalid="ignore", divide="ignore"):
        return c[:, :2] / c[:, 2:3], c[:, 2]


class Person:
    def __init__(self, pid, X, t):
        self.id, self.X, self.t = pid, X, t
        self.v = np.zeros(3)
        self.hits, self.born = 1, t
        self.multi = 0                                   # steps seen by two or more cameras (to confirm a newcomer)
        self.src = {}                                    # camera -> track number it was last matched to
        self.confirmed = False

    def root(self):
        r = self.X[I["hip"]]
        if not np.isfinite(r).all():
            r = np.nanmean(self.X[CORE], 0)
        return r

    def predict(self, t):
        dt = min(max(t - self.t, 0), .3)
        return self.X + self.v * dt


class PeopleTracker:
    """Matches detections to people. calib: R [V,3,3], t [V,3] (world -> camera)."""

    def __init__(self, R, t, maxp=MAXP, keep=1.2, gate=.09):
        self.R, self.tc = np.asarray(R), np.asarray(t)
        self.maxp, self.keep, self.gate = maxp, keep, gate
        self.people = []
        self.lost = []                                   # people out of sight for a moment: (person, time lost)

    def _cost(self, p, v, X, d, r=None):
        lid, uv, w, z = d
        q, depth = project(self.R[v], self.tc[v], X)
        ok = (w > .3) & np.isfinite(q).all(1) & (depth > .2)
        if ok.sum() < 4:
            return np.inf
        e = np.linalg.norm(q[ok] - uv[ok], axis=1)
        c = float(np.median(e))                           # a few joints taken from someone else do not count
        if r is not None:                                 # where the depth picture puts this body
            pr = X[I["hip"]] if np.isfinite(X[I["hip"]]).all() else np.nanmean(X[CORE], 0)
            if np.isfinite(pr).all():
                c += .1 * min(float(np.linalg.norm((pr - r)[[0, 2]])), 1.)
        dz = np.abs(z[ok] - depth[ok])[z[ok] > .3]
        if len(dz) >= 3:                                  # same spot in the picture, different distance
            c += .2 * float(np.clip(np.median(dz) - .12, 0, .5))
        if p.src.get(v) == lid:
            c *= .8                                       # the same track as last time: keep it
        return c

    def step(self, t, dets):
        """dets: {camera: [(track number, uv normalised [NJ,2], weight [NJ], depth [NJ])]}.
        Returns {person id: {camera: detection}} for the confirmed people (others are still being checked)."""
        pred = {p.id: p.predict(t) for p in self.people}
        got = {p.id: {} for p in self.people}
        free = []
        for v, ds in dets.items():
            if not ds:
                continue
            left = list(range(len(ds)))
            roots = [torso(self.R[v], self.tc[v], d)[0] for d in ds]
            # people we are sure of choose first; newcomers only get what is left
            for group in ([p for p in self.people if p.confirmed], [p for p in self.people if not p.confirmed]):
                if not group or not left:
                    continue
                C = np.array([[self._cost(p, v, pred[p.id], ds[k], roots[k]) for k in left] for p in group])
                ri, ci = linear_sum_assignment(np.where(np.isfinite(C), C, 1e3))
                taken = set()
                for r, c in zip(ri, ci):
                    if C[r, c] < self.gate:
                        got[group[r].id][v] = ds[left[c]]
                        taken.add(left[c])
                left = [k for k in left if k not in taken]
            free += [(v, ds[k]) for k in left]
        self._births(t, free, pred)
        out = {}
        for p in self.people:
            g = got.get(p.id, {})
            if g:
                p.src = {v: d[0] for v, d in g.items()}
            if p.confirmed and g:
                out[p.id] = g
            elif not p.confirmed and g:
                out.setdefault("_new", {})[p.id] = g
        return out

    def _births(self, t, free, pred):
        """Unclaimed detections far from everyone become new people (grouped across cameras)."""
        pts = []
        for v, d in free:
            r, X = torso(self.R[v], self.tc[v], d)
            if r is None:
                continue
            X = np.where((np.linalg.norm(X - r, axis=1) < 1.1)[:, None], X, np.nan)   # only joints that fit the body
            near = [np.linalg.norm((pred[p.id][I["hip"]] if np.isfinite(pred[p.id][I["hip"]]).all() else p.root())[[0, 2]]
                                   - r[[0, 2]]) for p in self.people]
            if near and min(near) < .45:
                continue
            pts.append((r, v, d, X))
        groups = []
        for r, v, d, X in pts:
            for g in groups:
                if np.linalg.norm(g[0][0][[0, 2]] - r[[0, 2]]) < .4 and all(v != q[1] for q in g):
                    g.append((r, v, d, X))
                    break
            else:
                groups.append([(r, v, d, X)])
        for g in groups:
            if len(g) < 2 and ((g[0][2][2] > .5).sum() < 12 or np.isfinite(g[0][3][CORE]).all(1).sum() < 5):
                continue                                  # one camera alone must see the person clearly
            used = {p.id for p in self.people}
            ids = [i for i in range(self.maxp) if i not in used]
            if not ids:
                break
            with np.errstate(all="ignore"):
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    X = np.nanmedian(np.array([q[3] for q in g]), 0)
            r = g[0][0]
            # someone who just went out of sight near here: give the number back
            back = [(np.linalg.norm(lp.root()[[0, 2]] - r[[0, 2]]), lp) for lp, tl in self.lost
                    if lp.id in ids and t - tl < 4]
            back = [b for b in back if b[0] < .7]
            if back:
                lp = min(back, key=lambda b: b[0])[1]
                self.lost = [q for q in self.lost if q[0] is not lp]
                p = Person(lp.id, np.where(np.isfinite(X), X, lp.X), t)
                p.hits, p.confirmed, p.born = lp.hits, True, lp.born
            else:
                p = Person(ids[0], X, t)
            p.src = {q[1]: q[2][0] for q in g}
            self.people.append(p)

    def update(self, pid, X, t):
        """The fused 3D skeleton of one person at time t (after triangulating its matched detections)."""
        for p in self.people:
            if p.id != pid:
                continue
            ok = np.isfinite(X).all(1)
            if ok.sum() < 4:
                return
            r0 = p.root()
            Xn = np.where(ok[:, None], X, p.X)
            dt = t - p.t
            if dt > 1e-3 and np.isfinite(r0).all():
                r1 = Xn[I["hip"]] if np.isfinite(Xn[I["hip"]]).all() else np.nanmean(Xn[CORE], 0)
                v = (r1 - r0) / dt
                n = np.linalg.norm(v)
                if n > 3:
                    v *= 3 / n
                p.v = .6 * p.v + .4 * v
            p.X, p.t = Xn, t
            p.hits += 1
            if not p.confirmed and p.hits >= 4 and p.multi >= 3:
                p.confirmed = True

    def prune(self, t):
        """Forget people unseen for a while, tentative ones that never firmed up, and doubles of one person."""
        keep = []
        for p in self.people:
            if t - p.t > (self.keep if p.confirmed else .5):
                if p.confirmed:
                    self.lost.append((p, p.t))
                continue
            keep.append(p)
        self.lost = [q for q in self.lost if t - q[1] < 4 and all(q[0].id != p.id for p in keep)]
        out = []
        for p in sorted(keep, key=lambda q: (not q.confirmed, q.born)):
            if any(_same(p, q) for q in out):
                continue
            out.append(p)
        self.people = sorted(out, key=lambda q: q.id)

    def ids(self):
        return [p.id for p in self.people if p.confirmed]

    def solve(self, t, matches, V):
        """Triangulates everyone matched at time t, drops a camera whose match disagrees with the others,
        updates the people and forgets stale ones. Returns {person id: (X, support, matches)} (confirmed only)."""
        new = matches.pop("_new", {})
        res = {}
        for pid, g in list(matches.items()) + list(new.items()):
            p = next((q for q in self.people if q.id == pid), None)
            if p is None:
                continue
            prior = p.predict(t) if p.hits > 2 else None
            if len(g) >= 2:
                p.multi += 1
            X, sup = fuse(self.R, self.tc, g, V, prior)
            for _ in range(2):
                if len(g) < 3:
                    break
                err = {}
                for v, d in g.items():
                    q, dep = project(self.R[v], self.tc[v], X)
                    ok = (d[2] > .3) & np.isfinite(q).all(1)
                    if ok.sum() >= 4:
                        err[v] = float(np.median(np.linalg.norm(q[ok] - d[1][ok], axis=1)))
                if not err:
                    break
                v = max(err, key=err.get)
                if err[v] < self.gate * .8:
                    break
                g = {k: d for k, d in g.items() if k != v}
                X, sup = fuse(self.R, self.tc, g, V, prior)
            self.update(pid, X, t)
            if pid in matches:
                res[pid] = (X, sup, g)
        self.prune(t)
        alive = {q.id for q in self.people if q.confirmed}
        return {k: v for k, v in res.items() if k in alive}


def _same(p, q):
    """Two people that are one: the whole skeleton on top of each other (people can stand close, not inside)."""
    ok = np.isfinite(p.X).all(1) & np.isfinite(q.X).all(1)
    if ok.sum() < 8:
        return np.linalg.norm(p.root()[[0, 2]] - q.root()[[0, 2]]) < .1
    return float(np.median(np.linalg.norm(p.X[ok] - q.X[ok], axis=1))) < .08


def fuse(R, t, dets_by_cam, V, prior=None):
    """Triangulates one person from the detections matched to it ({camera: (lid, uv, w, z)})."""
    uv, w, z = np.zeros((V, NJ, 2)), np.zeros((V, NJ)), np.zeros((V, NJ))
    for v, d in dets_by_cam.items():
        uv[v], w[v], z[v] = d[1], d[2], d[3]
    return triangulate(R, t, uv, w, z, prior=prior)
