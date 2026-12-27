"""Real-time pipeline: capture threads -> 2D pose per view -> fusion thread -> skeleton, VMC, preview."""
import threading
import time
import traceback
from collections import deque

import numpy as np

from .camera import decode, lift
from .frames import MAX_CAMS, RemoteFrame
from .geometry import fix_swaps, triangulate
from .onefilter import OneEuro
from .posenet import DemoMultiTracker, DemoTracker, MultiViewTracker, ViewTracker, weight
from .hands import apply_live
from .skeleton import (DEFAULT_BODY, LEGS, NJ, RADIUS, B, I, Motion, Solver, legs_from_height, measure_body,
                       plant_legs)


class Live:
    """Thread-safe state is read by the UI through `view(i)` and `latest()`."""

    def __init__(self, make_rig, net=None, calib=None, status=None):
        self.net, self.full_calib = net, calib
        self.stop = self.paused = False
        self.error = None
        self.recorder = None
        self.vmc = None
        self.lock = threading.Lock()
        self.slot, self.event = {}, {}
        self.obs, self.prev = {}, {}
        self.views = {}
        self.out = None
        self.track = deque(maxlen=30 * 60 * 20)
        self.rec_from = None
        self.smooth = 1.0
        self.upper, self.height, self.legs = False, 1.65, "stand"                # upper-body mode: legs out of view
        self.face_on, self.face_auto, self.face_cam = True, {}, -1                # blinks / mouth from the picture
        # several performers: count, outputs per person, per-view tracks {camera: {track: deque}}
        self.people, self.outs, self.face_people = 1, {}, {}
        self.hands_on, self.hand_state = True, {}                                  # fingers: person -> both hands
        self.mobs, self.mlast, self.vmcs = {}, {}, {}
        self.fps_cam, self.fps_pose, self.fps_out = {}, {}, _Rate()
        for i in range(MAX_CAMS):
            self.event[i] = threading.Event()
            self.slot[i] = None
            self.obs[i] = deque(maxlen=90)
            self.mobs[i], self.mlast[i] = {}, {}
            self.fps_cam[i], self.fps_pose[i] = _Rate(), _Rate()
        self.rig = make_rig(self._on_frame)
        self.calib = None
        self.set_calib(calib)
        n = len(self.rig.cams)
        self.th = [threading.Thread(target=self._guard, args=(self._view, i), daemon=True) for i in range(n)]
        self.th.append(threading.Thread(target=self._guard, args=(self._fuse,), daemon=True))
        self.th.append(threading.Thread(target=self._guard, args=(self._fuse_multi,), daemon=True))
        self.th.append(threading.Thread(target=self._guard, args=(self._face,), daemon=True))
        self.th.append(threading.Thread(target=self._guard, args=(self._hands,), daemon=True))
        for t in self.th:
            t.start()

    # ---- control
    def set_calib(self, calib):
        self.full_calib = calib
        c = calib.select(self.rig.serials) if calib else None
        with self.lock:
            self.calib = c
            self.out = None
            self._reset = True

    def record(self, recorder):
        self.rec_from = time.perf_counter()
        self.rec_breaks = list(self.rig.breaks)
        self.recorder = recorder

    def stop_record(self):
        """Returns the live-solved motion of the recorded stretch (may be None)."""
        r, self.recorder = self.recorder, None
        a = self.rec_from or 0
        if r:
            r.close()
        with self.lock:
            tr = [x for x in self.track if x[0] >= a]
        return live_motion(tr)

    def close(self):
        self.stop = True
        for e in self.event.values():
            e.set()
        self.rig.close()
        for t in self.th:
            t.join(2)
        if self.recorder:
            self.recorder.close()
            self.recorder = None
        if self.vmc:
            self.vmc.close()
            self.vmc = None
        for s in self.vmcs.values():
            s.close()
        self.vmcs = {}

    def broken(self):
        """Numbers of the cameras that dropped out since recording started."""
        now = time.perf_counter()
        return [i + 1 for i in range(len(self.rig.cams))
                if self.rig.breaks[i] > self.rec_breaks[i] or (self.rig.kind == "kinect" and now - self.rig.seen[i] > 1)]

    def set_people(self, n):
        """How many performers to follow (1 keeps the single-person pipeline)."""
        n = int(max(1, min(4, n)))
        with self.lock:
            if n != self.people:
                self.people = n
                self.out, self.outs = None, {}
                self._reset = True

    def latest_all(self):
        """{person number (0..3): output} of everyone followed now (single mode: {0: output})."""
        with self.lock:
            if self.people == 1:
                return {0: self.out} if self.out else {}
            return dict(self.outs)

    def sender(self, pid):
        """VMC sender of one person: the first uses the chosen port, the others the next ports."""
        if pid == 0 or self.vmc is None:
            return self.vmc
        s = self.vmcs.get(pid)
        if s is None or s.addr != (self.vmc.addr[0], self.vmc.addr[1] + pid):
            from .vmc import VMCSender
            s = self.vmcs[pid] = VMCSender(self.vmc.addr[0], self.vmc.addr[1] + pid)
        return s

    def set_upper(self, on, height, legs="stand"):
        with self.lock:
            self.upper, self.height, self.legs = bool(on), float(height), legs
            self._reset = True

    # ---- UI access
    def view(self, i):
        with self.lock:
            return self.views.get(i)

    def latest(self):
        with self.lock:
            return self.out

    # ---- threads
    def _guard(self, fn, *a):
        try:
            fn(*a)
        except Exception:
            self.error = traceback.format_exc()

    def _on_frame(self, f):
        self.fps_cam[f.cam].tick()
        r = self.recorder
        if r and not isinstance(f, RemoteFrame):
            r.add(f)
        if self.paused:
            return
        self.slot[f.cam] = f                               # newest wins; a slow GPU never builds up delay
        self.event[f.cam].set()

    def _view(self, i):
        cam = self.rig.cams[i]
        kind = getattr(self.rig, "kinds", [self.rig.kind] * len(self.rig.cams))[i]
        tr = DemoTracker() if kind == "demo" else (ViewTracker(self.net) if self.net else None)
        multi = None
        while not self.stop:
            if (self.people > 1) != (multi is not None):          # switch tracker with the number of people
                multi = (DemoMultiTracker() if kind == "demo" else MultiViewTracker(self.net, 4) if self.net else None) \
                    if self.people > 1 else None
                with self.lock:
                    self.mobs[i], self.mlast[i] = {}, {}
            if multi is not None:
                self._view_multi(i, cam, multi)
                continue
            if not self.event[i].wait(.2):
                continue
            self.event[i].clear()
            f = self.slot[i]
            if f is None:
                continue
            img = decode(f.jpeg)
            if img is None:
                continue
            dep = f.depth
            zm = cam.zmap(dep)
            uv, s = tr(img, f) if tr else (np.full((NJ, 2), np.nan), np.zeros(NJ))
            z = lift(zm, uv, RADIUS)
            o = (f.t, cam.normalize(np.nan_to_num(uv)), weight(s) * np.isfinite(uv).all(1), z)
            with self.lock:
                self.obs[i].append(o)
                self.views[i] = dict(img=img, uv=uv, s=s, zmap=zm, depth=dep, t=f.t, jpeg=f.jpeg)
            self.fps_pose[i].tick()

    def _view_multi(self, i, cam, tr):
        if not self.event[i].wait(.2):
            return
        self.event[i].clear()
        f = self.slot[i]
        if f is None:
            return
        img = decode(f.jpeg)
        if img is None:
            return
        dep = f.depth
        zm = cam.zmap(dep)
        dets = tr(img, f)
        with self.lock:
            mo, ml = self.mobs[i], self.mlast[i]
            for lid, uv, s in dets:
                z = lift(zm, uv, RADIUS)
                ok = np.isfinite(uv).all(1)
                o = (f.t, cam.normalize(np.nan_to_num(uv)), weight(s) * ok, z)
                mo.setdefault(lid, deque(maxlen=30)).append(o)
                ml[lid] = (uv, s, f.jpeg, f.t)
            for lid in [k for k, q in mo.items() if f.t - q[-1][0] > 1.0]:
                mo.pop(lid, None)
                ml.pop(lid, None)
            best = max(dets, key=lambda d: (d[2] > .35).sum()) if dets else None
            self.views[i] = dict(img=img, uv=best[1] if best else np.full((NJ, 2), np.nan),
                                 s=best[2] if best else np.zeros(NJ), zmap=zm, depth=dep, t=f.t, jpeg=f.jpeg,
                                 people=[(lid, uv, s) for lid, uv, s in dets])
        self.fps_pose[i].tick()

    def _fuse_multi(self):
        """Several performers: match the views' tracks to people, then fuse and solve each person."""
        from .people import PeopleTracker
        n = len(self.rig.cams)
        tracker, state, last, cal = None, {}, 0., None
        while not self.stop:
            time.sleep(.003)
            if self.people == 1:
                tracker, state, cal = None, {}, None
                time.sleep(.05)
                continue
            with self.lock:
                c = self.calib
                if self._reset or c is not cal:
                    tracker, state, last, cal, self._reset = None, {}, 0., c, False
                    self.outs = {}
                mobs = {i: {k: list(q)[-6:] for k, q in self.mobs[i].items()} for i in range(n)}
                mlast = {i: dict(self.mlast[i]) for i in range(n)}
            if c is None:
                continue
            if tracker is None:
                tracker = PeopleTracker(c.R, c.t, maxp=self.people)
            now = time.perf_counter()
            ends = [q[-1][0] - c.dt[i] for i in range(n) for q in mobs[i].values() if now - q[-1][0] < .4]
            if not ends:
                with self.lock:
                    self.outs = {}
                continue
            t = min(max(ends), now - .03)
            if t - last < .030:
                continue
            last = t
            dets = {}
            for i in range(n):
                dets[i] = []
                for lid, q in mobs[i].items():
                    if q[-1][0] - c.dt[i] < t - .25:
                        continue
                    uv, w, z = _sample(q, t + c.dt[i])
                    if self.upper:
                        w = w.copy()
                        w[LEGS] = 0
                    dets[i].append((lid, uv, w, z))
            res = tracker.solve(t, tracker.step(t, dets), n)
            outs = {}
            for pid, (X, sup, g) in res.items():
                st = state.get(pid)
                if st is None:
                    st = state[pid] = dict(flt=OneEuro(), solver=None, hist=deque(maxlen=450), t_body=0., pid=pid)
                o = self._solve_person(st, t, X, c, now)
                if o is None:
                    continue
                o["pid"] = pid
                o["views"] = {v: mlast[v].get(d[0]) for v, d in g.items() if mlast[v].get(d[0]) is not None}
                outs[pid] = o
                s = self.sender(pid)
                if s:
                    s.send(o["root"], o["R"], o["off"], o["fingers"])
            for pid in [k for k in state if k not in {p.id for p in tracker.people}]:
                state.pop(pid)
            with self.lock:
                self.outs = outs
                self.out = outs[min(outs)] if outs else None
                if outs and 0 in outs:
                    o = outs[0]
                    self.track.append((t, o["root"], o["R"], o["body"], o["fingers"]))
            self.fps_out.tick()

    def _solve_person(self, st, t, X, c, now):
        """Filter + bone solve of one person (the same steps as the single-person pipeline)."""
        flt = st["flt"]
        flt.mincut, flt.beta = 1.6 / self.smooth, 6. / self.smooth
        core = [I[q] for q in ("lsho", "rsho", "lhip", "rhip", "neck", "hip")]
        if np.isfinite(X[core]).all(1).sum() < 4:
            st["flt"] = OneEuro()
            return None
        Y = flt(t, X)
        solver = st["solver"]
        if not np.isfinite(Y).all():
            Y = _complete(Y, solver.body if solver else c.body)
        st["hist"].append(X)
        if solver is None or (now - st["t_body"] > 3 and len(st["hist"]) > 60):
            b = measure_body(np.array(st["hist"])) if len(st["hist"]) > 60 else dict(c.body)
            if self.upper:
                b.update(legs_from_height(self.height))
            if solver is None or any(abs(b[q] - solver.body[q]) > .012 for q in b):
                p = solver.prev if solver else {}
                solver = st["solver"] = Solver(b)
                solver.prev = p
            st["t_body"] = now
        if self.upper:
            Y = plant_legs(Y, solver.body, self.legs)
        root, G = solver.solve(Y)
        fing = apply_live(G, self.hand_state.get(st.get("pid", -1)) if self.hands_on else None)
        return dict(t=t, X=Y, root=root, R=G, off=solver.off, body=solver.body, sup=None, delay=now - t, fingers=fing)

    def _fuse(self):
        n = len(self.rig.cams)
        flt, solver, hist, last = OneEuro(), None, deque(maxlen=450), 0.
        t_body = 0.
        self._reset = True
        while not self.stop:
            time.sleep(.003)
            if self.people > 1:
                time.sleep(.05)
                continue
            with self.lock:
                c = self.calib
                if self._reset:
                    flt, solver, last, self._reset = OneEuro(), None, 0., False
                    hist.clear()
                obs = {i: list(self.obs[i])[-6:] for i in range(n)}
            if c is None:
                continue
            now = time.perf_counter()
            act = [i for i in range(n) if obs[i] and now - obs[i][-1][0] < .4]
            if not act:
                continue
            t = min(obs[i][-1][0] - c.dt[i] for i in act)
            if t - last < .030:
                continue
            uv, w, z = np.zeros((len(act), NJ, 2)), np.zeros((len(act), NJ)), np.zeros((len(act), NJ))
            for k, i in enumerate(act):
                uv[k], w[k], z[k] = _sample(obs[i], t + c.dt[i])
            last = t
            upper = self.upper
            if upper:
                w[:, LEGS] = 0
            flt.mincut, flt.beta = 1.6 / self.smooth, 6. / self.smooth
            pred = flt.predict(t)
            R, tv = c.R[act], c.t[act]
            if pred is not None and np.isfinite(pred).all(1).sum() > 15:
                fix_swaps(R, tv, uv, w, z, pred)
            X, sup = triangulate(R, tv, uv, w, z, prior=pred)
            core = [I[q] for q in ("lsho", "rsho", "lhip", "rhip", "neck", "hip")]
            if np.isfinite(X[core]).all(1).sum() < 4:
                with self.lock:
                    self.out = None
                flt = OneEuro()
                continue
            Y = flt(t, X)
            if not np.isfinite(Y).all():
                Y = _complete(Y, solver.body if solver else c.body)
            hist.append(X)
            if solver is None or (now - t_body > 3 and len(hist) > 60):
                b = measure_body(np.array(hist)) if len(hist) > 60 else dict(c.body)
                if upper:
                    b.update(legs_from_height(self.height))
                if solver is None or any(abs(b[q] - solver.body[q]) > .012 for q in b):
                    p = solver.prev if solver else {}
                    solver = Solver(b)
                    solver.prev = p
                t_body = now
            if upper:
                Y = plant_legs(Y, solver.body, self.legs)
            root, G = solver.solve(Y)
            fing = apply_live(G, self.hand_state.get(0) if self.hands_on else None)
            if self.vmc:
                self.vmc.send(root, G, solver.off, fing)
            o = dict(t=t, X=Y, root=root, R=G, off=solver.off, body=solver.body, sup=sup, delay=now - t, fingers=fing)
            with self.lock:
                self.out = o
                self.track.append((t, root, G, solver.body, fing))
            self.fps_out.tick()


    def _face(self):
        """Blinks and mouth from the camera that sees the face best (full-resolution picture, ~25 times a second)."""
        from .face import MODEL, FaceNet, FaceTracker, frontal
        net, ft, cur = None, FaceTracker(), -1
        pft, pcur = {}, {}                                  # several performers: one tracker per person
        while not self.stop:
            time.sleep(.04)
            now = time.perf_counter()
            m = None
            if self.people > 1:
                with self.lock:
                    outs = {k: o for k, o in self.outs.items() if o.get("views")}
                pics = {}
                res = {}
                for pid, o in outs.items():
                    f = pft.setdefault(pid, FaceTracker(seed=pid))
                    mm = None
                    if self.face_on and MODEL.exists():
                        sc = {v: frontal(x[0], x[1]) for v, x in o["views"].items() if now - x[3] < .5}
                        if sc:
                            b = max(sc, key=sc.get)
                            cu = pcur.get(pid, -1)
                            if cu not in sc or sc[cu] <= 0 or sc[b] > 1.3 * sc[cu]:
                                cu = pcur[pid] = b
                            if sc.get(cu, 0) > 0:
                                uv, s, j, _ = o["views"][cu]
                                if id(j) not in pics:
                                    pics[id(j)] = decode(j, half=False)
                                img = pics[id(j)]
                                if img is not None:
                                    if net is None:
                                        net = FaceNet()
                                    mm = net.measure(img, uv * (img.shape[1] / 1920), s)
                    res[pid] = f.update(now, mm)
                for pid in [k for k in pft if k not in outs]:
                    pft.pop(pid)
                with self.lock:
                    self.face_people = res
                    self.face_auto = res.get(0, {})
                continue
            if self.face_on and MODEL.exists():
                with self.lock:
                    vs = {i: (v["uv"], v["s"], v.get("jpeg"), v["t"]) for i, v in self.views.items()}
                sc = {i: frontal(uv, s) for i, (uv, s, j, t) in vs.items() if j is not None and now - t < .5}
                if sc:
                    b = max(sc, key=sc.get)
                    if cur not in sc or sc[cur] <= 0 or sc[b] > 1.3 * sc[cur]:
                        cur = b
                    if sc.get(cur, 0) > 0:
                        uv, s, j, _ = vs[cur]
                        img = decode(j, half=False)
                        if img is not None:
                            if net is None:
                                net = FaceNet()
                            m = net.measure(img, uv * (img.shape[1] / 1920), s)
            o = ft.update(now, m)
            with self.lock:
                self.face_auto = o
                self.face_cam = cur if m is not None else -1


    def _hands(self):
        """Wrists and fingers from the camera that sees each hand best (full-resolution picture)."""
        from .hands import HandFollower, available, demo_hand
        fol = {}
        demo = self.rig.kind == "demo"
        while not self.stop:
            time.sleep(.03 if self.people == 1 else .015)
            if not self.hands_on:
                if self.hand_state:
                    with self.lock:
                        self.hand_state = {}
                time.sleep(.1)
                continue
            now = time.perf_counter()
            with self.lock:
                c = self.calib
                if self.people == 1:
                    outs = {0: self.out} if self.out else {}
                    vs = {i: (v["uv"], v["s"], v.get("jpeg"), v["t"]) for i, v in self.views.items() if v.get("jpeg") is not None}
                    views = {0: vs}
                else:
                    outs = {k: o for k, o in self.outs.items() if o.get("views")}
                    views = {k: o["views"] for k, o in outs.items()}
            if demo:
                st = {}
                for pid in outs:
                    st[pid] = [(None, demo_hand(now, side, pid)[1], 1.) for side in (0, 1)]
                with self.lock:
                    self.hand_state = st
                continue
            if c is None or not outs or not available():
                continue
            pics, st = {}, dict(self.hand_state)
            for pid, o in outs.items():
                f = fol.get(pid)
                if f is None:
                    f = fol[pid] = HandFollower()
                La = (o["R"][B["LeftLowerArm"]], o["R"][B["RightLowerArm"]])
                st[pid] = f.update(now, views.get(pid, {}), o["X"], c, self.rig.cams, pics, La)
            for pid in [k for k in fol if k not in outs]:
                fol.pop(pid)
                st.pop(pid, None)
            with self.lock:
                self.hand_state = st


def _sample(obs, t):
    """Linear interpolation of one camera's 2D track at time t."""
    b = len(obs) - 1
    while b > 0 and obs[b - 1][0] >= t:
        b -= 1
    if b == 0 or len(obs) == 1 or obs[b][0] - obs[b - 1][0] > .14:
        k = min(range(len(obs)), key=lambda i: abs(obs[i][0] - t))
        o = obs[k]
        return o[1], o[2] * (abs(o[0] - t) < .06), o[3]
    p, q = obs[b - 1], obs[b]
    f = float(np.clip((t - p[0]) / max(q[0] - p[0], 1e-4), 0, 1.3))
    fa = np.where(q[2] < .1, 0., np.where(p[2] < .1, 1., f))[:, None]
    z = np.where((p[3] > 0) & (q[3] > 0) & (np.abs(p[3] - q[3]) < .25), p[3] * (1 - fa[:, 0]) + q[3] * fa[:, 0],
                 p[3] if f < .5 else q[3])
    return p[1] * (1 - fa) + q[1] * fa, np.where(fa[:, 0] == 0, p[2], np.where(fa[:, 0] == 1, q[2], (p[2] + q[2]) / 2)), z


def _complete(X, body):
    """Plausible positions for joints never seen so far (only right after start-up)."""
    X = X.copy()
    ok = np.isfinite(X).all(1)
    m = X[ok].mean(0)
    hip = X[I["hip"]] if ok[I["hip"]] else m
    neck = X[I["neck"]] if ok[I["neck"]] else hip + [0, body["torso"], 0]
    lat = X[I["lsho"]] - X[I["rsho"]] if ok[I["lsho"]] and ok[I["rsho"]] else np.array([.36, 0, 0])
    lat = lat / max(np.linalg.norm(lat), 1e-6)
    fw = np.cross(lat, [0, 1., 0])
    up = np.array([0, 1., 0])
    g = {}
    for s, l in ((1, "l"), (-1, "r")):
        g[l + "sho"] = neck + lat * s * body["sho_x"]
        g[l + "elb"] = g[l + "sho"] - up * body["uarm"]
        g[l + "wri"] = g[l + "elb"] - up * body["farm"]
        g[l + "hip"] = hip + lat * s * body["hip_w"] / 2
        g[l + "knee"] = g[l + "hip"] - up * body["thigh"]
        g[l + "ank"] = g[l + "knee"] - up * body["shin"]
        g[l + "heel"] = g[l + "ank"] - up * .07 - fw * .05
        g[l + "btoe"] = g[l + "ank"] - up * .07 + fw * .15
        g[l + "stoe"] = g[l + "ank"] - up * .07 + fw * .11 + lat * s * .05
        g[l + "ear"] = neck + up * .16 + lat * s * .075
        g[l + "eye"] = neck + up * .18 + lat * s * .03 + fw * .09
    g.update(nose=neck + up * .14 + fw * .11, head=neck + up * .28, hip=hip, neck=neck)
    for n, p in g.items():
        if not ok[I[n]]:
            X[I[n]] = p
    return X


class _Rate:
    def __init__(self):
        self.t = deque(maxlen=45)

    def tick(self):
        self.t.append(time.perf_counter())

    @property
    def fps(self):
        t = list(self.t)
        if len(t) < 3 or time.perf_counter() - t[-1] > 1.5:
            return 0.
        return (len(t) - 1) / max(t[-1] - t[0], 1e-6)


def live_motion(tr, fps=30.0):
    """Resample the live solution to a constant frame rate."""
    if len(tr) < 10:
        return None
    from .skeleton import mat2quat, quat2mat
    T = np.array([x[0] for x in tr])
    root = np.array([x[1] for x in tr])
    q = mat2quat(np.array([x[2] for x in tr]))
    s = np.sign(np.sum(q[1:] * q[:-1], -1))
    s[s == 0] = 1
    q[1:] *= np.cumprod(s, 0)[..., None]
    t = np.arange(T[0], T[-1], 1 / fps)
    r = np.stack([np.interp(t, T, root[:, c]) for c in range(3)], 1)
    b = np.clip(np.searchsorted(T, t), 1, len(T) - 1)
    f = ((t - T[b - 1]) / np.maximum(T[b] - T[b - 1], 1e-5))[:, None, None]
    m = Motion(fps, r, quat2mat(q[b - 1] * (1 - f) + q[b] * f), tr[-1][3])
    if len(tr[0]) > 4 and all(x[4] is not None for x in tr):
        fq = np.array([x[4] for x in tr])
        s2 = np.sign(np.sum(fq[1:] * fq[:-1], -1))
        s2[s2 == 0] = 1
        fq[1:] *= np.cumprod(s2, 0)[..., None]
        g = f[:, :, :, None]
        fi = fq[b - 1] * (1 - g) + fq[b] * g
        m.fingers = (fi / np.linalg.norm(fi, axis=-1, keepdims=True)).astype(np.float32)
    return m
