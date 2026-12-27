"""Widgets that draw: 3D stage, camera picture, timeline. Plain QPainter, so no OpenGL driver surprises."""
import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QSizePolicy, QWidget

from .skeleton import B, DRAW, I

LEFT, RIGHT, MID = QColor("#F0A23B"), QColor("#58A6DB"), QColor("#E9E4DA")
STAGE, GRID, GRID0 = QColor("#34393F"), QColor("#464C54"), QColor("#5E6670")
INK, DIM = QColor("#ECE9E2"), QColor("#9BA1A8")


def figure(root, R, off, body, P=None, fingers=None):
    """Segments (p0, p1, radius, side) of a simple clay figure. fingers: [2,15,4] local finger rotations."""
    from .skeleton import fk, finger_globals, finger_points, quat2mat
    P = fk(root, R, off) if P is None else P
    s = []
    hip, chest, neck, head = (P[B[n]] for n in ("Hips", "Chest", "Neck", "Head"))
    s += [(hip, P[B["Spine"]], .105, 0), (P[B["Spine"]], chest, .105, 0), (chest, chest + (neck - chest) * .75, .12, 0),
          (neck, head, .05, 0)]
    H = R[B["Head"]]
    s.append((head + H @ [0, .06, .01], head + H @ [0, .10, .02], .095, 0))
    s.append((head + H @ [0, .05, .10], head + H @ [0, .045, .125], .018, 0))
    for d, L in ((1, "Left"), (-1, "Right")):
        g = lambda n: P[B[L + n]]
        s.append((chest + (neck - chest) * .7, g("UpperArm"), .055, 0))
        s.append((g("UpperArm"), g("LowerArm"), .045, d))
        s.append((g("LowerArm"), g("Hand"), .036, d))
        if fingers is None:
            s.append((g("Hand"), g("Hand") + R[B[L + "Hand"]] @ [d * .13, 0, 0], .032, d))
        else:
            k = 0 if d > 0 else 1
            Rh = R[B[L + "Hand"]]
            Gf = finger_globals(Rh, quat2mat(fingers[k]))
            pts = finger_points(g("Hand"), Rh, Gf, d, body.get("hand", .18))
            s.append((g("Hand"), g("Hand") + Rh @ [d * .06, 0, 0], .028, d))
            for f in range(5):
                a, *rest = [pts[3 * f + j] for j in range(3)] + [pts[15 + f]]
                s.append((g("Hand") + Rh @ [d * .02, 0, 0], a, .011, d))
                for p in rest:
                    s.append((a, p, .0085, d))
                    a = p
        s.append((hip, g("UpperLeg"), .09, 0))
        s.append((g("UpperLeg"), g("LowerLeg"), .066, d))
        s.append((g("LowerLeg"), g("Foot"), .048, d))
        F, a = R[B[L + "Foot"]], g("Foot")
        s.append((a + F @ [0, -body["ankle"] + .035, -.04], a + F @ [0, -body["ankle"] + .03, .15], .033, d))
    return s


class Stage(QWidget):
    """Orbitable 3D view. Drag: rotate, right-drag / Shift-drag: pan, wheel: zoom, double click: reset."""

    def __init__(self):
        super().__init__()
        self.setMinimumSize(420, 300)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.segs, self.cams, self.cloud, self.trail = None, [], None, []
        self.model, self.pose, self.model_error = None, None, None     # character model (render.ModelView)
        self.poses, self.models, self.labels = [], {}, []             # several people: (pid, pose), pid -> view
        self.canvas = None
        self.text = ""
        self.sub = ""
        self.big = ""
        self.reset()

    def reset(self):
        self.yaw, self.pitch, self.dist, self.at = .55, .20, 4.6, np.array([0, .85, 0])
        self.update()

    def mouseDoubleClickEvent(self, e):
        self.reset()

    def mousePressEvent(self, e):
        self._m = e.position()

    def mouseMoveEvent(self, e):
        d = e.position() - self._m
        self._m = e.position()
        if e.buttons() & Qt.RightButton or e.modifiers() & Qt.ShiftModifier:
            R = self._rot()
            self.at = self.at - (R[0] * d.x() - R[1] * d.y()) * self.dist / self.height() * 1.0
        elif e.buttons() & Qt.LeftButton:
            self.yaw -= d.x() * .008
            self.pitch = float(np.clip(self.pitch + d.y() * .006, -.2, 1.5))
        self.update()

    def wheelEvent(self, e):
        self.dist = float(np.clip(self.dist * .999 ** e.angleDelta().y(), 1.2, 14))
        self.update()

    def _rot(self):
        cy, sy, cp, sp = np.cos(self.yaw), np.sin(self.yaw), np.cos(self.pitch), np.sin(self.pitch)
        f = -np.array([sy * cp, sp, cy * cp])                  # looking direction
        r = np.array([cy, 0, -sy])
        return np.stack([r, np.cross(r, f), f])

    def _proj(self, P):
        R = self._rot()
        eye = self.at - R[2] * self.dist
        Q = (np.asarray(P, float) - eye) @ R.T
        z = np.maximum(Q[..., 2], .05)
        k = self.height() * 1.15
        return np.stack([self.width() / 2 + Q[..., 0] / z * k, self.height() / 2 - Q[..., 1] / z * k, Q[..., 2]], -1), k

    def _line(self, p, a, b):
        R = self._rot()
        eye = self.at - R[2] * self.dist
        a, b = np.array(a, float), np.array(b, float)
        za, zb = (a - eye) @ R[2], (b - eye) @ R[2]
        if za < .1 and zb < .1:
            return
        if za < .1:
            a = a + (b - a) * (.1 - za) / (zb - za)
        elif zb < .1:
            b = b + (a - b) * (.1 - zb) / (za - zb)
        q, _ = self._proj(np.array([a, b]))
        p.drawLine(QPointF(q[0, 0], q[0, 1]), QPointF(q[1, 0], q[1, 1]))

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), STAGE)
        for i in range(-6, 7):
            v = i * .5
            p.setPen(QPen(GRID0 if i == 0 else GRID, 1))
            self._line(p, (v, 0, -3), (v, 0, 3))
            self._line(p, (-3, 0, v), (3, 0, v))
        f = QFont(self.font())
        f.setPixelSize(12)
        p.setFont(f)
        if self.cloud is not None and len(self.cloud[0]):
            self._points(p)
        for i, (R, t) in enumerate(self.cams):
            self._camera(p, i, R, t)
        if self.model is not None and (self.poses or self.pose is not None) and self._draw_model(p):
            pass
        elif self.segs:
            # contact shadow, then limbs from far to near
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(20, 22, 25, 70))
            for a, b, r, _ in self.segs:
                sh, k = self._proj(np.array([[a[0], 0, a[2]], [b[0], 0, b[2]]]))
                if sh[:, 2].min() > .2:
                    w = r * k / sh[:, 2].mean()
                    p.setPen(QPen(QColor(20, 22, 25, 60), w * 1.6, Qt.SolidLine, Qt.RoundCap))
                    p.drawLine(QPointF(*sh[0, :2]), QPointF(*sh[1, :2]))
            items = []
            for a, b, r, d in self.segs:
                q, k = self._proj(np.array([a, b]))
                if q[:, 2].min() > .2:
                    items.append((q[:, 2].mean(), q, r * k / q[:, 2].mean(), d))
            for z, q, w, d in sorted(items, key=lambda s: -s[0]):
                c = LEFT if d > 0 else RIGHT if d < 0 else MID
                a, b = QPointF(*q[0, :2]), QPointF(*q[1, :2])
                p.setPen(QPen(c.darker(190), 2 * w + 2.4, Qt.SolidLine, Qt.RoundCap))
                p.drawLine(a, b)
                p.setPen(QPen(c.darker(118), 2 * w, Qt.SolidLine, Qt.RoundCap))
                p.drawLine(a, b)
                o = QPointF(-w * .28, -w * .30)
                p.setPen(QPen(c.lighter(108), w * 1.05, Qt.SolidLine, Qt.RoundCap))
                p.drawLine(a + o, b + o)
        if self.labels:                                    # person numbers above the heads
            f2 = QFont(self.font())
            f2.setPixelSize(14)
            f2.setBold(True)
            p.setFont(f2)
            for pos, txt in self.labels:
                q, _ = self._proj(np.array([pos]))
                if q[0, 2] > .2:
                    r = QRectF(q[0, 0] - 12, q[0, 1] - 26, 24, 20)
                    p.setPen(Qt.NoPen)
                    p.setBrush(QColor(240, 162, 59, 230))
                    p.drawRoundedRect(r, 6, 6)
                    p.setPen(QColor(20, 22, 25))
                    p.drawText(r, Qt.AlignCenter, txt)
            p.setFont(f)
        if self.big:
            f.setPixelSize(min(150, self.height() // 3))
            f.setBold(True)
            p.setFont(f)
            p.setPen(INK)
            p.drawText(self.rect(), Qt.AlignCenter, self.big)
        elif self.text:
            r = QRectF(self.rect())
            f.setPixelSize(19)
            f.setBold(True)
            p.setFont(f)
            p.setPen(INK)
            p.drawText(r.adjusted(30, 0, -30, -14), Qt.AlignCenter | Qt.TextWordWrap, self.text)
            if self.sub:
                f.setPixelSize(13)
                f.setBold(False)
                p.setFont(f)
                p.setPen(DIM)
                p.drawText(r.adjusted(60, 56, -60, 30), Qt.AlignCenter | Qt.TextWordWrap, self.sub)

    def _draw_model(self, p):
        """The loaded characters in the current poses; False if they cannot be drawn (falls back to the clay figure)."""
        from .render import Canvas
        poses = self.poses or [(0, self.pose)]
        dpr = self.devicePixelRatioF()
        if self.width() * self.height() * dpr * dpr > 2.4e6:
            dpr = (2.4e6 / (self.width() * self.height())) ** .5
        W, H = max(1, int(self.width() * dpr)), max(1, int(self.height() * dpr))
        Rc = self._rot()
        eye = self.at - Rc[2] * self.dist
        if self.canvas is None:
            self.canvas = Canvas()
        try:
            self.canvas.begin(W, H)
            for pid, (root, R, body) in poses:
                mv = self.models.get(pid) or self.model
                mv.draw(self.canvas, root, R, body, Rc, eye, H * 1.15)
            img = self.canvas.finish()
        except Exception as e:                            # never let a model break the preview
            self.model_error = e
            return False
        for pid, (root, R, body) in poses:                 # soft contact shadow under the feet
            c = np.array([root[0], 0, root[2]])
            ring = np.array([c + [np.cos(a) * .32, 0, np.sin(a) * .22] for a in np.linspace(0, 2 * np.pi, 28)])
            q, _ = self._proj(ring)
            if q[:, 2].min() > .2:
                p.setPen(Qt.NoPen)
                p.setBrush(QColor(20, 22, 25, 80))
                p.drawPolygon(QPolygonF([QPointF(x, y) for x, y in q[:, :2]]))
        qi = QImage(img.data, W, H, W * 4, QImage.Format_RGBA8888_Premultiplied)
        qi.setDevicePixelRatio(dpr)
        p.drawImage(0, 0, qi)
        return True

    def _points(self, p):
        P, C = self.cloud
        q, _ = self._proj(P)
        W, H = self.width(), self.height()
        m = (q[:, 2] > .2) & (q[:, 0] >= 0) & (q[:, 0] < W - 1) & (q[:, 1] >= 0) & (q[:, 1] < H - 1)
        u, v = q[m, 0].astype(int), q[m, 1].astype(int)
        img = np.zeros((H, W, 4), np.uint8)
        for a in (0, 1):
            for b in (0, 1):
                img[v + a, u + b, :3] = C[m]
                img[v + a, u + b, 3] = 190
        p.drawImage(0, 0, QImage(img.data, W, H, W * 4, QImage.Format_ARGB32).copy())

    def _camera(self, p, i, R, t):
        c = -R.T @ t
        k = .22
        pts = [c + R.T @ (np.array([x, y, 1.]) * k) for x, y in ((-.75, -.5), (.75, -.5), (.75, .5), (-.75, .5))]
        p.setPen(QPen(QColor("#B9BEC4"), 1.3))
        for j in range(4):
            self._line(p, c, pts[j])
            self._line(p, pts[j], pts[(j + 1) % 4])
        p.setPen(QPen(GRID0, 1, Qt.DotLine))
        self._line(p, c, (c[0], 0, c[2]))
        q, _ = self._proj(c + [0, .14, 0])
        if q[2] > .2:
            p.setPen(INK)
            p.drawText(QPointF(q[0] - 4, q[1]), str(i + 1))


class CamView(QWidget):
    """One camera picture with the detected joints on top."""
    bones_only = False                                     # shared by all views: hide the picture itself

    def __init__(self, title):
        super().__init__()
        self.title, self.note = title, ""
        self.img, self.uv, self.s, self.rep = None, None, None, None
        self.setMinimumSize(120, 68)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def show_frame(self, img, uv=None, s=None, rep=None, note="", people=None):
        self.img = None if img is None else np.ascontiguousarray(img)
        self.uv, self.s, self.rep, self.note = uv, s, rep, note
        self.people = people or []                        # several performers: [(uv, s, label)]
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        p.fillRect(self.rect(), QColor("#1B1D20"))
        W, H = self.width(), self.height()
        k = min(W / 1920, H / 1080)
        ox, oy = (W - 1920 * k) / 2, (H - 1080 * k) / 2
        if self.img is not None and self.bones_only:
            p.fillRect(QRectF(ox, oy, 1920 * k, 1080 * k), QColor("#2A2E33"))
        elif self.img is not None:
            h, w = self.img.shape[:2]
            if w > 1.5 * W:
                self.img = cv2.resize(self.img, (max(int(1920 * k), 1), max(int(1080 * k), 1)), interpolation=cv2.INTER_AREA)
                h, w = self.img.shape[:2]
            p.drawImage(QRectF(ox, oy, 1920 * k, 1080 * k), QImage(self.img.data, w, h, w * 3, QImage.Format_BGR888))
        sets = [(self.uv, self.s, 3. if self.bones_only else 2.2), (self.rep, None, 3. if self.bones_only else 1.6)]
        if getattr(self, "people", None):
            sets = [(u, s_, 3. if self.bones_only else 2.2) for u, s_, _ in self.people]
        for uv, s, th in sets:
            if uv is None:
                continue
            for a, b in DRAW:
                if np.isfinite(uv[[a, b]]).all() and (s is None or min(s[a], s[b]) > .35):
                    n = [n for n, i in I.items() if i == b][0]
                    c = LEFT if n[0] == "l" else RIGHT if n[0] == "r" else MID
                    p.setPen(QPen(c, th))
                    p.drawLine(QPointF(ox + uv[a, 0] * k, oy + uv[a, 1] * k), QPointF(ox + uv[b, 0] * k, oy + uv[b, 1] * k))
        f = QFont(self.font())
        f.setPixelSize(12)
        f.setBold(True)
        p.setFont(f)
        for u, s_, lab in getattr(self, "people", None) or []:
            if lab and np.isfinite(u[0]).all() and s_[0] > .3:
                c = QPointF(ox + u[0, 0] * k, oy + u[0, 1] * k - 26)
                r = QRectF(c.x() - 9, c.y() - 8, 18, 16)
                p.setPen(Qt.NoPen)
                p.setBrush(QColor(240, 162, 59, 230))
                p.drawRoundedRect(r, 5, 5)
                p.setPen(QColor(20, 22, 25))
                p.drawText(r, Qt.AlignCenter, lab)
        t = self.title + ("   " + self.note if self.note else "")
        r = p.fontMetrics().boundingRect(t)
        p.fillRect(QRectF(0, 0, r.width() + 18, 22), QColor(20, 22, 25, 200))
        p.setPen(INK)
        p.drawText(QPointF(9, 16), t)


class Timeline(QWidget):
    """Scrub bar with in/out handles. Emits moved(frame) and range_changed(a, b)."""
    moved = Signal(int)
    range_changed = Signal(int, int)

    def __init__(self):
        super().__init__()
        self.n, self.f, self.a, self.b, self.fps = 1, 0, 0, 0, 30.
        self.setFixedHeight(46)
        self.drag = None
        self.setCursor(Qt.PointingHandCursor)

    def set_length(self, n, fps):
        self.n, self.fps, self.f, self.a, self.b = max(n, 1), fps, 0, 0, max(n - 1, 0)
        self.update()

    def set_frame(self, f):
        self.f = f
        self.update()

    def _x(self, f):
        return 14 + (self.width() - 28) * f / max(self.n - 1, 1)

    def _at(self, x):
        return int(np.clip(round((x - 14) / max(self.width() - 28, 1) * (self.n - 1)), 0, self.n - 1))

    def mousePressEvent(self, e):
        x = e.position().x()
        d = {"a": abs(x - self._x(self.a)), "b": abs(x - self._x(self.b))}
        k = min(d, key=d.get)
        self.drag = k if d[k] < 9 and e.position().y() > 22 else "f"
        self.mouseMoveEvent(e)

    def mouseMoveEvent(self, e):
        v = self._at(e.position().x())
        if self.drag == "f":
            self.f = v
            self.moved.emit(v)
        elif self.drag == "a":
            self.a = min(v, self.b - 1)
            self.range_changed.emit(self.a, self.b)
        elif self.drag == "b":
            self.b = max(v, self.a + 1)
            self.range_changed.emit(self.a, self.b)
        self.update()

    def mouseReleaseEvent(self, e):
        self.drag = None

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        y = 30
        p.setPen(QPen(QColor("#4A5058"), 6, Qt.SolidLine, Qt.RoundCap))
        p.drawLine(QPointF(self._x(0), y), QPointF(self._x(self.n - 1), y))
        p.setPen(QPen(QColor("#8C939B"), 6, Qt.SolidLine, Qt.FlatCap))
        p.drawLine(QPointF(self._x(self.a), y), QPointF(self._x(self.b), y))
        f = QFont(self.font())
        f.setPixelSize(11)
        p.setFont(f)
        st = next(s for s in (1, 2, 5, 10, 30, 60, 120, 300, 1e9) if (self.n / self.fps) / s < 14)
        p.setPen(DIM)
        for i in range(int(self.n / self.fps / st) + 1):
            x = self._x(i * st * self.fps)
            p.drawText(QRectF(x - 25, 1, 50, 14), Qt.AlignCenter, f"{int(i * st) // 60}:{int(i * st) % 60:02d}")
        p.setPen(Qt.NoPen)
        p.setBrush(INK)
        for v, d in ((self.a, 1), (self.b, -1)):
            x = self._x(v)
            p.drawPolygon(QPolygonF([QPointF(x, y - 8), QPointF(x + 7 * d, y - 8), QPointF(x + 2.5 * d, y - 4),
                                     QPointF(x + 2.5 * d, y + 4), QPointF(x + 7 * d, y + 8), QPointF(x, y + 8)]))
        x = self._x(self.f)
        p.setPen(QPen(LEFT, 2))
        p.drawLine(QPointF(x, 16), QPointF(x, 43))
