"""Camera model of one Kinect v2.

libfreenect2 delivers mirrored pictures (like the Microsoft SDK does).  Everything in this
package works on un-mirrored pictures, so the flip happens here and in `decode`.
Camera frame: X right, Y down, Z forward, metres, origin at the colour camera.
"""
import cv2
import numpy as np
from numba import njit
from scipy.optimize import least_squares

CW, CH = 1920, 1080          # colour
DW, DH = 512, 424            # depth
ZW, ZH = 480, 270            # depth map resampled into the colour view

# Typical factory values; used by the demo rig only.
TYPICAL_COLOR = [1081.37, 1081.37, 959.5, 539.5, 863.0, 52.0,
                 0.000449294, 1.91656e-05, 4.82909e-05, 0.000353673, -2.44043e-05, -1.19426e-05,
                 0.000988431, 0.642474, 0.00500649, 0.142021,
                 4.42793e-06, 0.000724863, 0.000398557, 4.90383e-05, 0.000136024, 0.00107291,
                 -1.75465e-05, -0.00554263, 0.641807, 0.0180811]
TYPICAL_IR = [365.456, 365.456, 254.878, 205.395, 0.0905474, -0.26819, 0.0950862, 0.0, 0.0]


def _depth_to_color(c, ir, x, y, z_mm):
    """libfreenect2's registration polynomial (undistorted depth pixel -> colour pixel)."""
    q, cq = 0.01, 0.002199
    fx, fy, cx, cy, sd, sm = c[:6]
    m, n = c[6:16], c[16:26]
    mx, my = (x - ir[2]) * q, (y - ir[3]) * q

    def poly(k):
        return (mx**3 * k[0] + my**3 * k[1] + mx * mx * my * k[2] + my * my * mx * k[3]
                + mx * mx * k[4] + my * my * k[5] + mx * my * k[6] + mx * k[7] + my * k[8] + k[9])
    rx = poly(m) / (fx * cq) - sm / sd
    return (rx + sm / z_mm) * fx + cx, poly(n) / cq + cy


def _proj(p, X):
    R = cv2.Rodrigues(p[6:9])[0]
    Y = X @ R.T + p[9:12]
    x, y = Y[:, 0] / Y[:, 2], Y[:, 1] / Y[:, 2]
    r2 = x * x + y * y
    d = 1 + p[4] * r2 + p[5] * r2 * r2
    return np.stack([p[0] * x * d + p[2], p[1] * y * d + p[3]], 1)


class CamModel:
    """Pinhole colour camera (fx fy cx cy k1 k2) + rays of every depth pixel in that frame."""

    def __init__(self, color, ir):
        self.color = [float(v) for v in color]
        self.ir = [float(v) for v in ir]
        ir = self.ir
        xs, ys, zs = np.meshgrid(np.linspace(20, 490, 12), np.linspace(20, 400, 10), [700, 1500, 3000, 4500.0])
        x, y, z = xs.ravel(), ys.ravel(), zs.ravel()
        u, v = _depth_to_color(self.color, ir, x, y, z)
        ok = (u > -50) & (u < CW + 50) & (v > -50) & (v < CH + 50)
        zm = z / 1000
        P = np.stack([-(x - ir[2]) / ir[0] * zm, (y - ir[3]) / ir[1] * zm, zm], 1)[ok]  # un-mirrored
        uv = np.stack([CW - 1 - u, v], 1)[ok]
        p0 = np.array([self.color[0], self.color[1], CW - 1 - self.color[2], self.color[3], 0, 0,
                       0, 0, 0, 0.052, 0, 0], float)
        s = np.array([1000, 1000, 1000, 1000, .1, .1, .1, .1, .1, .1, .1, .1])
        r = least_squares(lambda p: (_proj(p, P) - uv).ravel(), p0, x_scale=s)
        self.fit_err = float(np.sqrt(np.mean(r.fun**2) * 2))
        self.K = r.x[:4].copy()
        self.k = r.x[4:6].copy()
        self.R = cv2.Rodrigues(r.x[6:9])[0]
        self.t = r.x[9:12].copy()
        # ray of every raw depth pixel, already flipped to the un-mirrored picture
        gx, gy = np.meshgrid(np.arange(DW, dtype=np.float64), np.arange(DH, dtype=np.float64))
        Kir = np.array([[ir[0], 0, ir[2]], [0, ir[1], ir[3]], [0, 0, 1]])
        n = cv2.undistortPoints(np.stack([gx, gy], -1).reshape(-1, 1, 2), Kir,
                                np.array([ir[4], ir[5], ir[7], ir[8], ir[6]])).reshape(DH, DW, 2)
        rays = np.dstack([-n[..., 0], n[..., 1], np.ones((DH, DW))])[:, ::-1]
        self.rays = np.ascontiguousarray(rays @ self.R.T, dtype=np.float32)   # rotated into colour frame
        self.tf = self.t.astype(np.float32)
        self._D = np.array([self.k[0], self.k[1], 0, 0], float)
        self._K = np.array([[self.K[0], 0, self.K[2]], [0, self.K[1], self.K[3]], [0, 0, 1]])

    def to_dict(self):
        return {"color": self.color, "ir": self.ir}

    @property
    def f(self):
        return float(self.K[0])

    def normalize(self, uv):
        """Full-resolution colour pixels [...,2] -> undistorted normalised coordinates."""
        uv = np.asarray(uv, float)
        return cv2.undistortPoints(uv.reshape(-1, 1, 2), self._K, self._D).reshape(uv.shape)

    def project(self, P):
        P = np.asarray(P, float)
        z = np.maximum(P[..., 2], 1e-3)
        x, y = P[..., 0] / z, P[..., 1] / z
        r2 = np.minimum(x * x + y * y, 2.0)
        d = 1 + self.k[0] * r2 + self.k[1] * r2 * r2
        return np.stack([self.K[0] * x * d + self.K[2], self.K[1] * y * d + self.K[3]], -1)

    def zmap(self, depth):
        """Depth picture (un-mirrored uint16 mm) -> depth seen from the colour camera, ZH x ZW."""
        return _zmap(depth, self.rays, self.tf, self.K.astype(np.float32), self.k.astype(np.float32))

    def points(self, depth, step=4):
        """Point cloud in the camera frame."""
        z = depth[::step, ::step].astype(np.float32) * 0.001
        m = z > 0
        return self.rays[::step, ::step][m] * z[m][:, None] + self.tf


@njit(cache=True, nogil=True, fastmath=True)
def _zmap(depth, rays, t, K, k):
    out = np.zeros((ZH, ZW), np.float32)
    sx, sy = np.float32(ZW / CW), np.float32(ZH / CH)
    for i in range(depth.shape[0]):
        for j in range(depth.shape[1]):
            d = depth[i, j]
            if d == 0:
                continue
            z = np.float32(d) * np.float32(0.001)
            X = rays[i, j, 0] * z + t[0]
            Y = rays[i, j, 1] * z + t[1]
            Z = rays[i, j, 2] * z + t[2]
            if Z < 0.2:
                continue
            x, y = X / Z, Y / Z
            r2 = x * x + y * y
            dd = 1 + k[0] * r2 + k[1] * r2 * r2
            u = int((K[0] * x * dd + K[2]) * sx)
            v = int((K[1] * y * dd + K[3]) * sy)
            if 0 <= u < ZW and 0 <= v < ZH:
                o = out[v, u]
                if o == 0 or Z < o:
                    out[v, u] = Z
    return out


@njit(cache=True, nogil=True)
def lift(zm, uv, radius):
    """Depth of the body centre line under each keypoint (0 = unknown).

    Takes the nearest surface in a small window and adds the limb radius."""
    n = uv.shape[0]
    out = np.zeros(n)
    buf = np.zeros(25)
    for i in range(n):
        if not (np.isfinite(uv[i, 0]) and np.isfinite(uv[i, 1])):
            continue
        u, v = int(uv[i, 0] * ZW / CW), int(uv[i, 1] * ZH / CH)
        c = 0
        for a in range(v - 2, v + 3):
            for b in range(u - 2, u + 3):
                if 0 <= a < ZH and 0 <= b < ZW and zm[a, b] > 0:
                    buf[c] = zm[a, b]
                    c += 1
        if c < 4:
            continue
        s = np.sort(buf[:c])
        m = 0
        while m < c and s[m] < s[0] + 0.15:
            m += 1
        if m < 3:
            continue
        out[i] = s[m // 2] + radius[i]
    return out


def _jpeg_width(b):
    """Picture width from the JPEG header (0 when it cannot be read)."""
    i, n = 2, len(b)
    while i + 9 < n and b[i] == 0xFF:
        m = b[i + 1]
        if m in (0xC0, 0xC1, 0xC2):
            return b[i + 7] << 8 | b[i + 8]
        i += 2 + (b[i + 2] << 8 | b[i + 3])
    return 0


def decode(jpeg, half=True):
    """Sensor JPEG -> un-mirrored BGR picture. `half` decodes 960x540, which is much faster."""
    a = np.frombuffer(jpeg, np.uint8)
    w = _jpeg_width(jpeg)
    half = half and (w == 0 or w > 1000)                  # previews from a sub PC are already small
    img = cv2.imdecode(a, cv2.IMREAD_REDUCED_COLOR_2 if half else cv2.IMREAD_COLOR)
    return None if img is None else cv2.flip(img, 1)
