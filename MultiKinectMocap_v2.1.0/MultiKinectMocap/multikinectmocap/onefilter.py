"""One-euro filter for live joint positions."""
import numpy as np


class OneEuro:
    def __init__(self, mincut=1.6, beta=6.0, dcut=1.5):
        self.mincut, self.beta, self.dcut = mincut, beta, dcut
        self.x = self.dx = self.t = None

    def predict(self, t):
        if self.x is None:
            return None
        return self.x + self.dx * min(max(t - self.t, 0), .1)

    def __call__(self, t, x, w=None):
        """x [J,3]; rows with NaN coast along the last velocity."""
        if self.x is None or t - self.t > .7 or t < self.t:
            self.x, self.dx, self.t = np.where(np.isfinite(x), x, np.nan), np.zeros_like(x), t
            return self.x.copy()
        dt = max(t - self.t, 1e-3)
        miss = ~np.isfinite(x).all(1) & np.isfinite(self.x).all(1)
        new = ~np.isfinite(self.x).all(1) & np.isfinite(x).all(1)
        self.x[new], self.dx[new] = x[new], 0
        x = np.where(miss[:, None], self.x + self.dx * dt, x)
        self.dx[miss] *= .8
        a = lambda fc: 1 / (1 + 1 / (2 * np.pi * np.asarray(fc) * dt))
        v = (x - self.x) / dt
        self.dx = self.dx + a(self.dcut) * (v - self.dx)
        sp = np.linalg.norm(self.dx, axis=1, keepdims=True)
        self.x = self.x + a(self.mincut + self.beta * sp) * (x - self.x)
        self.t = t
        return self.x.copy()
