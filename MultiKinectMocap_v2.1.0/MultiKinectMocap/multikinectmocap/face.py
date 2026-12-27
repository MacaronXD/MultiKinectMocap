"""Facial expression: blinks and mouth shapes from the Kinect colour picture, mouth shapes from the voice,
and expressions switched with number keys.

Everything ends up as weights 0..1 of the channels in CHANNELS, which are then mapped onto the morphs of an MMD
model, the expressions of a VRM model, or VMC blend shapes.  "left" / "right" are the performer's (= the model's)."""
import json
import math
import threading
import unicodedata
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from .i18n import T

AUTO = ["blink_l", "blink_r", "aa", "ih", "ou", "ee", "oh"]
PRESETS = ["happy", "angry", "sad", "surprised", "relaxed", "wink_l", "wink_r", "jito", "pero"]
CHANNELS = AUTO + PRESETS
CI = {c: i for i, c in enumerate(CHANNELS)}
# number key -> preset (0 = back to normal)
KEYS = {str(i + 1): p for i, p in enumerate(PRESETS)}


def preset_label(p):
    return {"happy": T("笑顔"), "angry": T("怒り"), "sad": T("悲しみ"), "surprised": T("驚き"), "relaxed": T("ほほえみ"),
            "wink_l": T("左目ウィンク"), "wink_r": T("右目ウィンク"), "jito": T("じと目"), "pero": T("ぺろっ")}[p]


# ------------------------------------------------------------------------------------------------ model mapping

def _n(s):
    """Morph names differ in width and small kana between models: ウィンク / ウインク / ｳｨﾝｸ, ２ / 2."""
    s = unicodedata.normalize("NFKC", s).replace("ィ", "イ").replace(" ", "").lower()
    return s


# MMD: each channel lists alternatives; an alternative is [(morph, weight), ...] whose first morph must exist.
# MMD names its winks from the viewer: "ウィンク" closes the model's right eye, "ウィンク右" its left eye.
MMD = {
    "blink": [[("まばたき", 1)]],
    "blink_l": [[("ウィンク右", 1)], [("ウィンク２右", 1)]],
    "blink_r": [[("ウィンク", 1)], [("ウィンク２", 1)]],
    "aa": [[("あ", 1)]], "ih": [[("い", 1)]], "ou": [[("う", 1)]],
    "ee": [[("え", 1)], [("い", .6), ("あ", .3)]], "oh": [[("お", 1)]],
    "happy": [[("笑い", 1), ("にこり", .8)], [("にこり", 1)]],
    "angry": [[("怒り", 1), ("ｷﾘｯ", .6)], [("こらっ", 1)]],
    "sad": [[("困る", 1), ("じと目", .25)]],
    "surprised": [[("びっくり", 1), ("上", .6), ("瞳小", .4)], [("くわっ", 1)], [("上", 1), ("瞳小", .6)]],
    "relaxed": [[("なごみ", 1), ("にこり", .6)], [("にこり", 1), ("笑い", .4)]],
    "wink_l": [[("ウィンク右", 1)], [("ウィンク２右", 1)]],
    "wink_r": [[("ウィンク", 1)], [("ウィンク２", 1)]],
    "jito": [[("じと目", 1)]],
    "pero": [[("ぺろっ", 1)]],
}
VRM = {"blink": "blink", "blink_l": "blinkLeft", "blink_r": "blinkRight", "aa": "aa", "ih": "ih", "ou": "ou",
       "ee": "ee", "oh": "oh", "happy": "happy", "angry": "angry", "sad": "sad", "surprised": "surprised",
       "relaxed": "relaxed", "wink_l": "blinkLeft", "wink_r": "blinkRight"}
# VMC protocol (VRM 0.x blend shape names)
VMC = {"blink": "Blink", "blink_l": "Blink_L", "blink_r": "Blink_R", "aa": "A", "ih": "I", "ou": "U", "ee": "E",
       "oh": "O", "happy": "Joy", "angry": "Angry", "sad": "Sorrow", "relaxed": "Fun", "surprised": "Surprised"}


def mmd_table(names=None):
    """channel -> [(morph name, weight)] for an MMD model with these morph names (None: the standard names)."""
    have = None if names is None else {_n(k): k for k in names}
    out = {}
    for ch, alts in MMD.items():
        for alt in alts:
            if have is None:
                out[ch] = list(alt)
                break
            if _n(alt[0][0]) in have:
                out[ch] = [(have[_n(nm)], w) for nm, w in alt if _n(nm) in have]
                break
    return out


def vrm_table(names):
    have = set(names)
    out = {ch: [("vrm:" + v, 1.0)] for ch, v in VRM.items() if "vrm:" + v in have}
    if "jito" not in out and "vrm:blink" in have:
        out["jito"] = [("vrm:blink", .45)]                # half-closed eyes
    return out


def eyes(w):
    """Splits the eye channels into both-eyes blink + one-eye winks (MMD and VRM have both)."""
    l, r = float(w.get("blink_l", 0)), float(w.get("blink_r", 0))
    b = min(l, r)
    return {"blink": b, "blink_l": l - b, "blink_r": r - b}


def morph_weights(table, w):
    """Channel weights -> {morph name: weight}."""
    w = dict(w)
    w.update(eyes(w))
    out = {}
    for ch, v in w.items():
        if v <= 1e-3 or ch not in table:
            continue
        for nm, k in table[ch]:
            out[nm] = min(1.0, out.get(nm, 0) + v * k)
    return out


def compose(auto, preset_w):
    """Final channel weights from the automatic part (blinks, mouth) and the key expressions."""
    w = {c: 0.0 for c in CHANNELS}
    for c in AUTO:
        w[c] = float(auto.get(c, 0))
    for c in PRESETS:
        w[c] = float(preset_w.get(c, 0))
    # expressions that shape the eyes themselves hold the automatic blink back
    hold = max(w["happy"], w["relaxed"] * .7, w["jito"] * .8, w["surprised"] * .5)
    w["blink_l"] = max(w["blink_l"] * (1 - hold), w["wink_l"])
    w["blink_r"] = max(w["blink_r"] * (1 - hold), w["wink_r"])
    w["wink_l"] = w["wink_r"] = 0.0
    if w["pero"] > 0:
        for c in ("aa", "ih", "ou", "ee", "oh"):
            w[c] *= 1 - w["pero"]
    return w


class KeyExpression:
    """Expression chosen with the number keys, faded in and out."""
    FADE = .15

    def __init__(self):
        self.target = None
        self.w = {p: 0.0 for p in PRESETS}
        self.t = None

    def press(self, key):
        """'1'..'9' toggle an expression, '0' goes back to normal. Returns the new target (or None)."""
        p = KEYS.get(key)
        self.target = None if p is None or p == self.target else p
        return self.target

    def set(self, p):
        self.target = p

    def step(self, now):
        dt = 0 if self.t is None else max(0.0, now - self.t)
        self.t = now
        k = min(1.0, dt / self.FADE) if dt else 1.0
        for p in PRESETS:
            goal = 1.0 if p == self.target else 0.0
            self.w[p] += (goal - self.w[p]) * k
        return dict(self.w)


def key_track(events, times):
    """Preset weights [T, len(PRESETS)] at the given times from recorded key events [(t, preset or None)]."""
    out = np.zeros((len(times), len(PRESETS)), np.float32)
    if not events:
        return out
    ev = sorted(events, key=lambda e: e[0])
    tk = np.array([e[0] for e in ev])
    for j, p in enumerate(PRESETS):
        on = np.array([1.0 if e[1] == p else 0.0 for e in ev])
        # value of the step function, then a short linear fade from each switch
        idx = np.searchsorted(tk, times, side="right") - 1
        cur = np.where(idx >= 0, on[np.clip(idx, 0, None)], 0.0)
        prev = np.where(idx >= 1, on[np.clip(idx - 1, 0, None)], 0.0)
        since = np.where(idx >= 0, times - tk[np.clip(idx, 0, None)], 1e9)
        f = np.clip(since / KeyExpression.FADE, 0, 1)
        out[:, j] = prev + (cur - prev) * f
    return out


# ---------------------------------------------------------------------------------------------- face landmarks

MODEL = Path(__file__).with_name("res") / "face_landmark.tflite"
IRIS = Path(__file__).with_name("res") / "iris_landmark.tflite"
# MediaPipe face mesh (468 points): the performer's right eye is 33/133 (corners), 159-145 etc. (lids)
R_EYE = (33, 133, ((160, 144), (159, 145), (158, 153)))
L_EYE = (362, 263, ((385, 380), (386, 374), (387, 373)))
MOUTH = ((13, 14), (82, 87), (312, 317))
CORNERS, CHEEKS, NOSE = (61, 291), (234, 454), 1


class FaceNet:
    """MediaPipe face mesh + eye models through OpenCV (CPU, a few ms). One per thread."""

    def __init__(self):
        self.net = cv2.dnn.readNetFromTFLite(str(MODEL))
        self.out = self.net.getUnconnectedOutLayersNames()
        self.iris = cv2.dnn.readNetFromTFLite(str(IRIS))
        self.iout = self.iris.getUnconnectedOutLayersNames()

    def eye(self, img, pa, pb, flip):
        """Openness of one eye from the eye model (eyelid outline), pa / pb its corners in image pixels."""
        c = (pa + pb) / 2
        w = float(np.linalg.norm(pb - pa)) * 2.3
        if w < 6:
            return None
        ang = math.atan2(pb[1] - pa[1], pb[0] - pa[0])
        k = 64 / w
        ca, sa = math.cos(ang) * k, math.sin(ang) * k
        M = np.array([[ca, sa, 32 - ca * c[0] - sa * c[1]], [-sa, ca, 32 + sa * c[0] - ca * c[1]]], np.float32)
        x = cv2.warpAffine(img, M, (64, 64), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        if flip:                                           # the model knows the right eye; the left one is mirrored
            x = x[:, ::-1]
        x = cv2.cvtColor(np.ascontiguousarray(x), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.
        self.iris.setInput(x.transpose(2, 0, 1)[None])
        C, _ = self.iris.forward(self.iout)
        C = C.reshape(71, 3)[:, :2]
        e = lambda i, j: float(np.linalg.norm(C[i] - C[j]))
        # outline: 0 / 8 corners, 1-7 lower lid, 9-15 upper lid
        return float(np.mean([e(4, 12), e(3, 11), e(5, 13)]) / max(e(0, 8), 1e-6))

    def measure(self, img, uv, s):
        """Measurements of the face seen in img (body keypoints uv / s in pixels of img), or None."""
        cr = self.crop(uv, s)
        if cr is None:
            return None
        L, sc = self.run(img, cr)
        if sc < .5:
            return None
        m = measure(L)
        c, size, roll = cr
        k = 192 / size
        ca, sa = math.cos(roll) * k, math.sin(roll) * k
        M = np.array([[ca, sa, 96 - ca * c[0] - sa * c[1]], [-sa, ca, 96 + sa * c[0] - ca * c[1]]])
        Mi = cv2.invertAffineTransform(M)
        P = L @ Mi[:, :2].T + Mi[:, 2]                     # back to image pixels
        for side, (a, b, _), flip in (("r", R_EYE, False), ("l", L_EYE, True)):
            v = self.eye(img, P[a], P[b], flip)
            if v is not None:
                m["ear_" + side] = v
        return m

    def crop(self, uv, s):
        """Square face crop (centre, size, roll) from the body keypoints (nose, eyes, ears), or None."""
        nose, le, re = uv[0], uv[1], uv[2]
        if min(s[0], s[1], s[2]) < .3 or not np.isfinite(uv[:5]).all():
            return None
        em = (le + re) / 2
        ev = le - re                                       # facing the camera the left eye is on the image right
        d = float(np.hypot(*ev))
        ears = float(np.hypot(*(uv[3] - uv[4]))) if min(s[3], s[4]) > .3 else 0.
        size = max(3.4 * d, 1.45 * ears)
        if size < 24:
            return None
        c = em + (nose - em) * .45
        roll = math.atan2(ev[1], ev[0])
        if abs(roll) > 1.2:                                # upside down or a bad detection
            return None
        return c, size, roll

    def run(self, img, crop):
        """468 landmarks in image pixels and the face score, or (None, 0)."""
        c, size, roll = crop
        k = 192 / size
        ca, sa = math.cos(roll) * k, math.sin(roll) * k
        # image -> crop: rotate by -roll about c, scale, move c to the middle
        M = np.array([[ca, sa, 96 - ca * c[0] - sa * c[1]], [-sa, ca, 96 + sa * c[0] - ca * c[1]]], np.float32)
        x = cv2.warpAffine(img, M, (192, 192), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        x = cv2.cvtColor(x, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.
        self.net.setInput(x.transpose(2, 0, 1)[None])
        L, f = self.net.forward(self.out)
        score = 1 / (1 + math.exp(-float(np.ravel(f)[0])))
        L = L.reshape(468, 3)[:, :2]
        return L, score                                    # crop coordinates (upright face) are what we measure in


def measure(L):
    """Scale-free measurements of an upright face: eye openness, mouth opening and width, head turn."""
    def eye(e):
        a, b, lids = e
        w = np.linalg.norm(L[a] - L[b]) + 1e-6
        return float(np.mean([np.linalg.norm(L[u] - L[v]) for u, v in lids]) / w), float(w)
    er, wr = eye(R_EYE)
    el, wl = eye(L_EYE)
    mw = float(np.linalg.norm(L[CORNERS[0]] - L[CORNERS[1]])) + 1e-6
    mo = float(np.mean([np.linalg.norm(L[u] - L[v]) for u, v in MOUTH])) / mw
    fw = float(np.linalg.norm(L[CHEEKS[0]] - L[CHEEKS[1]])) + 1e-6
    turn = float((L[NOSE, 0] - L[CHEEKS[0], 0]) / (L[CHEEKS[1], 0] - L[CHEEKS[0], 0] + 1e-6)) - .5
    return dict(ear_r=er, ear_l=el, mouth=mo, width=mw / fw, turn=turn, eye_px=(wr + wl) / 2)


def frontal(uv, s):
    """How well a camera sees the face (for choosing one camera), from the body keypoints."""
    if min(s[0], s[1], s[2]) < .3 or not np.isfinite(uv[:3]).all():
        return 0.
    d = float(np.hypot(*(uv[1] - uv[2])))
    em = (uv[1] + uv[2]) / 2
    off = abs(float(uv[0, 0] - em[0])) / max(d, 1e-3)      # nose away from between the eyes: turned head
    return d * max(0., 1 - off * 1.5) * float(min(s[0], s[1], s[2]))


VOWEL_SHAPES = {"aa": (.80, 1.00), "ih": (.18, 1.13), "ou": (.18, .84), "ee": (.45, 1.08), "oh": (.60, .87)}


class FaceTracker:
    """Measurements over time -> smooth blink and mouth channels; calibrates itself to the performer."""

    def __init__(self, seed=0):
        self.ear = {"l": deque(maxlen=240), "r": deque(maxlen=240)}
        self.mo, self.mw = deque(maxlen=300), deque(maxlen=300)
        self.out = {c: 0.0 for c in AUTO}
        self.t_seen = -1e9
        self.auto = AutoBlink(seed)

    def update(self, t, m=None):
        """m: measure() of this moment (None if the face was not seen). Returns the AUTO channels."""
        o = self.out
        if m is not None and abs(m["turn"]) < .28:
            self.t_seen = t
            q = 1 - abs(m["turn"]) / .28
            for side in ("l", "r"):
                if q > .4:
                    self.ear[side].append(m["ear_" + side])
            close = {}
            for side in ("l", "r"):
                a = self.ear[side]
                if len(a) < 15:
                    close[side] = 0.
                    continue
                ref = float(np.percentile(a, 85))                  # this performer's open eye
                close[side] = float(np.clip((.70 * ref - m["ear_" + side]) / (.42 * ref), 0, 1))
            # a turned head shrinks the far eye: trust the near one for both (people blink both eyes)
            if m["turn"] > .1:
                close["l"] = close["r"]
            elif m["turn"] < -.1:
                close["r"] = close["l"]
            for side, ch in (("l", "blink_l"), ("r", "blink_r")):
                v = close[side]
                o[ch] = v if v > o[ch] else o[ch] * .35 + v * .65          # shut fast, open a little slower
            self.mo.append(m["mouth"])
            base = float(np.percentile(self.mo, 10)) if len(self.mo) > 20 else .02
            op = float(np.clip((m["mouth"] - base - .025) / .33, 0, 1))
            if op < .12:
                self.mw.append(m["width"])
            wref = float(np.median(self.mw)) if len(self.mw) > 10 else m["width"]
            wr = m["width"] / max(wref, 1e-3)
            amp = float(np.clip(op * 1.5 + max(0., abs(wr - 1) - .05) * 3, 0, 1))
            sh = {v: math.exp(-(((op - a) / .25) ** 2 + ((wr - b) / .06) ** 2) / 2) for v, (a, b) in VOWEL_SHAPES.items()}
            tot = sum(sh.values()) + 1e-9
            for v in VOWEL_SHAPES:
                goal = amp * sh[v] / tot
                o[v] += (goal - o[v]) * .6
        elif t - self.t_seen > 1.0:                        # face not seen for a while: blink now and then by itself
            b = self.auto(t)
            o["blink_l"] = o["blink_r"] = b
            for v in VOWEL_SHAPES:
                o[v] *= .7
        return dict(o)


class AutoBlink:
    """A natural blink every 2-6 s when the eyes cannot be seen."""

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.next = None

    def __call__(self, t):
        if self.next is None or t > self.next + .5:
            self.next = t + self.rng.uniform(2, 6)
        x = t - self.next                                 # close 60 ms, stay shut 60 ms, open 120 ms
        if 0 <= x < .06:
            return x / .06
        if .06 <= x < .12:
            return 1.
        if .12 <= x < .24:
            return 1 - (x - .12) / .12
        return 0.


# ----------------------------------------------------------------------------------------------------- voice

class VoiceAnalyzer:
    """Mouth shapes (あいうえお) and loudness from the microphone: LPC formants, F1 / F2 -> vowel."""
    SR = 16000
    # F1, F2 (Hz) of Japanese vowels, men and women
    VOWELS = {"aa": [(750, 1200), (850, 1400)], "ih": [(300, 2200), (320, 2800)], "ou": [(350, 1350), (380, 1650)],
              "ee": [(480, 1900), (550, 2400)], "oh": [(500, 850), (520, 1000)]}

    def __init__(self, sr):
        self.sr = int(sr)
        self.buf = np.zeros(0, np.float32)
        self.floor = -60.
        self.levels = deque(maxlen=400)
        self.out = {v: 0.0 for v in self.VOWELS}
        self.level = 0.0                                    # 0..1 loudness above the room noise
        self.active = False

    def _to16k(self, x):
        if self.sr == self.SR:
            return x
        from scipy.signal import resample_poly
        g = math.gcd(self.SR, self.sr)
        return resample_poly(x, self.SR // g, self.sr // g).astype(np.float32)

    def feed(self, x):
        """Mono float samples at the device rate. Returns a list of (samples consumed so far, weights) per 16 ms hop."""
        self.buf = np.concatenate([self.buf, self._to16k(np.asarray(x, np.float32))])
        res = []
        N, H = 512, 256
        while len(self.buf) >= N:
            res.append(self._frame(self.buf[:N]))
            self.buf = self.buf[H:]
        return res

    def _frame(self, f):
        rms = float(np.sqrt(np.mean(f * f)) + 1e-9)
        db = 20 * math.log10(rms)
        self.levels.append(db)
        if len(self.levels) > 30:
            self.floor = float(np.percentile(self.levels, 10))
        lv = float(np.clip((db - self.floor - 8) / 24, 0, 1))
        zc = float(np.mean(np.abs(np.diff(np.sign(f))) > 0))
        voiced = lv > 0 and zc < .25
        goal = {v: 0.0 for v in self.VOWELS}
        if voiced:
            F = self.formants(f)
            if F is not None:
                p = self.classify(*F)
                for v in goal:
                    goal[v] = p[v] * lv
            else:
                goal["aa"] = lv * .5
        for v in goal:                                      # open quickly, close a little slower
            k = .6 if goal[v] > self.out[v] else .3
            self.out[v] += (goal[v] - self.out[v]) * k
        self.level, self.active = lv, voiced
        return dict(self.out)

    def formants(self, f):
        from scipy.linalg import solve_toeplitz
        x = np.append(f[0], f[1:] - .97 * f[:-1]) * np.hamming(len(f))
        p = 14
        r = np.correlate(x, x, "full")[len(x) - 1:len(x) + p]
        if r[0] <= 1e-9:
            return None
        r[0] *= 1.0001
        try:
            a = solve_toeplitz(r[:p], -r[1:p + 1])
        except Exception:
            return None
        roots = np.roots(np.concatenate([[1], a]))
        roots = roots[np.imag(roots) > 0]
        fr = np.angle(roots) * self.SR / (2 * np.pi)
        bw = -np.log(np.abs(roots) + 1e-12) * self.SR / np.pi
        c = sorted(f_ for f_, b in zip(fr, bw) if 200 < f_ < 3800 and b < 500)
        if len(c) < 2:
            return None
        f1 = c[0]
        f2 = next((x_ for x_ in c[1:] if x_ > f1 + 250), None)
        if f2 is None or f1 > 1100:
            return None
        return f1, f2

    def classify(self, f1, f2):
        d = {}
        for v, ps in self.VOWELS.items():
            d[v] = min(((math.log(f1 / a)) / .18) ** 2 + ((math.log(f2 / b)) / .14) ** 2 for a, b in ps)
        m = min(d.values())
        e = {v: math.exp(-(x - m) / 2) for v, x in d.items()}
        s = sum(e.values())
        return {v: x / s for v, x in e.items()}


def voice_track(wav, t0, times):
    """Vowel channels [T, 5] for the given times from a recorded voice file (start time t0)."""
    import wave
    out = np.zeros((len(times), 5), np.float32)
    try:
        with wave.open(str(wav), "rb") as w:
            sr, n, ch, sw = w.getframerate(), w.getnframes(), w.getnchannels(), w.getsampwidth()
            raw = w.readframes(n)
    except Exception:
        return None
    if sw != 2:
        return None
    x = np.frombuffer(raw, "<i2").astype(np.float32) / 32768
    if ch > 1:
        x = x.reshape(-1, ch).mean(1)
    va = VoiceAnalyzer(sr)
    hop = 256 / VoiceAnalyzer.SR
    res = []
    step = sr // 10
    for i in range(0, len(x), step):
        res += va.feed(x[i:i + step])
    if not res:
        return out
    tt = t0 + (np.arange(len(res)) * hop) + 512 / VoiceAnalyzer.SR / 2
    arr = np.array([[r[v] for v in ("aa", "ih", "ou", "ee", "oh")] for r in res], np.float32)
    for j in range(5):
        out[:, j] = np.interp(times, tt, arr[:, j], left=0, right=0)
    return out


# ------------------------------------------------------------------------------------------- recorded takes

def solve_face(take, det, motion, calib, use_camera=True, progress=None, cancel=None, extras=True):
    """extras: also the voice and the number keys (they belong to the first person)."""
    """Channel weights [T, len(CHANNELS)] for a solved take, from the colour video, the voice and the keys."""
    from .camera import decode
    say = progress or (lambda s, f: None)
    T_ = len(motion)
    times = take.span[0] + motion.t0 + np.arange(T_) / motion.fps
    auto = np.zeros((T_, len(AUTO)), np.float32)
    meas = [None] * T_
    if use_camera and take.kind != "demo" and MODEL.exists():
        c = calib.select(take.meta["serials"]) if calib is not None else None
        dts = c.dt if c is not None else np.zeros(len(take.cams))
        # the camera that sees the face best, frame by frame (with a little stickiness)
        score = np.zeros((len(det), T_))
        near = np.zeros((len(det), T_), int)
        for v, (tv, uv, s, _) in enumerate(det):
            if len(tv) == 0:
                continue
            k = np.clip(np.searchsorted(tv, times + dts[v]), 0, len(tv) - 1)
            near[v] = k
            score[v] = [frontal(uv[i], s[i]) for i in k]
        pick = np.full(T_, -1)
        cur = -1
        for i in range(T_):
            b = int(np.argmax(score[:, i]))
            if score[b, i] <= 0:
                cur = -1
            elif cur < 0 or score[cur, i] <= 0 or score[b, i] > 1.3 * score[cur, i]:
                cur = b
            pick[i] = cur
        jobs = [i for i in range(T_) if pick[i] >= 0]
        done = [0]
        lock = threading.Lock()
        local = threading.local()

        def work(i):
            if cancel and cancel():
                return
            net = getattr(local, "net", None)
            if net is None:
                net = local.net = FaceNet()
            v, k = pick[i], near[pick[i], i]
            tv, uv, s, _ = det[v]
            if net.crop(uv[k], s[k]) is not None:
                img = decode(take.read(v, k, want_depth=False).jpeg, half=False)
                if img is not None:
                    meas[i] = net.measure(img, uv[k] * (img.shape[1] / 1920), s[k])
            with lock:
                done[0] += 1
                if done[0] % 10 == 0:
                    say(T("表情を解析中"), done[0] / max(len(jobs), 1))
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(4) as ex:
            list(ex.map(work, jobs))
        if cancel and cancel():
            return None
    ft = FaceTracker(seed=len(motion))
    for i in range(T_):
        o = ft.update(float(times[i]), meas[i])
        auto[i] = [o[c] for c in AUTO]
    meta = take.dir / "voice.json"
    if extras and meta.exists():
        try:
            vm = json.loads(meta.read_text(encoding="utf-8"))
            vt = voice_track(take.dir / "voice.wav", float(vm["t0"]), times)
            if vt is not None:
                act = vt.sum(1) > .05
                auto[act, 2:] = vt[act]                    # the voice decides the mouth while there is voice
        except Exception:
            pass
    keys = []
    kf = take.dir / "face_keys.json"
    if extras and kf.exists():
        try:
            keys = [(float(t), p) for t, p in json.loads(kf.read_text(encoding="utf-8"))]
        except Exception:
            keys = []
    kt = key_track(keys, times)
    out = np.zeros((T_, len(CHANNELS)), np.float32)
    for i in range(T_):
        w = compose(dict(zip(AUTO, auto[i])), dict(zip(PRESETS, kt[i])))
        out[i] = [w[c] for c in CHANNELS]
    return out
