"""Keypoints -> skeleton.  World frame: Y up, the performer faces +Z, their left is +X (right-handed)."""
import numpy as np

# Halpe26 order (RTMPose body+feet)
KP = ["nose", "leye", "reye", "lear", "rear", "lsho", "rsho", "lelb", "relb", "lwri", "rwri",
      "lhip", "rhip", "lknee", "rknee", "lank", "rank", "head", "neck", "hip",
      "lbtoe", "rbtoe", "lstoe", "rstoe", "lheel", "rheel"]
I = {n: i for i, n in enumerate(KP)}
NJ = len(KP)
FLIP = np.array([0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 17, 18, 19, 21, 20, 23, 22, 25, 24])
# distance from the visible surface to the joint centre (m)
RADIUS = np.array([.01, .02, .02, .04, .04, .06, .06, .04, .04, .025, .025, .10, .10, .055, .055, .04, .04,
                   .08, .06, .11, .015, .015, .015, .015, .03, .03])

# pairs kept at constant length: (a, b, sigma in m)
RIGID = [(I[a], I[b], s) for a, b, s in [
    ("lsho", "lelb", .004), ("rsho", "relb", .004), ("lelb", "lwri", .004), ("relb", "rwri", .004),
    ("lhip", "lknee", .004), ("rhip", "rknee", .004), ("lknee", "lank", .004), ("rknee", "rank", .004),
    ("lhip", "rhip", .004), ("hip", "lhip", .004), ("hip", "rhip", .004),
    ("lsho", "rsho", .012), ("neck", "lsho", .010), ("neck", "rsho", .010), ("neck", "hip", .015),
    ("lank", "lheel", .004), ("rank", "rheel", .004), ("lank", "lbtoe", .006), ("rank", "rbtoe", .006),
    ("lheel", "lbtoe", .005), ("rheel", "rbtoe", .005), ("lheel", "lstoe", .005), ("rheel", "rstoe", .005),
    ("lbtoe", "lstoe", .004), ("rbtoe", "rstoe", .004),
    ("lear", "rear", .004), ("nose", "lear", .004), ("nose", "rear", .004), ("leye", "reye", .003),
    ("nose", "leye", .003), ("nose", "reye", .003), ("leye", "lear", .004), ("reye", "rear", .004),
    ("head", "lear", .008), ("head", "rear", .008), ("head", "nose", .008), ("neck", "lear", .020),
    ("neck", "rear", .020)]]
MIRROR_PAIR = {}
for _i, (_a, _b, _s) in enumerate(RIGID):
    for _k, (_c, _d, _s2) in enumerate(RIGID):
        if {int(FLIP[_a]), int(FLIP[_b])} == {_c, _d}:
            MIRROR_PAIR[_i] = _k

BONES = ["Hips", "Spine", "Chest", "Neck", "Head",
         "LeftShoulder", "LeftUpperArm", "LeftLowerArm", "LeftHand",
         "RightShoulder", "RightUpperArm", "RightLowerArm", "RightHand",
         "LeftUpperLeg", "LeftLowerLeg", "LeftFoot", "RightUpperLeg", "RightLowerLeg", "RightFoot"]
B = {n: i for i, n in enumerate(BONES)}
PARENT = [-1, 0, 1, 2, 3, 2, 5, 6, 7, 2, 9, 10, 11, 0, 13, 14, 0, 16, 17]
DRAW = [(I[a], I[b]) for a, b in [
    ("hip", "neck"), ("neck", "head"), ("lsho", "rsho"), ("lsho", "lelb"), ("lelb", "lwri"), ("rsho", "relb"),
    ("relb", "rwri"), ("lhip", "rhip"), ("lhip", "lknee"), ("lknee", "lank"), ("rhip", "rknee"),
    ("rknee", "rank"), ("lank", "lheel"), ("lheel", "lbtoe"), ("lbtoe", "lstoe"), ("rank", "rheel"),
    ("rheel", "rbtoe"), ("rbtoe", "rstoe")]]


def unit(v, fallback=None):
    n = np.linalg.norm(v)
    if not np.isfinite(n) or n < 1e-6:
        return np.array(fallback if fallback is not None else [0, 1.0, 0])
    return v / n


def frame_xy(x, y):
    """Rotation whose Y column is exactly y and X column as close to x as possible."""
    y = unit(y)
    z = unit(np.cross(x, y), [0, 0, 1.0])
    return np.stack([np.cross(y, z), y, z], 1)


def shortest(a, b):
    """Smallest rotation taking unit a to unit b."""
    v, c = np.cross(a, b), float(a @ b)
    if c < -0.9999:
        o = unit(np.cross(a, [0, 0, 1.0] if abs(a[2]) < .9 else [1.0, 0, 0]))
        return 2 * np.outer(o, o) - np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


def smooth01(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


# ---- quaternions (x y z w) --------------------------------------------------
def mat2quat(R):
    R = np.asarray(R, float)
    m = R.reshape(-1, 3, 3)
    t = np.stack([1 + m[:, 0, 0] - m[:, 1, 1] - m[:, 2, 2], 1 - m[:, 0, 0] + m[:, 1, 1] - m[:, 2, 2],
                  1 - m[:, 0, 0] - m[:, 1, 1] + m[:, 2, 2], 1 + m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]], 1)
    k = t.argmax(1)
    q = np.empty((len(m), 4))
    d = [m[:, 2, 1] - m[:, 1, 2], m[:, 0, 2] - m[:, 2, 0], m[:, 1, 0] - m[:, 0, 1]]
    s01, s02, s12 = m[:, 0, 1] + m[:, 1, 0], m[:, 0, 2] + m[:, 2, 0], m[:, 1, 2] + m[:, 2, 1]
    cand = np.stack([np.stack([t[:, 0], s01, s02, d[0]], 1), np.stack([s01, t[:, 1], s12, d[1]], 1),
                     np.stack([s02, s12, t[:, 2], d[2]], 1), np.stack([d[0], d[1], d[2], t[:, 3]], 1)], 1)
    q = cand[np.arange(len(m)), k]
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    return q.reshape(R.shape[:-2] + (4,))


def quat2mat(q):
    q = np.asarray(q, float)
    x, y, z, w = np.moveaxis(q / np.linalg.norm(q, axis=-1, keepdims=True), -1, 0)
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                     np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


def half_rot(A, C, f=0.5):
    """Rotation a fraction f of the way from A to C."""
    qa, qc = mat2quat(A), mat2quat(C)
    if qa @ qc < 0:
        qc = -qc
    d = np.clip(qa @ qc, -1, 1)
    if d > 0.9995:
        return quat2mat(qa * (1 - f) + qc * f)
    o = np.arccos(d)
    return quat2mat((np.sin((1 - f) * o) * qa + np.sin(f * o) * qc) / np.sin(o))


# ---- body proportions --------------------------------------------------------
DEFAULT_BODY = dict(hip_w=.20, thigh=.40, shin=.40, torso=.50, sho_x=.18, sho_y=-.03, sho_z=0.0, uarm=.28,
                    farm=.25, hand=.17, neck=.16, ankle=.09, foot=.19, heel=.05)


def measure_body(X):
    """Median proportions from world keypoints X [T,J,3] (NaN = missing)."""
    b = dict(DEFAULT_BODY)

    def L(*pairs):
        v = [np.linalg.norm(X[:, I[a]] - X[:, I[c]], axis=1) for a, c in pairs]
        v = np.concatenate(v)
        v = v[np.isfinite(v)]
        return float(np.median(v)) if len(v) > 5 else None

    def put(k, v, lo, hi):
        if v is not None and lo < v < hi:
            b[k] = v
    put("hip_w", L(("lhip", "rhip")), .10, .45)
    put("thigh", L(("lhip", "lknee"), ("rhip", "rknee")), .2, .65)
    put("shin", L(("lknee", "lank"), ("rknee", "rank")), .2, .65)
    put("torso", L(("hip", "neck")), .25, .8)
    put("uarm", L(("lsho", "lelb"), ("rsho", "relb")), .12, .45)
    put("farm", L(("lelb", "lwri"), ("relb", "rwri")), .12, .40)
    put("heel", L(("lank", "lheel"), ("rank", "rheel")), .02, .12)
    f = L(("lheel", "lbtoe"), ("rheel", "rbtoe"))
    if f:
        put("foot", f * .8, .10, .30)
    n = L(("neck", "head"))
    if n:
        put("neck", n * .55, .08, .25)
    # shoulder position relative to the neck, in the chest frame
    rel = []
    for x in X[:: max(1, len(X) // 400)]:
        p = x[[I["lsho"], I["rsho"], I["neck"], I["hip"]]]
        if not np.isfinite(p).all():
            continue
        R = frame_xy(p[0] - p[1], p[2] - p[3])
        l, r = R.T @ (p[0] - p[2]), R.T @ (p[1] - p[2])
        rel.append([(l[0] - r[0]) / 2, (l[1] + r[1]) / 2, (l[2] + r[2]) / 2])
    if len(rel) > 5:
        m = np.median(rel, 0)
        b["sho_x"] = float(np.clip(m[0], .10, .30))
        b["sho_y"] = float(np.clip(m[1], -.12, .05))
        b["sho_z"] = float(np.clip(m[2], -.06, .06))
    a = X[:, [I["lank"], I["rank"]], 1]
    a = a[np.isfinite(a)]
    if len(a) > 20:
        b["ankle"] = float(np.clip(np.percentile(a, 10), .05, .14))
    return b


# ---- upper-body mode: legs out of view -------------------------------------
LEGS = [I[n] for n in ("lknee", "rknee", "lank", "rank", "lbtoe", "rbtoe", "lstoe", "rstoe", "lheel", "rheel")]


def legs_from_height(h):
    """Leg proportions of a person h metres tall (hip joint at about 0.525 h)."""
    return dict(thigh=.245 * h, shin=.235 * h, ankle=.045 * h, foot=.11 * h, heel=.03 * h)


LEG_POSES = ("stand", "straight", "sit", "lean")


def plant_legs(X, body, pose="stand"):
    """Legs for upper-body mode, built under the tracked hips (floor at y = 0).

    stand:    feet on the floor under the hips; the knees bend when the hips go down
    straight: legs hang straight down from the hips at full length (the feet follow the hips)
    sit:      sitting on a chair: thighs forward, shins down to the floor
    lean:     leaning back against a wall: feet forward, legs nearly straight
    X [J,3] or [T,J,3]; returns a copy with the leg points replaced."""
    if pose is True:
        pose = "straight"
    elif not pose:
        pose = "stand"
    X = np.array(X, float)
    one = X.ndim == 2
    if one:
        X = X[None]
    up = np.array([0, 1., 0])
    L1, L2, ah = body["thigh"], body["shin"], body["ankle"]
    straight = pose == "straight"
    reach = L1 + L2 - (2e-5 if straight else 1e-3)      # a hair short so the knee keeps its direction (MMD leg IK)
    for f in range(len(X)):
        x = X[f]
        if not np.isfinite(x[[I["lhip"], I["rhip"]]]).all():
            continue
        lat = x[I["lhip"]] - x[I["rhip"]]
        lat[1] = 0
        lat = unit(lat, [1., 0, 0])
        fw = np.cross(lat, up)
        F = np.stack([lat, up, fw], 1)
        for s, l in ((1, "l"), (-1, "r")):
            hp = x[I[l + "hip"]]
            hh = hp[1] - ah                                 # hip height above the ankles
            if straight:
                an = hp - up * (L1 + L2) + fw * .02
            elif pose == "sit":                             # knees above the feet when the seat is shin-high
                an = np.array([hp[0], ah, hp[2]]) + fw * (.95 * L1) + lat * (s * .03)
            elif pose == "lean":                            # feet as far forward as keeps the legs almost straight
                fwd = np.sqrt(max((.998 * reach) ** 2 - hh * hh, 0))
                an = np.array([hp[0], ah, hp[2]]) + fw * np.clip(fwd, .25 * reach, .6 * reach)
            else:
                an = np.array([hp[0], ah, hp[2]]) + fw * .02
            d = an - hp
            n = np.linalg.norm(d)
            if n > reach:                                   # hips higher than the legs reach: straight legs
                an = hp + d / n * reach
                d, n = an - hp, reach
            dd = d / n
            ca = np.clip((L1 * L1 + n * n - L2 * L2) / (2 * L1 * n), -1, 1)
            k = unit(fw + up, fw) if pose == "sit" else fw  # knees point forward (up and forward when seated)
            b = unit(k - dd * (k @ dd), fw)
            x[I[l + "knee"]] = hp + L1 * (dd * ca + b * np.sqrt(1 - ca * ca))
            x[I[l + "ank"]] = an
            x[I[l + "heel"]] = an + F @ np.array([0, -ah + .02, -.05])
            x[I[l + "btoe"]] = an + F @ np.array([-s * .025, -ah + .02, .15])
            x[I[l + "stoe"]] = an + F @ np.array([s * .04, -ah + .02, .11])
    return X[0] if one else X


def rest_offsets(b):
    """Offset of every bone from its parent in the T-pose (m)."""
    t = b["torso"]
    cl = .25 * b["sho_x"]
    o = np.zeros((len(BONES), 3))
    o[B["Spine"]] = [0, .20 * t, 0]
    o[B["Chest"]] = [0, .30 * t, 0]
    o[B["Neck"]] = [0, .50 * t, 0]
    o[B["Head"]] = [0, b["neck"] * .75, 0]
    for s, n in ((1, "Left"), (-1, "Right")):
        o[B[n + "Shoulder"]] = [s * cl, .50 * t + b["sho_y"], b["sho_z"]]
        o[B[n + "UpperArm"]] = [s * (b["sho_x"] - cl), 0, 0]
        o[B[n + "LowerArm"]] = [s * b["uarm"], 0, 0]
        o[B[n + "Hand"]] = [s * b["farm"], 0, 0]
        o[B[n + "UpperLeg"]] = [s * b["hip_w"] / 2, 0, 0]
        o[B[n + "LowerLeg"]] = [0, -b["thigh"], 0]
        o[B[n + "Foot"]] = [0, -b["shin"], 0]
    return o


def hip_height(b):
    return b["thigh"] + b["shin"] + b["ankle"]


def fk(root, R, off):
    """Joint positions from global rotations. root [...,3], R [...,B,3,3]."""
    P = np.zeros(R.shape[:-2] + (3,))
    P[..., 0, :] = root
    for i in range(1, len(BONES)):
        p = PARENT[i]
        P[..., i, :] = P[..., p, :] + np.einsum("...ij,j->...i", R[..., p, :, :], off[i])
    return P


class Solver:
    """Frame-by-frame rotation solve. Keeps the last good limb twist for straight limbs."""

    def __init__(self, body):
        self.body = body
        self.off = rest_offsets(body)
        self.prev = {}

    def _twist(self, key, ref, hinge, w):
        """Blend the hinge axis (trusted when the limb is bent) into the reference axis."""
        h = hinge if hinge @ ref >= -.3 else ref      # an elbow/knee cannot bend backwards
        a = unit((1 - w) * ref + w * h, ref)
        p = self.prev.get(key)
        if p is not None:
            a = unit(.65 * a + .35 * p, a)
        self.prev[key] = a
        return a

    def solve(self, X):
        g = lambda n: X[I[n]]
        R = np.tile(np.eye(3), (len(BONES), 1, 1))
        torso = unit(g("neck") - g("hip"))
        hx = unit(g("lhip") - g("rhip"), [1.0, 0, 0])
        sx = unit(g("lsho") - g("rsho"), [1.0, 0, 0])
        Rh, Rc = frame_xy(hx, torso), frame_xy(sx, torso)
        # the pelvis takes part of the thighs' swing so deep bends do not look like a board
        legs = unit(unit(g("lhip") - g("lknee")) + unit(g("rhip") - g("rknee")), torso)
        if legs @ torso > .2:
            up = unit(.75 * torso + .25 * legs)
            Rh = frame_xy(hx, up)
        R[B["Hips"]], R[B["Chest"]] = Rh, Rc
        R[B["Spine"]] = half_rot(Rh, Rc)
        # head: ear axis + direction from ears to the middle of the face
        ear = (g("lear") + g("rear")) / 2
        face = (g("nose") + (g("leye") + g("reye")) / 2) / 2
        z = unit(face - ear, Rc[:, 2])
        x = unit(g("lear") - g("rear"), Rc[:, 0])
        x = unit(x - z * (x @ z), Rc[:, 0])
        Rhead = np.stack([x, np.cross(z, x), z], 1)
        if np.trace(Rc.T @ Rhead) < -.2:                 # > ~125 deg away from the chest: not plausible
            Rhead = self.prev.get("head", Rc)
        self.prev["head"] = Rhead
        R[B["Head"]], R[B["Neck"]] = Rhead, half_rot(Rc, Rhead, .4)
        for s, L, l in ((1, "Left", "l"), (-1, "Right", "r")):
            sho, elb, wri = g(l + "sho"), g(l + "elb"), g(l + "wri")
            base = g("neck") + Rc @ np.array([s * .25 * self.body["sho_x"], self.body["sho_y"], self.body["sho_z"]])
            d = unit(Rc.T @ (sho - base), [s, 0, 0])
            d = unit(.5 * d + .5 * np.array([s, 0, 0]))   # half weight: shoulder keypoints are noisy
            Rs = Rc @ shortest(np.array([s, 0, 0.0]), d)
            R[B[L + "Shoulder"]] = Rs
            u, f = unit(elb - sho, Rs[:, 0] * s), unit(wri - elb, Rs[:, 0] * s)
            sw = Rs @ shortest(np.array([s, 0, 0.0]), unit(Rs.T @ u))
            c = np.cross(u, f)
            hinge = unit(-s * c, sw[:, 1])
            # twist reference relative to the swing frame, so it follows the arm
            w = smooth01(np.linalg.norm(c), .12, .45)
            ref = self.prev.get(L + "armref")
            ref = sw[:, 1] if ref is None else unit(sw @ ref, sw[:, 1])
            h = hinge
            y = unit((1 - w) * ref + w * h, ref) if h @ ref > -.95 else h
            loc = sw.T @ y
            if w > .5:
                self.prev[L + "armref"] = loc
            elif L + "armref" in self.prev:               # straight arm: relax slowly to neutral twist
                self.prev[L + "armref"] = unit(.98 * self.prev[L + "armref"] + .02 * np.array([0, 1.0, 0]))

            def arm(dx, y):
                x = s * dx
                y = unit(y - x * (y @ x), sw[:, 1])
                return np.stack([x, y, np.cross(x, y)], 1)
            R[B[L + "UpperArm"]] = arm(u, y)
            R[B[L + "LowerArm"]] = R[B[L + "Hand"]] = arm(f, y)

            hip, kn, an = g(l + "hip"), g(l + "knee"), g(l + "ank")
            toe = .6 * g(l + "btoe") + .4 * g(l + "stoe")
            heel = g(l + "heel")
            t, sh = unit(kn - hip, -Rh[:, 1]), unit(an - kn, -Rh[:, 1])
            foot = unit(toe - heel, Rh[:, 2])
            swl = Rh @ shortest(np.array([0, -1.0, 0]), unit(Rh.T @ t))
            xf = np.cross(-sh, foot)                      # knee axis suggested by the foot direction
            wf = smooth01(np.linalg.norm(xf), .3, .8) * .6
            ref = unit((1 - wf) * swl[:, 0] + wf * unit(xf, swl[:, 0]), swl[:, 0]) if xf @ swl[:, 0] > 0 else swl[:, 0]
            c = np.cross(t, sh)
            x = self._twist(L + "knee", ref, unit(c, ref), smooth01(np.linalg.norm(c), .10, .40))

            def leg(dy, x):
                y = -dy
                x = unit(x - y * (x @ y), swl[:, 0])
                return np.stack([x, y, np.cross(x, y)], 1)
            R[B[L + "UpperLeg"]], Rl = leg(t, x), leg(sh, x)
            R[B[L + "LowerLeg"]] = Rl
            lat = s * (g(l + "stoe") - g(l + "btoe"))
            lat = unit(.5 * unit(lat, Rl[:, 0]) + .5 * Rl[:, 0], Rl[:, 0])
            lat = unit(lat - foot * (lat @ foot), Rl[:, 0])
            R[B[L + "Foot"]] = np.stack([lat, np.cross(foot, lat), foot], 1)
        return X[I["hip"]].copy(), R


# ---- fingers ------------------------------------------------------------------
# 15 joints per hand: finger f (thumb, index, middle, ring, little), segment k (0 = nearest the palm) -> 3 f + k.
# The thumb's first segment is the metacarpal (MMD 親指０, VRM 1.0 ThumbMetacarpal).  Rotations are local
# (relative to the parent joint, the first segments relative to the hand); identity = the T-pose hand, palm down.
FINGERS = ("Thumb", "Index", "Middle", "Ring", "Little")
NF = 15
SIDES = ("Left", "Right")
HAND_BASE = (1, 5, 9, 13, 17)                           # MediaPipe hand landmark where each finger starts
# joint positions on the palm (hand frame, m, left hand; x toward the fingers, z toward the thumb) and segment lengths
_BASE = ((.030, -.012, .022), (.092, 0, .028), (.095, 0, .006), (.088, 0, -.014), (.078, -.004, -.032))
_SEG = ((.045, .032, .028), (.042, .025, .020), (.046, .028, .022), (.043, .027, .021), (.034, .020, .018))


def finger_rest(s, hand=.18):
    """Rest directions D [15,3] (unit, hand frame) and joint heads H [15,3] relative to the wrist for side s (+1 left)."""
    k = hand / .18
    D, H = np.zeros((NF, 3)), np.zeros((NF, 3))
    for f in range(5):
        p = np.array(_BASE[f]) * [s, 1, 1] * k
        for j in range(3):
            if f == 0:
                d = unit(np.array([s * (.70 if j == 0 else .80), -.10, .70 if j == 0 else .60]))
            else:
                d = np.array([s, 0, 0.])
            D[3 * f + j], H[3 * f + j] = d, p
            p = p + d * _SEG[f][j] * k
    return D, H


def finger_tips(s, hand=.18):
    """End of each finger's last segment (hand frame) [5,3]."""
    D, H = finger_rest(s, hand)
    k = hand / .18
    return np.array([H[3 * f + 2] + D[3 * f + 2] * _SEG[f][2] * k for f in range(5)])


def rz(a):
    c, s_ = np.cos(a), np.sin(a)
    return np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1.]])


def relaxed_fingers(s):
    """A loose, slightly curled hand [15,3,3] (local rotations), used where the hand was not seen."""
    L = np.tile(np.eye(3), (NF, 1, 1))
    for f in range(1, 5):
        for j, a in enumerate((12, 18, 10)):
            L[3 * f + j] = rz(-s * np.radians(a + 2 * f))          # curling toward the palm (-Y)
    L[1] = rz(-s * np.radians(8))
    return L


def finger_globals(Rhand, loc):
    """Global rotations of the 15 finger joints [...,15,3,3] from the hand's global rotation and the locals."""
    G = np.empty(loc.shape)
    for f in range(5):
        p = Rhand
        for j in range(3):
            i = 3 * f + j
            G[..., i, :, :] = p @ loc[..., i, :, :]
            p = G[..., i, :, :]
    return G


def full_rotations(R, fingers=None):
    """Body rotations [...,B,3,3] + both hands' finger joints -> [...,B+30,3,3] (left 15, then right 15)."""
    if fingers is None:
        loc = np.stack([relaxed_fingers(1), relaxed_fingers(-1)])
        loc = np.broadcast_to(loc, R.shape[:-3] + loc.shape)
    else:
        loc = quat2mat(fingers) if fingers.shape[-1] == 4 else fingers
    out = [R]
    for k, side in enumerate(SIDES):
        out.append(finger_globals(R[..., B[side + "Hand"], :, :], loc[..., k, :, :, :]))
    return np.concatenate(out, -3)


def finger_points(P_hand, Rhand, Gf, s, hand=.18):
    """Joint positions of one hand [20,3]: the 15 joint heads, then the 5 finger tips."""
    D, H = finger_rest(s, hand)
    k = hand / .18
    out = []
    tips = []
    for f in range(5):
        p = P_hand + Rhand @ H[3 * f]
        for j in range(3):
            i = 3 * f + j
            out.append(p)
            p = p + Gf[i] @ (D[i] * _SEG[f][j] * k)
        tips.append(p)
    return np.array(out + tips)


class Motion:
    """Solved take: root [T,3], global rotations R [T,B,3,3], proportions, fps."""

    def __init__(self, fps, root, R, body, X=None):
        self.fps, self.root, self.R, self.body, self.X = float(fps), root, R, body, X
        self.off = rest_offsets(body)
        self.t0 = 0.                                     # seconds between the start of the recording and frame 0
        self.face = None                                 # expression channels [T, len(face.CHANNELS)] or None
        self.fingers = None                              # finger joints [T, 2, 15, 4] local quaternions or None
        self.hand_conf = None                            # [T, 2] how well each hand was seen (0..1) or None

    def __len__(self):
        return len(self.root)

    def positions(self):
        return fk(self.root, self.R, self.off)

    def local(self):
        L = self.R.copy()
        for i in range(1, len(BONES)):
            L[:, i] = np.einsum("tji,tjk->tik", self.R[:, PARENT[i]], self.R[:, i])
        return L

    def cut(self, a, b):
        m = Motion(self.fps, self.root[a:b], self.R[a:b], self.body, None if self.X is None else self.X[a:b])
        m.t0 = self.t0 + a / self.fps
        m.face = None if self.face is None else self.face[a:b]
        m.fingers = None if self.fingers is None else self.fingers[a:b]
        m.hand_conf = None if self.hand_conf is None else self.hand_conf[a:b]
        return m

    def copy(self):
        m = self.cut(0, len(self))
        m.root, m.R = m.root.copy(), m.R.copy()
        for k in ("X", "face", "fingers", "hand_conf"):
            v = getattr(m, k)
            if v is not None:
                setattr(m, k, v.copy())
        return m

    def full_R(self):
        """Global rotations of the body and both hands' fingers [T, B+30, 3, 3]."""
        return full_rotations(self.R, self.fingers)

    def pad(self, before, after):
        """Holds the first / last pose for extra frames (several people share one timeline)."""
        def ext(x):
            if x is None or not len(x):
                return x
            return np.concatenate([np.repeat(x[:1], before, 0), x, np.repeat(x[-1:], after, 0)])
        m = Motion(self.fps, ext(self.root), ext(self.R), self.body, ext(self.X))
        m.t0 = self.t0 - before / self.fps
        m.face = ext(self.face)
        m.fingers = ext(self.fingers)
        m.hand_conf = ext(self.hand_conf)
        return m

    def save(self, path):
        np.savez_compressed(path, t0=self.t0, fps=self.fps, root=self.root, q=mat2quat(self.R),
                            body_k=list(self.body), body_v=list(self.body.values()),
                            X=self.X if self.X is not None else np.zeros(0),
                            face=self.face.astype(np.float16) if self.face is not None else np.zeros(0),
                            fingers=self.fingers.astype(np.float32) if self.fingers is not None else np.zeros(0),
                            hand_conf=self.hand_conf.astype(np.float16) if self.hand_conf is not None else np.zeros(0))

    @staticmethod
    def load(path):
        d = np.load(path)
        X = d["X"] if d["X"].size else None
        m = Motion(float(d["fps"]), d["root"], quat2mat(d["q"]),
                   {str(k): float(v) for k, v in zip(d["body_k"], d["body_v"])}, X)
        m.t0 = float(d["t0"]) if "t0" in d else 0.
        if "face" in d and d["face"].size:
            m.face = d["face"].astype(np.float32)
        if "fingers" in d and d["fingers"].size:
            m.fingers = d["fingers"].astype(np.float32)
        if "hand_conf" in d and d["hand_conf"].size:
            m.hand_conf = d["hand_conf"].astype(np.float32)
        return m


def smooth_rotations(R, sigma):
    """Gaussian smoothing of rotation tracks [T,B,3,3]."""
    if sigma <= 0 or len(R) < 5:
        return R
    from scipy.ndimage import gaussian_filter1d
    q = mat2quat(R)
    d = np.sign(np.sum(q[1:] * q[:-1], -1))
    d[d == 0] = 1
    q[1:] *= np.cumprod(d, 0)[..., None]
    return quat2mat(gaussian_filter1d(q, sigma, axis=0, mode="nearest"))


def solve_take(X, fps, smooth=0.8):
    body = measure_body(X)
    s = Solver(body)
    for _ in range(3):
        s.solve(X[0])
    out = [s.solve(x) for x in X]
    root = np.array([o[0] for o in out])
    R = smooth_rotations(np.array([o[1] for o in out]), smooth)
    return Motion(fps, root, R, body, X)
