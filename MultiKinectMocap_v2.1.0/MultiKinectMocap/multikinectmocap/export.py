"""Writers: BVH (Blender and others), VMD (MikuMikuDance), FBX through a local Blender."""
import os
import shutil
import struct
import subprocess
from pathlib import Path

import numpy as np

from .i18n import T
from .skeleton import (B, BONES, NF, PARENT, finger_rest, finger_tips, hip_height, mat2quat, quat2mat, relaxed_fingers,
                       shortest)

# finger joint names in BVH / FBX (Mixamo style, which Unity and Unreal map by themselves)
BVH_FING = ("Thumb", "Index", "Middle", "Ring", "Pinky")

FPS_MMD = 30


# ------------------------------------------------------------------- BVH
def _euler_zxy(R):
    """Z X Y intrinsic angles in degrees (the usual BVH order)."""
    x = np.arcsin(np.clip(R[..., 2, 1], -1, 1))
    z = np.arctan2(-R[..., 0, 1], R[..., 1, 1])
    y = np.arctan2(-R[..., 2, 0], R[..., 2, 2])
    e = np.stack([z, x, y], -1)
    return np.degrees(np.unwrap(e, axis=0))


def write_bvh(m, path, tpose_frame=True, fingers=True):
    """Centimetres, Y up, facing +Z. Frame 0 is a T-pose, which retargeting tools expect."""
    off = m.off * 100
    b = m.body
    hand = b.get("hand", .18)
    end = {"Head": (0, 16, 0), "LeftFoot": (0, -b["ankle"] * 100 + 2, 15), "RightFoot": (0, -b["ankle"] * 100 + 2, 15)}
    if not fingers:
        end.update({"LeftHand": (hand * 100, 0, 0), "RightHand": (-hand * 100, 0, 0)})
    names = list(BONES)
    nb = len(BONES)
    parent = list(PARENT)
    offs = list(off)
    tips = {}
    if fingers:                                   # 15 joints per hand under LeftHand / RightHand
        for side, L in ((0, "Left"), (1, "Right")):
            sg = 1 if side == 0 else -1
            D, Hd = finger_rest(sg, hand)
            tp = finger_tips(sg, hand)
            for i in range(NF):
                f, j = divmod(i, 3)
                names.append(f"{L}Hand{BVH_FING[f]}{j + 1}")
                parent.append(B[L + "Hand"] if j == 0 else len(names) - 2)
                offs.append((Hd[i] if j == 0 else Hd[i] - Hd[i - 1]) * 100)
            for f in range(5):
                tips[nb + NF * side + 3 * f + 2] = (tp[f] - Hd[3 * f + 2]) * 100
    L, order = ["HIERARCHY"], []

    def rec(i, d):
        t = "\t" * d
        order.append(i)
        o = (0, 0, 0) if i == 0 else offs[i]
        L.append(f"{t}{'ROOT' if i == 0 else 'JOINT'} {names[i]}")
        L.append(t + "{")
        L.append(f"{t}\tOFFSET {o[0]:.5f} {o[1]:.5f} {o[2]:.5f}")
        L.append(f"{t}\tCHANNELS " + ("6 Xposition Yposition Zposition " if i == 0 else "3 ") + "Zrotation Xrotation Yrotation")
        for c in range(len(names)):
            if parent[c] == i:
                rec(c, d + 1)
        e = end.get(names[i]) if i < nb else tips.get(i)
        if e is not None:
            L.extend([f"{t}\tEnd Site", t + "\t{", f"{t}\t\tOFFSET {e[0]:.5f} {e[1]:.5f} {e[2]:.5f}", t + "\t}"])
        L.append(t + "}")
    rec(0, 0)
    loc = m.local()
    if fingers:
        fl = quat2mat(m.fingers) if m.fingers is not None else \
            np.broadcast_to(np.stack([relaxed_fingers(1), relaxed_fingers(-1)]), (len(m), 2, NF, 3, 3))
        loc = np.concatenate([loc, fl.reshape(len(m), 2 * NF, 3, 3)], 1)
    e = _euler_zxy(loc)
    pos = m.root * 100
    rows = [np.concatenate([pos[f], e[f, order].ravel()]) for f in range(len(m))]
    if tpose_frame:
        rows.insert(0, np.concatenate([[pos[0][0], hip_height(b) * 100, pos[0][2]], np.zeros(3 * len(names))]))
    L += ["MOTION", f"Frames: {len(rows)}", f"Frame Time: {1 / m.fps:.8f}"]
    L += [" ".join(f"{v:.4f}" for v in r) for r in rows]
    Path(path).write_text("\n".join(L) + "\n", encoding="ascii")


# ------------------------------------------------------------------- MMD
# bone heads of a standard 158 cm model in MMD units, used when no PMX is given
STD = {"センター": (0, 8.0, 0), "下半身": (0, 12.2, .1), "上半身": (0, 12.2, .1), "上半身2": (0, 13.4, .2),
       "首": (0, 16.4, .2), "頭": (0, 17.1, 0), "左肩": (.4, 16.0, .2), "左腕": (1.3, 15.9, .2), "左ひじ": (3.2, 14.3, .2),
       "左手首": (5.0, 12.9, .1), "左足": (.9, 11.0, .1), "左ひざ": (.9, 6.2, -.1), "左足首": (.9, 1.3, .3),
       "左足ＩＫ": (.9, 1.3, .3), "左つま先ＩＫ": (.9, .3, -1.0),
       "左親指０": (5.17, 12.6, -.2), "左親指１": (5.33, 12.35, -.36), "左親指２": (5.57, 12.06, -.52),
       "左親指先": (5.81, 11.83, -.66), "左人指１": (5.86, 12.15, -.13), "左人指２": (6.14, 11.95, -.12),
       "左人指３": (6.35, 11.78, -.13), "左人指先": (6.52, 11.62, -.13), "左中指１": (5.88, 12.14, .06),
       "左中指２": (6.22, 11.94, .06), "左中指３": (6.47, 11.75, .05), "左中指先": (6.75, 11.57, .05),
       "左薬指１": (5.88, 12.12, .23), "左薬指２": (6.12, 11.92, .22), "左薬指３": (6.35, 11.77, .23),
       "左薬指先": (6.62, 11.62, .23), "左小指１": (5.74, 12.1, .4), "左小指２": (5.97, 11.95, .4),
       "左小指３": (6.12, 11.83, .39), "左小指先": (6.36, 11.69, .38)}
MMD_FING = ("親指", "人指", "中指", "薬指", "小指")


def _mmd_joint(f, k):
    """MMD bone name (left side) of finger f, segment k."""
    return MMD_FING[f] + "０１２３"[k if f == 0 else k + 1]


def _swing_twist(Lr, axis):
    """Lr = Tw @ S with Tw a turn about axis."""
    q = mat2quat(Lr)
    p = axis * (q[:3] @ axis)
    t = np.r_[p, q[3]]
    n = np.linalg.norm(t)
    Tw = quat2mat(t / n) if n > 1e-9 else np.eye(3)
    return Tw, Tw.T @ Lr


def read_pmx(path):
    """Bone names and head positions from a PMX 2.x model."""
    d = Path(path).read_bytes()
    if d[:4] != b"PMX ":
        raise ValueError(T("PMX形式のモデルではありません(PMDは未対応です。PMXEditorでPMXに変換してください)。"))
    p = 4
    ver, n = struct.unpack_from("<fB", d, p)
    p += 5
    g = d[p:p + n]
    p += n
    enc, uvx, vs, ts, ms, bs, mo, rb = g[:8]

    def txt():
        nonlocal p
        k, = struct.unpack_from("<i", d, p)
        s = d[p + 4:p + 4 + k].decode("utf-16-le" if enc == 0 else "utf-8", "replace")
        p += 4 + k
        return s

    def i32():
        nonlocal p
        v, = struct.unpack_from("<i", d, p)
        p += 4
        return v
    for _ in range(4):
        txt()
    for _ in range(i32()):                                # vertices
        p += 32 + 16 * uvx
        t = d[p]
        p += 1 + {0: bs, 1: 2 * bs + 4, 2: 4 * bs + 16, 3: 2 * bs + 4 + 36, 4: 4 * bs + 16}[t] + 4
    k = i32()
    p += k * vs                                           # faces
    for _ in range(i32()):
        txt()                                             # textures
    for _ in range(i32()):                                # materials
        txt(), txt()
        p += 16 + 12 + 4 + 12 + 1 + 16 + 4 + ts + ts + 1
        shared = d[p]
        p += 1 + (1 if shared else ts)
        txt()
        p += 4
    out = {}
    fmt = {1: "<b", 2: "<h", 4: "<i"}[bs]
    raw = []
    for _ in range(i32()):
        name = txt()
        txt()
        x, y, z = struct.unpack_from("<fff", d, p)
        par, = struct.unpack_from(fmt, d, p + 12)
        p += 12 + bs + 4
        fl, = struct.unpack_from("<H", d, p)
        p += 2
        p += bs if fl & 1 else 12
        if fl & 0x300:
            p += bs + 4
        if fl & 0x400:
            p += 12
        if fl & 0x800:
            p += 24
        if fl & 0x2000:
            p += 4
        if fl & 0x20:
            p += bs + 8
            for _ in range(i32()):
                p += bs
                lim = d[p]
                p += 1 + (24 if lim else 0)
        raw.append((name, (x, y, z), par))
        out.setdefault(name, (x, y, z))
    return out


def _to_mmd(R):
    """Right-handed facing +Z  ->  MMD (left-handed, model faces -Z): mirror the Z axis."""
    S = np.array([1., 1., -1.])
    return R * S[:, None] * S[None, :]


def _q(R):
    q = mat2quat(R)
    s = np.sign(np.sum(q[1:] * q[:-1], -1))
    s[s == 0] = 1
    q[1:] *= np.cumprod(s)[:, None]
    return q


def mmd_tracks(m, model=None, legs="ik", fingers=True):
    """Returns {bone: (pos [T,3] or None, quat [T,4])} in MMD conventions and the metre->unit scale."""
    h = dict(STD)
    has = None
    if model:
        bones = read_pmx(model)
        has = set(bones)
        alias = {"左足ＩＫ": ["左足ＩＫ", "左足IK"], "左つま先ＩＫ": ["左つま先ＩＫ", "左つま先IK"]}
        z2h = str.maketrans("０１２３", "0123")
        for k in h:
            for a in alias.get(k, [k]) + [k.translate(z2h)]:
                if a in bones:
                    h[k] = bones[a]
                    break
        for k in list(h):                           # finger bones the model does not have
            if any(f in k for f in MMD_FING) and k not in bones and k.translate(z2h) not in bones:
                h.pop(k)
        for n in list(has):                         # half-width digits (左人指1) count as the usual names
            has.add(n.translate(str.maketrans("0123", "０１２３")))
    P = {k: np.array(v, float) * [1, 1, -1] for k, v in h.items()}     # model rest pose in our axes
    G = {n: m.R[:, i] for n, i in B.items()}
    F = m.full_R() if fingers else None
    leg = np.linalg.norm(P["左足"] - P["左ひざ"]) + np.linalg.norm(P["左ひざ"] - P["左足首"])
    k = leg / (m.body["thigh"] + m.body["shin"])
    # The model's rest limbs are not exactly a T-pose (arms hang ~35 deg, elbows and knees are slightly bent):
    # turn each rest segment onto the T-pose segment first.
    def align(p0, p1, side, target):
        v = (P[p1] - P[p0]) * [side, 1, 1]
        return shortest(v / np.linalg.norm(v), np.array(target, float))
    out = {}

    def loc(par, r):
        return np.einsum("tji,tjk->tik", par, r)

    def put(n, R, pos=None):
        out[n] = (None if pos is None else pos * [1, 1, -1], _q(_to_mmd(R)))
    two = has is None or "上半身2" in has
    up = G["Spine"] if two else G["Chest"]
    put("下半身", G["Hips"])
    put("上半身", up)
    if two:
        put("上半身2", loc(G["Spine"], G["Chest"]))
    put("首", loc(G["Chest"], G["Neck"]))
    put("頭", loc(G["Neck"], G["Head"]))
    for s, L, J in ((1, "Left", "左"), (-1, "Right", "右")):
        sh = G[L + "Shoulder"]
        ua = G[L + "UpperArm"] @ align("左腕", "左ひじ", s, [s, 0, 0])
        la = G[L + "LowerArm"] @ align("左ひじ", "左手首", s, [s, 0, 0])
        ul = G[L + "UpperLeg"] @ align("左足", "左ひざ", s, [0, -1, 0])
        ll = G[L + "LowerLeg"] @ align("左ひざ", "左足首", s, [0, -1, 0])
        put(J + "肩", loc(G["Chest"], sh))
        put(J + "腕", loc(sh, ua))
        put(J + "ひじ", loc(ua, la))
        put(J + "足", loc(G["Hips"], ul))
        put(J + "ひざ", loc(ul, ll))
        put(J + "足首", loc(ll, G[L + "Foot"]))
        if fingers:
            side = 0 if s > 0 else 1
            hd = G[L + "Hand"] @ (align("左手首", "左中指１", s, [s, 0, 0]) if "左中指１" in P else np.eye(3))
            wl = loc(la, hd)
            tw = J + "手捩"
            if has is not None and tw in has:          # the forearm's own twist bone takes the turn about the forearm
                ax = (P["左手首"] - P["左ひじ"]) * [s, 1, 1]
                ax /= np.linalg.norm(ax)
                T_, S_ = zip(*[_swing_twist(x, ax) for x in wl])
                put(tw, np.array(T_))
                put(J + "手首", np.array(S_))
            else:
                put(J + "手首", wl)
            D, _ = finger_rest(s)
            Fg = F[:, len(BONES) + NF * side:len(BONES) + NF * (side + 1)]
            for f in range(5):
                par = hd
                for kk in range(3):
                    n0 = _mmd_joint(f, kk)
                    if (has is not None and "左" + n0 not in has) or (has is None and f == 0 and kk == 0):
                        continue                     # e.g. no 親指０: the next joint hangs on the hand
                                                     # (without a model: 親指１ carries it, which suits both kinds)
                    nxt = [_mmd_joint(f, j) for j in range(kk + 1, 3)] + [MMD_FING[f] + "先"]
                    nxt = next((x for x in nxt if "左" + x in P), None)
                    v = (P["左" + nxt] - P["左" + n0]) * [s, 1, 1] if nxt else D[3 * f + kk]
                    if np.linalg.norm(v) < 1e-6:
                        v = D[3 * f + kk]
                    gal = Fg[:, 3 * f + kk] @ shortest(v / np.linalg.norm(v), D[3 * f + kk])
                    put(J + n0, loc(par, gal))
                    par = gal
    # centre: put the model's hip midpoint where the performer's is
    hip0 = np.array([0, P["左足"][1], P["左足"][2]])
    floor_gap = P["左足首"][1] - m.body["ankle"] * k                  # shoes / heels of the model
    want = m.root * k + [0, floor_gap, 0]
    piv = P["下半身"]
    cen = want - piv - np.einsum("tij,j->ti", G["Hips"], hip0 - piv)
    out["センター"] = (cen * [1, 1, -1], np.tile([0, 0, 0, 1.], (len(m), 1)))
    if legs == "ik":
        pos = m.positions()
        wide = P["左足"][0] - m.body["hip_w"] / 2 * k                  # keep the model's own stance width
        for s, L, J in ((1, "Left", "左"), (-1, "Right", "右")):
            rest = P["左足ＩＫ"] * [s, 1, 1]
            p = pos[:, B[L + "Foot"]] * k + [0, floor_gap, 0] + G["Hips"][:, :, 0] * (s * wide)
            ik = J + "足ＩＫ"
            if has and ik not in has and J + "足IK" in has:
                ik = J + "足IK"
            put(ik, G[L + "Foot"], p - rest)
    if has is not None:
        z2h = str.maketrans("０１２３", "0123")
        out = {(n if n in bones else n.translate(z2h)): v for n, v in out.items() if n in has}
    return out, k


def _keys(v, tol=.02):
    """Frames to keep so that straight lines between them stay within tol of v (Ramer-Douglas-Peucker)."""
    n = len(v)
    keep = np.zeros(n, bool)
    keep[0] = keep[-1] = True
    st = [(0, n - 1)]
    while st:
        a, b = st.pop()
        if b - a < 2:
            continue
        x = np.arange(a + 1, b)
        line = v[a] + (v[b] - v[a]) * (x - a) / (b - a)
        e = np.abs(v[a + 1:b] - line)
        i = int(np.argmax(e))
        if e[i] > tol:
            k = a + 1 + i
            keep[k] = True
            st += [(a, k), (k, b)]
    return np.flatnonzero(keep)


def face_tracks(m, model=None):
    """{morph name: weights [T]} of the take's expressions for an MMD model (standard names without a model)."""
    from .face import CHANNELS, mmd_table, morph_weights
    if m.face is None:
        return {}
    names = None
    if model:
        try:
            from .models import load_pmx
            mm = load_pmx(model)
            names = set(mm.morphs) | set(mm.groups)
        except Exception:
            names = None
    table = mmd_table(names)
    out = {}
    for f in range(len(m)):
        for nm, w in morph_weights(table, dict(zip(CHANNELS, m.face[f]))).items():
            out.setdefault(nm, np.zeros(len(m), np.float32))[f] = w
    return out


def write_vmd(m, path, model=None, legs="ik", name="MultiKinectMocap", face=True, fingers=True, start=0):
    """start: frame number of the first frame (the music's start is frame 0)."""
    if abs(m.fps - FPS_MMD) > .01:
        raise ValueError(T("VMDは30fpsのモーションが必要です。"))
    tr, k = mmd_tracks(m, model, legs, fingers)

    def sj(s, n):
        return s.encode("cp932", "replace")[:n].ljust(n, b"\0")
    lin = bytes([20] * 8 + [107] * 8)
    interp = b"".join((lin[i:] + bytes(i))[:16] for i in range(4))
    out = [b"Vocaloid Motion Data 0002".ljust(30, b"\0"), sj(name, 20), struct.pack("<I", sum(len(q) for _, q in tr.values()))]
    for n, (p, q) in tr.items():
        nb = sj(n, 15)
        for f in range(len(q)):
            x = p[f] if p is not None else (0, 0, 0)
            out.append(nb + struct.pack("<I7f", f + start, *x, *q[f]) + interp)
    ft = face_tracks(m, model) if face else {}
    keys = [(n, f, float(v[f])) for n, v in ft.items() for f in _keys(v)]
    out.append(struct.pack("<I", len(keys)))                         # expressions (morphs)
    out += [sj(n, 15) + struct.pack("<If", f + start, w) for n, f, w in keys]
    out.append(struct.pack("<III", 0, 0, 0))                         # camera, light, self-shadow
    iks = ["左足ＩＫ", "左つま先ＩＫ", "右足ＩＫ", "右つま先ＩＫ"]
    on = 1 if legs == "ik" else 0
    out.append(struct.pack("<IIBI", 1, start, 1, len(iks)) + b"".join(sj(i, 20) + bytes([on]) for i in iks))
    Path(path).write_bytes(b"".join(out))
    return k


# ------------------------------------------------------------------- FBX
def find_blender():
    e = os.environ.get("BLENDER")
    if e and Path(e).exists():
        return e
    c = []
    for r in (os.environ.get("ProgramFiles", r"C:\Program Files"), os.environ.get("ProgramFiles(x86)", ""),
              r"C:\Program Files (x86)\Steam\steamapps\common"):
        if r and Path(r).exists():
            c += list(Path(r).glob("Blender Foundation/Blender*/blender.exe")) + list(Path(r).glob("Blender/blender.exe"))

    def ver(p):
        v = "".join(ch if ch.isdigit() or ch == "." else " " for ch in p.parent.name).split()
        return tuple(int(x) for x in v[0].split(".") if x) if v else (0,)
    c.sort(key=ver)
    return str(c[-1]) if c else shutil.which("blender")


def write_fbx(m, path, blender=None, fingers=True):
    """Writes a BVH and lets Blender turn it into an FBX with a simple skinned mannequin."""
    blender = blender or find_blender()
    if not blender:
        raise RuntimeError(T("FBXの書き出しにはBlenderが必要です。blender.org から無料版をインストールしてください。"))
    path = Path(path)
    tmp = path.with_suffix(".tmp.bvh")
    write_bvh(m, tmp, tpose_frame=False, fingers=fingers)            # the bind pose already is the T-pose
    try:
        flags = 0x08000000 if os.name == "nt" else 0
        r = subprocess.run([str(blender), "-b", "--factory-startup", "--python-exit-code", "1", "-P",
                            str(Path(__file__).with_name("bvh2fbx.py")), "--", str(tmp), str(path), f"{m.fps:g}"],
                           capture_output=True, text=True, encoding="utf-8", errors="replace", creationflags=flags, timeout=1800)
    finally:
        tmp.unlink(missing_ok=True)
    if r.returncode != 0 or not path.exists():
        raise RuntimeError(T("BlenderでのFBX変換に失敗しました。\n") + (r.stdout + r.stderr)[-800:])
