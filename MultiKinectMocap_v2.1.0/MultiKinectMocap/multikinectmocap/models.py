"""Character models for the 3D preview: MMD (PMX / PMD), VRM 0.x / 1.0, glTF / GLB, and FBX (through Blender).

Everything is brought into the app's frame: metres, Y up, the model faces +Z, its left is +X.
A model is a skinned triangle mesh plus a bone tree and the map from the app's skeleton to the model's bones."""
import base64
import hashlib
import json
import os
import re
import struct
import subprocess
from pathlib import Path

import cv2
import numpy as np

from .i18n import T

FORMATS = ("pmx", "pmd", "vrm", "glb", "gltf", "fbx")
MAX_TEX = 1024


class Model:
    """V [N,3] rest positions, N [N,3] normals, UV [N,2] (v down), J [N,4] bone ids, W [N,4] weights,
    F [M,3] triangles in draw order, mats: list of dict(start, count, tex, color, mode, cutoff, cull),
    tex: list of RGBA images, bones: names / parent / P (rest heads), hum: app bone -> model bone(s)."""

    def __init__(self):
        self.name, self.path, self.kind = "", "", ""
        self.mats, self.tex, self.names, self.extra = [], [], [], {}
        self.cons = []                                   # (bone, "aim" | "rotation" | "roll", source bone, weight)
        # swaying parts. springs: dict(bone, tail (rest point), stiff, drag, grav (vector), hit, cone, coll [ids])
        # colliders: dict(bone, c (rest centre), ax (half axis, 0 for a sphere), r)
        self.springs, self.colliders = [], []
        # expressions: morphs {name: (vertex ids, offsets [n,3])}, groups {name: [(morph, weight)]}
        self.morphs, self.groups = {}, {}
        # fingers: (side 0 left / 1 right, joint 0..14) -> bone, and (side, finger) -> tip bone
        self.fing, self.ftip = {}, {}

    def finish(self, hum, hand=None, toe=None):
        """Common clean-up: winding, facing +Z, metres, humanoid map check."""
        self.V, self.N = self.V.astype(np.float32), self.N.astype(np.float32)
        self.UV, self.W = self.UV.astype(np.float32), self.W.astype(np.float32)
        self.J, self.F = self.J.astype(np.int32), self.F.astype(np.int32)
        self.parent, self.P = np.asarray(self.parent, np.int32), np.asarray(self.P, np.float64)
        s = self.W.sum(1, keepdims=True)
        self.W = np.where(s > 1e-6, self.W / np.maximum(s, 1e-6), [[1, 0, 0, 0]]).astype(np.float32)
        self.J = np.clip(self.J, 0, max(len(self.P) - 1, 0))
        need = ("Hips", "LeftUpperArm", "RightUpperArm", "LeftUpperLeg", "RightUpperLeg", "LeftLowerLeg", "RightLowerLeg")
        miss = [n for n in need if n not in hum]
        if miss:
            raise ValueError(T("このモデルの骨格(腰・腕・脚のボーン)を見つけられませんでした。人型のモデルを選んでください。")
                             + "\n(" + ", ".join(miss) + ")")
        self.hum = hum
        self.hand, self.toe = hand or {}, toe or {}
        # turn about Y so the model faces +Z with its left side at +X
        lat = self.P[hum["LeftUpperArm"]] - self.P[hum["RightUpperArm"]]
        lat[1] = 0
        a = np.arctan2(lat[2], lat[0])                   # angle of the left direction from +X
        c, s_ = np.cos(a), np.sin(a)
        Ry = np.array([[c, 0, s_], [0, 1, 0], [-s_, 0, c]])
        self.V, self.N, self.P = self.V @ Ry.T.astype(np.float32), self.N @ Ry.T.astype(np.float32), self.P @ Ry.T
        # floor at y = 0
        lo = float(self.V[:, 1].min()) if len(self.V) else 0.0
        self.V[:, 1] -= lo
        self.P[:, 1] -= lo
        up = np.array([0, lo, 0])
        for sp in self.springs:
            sp["tail"] = Ry @ np.asarray(sp["tail"], float) - up
            sp["grav"] = Ry @ np.asarray(sp["grav"], float)
        for k, (ii, dd) in list(self.morphs.items()):
            self.morphs[k] = (np.asarray(ii, np.int64), (np.asarray(dd, float) @ Ry.T).astype(np.float32))
        for c in self.colliders:
            c["c"] = Ry @ np.asarray(c["c"], float) - up
            c["ax"] = Ry @ np.asarray(c["ax"], float)
        mapped = set(hum.values()) | set(self.extra) | {c[0] for c in self.cons} | set(self.fing.values())
        self.springs = [sp for sp in self.springs if sp["bone"] not in mapped and 0 <= self.parent[sp["bone"]]]
        # triangles facing out: the cross product agrees with the vertex normals
        if len(self.F):
            a_, b_, c_ = self.V[self.F[:, 0]], self.V[self.F[:, 1]], self.V[self.F[:, 2]]
            n = np.cross(b_ - a_, c_ - a_)
            if (n * (self.N[self.F[:, 0]] + self.N[self.F[:, 1]] + self.N[self.F[:, 2]])).sum() < 0:
                self.F = self.F[:, [0, 2, 1]].copy()
        self.pivot = (self.P[hum["LeftUpperLeg"]] + self.P[hum["RightUpperLeg"]]) / 2
        self.height = float(self.V[:, 1].max())
        return self


# ---------------------------------------------------------------------------------------------------------- textures

def _tga(d):
    idl, cmt, it = d[0], d[1], d[2]
    w, h, bpp, desc = struct.unpack_from("<HHBB", d, 12)
    if cmt or it not in (2, 3, 10, 11):
        return None
    ch = bpp // 8
    p = 18 + idl
    n = w * h
    if it in (2, 3):
        px = np.frombuffer(d, np.uint8, n * ch, p)
    else:                                                # run-length encoded
        out = bytearray(n * ch)
        o = 0
        while o < n * ch:
            c = d[p]
            p += 1
            k = (c & 0x7F) + 1
            if c & 0x80:
                out[o:o + k * ch] = d[p:p + ch] * k
                p += ch
            else:
                out[o:o + k * ch] = d[p:p + k * ch]
                p += k * ch
            o += k * ch
        px = np.frombuffer(bytes(out), np.uint8)
    px = px.reshape(h, w, ch)
    if ch == 1:
        img = np.dstack([px[..., 0]] * 3 + [np.full((h, w), 255, np.uint8)])
    elif ch == 3:
        img = np.dstack([px[..., 2], px[..., 1], px[..., 0], np.full((h, w), 255, np.uint8)])
    elif ch == 4:
        img = np.dstack([px[..., 2], px[..., 1], px[..., 0], px[..., 3]])
    else:
        return None
    if not desc & 0x20:                                  # stored bottom-up
        img = img[::-1]
    return np.ascontiguousarray(img)


def _565(c):
    c = c.astype(np.uint32)
    return np.stack([(c >> 11 & 31) * 255 // 31, (c >> 5 & 63) * 255 // 63, (c & 31) * 255 // 31], -1).astype(np.int32)


def _dxt_colors(blk, one_bit):
    c0, c1 = blk[:, 0:2].copy().view("<u2")[:, 0], blk[:, 2:4].copy().view("<u2")[:, 0]
    a, b = _565(c0), _565(c1)
    four = (c0 > c1) | ~one_bit
    pal = np.stack([a, b, np.where(four[:, None], (2 * a + b) // 3, (a + b) // 2),
                    np.where(four[:, None], (a + 2 * b) // 3, 0)], 1)        # [n,4,3]
    alpha = np.full((len(blk), 4), 255, np.int32)
    alpha[:, 3] = np.where(four, 255, 0)
    bits = blk[:, 4:8].copy().view("<u4")[:, 0]
    idx = (bits[:, None] >> (2 * np.arange(16, dtype=np.uint32))) & 3            # [n,16]
    rgb = np.take_along_axis(pal, idx[..., None].astype(np.int64).repeat(3, -1), 1)
    a_ = np.take_along_axis(alpha, idx.astype(np.int64), 1)
    return rgb, a_


def _dds(d):
    if d[:4] != b"DDS ":
        return None
    h, w = struct.unpack_from("<II", d, 12)
    flags, four = struct.unpack_from("<I4s", d, 80)
    bits, rm, gm, bm, am = struct.unpack_from("<IIIII", d, 88)
    p = 128
    if flags & 4:                                        # compressed
        bw, bh = max(1, (w + 3) // 4), max(1, (h + 3) // 4)
        n = bw * bh
        if four == b"DXT1":
            blk = np.frombuffer(d, np.uint8, n * 8, p).reshape(n, 8)
            rgb, a = _dxt_colors(blk, np.ones(n, bool))
        elif four in (b"DXT3", b"DXT5"):
            blk = np.frombuffer(d, np.uint8, n * 16, p).reshape(n, 16)
            rgb, _ = _dxt_colors(blk[:, 8:], np.zeros(n, bool))
            if four == b"DXT3":
                ab = blk[:, :8]
                a = np.stack([ab & 15, ab >> 4], -1).reshape(n, 16).astype(np.int32) * 17
            else:
                a0, a1 = blk[:, 0].astype(np.int32), blk[:, 1].astype(np.int32)
                k = np.arange(8)
                six = a0[:, None] > a1[:, None]
                pal = np.where(six, ((7 - k) * a0[:, None] + k * a1[:, None]) // 7,
                               np.where(k < 6, ((5 - k) * a0[:, None] + k * a1[:, None]) // 5, np.where(k == 6, 0, 255)))
                pal[:, 0], pal[:, 1] = a0, a1
                bb = blk[:, 2:8].astype(np.uint64)
                v = sum(bb[:, i] << np.uint64(8 * i) for i in range(6))
                idx = (v[:, None] >> (np.uint64(3) * np.arange(16, dtype=np.uint64))) & np.uint64(7)
                a = np.take_along_axis(pal, idx.astype(np.int64), 1)
        else:
            return None
        img = np.concatenate([rgb, a[..., None]], -1).reshape(bh, bw, 4, 4, 4).transpose(0, 2, 1, 3, 4)
        return np.ascontiguousarray(img.reshape(bh * 4, bw * 4, 4)[:h, :w].astype(np.uint8))
    if bits in (24, 32):
        ch = bits // 8
        px = np.frombuffer(d, np.uint8, w * h * ch, p).reshape(h, w, ch).astype(np.uint32)
        v = sum(px[..., i] << (8 * i) for i in range(ch))

        def m(mask):
            if not mask:
                return np.full((h, w), 255, np.uint8)
            sh = (mask & -mask).bit_length() - 1
            return ((v & mask) >> sh).astype(np.uint8)
        return np.dstack([m(rm), m(gm), m(bm), m(am)])
    return None


def load_image(data, name=""):
    """RGBA uint8 from file bytes (png / jpg / bmp / tga / dds / gif ...), or None."""
    img = None
    try:
        low = name.lower()
        if low.endswith(".dds") or data[:4] == b"DDS ":
            img = _dds(data)
        elif low.endswith(".tga"):
            img = _tga(data)
        if img is None:
            a = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
            if a is not None:
                if a.dtype != np.uint8:
                    a = (a / 257).astype(np.uint8)
                if a.ndim == 2:
                    a = cv2.cvtColor(a, cv2.COLOR_GRAY2RGBA)
                elif a.shape[2] == 3:
                    a = cv2.cvtColor(a, cv2.COLOR_BGR2RGBA)
                else:
                    a = cv2.cvtColor(a, cv2.COLOR_BGRA2RGBA)
                    if low.endswith(".bmp") and a[..., 3].max() == 0:     # 32-bit BMP with an unused alpha byte
                        a[..., 3] = 255
                img = a
        if img is None and not low.endswith(".tga"):
            img = _tga(data)
    except Exception:
        img = None
    if img is None:
        return None
    h, w = img.shape[:2]
    k = MAX_TEX / max(h, w)
    if k < 1:
        img = cv2.resize(img, (max(1, int(w * k)), max(1, int(h * k))), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(img)


def _find(base, rel):
    """A texture next to the model; MMD paths use backslashes and Windows ignores case."""
    rel = rel.replace("\\", "/").strip()
    p = base / rel
    if p.exists():
        return p
    cur = base
    for part in rel.split("/"):
        if not part or part == ".":
            continue
        if part == "..":
            cur = cur.parent
            continue
        hit = None
        if cur.is_dir():
            low = part.lower()
            for q in cur.iterdir():
                if q.name.lower() == low:
                    hit = q
                    break
        if hit is None:
            return None
        cur = hit
    return cur if cur.is_file() else None


# ------------------------------------------------------------------------------------------------------- MMD bones

MMD = {
    "Hips": ["下半身", "lower body"], "Spine": ["上半身", "upper body"], "Chest": ["上半身2", "upper body2"],
    "Neck": ["首", "neck"], "Head": ["頭", "head"],
}
for _s, _j, _e in (("Left", "左", "_L"), ("Right", "右", "_R")):
    MMD.update({
        _s + "Shoulder": [_j + "肩", "shoulder" + _e], _s + "UpperArm": [_j + "腕", "arm" + _e],
        _s + "LowerArm": [_j + "ひじ", "elbow" + _e], _s + "Hand": [_j + "手首", "wrist" + _e],
        _s + "UpperLeg": [_j + "足", "leg" + _e], _s + "LowerLeg": [_j + "ひざ", "knee" + _e],
        _s + "Foot": [_j + "足首", "ankle" + _e],
    })
# deform helpers some models skin to (D bones): they move with the matching main bone
MMD_EXTRA = {}
for _s, _j, _e in (("Left", "左", "_L"), ("Right", "右", "_R")):
    MMD_EXTRA.update({_j + "足D": _s + "UpperLeg", _j + "ひざD": _s + "LowerLeg", _j + "足首D": _s + "Foot",
                      "leg" + _e + "D": _s + "UpperLeg", "knee" + _e + "D": _s + "LowerLeg", "ankle" + _e + "D": _s + "Foot"})


def _mmd_map(names, en):
    idx = {}
    for i, n in enumerate(names):
        idx.setdefault(n, i)
    for i, n in enumerate(en):
        if n:
            idx.setdefault(n, i)
            idx.setdefault(n.lower(), i)
    hum = {}
    for k, cands in MMD.items():
        for c in cands:
            if c in idx or c.lower() in idx:
                hum[k] = idx.get(c, idx.get(c.lower()))
                break
    extra = {}
    for c, k in MMD_EXTRA.items():
        if c in idx and k in hum:
            extra[idx[c]] = k
    hand = {}
    for s, j in (("Left", "左"), ("Right", "右")):
        for c in (j + "中指１", j + "中指1", j + "人指１", j + "人指1"):
            if c in idx:
                hand[s] = idx[c]
                break
    toe = {}
    for s, j in (("Left", "左"), ("Right", "右")):
        for c in (j + "つま先", j + "足先EX"):
            if c in idx:
                toe[s] = idx[c]
                break
    return hum, extra, hand, toe


_MMD_FING = ("親指", "人指", "中指", "薬指", "小指")


def _mmd_fingers(names):
    """MMD finger bones: 親指０-２ (older models: 親指１-２), 人指１-３, 中指, 薬指, 小指, and the 先 tips."""
    idx = {}
    for i, n in enumerate(names):
        idx.setdefault(n, i)
    z2h = str.maketrans("０１２３４", "01234")
    for i, n in enumerate(names):
        idx.setdefault(n.translate(z2h), i)
    fing, tip = {}, {}
    for side, j in ((0, "左"), (1, "右")):
        for f, fn in enumerate(_MMD_FING):
            nums = (0, 1, 2) if f == 0 else (1, 2, 3)
            for k, n in enumerate(nums):
                b = idx.get(f"{j}{fn}{n}")
                if b is not None:
                    fing[(side, 3 * f + k)] = b
            t = idx.get(f"{j}{fn}先")
            if t is not None:
                tip[(side, f)] = t
    return fing, tip


_VRM_FING = ("Thumb", "Index", "Middle", "Ring", "Little")


def _vrm_fingers(vrm, v1):
    fing, tip = {}, {}
    for side, l in ((0, "left"), (1, "right")):
        for f, fn in enumerate(_VRM_FING):
            segs = (("Metacarpal", "Proximal", "Distal") if v1 else ("Proximal", "Intermediate", "Distal")) if f == 0 \
                else ("Proximal", "Intermediate", "Distal")
            for k, sg in enumerate(segs):
                if l + fn + sg in vrm:
                    fing[(side, 3 * f + k)] = vrm[l + fn + sg]
    return fing, tip


_GEN_FING = (("thumb",), ("index", "indexfinger", "pointer"), ("middle",), ("ring",), ("pinky", "little"))


def _generic_fingers(names):
    norm = [_norm(n) for n in names]
    pos = {}
    for i, n in enumerate(norm):
        pos.setdefault(n, i)
    fing, tip = {}, {}
    for side, full, sl in ((0, "left", "l"), (1, "right", "r")):
        for f, cands in enumerate(_GEN_FING):
            for k in range(4):
                n = str(k + 1)
                hit = None
                for fn in cands:
                    forms = [full + "hand" + fn + n, full + fn + n, fn + n + full, fn + "0" + n + sl, fn + n + sl,
                             sl + fn + n, fn + "0" + n + full, full + fn + "0" + n]
                    if k < 3:
                        forms.append(full + fn + ("metacarpal" if f == 0 and k == 0 else ("proximal", "intermediate", "distal")[k]))
                    for form in forms:
                        if form in pos:
                            hit = pos[form]
                            break
                    if hit is not None:
                        break
                if hit is None:
                    continue
                if k < 3:
                    fing[(side, 3 * f + k)] = hit
                else:
                    tip[(side, f)] = hit
    return fing, tip


def _euler(r):
    """MMD rigid-body rotation (left-handed, radians) as a right-handed matrix in the app's frame."""
    x, y, z = -r[0], -r[1], r[2]                      # mirroring Z flips the turns about X and Y
    cx, sx, cy, sy, cz, sz = np.cos(x), np.sin(x), np.cos(y), np.sin(y), np.cos(z), np.sin(z)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Ry @ Rx @ Rz


def _mmd_physics(m, rigids, joints, names):
    """MMD rigid bodies -> spring chains (bones moved by physics) and colliders (bodies that follow bones).

    rigids: dict(bone, group, mask, shape, size, pos, rot, damp, mode) in the app's frame (metres)."""
    nb = len(m.P)
    kids = [[] for _ in range(nb)]
    for k, p in enumerate(m.parent):
        if 0 <= p < nb:
            kids[p].append(k)

    def shape(r):
        sz, R = np.asarray(r["size"], float), r["rot"]
        if r["shape"] == 0:
            return np.zeros(3), sz[0]
        if r["shape"] == 2:
            return R @ [0, sz[1] / 2, 0], sz[0]
        h = np.sort(sz)
        a = int(np.argmax(sz))
        e = np.zeros(3)
        e[a] = max(h[2] - h[1], 0)
        return R @ e, h[1]
    dyn = {}
    for i, r in enumerate(rigids):
        if r["mode"] in (1, 2) and 0 <= r["bone"] < nb and r["bone"] not in dyn:
            dyn[r["bone"]] = i
    stat = []
    for i, r in enumerate(rigids):
        if r["mode"] == 0 and 0 <= r["bone"] < nb:
            ax, rad = shape(r)
            m.colliders.append(dict(bone=r["bone"], c=np.asarray(r["pos"], float), ax=ax, r=float(rad)))
            stat.append(i)
    lim = {}
    for j in joints:
        b = j["b"]
        if 0 <= b < len(rigids):
            lim[b] = (max(np.abs(j["rmin"]).max(), np.abs(j["rmax"]).max()), float(np.abs(j["srot"]).mean()))
    for k, i in dyn.items():
        r = rigids[i]
        tail = None
        for c in kids[k]:
            if c in dyn and np.linalg.norm(m.P[c] - m.P[k]) > 1e-3:
                tail = m.P[c]
                break
        if tail is None:
            for c in kids[k]:
                if np.linalg.norm(m.P[c] - m.P[k]) > 1e-3:
                    tail = m.P[c]
                    break
        if tail is None:
            d = np.asarray(r["pos"], float) - m.P[k]
            if np.linalg.norm(d) < 1e-3:
                continue
            tail = m.P[k] + 2 * d
        cone, spring = lim.get(i, (.5, 0.))
        if cone < .01:
            continue                                      # locked joint: the bone does not move
        _, rad = shape(r)
        coll = []
        for ci, si in enumerate(stat):
            c = rigids[si]
            if not (r["mask"] >> c["group"]) & 1:
                coll.append(ci)
        m.springs.append(dict(bone=k, tail=tail, stiff=float(np.clip(.8 + .05 * spring, .5, 3)),
                              drag=float(np.clip(.25 + .5 * r["damp"], .2, .85)), grav=np.array([0, -.25, 0]),
                              hit=float(min(rad, .05)), cone=float(min(cone, 1.2)), coll=coll))


def _mmd_texture(m, base, rel, cache):
    if not rel:
        return -1
    key = rel.lower()
    if key not in cache:
        cache[key] = -1
        p = _find(base, rel)
        if p is not None:
            img = load_image(p.read_bytes(), p.name)
            if img is not None:
                m.tex.append(img)
                cache[key] = len(m.tex) - 1
    return cache[key]


def load_pmx(path):
    path = Path(path)
    d = path.read_bytes()
    if d[:4] != b"PMX ":
        raise ValueError(T("PMXファイルではないか、壊れています。"))
    p = 4
    _, n = struct.unpack_from("<fB", d, p)
    p += 5
    g = d[p:p + n]
    p += n
    enc, uvx, vs, ts, ms, bs = g[:6]
    codec = "utf-16-le" if enc == 0 else "utf-8"

    def txt():
        nonlocal p
        k, = struct.unpack_from("<i", d, p)
        s = d[p + 4:p + 4 + k].decode(codec, "replace")
        p += 4 + k
        return s

    def i32():
        nonlocal p
        v, = struct.unpack_from("<i", d, p)
        p += 4
        return v
    bfmt = {1: "b", 2: "h", 4: "i"}[bs]
    tfmt = {1: "b", 2: "h", 4: "i"}[ts]
    vfmt = {1: "B", 2: "H", 4: "I"}[vs]
    name = txt()
    txt(), txt(), txt()
    nv = i32()
    V, N, UV = np.zeros((nv, 3)), np.zeros((nv, 3)), np.zeros((nv, 2))
    J, W = np.zeros((nv, 4), np.int32), np.zeros((nv, 4), np.float32)
    head = struct.Struct("<8f")
    b1, b2, b4 = struct.Struct("<" + bfmt), struct.Struct("<2" + bfmt + "f"), struct.Struct("<4" + bfmt + "4f")
    skip = 16 * uvx
    for i in range(nv):
        x, y, z, nx, ny, nz, u, v = head.unpack_from(d, p)
        V[i], N[i], UV[i] = (x, y, z), (nx, ny, nz), (u, v)
        p += 32 + skip
        t = d[p]
        p += 1
        if t == 0:
            J[i, 0], = b1.unpack_from(d, p)
            W[i, 0] = 1
            p += bs
        elif t in (1, 3):                                 # BDEF2 / SDEF (SDEF drawn as BDEF2)
            a, b, w = b2.unpack_from(d, p)
            J[i, :2], W[i, :2] = (a, b), (w, 1 - w)
            p += 2 * bs + 4 + (36 if t == 3 else 0)
        else:                                             # BDEF4 / QDEF
            r = b4.unpack_from(d, p)
            J[i], W[i] = r[:4], r[4:]
            p += 4 * bs + 16
        p += 4                                            # edge scale
    nf = i32()
    F = np.frombuffer(d, "<" + vfmt, nf, p).astype(np.int32).reshape(-1, 3)
    p += nf * vs
    texs = [txt() for _ in range(i32())]
    m = Model()
    cache, mats = {}, []
    start = 0
    for _ in range(i32()):
        txt(), txt()
        dif = struct.unpack_from("<4f", d, p)
        amb = struct.unpack_from("<3f", d, p + 32)
        p += 16 + 12 + 4 + 12
        fl = d[p]
        p += 1 + 16 + 4
        ti, = struct.unpack_from("<" + tfmt, d, p)
        p += 2 * ts + 1
        shared = d[p]
        p += 1 + (1 if shared else ts)
        txt()
        cnt = i32() // 3
        tex = _mmd_texture(m, path.parent, texs[ti], cache) if 0 <= ti < len(texs) else -1
        col = np.clip(np.array(amb) + .6 * np.array(dif[:3]), 0, 1)     # MMD: ambient + diffuse x light 0.6
        mats.append(dict(start=start, count=cnt, tex=tex, color=(*col, dif[3]), mode=2, cutoff=0.,
                         cull=not (fl & 1) and dif[3] >= .999))
        start += cnt
    names, en, par, P = [], [], [], []
    for _ in range(i32()):
        names.append(txt())
        en.append(txt())
        P.append(struct.unpack_from("<3f", d, p))
        pa, = struct.unpack_from("<" + bfmt, d, p + 12)
        par.append(pa)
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
    k = .08                                               # 1 MMD unit is about 8 cm; MMD is left-handed: flip Z
    fz = np.array([k, k, -k])
    m.V, m.N, m.UV, m.J, m.W, m.F = V * fz, N * np.array([1, 1, -1.]), UV, J, W, F
    m.names, m.parent, m.P = names, par, np.array(P) * fz
    try:                                                  # physics: optional, a model without it still shows
        mo_, rb = g[6], g[7]
        mfmt = {1: "b", 2: "h", 4: "i"}[mo_]
        rfmt = {1: "b", 2: "h", 4: "i"}[rb]
        mnames, grp = [], {}
        for _ in range(i32()):                            # morphs: vertex and group morphs drive the preview
            mn = txt()
            txt()
            p += 1
            t = d[p]
            p += 1
            size = {0: mo_ + 4, 1: vs + 12, 2: bs + 28, 3: vs + 16, 4: vs + 16, 5: vs + 16, 6: vs + 16, 7: vs + 16,
                    8: ms + 113, 9: mo_ + 4, 10: rb + 25}[t]
            cnt = i32()
            mnames.append(mn)
            if t == 1 and cnt:
                rec = np.frombuffer(d, np.dtype([("i", "<" + vfmt), ("d", "<3f")]), cnt, p)
                m.morphs.setdefault(mn, (rec["i"].astype(np.int64), rec["d"] * fz))
            elif t == 0 and cnt:
                rec = np.frombuffer(d, np.dtype([("i", "<" + mfmt), ("w", "<f4")]), cnt, p)
                grp[mn] = [(int(i), float(w)) for i, w in zip(rec["i"], rec["w"])]
            p += cnt * size
        for mn, items in grp.items():
            m.groups.setdefault(mn, [(mnames[i], w) for i, w in items if 0 <= i < len(mnames)])
        for _ in range(i32()):                            # display frames
            txt(), txt()
            p += 1
            for _ in range(i32()):
                p += 1 + (bs if d[p] == 0 else mo_)
        rigids = []
        for _ in range(i32()):
            txt(), txt()
            bone, = struct.unpack_from("<" + bfmt, d, p)
            p += bs
            grp, mask, shp = struct.unpack_from("<BHB", d, p)
            p += 4
            v = struct.unpack_from("<9f5fB", d, p)
            p += 57
            rigids.append(dict(bone=bone, group=grp, mask=mask, shape=shp, size=np.array(v[0:3]) * k,
                               pos=np.array(v[3:6]) * fz, rot=_euler(v[6:9]), damp=v[11], mode=v[14]))
        joints = []
        for _ in range(i32()):
            txt(), txt()
            p += 1
            a, b = struct.unpack_from("<2" + rfmt, d, p)
            p += 2 * rb
            v = struct.unpack_from("<24f", d, p)
            p += 96
            joints.append(dict(a=a, b=b, rmin=np.array(v[12:15]), rmax=np.array(v[15:18]), srot=np.array(v[21:24])))
        _mmd_physics(m, rigids, joints, names)
    except Exception:
        m.springs, m.colliders = [], []
    m.mats, m.name, m.path, m.kind = mats, name or path.stem, str(path), "pmx"
    hum, m.extra, hand, toe = _mmd_map(names, en)
    m.fing, m.ftip = _mmd_fingers(names)
    return m.finish(hum, hand, toe)


def load_pmd(path):
    path = Path(path)
    d = path.read_bytes()
    if d[:3] != b"Pmd":
        raise ValueError(T("PMDファイルではないか、壊れています。"))

    def sj(b):
        return b.split(b"\0")[0].decode("cp932", "replace")
    name = sj(d[7:27])
    p = 283
    nv, = struct.unpack_from("<I", d, p)
    p += 4
    rec = np.frombuffer(d, np.dtype([("v", "<3f"), ("n", "<3f"), ("uv", "<2f"), ("b", "<2u2"), ("w", "u1"), ("e", "u1")]),
                        nv, p)
    p += nv * 38
    ni, = struct.unpack_from("<I", d, p)
    p += 4
    F = np.frombuffer(d, "<u2", ni, p).astype(np.int32).reshape(-1, 3)
    p += ni * 2
    m = Model()
    nm, = struct.unpack_from("<I", d, p)
    p += 4
    cache, mats, start = {}, [], 0
    for _ in range(nm):
        dif = struct.unpack_from("<4f", d, p)
        amb = struct.unpack_from("<3f", d, p + 32)
        cnt, = struct.unpack_from("<I", d, p + 46)
        tname = sj(d[p + 50:p + 70])
        p += 70
        tex = -1
        for part in tname.split("*"):
            if part and not part.lower().endswith((".sph", ".spa")):
                tex = _mmd_texture(m, path.parent, part, cache)
        col = np.clip(np.array(amb) + .6 * np.array(dif[:3]), 0, 1)
        mats.append(dict(start=start, count=cnt // 3, tex=tex, color=(*col, dif[3]), mode=2, cutoff=0.,
                         cull=dif[3] >= .999))
        start += cnt // 3
    nb, = struct.unpack_from("<H", d, p)
    p += 2
    names, par, P = [], [], []
    for _ in range(nb):
        names.append(sj(d[p:p + 20]))
        pa, = struct.unpack_from("<H", d, p + 20)
        par.append(-1 if pa == 0xFFFF else pa)
        P.append(struct.unpack_from("<3f", d, p + 27))
        p += 39
    k = .08
    fz = np.array([k, k, -k])
    m.P, m.parent = np.array(P) * fz, par
    try:                                                  # physics sits after IK, morphs, display lists, English names, toons
        n, = struct.unpack_from("<H", d, p)
        p += 2
        for _ in range(n):
            p += 4
            c = d[p]
            p += 1 + 2 + 4 + 2 * c
        ns, = struct.unpack_from("<H", d, p)
        p += 2
        base = None
        for _ in range(ns):                               # skins: "base" lists the vertices, the others offset them
            sn = sj(d[p:p + 20])
            c, = struct.unpack_from("<I", d, p + 20)
            kind_ = d[p + 24]
            sk = np.frombuffer(d, np.dtype([("i", "<u4"), ("d", "<3f")]), c, p + 25)
            if kind_ == 0:
                base = sk["i"].astype(np.int64)
            elif base is not None and c:
                ii = sk["i"].astype(np.int64)
                ok = ii < len(base)
                m.morphs.setdefault(sn, (base[ii[ok]], sk["d"][ok] * fz))
            p += 25 + 16 * c
        p += 1 + 2 * d[p]
        nd = d[p]
        p += 1 + 50 * nd
        nbd, = struct.unpack_from("<I", d, p)
        p += 4 + 3 * nbd
        if d[p] == 1:
            p += 1 + 20 + 256 + 20 * nb + 20 * max(ns - 1, 0) + 50 * nd
        else:
            p += 1
        p += 1000
        nr, = struct.unpack_from("<I", d, p)
        p += 4
        rigids = []
        for _ in range(nr):
            bone, grp, mask, shp = struct.unpack_from("<HBHB", d, p + 20)
            v = struct.unpack_from("<9f5fB", d, p + 26)
            p += 83
            bone = 0 if bone == 0xFFFF else bone
            pos = (np.array(v[3:6]) + (np.array(P[bone]) if bone < nb else 0)) * fz
            rigids.append(dict(bone=bone if bone < nb else -1, group=grp, mask=mask, shape=shp,
                               size=np.array(v[0:3]) * k, pos=pos, rot=_euler(v[6:9]), damp=v[11], mode=v[14]))
        nj, = struct.unpack_from("<I", d, p)
        p += 4
        joints = []
        for _ in range(nj):
            a, b = struct.unpack_from("<II", d, p + 20)
            v = struct.unpack_from("<24f", d, p + 28)
            p += 124
            joints.append(dict(a=a, b=b, rmin=np.array(v[12:15]), rmax=np.array(v[15:18]), srot=np.array(v[21:24])))
        _mmd_physics(m, rigids, joints, names)
    except Exception:
        m.springs, m.colliders = [], []
    w = rec["w"].astype(np.float32) / 100
    m.V, m.N, m.UV = rec["v"] * fz, rec["n"] * np.array([1, 1, -1.]), rec["uv"]
    m.J = np.concatenate([rec["b"].astype(np.int32), np.zeros((nv, 2), np.int32)], 1)
    m.W = np.stack([w, 1 - w, np.zeros(nv, np.float32), np.zeros(nv, np.float32)], 1)
    m.F, m.names = F, names
    m.mats, m.name, m.path, m.kind = mats, name or path.stem, str(path), "pmd"
    hum, m.extra, hand, toe = _mmd_map(names, [""] * nb)
    m.fing, m.ftip = _mmd_fingers(names)
    return m.finish(hum, hand, toe)


# ------------------------------------------------------------------------------------------------------- glTF / VRM

VRM = {"Hips": "hips", "Spine": "spine", "Chest": "chest", "Neck": "neck", "Head": "head"}
for _s, _l in (("Left", "left"), ("Right", "right")):
    VRM.update({_s + "Shoulder": _l + "Shoulder", _s + "UpperArm": _l + "UpperArm", _s + "LowerArm": _l + "LowerArm",
                _s + "Hand": _l + "Hand", _s + "UpperLeg": _l + "UpperLeg", _s + "LowerLeg": _l + "LowerLeg",
                _s + "Foot": _l + "Foot"})

# bone names seen in Mixamo, VRoid, Blender, Unity and Unreal rigs (lower case, letters and digits only)
GENERIC = {"Hips": ["hips", "hip", "pelvis"], "Spine": ["spine", "spine01", "spine1"],
           "Chest": ["chest", "spine2", "spine02", "upperchest", "spine1"], "Neck": ["neck", "neck01"], "Head": ["head"]}
_LIMB = {"Shoulder": ["shoulder", "clavicle"], "UpperArm": ["upperarm", "arm"], "LowerArm": ["lowerarm", "forearm", "elbow"],
         "Hand": ["hand", "wrist"], "UpperLeg": ["upperleg", "upleg", "thigh"], "LowerLeg": ["lowerleg", "leg", "calf", "shin", "knee"],
         "Foot": ["foot", "ankle"]}


def _norm(n):
    n = n.lower()
    n = re.sub(r"^.*:", "", n)                            # mixamorig:Hips
    n = re.sub(r"[^a-z0-9]", "", n)
    for pre in ("mixamorig", "jbipc", "bip001", "bip01", "def", "armature"):
        if n.startswith(pre) and len(n) > len(pre):
            n = n[len(pre):]
    n = re.sub(r"^jbipl", "left", n)
    n = re.sub(r"^jbipr", "right", n)
    return n


def _generic_map(names):
    norm = [_norm(n) for n in names]
    pos = {}
    for i, n in enumerate(norm):
        pos.setdefault(n, i)
    hum = {}
    used = set()
    for k, cands in GENERIC.items():
        for c in cands:
            if c in pos and pos[c] not in used:
                hum[k] = pos[c]
                used.add(pos[c])
                break
    for side, sl in (("Left", "l"), ("Right", "r")):
        full = side.lower()
        for k, cands in _LIMB.items():
            for c in cands:
                hit = None
                for form in (full + c, c + full, sl + c, c + sl):
                    if form in pos:
                        hit = pos[form]
                        break
                if hit is not None and hit not in used:
                    hum[side + k] = hit
                    used.add(hit)
                    break
    hand, toe = {}, {}
    for side, sl in (("Left", "l"), ("Right", "r")):
        full = side.lower()
        for c in ("middle1", "middleproximal", "handmiddle1", "middle01", "index1", "indexproximal"):
            for form in (full + c, c + full, sl + c, c + sl):
                if form in pos:
                    hand.setdefault(side, pos[form])
        for c in ("toes", "toebase", "toe", "ball"):
            for form in (full + c, c + full, sl + c, c + sl):
                if form in pos:
                    toe.setdefault(side, pos[form])
    return hum, hand, toe


_CT = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
_NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def _qmat(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def load_gltf(path, kind=None):
    path = Path(path)
    d = path.read_bytes()
    bins = []
    if d[:4] == b"glTF":
        ln, = struct.unpack_from("<I", d, 12)
        js = json.loads(d[20:20 + ln].decode("utf-8"))
        p = 20 + ln
        while p + 8 <= len(d):
            cl, ct = struct.unpack_from("<I4s", d, p)
            if ct == b"BIN\0":
                bins.append(d[p + 8:p + 8 + cl])
            p += 8 + cl
    else:
        js = json.loads(d.decode("utf-8"))
    buffers = []
    for i, b in enumerate(js.get("buffers", [])):
        uri = b.get("uri")
        if uri is None:
            buffers.append(bins[0] if bins else b"")
        elif uri.startswith("data:"):
            buffers.append(base64.b64decode(uri.split(",", 1)[1]))
        else:
            buffers.append((path.parent / uri).read_bytes())

    def view(i):
        v = js["bufferViews"][i]
        b = buffers[v["buffer"]]
        o = v.get("byteOffset", 0)
        return b[o:o + v["byteLength"]], v.get("byteStride")

    def acc(i):
        a = js["accessors"][i]
        nc, dt = _NC[a["type"]], np.dtype(_CT[a["componentType"]])
        n = a["count"]
        if "bufferView" in a:
            raw, stride = view(a["bufferView"])
            o = a.get("byteOffset", 0)
            es = dt.itemsize * nc
            if stride and stride != es:
                out = np.ndarray((n, nc), dt, raw, o, (stride, dt.itemsize)).copy()
            else:
                out = np.frombuffer(raw, dt, n * nc, o).reshape(n, nc).copy()
        else:
            out = np.zeros((n, nc), dt)
        if "sparse" in a:
            s = a["sparse"]
            ii = np.frombuffer(view(s["indices"]["bufferView"])[0], np.dtype(_CT[s["indices"]["componentType"]]),
                               s["count"], s["indices"].get("byteOffset", 0)).astype(np.int64)
            vv = np.frombuffer(view(s["values"]["bufferView"])[0], dt, s["count"] * nc,
                               s["values"].get("byteOffset", 0)).reshape(-1, nc)
            out[ii] = vv
        if a.get("normalized") and dt.kind in "iu":
            out = out.astype(np.float32) / np.iinfo(dt).max
        return out

    nodes = js.get("nodes", [])
    nn = len(nodes)
    parent = np.full(nn, -1, np.int32)
    for i, nd in enumerate(nodes):
        for c in nd.get("children", []):
            parent[c] = i
    local = []
    for nd in nodes:
        if "matrix" in nd:
            M = np.array(nd["matrix"], float).reshape(4, 4).T
        else:
            M = np.eye(4)
            M[:3, :3] = _qmat(nd.get("rotation", [0, 0, 0, 1])) * np.array(nd.get("scale", [1, 1, 1]))
            M[:3, 3] = nd.get("translation", [0, 0, 0])
        local.append(M)
    glob = [None] * nn

    def gm(i):
        if glob[i] is None:
            glob[i] = local[i] if parent[i] < 0 else gm(parent[i]) @ local[i]
        return glob[i]
    G = np.array([gm(i) for i in range(nn)]) if nn else np.zeros((0, 4, 4))

    # textures
    m = Model()
    imgs = {}

    def image(ti):
        if ti is None:
            return -1
        try:
            src = js["textures"][ti].get("source")
            if src is None:
                ex = js["textures"][ti].get("extensions", {})
                for e in ex.values():
                    if "source" in e:
                        src = e["source"]
            if src is None:
                return -1
            if src not in imgs:
                im = js["images"][src]
                if "bufferView" in im:
                    data = view(im["bufferView"])[0]
                elif im.get("uri", "").startswith("data:"):
                    data = base64.b64decode(im["uri"].split(",", 1)[1])
                else:
                    data = (path.parent / im["uri"]).read_bytes()
                a = load_image(bytes(data), im.get("uri", im.get("mimeType", "")))
                imgs[src] = -1
                if a is not None:
                    m.tex.append(a)
                    imgs[src] = len(m.tex) - 1
            return imgs[src]
        except Exception:
            return -1

    def material(mi):
        if mi is None:
            return dict(tex=-1, color=(.8, .8, .8, 1), mode=0, cutoff=.5, cull=True)
        ma = js["materials"][mi]
        pbr = ma.get("pbrMetallicRoughness", {})
        col = pbr.get("baseColorFactor", [1, 1, 1, 1])
        tex = image(pbr.get("baseColorTexture", {}).get("index"))
        mode = {"OPAQUE": 0, "MASK": 1, "BLEND": 2}.get(ma.get("alphaMode", "OPAQUE"), 0)
        return dict(tex=tex, color=tuple(col), mode=mode, cutoff=float(ma.get("alphaCutoff", .5)),
                    cull=not ma.get("doubleSided", False))

    skins = js.get("skins", [])
    parts = []
    joint_set = {j for sk in skins for j in sk.get("joints", [])}

    def bone_above(i):
        """Nearest skeleton joint at or above node i (a rigid prop on the head, a hand ...), else -1."""
        while i >= 0:
            if i in joint_set:
                return i
            i = parent[i]
        return -1
    for ni_, nd in enumerate(nodes):
        if "mesh" not in nd:
            continue
        mesh = js["meshes"][nd["mesh"]]
        sk = skins[nd["skin"]] if "skin" in nd and nd["skin"] < len(skins) else None
        if sk is not None:
            joints = np.array(sk["joints"])
            ibm = acc(sk["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1) if "inverseBindMatrices" in sk \
                else np.repeat(np.eye(4)[None], len(joints), 0)
            Sk = G[joints] @ ibm
        anc = bone_above(ni_)                            # the bone a rigid (unskinned) mesh hangs from
        if sk is None and anc < 0 and joint_set:
            continue                                      # a loose prop outside the skeleton: it would never move
        for pr in primitives(mesh):
            at = pr["attributes"]
            if "POSITION" not in at or pr.get("mode", 4) != 4:
                continue
            v = acc(at["POSITION"]).astype(np.float64)
            n = acc(at["NORMAL"]).astype(np.float64) if "NORMAL" in at else np.zeros_like(v)
            uv = acc(at["TEXCOORD_0"]).astype(np.float64) if "TEXCOORD_0" in at else np.zeros((len(v), 2))
            idx = acc(pr["indices"]).reshape(-1).astype(np.int64) if "indices" in pr else np.arange(len(v))
            if sk is not None and "JOINTS_0" in at and "WEIGHTS_0" in at:
                jl = acc(at["JOINTS_0"]).astype(np.int64)
                w = acc(at["WEIGHTS_0"]).astype(np.float64)
                jl = np.clip(jl, 0, len(joints) - 1)
                M = (Sk[jl] * w[..., None, None]).sum(1)                       # [n,4,4]
                vv = np.einsum("nij,nj->ni", M[:, :3, :3], v) + M[:, :3, 3]
                nv = np.einsum("nij,nj->ni", M[:, :3, :3], n)
                jj = joints[jl]
            else:
                M = G[ni_]
                vv = v @ M[:3, :3].T + M[:3, 3]
                nv = n @ M[:3, :3].T
                jj = np.zeros((len(v), 4), np.int64)
                jj[:, 0] = anc
                w = np.zeros((len(v), 4))
                w[:, 0] = 1
            nv /= np.maximum(np.linalg.norm(nv, axis=1, keepdims=True), 1e-9)
            tg = []                                       # blend shapes, moved into the rest pose like the vertices
            for t in pr.get("targets", []):
                if "POSITION" not in t:
                    tg.append(None)
                    continue
                dv = acc(t["POSITION"]).astype(np.float64)
                dv = np.einsum("nij,nj->ni", M[:, :3, :3], dv) if M.ndim == 3 else dv @ M[:3, :3].T
                nz = np.flatnonzero(np.abs(dv).sum(1) > 1e-7)
                tg.append((nz, dv[nz]))
            parts.append((vv, nv, uv, jj, w, idx.reshape(-1, 3), material(pr.get("material")), (nd["mesh"], ni_, tg)))
    if not parts:
        raise ValueError(T("モデルにメッシュが見つかりませんでした。"))
    # opaque and cut-out parts first, see-through parts last (glTF has no draw order of its own)
    parts.sort(key=lambda q: q[6]["mode"] == 2)
    targets = []                                          # (mesh, node, first vertex, blend shapes)
    V, N, UV, J, W, F = [], [], [], [], [], []
    base = start = 0
    for vv, nv, uv, jj, w, f, ma, (mi_, nd_, tg) in parts:
        targets.append((mi_, nd_, base, tg))
        V.append(vv), N.append(nv), UV.append(uv), J.append(jj), W.append(w), F.append(f + base)
        ma.update(start=start, count=len(f))
        m.mats.append(ma)
        base += len(vv)
        start += len(f)
    m.V, m.N, m.UV = np.concatenate(V), np.concatenate(N), np.concatenate(UV)
    m.J, m.W, m.F = np.concatenate(J), np.concatenate(W), np.concatenate(F)
    m.names = [nd.get("name", f"node{i}") for i, nd in enumerate(nodes)]
    m.parent, m.P = parent, G[:, :3, 3] if nn else np.zeros((0, 3))
    for i, nd in enumerate(nodes):                       # VRM 1.0 helper bones (twist / aim)
        c = nd.get("extensions", {}).get("VRMC_node_constraint", {}).get("constraint", {})
        for kind_, v in c.items():
            if kind_ in ("aim", "rotation", "roll") and 0 <= v.get("source", -1) < nn:
                m.cons.append((i, kind_, v["source"], float(v.get("weight", 1))))
    ext = js.get("extensions", {})
    hum, hand, toe = {}, {}, {}
    vrm = None
    if "VRMC_vrm" in ext:
        vrm = {k: v["node"] for k, v in ext["VRMC_vrm"].get("humanoid", {}).get("humanBones", {}).items()}
        m.kind = "vrm"
        m.name = ext["VRMC_vrm"].get("meta", {}).get("name", "")
    elif "VRM" in ext:
        vrm = {b["bone"]: b["node"] for b in ext["VRM"].get("humanoid", {}).get("humanBones", []) if b.get("node", -1) >= 0}
        m.kind = "vrm"
        m.name = ext["VRM"].get("meta", {}).get("title", "")
    try:
        _vrm_expressions(m, ext, targets)
    except Exception:
        m.morphs = {}
    try:
        _vrm_springs(m, ext, nodes, G, parent)
    except Exception:
        m.springs, m.colliders = [], []
    if vrm:
        for k, v in VRM.items():
            if v in vrm:
                hum[k] = vrm[v]
        if "Chest" not in hum and "upperChest" in vrm:
            hum["Chest"] = vrm["upperChest"]
        for s, l in (("Left", "left"), ("Right", "right")):
            for c in ("MiddleProximal", "IndexProximal"):
                if l + c in vrm:
                    hand.setdefault(s, vrm[l + c])
            if l + "Toes" in vrm:
                toe[s] = vrm[l + "Toes"]
        m.fing, m.ftip = _vrm_fingers(vrm, "VRMC_vrm" in ext)
    else:
        hum, hand, toe = _generic_map(m.names)
        m.fing, m.ftip = _generic_fingers(m.names)
        m.kind = kind or "gltf"
    m.name = m.name or path.stem
    m.path = str(path)
    return m.finish(hum, hand, toe)


VRM0_PRESET = {"a": "aa", "i": "ih", "u": "ou", "e": "ee", "o": "oh", "blink": "blink", "blink_l": "blinkLeft",
               "blink_r": "blinkRight", "joy": "happy", "angry": "angry", "sorrow": "sad", "fun": "relaxed",
               "surprised": "surprised", "neutral": "neutral"}


def _vrm_expressions(m, ext, targets):
    """VRM expressions -> morphs named "vrm:<VRM 1.0 preset>" (and "vrm:<custom name>")."""
    def build(binds):
        acc = {}
        for key, ti, w in binds:
            for mi_, nd_, base, tg in targets:
                if key == ("mesh", mi_) or key == ("node", nd_):
                    if 0 <= ti < len(tg) and tg[ti] is not None:
                        nz, dv = tg[ti]
                        for i, d in zip(nz + base, dv * w):
                            acc[i] = acc.get(i, 0) + d
        if not acc:
            return None
        ii = np.fromiter(acc.keys(), np.int64, len(acc))
        return ii, np.array(list(acc.values()), float)
    exprs = {}
    if "VRMC_vrm" in ext:
        ex = ext["VRMC_vrm"].get("expressions", {})
        for group in ("preset", "custom"):
            for name, e in ex.get(group, {}).items():
                exprs[name] = [(("node", b.get("node", -1)), b.get("index", -1), float(b.get("weight", 1)))
                               for b in e.get("morphTargetBinds", [])]
    elif "VRM" in ext:
        for g in ext["VRM"].get("blendShapeMaster", {}).get("blendShapeGroups", []):
            pn = str(g.get("presetName", "unknown")).lower()
            name = VRM0_PRESET.get(pn) or VRM0_PRESET.get(str(g.get("name", "")).lower()) or g.get("name", pn)
            exprs.setdefault(name, [(("mesh", b.get("mesh", -1)), b.get("index", -1), float(b.get("weight", 100)) / 100)
                                    for b in g.get("binds", [])])
    for name, binds in exprs.items():
        r = build(binds)
        if r is not None:
            m.morphs["vrm:" + name] = r


def _vrm_springs(m, ext, nodes, G, parent):
    """VRM 0.x secondaryAnimation / VRM 1.0 VRMC_springBone -> springs and colliders (rest, glTF frame)."""
    nn = len(nodes)
    P = G[:, :3, 3]

    def tail_of(n):
        ch = nodes[n].get("children", [])
        if ch:
            return P[ch[0]]
        p = parent[n]
        d = P[n] - P[p] if p >= 0 else np.array([0, -1., 0])
        return P[n] + d / max(np.linalg.norm(d), 1e-6) * .07     # a leaf: 7 cm on, as UniVRM does
    if "VRMC_springBone" in ext:
        sb = ext["VRMC_springBone"]
        cl = []
        for c in sb.get("colliders", []):
            n, sh = c.get("node", -1), c.get("shape", {})
            if not 0 <= n < nn:
                cl.append(None)
                continue
            R, t = G[n][:3, :3], G[n][:3, 3]
            if "sphere" in sh:
                o = R @ sh["sphere"].get("offset", [0, 0, 0]) + t
                cl.append(dict(bone=n, c=o, ax=np.zeros(3), r=float(sh["sphere"].get("radius", 0))))
            elif "capsule" in sh:
                a = R @ sh["capsule"].get("offset", [0, 0, 0]) + t
                b = R @ sh["capsule"].get("tail", [0, 0, 0]) + t
                cl.append(dict(bone=n, c=(a + b) / 2, ax=(b - a) / 2, r=float(sh["capsule"].get("radius", 0))))
            else:
                cl.append(None)
        idx = {}
        for i, c in enumerate(cl):
            if c is not None:
                idx[i] = len(m.colliders)
                m.colliders.append(c)
        groups = [[idx[i] for i in g.get("colliders", []) if i in idx] for g in sb.get("colliderGroups", [])]
        for s in sb.get("springs", []):
            js = s.get("joints", [])
            coll = sorted({c for g in s.get("colliderGroups", []) if 0 <= g < len(groups) for c in groups[g]})
            for a, b in zip(js, js[1:]):
                if 0 <= a.get("node", -1) < nn and 0 <= b.get("node", -1) < nn:
                    m.springs.append(dict(bone=a["node"], tail=P[b["node"]], stiff=float(a.get("stiffness", 1)),
                                          drag=float(a.get("dragForce", .5)),
                                          grav=np.array(a.get("gravityDir", [0, -1, 0]), float) * float(a.get("gravityPower", 0)),
                                          hit=float(a.get("hitRadius", 0)), cone=0., coll=coll))
    elif "VRM" in ext:
        sa = ext["VRM"].get("secondaryAnimation", {})
        groups = []
        for g in sa.get("colliderGroups", []):
            n = g.get("node", -1)
            ids = []
            if 0 <= n < nn:
                R, t = G[n][:3, :3], G[n][:3, 3]
                for c in g.get("colliders", []):
                    o = c.get("offset", {})
                    v = np.array([o.get("x", 0), o.get("y", 0), -o.get("z", 0)])     # VRM 0.x keeps Unity's Z
                    ids.append(len(m.colliders))
                    m.colliders.append(dict(bone=n, c=R @ v + t, ax=np.zeros(3), r=float(c.get("radius", 0))))
            groups.append(ids)
        for g in sa.get("boneGroups", []):
            gd = g.get("gravityDir", {})
            grav = np.array([gd.get("x", 0), gd.get("y", -1), -gd.get("z", 0)]) * float(g.get("gravityPower", 0))
            coll = sorted({c for i in g.get("colliderGroups", []) if 0 <= i < len(groups) for c in groups[i]})
            seen = set()
            stack = [b for b in g.get("bones", []) if 0 <= b < nn]
            while stack:
                n = stack.pop()
                if n in seen:
                    continue
                seen.add(n)
                m.springs.append(dict(bone=n, tail=tail_of(n), stiff=float(g.get("stiffiness", g.get("stiffness", 1))),
                                      drag=float(g.get("dragForce", .4)), grav=grav, hit=float(g.get("hitRadius", .02)),
                                      cone=0., coll=coll))
                stack += nodes[n].get("children", [])


def primitives(mesh):
    return mesh.get("primitives", [])


# ---------------------------------------------------------------------------------------------------------- FBX

FBX2GLB = '''
import sys, bpy
a = sys.argv[sys.argv.index("--") + 1:]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=a[0], automatic_bone_orientation=False)
bpy.ops.export_scene.gltf(filepath=a[1], export_format="GLB", export_animations=False, export_morph=False,
                          export_yup=True, export_skins=True, export_apply=False)
'''


def fbx_to_glb(path, cache_dir):
    from .export import find_blender
    blender = find_blender()
    if not blender:
        raise RuntimeError(T("FBXモデルの読み込みにはBlenderが必要です。blender.org から無料版をインストールしてください。"))
    path = Path(path)
    st = path.stat()
    key = hashlib.sha1(f"{path.resolve()}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()[:16]
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    out = cache_dir / f"{key}.glb"
    if out.exists():
        return out
    script = cache_dir / "fbx2glb.py"
    script.write_text(FBX2GLB, encoding="utf-8")
    flags = 0x08000000 if os.name == "nt" else 0
    r = subprocess.run([str(blender), "-b", "--factory-startup", "--python-exit-code", "1", "-P", str(script), "--",
                        str(path), str(out)], capture_output=True, text=True, encoding="utf-8", errors="replace",
                       creationflags=flags, timeout=600)
    if r.returncode != 0 or not out.exists():
        raise RuntimeError(T("BlenderでのFBXの読み込みに失敗しました。\n") + (r.stdout + r.stderr)[-800:])
    return out


def load_model(path, cache_dir=None):
    """Any supported model file -> Model."""
    path = Path(path)
    ext = path.suffix.lower().lstrip(".")
    if ext == "pmx":
        return load_pmx(path)
    if ext == "pmd":
        return load_pmd(path)
    if ext in ("vrm", "glb", "gltf"):
        return load_gltf(path, ext)
    if ext == "fbx":
        glb = fbx_to_glb(path, cache_dir or path.parent)
        m = load_gltf(glb, "fbx")
        if m.name == glb.stem:
            m.name = path.stem
        m.path, m.kind = str(path), "fbx"
        return m
    raise ValueError(T("この形式のモデルには対応していません。PMX / PMD / VRM / glTF / GLB / FBX を選んでください。"))
