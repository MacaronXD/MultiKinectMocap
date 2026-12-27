"""Live output over the VMC protocol (OSC/UDP): Unity, Unreal Engine, Blender, VRM apps."""
import socket
import struct
import time

import numpy as np

from .skeleton import B, BONES, NF, PARENT, finger_rest, full_rotations, mat2quat

# Unity HumanBodyBones names of the finger joints (the thumb's first one is its metacarpal)
VMC_FING = [s + f + p for s in ("Left", "Right") for f in ("Thumb", "Index", "Middle", "Ring", "Little")
            for p in ("Proximal", "Intermediate", "Distal")]


def _s(x):
    b = x.encode() + b"\0"
    return b + b"\0" * (-len(b) % 4)


def _msg(addr, *a):
    tag, body = ",", b""
    for v in a:
        if isinstance(v, str):
            tag += "s"
            body += _s(v)
        elif isinstance(v, int):
            tag += "i"
            body += struct.pack(">i", v)
        else:
            tag += "f"
            body += struct.pack(">f", v)
    return _s(addr) + _s(tag) + body


class VMCSender:
    def __init__(self, host="127.0.0.1", port=39539):
        self.addr = (host, int(port))
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.t0 = time.time()

    def packet(self, root, R, off, fingers=None):
        """Unity axes: left-handed, avatar faces +Z, its left is -X -> mirror the X axis.
        fingers: local finger rotations [2,15,4] (None: a relaxed hand)."""
        S = np.array([-1., 1., 1.])
        nb = len(BONES)
        Rf = full_rotations(np.asarray(R)[:nb], fingers)
        L = Rf.copy()
        for i in range(1, nb):
            L[i] = Rf[PARENT[i]].T @ Rf[i]
        for side in (0, 1):
            for i in range(NF):
                p = B[("LeftHand", "RightHand")[side]] if i % 3 == 0 else nb + NF * side + i - 1
                L[nb + NF * side + i] = Rf[p].T @ Rf[nb + NF * side + i]
        q = mat2quat(L * S[:, None] * S[None, :])
        ms = [_msg("/VMC/Ext/OK", 1), _msg("/VMC/Ext/T", float(time.time() - self.t0)),
              _msg("/VMC/Ext/Root/Pos", "root", 0., 0., 0., 0., 0., 0., 1.)]
        for n, i in B.items():
            p = (root if i == 0 else off[i]) * S
            ms.append(_msg("/VMC/Ext/Bone/Pos", n, *map(float, p), *map(float, q[i])))
        for side in (0, 1):
            _, H = finger_rest(1 if side == 0 else -1)
            for i in range(NF):
                p = (H[i] if i % 3 == 0 else H[i] - H[i - 1]) * S
                ms.append(_msg("/VMC/Ext/Bone/Pos", VMC_FING[NF * side + i], *map(float, p), *map(float, q[nb + NF * side + i])))
        return b"#bundle\0" + struct.pack(">Q", 1) + b"".join(struct.pack(">i", len(m)) + m for m in ms)

    def send(self, root, R, off, fingers=None):
        try:
            self.sock.sendto(self.packet(root, R, off, fingers), self.addr)
        except OSError:
            pass                                                     # nobody listening / cable pulled: keep going

    def send_face(self, w):
        """Expression channel weights (face.CHANNELS) as VRM blend shapes."""
        from .face import VMC, eyes
        w = dict(w)
        w.update(eyes(w))
        ms = [_msg("/VMC/Ext/Blend/Val", VMC[c], float(np.clip(v, 0, 1))) for c, v in w.items() if c in VMC]
        ms.append(_msg("/VMC/Ext/Blend/Apply"))
        try:
            self.sock.sendto(b"#bundle\0" + struct.pack(">Q", 1) + b"".join(struct.pack(">i", len(m)) + m for m in ms),
                             self.addr)
        except OSError:
            pass

    def close(self):
        self.sock.close()
