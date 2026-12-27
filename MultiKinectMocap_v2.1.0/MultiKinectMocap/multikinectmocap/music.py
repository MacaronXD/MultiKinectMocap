"""Music played while recording, and again while checking the result.

Windows plays the file through MCI (winmm, part of Windows: WAV and MP3, no extra install).  Elsewhere the player
only keeps the time, which is all the tests need."""
import json
import os
import threading
import time
import wave
from pathlib import Path

EXTS = (".wav", ".mp3", ".m4a", ".wma")


def duration_of(path):
    """Length in seconds, or None when it cannot be read without playing it."""
    p = Path(path)
    if p.suffix.lower() == ".wav":
        try:
            with wave.open(str(p), "rb") as w:
                return w.getnframes() / float(w.getframerate())
        except (wave.Error, OSError, EOFError):
            return None
    return None


class Player:
    _n = 0
    _lock = threading.Lock()

    def __init__(self, path, volume=1.0):
        self.path = str(path)
        with Player._lock:
            Player._n += 1
            self.alias = f"mkm_music{Player._n}"
        self.t_start, self.from_s, self.playing = 0., 0., False
        self.win = os.name == "nt"
        self.length = duration_of(path)
        self.ok = True
        if self.win:
            self.ok = self._mci(f'open "{self.path}" type mpegvideo alias {self.alias}') == 0
            if self.ok:
                self._mci(f"set {self.alias} time format milliseconds")
                n = self._status("length")
                if n:
                    self.length = n / 1000.
                self.set_volume(volume)

    def _mci(self, cmd, want=False):
        import ctypes
        buf = ctypes.create_unicode_buffer(256)
        r = ctypes.windll.winmm.mciSendStringW(cmd, buf, 255, 0)
        return buf.value if want else r

    def _status(self, what):
        try:
            return int(self._mci(f"status {self.alias} {what}", True) or 0)
        except (ValueError, OSError):
            return 0

    def set_volume(self, v):
        if self.win and self.ok:
            self._mci(f"setaudio {self.alias} volume to {int(max(0., min(1., v)) * 1000)}")

    def play(self, from_s=0.):
        """Starts at from_s seconds; returns the perf_counter moment the music is at from_s."""
        from_s = max(0., float(from_s))
        if self.win and self.ok:
            self._mci(f"play {self.alias} from {int(from_s * 1000)}")
        self.t_start, self.from_s, self.playing = time.perf_counter(), from_s, True
        return self.t_start

    def position(self):
        if not self.playing:
            return self.from_s
        if self.win and self.ok:
            p = self._status("position")
            if p:
                return p / 1000.
        return self.from_s + time.perf_counter() - self.t_start

    def finished(self):
        return self.playing and self.length is not None and self.position() >= self.length - .05

    def stop(self):
        if self.playing:
            self.from_s = self.position()
        if self.win and self.ok:
            self._mci(f"stop {self.alias}")
        self.playing = False

    def close(self):
        self.stop()
        if self.win and self.ok:
            self._mci(f"close {self.alias}")
            self.ok = False


def save_info(take_dir, src, t0, length):
    """music.json next to a recording: which file, and the moment (recording clock) it started playing."""
    Path(take_dir, "music.json").write_text(json.dumps(
        {"src": str(src), "file": "", "t0": float(t0), "length": length}, ensure_ascii=False), encoding="utf-8")


def keep_copy(take_dir):
    """Copies the music into the recording's folder (after recording, so the copy cannot cause a hiccup)."""
    f = Path(take_dir, "music.json")
    try:
        d = json.loads(f.read_text(encoding="utf-8"))
        src = Path(d["src"])
        if src.exists() and not d.get("file"):
            dst = Path(take_dir, "music" + src.suffix.lower())
            import shutil
            shutil.copy2(src, dst)
            d["file"] = dst.name
            f.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
    except (OSError, ValueError, KeyError):
        pass


def load_info(take_dir):
    """(music file path, start moment) of a recording made with music, or None."""
    f = Path(take_dir, "music.json")
    if not f.exists():
        return None
    try:
        d = json.loads(f.read_text(encoding="utf-8"))
        p = Path(take_dir, d["file"]) if d.get("file") else Path(d["src"])
        return (p if p.exists() else None), float(d["t0"])
    except (OSError, ValueError, KeyError):
        return None


def align_frames(m, take_span0, music_t0, offset_s=0.):
    """Frame number (at m.fps) of m's first frame when the music's start is frame 0."""
    return int(round((take_span0 + m.t0 - music_t0 + offset_s) * m.fps))
