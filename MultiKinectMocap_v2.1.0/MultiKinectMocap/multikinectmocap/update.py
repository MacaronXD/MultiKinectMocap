"""Update notices: a newer MultiKinectMocap (from the GitHub page it is published on) and a newer Python.

Nothing is downloaded or installed here; the app only says that something new exists and how to get it."""
import json
import re
import sys
import urllib.request

UA = {"User-Agent": "MultiKinectMocap", "Accept": "application/json"}
PY_CYCLES = "https://endoflife.date/api/python.json"


def _get(url, timeout=8):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def version_tuple(s):
    """'v2.1.0' / '2.1' / 'MultiKinectMocap 2.1.0 beta' -> (2, 1, 0)."""
    m = re.search(r"(\d+(?:\.\d+)*)", str(s))
    return tuple(int(x) for x in m.group(1).split(".")) if m else ()


def repo_of(text):
    """'user/repo', a github.com URL or empty -> 'user/repo' or None."""
    t = str(text or "").strip()
    m = re.search(r"github\.com[/:]([^/\s]+)/([^/\s#?]+)", t)
    if m:
        return f"{m.group(1)}/{m.group(2).removesuffix('.git')}"
    m = re.fullmatch(r"([\w.-]+)/([\w.-]+)", t)
    return f"{m.group(1)}/{m.group(2)}" if m else None


def check_app(repo, current):
    """(newer version text, page URL) when the repo's latest release is newer than current, else None."""
    r = repo_of(repo)
    if not r:
        return None
    d = _get(f"https://api.github.com/repos/{r}/releases/latest")
    tag = d.get("tag_name") or d.get("name") or ""
    if version_tuple(tag) > version_tuple(current):
        return tag.lstrip("vV"), d.get("html_url") or f"https://github.com/{r}/releases/latest"
    return None


def check_python(current=None, data=None):
    """Newest released Python 3 version (e.g. '3.15.0') when its feature release is newer than ours, else None."""
    import time
    cur = current or sys.version_info[:2]
    d = _get(PY_CYCLES) if data is None else data
    today = time.strftime("%Y-%m-%d")
    best = None
    for c in d:
        v = version_tuple(c.get("cycle", ""))
        released = str(c.get("releaseDate") or "9999") <= today
        if len(v) >= 2 and v[0] == 3 and v[:2] > tuple(cur) and c.get("latest") and released:
            if best is None or v > best[0]:
                best = (v, str(c["latest"]))
    return best[1] if best else None


def check(repo, current_app, current_py=None):
    """Both checks; never raises. Returns dict(app=(ver, url) | None, python=ver | None, error=str | None)."""
    out = {"app": None, "python": None, "error": None}
    for k, fn in (("app", lambda: check_app(repo, current_app)), ("python", lambda: check_python(current_py))):
        try:
            out[k] = fn()
        except Exception as e:                                  # offline, rate limited, moved: just no notice
            out["error"] = f"{type(e).__name__}: {e}"
    return out
