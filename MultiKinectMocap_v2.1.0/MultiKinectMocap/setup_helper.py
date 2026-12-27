"""Builds or updates the .venv of MultiKinectMocap on the newest Python that works (standard library only).

1. Finds every 64-bit CPython 3.12 or newer on this PC (py launcher / Python install manager, the registry,
   PATH and the usual install folders), newest first.
2. On the newest one, installs the tested libraries (requirements.txt); if a library has no build for that
   Python yet, tries the newest compatible versions (requirements-latest.txt).
3. If the newest Python cannot run the libraries yet, falls back to the next one, and in the end installs the
   tested Python version itself.
4. An existing .venv on an older Python is rebuilt on the newer one; if that fails, the old one is kept.
Run by setup.bat. Exit code 0 = ready."""
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
VENV = HERE / ".venv"
NEW = HERE / ".venv_new"
OLD = HERE / ".venv_old"
MIN = (3, 12)
TESTED = "3.14"                                           # installed when nothing newer works yet
REQS = os.environ.get("MKM_SETUP_REQ", "requirements.txt;requirements-latest.txt").split(";")
CHECK = os.environ.get("MKM_SETUP_CHECK", "\n".join([
    "import numpy, scipy, cv2, zstandard, onnxruntime, PySide6.QtWidgets, numba",
    "assert hasattr(cv2.dnn, 'readNetFromTFLite')",
    "f = numba.njit(lambda x: x * 2)",
    "assert f(21) == 42",
]))
WIN = os.name == "nt"
LOG = HERE / "data" / "setup_log.txt"
PROBE = ("import sys, json, platform, sysconfig; print(json.dumps([sys.executable, list(sys.version_info[:3]), "
         "sys.maxsize > 2**32, platform.machine(), bool(sysconfig.get_config_var('Py_GIL_DISABLED')), "
         "sys.implementation.name, sys.version_info.releaselevel]))")


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    try:
        LOG.parent.mkdir(exist_ok=True)
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + s + "\n")
    except OSError:
        pass


def run(cmd, quiet=True, timeout=None):
    try:
        r = subprocess.run(cmd, capture_output=quiet, text=True, timeout=timeout,
                           creationflags=0x08000000 if WIN and quiet else 0)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except (OSError, subprocess.SubprocessError) as e:
        return -1, str(e)


def probe(cmd):
    """[exe, (major, minor, micro)] of a usable interpreter, or None."""
    code, out = run(cmd + ["-c", PROBE], timeout=30)
    if code != 0:
        return None
    try:
        exe, ver, bits64, mach, ft, impl, level = json.loads(out.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return None
    ver = tuple(ver)
    if impl != "cpython" or not bits64 or ft or level != "final" or ver[:2] < MIN:
        return None                                       # 64-bit release builds with the GIL only
    if WIN and mach.upper() not in ("AMD64", "X86_64"):
        return None
    return str(Path(exe).resolve()), ver


def candidates():
    """Every usable Python, newest first (one entry per interpreter)."""
    cmds = []
    for minor in range(40, MIN[1] - 1, -1):               # the launcher knows the installed versions
        cmds.append(["py", f"-3.{minor}"])
    if WIN:
        try:
            import winreg
            for hive in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
                for view in (0, winreg.KEY_WOW64_64KEY):
                    try:
                        k = winreg.OpenKey(hive, r"Software\Python\PythonCore", 0, winreg.KEY_READ | view)
                    except OSError:
                        continue
                    i = 0
                    while True:
                        try:
                            tag = winreg.EnumKey(k, i)
                        except OSError:
                            break
                        i += 1
                        try:
                            p = winreg.QueryValue(k, tag + r"\InstallPath")
                            exe = Path(p) / "python.exe"
                            if exe.exists():
                                cmds.append([str(exe)])
                        except OSError:
                            pass
        except ImportError:
            pass
        for base in (Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Python",
                     Path(os.environ.get("ProgramFiles", r"C:\Program Files")),
                     Path(os.environ.get("LOCALAPPDATA", "")) / "Python"):
            if base.is_dir():
                for d in base.glob("*ython3*"):
                    if (d / "python.exe").exists():
                        cmds.append([str(d / "python.exe")])
                for d in base.glob("pythoncore-3*"):           # Python install manager
                    if (d / "python.exe").exists():
                        cmds.append([str(d / "python.exe")])
    cmds += [["python3"], ["python"], [sys.executable]]
    cmds += [[x] for x in os.environ.get("MKM_SETUP_EXTRA", "").split(os.pathsep) if x]     # for testing
    seen, out = set(), []
    own = [str(d).lower() for d in (VENV, NEW, OLD)]
    for c in cmds:
        r = probe(c)
        if r and any(r[0].lower().startswith(o) for o in own):
            continue                                      # never build from the app's own environments
        if r and r[0].lower() not in seen:
            seen.add(r[0].lower())
            out.append(r)
    out.sort(key=lambda r: r[1], reverse=True)
    return out


def venv_python(d):
    return d / ("Scripts/python.exe" if WIN else "bin/python")


def venv_version(d):
    r = probe([str(venv_python(d))]) if venv_python(d).exists() else None
    if r is None:
        return None
    ok, _ = run([str(venv_python(d)), "-c", CHECK], timeout=300)
    return r[1] if ok == 0 else None


def build(exe, ver, target):
    """Fresh venv on this interpreter with libraries that load. True on success."""
    shutil.rmtree(target, ignore_errors=True)
    say(f"  Python {'.'.join(map(str, ver))} で実行環境を作成しています…")
    code, out = run([exe, "-m", "venv", str(target)], timeout=600)
    if code != 0:
        say("  作成できませんでした:", out.strip()[-300:])
        return False
    py = str(venv_python(target))
    run([py, "-m", "pip", "install", "--upgrade", "pip", "-q"], timeout=900)
    for req in REQS:
        if not (HERE / req).exists():
            continue
        say(f"  ライブラリをインストールしています({req})…")
        code, out = run([py, "-m", "pip", "install", "--prefer-binary", "-r", str(HERE / req)], quiet=False, timeout=3600)
        if code != 0:
            say(f"  {req} の一部がこのPython用にまだありません。")
            continue
        code, out = run([py, "-c", CHECK], timeout=600)
        if code == 0:
            (target / "mkm_requirements.txt").write_text(req, encoding="utf-8")
            return True
        say("  ライブラリを読み込めませんでした:", out.strip()[-400:])
    shutil.rmtree(target, ignore_errors=True)
    return False


def swap_in():
    """.venv_new becomes .venv (the old one is removed only after the new one is in place)."""
    shutil.rmtree(OLD, ignore_errors=True)
    if VENV.exists():
        try:
            VENV.rename(OLD)
        except OSError:
            say("  .venv を置き換えられません。MultiKinectMocap を閉じてから、もう一度実行してください。")
            shutil.rmtree(NEW, ignore_errors=True)
            return False
    NEW.rename(VENV)
    shutil.rmtree(OLD, ignore_errors=True)
    return True


def install_tested():
    """Puts the tested Python version on this PC (Python install manager, else winget)."""
    if run(["py", "install", "--help"], timeout=60)[0] == 0:
        say(f"  Python {TESTED} をインストールしています(py install)…")
        if run(["py", "install", TESTED], quiet=False, timeout=1800)[0] == 0:
            return True
    if shutil.which("winget"):
        say(f"  Python {TESTED} をインストールしています(winget)…")
        code, _ = run(["winget", "install", "-e", "--id", f"Python.Python.{TESTED}", "--accept-package-agreements",
                       "--accept-source-agreements"], quiet=False, timeout=1800)
        return code == 0
    return False


def main():
    say("Python を探しています…")
    cands = candidates()
    for exe, ver in cands:
        say("  見つかりました:", ".".join(map(str, ver)), exe)
    have = venv_version(VENV) if VENV.exists() else None
    if have:
        say("  今の実行環境: Python", ".".join(map(str, have)))
    tried = set()
    for attempt in range(2):
        for exe, ver in cands:
            if have and ver[:2] <= have[:2]:
                break                                     # the current .venv is as new: keep it
            if exe.lower() in tried:
                continue
            tried.add(exe.lower())
            if build(exe, ver, NEW):
                if swap_in():
                    say(f"OK: Python {'.'.join(map(str, ver))} の実行環境ができました。")
                    return 0
                return 1 if not have else 0
            say(f"  Python {'.'.join(map(str, ver))} にはライブラリがまだ対応していません。次を試します。")
        if have:
            say(f"OK: 今の実行環境(Python {'.'.join(map(str, have))})をそのまま使います。")
            used = VENV / "mkm_requirements.txt"         # top up from the same list it was built with
            req = used.read_text(encoding="utf-8").strip() if used.exists() else REQS[0]
            if (HERE / req).exists():
                run([str(venv_python(VENV)), "-m", "pip", "install", "-q", "--prefer-binary", "-r", str(HERE / req)],
                    timeout=3600)
            return 0
        if attempt == 0 and not any(v[:2] == tuple(map(int, TESTED.split("."))) for _, v in cands):
            if install_tested():
                cands = candidates()
                continue
        break
    say(f"NG: 使える Python が見つかりませんでした。python.org から Python {TESTED} (64-bit) を入れて、"
        "setup.bat をもう一度実行してください。")
    return 2


if __name__ == "__main__":
    sys.exit(main())
