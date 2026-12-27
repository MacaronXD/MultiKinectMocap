import os
import sys

if __name__ == "__main__":
    if sys.stdout is None:                                 # started with pythonw.exe
        sys.stdout = sys.stderr = open(os.devnull, "w")
    try:
        import onnxruntime                                 # noqa: F401  before Qt, whose older C++ runtime would win otherwise
    except Exception:
        pass
    if "--check" in sys.argv:
        from .usbcheck import cli
        sys.exit(cli())
    from .gui import main
    sys.exit(main())
