"""Export a draw.io schematic to a PDF of an exact final width (text kept as text).

Usage:
    python -m NMD.manuscript.export_drawio <in.drawio> <out.pdf> <width_mm>

draw.io needs an X display; when $DISPLAY is unset an Xvfb server from the
`xvfb` conda env is started on :87 (its RHEL build wants libcrypto.so.10, which
is symlinked to the env's OpenSSL 1.0 library in ~/.cache/xvfb-lib).
"""

import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pymupdf

PT_PER_MM = 72 / 25.4
XVFB_ENV = Path.home() / "anaconda3" / "envs" / "xvfb"
XVFB_SYSROOT = XVFB_ENV / "x86_64-conda-linux-gnu" / "sysroot"
DISPLAY = ":87"


def _ensure_display() -> dict:
    env = dict(os.environ)
    if env.get("DISPLAY"):
        return env
    env["DISPLAY"] = DISPLAY
    if subprocess.run(["pgrep", "-f", f"Xvfb {DISPLAY}"], capture_output=True).returncode == 0:
        return env
    libdir = Path.home() / ".cache" / "xvfb-lib"
    libdir.mkdir(parents=True, exist_ok=True)
    link = libdir / "libcrypto.so.10"
    if not link.exists():
        link.symlink_to(XVFB_ENV / "lib" / "libcrypto.so.1.0.0")
    xenv = dict(os.environ, LD_LIBRARY_PATH=f"{libdir}:{XVFB_SYSROOT / 'usr' / 'lib64'}")
    subprocess.Popen(
        [str(XVFB_SYSROOT / "usr" / "bin" / "Xvfb"), DISPLAY, "-screen", "0", "1920x1080x24", "-nolisten", "tcp"],
        env=xenv, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True,
    )
    time.sleep(2)
    return env


def _export(src: Path, out: Path, scale: float, env: dict):
    # draw.io resolves relative paths oddly and dislikes spaces: work on a temp copy
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp) / "in.drawio"
        shutil.copy(src, copy)
        target = Path(tmp) / "out.pdf"
        subprocess.run(
            ["drawio", "-x", "-f", "pdf", "--crop", "-s", f"{scale:.5f}", "-o", str(target), str(copy), "--no-sandbox"],
            cwd=tmp, env=env, check=True, capture_output=True,
        )
        shutil.copy(target, out)


def export(src: Path, out: Path, width_mm: float) -> tuple[float, float]:
    """Export `src` to `out` scaled to `width_mm`; return the (width, height) in mm."""
    env = _ensure_display()
    _export(src, out, 1.0, env)
    width_pt = pymupdf.open(out)[0].rect.width
    _export(src, out, width_mm * PT_PER_MM / width_pt, env)
    rect = pymupdf.open(out)[0].rect
    return rect.width / PT_PER_MM, rect.height / PT_PER_MM


if __name__ == "__main__":
    w, h = export(Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3]))
    print(f"{sys.argv[2]}: {w:.1f} x {h:.1f} mm")
