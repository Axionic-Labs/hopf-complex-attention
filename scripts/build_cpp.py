"""Build the zero-dependency C++20 Othello bitboard & solver shared library.

Works across Windows (MinGW g++ / clang++ / MSVC) and Linux/Colab (g++ / clang++).
Outputs the library directly next to ``src/othello_hopf/game/`` so ctypes finds it
automatically with zero path configuration.
"""

from __future__ import annotations

import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "cpp" / "othello_core.cpp"
OUT_DIR = ROOT / "src" / "othello_hopf" / "game"


def build() -> Path:
    system = platform.system().lower()
    if system == "windows":
        out_path = OUT_DIR / "othello_core.dll"
    elif system == "darwin":
        out_path = OUT_DIR / "libothello_core.dylib"
    else:
        out_path = OUT_DIR / "libothello_core.so"

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    cxx = shutil.which("g++") or shutil.which("clang++")
    if cxx:
        cmd = [
            cxx,
            "-std=c++20",
            "-O3",
            "-march=native",
            "-shared",
            str(SRC),
            "-o",
            str(out_path),
        ]
        if system != "windows":
            cmd.insert(4, "-fPIC")
            cmd.append("-pthread")
        else:
            # Statically link MinGW + winpthread runtime so DLL is 100% standalone on Windows
            cmd.extend(["-static", "-static-libgcc", "-static-libstdc++"])
    elif system == "windows" and shutil.which("cl"):
        cmd = [
            "cl",
            "/std:c++20",
            "/O2",
            "/LD",
            str(SRC),
            f"/Fe:{out_path}",
        ]
    else:
        raise RuntimeError(
            "No C++20 compiler found (tried g++, clang++, cl). "
            "Pure-Python fallback will be used automatically."
        )

    print("Building C++20 Othello core:", " ".join(cmd))
    subprocess.run(cmd, check=True)
    print(f"Built successfully: {out_path} ({out_path.stat().st_size:,} bytes)")
    return out_path


if __name__ == "__main__":
    try:
        build()
    except Exception as exc:
        print(f"Build failed: {exc}", file=sys.stderr)
        sys.exit(1)
