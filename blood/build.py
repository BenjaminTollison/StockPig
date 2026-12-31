"""Builds the Blood code.

    python blood/build.py           # the phone app's calculations: blood/stockpig.wasm
    python blood/build.py --check   # builds it again and fails if the committed file differs
    python blood/build.py --native  # this computer's library, which speeds up the NFL page

Needs Blood 0.0.28 (workspace.blood pins it) and clang 16+, plus wasm-ld for the phone. Set
BLOOD to the compiler's path if it isn't on PATH or in ~/.blood/bin. Another clang can produce
different bytes from the same sources.
"""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
WASM = HERE / "stockpig.wasm"
# Not in git: it only runs on the kind of computer that built it.
LIBRARY = HERE / "build" / "libstockpig.so"
PARTS = {WASM: ("planner", "stats", "forest", "web"), LIBRARY: ("stats", "native")}


def stamp(target: Path, built: bytes) -> str:
    """Hashes of the sources and the file built from them, checkable without a Blood compiler."""
    sources = [HERE / "workspace.blood", *(p for part in PARTS[target] for p in sorted((HERE / part).rglob("*.blood")))]
    lines = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(HERE).as_posix()}" for p in sources]
    return "\n".join([*lines, f"{hashlib.sha256(built).hexdigest()}  {target.name}"]) + "\n"


def stamp_file(target: Path) -> Path:
    return target.with_name(target.name + ".sources")


def current(target: Path) -> bool:
    """Whether the built file is there and matches the sources."""
    try:
        return stamp_file(target).read_text() == stamp(target, target.read_bytes())
    except OSError:
        return False


def build(target: Path) -> bytes:
    blood = os.environ.get("BLOOD") or shutil.which("blood") or str(Path.home() / ".blood/bin/blood")
    package = PARTS[target][-1]
    with tempfile.TemporaryDirectory() as folder:
        out = Path(folder) / target.name
        # --opt 1: Blood warns that some clang versions miscompile 2 and 3, which were no faster.
        command = [blood, "build", package, "--emit", "cdylib", "--opt", "1", "-o", str(out)]
        if target == WASM:
            command += ["--target", "wasm32-unknown-unknown"]
        subprocess.run(command, cwd=HERE, check=True)
        return out.read_bytes()


def main():
    target = LIBRARY if "--native" in sys.argv[1:] else WASM
    built = build(target)
    if "--check" in sys.argv[1:]:
        if target.read_bytes() != built or not current(target):
            sys.exit("Out of date. Run: python blood/build.py")
        print(f"{target.name} ({len(built):,} bytes) matches the sources.")
        return
    target.parent.mkdir(exist_ok=True)
    temporary = target.with_name(target.name + ".new")
    temporary.write_bytes(built)
    temporary.replace(target)
    stamp_file(target).write_text(stamp(target, built))
    print(f"Wrote {len(built):,} bytes to {target.name}.")


if __name__ == "__main__":
    main()
