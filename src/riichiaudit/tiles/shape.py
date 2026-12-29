"""Shanten, effective draws and wait shapes, computed by a small Rust kernel.

The kernel (``rust/shape-kernel``) is compiled with ``rustc`` on first use into ``~/.cache/riichiaudit`` (or
``$RIICHIAUDIT_CACHE``), so a Rust toolchain is needed (https://rustup.rs).  Hands are 34 counts as ``bytes``, red
fives folded into the ordinary fives; ``melds`` is the number of melds, concealed quads included.  The same results
in pure Python, slower, are in ``riichiaudit.logs.corpus.evcore``.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import subprocess
from functools import lru_cache
from pathlib import Path

from riichiaudit.tiles.codes import YAOC, iter_bits

ALL_TYPES = (1 << 34) - 1
_SOURCE = Path(__file__).resolve().parents[3] / "rust" / "shape-kernel" / "src" / "lib.rs"
Scored = ctypes.c_int8 * 34
Masks = ctypes.c_uint64 * 34


def cache_dir() -> Path:
    return Path(os.environ.get("RIICHIAUDIT_CACHE") or Path.home() / ".cache" / "riichiaudit")


def kernel_path() -> Path:
    extension = "dll" if os.name == "nt" else "dylib" if platform.system() == "Darwin" else "so"
    digest = hashlib.sha256(_SOURCE.read_bytes()).hexdigest()[:16]
    return cache_dir() / f"shape-{digest}.{extension}"


def build_kernel() -> Path:
    """Compile the kernel if it is not there yet and return its path."""
    return compile_library(_SOURCE, kernel_path())


def compile_library(source: Path, out: Path) -> Path:
    """Compile a single-file Rust library with ``rustc`` unless ``out`` already exists.  On Windows the bundled linker
    is used with ``--cfg bundled_linker``, so neither Visual Studio nor the Windows SDK is needed."""
    if out.is_file():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    temp = out.with_name(f"{out.stem}-{os.getpid()}{out.suffix}")
    flags = ["--crate-type", "cdylib", "--edition", "2021", "-C", "opt-level=3", "-C", "panic=abort"]
    if os.name == "nt":
        sysroot = Path(subprocess.check_output(["rustc", "--print", "sysroot"], text=True).strip())
        linker = sysroot / "lib" / "rustlib" / "x86_64-pc-windows-msvc" / "bin" / "rust-lld.exe"
        flags += ["--cfg", "bundled_linker", "-C", f"linker={linker}", "-C", "link-arg=/nodefaultlib",
                  "-C", "link-arg=/entry:w1_t1_dll_main"]
    subprocess.run(["rustc", str(source), *flags, "-o", str(temp)], cwd=out.parent, check=True)
    temp.replace(out)
    return out


@lru_cache(maxsize=1)
def _kernel() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(build_kernel()))
    lib.evaluate.argtypes = (ctypes.c_char_p, ctypes.c_size_t)
    lib.evaluate.restype = ctypes.c_int8
    lib.effective.argtypes = (ctypes.c_char_p, ctypes.c_size_t, ctypes.c_uint64, ctypes.c_int8)
    lib.effective.restype = ctypes.c_uint64
    lib.discards.argtypes = (ctypes.c_char_p, ctypes.c_size_t, ctypes.c_uint64, ctypes.c_uint64,
                             ctypes.POINTER(Scored), ctypes.POINTER(Masks))
    lib.discards.restype = ctypes.c_int8
    lib.exchanges.argtypes = (ctypes.c_char_p, ctypes.c_size_t, ctypes.POINTER(Masks))
    lib.exchanges.restype = None
    return lib


def _counts(counts, melds: int) -> bytes:
    result = bytes(counts)
    if len(result) != 34 or max(result) > 4 or not 0 <= melds <= 4 or sum(result) > 14 - 3 * melds:
        raise ValueError("Invalid four-player shape counts or group count")
    return result


@lru_cache(maxsize=32000)
def shanten(counts: bytes, melds: int) -> int:
    """-1 complete, 0 tenpai, 1 one-shanten, ..."""
    return _kernel().evaluate(_counts(counts, melds), melds)


def effective(counts: bytes, melds: int, current: int, draws: int = ALL_TYPES) -> int:
    """Mask of the kinds in ``draws`` whose draw lowers the shanten below ``current``."""
    return _kernel().effective(_counts(counts, melds), melds, draws & ALL_TYPES, current)


def discard_values(counts: bytes, melds: int, legal: int, draws: int = 0) -> tuple[int, Scored, Masks]:
    """(best shanten, shanten after each legal discard, effective draws of the best discards within ``draws``)."""
    data = _counts(counts, melds)
    legal &= ALL_TYPES
    scores, masks = Scored(), Masks()
    if not legal:
        return shanten(data, melds), scores, masks
    best = _kernel().discards(data, melds, legal, draws & ALL_TYPES, ctypes.byref(scores), ctypes.byref(masks))
    return best, scores, masks


@lru_cache(maxsize=32000)
def shape_and_waits(counts: bytes, melds: int) -> tuple[int, int]:
    value = shanten(counts, melds)
    return value, effective(counts, melds, 0) if value == 0 else 0


@lru_cache(maxsize=32000)
def tenpai_exchanges(counts: bytes, melds: int) -> tuple[int, ...]:
    """For each draw kind, the mask of discards after it that leave a tenpai hand."""
    results = Masks()
    _kernel().exchanges(_counts(counts, melds), melds, ctypes.byref(results))
    return tuple(results)


@lru_cache(maxsize=32000)
def _groups(counts: bytes, needed: int, allow_pair: bool) -> bool:
    if sum(counts) != 3 * needed + 2 * int(allow_pair):
        return False
    if not needed and not allow_pair:
        return True
    first = next(i for i, count in enumerate(counts) if count)
    work = bytearray(counts)
    if allow_pair and work[first] >= 2:
        work[first] -= 2
        if _groups(bytes(work), needed, False):
            return True
        work[first] += 2
    if needed and work[first] >= 3:
        work[first] -= 3
        if _groups(bytes(work), needed - 1, allow_pair):
            return True
        work[first] += 3
    if needed and first < 27 and first % 9 <= 6 and work[first + 1] and work[first + 2]:
        work[first] -= 1
        work[first + 1] -= 1
        work[first + 2] -= 1
        return _groups(bytes(work), needed - 1, allow_pair)
    return False


@lru_cache(maxsize=64000)
def wait_shapes(counts: bytes, melds: int, mask: int) -> tuple[str | None, str | None, bool]:
    """(class, detail, good shape) of a whole structural wait, keeping composite decompositions.  Class is
    "ryanmen", "badshape" or "other"; "good" means a two-sided pair of ends or at least three kinds."""
    if not mask:
        return None, None, False
    categories = set()
    two_ends = set()
    waits = tuple(iter_bits(mask))
    need = 4 - melds
    for win in waits:
        work = bytearray(counts)
        if not melds and counts[win] == 1 and sum(c == 2 for c in counts) == 6:
            categories.add("chiitoi_tanki")
        if not melds and win in YAOC and all(counts[t] == 0 for t in range(34) if t not in YAOC):
            if sum(counts[t] > 0 for t in YAOC) >= 12:
                categories.add("kokushi")
        if work[win]:
            work[win] -= 1
            if _groups(bytes(work), need, False):
                categories.add("tanki")
            work[win] += 1
        if work[win] >= 2 and need:
            work[win] -= 2
            if _groups(bytes(work), need - 1, True):
                categories.add("shanpon")
            work[win] += 2
        if win >= 27 or not need:
            continue
        for slot in range(3):
            lo = win - slot
            if lo < 0 or lo // 9 != win // 9 or lo % 9 > 6:
                continue
            a, b = (t for t in range(lo, lo + 3) if t != win)
            if work[a] == 0 or work[b] == 0:
                continue
            work[a] -= 1
            work[b] -= 1
            if _groups(bytes(work), need - 1, True):
                if slot == 1:
                    categories.add("kanchan")
                elif (slot == 0 and lo % 9 == 6) or (slot == 2 and lo % 9 == 0):
                    categories.add("penchan")
                else:
                    categories.add("ryanmen")
                    pair = (win, win + 3) if slot == 0 else (win - 3, win)
                    if all(mask & (1 << t) for t in pair):
                        two_ends.add(pair)
            work[a] += 1
            work[b] += 1
    good = bool(two_ends) or len(waits) >= 3
    if categories == {"ryanmen"} and waits in two_ends:
        return "ryanmen", "ryanmen", good
    if len(categories) == 1 and next(iter(categories)) in {"kanchan", "penchan", "tanki", "shanpon", "chiitoi_tanki"}:
        return "badshape", next(iter(categories)), good
    return "other", "+".join(sorted(categories)) or "shape_unclassified", good
