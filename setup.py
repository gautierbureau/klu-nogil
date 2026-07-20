# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Build wiring for the ``_core`` Cython extension.

Three ways to find SuiteSparse, tried in order:

  1. ``SUITESPARSE_INSTALL_DIR`` is set (wheel / CI builds): link statically
     against the vendored SuiteSparse built by ``scripts/build_suitesparse.py``.
     The resulting extension has no runtime dependency on libsuitesparse — the
     wheel is self-contained.

  2. System SuiteSparse headers found at well-known paths: link dynamically
     against the system libklu etc.  Requires ``libsuitesparse-dev``
     (Debian/Ubuntu) or ``brew install suite-sparse`` (macOS).

  3. Neither: download and compile a private static SuiteSparse into a
     version-keyed cache under ``~/.cache/klu-nogil``, then link it as in
     (1).  This is what makes ``pip install`` into a bare venv work with no
     system packages.  Needs cmake and network; opt out with
     ``KLU_NOGIL_NO_BOOTSTRAP=1``.

If all three fail the build errors out loudly — unlike a solver package with a
NumPy fallback, this project *is* the extension, so a silent skip would install
something that cannot work.

Project metadata lives in ``pyproject.toml``; this file only handles the
extension wiring.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys

from setuptools import Extension, setup

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts"))
import build_suitesparse  # noqa: E402  (vendored helper, path set just above)

# Single source of truth for the pinned version — the cache key below must
# track whatever scripts/build_suitesparse.py actually downloads.
_SS_VERSION = build_suitesparse.SS_VERSION

# MSVC and the GCC/Clang family disagree on flag spelling: ``/O2`` vs ``-O3``.
# (``-ffast-math`` is deliberately avoided — it reorders FP ops, and bitwise
# reproducibility of a linear solve is worth more than the last few percent.)
_IS_MSVC = sys.platform == "win32"
_OPT_FLAGS = ["/O2"] if _IS_MSVC else ["-O3"]

# Static-library basenames KLU needs, in link order (KLU first; on a GNU linker
# a library must precede its dependencies).  The on-disk name is platform
# dependent: ``lib<base>.a`` on Unix, ``<base>_static.lib`` on MSVC.
_KLU_LIB_BASES = ["klu", "amd", "colamd", "btf", "suitesparseconfig"]

_SRC = "src/klu_nogil/_core.pyx"
_MODULE = "klu_nogil._core"


def _find_static_libs(prefix: str) -> list[str]:
    """Return absolute paths to the vendored SuiteSparse static archives.

    Searches ``lib`` and ``lib64`` under ``prefix`` and matches each logical
    basename against both the Unix (``lib<base>.a``) and MSVC
    (``<base>_static.lib`` / ``<base>.lib``) naming, normalising the ``lib``
    prefix and ``_static`` suffix away before comparison.
    """
    found: dict[str, str] = {}
    for libdir in ("lib", "lib64"):
        d = os.path.join(prefix, libdir)
        if not os.path.isdir(d):
            continue
        for fn in os.listdir(d):
            stem, ext = os.path.splitext(fn)
            if ext.lower() not in (".a", ".lib"):
                continue
            key = stem.lower()
            if key.startswith("lib"):
                key = key[3:]
            if key.endswith("_static"):
                key = key[: -len("_static")]
            if key in _KLU_LIB_BASES and key not in found:
                found[key] = os.path.join(d, fn)
    # Preserve link order; silently drop any we could not locate (the caller
    # checks completeness).
    return [found[b] for b in _KLU_LIB_BASES if b in found]


def _static_extension(prefix: str, *, explicit: bool) -> Extension:
    """Extension linking statically against a SuiteSparse install at ``prefix``."""
    import numpy as np

    inc = os.path.join(prefix, "include", "suitesparse")
    static_libs = _find_static_libs(prefix)
    if not os.path.exists(inc) or len(static_libs) != len(_KLU_LIB_BASES):
        where = "SUITESPARSE_INSTALL_DIR" if explicit else "the bootstrap cache"
        raise SystemExit(
            f"{where} ({prefix!r}) is incomplete: headers at {inc}: "
            f"{os.path.exists(inc)}; static libs found: {static_libs!r}.  "
            "Run scripts/build_suitesparse.py to (re)populate it."
        )
    return Extension(
        _MODULE, sources=[_SRC],
        include_dirs=[np.get_include(), inc],
        extra_objects=static_libs,
        extra_compile_args=_OPT_FLAGS,
    )


def _system_prefixes() -> list[str]:
    """Candidate prefixes holding a system SuiteSparse, best first.

    ``brew --prefix suite-sparse`` goes first because it is authoritative and
    covers non-default Homebrew locations (Apple Silicon at /opt/homebrew,
    Intel at /usr/local, or a custom HOMEBREW_PREFIX).
    """
    prefixes = []
    brew = shutil.which("brew")
    if brew is not None:
        try:
            out = subprocess.run(
                [brew, "--prefix", "suite-sparse"],
                capture_output=True, text=True, timeout=60,
            )
            if out.returncode == 0 and out.stdout.strip():
                prefixes.append(out.stdout.strip())
        except Exception:
            pass  # brew present but unhappy — fall through to the fixed list
    prefixes += ["/usr", "/usr/local", "/opt/homebrew"]
    return prefixes


def _find_system_suitesparse(prefixes: list[str]) -> tuple[str, str] | None:
    """Return ``(include_dir, library_dir)`` for the first usable prefix.

    Both halves must come from the *same* prefix.  Passing only the include
    directory is what broke the macOS build: /usr/lib/<triplet> is on the
    default linker path on Debian, so -lklu resolved there by luck, while
    Homebrew's /opt/homebrew/lib is not searched by default and the link failed
    with "library 'klu' not found" despite the headers being found.
    """
    for prefix in prefixes:
        inc = os.path.join(prefix, "include", "suitesparse")
        if not os.path.exists(os.path.join(inc, "klu.h")):
            continue
        for libname in ("lib", "lib64"):
            lib = os.path.join(prefix, libname)
            if os.path.isdir(lib):
                return inc, lib
    return None


def _bootstrap_prefix() -> str:
    """Where an auto-built SuiteSparse lives.

    Cached outside the source tree and keyed by version, so a second
    ``pip install`` (or an editable rebuild) reuses the first build instead of
    re-downloading and re-compiling SuiteSparse every time.
    """
    base = (
        os.environ.get("XDG_CACHE_HOME")
        or os.path.join(os.path.expanduser("~"), ".cache")
    )
    return os.path.join(base, "klu-nogil", f"suitesparse-{_SS_VERSION}")


def _bootstrap_suitesparse() -> str | None:
    """Download + compile a private static SuiteSparse.  None if not possible.

    Needs cmake and network access.  Opt out with
    ``KLU_NOGIL_NO_BOOTSTRAP=1`` to force one of the other two modes.
    """
    if os.environ.get("KLU_NOGIL_NO_BOOTSTRAP"):
        return None
    if shutil.which("cmake") is None:
        print(
            "[klu-nogil] cmake not on PATH — cannot auto-build SuiteSparse.",
            file=sys.stderr,
        )
        return None

    prefix = _bootstrap_prefix()
    if _find_static_libs(prefix) and os.path.exists(
        os.path.join(prefix, "include", "suitesparse", "klu.h")
    ):
        print(f"[klu-nogil] reusing cached SuiteSparse at {prefix}")
        return prefix

    print(
        f"[klu-nogil] no system SuiteSparse found; building a private copy "
        f"at {prefix} (this takes a few minutes, once)."
    )
    try:
        if build_suitesparse.main([prefix]) != 0:
            raise RuntimeError("build_suitesparse reported failure")
    except Exception as e:
        # Leave no half-populated prefix behind — the next attempt would
        # otherwise see a partial cache and skip the rebuild.
        shutil.rmtree(prefix, ignore_errors=True)
        print(f"[klu-nogil] SuiteSparse bootstrap failed: {e}", file=sys.stderr)
        return None
    return prefix


def _build_extension() -> Extension:
    import numpy as np

    # 1. Explicit prefix wins (wheel builds, CI, or a hand-built SuiteSparse).
    sss_dir = os.environ.get("SUITESPARSE_INSTALL_DIR", "")
    if sss_dir:
        return _static_extension(sss_dir, explicit=True)

    # 2. System SuiteSparse: cheapest, and what a distro user expects.
    found = _find_system_suitesparse(_system_prefixes())
    if found is not None:
        inc, lib = found
        return Extension(
            _MODULE, sources=[_SRC],
            include_dirs=[np.get_include(), inc],
            library_dirs=[lib],
            libraries=_KLU_LIB_BASES,
            extra_compile_args=_OPT_FLAGS,
        )

    # 3. Nothing available: fetch and compile SuiteSparse ourselves, so that a
    #    plain `pip install` into a fresh venv works with no system packages.
    prefix = _bootstrap_suitesparse()
    if prefix is not None:
        return _static_extension(prefix, explicit=False)

    raise SystemExit(
        "SuiteSparse not found and could not be built automatically.\n"
        "Fix by any one of:\n"
        "  * install the system package: `apt install libsuitesparse-dev` "
        "(Debian/Ubuntu) or `brew install suite-sparse` (macOS);\n"
        "  * put cmake on PATH and retry (the build downloads SuiteSparse "
        f"{_SS_VERSION} and compiles it into a private cache);\n"
        "  * build it yourself with `python scripts/build_suitesparse.py "
        "/some/prefix` and set SUITESPARSE_INSTALL_DIR=/some/prefix."
    )


# Guarded so the helpers above can be imported and unit-tested without running
# a build (setuptools always executes this file as __main__).
if __name__ == "__main__":
    from Cython.Build import cythonize

    setup(
        ext_modules=cythonize(
            [_build_extension()],
            compiler_directives={
                "language_level": "3",
                "boundscheck": False,
                "wraparound": False,
                "cdivision": True,
            },
        ),
    )
