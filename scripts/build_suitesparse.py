#!/usr/bin/env python3
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Build a minimal static SuiteSparse and install it to a prefix.

Builds only AMD + COLAMD + BTF + KLU + SuiteSparse_config (the pieces KLU
needs), statically, with BLAS detection stubbed out.  Cross-platform: Linux,
macOS, and Windows (MSVC) — Python is guaranteed present in every cibuildwheel
environment, handles Windows paths natively, and avoids the Git-Bash/MSVC path
translation pitfalls a shell script would hit.

Usage:
    python scripts/build_suitesparse.py /opt/suitesparse   # prefix as argument
    SUITESPARSE_INSTALL_DIR=/opt/suitesparse python scripts/build_suitesparse.py
    python scripts/build_suitesparse.py                    # → a temp dir

The install prefix is resolved as: CLI argument > SUITESPARSE_INSTALL_DIR env
var > a temp dir.  The CLI form is used by cibuildwheel's before-all hook so no
shell-specific env-var syntax is needed across Linux/macOS/Windows.

Intended as cibuildwheel's before-all hook: it produces the static libs that
setup.py links via extra_objects (when SUITESPARSE_INSTALL_DIR points here),
turning the _core extension into a self-contained wheel with no runtime
dependency on libsuitesparse.  Also useful locally when you don't want to
install SuiteSparse system-wide.

Why build only the ``*_static`` targets (not the whole project): SuiteSparse
7.3.1 declares its shared libraries unconditionally (``add_library(KLU SHARED
...)`` — it ignores ``BUILD_SHARED_LIBS``), so a blanket ``cmake --build`` would
also build ``klu.dll`` / ``libklu.so``, which on Windows is untested upstream.
Building only the explicit static targets compiles exactly what we link and
nothing else.

Requirements: cmake >= 3.20 on PATH.  On Windows the default Visual Studio
generator is used (multi-config, hence ``--config Release``).
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

SS_VERSION = "7.3.1"
SS_URL = (
    "https://github.com/DrTimothyAldenDavis/SuiteSparse/archive/"
    f"v{SS_VERSION}.tar.gz"
)
SS_MD5 = "735b8856ce333bf5d8773ba20685c8b8"

# CMake static-library target names (defined by our minimal top-level
# CMakeLists when NSTATIC is off).  Building KLU_static pulls in its static
# deps, but we name them all so a single --build call compiles everything and
# the shared targets are never touched.
STATIC_TARGETS = [
    "SuiteSparseConfig_static",
    "AMD_static",
    "COLAMD_static",
    "BTF_static",
    "KLU_static",
]

# Public headers needed to compile _core against klu.h.  klu.h pulls in
# amd.h / colamd.h / btf.h, each of which pulls in SuiteSparse_config.h.
HEADERS = [
    "KLU/Include/klu.h",
    "AMD/Include/amd.h",
    "COLAMD/Include/colamd.h",
    "BTF/Include/btf.h",
    "SuiteSparse_config/SuiteSparse_config.h",
]

# Logical library basenames.  On Unix the static archive is ``lib<base>.a``;
# on MSVC it is ``<base>_static.lib`` (SuiteSparse renames the static target to
# avoid colliding with the shared import lib).  We match either form.
LIB_BASENAMES = ["klu", "amd", "colamd", "btf", "suitesparseconfig"]


def _log(msg: str) -> None:
    print(f"[build_suitesparse] {msg}", flush=True)


def _download(dest: Path) -> None:
    _log(f"Downloading SuiteSparse {SS_VERSION} ...")
    urllib.request.urlretrieve(SS_URL, dest)
    digest = hashlib.md5(dest.read_bytes()).hexdigest()
    if digest != SS_MD5:
        _log(f"WARNING: MD5 mismatch: got {digest}, expected {SS_MD5}")
    else:
        _log(f"MD5 OK: {digest}")


def _patch_blas(src_dir: Path) -> None:
    """Stub out the BLAS detection in SuiteSparse_config/CMakeLists.txt.

    The minimal top-level sets ``BLAS_FOUND`` before any add_subdirectory, but
    SuiteSparse_config still ``include(SuiteSparseBLAS)`` unconditionally — that
    module searches for a BLAS we neither have nor need (KLU and friends do not
    call BLAS).  Replace the include with the two variables it would have set.
    """
    cfg = src_dir / "SuiteSparse_config" / "CMakeLists.txt"
    text = cfg.read_text()
    needle = "include ( SuiteSparseBLAS )"
    replacement = (
        'set ( SuiteSparse_BLAS_integer "int32_t" )\n'
        "set ( BLAS_FOUND true )"
    )
    if needle not in text:
        _log(
            f"NOTE: BLAS hook {needle!r} not found in {cfg} "
            "(version mismatch or already patched)"
        )
        return
    cfg.write_text(text.replace(needle, replacement))
    _log(f"Patched {cfg}")


def _find_static_lib(build_dir: Path, base: str) -> Path | None:
    """Locate the built static archive for ``base`` anywhere in the build tree.

    Handles the platform name differences (``lib<base>.a`` on Unix,
    ``<base>_static.lib`` on MSVC) and the multi-config generator layout on
    Windows (``build/KLU/Release/klu_static.lib``).
    """
    for path in build_dir.rglob("*"):
        if path.suffix.lower() not in (".a", ".lib"):
            continue
        stem = path.stem.lower()
        if stem.startswith("lib"):
            stem = stem[3:]
        if stem.endswith("_static"):
            stem = stem[: -len("_static")]
        if stem == base:
            return path
    return None


def main(argv: list[str]) -> int:
    prefix = Path(
        (argv[0] if argv else "")
        or os.environ.get("SUITESPARSE_INSTALL_DIR")
        or os.path.join(tempfile.gettempdir(), "suitesparse")
    ).resolve()
    repo_root = Path(__file__).resolve().parent.parent
    toplevel = repo_root / "cmake" / "suitesparse_toplevel.cmake"
    ncpu = str(os.cpu_count() or 4)

    _log(f"SuiteSparse {SS_VERSION} -> {prefix}")
    _log(f"CPUs: {ncpu}")

    work = Path(tempfile.mkdtemp(prefix="ss-build-"))
    try:
        tarball = work / "suitesparse.tar.gz"
        _download(tarball)

        _log("Extracting ...")
        with tarfile.open(tarball) as tf:
            tf.extractall(work)
        src_dir = work / f"SuiteSparse-{SS_VERSION}"

        _log("Installing minimal root CMakeLists.txt ...")
        shutil.copyfile(toplevel, src_dir / "CMakeLists.txt")
        _patch_blas(src_dir)

        build_dir = work / "build"
        configure = [
            "cmake",
            "-S", str(src_dir),
            "-B", str(build_dir),
            "-DCMAKE_BUILD_TYPE=Release",
            "-DNSTATIC=OFF",
            # Disable OpenMP: SuiteSparse_config otherwise calls omp_get_wtime
            # for its timer, leaving an undefined OpenMP symbol in the static
            # archive that the self-contained extension does not link (and we
            # do not want a libgomp runtime dependency in the wheel).  KLU does
            # not use OpenMP for any numeric work.
            "-DNOPENMP=ON",
            "-DCMAKE_POSITION_INDEPENDENT_CODE=ON",
            "-Wno-dev",
        ]
        # Match the wheel's macOS deployment target (cibuildwheel sets this).
        macos_target = os.environ.get("MACOSX_DEPLOYMENT_TARGET")
        if macos_target:
            configure.append(f"-DCMAKE_OSX_DEPLOYMENT_TARGET={macos_target}")

        _log("Configuring ...")
        subprocess.run(configure, check=True)

        _log(f"Building static targets ({ncpu} jobs) ...")
        subprocess.run(
            [
                "cmake", "--build", str(build_dir),
                "--config", "Release",
                "--parallel", ncpu,
                "--target", *STATIC_TARGETS,
            ],
            check=True,
        )

        # ---- Gather: headers + static libs into the install prefix ----
        inc_dir = prefix / "include" / "suitesparse"
        lib_dir = prefix / "lib"
        inc_dir.mkdir(parents=True, exist_ok=True)
        lib_dir.mkdir(parents=True, exist_ok=True)

        _log(f"Installing headers -> {inc_dir}")
        for rel in HEADERS:
            shutil.copyfile(src_dir / rel, inc_dir / Path(rel).name)

        _log(f"Installing static libs -> {lib_dir}")
        for base in LIB_BASENAMES:
            found = _find_static_lib(build_dir, base)
            if found is None:
                _log(f"ERROR: static lib for {base!r} not found in {build_dir}")
                return 1
            shutil.copyfile(found, lib_dir / found.name)
            _log(f"  {found.name}")

        # ---- Verify ----
        if not (inc_dir / "klu.h").exists():
            _log(f"ERROR: {inc_dir / 'klu.h'} missing")
            return 1
        _log("Done.")
        return 0
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
