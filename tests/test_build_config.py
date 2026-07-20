# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Tests for setup.py's SuiteSparse discovery.

These run against the source checkout, not the installed package, so they skip
when setup.py isn't next to the test suite (e.g. the CI job that installs an
sdist and copies only the runtime tests out).

They also need setuptools, which setup.py imports at module scope. That is a
build-time dependency, not a runtime one, and venvs stopped bundling it on
Python 3.12+ — hence the explicit skip rather than an import error, and the
``setuptools`` entry in the ``dev`` extra so it is actually present in CI.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_SETUP = Path(__file__).resolve().parent.parent / "setup.py"
pytestmark = [
    pytest.mark.skipif(
        not _SETUP.exists(), reason="source checkout not available"
    ),
    pytest.mark.skipif(
        importlib.util.find_spec("setuptools") is None,
        reason="setuptools not installed (install the 'dev' extra)",
    ),
]


@pytest.fixture(scope="module")
def build_cfg():
    """Import setup.py without running the build (it guards on __main__)."""
    spec = importlib.util.spec_from_file_location("_klu_setup", _SETUP)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_klu_setup"] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_prefix(root: Path, *, libdir: str = "lib", header: bool = True) -> Path:
    (root / "include" / "suitesparse").mkdir(parents=True)
    if header:
        (root / "include" / "suitesparse" / "klu.h").write_text("/* stub */")
    (root / libdir).mkdir(parents=True)
    return root


def test_finds_include_and_lib_from_the_same_prefix(build_cfg, tmp_path):
    """The macOS regression: headers found, lib dir never passed to the linker.

    Homebrew on Apple Silicon puts SuiteSparse under /opt/homebrew, which is not
    on clang's default library search path — so a build that passes only
    include_dirs compiles fine and then fails with `ld: library 'klu' not found`.
    Debian hid the bug because /usr/lib/<triplet> *is* searched by default.
    """
    prefix = _make_prefix(tmp_path / "opt" / "homebrew")

    found = build_cfg._find_system_suitesparse([str(prefix)])

    assert found is not None, "prefix with klu.h + lib/ should be usable"
    inc, lib = found
    assert inc == str(prefix / "include" / "suitesparse")
    assert lib == str(prefix / "lib"), "library_dir must accompany include_dir"


def test_prefers_the_first_prefix_that_has_headers(build_cfg, tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    real = _make_prefix(tmp_path / "real")

    inc, lib = build_cfg._find_system_suitesparse([str(empty), str(real)])

    assert inc.startswith(str(real))
    assert lib.startswith(str(real))


def test_accepts_lib64(build_cfg, tmp_path):
    prefix = _make_prefix(tmp_path / "usr", libdir="lib64")
    inc, lib = build_cfg._find_system_suitesparse([str(prefix)])
    assert lib == str(prefix / "lib64")


def test_none_when_no_header(build_cfg, tmp_path):
    prefix = _make_prefix(tmp_path / "usr", header=False)
    assert build_cfg._find_system_suitesparse([str(prefix)]) is None


def test_none_when_header_but_no_lib_dir(build_cfg, tmp_path):
    root = tmp_path / "usr"
    (root / "include" / "suitesparse").mkdir(parents=True)
    (root / "include" / "suitesparse" / "klu.h").write_text("/* stub */")
    # No lib/ or lib64/ — better to fall through to the bootstrap than to emit
    # a link command pointing at a directory that does not exist.
    assert build_cfg._find_system_suitesparse([str(root)]) is None


def test_none_for_missing_prefixes(build_cfg, tmp_path):
    assert build_cfg._find_system_suitesparse([str(tmp_path / "nope")]) is None


def test_system_prefixes_covers_both_homebrew_layouts(build_cfg):
    """Apple Silicon (/opt/homebrew) and Intel (/usr/local) must both be tried."""
    prefixes = build_cfg._system_prefixes()
    assert "/opt/homebrew" in prefixes
    assert "/usr/local" in prefixes
    assert "/usr" in prefixes
