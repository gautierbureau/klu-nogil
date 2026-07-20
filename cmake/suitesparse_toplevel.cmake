# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

# Minimal SuiteSparse top-level CMakeLists: AMD + COLAMD + BTF + KLU +
# SuiteSparse_config only.  No BLAS, no CXSparse, no CHOLMOD, no UMFPACK.
#
# Replaces the upstream SuiteSparse CMakeLists.txt when building the vendored
# KLU this package links against (scripts/build_suitesparse.py copies this
# file into the extracted source tree as its CMakeLists.txt).
#
# Adapted from powsybl-math-native's patches/suitesparse.patch (Mozilla
# Public License 2.0 — RTE, 2023).  The key change vs. upstream: BLAS/LAPACK
# detection is stubbed out.  KLU, AMD, COLAMD, BTF, and SuiteSparse_config do
# not use BLAS at all; searching for it only causes failures on manylinux
# containers and bare macOS CI runners.

cmake_minimum_required(VERSION 3.20)
project(SuiteSparse_slim)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/SuiteSparse_config/cmake_modules")

# Stub out BLAS/LAPACK detection before any sub-CMakeLists sees it.
set(SuiteSparse_BLAS_integer "int32_t")
set(BLAS_FOUND true)

add_subdirectory(SuiteSparse_config)
add_library(SuiteSparse::SuiteSparseConfig        ALIAS SuiteSparseConfig)
add_library(SuiteSparse::SuiteSparseConfig_static ALIAS SuiteSparseConfig_static)

add_subdirectory(AMD)
add_library(SuiteSparse::AMD        ALIAS AMD)
add_library(SuiteSparse::AMD_static ALIAS AMD_static)

add_subdirectory(COLAMD)
add_library(SuiteSparse::COLAMD        ALIAS COLAMD)
add_library(SuiteSparse::COLAMD_static ALIAS COLAMD_static)

add_subdirectory(BTF)
add_library(SuiteSparse::BTF        ALIAS BTF)
add_library(SuiteSparse::BTF_static ALIAS BTF_static)

add_subdirectory(KLU)
add_library(SuiteSparse::KLU        ALIAS KLU)
add_library(SuiteSparse::KLU_static ALIAS KLU_static)
