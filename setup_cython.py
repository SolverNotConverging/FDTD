"""Build native FDTD runtimes and optional curl kernels in place."""

import os
from pathlib import Path
import sys

import numpy as np
from Cython.Build import cythonize
from setuptools import Extension, find_packages, setup


ROOT = Path(__file__).resolve().parent

# Apple Clang needs a separately installed OpenMP runtime. Keep its default
# build serial and allow explicit opt-in with a configured OpenMP compiler.
openmp = os.environ.get("DGTD_OPENMP", "0" if sys.platform == "darwin" else "1") != "0"
omp_flags = (["/openmp"] if sys.platform == "win32" else ["-fopenmp"]) if openmp else []

extensions = [
    Extension("DGTD_common._kernel", [str(ROOT / "DGTD_common/cython_kernel.pyx")],
              language="c++", extra_compile_args=([] if sys.platform == "win32" else ["-std=c++14"]) + omp_flags,
              extra_link_args=[] if sys.platform == "win32" else omp_flags,
              include_dirs=[str(ROOT / "DGTD_common")],
              depends=[str(ROOT / "DGTD_common" / name) for name in ("maxwell.h", "cpu.h")]),
    Extension("FDTD_common._compiled_2d", [str(ROOT / "FDTD_common/compiled_2d.pyx")],
              include_dirs=[np.get_include()],
              libraries=[] if sys.platform == 'win32' else ['dl']),
    Extension("FDTD_1D._cython_kernel_1d", [str(ROOT / "FDTD_1D" / "cython_kernel_1d.pyx")],
              include_dirs=[np.get_include()]),
    Extension("FDTD_2D_Ez._cython_kernel_ez", [str(ROOT / "FDTD_2D_Ez/cython_kernel_ez.pyx")],
              include_dirs=[np.get_include()]),
    Extension("FDTD_2D_Hz._cython_kernel_hz", [str(ROOT / "FDTD_2D_Hz/cython_kernel_hz.pyx")],
              include_dirs=[np.get_include()]),
    Extension("FDTD_2D_GR._cython_kernel_gr", [str(ROOT / "FDTD_2D_GR/cython_kernel_gr.pyx")],
              include_dirs=[np.get_include()]),
    Extension("FDTD_3D._cython_kernel_3d", [str(ROOT / "FDTD_3D" / "cython_kernel_3d.pyx")],
              include_dirs=[np.get_include()]),
]

setup(
    name="fdtd-cython-kernels",
    version="0.3.0",
    packages=find_packages(include=["FDTD_1D*", "FDTD_2D_Ez*", "FDTD_2D_Hz*", "FDTD_2D_GR*", "FDTD_3D*", "FDTD_common*", "DGTD*"]),
    package_data={"DGTD_common": ["maxwell.h", "cpu.h", "kernels.cu"]},
    ext_modules=cythonize(extensions, language_level=3,
                          build_dir=str(ROOT / "build" / "cython")),
)
