"""Emulated float64 matrix products on NVIDIA GPUs, through cuBLAS.

Consumer NVIDIA GPUs (GeForce, and most workstation cards) run float64 arithmetic at
1/64 of the float32 rate. Since CUDA 13.0 Update 2, cuBLAS can instead emulate a
float64 matrix product (the Ozaki scheme): the operands are split into integer slices,
the slices are multiplied exactly on the integer tensor cores and the result is
reassembled. By default cuBLAS chooses the number of slices of each product from its
operands so that the result is as accurate as native float64, and handles infinities
and NaNs; it also falls back to the native product where emulation would not pay.

Measured with CuPy 14.2 (complex128 products of 4096 x 4096 matrices): 0.80 against
14.8 TFLOP/s on an RTX 5080, 1.22 against 11.5 TFLOP/s on an RTX 4090, with relative
errors of 7e-16 against the host's float64 BLAS (3e-15 for the native products). On
the RTX 5080 a float64 PRISM scan (1549 plane waves, 11881 positions) took 1.3 s
instead of 5.7 s, and the Bloch band solver 4.6 s instead of 7.9 s for 8811 beams
(1.3 times faster for 5127 beams, the same for 2713), with the same results to
2e-15 (PRISM) and 5e-13 (Bloch waves; the eigendecomposition differs by as much).

cuBLAS takes the workspace of an emulated product, a few times the size of its
operands, from the free GPU memory for the duration of the product only, and uses
the native product where it does not fit: emulation can make a computation faster,
never make it run out of memory.

Only the matrix products of cuBLAS change: FFTs, elementwise work and the
eigendecompositions of cuSOLVER do not. The configuration key
``cupy.emulate-float64`` chooses:

- ``auto`` (the default): turn emulation on where cuBLAS has it, and let cuBLAS decide
  per product whether to emulate it (its "performant" strategy, or the strategy of the
  ``CUBLAS_EMULATION_STRATEGY`` environment variable), except where abTEM measured
  better (the band solver from 2000 beams, whose rank-128 updates cuBLAS would leave
  native);
- ``true``: emulate every float64 product ("eager"), and raise if cuBLAS cannot;
- ``false``: native float64 products, as before.

The mode is set on CuPy's cuBLAS handle of the calling thread around abTEM's own
matrix products (:func:`emulated_float64_products`) and restored afterwards, so other
code using CuPy in the same process is not affected.
"""

from __future__ import annotations

import contextlib
import ctypes
import functools
import os
import sys

from abtem.core.backend import cp
from abtem.core.config import get as _config_get

# cublasMath_t (a bit field) and cudaEmulationStrategy_t of cublas_api.h and
# library_types.h
_FP64_EMULATED_FIXEDPOINT_MATH = 8
_STRATEGY_DEFAULT = 0
_STRATEGY_EAGER = 2

_SETTINGS = {"auto": "auto", "true": True, "false": False}


def emulation_setting() -> bool | str:
    """The value of ``cupy.emulate-float64``: True, False or 'auto'."""
    value = _config_get("cupy.emulate-float64", "auto")
    if isinstance(value, str):
        key = value.strip().lower()
        if key not in _SETTINGS:
            raise ValueError(
                f"cupy.emulate-float64 must be 'auto', true or false, not {value!r}"
            )
        return _SETTINGS[key]
    if value is None:
        return "auto"
    return bool(value)


@functools.cache
def _library():
    """The emulation functions of the cuBLAS that CuPy loaded, or None when that
    cuBLAS has none (before CUDA 13.0 Update 2)."""
    if cp is None:
        return None
    # The library is loaded by the first handle; a name opens it again without
    # loading another copy.
    cp.cuda.device.get_cublas_handle()
    major = cp.cuda.runtime.runtimeGetVersion() // 1000
    if sys.platform == "win32":
        names, mode = [f"cublas64_{major}.dll"], 0
    else:
        names = [f"libcublas.so.{major}", "libcublas.so"]
        mode = getattr(os, "RTLD_NOLOAD", 0) | getattr(os, "RTLD_LAZY", 1)
    for name in names:
        try:
            lib = ctypes.CDLL(name, mode=mode)
            set_strategy = lib.cublasSetEmulationStrategy
            get_strategy = lib.cublasGetEmulationStrategy
        except (OSError, AttributeError):
            continue
        set_strategy.argtypes = [ctypes.c_void_p, ctypes.c_int]
        set_strategy.restype = ctypes.c_int
        get_strategy.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
        get_strategy.restype = ctypes.c_int
        return set_strategy, get_strategy
    return None


def float64_products_are_emulated(xp) -> bool:
    """Whether float64 matrix products of arrays of the module ``xp`` run emulated
    inside :func:`emulated_float64_products` (with 'auto', where cuBLAS chooses to)."""
    if cp is None or xp is not cp:
        return False
    setting = emulation_setting()
    if setting is False:
        return False
    if _library() is None:
        if setting is True:
            raise RuntimeError(
                "cupy.emulate-float64 is true, but the cuBLAS that CuPy uses cannot "
                "emulate float64 matrix products: that needs CUDA 13.0 Update 2 or "
                "later. Set it to 'auto' or false."
            )
        return False
    return True


@contextlib.contextmanager
def emulated_float64_products(xp, eager: bool = False):
    """Run the float64 (and complex128) matrix products of CuPy arrays inside the
    block emulated on the tensor cores, as ``cupy.emulate-float64`` says.

    Does nothing for NumPy arrays, with the key false, or with 'auto' where cuBLAS
    cannot emulate. The cuBLAS handle of the calling thread is restored on exit, also
    when the block was entered with it already set (nested blocks).

    Parameters
    ----------
    xp : module
        The array module of the products' operands.
    eager : bool
        With 'auto', emulate every product instead of leaving the choice to cuBLAS:
        for products measured to be faster emulated that cuBLAS would not emulate.
    """
    if not float64_products_are_emulated(xp):
        yield
        return
    from cupy_backends.cuda.libs import cublas  # type: ignore

    set_strategy, get_strategy = _library()
    handle = cp.cuda.device.get_cublas_handle()
    mode = cublas.getMathMode(handle)
    strategy = ctypes.c_int()
    _check(get_strategy(handle, ctypes.byref(strategy)))
    eager = eager or emulation_setting() is True
    cublas.setMathMode(handle, mode | _FP64_EMULATED_FIXEDPOINT_MATH)
    _check(set_strategy(handle, _STRATEGY_EAGER if eager else _STRATEGY_DEFAULT))
    try:
        yield
    finally:
        cublas.setMathMode(handle, mode)
        _check(set_strategy(handle, strategy.value))


def _check(status: int) -> None:
    if status != 0:
        raise RuntimeError(f"cuBLAS emulation setting failed with status {status}")
