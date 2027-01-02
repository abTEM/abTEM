"""Module for handling Fourier transforms and convolution in abTEM."""

import contextlib
import math
import threading
import warnings
from itertools import product as _product
from typing import Optional, Tuple, TypeVar, overload

import dask.array as da
import numpy as np
from dask.array.core import broadcast_chunks
from threadpoolctl import threadpool_limits  # type: ignore

from abtem.core import backend, config
from abtem.core.backend import check_cupy_is_installed, cp, get_array_module
from abtem.core.complex import complex_exponential
from abtem.core.grid import spatial_frequencies
from abtem.core.utils import get_dtype

# Why an FFT library could not be imported, chained into the error raised when
# it is used.
_import_errors: dict[str, ImportError] = {}

try:
    import pyfftw  # type: ignore
except ImportError as error:
    pyfftw = None
    _import_errors["pyfftw"] = error

try:
    import mkl_fft  # type: ignore
except ImportError as error:
    mkl_fft = None
    _import_errors["mkl_fft"] = error


# Deliberately NOT scipy.fft.next_fast_len's set: scipy targets pocketfft,
# whose kernels go up to radix 11, so next_fast_len returns 11-smooth lengths
# (next_fast_len(121) == 121 == 11**2). cuFFT documents optimized kernels only
# for sizes of the form 2^a * 3^b * 5^c * 7^d, so a factor-11 length falls off
# exactly the GPU fast path this module exists to protect. {2, 3, 5, 7} is the
# intersection guaranteed fast on every backend abTEM uses (FFTW, pocketfft,
# MKL, cuFFT, hipFFT).
_FAST_FFT_PRIMES = (2, 3, 5, 7)


def is_fast_fft_size(n: int) -> bool:
    """
    Whether an FFT of length ``n`` runs on fast radix kernels.

    FFT libraries only ship optimized kernels for lengths whose prime factors
    are small (2, 3, 5 and 7 are supported everywhere). A length with a larger
    prime factor triggers a generic fallback -- on cuFFT the Bluestein
    algorithm, which pads internally to a power of two, costing several times
    the arithmetic and, on GPU, a workspace of several times the transform
    size.

    Parameters
    ----------
    n : int
        The transform length.

    Returns
    -------
    bool
        True if ``n`` factorizes completely into 2, 3, 5 and 7.
    """
    n = int(n)
    if n < 1:
        return False
    for p in _FAST_FFT_PRIMES:
        while n % p == 0:
            n //= p
    return n == 1


def next_fast_fft_size(n: int) -> int:
    """
    The smallest length >= ``n`` whose prime factors are all in {2, 3, 5, 7}.

    Useful for choosing grid sizes (``gpts``) that avoid the slow
    large-workspace Bluestein fallback on GPU. Stricter than
    ``scipy.fft.next_fast_len``, which returns 11-smooth lengths (fast for
    pocketfft on CPU, but off cuFFT's documented fast path).

    Parameters
    ----------
    n : int
        The minimum transform length.

    Returns
    -------
    int
        The next fast transform length.
    """
    n = max(1, int(n))
    while not is_fast_fft_size(n):
        n += 1
    return n


_warned_slow_fft_shapes: set = set()
# _fft_dispatch runs concurrently in dask worker threads, so the check-then-add
# on the shape set must be atomic or the same shape can warn more than once.
_warned_slow_fft_shapes_lock = threading.Lock()

# Bluestein overhead only matters for large transforms; small odd-sized arrays
# (e.g. interpolated measurements) are not worth a warning.
_SLOW_FFT_WARN_MIN_ELEMENTS = 1024 * 1024


def _transformed_axes(ndim: int, func_name: str, kwargs: dict) -> tuple[int, ...]:
    """
    The axes of an array of `ndim` dimensions that a transform acts on.

    Which axes those are depends on the function -- ``fftn`` transforms all of
    them unless ``axes`` says otherwise, ``fft2`` the trailing two, ``fft`` a
    single one.
    """
    axes = kwargs.get("axes")
    s = kwargs.get("s")

    if axes is None:
        if func_name.endswith("fftn"):
            # numpy and cupy apply `s` to the TRAILING len(s) axes when no axes
            # are given, so deriving the axes from the array rank alone would
            # pair `s` with the wrong ones.
            count = len(s) if s is not None else ndim
            axes = tuple(range(ndim - count, ndim))
        elif func_name.endswith("fft2"):
            axes = (-2, -1)
        else:
            axes = (kwargs.get("axis", -1),)

    # Drop axes the array does not have. cupy's fft2 quietly reduces the axes
    # for arrays of fewer than two dimensions, and this runs ahead of every GPU
    # transform: raising here would break a transform that would otherwise
    # succeed, rather than merely skipping a diagnostic.
    return tuple(axis for axis in axes if -ndim <= axis < ndim)


def _transform_lengths(shape, func_name: str = "fft2", kwargs=None) -> tuple[int, ...]:
    """
    The array lengths a transform actually acts on.

    Only the transformed axes matter for the Bluestein fallback: batch axes are
    looped over, whatever their length. Reading the trailing two axes
    unconditionally would misreport every non-2D transform.
    """
    kwargs = kwargs or {}
    # An explicit `s` overrides the array lengths (None entries keep theirs).
    s = kwargs.get("s")
    axes = _transformed_axes(len(shape), func_name, kwargs)

    lengths = []
    for i, axis in enumerate(axes):
        length = shape[axis]
        if s is not None and i < len(s) and s[i] is not None:
            length = s[i]
        lengths.append(int(length))

    return tuple(lengths)


def _warn_slow_fft_size(shape, func_name: str = "fft2", kwargs=None):
    """Warn once per large transform whose transformed lengths force Bluestein."""
    lengths = _transform_lengths(shape, func_name, kwargs)

    if not lengths:
        return

    # Test cheaply first, and record only shapes that actually warn: the
    # memo then holds at most one entry per warning ever emitted, and a run
    # whose grid is fast never touches the lock on the FFT hot path.
    if math.prod(lengths) < _SLOW_FFT_WARN_MIN_ELEMENTS:
        return
    if all(is_fast_fft_size(n) for n in lengths):
        return

    with _warned_slow_fft_shapes_lock:
        if lengths in _warned_slow_fft_shapes:
            return
        _warned_slow_fft_shapes.add(lengths)

    shown = " x ".join(str(n) for n in lengths)
    suggestion = " x ".join(str(next_fast_fft_size(n)) for n in lengths)
    # Only a 2D transform of the trailing axes is the wave-function grid the
    # user sets with gpts; for anything else (e.g. the 3D structure-factor
    # grid, which follows from g_max and the cell) that advice would be wrong.
    remedy = (
        ", e.g. by setting gpts explicitly, or -- if this grid was derived from "
        "a numeric sampling -- with "
        "abtem.config.set({'grid.round-to-fast-fft': True})"
        if len(lengths) == 2 and len(shape) >= 2 and tuple(shape[-2:]) == lengths
        else ""
    )
    warnings.warn(
        f"FFT size {shown} contains prime factors larger than 7; "
        "cuFFT falls back to the Bluestein algorithm, which is several times "
        "slower and allocates a workspace of several times the array size. "
        f"Consider adjusting the transformed grid to {suggestion}{remedy}.",
        UserWarning,
    )


class SlowFFTSizeWarning(UserWarning):
    """A transform runs on a length the device is markedly slower at, where a
    nearby length would be faster.

    abTEM chooses the same grids on every device; this tells the user when the
    device at hand would prefer another one (see :func:`metal_fft_advice` and
    :func:`emulated_fft_advice`).
    """


# Metal's FFT (float32, the 'mps' device) runs powers of two 2-4x faster per
# pixel than any other fast length, 0.38 against 0.72-1.5 ns/pixel on Apple M2,
# and lengths with a prime factor above 7 slower still (a 272^2 grid, 2^4 * 17,
# ran no faster than the CPU). Relative costs per pixel, for the advice below.
_METAL_COST_FAST = 2.5
_METAL_COST_SLOW = 10.0

# Smaller transforms are dominated by launch overheads; a different grid would
# not help enough to be worth a warning.
_METAL_WARN_MIN_ELEMENTS = 256 * 256

# The emulated float64 FFT (abtem.core._double_float) takes two passes, and is
# about twice as slow per pixel, on lines longer than one threadgroup holds.
_EMULATED_MAX_LINE = 2048


def _next_power_of_two(n: int) -> int:
    return 1 << (max(1, int(n)) - 1).bit_length()


def _metal_cost(lengths) -> float:
    def per_pixel(n):
        if n & (n - 1) == 0:
            return 1.0
        return _METAL_COST_FAST if is_fast_fft_size(n) else _METAL_COST_SLOW

    return math.prod(lengths) * max(per_pixel(n) for n in lengths)


def metal_fft_advice(lengths) -> Optional[tuple[int, ...]]:
    """
    A grid at least as fine that Metal's float32 FFT transforms faster, or None.

    A power of two is much faster per pixel than any other length, so it can win
    despite its extra pixels; for a 360 x 360 grid 512 x 512 does, for 300 x 300
    it does not.

    Parameters
    ----------
    lengths : tuple of int
        The transformed lengths.
    """
    lengths = tuple(int(n) for n in lengths)
    candidates = [
        tuple(_next_power_of_two(n) for n in lengths),
        tuple(next_fast_fft_size(n) for n in lengths),
    ]
    best = min(candidates, key=_metal_cost)
    return best if _metal_cost(best) < _metal_cost(lengths) else None


def _next_fast_without_seven(n: int) -> int:
    n = next_fast_fft_size(n)
    while n % 7 == 0:
        n = next_fast_fft_size(n + 1)
    return n


def emulated_fft_advice(lengths) -> Optional[str]:
    """
    What makes the emulated float64 FFT (``torch.emulate-float64``) markedly
    slower on these lengths, and the remedy, or None.

    Its radix-7 passes cost 1.3-3.6x more per pixel than lengths with factors 2,
    3 and 5 only, and lines longer than 2048 points take two passes. Powers of two
    are no faster than other lengths here.

    Parameters
    ----------
    lengths : tuple of int
        The transformed lengths.
    """
    lengths = tuple(int(n) for n in lengths)
    if any(n > _EMULATED_MAX_LINE for n in lengths):
        return (
            f"lines longer than {_EMULATED_MAX_LINE} points take two passes and "
            "are about twice as slow per pixel; a grid of at most "
            f"{_EMULATED_MAX_LINE} points per side, or the CPU, is faster"
        )
    if any(n % 7 == 0 for n in lengths):
        suggestion = " x ".join(str(_next_fast_without_seven(n)) for n in lengths)
        return (
            "a factor 7 makes the transform 1.3-3.6x slower per pixel; "
            f"{suggestion}, without one, is faster"
        )
    return None


def _warn_once(key, message: str) -> None:
    with _warned_slow_fft_shapes_lock:
        if key in _warned_slow_fft_shapes:
            return
        _warned_slow_fft_shapes.add(key)
    warnings.warn(message, SlowFFTSizeWarning)


def _warn_slow_metal_fft_size(shape, func_name: str = "fft2", kwargs=None):
    """Warn once per large Metal transform that another grid would speed up."""
    lengths = _transform_lengths(shape, func_name, kwargs)
    if not lengths or math.prod(lengths) < _METAL_WARN_MIN_ELEMENTS:
        return
    if all(n & (n - 1) == 0 for n in lengths):
        return
    advice = metal_fft_advice(lengths)
    if advice is None:
        return
    shown = " x ".join(str(n) for n in lengths)
    _warn_once(
        ("metal", lengths),
        f"FFT size {shown} is slow on Metal, whose FFT runs powers of two 2-4x "
        f"faster per pixel: a {' x '.join(str(n) for n in advice)} grid would be "
        "faster despite its extra pixels. Consider setting gpts explicitly.",
    )


def warn_if_slow_emulated_fft(lengths) -> None:
    """Warn once per grid that the emulated float64 FFT is markedly slow on."""
    lengths = tuple(int(n) for n in lengths)
    if math.prod(lengths) < _METAL_WARN_MIN_ELEMENTS:
        return
    advice = emulated_fft_advice(lengths)
    if advice is None:
        return
    shown = " x ".join(str(n) for n in lengths)
    _warn_once(
        ("emulated", lengths),
        f"FFT size {shown} is slow in the emulated float64 on Metal "
        f"(torch.emulate-float64): {advice}. Consider setting gpts explicitly.",
    )


def warn_if_slow_gpu_fft(x, func_name: str = "fft2", **kwargs):
    """
    Emit the slow-FFT diagnostic for a transform run outside ``_fft_dispatch``.

    A few transforms call ``xp.fft`` directly rather than through the wrappers
    in this module -- ``structure_factor_to_potential`` does, because the FFTW
    backend here only ever transforms the trailing two axes and would silently
    turn its 3D transform into a 2D one. They still deserve the diagnostic, so
    they can call this alongside. Only GPU arrays are considered: the Bluestein
    workspace this warns about is a cuFFT concern.
    """
    if cp is not None and isinstance(x, cp.ndarray):
        _warn_slow_fft_size(x.shape, func_name, kwargs)


def _raise_fft_lib_not_present(lib_name: str):
    raise RuntimeError(
        f"FFT library {lib_name} could not be imported. Install this package or change"
        " the FFT library in your configuration."
    ) from _import_errors.get(lib_name)


def _fft_name_to_fftw_direction(name: str) -> str:
    if name[0] == "i":
        direction = "FFTW_BACKWARD"
    else:
        direction = "FFTW_FORWARD"
    return direction


def _fftw_aligned_copy(array: np.ndarray) -> np.ndarray:
    """A C-contiguous copy of ``array`` aligned for FFTW's SIMD codelets."""
    copy = pyfftw.empty_aligned(array.shape, dtype=array.dtype)
    copy[...] = array
    return copy


def _fftw_aligned(array: np.ndarray) -> np.ndarray:
    """
    ``array`` in the one layout the FFTW plans in this module are made for.

    pyfftw quietly adds ``FFTW_UNALIGNED`` to a plan whose buffer is not
    ``pyfftw.simd_alignment``-aligned, and an unaligned plan selects different
    codelets that round differently (~1e-7 relative, the order of float32
    epsilon). That alignment is 32 bytes on x86 while malloc only guarantees 16,
    so planning for whatever buffer arrives would make the result depend on
    where malloc happened to place it. Every buffer is instead brought to an
    aligned, C-contiguous layout -- by copying when it is not in it already,
    which changes no arithmetic -- so that it always gets the same plan. The
    layout is the strides of a C-ordered buffer of the same shape (an axis of
    length 0 counts as 1, as for ``pyfftw.zeros_aligned``), which the plans are
    made for and ``update_arrays`` requires: NumPy's ``c_contiguous`` flag
    ignores the strides along axes of length 0 or 1, which an empty array or
    ``x[None]`` can have otherwise.

    A copy is a new buffer, so a caller passing ``overwrite_x=True`` must use the
    returned result rather than expect its own array to hold it.
    """

    c_strides = tuple(
        array.itemsize * math.prod(max(n, 1) for n in array.shape[axis + 1 :])
        for axis in range(array.ndim)
    )
    if array.strides == c_strides and pyfftw.is_byte_aligned(array):
        return array
    return _fftw_aligned_copy(array)


def _new_fftw_object(
    array: np.ndarray,
    name: str,
    flags: tuple[str, ...] = (),
    axes: tuple[int, ...] = (-2, -1),
):
    # Planning overwrites the buffer, hence the scratch array. It must be laid out
    # like `array` and as aligned (see `_fftw_aligned`), both for
    # `update_arrays` to accept `array` and for the wisdom it leaves behind to be
    # the wisdom for `array`'s plan.
    dummy = pyfftw.zeros_aligned(array.shape, dtype=array.dtype)

    direction = _fft_name_to_fftw_direction(name)

    fftw_object = pyfftw.FFTW(
        dummy,
        dummy,
        axes=axes,
        direction=direction,
        threads=config.get("fftw.threads"),
        flags=(config.get("fftw.planning_effort"),) + flags,
        planning_timelimit=config.get("fftw.planning_timelimit"),
    )

    fftw_object.update_arrays(array, array)

    return fftw_object


def _fftw_plan_config() -> tuple:
    """
    The configuration ``_new_fftw_object`` bakes into a plan.

    Part of the plan cache key. abTEM's config is meant to be changed at runtime
    inside a ``config.set`` block, and every call re-read these before the plans
    were cached, so a plan built under one configuration must not be reused
    under another -- a user who asks for more threads would otherwise keep
    getting plans made for the old count.
    """
    return (
        config.get("fftw.threads"),
        config.get("fftw.planning_effort"),
        config.get("fftw.planning_timelimit"),
    )


class CachedFFTWConvolution:
    """
    Convolve an array with a kernel, reusing the pyfftw plan pair across calls.

    Creating a plan costs a noticeable fraction of executing one -- it also
    allocates and zeroes a scratch array the size of the input -- so the pair is
    kept between calls rather than rebuilt on each one.

    A plan is tied to one buffer *layout*: ``update_arrays`` rejects an array
    whose dtype, shape or strides differ from the array the plan was made for,
    so those make up the cache key, together with the configuration the plan was
    built under. It is equally tied to one specific *buffer*, which on a cache
    hit is the previous call's array, so the cached plans are re-pointed at the
    current array on every call and not only when they are built.

    The plans are always built for an aligned, C-contiguous buffer, and the
    input is brought to that layout by ``_fftw_aligned`` rather than planned for
    as it is: an ``FFTW_UNALIGNED`` plan rounds differently, so the result would
    otherwise depend on where the buffer happened to land -- two runs differing
    only in chunking would then disagree.

    The cache is thread-local. Dask's threaded scheduler can drive a single
    shared propagator from several worker threads at once, and because a plan
    points at exactly one buffer, sharing one pair between threads would make
    concurrent calls transform each other's arrays.
    """

    def __init__(self):
        self._local = threading.local()

    def __getstate__(self) -> dict:
        # threading.local is not picklable, and a plan cache built on one
        # process/thread is not valid on another -- drop it rather than the
        # object as a whole failing to pickle. FreeSpacePropagator's documented
        # `propagator=` reuse argument invites sending an unused instance to
        # a dask.distributed worker before it has cached anything.
        state = self.__dict__.copy()
        del state["_local"]
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        self._local = threading.local()

    def _get_fftw_objects(self, array: np.ndarray) -> dict[str, "pyfftw.FFTW"]:
        key = (array.shape, array.dtype, array.strides, _fftw_plan_config())

        cached = getattr(self._local, "cached", None)
        if cached is not None and cached[0] == key:
            return cached[1]

        fftw_objects = {
            name: _new_fftw_object(array, name=name) for name in ("ifft2", "fft2")
        }
        self._local.cached = (key, fftw_objects)
        return fftw_objects

    def __call__(
        self, array: np.ndarray, kernel: np.ndarray, overwrite_x: bool
    ) -> np.ndarray:
        array = _fftw_aligned(array) if overwrite_x else _fftw_aligned_copy(array)

        fftw_objects = self._get_fftw_objects(array)

        # A cache hit returns plans still bound to an earlier call's buffer,
        # so they must be re-pointed even though nothing was rebuilt.
        for fftw_object in fftw_objects.values():
            fftw_object.update_arrays(array, array)

        array = fftw_objects["fft2"]()
        array *= kernel
        array = fftw_objects["ifft2"]()
        return array


def get_fftw_object(
    array: np.ndarray,
    name: str,
    allow_new_wisdom: bool = True,
    overwrite_x: bool = False,
    axes: tuple[int, ...] = (-2, -1),
):
    """
    Get an in-place pyfftw object for a given array and a given FFT function.
    The plan is made from FFTW wisdom, which is created and kept the first time a
    layout is seen.

    The object transforms ``array`` itself if it is aligned and C-contiguous, and
    otherwise an aligned copy of it (see ``_fftw_aligned``), so the result must be
    taken from calling the object, not read back from ``array``.

    Parameters
    ----------
    array : numpy.ndarray
        Array to create the FFT object for.
    name : str
        Name of the FFT function.
    allow_new_wisdom : bool, optional
        Allow new wisdom to be created.
    overwrite_x : bool, optional
        Allow the input array to be overwritten.
    axes : tuple of int, optional
        Axes over which to compute the FFT.

    Returns
    -------
    pyfftw.FFTW
        FFTW object.
    """
    array = _fftw_aligned(array)

    direction = _fft_name_to_fftw_direction(name)

    flags: tuple[str, ...] = (config.get("fftw.planning_effort"),)
    if overwrite_x:
        flags += ("FFTW_DESTROY_INPUT",)

    try:
        fftw = pyfftw.FFTW(
            array,
            array,
            axes=axes,
            direction=direction,
            threads=config.get("fftw.threads"),
            flags=flags + ("FFTW_WISDOM_ONLY",),
        )
    except RuntimeError as e:
        if str(e) != "No FFTW wisdom is known for this plan.":
            raise

        if not allow_new_wisdom and config.get("fftw.allow_fallback"):
            return getattr(pyfftw.builders, name)(array, axes=axes)

        elif not allow_new_wisdom:
            raise

        _new_fftw_object(array, name, flags=flags, axes=axes)

        return get_fftw_object(
            array, name, allow_new_wisdom=False, overwrite_x=overwrite_x, axes=axes
        )

    return fftw


def _mkl_fft_dispatch(
    x: np.ndarray, func_name: str, overwrite_x: bool, **kwargs
) -> np.ndarray:
    if mkl_fft is None:
        _raise_fft_lib_not_present("mkl_fft")

    with threadpool_limits(limits=config.get("mkl.threads")):
        # `overwrite_x` only allows the input to be overwritten; mkl_fft does not take
        # it since version 2.1.
        return getattr(mkl_fft, func_name)(x, **kwargs)


def _fftw_dispatch(
    x: np.ndarray, func_name: str, overwrite_x: bool, **kwargs
) -> np.ndarray:
    if pyfftw is None:
        _raise_fft_lib_not_present("pyfftw")

    if not overwrite_x:
        # the copy is made aligned, so `get_fftw_object` need not copy again
        x = _fftw_aligned_copy(x)

    return get_fftw_object(x, func_name, overwrite_x=overwrite_x, **kwargs)()


U = TypeVar("U", np.ndarray, da.core.Array)

# Cache the parsed cuFFT cache limit + the config value it was derived from.
# Revalidated on every GPU FFT dispatch without reparsing when the config is
# unchanged (the common case in a hot loop). CuPy's plan cache is per thread
# (and per device), so the applied state must be thread-local as well: a
# process-global slot would configure only the first dispatching thread and
# leave every other dask worker thread's cache at CuPy's defaults.
_CUFFT_CACHE_STATE = threading.local()


def _reset_cufft_cache_state():
    """Forget the applied plan-cache state for the calling thread (tests)."""
    for attr in ("token", "limit"):
        try:
            delattr(_CUFFT_CACHE_STATE, attr)
        except AttributeError:
            pass


def _parse_cufft_cache_entries() -> int:
    """The configured plan-cache entry count, or 0 to leave the count alone.

    Invalid values must not raise: this runs ahead of every GPU FFT, and an
    exception here (e.g. ``int(None)``) would fail every dispatch. null and
    non-positive values mean "do not touch the entry count", mirroring how a
    user opts out of the sibling ``fft-cache-size`` bound.
    """
    raw = config.get("cupy.fft-cache-entries", 64)
    try:
        entries = int(raw)
    except (TypeError, ValueError):
        return 0
    return entries if entries > 0 else 0


def _configure_cufft_cache():
    """Apply ``cupy.fft-cache-size`` from the abTEM config to the cuFFT plan cache.

    Called on every GPU FFT dispatch so that runtime config changes take effect.
    The config value is a memory limit on the total workspace held by cached plans:

    * ``0 MB``     — disable plan caching entirely (plans destroyed after each
                     call, workspace freed immediately).  Use when VRAM is very
                     tight; trades a small per-FFT planning overhead for zero
                     persistent workspace.
    * positive     — allow up to N bytes of cached workspace (``set_memsize``).
                     Plans are reused for repeated same-shape transforms but the
                     total persistent workspace is bounded.
    * ``-1``       — unlimited (CuPy default, plans cached indefinitely).
    * ``auto``     — 25 % of the device's total memory, resolved per device.

    The abTEM default is ``auto``. The bound must scale with the card: batch
    auto-sizing targets ~8 % of VRAM per batch and the live plan workspace is
    ~1x the batch bytes on fast-radix shapes (~2x on Bluestein shapes), so the
    live working set of a production scan is ~10-17 % of VRAM on any card — a
    fixed byte bound either evicts live plans on large cards (a flat 2 GB was
    measured to cost ~7 % on a 40 GB A100) or is needlessly tight on small
    ones. 25 % clears the live set with margin, while still capping the stale
    workspace an unlimited cache accumulates across the distinct batch shapes
    of successive computations. The limit is a ceiling, not a reservation —
    unused headroom costs no memory.
    """
    raw = config.get("cupy.fft-cache-size", "auto")

    # The plan cache and the resolved "auto" limit are per device, so the
    # applied state is keyed on the current device as well as the raw value.
    device = cp.cuda.Device()
    entries = _parse_cufft_cache_entries()
    applied = getattr(_CUFFT_CACHE_STATE, "token", None)
    if applied is not None and applied == (raw, entries, device.id):
        return

    if raw is None:
        limit = -1  # null = no bound, matching the sibling keys' convention
    elif raw == "auto":
        limit = device.mem_info[1] // 4
    elif isinstance(raw, str):
        from dask.utils import parse_bytes
        limit = parse_bytes(raw)
    else:
        limit = int(raw)

    cache = cp.fft.config.get_plan_cache()
    if limit == 0:
        cache.set_size(0)       # disable caching entirely
    else:
        # CuPy keeps at most 16 plans by default. Workloads whose batch
        # dimension varies pass that within a few chunks and then rebuild
        # plans continuously: profiling a core-loss scan, whose scattering
        # batches follow the number of sites passing the threshold, put 30 %
        # of the runtime in _get_cufft_plan_nd, and raising the limit made
        # the same scan 18 % faster with identical results.
        #
        # Raise, never lower: a cache someone tuned larger through CuPy's own
        # API keeps its size (the old code likewise never overrode a live
        # cache, only re-enabled a disabled one). This also re-enables a
        # disabled cache, whose size is 0.
        if entries and cache.get_size() < entries:
            cache.set_size(entries)
        elif not entries and cache.get_size() == 0:
            cache.set_size(16)  # re-enable a previously disabled cache
        if limit > 0:
            cache.set_memsize(limit)
        else:
            # Explicitly restore "unlimited": an earlier bound (e.g. from the
            # "auto" default) must be undoable at runtime -- the
            # oversized-plan warning recommends exactly this.
            cache.set_memsize(-1)

    _CUFFT_CACHE_STATE.token = (raw, entries, device.id)
    _CUFFT_CACHE_STATE.limit = limit


_warned_plan_cache_bypass = False


def _cupy_fft_with_cache_fallback(func, x, **kwargs):
    """Run a CuPy FFT, bypassing the plan cache for oversized plans.

    A bounded plan cache refuses to admit a single plan larger than its
    memsize bound, and CuPy raises instead of running the transform uncached
    (CUDA only; the ROCm path does not track plan memsize). Retry such calls
    with the cache temporarily disabled: the plan is built, used and
    discarded, costing replanning time per call instead of a crash.
    """
    global _warned_plan_cache_bypass
    try:
        return func(x, **kwargs)
    except RuntimeError as exc:
        if "plan memsize is too large" not in str(exc).lower():
            raise
    cache = cp.fft.config.get_plan_cache()
    size = cache.get_size()
    memsize = cache.get_memsize()
    if not _warned_plan_cache_bypass:
        _warned_plan_cache_bypass = True
        # The exceeded bound is positive in practice (CuPy only raises the
        # too-large error for bounded caches); guard the arithmetic anyway.
        bound = f" of {memsize / 1e9:.1f} GB" if memsize > 0 else ""
        suggested = f"{2 * memsize / 1e9:.0f} GB" if memsize > 0 else "32 GB"
        warnings.warn(
            f"A single cuFFT plan for shape {x.shape} exceeds the plan-cache "
            f"bound{bound}; running the transform uncached, which replans on "
            "every call for this shape. To avoid the replanning cost, either "
            "raise the bound, e.g. abtem.config.set({'cupy.fft-cache-size': "
            f"'{suggested}'"
            "}) (-1 = unlimited), or reduce the wave-function batch size, "
            "e.g. probe.scan(..., max_batch=8). Grid sizes with prime "
            "factors larger than 7 (Bluestein fallback) make plans several "
            "times larger -- an FFT-friendly gpts choice avoids this "
            "entirely."
        )
    cache.set_size(0)
    try:
        return func(x, **kwargs)
    finally:
        cache.set_size(size)
        cache.set_memsize(memsize)


def _fft_dtype(dtype: np.dtype) -> np.dtype:
    """The dtype NumPy's and CuPy's FFTs return for input of the given dtype.

    Half- and single-precision input gives complex64, anything that is not a
    float or a complex number (integers, as in detector images) is transformed
    in double precision and gives complex128.
    """
    if not np.issubdtype(dtype, np.inexact):
        dtype = np.float64
    return np.result_type(dtype, np.complex64)


# The smallest transforms worth the round trip to the GPU in the emulated float64,
# measured on Apple M2: below these the host FFT is faster than the two copies.
# A single 256 x 256 image breaks even (3.1 ms on the host, 2.3 on the GPU), a
# batch of 16 images of 128 x 128 wins (7.9 against 5.3 ms), a single 192 x 192
# or 16 images of 64 x 64 does not.
_EMULATED_FFT_MIN_IMAGE = 128 * 128
_EMULATED_FFT_MIN_TOTAL = 256 * 256


def _emulated_fft_applies(x, kwargs) -> bool:
    """Whether a host transform of ``x`` runs on the GPU in emulated float64.

    That is for float64 and complex128 arrays of at least
    ``_EMULATED_FFT_MIN_IMAGE`` elements per image and ``_EMULATED_FFT_MIN_TOTAL``
    in all, transformed over their last two axes, whose lengths the emulation
    handles, when double precision runs on Metal (``backend.emulates_float64``).
    Everything else, and so every caller that names axes, a shape or a
    normalisation, keeps the host library.
    """
    if kwargs or x.ndim < 2 or x.dtype not in (np.complex128, np.float64):
        return False
    if not backend.emulates_float64():
        return False
    if x.shape[-1] * x.shape[-2] < _EMULATED_FFT_MIN_IMAGE:
        return False
    if x.size < _EMULATED_FFT_MIN_TOTAL:
        return False

    from abtem.core import _double_float

    try:
        _double_float.check_transform(x.shape)
    except ValueError:
        return False
    # Lengths the emulation is markedly slow at stay on the host, where they
    # are as fast as any, rather than warn about a path the user did not choose.
    return emulated_fft_advice(x.shape[-2:]) is None


def _emulated_fft2(x: np.ndarray, inverse: bool) -> np.ndarray:
    """The 2D transform of ``x`` on the GPU, in emulated float64."""
    from abtem.core import _double_float

    return _double_float.to_numpy(
        _double_float.fft2(_double_float.from_numpy(x), inverse=inverse)
    )


def _emulated_fft2_convolve(x: np.ndarray, kernel: np.ndarray):
    """``ifft2(fft2(x) * kernel)`` in one trip to the GPU, or None when the
    emulation does not apply: the kernel is one image, broadcast over ``x``."""
    if (
        not _emulated_fft_applies(x, {})
        or kernel.ndim < 2
        or kernel.shape[:-2] != (1,) * (kernel.ndim - 2)
        or kernel.shape[-2:] != x.shape[-2:]
        or kernel.dtype not in (np.complex128, np.float64)
    ):
        return None

    from abtem.core import _double_float

    factor = _double_float.from_numpy(kernel.reshape(kernel.shape[-2:]))
    spectrum = _double_float.fft2(_double_float.from_numpy(x), post=factor)
    return _double_float.to_numpy(_double_float.fft2(spectrum, inverse=True))


def _fft_dispatch(
    x: U,
    func_name: str,
    overwrite_x: bool = False,
    **kwargs: dict,
) -> U:
    xp = get_array_module(x)

    if isinstance(x, np.ndarray):
        if func_name in ("fft2", "ifft2") and _emulated_fft_applies(x, kwargs):
            return _emulated_fft2(x, inverse=func_name == "ifft2")
        if config.get("fft") == "mkl":
            return _mkl_fft_dispatch(x, func_name, overwrite_x, **kwargs)
        elif config.get("fft") == "fftw":
            return _fftw_dispatch(x, func_name, overwrite_x, **kwargs)
        elif config.get("fft") == "numpy":
            return getattr(np.fft, func_name)(x, **kwargs)
        else:
            raise RuntimeError()

    if isinstance(x, da.core.Array):
        # Each block is transformed on its own, so it must hold the whole of
        # every transformed axis.
        axes = _transformed_axes(x.ndim, func_name, kwargs)
        return da.map_blocks(
            _fft_dispatch,
            x.rechunk({axis: -1 for axis in axes}),
            func_name=func_name,
            overwrite_x=overwrite_x,
            **kwargs,
            meta=xp.array((), dtype=_fft_dtype(x.dtype)),
        )

    if 0 in x.shape and kwargs.get("s") is None:
        # CuPy, and torch 2.14's MKL transforms on the CPU, reject an array
        # with a zero-length axis, a batch axis included. Without `s` the
        # output has the input's shape; with one it is left to the backend.
        # A zero-length transformed axis, which no public call produces, also
        # returns empty here, where NumPy and FFTW raise.
        return xp.empty(x.shape, dtype=_fft_dtype(x.dtype))

    if backend.tp is not None and isinstance(x, backend.TorchNDArray):
        _warn_slow_metal_fft_size(x.shape, func_name, kwargs)
        return getattr(backend.tp.fft, func_name)(x, **kwargs)

    check_cupy_is_installed()  # type: ignore

    if isinstance(x, cp.ndarray):
        _configure_cufft_cache()
        _warn_slow_fft_size(x.shape, func_name, kwargs)
        return _cupy_fft_with_cache_fallback(
            getattr(cp.fft, func_name), x, **kwargs
        )


@overload
def fft2(x: np.ndarray, overwrite_x: bool = False, **kwargs) -> np.ndarray:
    ...


@overload
def fft2(x: da.core.Array, overwrite_x: bool = False, **kwargs) -> da.core.Array:
    ...


def fft2(x: U, overwrite_x: bool = False, **kwargs) -> U:
    """
    Compute the 2-dimensional discrete Fourier Transform.
    Using the FFT library specified in the configuration.
    """
    return _fft_dispatch(x, func_name="fft2", overwrite_x=overwrite_x, **kwargs)


@overload
def ifft2(x: np.ndarray, overwrite_x: bool = False, **kwargs) -> np.ndarray:
    ...


@overload
def ifft2(x: da.core.Array, overwrite_x: bool = False, **kwargs) -> da.core.Array:
    ...


def ifft2(x: U, overwrite_x: bool = False, **kwargs) -> U:
    """
    Compute the 2-dimensional inverse discrete Fourier Transform.
    Using the FFT library specified in the configuration.
    """
    return _fft_dispatch(x, func_name="ifft2", overwrite_x=overwrite_x, **kwargs)


def real_fft2_available(x) -> bool:
    """Whether `rfft2` and `irfft2` can transform `x`, an array of real data.

    The transforms of real data take half the work and memory of the complex ones, but
    only the libraries that have them are used: NumPy (`fft="numpy"`), CuPy and torch
    (CPU and Metal). The plans of pyFFTW and the calls of MKL here are those of the
    complex transforms, and a dask array has no known shape of its half spectrum; they
    keep the complex ones.
    """
    if isinstance(x, np.ndarray):
        return config.get("fft") == "numpy"
    if backend.tp is not None and isinstance(x, backend.TorchNDArray):
        return True
    return cp is not None and isinstance(x, cp.ndarray)


def rfft2(x, **kwargs):
    """
    Compute the 2-dimensional discrete Fourier transform of real data, as the half
    spectrum: the last axis holds the frequencies up to the Nyquist frequency only.
    Use only where `real_fft2_available(x)`.
    """
    if isinstance(x, np.ndarray) and config.get("fft") == "numpy":
        return np.fft.rfft2(x, **kwargs)

    if backend.tp is not None and isinstance(x, backend.TorchNDArray):
        return backend.tp.fft.rfft2(x, **kwargs)

    if cp is not None and isinstance(x, cp.ndarray):
        _configure_cufft_cache()
        _warn_slow_fft_size(x.shape, "rfft2", kwargs)
        return _cupy_fft_with_cache_fallback(cp.fft.rfft2, x, **kwargs)

    raise NotImplementedError("rfft2 needs fft='numpy', a CuPy or a torch array")


def irfft2(x, s, **kwargs):
    """
    Compute the inverse of `rfft2`: real data of the shape `s` from its half spectrum.
    Use only where `real_fft2_available(x)`.
    """
    if isinstance(x, np.ndarray) and config.get("fft") == "numpy":
        return np.fft.irfft2(x, s=s, **kwargs)

    if backend.tp is not None and isinstance(x, backend.TorchNDArray):
        return backend.tp.fft.irfft2(x, s=s, **kwargs)

    if cp is not None and isinstance(x, cp.ndarray):
        _configure_cufft_cache()
        _warn_slow_fft_size(x.shape, "irfft2", dict(kwargs, s=s))
        return _cupy_fft_with_cache_fallback(cp.fft.irfft2, x, s=s, **kwargs)

    raise NotImplementedError("irfft2 needs fft='numpy', a CuPy or a torch array")


def full_spectrum(x, m: int):
    """The whole 2D spectrum of real data with `m` points along the last axis, from
    its half spectrum `x` (the layout of `rfft2`)."""
    xp = get_array_module(x)
    n, half = x.shape
    full = xp.empty((n, m), dtype=x.dtype)
    full[:, :half] = x
    # X(-i, -j) = conj(X(i, j)): the columns m - half, ..., 1 mirrored
    mirrored = x[(-xp.arange(n)) % n]
    full[:, half:] = xp.conj(mirrored[:, xp.arange(m - half, 0, -1)])
    return full


def half_spectrum(x):
    """The half spectrum (the layout of `rfft2`) of the real 2D data `x`, by `rfft2`
    where the FFT library has it and by the complex transform where it has not."""
    if real_fft2_available(x):
        return rfft2(x)
    complex_dtype = get_dtype(complex=True)
    full = fft2(x.astype(complex_dtype), overwrite_x=True)
    # a copy, not a view that would keep the other half alive
    return full[:, : x.shape[1] // 2 + 1].copy()


def real_from_half_spectrum(x, s: tuple[int, int]):
    """The real data of shape `s` with the half spectrum `x`, by `irfft2` where the
    FFT library has it and by the complex inverse transform where it has not."""
    if real_fft2_available(x):
        return irfft2(x, s=tuple(s))
    field = ifft2(full_spectrum(x, s[1]), overwrite_x=True)
    # a copy, not a view that would keep the complex array alive
    return field.real.astype(get_dtype(complex=False))


# --- Shared diffraction-pattern FFT ----------------------------------------
#
# Several radial detectors (AnnularDetector, FlexibleAnnularDetector,
# SegmentedDetector, PixelatedDetector, ...) each derive their measurement
# from ``Waves.diffraction_patterns``, which starts with a 2D FFT of the wave
# function array. When several such detectors are evaluated against the same
# array in one detection pass (once per detector, per site batch, per slice
# in e.g. ``transition_potential_multislice_and_detect``), that FFT would
# otherwise be recomputed once per detector even though the input and
# normalization are identical every time. ``share_diffraction_pattern_fft``
# below lets a caller precompute that FFT once and attach it directly to the
# specific ``Waves`` object it was computed from, for the duration of a
# ``with`` block; the (cheap) crop / intensity / fftshift that turns it into
# a specific detector's diffraction pattern still runs once per call.
#
# Deliberately NOT a cache keyed by array identity: several in-place
# multislice steps (e.g. propagating a wave with ``overwrite_x=True``)
# legitimately reuse the exact same array object across multislice depths
# while overwriting its contents, so identity alone cannot tell "the same
# data" apart from "the same object, now holding different data." Attaching
# the precomputed value as a plain attribute on one specific ``Waves``
# instance sidesteps that: there is nothing to key or invalidate, because a
# read only ever consults *that* object's own attribute, and the attribute
# only exists for the lifetime of the ``with`` block that put it there.
#
#   * No global or thread-local state: the shared value lives on the Waves
#     object itself, so a dask worker thread naturally only ever sees the
#     ``waves``/``scattered_waves`` object local to its own call stack.
#   * A caller not using ``share_diffraction_pattern_fft`` (any standalone
#     ``detector.detect(waves)``, or any code path that hasn't opted in)
#     never sees a ``_shared_diffraction_pattern_fft`` attribute at all, so
#     it is unconditionally identical to the pre-sharing behavior.
#   * The one rule callers must follow: do not mutate ``waves.array`` (e.g.
#     run a multislice step) between entering and exiting the block. A
#     mistake here can only affect reads of *that* object within *that*
#     block -- there is no shared slot it could leak into for some later,
#     unrelated array to read.


@contextlib.contextmanager
def share_diffraction_pattern_fft(waves, normalize: bool, compute):
    """Attach ``compute()`` to ``waves`` as its shared diffraction-pattern FFT
    for the duration of this block, so several detectors evaluated against
    this exact, not-yet-mutated ``waves`` object can each reuse it via
    ``get_shared_diffraction_pattern_fft`` instead of recomputing their own.
    See the module comment above for the full rationale.

    Do not mutate ``waves.array`` (e.g. run a multislice step) while this
    block is active. Safe to nest on the same ``waves`` object: an outer
    block's value (if any) is saved and restored around a nested one,
    rather than a nested block's exit deleting an outer block's value.
    """
    previous = getattr(waves, "_shared_diffraction_pattern_fft", None)
    waves._shared_diffraction_pattern_fft = (normalize, compute())
    try:
        yield
    finally:
        if previous is None:
            del waves._shared_diffraction_pattern_fft
        else:
            waves._shared_diffraction_pattern_fft = previous


def get_shared_diffraction_pattern_fft(waves, normalize: bool, compute):
    """Return ``compute()``, reusing the value attached to ``waves`` by an
    enclosing ``share_diffraction_pattern_fft(waves, normalize, ...)`` if one
    is active and its ``normalize`` matches; otherwise calls ``compute()``
    directly. See the module comment above ``share_diffraction_pattern_fft``.
    """
    shared = getattr(waves, "_shared_diffraction_pattern_fft", None)
    if shared is not None:
        shared_normalize, shared_fft = shared
        if shared_normalize == normalize:
            return shared_fft

    return compute()


@overload
def fftn(x: np.ndarray, overwrite_x: bool = False, **kwargs) -> np.ndarray:
    ...


@overload
def fftn(x: da.core.Array, overwrite_x: bool = False, **kwargs) -> da.core.Array:
    ...


def fftn(x: U, overwrite_x: bool = False, **kwargs) -> U:
    """Compute the n-dimensional discrete Fourier Transform. Using the FFT library
    specified in the configuration."""
    return _fft_dispatch(x, func_name="fftn", overwrite_x=overwrite_x, **kwargs)


@overload
def ifftn(x: np.ndarray, overwrite_x: bool = False, **kwargs) -> np.ndarray:
    ...


@overload
def ifftn(x: da.core.Array, overwrite_x: bool = False, **kwargs) -> da.core.Array:
    ...


def ifftn(x: U, overwrite_x: bool = False, **kwargs) -> U:
    """
    Compute the n-dimensional inverse discrete Fourier Transform.
    Using the FFT library specified in the configuration.
    """
    return _fft_dispatch(x, func_name="ifftn", overwrite_x=overwrite_x, **kwargs)


def _fft2_convolve(x: U, kernel: U, overwrite_x: bool = False) -> U:
    if isinstance(x, np.ndarray) and isinstance(kernel, np.ndarray):
        convolved = _emulated_fft2_convolve(x, kernel)
        if convolved is not None:
            return convolved
    x = fft2(x, overwrite_x=overwrite_x)
    # In place, keeping the dtype of the transform, unless x is the side that
    # broadcasts: the product is then larger than x. Decided from the shapes, as
    # the backends refuse an in-place broadcast with different errors (NumPy and
    # CuPy a ValueError, torch a RuntimeError).
    if tuple(np.broadcast_shapes(tuple(x.shape), tuple(kernel.shape))) == tuple(
        x.shape
    ):
        x *= kernel
    else:
        x = x * kernel
    return ifft2(x, overwrite_x=overwrite_x)


def _chunk_kernel_like(kernel, x: da.core.Array) -> Optional[da.core.Array]:
    """
    The kernel as a dask array chunked like `x` along every axis where both are
    longer than 1, and in one chunk along the axes where either has length 1 or `x`
    has no axis. The axes are aligned from the end, as in NumPy broadcasting.

    None if a kernel axis longer than 1 meets an axis of `x` of unknown length
    (NaN, as after a filtering operation): the blocks of the kernel cannot be
    matched to those of `x` then.
    """
    # Raises the ValueError of the eager product for shapes that do not broadcast;
    # an axis of unknown length is checked when the blocks are computed.
    np.broadcast_shapes(
        tuple(1 if np.isnan(length) else length for length in x.shape), kernel.shape
    )
    offset = x.ndim - kernel.ndim
    chunks = []
    for axis, n in enumerate(kernel.shape):
        x_axis = axis + offset
        if x_axis < 0 or n == 1:
            chunks.append((n,))
        elif np.isnan(x.shape[x_axis]):
            return None
        elif x.shape[x_axis] == 1:
            chunks.append((n,))
        else:
            chunks.append(x.chunks[x_axis])

    if isinstance(kernel, da.core.Array):
        return kernel.rechunk(tuple(chunks))
    # A random name: the default names the array by a hash of its data, which
    # reads the whole kernel on every call.
    return da.from_array(kernel, chunks=tuple(chunks), name=False)


@overload
def fft2_convolve(
    x: np.ndarray, kernel: np.ndarray, overwrite_x: bool = False
) -> np.ndarray:
    ...


@overload
def fft2_convolve(
    x: da.core.Array, kernel: np.ndarray, overwrite_x: bool = False
) -> da.core.Array:
    ...


def fft2_convolve(x: U, kernel: np.ndarray, overwrite_x: bool = False) -> U:
    """
    Compute the 2-dimensional convolution of an array with a kernel.

    Parameters
    ----------
    x : numpy.ndarray or da.core.Array
        Array to convolve.
    kernel : numpy.ndarray
        Convolution kernel.
    overwrite_x : bool, optional
        Overwrite the input array.

    Returns
    -------
    numpy.ndarray or da.core.Array
        Convolved array.
    """
    xp = get_array_module(x)

    if isinstance(x, np.ndarray):
        return _fft2_convolve(x, kernel, overwrite_x)

    if isinstance(x, da.core.Array):
        # The product is taken in place, so the blocks keep the dtype of the transform.
        dtype = _fft_dtype(x.dtype)
        # Each block is convolved on its own, so it must hold the whole grid.
        x = x.rechunk({-2: -1, -1: -1})
        # The kernel goes in as a second dask array, so each block of x meets
        # the matching block of the kernel. Passed whole, it is broadcast
        # against every block, and a kernel axis longer than a block of x
        # would make each block as long as the kernel.
        chunked_kernel = _chunk_kernel_like(kernel, x)
        if chunked_kernel is None:
            # An axis of x of unknown length: the kernel goes in whole, which is
            # right where it fits every block of x along that axis.
            return da.map_blocks(
                _fft2_convolve,
                x,
                kernel=kernel,
                overwrite_x=overwrite_x,
                meta=xp.array((), dtype=dtype),
            )
        chunks = broadcast_chunks(x.chunks, chunked_kernel.chunks)
        if chunks != x.chunks:
            # x is the side that broadcasts, so the product cannot be taken in
            # place and is promoted to the dtype of the kernel, as eagerly.
            dtype = np.result_type(dtype, kernel.dtype)
        return da.map_blocks(
            _fft2_convolve,
            x,
            chunked_kernel,
            overwrite_x=overwrite_x,
            chunks=chunks,
            meta=xp.array((), dtype=dtype),
        )

    if backend.tp is not None and isinstance(x, backend.TorchNDArray):
        return _fft2_convolve(x, kernel, overwrite_x)

    check_cupy_is_installed()  # type: ignore

    if isinstance(x, cp.ndarray):
        return _fft2_convolve(x, kernel, overwrite_x)


def fft_shift_kernel(positions: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """
    Create an array representing one or more phase ramp(s) for shifting another array.

    Parameters
    ----------
    positions : numpy.ndarray
        Array of positions to shift the array to. The last dimension should be the
        number of dimensions to shift.
    shape : tuple
        Shape of the array to shift.

    Returns
    -------
    numpy.ndarray
        Array representing the phase ramp(s).
    """
    xp = get_array_module(positions)

    positions = xp.asarray(positions)

    assert positions.shape[-1] == len(shape)
    dims = positions.shape[-1]
    n = len(positions.shape) - 1
    k = list(spatial_frequencies(shape, (1.0,) * dims, xp=xp))

    for i in range(dims):
        d = list(range(0, n)) + list(range(n, n + dims))
        del d[i + n]
        expanded_positions = xp.expand_dims(
            positions[..., i], tuple(range(n, n + dims))
        )

        k[i] = complex_exponential(
            -2 * np.pi * xp.expand_dims(k[i], tuple(d)) * expanded_positions
        )

    array = k[0]
    for i in range(1, dims):
        array = array * k[i]

    return array


def fft_shift(array: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """
    Shift an array in real space using Fourier space interpolation.

    Parameters
    ----------
    array : numpy.ndarray
        Array to shift.
    positions : numpy.ndarray
        Array of positions to shift the array to. The last dimension should be
        the number of dimensions to shift.

    Returns
    -------
    numpy.ndarray
        Shifted array
    """
    return ifft2(fft2(array) * fft_shift_kernel(positions, array.shape[-2:]))


def _fft_interpolation_masks_1d(n1: int, n2: int) -> tuple[np.ndarray, np.ndarray]:
    mask1 = np.zeros(n1, dtype=bool)
    mask2 = np.zeros(n2, dtype=bool)

    if n2 > n1:
        mask1[:] = True

        if n1 == 1:
            mask2[0] = True
        elif n1 % 2 == 0:
            mask2[: n1 // 2] = True
            mask2[-n1 // 2 :] = True
        else:
            mask2[: n1 // 2 + 1] = True
            mask2[-n1 // 2 + 1 :] = True
    else:
        if n2 == 1:
            mask1[0] = True
        elif n2 % 2 == 0:
            mask1[: n2 // 2] = True
            mask1[-n2 // 2 :] = True
        else:
            mask1[: n2 // 2 + 1] = True
            mask1[-n2 // 2 + 1 :] = True

        mask2[:] = True

    return mask1, mask2


def fft_interpolation_masks(
    shape_in: tuple[int, ...], shape_out: tuple[int, ...]
) -> tuple[np.ndarray, np.ndarray]:
    """
    Create boolean masks for interpolating between two arrays using Fourier space
    interpolation.

    Parameters
    ----------
    shape_in : tuple of int
        Shape of the input array to interpolate from.
    shape_out : tuple of int
        Shape of the output array to interpolate to.

    Returns
    -------
    tuple of numpy.ndarray
        Masks for the input and output arrays.
    """
    mask1_1d = []
    mask2_1d = []

    for i, (n1, n2) in enumerate(zip(shape_in, shape_out)):
        m1, m2 = _fft_interpolation_masks_1d(n1, n2)

        s = [slice(None) if j == i else np.newaxis for j in range(len(shape_in))]

        mask1_1d += [m1[tuple(s)]]
        mask2_1d += [m2[tuple(s)]]

    mask1 = mask1_1d[0]
    for m in mask1_1d[1:]:
        mask1 = mask1 * m

    mask2 = mask2_1d[0]
    for m in mask2_1d[1:]:
        mask2 = mask2 * m

    return mask1, mask2


def _fft_interpolation_slices_1d(n1: int, n2: int) -> list[tuple[slice, slice]]:
    """
    Return ``(in_slice, out_slice)`` pairs giving the low- and high-frequency
    segments to copy from an FFT-shift-free array of size ``n1`` to one of
    size ``n2``.  Produces the same result as
    ``out[mask2] = inp[mask1]`` with masks from
    ``_fft_interpolation_masks_1d`` — but as contiguous slices, so cropping
    maps to a handful of memcpys instead of an advanced-indexing kernel
    over the full array.
    """
    n = min(n1, n2)
    if n == 1:
        return [(slice(0, 1), slice(0, 1))]
    if n % 2 == 0:
        h = n // 2
        t = n // 2
    else:
        h = n // 2 + 1
        t = n // 2
    return [
        (slice(0, h), slice(0, h)),
        (slice(n1 - t, n1), slice(n2 - t, n2)),
    ]


def fft_crop(array: np.ndarray, new_shape: tuple[int, ...], normalize: bool = False):
    """
    Crop an array. It is assumed that the array is centered in Fourier space, this is
    used for real-space interpolation.

    Parameters
    ----------
    array : numpy.ndarray
        Array to crop.
    new_shape : tuple of int
        New shape of the array. If the new shape is smaller than the input array,
        each preceding dimension is treated as a batch dimension.
    normalize : bool, optional
        If True, renormalize the array to conserve the total amplitude.

    Returns
    -------
    numpy.ndarray
        Cropped array.
    """
    xp = get_array_module(array)

    if len(new_shape) < len(array.shape):
        # Not `array.shape[: -len(new_shape)]`: -0 is 0, not "the end", so
        # for `new_shape == ()` that slice was `[:0]`, always empty, rather
        # than `[:len(array.shape)]` -- every dimension is a batch
        # dimension when none are being resized.
        n_batch_dims = len(array.shape) - len(new_shape)
        new_shape = array.shape[:n_batch_dims] + new_shape

    # Build per-dimension slice-pair lists.  Dimensions with equal in/out size
    # (e.g. batch dims) take a single full-slice pair; the rest contribute 1–2
    # (in_slice, out_slice) segments matching the centered-spectrum layout.
    # The cartesian product yields up to 2**D corner copies (D = dims that
    # change) — typically 4 for the 2D FFT case — avoiding both the
    # materialisation of an N-dimensional boolean mask and advanced-indexing
    # kernels that stream the full array once per call.
    slice_pairs: list[list[tuple[slice, slice]]] = []
    for n1, n2 in zip(array.shape, new_shape):
        if n1 == n2:
            slice_pairs.append([(slice(None), slice(None))])
        else:
            slice_pairs.append(_fft_interpolation_slices_1d(n1, n2))

    new_array = xp.zeros(new_shape, dtype=array.dtype)
    for combo in _product(*slice_pairs):
        in_sl = tuple(p[0] for p in combo)
        out_sl = tuple(p[1] for p in combo)
        new_array[out_sl] = array[in_sl]

    if normalize:
        new_array = new_array * np.prod(new_array.shape) / np.prod(array.shape)

    return new_array


def fft_interpolate(
    array: np.ndarray,
    new_shape: Tuple[int, ...],
    normalization: str = "values",
    overwrite_x: bool = False,
):
    """
    Interpolate an array using Fourier space interpolation.

    Parameters
    ----------
    array : numpy.ndarray
        Array to interpolate.
    new_shape : tuple of int
        New shape of the array.
    normalization : str, optional
        Normalization to apply to the array. Can be 'values' or 'amplitude'.
    overwrite_x : bool, optional
        Overwrite the input array.

    Returns
    -------
    numpy.ndarray
        Interpolated array.
    """
    # Not `array.shape[-len(new_shape):]`: the same -0 problem, mirrored --
    # for `new_shape == ()` that slice was `[0:]`, everything, rather than
    # `[len(array.shape):]`, nothing (no axes are being resized).
    n_batch_dims = len(array.shape) - len(new_shape)
    old_size = np.prod(array.shape[n_batch_dims:])

    is_complex = np.iscomplexobj(array)

    array = array.astype(get_dtype(complex=True))

    if len(new_shape) == 2:
        array = fft2(array, overwrite_x=overwrite_x)
        array = fft_crop(array, new_shape)
        array = ifft2(array, overwrite_x=overwrite_x)
    else:
        if len(new_shape) != len(array.shape):
            axes = tuple(range(len(array.shape) - len(new_shape), len(array.shape)))
        else:
            axes = tuple(range(len(array.shape)))

        array = fftn(array, overwrite_x=overwrite_x, axes=axes)
        array = fft_crop(array, new_shape)
        array = ifftn(array, overwrite_x=overwrite_x, axes=axes)

    if not is_complex:
        array = array.real

    if normalization == "values":
        # See the comment above old_size: same -0 fix, same reasoning.
        n_batch_dims = len(array.shape) - len(new_shape)
        array *= np.prod(array.shape[n_batch_dims:]) / old_size
    elif normalization in ("amplitude", "intensity"):
        pass
    else:
        raise ValueError(f"Normalization '{normalization}' not recognized.")

    return array
