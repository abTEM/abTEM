"""Module for describing abTEM measurement objects."""

from __future__ import annotations

import copy
import functools
import inspect
import itertools
import threading
import warnings
from abc import ABCMeta, abstractmethod
from collections import defaultdict
from functools import lru_cache
from numbers import Number
from types import ModuleType
from typing import (
    TYPE_CHECKING,
    Callable,
    Dict,
    Optional,
    Self,
    Sequence,
    SupportsFloat,
    Type,
    TypeVar,
)

import dask
import dask.array as da
import numpy as np
from ase import Atom
from ase.cell import Cell
from matplotlib.axes import Axes
from numba import jit  # type: ignore

from abtem.array import ArrayObject, _validate_array_items, stack
from abtem.core import backend, config
from abtem.core.axes import (
    AxisMetadata,
    EnergyAxis,
    LinearAxis,
    NonLinearAxis,
    RealSpaceAxis,
    ReciprocalSpaceAxis,
    ScaleAxis,
    ScanAxis,
)
from abtem.core.backend import (
    asnumpy,
    copy_to_device,
    cp,
    get_array_module,
    get_ndimage_module,
    get_scipy_module,
)
from abtem.core.complex import abs2
from abtem.core.energy import energy2wavelength
from abtem.core.fft import _fft_dtype, fft_crop, fft_interpolate
from abtem.core.grid import (
    adjusted_gpts,
    polar_spatial_frequencies,
    spatial_frequencies,
)
from abtem.core.units import get_conversion_factor
from abtem.core.utils import (
    CopyMixin,
    EqualityMixin,
    cos_sin_deg,
    get_dtype,
    is_broadcastable,
    label_to_index,
    number_to_tuple,
    safe_ceiling_int,
    safe_floor_int,
)

# from abtem.distributions import BaseDistribution
from abtem.noise import NoiseTransform, ScanNoiseTransform
from abtem.visualize.artists import LinesArtist
from abtem.visualize.visualizations import Visualization, _validate_axes_types

interpolate_bilinear_cuda: Optional[Callable] = None
sum_run_length_encoded: Optional[Callable] = None
sum_run_length_encoded_cuda: Optional[Callable] = None
if cp is not None:
    from abtem.core._cuda import interpolate_bilinear as interpolate_bilinear_cuda
    from abtem.core._cuda import sum_run_length_encoded as sum_run_length_encoded_cuda

if TYPE_CHECKING:
    from abtem.waves import BaseWaves


BaseMeasurementsSubclass = TypeVar("BaseMeasurementsSubclass", bound="BaseMeasurements")


def _scanned_measurement_type(
    measurement: BaseMeasurements | BaseWaves,
) -> Type[RealSpaceLineProfiles | Images | MeasurementsEnsemble]:
    if len(_scan_shape(measurement)) == 1:
        return RealSpaceLineProfiles

    elif len(_scan_shape(measurement)) == 2:
        return Images

    else:
        return MeasurementsEnsemble


def _bin_extent(n: int) -> tuple[float, float]:
    if n % 2 == 0:
        return -n // 2 - 0.5, n // 2 - 0.5
    else:
        return -n // 2 + 0.5, n // 2 + 0.5


def _reduced_scanned_images_or_line_profiles(
    new_array: np.ndarray,
    old_measurement: BaseMeasurements,
    metadata: dict | None = None,
) -> RealSpaceLineProfiles | Images | MeasurementsEnsemble | np.ndarray:
    if metadata is None:
        metadata = {}

    metadata = {**old_measurement.metadata, **metadata}

    ensemble_axes = tuple(range(len(old_measurement.ensemble_shape)))

    source = _scan_axes(old_measurement)
    destination = tuple(range(len(ensemble_axes) - len(source), len(ensemble_axes)))
    scan_axes_metadata = [old_measurement.ensemble_axes_metadata[i] for i in source]

    ensemble_axes_metadata = [
        m
        for i, m in enumerate(old_measurement.ensemble_axes_metadata)
        if i not in source
    ]

    # a reduced scan is in increasing order, whatever order the positions were in
    index = _increasing_scan_index(old_measurement)
    if index is not None:
        new_array = new_array[index]

    if source != destination:
        xp = get_array_module(new_array)
        if old_measurement.is_lazy:
            new_array = da.moveaxis(new_array, source, destination)
        else:
            new_array = xp.moveaxis(new_array, source, destination)

    sampling: float | tuple[float, ...]
    if len(scan_axes_metadata) == 1:
        sampling = _scan_sampling(old_measurement)[-1]

        return RealSpaceLineProfiles(
            new_array,
            sampling=sampling,
            ensemble_axes_metadata=ensemble_axes_metadata,
            metadata=metadata,
        )

    elif len(scan_axes_metadata) == 2:
        sampling = _scan_sampling(old_measurement)
        sampling = (sampling[-2], sampling[-1])

        images = Images(
            new_array,
            sampling=sampling,
            ensemble_axes_metadata=ensemble_axes_metadata,
            metadata=metadata,
        )

        return images
    elif _scanned_measurement_type(old_measurement) is MeasurementsEnsemble:
        ensemble_axes_metadata = old_measurement.ensemble_axes_metadata

        measurement_ensemble = MeasurementsEnsemble(
            new_array,
            ensemble_axes_metadata=ensemble_axes_metadata,
            metadata=metadata,
        )
        return measurement_ensemble
    else:
        return new_array


def _scan_axes(measurement):
    num_scan_axes = 0
    scan_axes = ()
    for i, axis in enumerate(measurement.ensemble_axes_metadata):
        if num_scan_axes == 2:
            break

        if isinstance(axis, ScanAxis) and axis._main is True:
            scan_axes += (i,)
            num_scan_axes += 1

    scan_axes = scan_axes[-2:]
    return scan_axes


def _scan_sampling(measurements: BaseMeasurements | BaseWaves) -> tuple[float, ...]:
    """The distance between neighbouring scan positions along each scan axis; a
    reversed scan axis has a negative sampling and the same distance."""
    return tuple(
        abs(measurements.axes_metadata[i].sampling) for i in _scan_axes(measurements)
    )


def _increasing_scan_index(
    array_object: BaseMeasurements | BaseWaves,
) -> tuple[slice, ...] | None:
    """The index that puts every reversed scan axis (negative sampling) of
    `array_object` back in increasing order, or None if none is reversed. Scan axes
    are ensemble axes, which come first, so their positions index the array object
    directly."""
    reversed_axes = {
        i
        for i in _scan_axes(array_object)
        if array_object.axes_metadata[i].sampling < 0
    }
    if not reversed_axes:
        return None
    return tuple(
        slice(None, None, -1) if i in reversed_axes else slice(None)
        for i in range(max(reversed_axes) + 1)
    )


def _scan_axes_metadata(
    measurements: BaseMeasurements | BaseWaves,
) -> list[AxisMetadata]:
    return [measurements.axes_metadata[i] for i in _scan_axes(measurements)]


def _scan_shape(measurements: BaseMeasurements | BaseWaves) -> tuple[int, ...]:
    return tuple(measurements.shape[i] for i in _scan_axes(measurements))


def _scan_area_per_pixel(measurements):
    if len(_scan_sampling(measurements)) == 2:
        return np.prod(_scan_sampling(measurements))
    else:
        raise RuntimeError("Cannot infer pixel area from axes metadata.")


def _array_module_fn(array, xp: ModuleType, name: str):
    """Return the array-module function ``name`` (e.g. ``"concatenate"``),
    routed through dask's own implementation whenever ``array`` is still a
    lazy dask array, regardless of device.

    NumPy dispatches a top-level call like ``numpy.concatenate([dask_array])``
    to dask automatically via ``__array_function__``, but CuPy does not: its
    functions raise ``TypeError`` when given a ``dask.array.core.Array``
    rather than a genuine ``cupy.ndarray``. Any code that resolves ``xp`` via
    :func:`get_array_module` and then calls ``xp.<name>(...)`` directly on an
    array that might still be lazy (e.g. because it was built from
    ``exit_waves.array``/``dp.array`` without forcing computation) must go
    through this helper instead of calling ``xp.<name>`` unconditionally.
    """
    if isinstance(array, da.core.Array):
        return getattr(da, name)
    return getattr(xp, name)


def _on_device_of(array, like):
    """`array` as an array on the device `like` lives on.

    This is `xp.asarray` -- no copy when `array` is already there -- except for
    CuPy, where an array on another GPU is not converted by `asarray` and cannot be
    mixed with `like`: it is copied onto the GPU of `like`, read off `like` itself
    rather than the current-device context, which can differ under multi-GPU use.
    When `like` is not a CuPy array but `array` is, `array` is copied to the host
    (`array.get()`), since NumPy refuses the implicit conversion.
    """
    xp = get_array_module(like)
    if cp is not None and xp is cp:
        if get_array_module(array) is not cp or array.device != like.device:
            with like.device:
                return cp.array(array)
    elif cp is not None and get_array_module(array) is cp:
        # CuPy refuses the implicit conversion of np.asarray. A measurement detected
        # on a GPU can be on the host (`to_cpu`) and still be labelled with the device
        # it was computed on, which the arrays built for it are placed on.
        return array.get()
    return xp.asarray(array)


def _spatial_frequency_squared(
    gpts: tuple[int, int],
    sampling: tuple[float, float],
    xp: ModuleType = np,
) -> np.ndarray:
    """Squared spatial frequency grid, the shared (and expensive) part of
    :func:`_annular_detector_mask` — factored out so callers building many
    masks for the same ``gpts``/``sampling`` (e.g. a q-sweep) can compute it
    once and reuse it."""
    kx, ky = spatial_frequencies(
        gpts, (1 / sampling[0] / gpts[0], 1 / sampling[1] / gpts[1]), False, xp
    )
    return kx[:, None] ** 2 + ky[None] ** 2


def _radial_weight_map(
    gpts: tuple[int, int],
    sampling: tuple[float, float],
    sensitivity: Callable,
    fftshift: bool = False,
    xp: ModuleType = np,
    offset: tuple[float, float] = (0.0, 0.0),
) -> np.ndarray:
    """
    Build a per-pixel radial sensitivity weight map for a diffraction pattern grid.

    The weight of each pixel is given by evaluating ``sensitivity`` at the radial
    scattering angle (in mrad) of that pixel, measured from the detector centre, i.e.
    from the optical axis displaced by ``offset``. The offset is applied like the
    detector masks and bins apply it (whole pixels, without wrapping), so a weight
    always belongs to the same pixels as its detector region; pixels shifted in from
    beyond the Nyquist frequency get a weight of 0.

    The map depends only on the grid/sensitivity, not on any diffraction pattern data,
    so results are cached: the same (gpts, sampling, sensitivity, fftshift, xp,
    offset) at the same precision is evaluated once and reused across dask
    blocks/scan positions instead of being recomputed (including, for a measured
    sensitivity curve, the GPU-to-CPU round trip of the interpolation) on every call.
    The returned array is shared between callers and must not be modified.

    Parameters
    ----------
    gpts : two int
        Number of grid points of the diffraction pattern.
    sampling : two float
        Angular sampling of the diffraction pattern [mrad].
    sensitivity : callable
        Function mapping radial scattering angle [mrad] to a sensitivity weight.
    fftshift : bool, optional
        If True, the zero-frequency is shifted to the center of the array.
    xp : module, optional
        The array module (``numpy`` or ``cupy``) of the returned weight map.
    offset : two float, optional
        Offset of the detector centre from the optical axis [mrad].

    Returns
    -------
    weights : np.ndarray
        Per-pixel sensitivity weights with shape ``gpts``.
    """
    # The precision is part of the cache key: the map must follow the configured
    # precision, or a cached float64 map would widen float32 patterns.
    return _radial_weight_map_cached(
        tuple(int(n) for n in gpts),
        tuple(float(d) for d in sampling),
        sensitivity,
        bool(fftshift),
        xp,
        tuple(float(o) for o in offset),
        get_dtype(complex=False),
    )


@lru_cache(maxsize=32)
def _radial_weight_map_cached(
    gpts: tuple[int, int],
    sampling: tuple[float, float],
    sensitivity: Callable,
    fftshift: bool,
    xp: ModuleType,
    offset: tuple[float, float],
    dtype,
) -> np.ndarray:
    kx, ky = spatial_frequencies(
        gpts, (1 / sampling[0] / gpts[0], 1 / sampling[1] / gpts[1]), False, xp
    )

    alpha = xp.sqrt(kx[:, None] ** 2 + ky[None] ** 2)

    weights = xp.asarray(sensitivity(alpha), dtype=dtype)
    if xp is np:
        # A private copy: the callable may hand back an array it owns, and the
        # cached map is made read-only below.
        weights = np.array(weights, dtype=dtype)

    if np.any(np.array(offset) != 0.0):
        weights = _shift_bins_without_wrap(weights, offset, sampling, fill=0.0)

    if fftshift:
        weights = xp.fft.fftshift(weights)

    if xp is np:
        weights.flags.writeable = False

    return weights


def _annular_detector_mask(
    gpts: tuple[int, int],
    sampling: tuple[float, float],
    inner: float,
    outer: float,
    offset: tuple[float, float] = (0.0, 0.0),
    fftshift: bool = False,
    xp: ModuleType = np,
    k2: Optional[np.ndarray] = None,
    sensitivity: Optional[Callable] = None,
) -> np.ndarray | list[np.ndarray]:
    if k2 is None:
        k2 = _spatial_frequency_squared(gpts, sampling, xp)

    bins = (k2 >= inner**2) & (k2 < outer**2)

    if sensitivity is not None:
        # Weight the (boolean) mask by the per-pixel radial sensitivity. The combined
        # float mask is rolled and fftshifted below, so the weights are computed here
        # without an fftshift. Select (rather than multiply) by the weight so that a
        # sensitivity callable that is undefined (e.g. NaN) outside [inner, outer] does
        # not corrupt pixels the mask already excludes: 0 * nan is nan, but
        # where(False, weights, 0) is always exactly 0.
        weights = _radial_weight_map(
            gpts=gpts,
            sampling=sampling,
            sensitivity=sensitivity,
            fftshift=False,
            xp=xp,
        )
        bins = xp.where(bins, weights, 0.0)

    if np.any(np.array(offset) != 0.0):
        bins = _shift_bins_without_wrap(bins, offset, sampling, fill=False)

    if fftshift:
        bins = xp.fft.fftshift(bins)

    return bins


def _shift_bins_without_wrap(bins, offset, sampling, fill):
    """Shift a detector mask or bin map in unshifted FFT layout by ``offset``
    [same units as ``sampling``], rounded to whole pixels.

    ``np.roll`` alone carries the bins that pass the Nyquist frequency round
    to the opposite side of the pattern, where they would collect pixels at
    unrelated frequencies; those positions are set to ``fill`` instead.
    """
    xp = get_array_module(bins)
    shifts = tuple(int(round(o / d)) for o, d in zip(offset, sampling))
    bins = xp.roll(bins, shifts, (0, 1))

    for axis, (n, shift) in enumerate(zip(bins.shape, shifts)):
        frequencies = np.round(np.fft.fftfreq(n) * n).astype(int)
        # position i now holds the bin from frequency index i - shift
        wrapped = np.flatnonzero(np.roll(frequencies, shift) + shift != frequencies)
        if len(wrapped):
            index = [slice(None), slice(None)]
            index[axis] = xp.asarray(wrapped)
            bins[tuple(index)] = fill

    return bins


def _polar_bins_key(
    gpts,
    sampling,
    inner,
    outer,
    nbins_radial,
    nbins_azimuthal,
    rotation,
    offset,
    fftshift,
    return_indices,
) -> tuple:
    """The canonical, hashable geometry key.

    The single definition used by every cache in this module, so a parameter
    added to the geometry cannot silently be left out of one cache's key.
    """
    return (
        tuple(int(n) for n in gpts),
        tuple(float(d) for d in sampling),
        float(inner),
        float(outer),
        int(nbins_radial),
        int(nbins_azimuthal),
        float(rotation),
        tuple(float(o) for o in offset),
        bool(fftshift),
        bool(return_indices),
    )


def _radial_binning_device_arrays(
    array,
    sampling,
    inner,
    outer,
    nbins_radial,
    nbins_azimuthal,
    rotation,
    offset,
    fftshift,
):
    """Flat bin indices and separators, resident on ``array``'s device.

    Indexing a device array with a host index array transfers that array every
    call; for a detector applied once per wave-function chunk this dominated a
    core-loss scan's runtime. Both arrays depend only on the detector geometry
    and the grid, so they are cached per (geometry, device).

    The host-side indices are derived internally from the canonical geometry
    key (a free lookup when the lru-cached geometry is warm), so there is no
    key/data consistency contract for callers to uphold.
    """
    key = _polar_bins_key(
        array.shape[-2:],
        sampling,
        inner,
        outer,
        nbins_radial,
        nbins_azimuthal,
        rotation,
        offset,
        fftshift,
        True,
    )

    xp = get_array_module(array)

    if xp is np:
        device_key = "cpu"
    elif backend.tp is not None and xp is backend.tp:
        # Metal exposes a single device, so its identity needs no index.
        device_key = "mps"
    else:
        # Key on the device the array actually lives on -- read off the array
        # itself, not the current-device context, which can differ from it
        # under multi-GPU use.
        device_key = ("gpu", int(array.device.id))

    return _radial_binning_device_arrays_cached(key, device_key)


@functools.lru_cache(maxsize=8)
def _radial_binning_device_arrays_cached(key, device_key):
    """The device-resident arrays behind ``_radial_binning_device_arrays``.

    ``lru_cache`` supplies the locking and least-recently-used eviction (a
    hand-rolled dict here raced under the threaded scheduler). The bound is a
    single cap shared across all devices -- in the supported multi-GPU layout
    (one process per GPU) each process only ever sees one device anyway.
    """
    indices = _polar_detector_bins_cached(*key)
    flat_indices = np.concatenate(indices)
    separators = np.concatenate(([0], np.cumsum([len(i) for i in indices])))

    if device_key == "cpu":
        # Shared between callers, like the lru-cached geometry.
        flat_indices.flags.writeable = False
        separators.flags.writeable = False
        return flat_indices, separators

    if device_key == "mps":
        return backend.tp.asarray(flat_indices), backend.tp.asarray(separators)

    # Allocate on the keyed device, whatever device is current.
    # (CuPy arrays cannot be flagged read-only; shared by convention.)
    with cp.cuda.Device(device_key[1]):
        return cp.asarray(flat_indices), cp.asarray(separators)


@functools.lru_cache(maxsize=8)
def _polar_detector_bins_cached(
    gpts: tuple[int, int],
    sampling: tuple[float, float],
    inner: float,
    outer: float,
    nbins_radial: int,
    nbins_azimuthal: int,
    rotation: float,
    offset: tuple[float, float],
    fftshift: bool,
    return_indices: bool,
):
    """Cached bin geometry; see ``_polar_detector_bins``.

    The result depends only on the detector geometry and the grid, but a
    detector is applied once per wave-function chunk -- for a core-loss scan
    that is hundreds of times per task, each one rebuilding full-grid polar
    coordinates on the host and shipping the indices to the device. Profiling
    such a scan put ~48 % of the runtime here.

    Entries are full-grid arrays, so the bound is deliberately small: typical
    workflows touch a handful of geometries, and 8 entries already cap the
    retention at a few hundred MB for large grids.

    Returned containers are immutable and their arrays read-only: they are
    shared between all callers.
    """
    result = _polar_detector_bins_uncached(
        gpts=gpts,
        sampling=sampling,
        inner=inner,
        outer=outer,
        nbins_radial=nbins_radial,
        nbins_azimuthal=nbins_azimuthal,
        rotation=rotation,
        offset=offset,
        fftshift=fftshift,
        return_indices=return_indices,
    )
    if return_indices:
        for array in result:
            array.flags.writeable = False
        return tuple(result)
    result.flags.writeable = False
    return result


def _polar_detector_bins(
    gpts: tuple[int, int],
    sampling: tuple[float, float],
    inner: float,
    outer: float,
    nbins_radial: int,
    nbins_azimuthal: int,
    rotation: float = 0.0,
    offset: tuple[float, float] = (0.0, 0.0),
    fftshift: bool = False,
    return_indices: bool = False,
) -> np.ndarray | tuple[np.ndarray, ...]:
    """Bin geometry for a polar detector, cached on its arguments."""
    key = _polar_bins_key(
        gpts,
        sampling,
        inner,
        outer,
        nbins_radial,
        nbins_azimuthal,
        rotation,
        offset,
        fftshift,
        return_indices,
    )
    return _polar_detector_bins_cached(*key)


def _polar_detector_bins_uncached(
    gpts: tuple[int, int],
    sampling: tuple[float, float],
    inner: float,
    outer: float,
    nbins_radial: int,
    nbins_azimuthal: int,
    rotation: float = 0.0,
    offset: tuple[float, float] = (0.0, 0.0),
    fftshift: bool = False,
    return_indices: bool = False,
) -> np.ndarray | list[np.ndarray]:
    alpha, phi = polar_spatial_frequencies(
        gpts, sampling=(1 / sampling[0] / gpts[0], 1 / sampling[1] / gpts[1])
    )
    phi = (phi - rotation) % (2 * np.pi)

    radial_bins = -np.ones(gpts, dtype=int)
    valid = (alpha >= inner) & (alpha < outer)

    radial_bins[valid] = nbins_radial * (alpha[valid] - inner) / (outer - inner)

    angular_bins = np.floor(nbins_azimuthal * (phi / (2 * np.pi)))
    angular_bins = np.clip(angular_bins, 0, nbins_azimuthal - 1).astype(int)

    bins = -np.ones(gpts, dtype=int)
    bins[valid] = angular_bins[valid] + radial_bins[valid] * nbins_azimuthal

    if np.any(np.array(offset) != 0.0):
        bins = _shift_bins_without_wrap(bins, offset, sampling, fill=-1)

    if fftshift:
        bins = np.fft.fftshift(bins)

    if return_indices:
        indices = []
        for i in label_to_index(bins, nbins_radial * nbins_azimuthal - 1):
            indices.append(i)
        return indices
    else:
        return bins


@jit(nopython=True, nogil=True, fastmath=True)
def _sum_run_length_encoded(array, result, separators):
    # Accumulate in a local, not in result[i, x]: a store to ``result`` inside
    # the loop makes LLVM guard the vectorised (under fastmath, reassociated)
    # sum with a runtime check that ``result`` does not overlap ``array``, and
    # run the scalar loop, which rounds differently, when the check fails --
    # so a bin's sum would depend on where ``result`` happens to be allocated.
    for x in range(result.shape[1]):
        for i in range(result.shape[0]):
            total = result[i, x]
            for j in range(separators[x], separators[x + 1]):
                total += array[i, j]
            result[i, x] = total


def _is_inexact(dtype) -> bool:
    return np.issubdtype(dtype, np.inexact)


def _integrated_dtype(dtype, weighted: bool) -> np.dtype:
    """The dtype of a radial integral of an array of `dtype`.

    Floating point and complex counts keep their dtype. Integer counts sum exactly
    to a 64-bit integer, as NumPy and CuPy sum them, unless a per-pixel sensitivity
    weights them, which gives the configured precision.
    """
    dtype = np.dtype(dtype)
    if _is_inexact(dtype):
        return dtype
    return get_dtype(complex=False) if weighted else np.dtype(np.int64)


def _averaged_dtype(dtype) -> np.dtype:
    """The dtype of an average, or of binned sums, of an array of `dtype`: its own if
    floating point or complex, otherwise the configured precision (integer counts
    must not be truncated or wrap around, nor ignore the configured precision)."""
    dtype = np.dtype(dtype)
    return dtype if _is_inexact(dtype) else get_dtype(complex=False)


def _sum_runs(array, separators):
    """Sum the runs of `array` (n_batch, n_selected) between `separators` into a
    zeroed (n_batch, n_runs) array, with the kernel of the array's backend: the
    CuPy RawKernel, the torch scatter-add, or the Numba loop. A complex array is
    summed as its real and imaginary parts."""
    xp = get_array_module(array)
    if xp.iscomplexobj(array):
        return _sum_runs(array.real, separators) + 1j * _sum_runs(
            array.imag, separators
        )
    array = xp.ascontiguousarray(array)
    result = xp.zeros((array.shape[0], len(separators) - 1), dtype=array.dtype)
    if xp is cp:
        sum_run_length_encoded_cuda(array, result, separators)
    elif backend.tp is not None and xp is backend.tp:
        from abtem.core._torch import sum_run_length_encoded

        sum_run_length_encoded(array, result, separators)
    else:
        _sum_run_length_encoded(array, result, separators)
    return result


#: Average the step bins of `DiffractionPatterns.azimuthal_average` in one pass
#: over the pixels (#602); False averages them bin by bin with a pattern-sized
#: mask each, as before. Kept as a switch for benchmarking.
AZIMUTHAL_STEP_SINGLE_PASS = True


def _cupy_double_precision(array):
    """Return a CuPy map_coordinates input in double precision.

    cupyx's map_coordinates computes in the precision of its input. For a
    single-precision input, CuPy 14.1 and later take the starting index from
    floor((float)c) but the weights from floor(c) on the coordinate's own
    dtype, so a float64 coordinate just below an integer, k - 1e-12, gives the
    value at node k + 1, while float32 coordinates are consistent but rounded
    by up to half a float32 spacing: 1.2e-4 pixels 2048 pixels into an axis. A
    double-precision input makes the prefilter, the index and the weights
    float64; the output keeps the caller's dtype. SciPy computes in float64
    throughout and is left alone -- on the CPU, and on Metal, whose
    map_coordinates is SciPy's run on the host.
    """
    xp = get_array_module(array)
    if cp is None or xp is not cp:
        return array
    return array.astype(xp.promote_types(array.dtype, xp.float64), copy=False)


def _interpolate_stack(
    array: np.ndarray, positions: np.ndarray, mode: str, order: int, **kwargs
):
    map_coordinates = get_ndimage_module(array).map_coordinates
    xp = get_array_module(array)

    positions_shape = positions.shape
    positions = positions.reshape((-1, 2))

    old_shape = array.shape

    if mode == "wrap":
        # The periodic padding below only reaches 2 * order pixels beyond the
        # array, and map_coordinates fills everything past it with zeros, so
        # positions further outside must first be wrapped into the array.
        positions = positions % xp.asarray(old_shape[-2:], dtype=positions.dtype)

    array = array.reshape((-1,) + array.shape[-2:])

    if mode == "grid-wrap":
        # The spline is periodic with the array length: no padding is needed.
        padding = 0
        kwargs = {**kwargs, "mode": "grid-wrap"}
    else:
        padding = 2 * order
        array = xp.pad(array, ((0, 0), (padding,) * 2, (padding,) * 2), mode=mode)

    positions = positions + padding
    output = xp.zeros((array.shape[0], positions.shape[0]), dtype=array.dtype)

    for i in range(array.shape[0]):
        member = _cupy_double_precision(array[i])
        map_coordinates(member, positions.T, output=output[i], order=order, **kwargs)

    output = output.reshape(old_shape[:-2] + positions_shape[:-1])
    return output


def _array_module_function(array, name: str):
    """Apply the element-wise function ``name`` of ``array``'s own module."""
    return getattr(get_array_module(array), name)(array)


class BaseMeasurements(ArrayObject, EqualityMixin, CopyMixin, metaclass=ABCMeta):
    """
    Base class for all measurement types.

    Parameters
    ----------
    array : ndarray
        Array containing data of type `float` or `complex`.
    ensemble_axes_metadata : list of AxisMetadata, optional
        Metadata associated with an ensemble axis.
    metadata : dict, optional
        A dictionary defining simulation metadata.
    """

    def __init__(
        self,
        array: np.ndarray | da.core.Array,
        ensemble_axes_metadata: list[AxisMetadata],
        metadata: dict,
    ):
        super().__init__(
            array=array,
            ensemble_axes_metadata=ensemble_axes_metadata,
            metadata=metadata,
        )

    @property
    @abstractmethod
    def base_axes_metadata(self) -> list:
        """List of AxisMetadata of the base axes."""

    @property
    def metadata(self) -> dict:
        """Metadata describing the measurement."""
        return self._metadata

    def _get_energy(self) -> float:
        """Return the electron energy [eV].

        Shares its first two resolution steps with
        :func:`abtem.core.energy.resolve_energy` (``metadata["energy"]``,
        then a single-element ``EnergyAxis``). For a full, un-indexed
        energy-ensemble measurement that resolver returns ``None``, so this
        falls back further to the maximum value of an ``EnergyAxis`` in
        ``ensemble_axes_metadata`` — the highest energy (shortest
        wavelength), mirroring :attr:`Waves.angular_sampling`'s conservative
        convention. This fallback is an imprecise convenience; callers that
        need the exact per-member energy should index the ensemble first.

        Raises
        ------
        RuntimeError
            If no energy can be found in metadata or ensemble axes metadata.
        """
        from abtem.core.axes import EnergyAxis
        from abtem.core.energy import resolve_energy

        energy = resolve_energy(None, self.metadata, self.ensemble_axes_metadata)
        if energy is not None:
            return energy
        for axis in self.ensemble_axes_metadata:
            if isinstance(axis, EnergyAxis):
                return float(max(axis.values))
        raise RuntimeError("energy not in measurement metadata.")

    def _member_energies(self) -> Optional[np.ndarray]:
        """Per-member energies [eV] of an un-indexed energy ensemble.

        Returns an array broadcastable against the ensemble shape (length 1
        on every axis but the ``EnergyAxis``), or None when the measurement
        has a single energy -- i.e. whenever :meth:`_get_energy` is exact.
        """
        from abtem.core.axes import EnergyAxis
        from abtem.core.energy import resolve_energy

        if resolve_energy(None, self.metadata, self.ensemble_axes_metadata) is not None:
            return None
        for i, axis in enumerate(self.ensemble_axes_metadata):
            if isinstance(axis, EnergyAxis) and len(axis.values) > 1:
                shape = [1] * len(self.ensemble_shape)
                shape[i] = len(axis.values)
                return np.asarray(axis.values, dtype=float).reshape(shape)
        return None

    def _check_is_complex(self):
        if not np.iscomplexobj(self.array):
            raise RuntimeError("Function not implemented for non-complex measurements.")

    def real(self) -> Self:
        """Returns the real part of a complex-valued measurement."""
        self._check_is_complex()
        return self._apply_element_wise_func("real", label="real", units="arb. unit")

    def imag(self) -> Self:
        """Returns the imaginary part of a complex-valued measurement."""
        self._check_is_complex()
        return self._apply_element_wise_func(
            "imag", label="imaginary", units="arb. unit"
        )

    def phase(self) -> Self:
        """Calculates the phase of a complex-valued measurement."""
        self._check_is_complex()
        return self._apply_element_wise_func("angle", label="phase", units="rad.")

    def abs(self) -> Self:
        """Calculates the absolute value of a complex-valued measurement."""
        # self._check_is_complex()
        return self._apply_element_wise_func(
            "abs", label="amplitude", units="arb. unit"
        )

    def intensity(self) -> Self:
        """Calculates the squared norm of a complex-valued measurement."""
        self._check_is_complex()
        return self._apply_element_wise_func(abs2, label="intensity", units="arb. unit")

    def relative_difference(
        self, other: BaseMeasurements, min_relative_tol: float = 0.0
    ) -> Self:
        """
        Calculates the relative difference with respect to another compatible
        measurement.

        Parameters
        ----------
        other : BaseMeasurements
            Measurement to which the difference is calculated.
        min_relative_tol : float
            Avoids division by zero errors by defining a minimum value of the divisor in
            the relative difference.

        Returns
        -------
        difference : BaseMeasurements
            The relative difference as a measurement of the same type.
        """
        if not isinstance(other, self.__class__):
            raise RuntimeError("Measurements are not of the same type.")

        difference = self - other

        # Built out of place with `where`, which works for NumPy, CuPy and dask
        # alike: in-place boolean-mask assignment fails on a dask array, and
        # `abs` (rather than `xp.abs`) keeps a lazy CuPy array away from a CuPy
        # function. Dividing by 1 outside `valid` avoids warnings from entries
        # that are then discarded.
        where = da.where if difference.is_lazy else get_array_module(self.array).where
        valid = abs(self.array) >= min_relative_tol * self.array.max()
        ratio = difference.array / where(valid, self.array, 1)
        difference._array = where(valid, ratio, np.nan) * 100.0

        difference.metadata["label"] = "Relative difference"
        difference.metadata["units"] = "%"
        difference.metadata["tex_units"] = r"$\%$"
        return difference

    def normalize_ensemble(self, scale: str = "max", shift: str = "mean"):
        """
        Normalize the ensemble by shifting and scaling each member.

        Each member (a single measurement, i.e. one entry along the ensemble
        axes) is shifted by `shift` and divided by `scale`, both reduced over
        the member's base axes and evaluated on the unshifted member.

        Parameters
        ----------
        scale : {'max', 'min', 'sum', 'mean', 'ptp'}
        shift : {'max', 'min', 'sum', 'mean', 'ptp', 'none'}

        Returns
        -------
        normalized_measurements : BaseMeasurements or subclass of _BaseMeasurement
        """
        # Reduce over all base axes: axis=-1 alone normalised each *row* of a
        # 2-D measurement (e.g. Images) separately rather than each member.
        base_axes = tuple(range(-len(self.base_shape), 0))

        def reduce(name):
            # dask's ptp takes no keepdims, so ptp is spelled out as max - min.
            if name == "ptp":
                return reduce("max") - reduce("min")
            return getattr(np, name)(self.array, axis=base_axes, keepdims=True)

        if shift != "none":
            array = self.array - reduce(shift)
        else:
            array = self.array

        array = array / reduce(scale)
        kwargs = self._copy_kwargs(exclude=("array",))
        return self.__class__(array, **kwargs)

    @classmethod
    @abstractmethod
    def from_array_and_metadata(
        cls,
        array: np.ndarray | da.core.Array,
        axes_metadata: list[AxisMetadata],
        metadata: Optional[dict] = None,
    ) -> Self:
        pass

    def reduce_ensemble(self, axis: Optional[int | tuple[int, ...]] = None) -> Self:
        """
        Calculates the probability-weighted mean of an ensemble measurement.

        Each ensemble axis may carry probability weights ``p_i`` in its metadata
        (set from the weights of the distribution that generated it, e.g.
        :func:`abtem.distributions.gaussian`); the reduction over the axis is then
        ``Σ_i p_i I_i / Σ_i p_i``, where ``I_i`` is the measurement for the i'th
        ensemble member. Axes without weights, such as frozen phonon configurations,
        are reduced with a plain mean. Over several axes, the weights are the outer
        product of the per-axis weights.

        Parameters
        ----------
        axis : int or tuple of int, optional
            The ensemble axes to reduce. By default, all axes flagged for ensemble
            averaging (``ensemble_mean=True``) are reduced. Pass the axis explicitly
            to reduce an ensemble kept with ``ensemble_mean=False``.
        """
        if axis is None:
            if "frozen_phonon_moments" in self.metadata:
                # The amplitudes and intensities of a PixelatedDetector with
                # components: the frozen phonons are averaged coherently and split
                # into components before the other axes are averaged.
                return _frozen_phonon_components_from_moments(self).reduce_ensemble()

            axis = tuple(
                i
                for i, axis_metadata in enumerate(self.axes_metadata)
                if getattr(axis_metadata, "_ensemble_mean", False)
            )
        else:
            axis = number_to_tuple(axis)

        if len(axis) == 0:
            return self

        if np.iscomplexobj(self.array):
            warnings.warn("a complex reducing a complex measurement")

        return self._weighted_ensemble_mean(axis)

    def _apply_element_wise_func(
        self, func: Callable | str, label: str, units: str
    ) -> Self:
        """Apply an element-wise array function, returning a new measurement with the
        given label and units. The measurement itself is not modified.

        A string names a function of the array's own module (NumPy or CuPy),
        looked up per block. CuPy's ufuncs (``cp.abs``) must not enter a dask
        graph themselves: dask has no tokenizer for them and falls back to
        pickling, which segfaults, and a distributed scheduler would have to
        pickle them again to ship the graph.
        """
        if isinstance(func, str):
            func = functools.partial(_array_module_function, name=func)

        d = self._copy_kwargs(exclude=("array",))
        d["metadata"] = {**d["metadata"], "label": label, "units": units}

        if self.is_lazy:
            # Applied per block: CuPy functions reject a dask array, unlike NumPy's,
            # which dispatch to dask. The output meta is evaluated on the input's
            # zero-size meta, so it stays a CuPy array for CuPy chunks; left to
            # dask, the dtype would be inferred from a NumPy dummy, which CuPy
            # functions also reject.
            meta = func(da.utils.meta_from_array(self.array))
            d["array"] = self.array.map_blocks(func, meta=meta)
        else:
            d["array"] = func(self.array)

        return self.__class__(**d)

    @property
    @abstractmethod
    def _area_per_pixel(self):
        if len(_scan_sampling(self)) == 2:
            return np.prod(_scan_sampling(self))
        else:
            raise RuntimeError("Cannot infer pixel area from axes metadata.")

    def poisson_noise(
        self,
        dose_per_area: SupportsFloat | Sequence[SupportsFloat] | None = None,
        total_dose: SupportsFloat | Sequence[SupportsFloat] | None = None,
        samples: int = 1,
        seed: Optional[int] = None,
    ) -> Self:
        """
        Add Poisson noise (i.e. shot noise) to a measurement corresponding to the
        provided 'total_dose' (per measurement if applied to an ensemble) or
        'dose_per_area' (not applicable for single measurements).

        Parameters
        ----------
        dose_per_area : float, sequence of float, optional
            The irradiation dose [electrons per Å:sup:`2`]. May be given as a single
            value or as a sequence of values for each ensemble member.
        total_dose : float, optional
            The irradiation dose per diffraction pattern.
        samples : int, optional
            The number of samples to draw from a Poisson distribution. If this is
            greater than 1, an additional ensemble axis will be added to the
            measurement.
        seed : int, optional
            Seed the random number generator.

        Returns
        -------
        noisy_measurement : BaseMeasurements or subclass of _BaseMeasurement
            The noisy measurement.
        """

        dtype = get_dtype(complex=False)

        wrong_dose_error = RuntimeError(
            "Provide one of 'dose_per_area' or 'total_dose'."
        )

        # exactly one of the two: with neither, the dose would be NaN
        if (dose_per_area is None) == (total_dose is None):
            raise wrong_dose_error

        if dose_per_area is not None:
            total_dose = self._area_per_pixel * dose_per_area

        total_dose = np.array(total_dose, dtype=dtype)

        # print(seed, samples)
        transform = NoiseTransform(dose=total_dose, samples=samples, seeds=seed)

        measurement = transform.apply(self)

        return measurement

    def _scale_axis_from_metadata(self):
        return ScaleAxis(
            label=self.metadata.get("label", ""),
            units=self.metadata.get("units", ""),
            tex_label=None,
        )

    def to_measurement_ensemble(self):
        return MeasurementsEnsemble(
            array=self.array,
            ensemble_axes_metadata=self.axes_metadata,
            metadata=self.metadata,
        )

    @abstractmethod
    def show(self, *args, **kwargs):
        """Documented in subclasses"""


def periodic_crop(
    array: np.ndarray, corner: tuple[float, float], new_shape: tuple[int, int]
) -> np.ndarray:
    """
    Crop an array with periodic boundary conditions. The cropping region is wrapped
    around the array.

    Parameters
    ----------
    array : ndarray
        The array to crop.
    corner : two floats
        The corner of the cropping region.
    new_shape : two ints
        The shape of the cropping region.

    Returns
    -------
    cropped_array : ndarray
        The cropped array.
    """

    xp = get_array_module(array)

    if (
        (corner[0] > 0)
        & (corner[1] > 0)
        & (corner[0] + new_shape[0] < array.shape[-2])
        & (corner[1] + new_shape[1] < array.shape[-1])
    ):
        array = array[
            ...,
            corner[0] : corner[0] + new_shape[0],
            corner[1] : corner[1] + new_shape[1],
        ]
        return array

    # Gather one axis at a time: dask supports an integer array on only one axis
    # per indexing operation, and indexes with host arrays.
    index_xp = np if isinstance(array, da.Array) else xp
    x = index_xp.arange(corner[0], corner[0] + new_shape[0], dtype=np.int64)
    y = index_xp.arange(corner[1], corner[1] + new_shape[1], dtype=np.int64)
    array = array[..., x % array.shape[-2], :][..., y % array.shape[-1]]
    return array


def integrate_disc(
    measurement: Images | DiffractionPatterns,
    position: np.ndarray,
    radius: float,
    return_mean: bool = False,
    border: str = "wrap",
    interpolate: Optional[tuple[float, bool]] = None,
) -> float:
    """
    Integrate the values of a 2d measurement on a disc-shaped region.

    Parameters
    ----------
    measurement : 2d measurement
        The measurement to integrate
    position : two floats
        Center of disc-shaped integration region
    radius : float
        Radius of disc-shaped integration region
    return_mean : bool
        If true return the mean, otherwise return the sum.
    border : str
        Specify how to treat integration regions that cross the image border. The valid
        values and their behaviours are:

        'wrap'
            The measurement is extended by wrapping around to the opposite edge.
        'raise'
            Raise an error if the integration region crosses the measurement border.
    interpolate : float or False
        The image will be interpolated to this sampling. Units of Angstrom.

    Returns
    -------
    float
        Integral value
    """

    if interpolate is not None:
        measurement = measurement.interpolate(interpolate)

    x_axis = measurement.base_axes_metadata[-2]
    y_axis = measurement.base_axes_metadata[-1]

    assert isinstance(x_axis, RealSpaceAxis) and isinstance(y_axis, RealSpaceAxis)

    offset = (x_axis.offset, y_axis.offset)
    position = np.array(position) - offset

    integration_shape = (
        int(np.ceil(2 * radius / x_axis.sampling)),
        int(np.ceil(2 * radius / y_axis.sampling)),
    )

    corner = (
        int(np.floor(position[-2] / x_axis.sampling)) - integration_shape[0] // 2,
        int(np.floor(position[-1] / y_axis.sampling)) - integration_shape[1] // 2,
    )

    if border == "wrap":
        cropped = periodic_crop(measurement.array, corner, integration_shape)
    elif border == "raise":
        if (
            (np.any(np.array(corner) < 0))
            | (corner[0] + integration_shape[0] > measurement.array.shape[-2])
            | (corner[1] + integration_shape[1] > measurement.array.shape[-1])
        ):
            raise RuntimeError("The integration region is outside the image.")

        cropped = periodic_crop(measurement.array, corner, integration_shape)
    else:
        raise RuntimeError('border must be one of "wrap" or "raise"')

    x = np.linspace(
        0.0,
        cropped.shape[-2] * x_axis.sampling,
        cropped.shape[-2],
        endpoint=x_axis.endpoint,
    )
    y = np.linspace(
        0.0,
        cropped.shape[-1] * measurement.sampling[-1],
        cropped.shape[-1],
        endpoint=y_axis.endpoint,
    )
    x, y = np.meshgrid(x, y, indexing="ij")

    cropped_position = np.array(position)[:2] - (
        corner[-2] * x_axis.sampling,
        corner[-1] * y_axis.sampling,
    )

    r = np.sqrt((x - cropped_position[-2]) ** 2 + (y - cropped_position[-1]) ** 2)

    mean_sampling = (x_axis.sampling + y_axis.sampling) / 2

    mask = 1 - np.clip((r - radius) / mean_sampling, 0, 1)
    # on the crop's device: a CuPy crop cannot be multiplied by a NumPy mask
    mask = get_array_module(cropped).asarray(mask)

    if return_mean:
        return (cropped * mask).sum((-2, -1)) / mask.sum((-2, -1))
    else:
        return (cropped * mask).sum((-2, -1))


class MeasurementsEnsemble(BaseMeasurements):
    _base_dims = 0

    def __init__(
        self,
        array: np.ndarray,
        ensemble_axes_metadata: list[AxisMetadata],
        metadata: dict | None = None,
    ):
        super().__init__(
            array=array,
            ensemble_axes_metadata=ensemble_axes_metadata,
            metadata=metadata,
        )

    @property
    def _area_per_pixel(self):
        raise RuntimeError("Cannot infer pixel area from metadata.")

    @property
    def base_axes_metadata(self):
        return []

    @classmethod
    def from_array_and_metadata(
        cls, array: np.ndarray, axes_metadata: list[AxisMetadata], metadata: dict
    ) -> "BaseMeasurementsSubclass":
        return cls(array, axes_metadata, metadata)

    def show(
        self,
        type: str = "lines",
        ax: Optional[Axes] = None,
        power: float = 1.0,
        common_scale: bool = False,
        explode: bool | Sequence[int] = (),
        overlay: bool | Sequence[int] = (),
        figsize: Optional[tuple[int, int]] = None,
        title: bool | str = True,
        units: Optional[str] = None,
        interact: bool = False,
        display: bool = True,
        **kwargs,
    ) -> Visualization:
        """
        Show the image(s) using matplotlib.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            If given the plots are added to the axis. This is not available for exploded
            plots.
        power : float
            Show image on a power scale.
        explode : bool, optional
            If True, a grid of images is created for all the items of the last two
            ensemble axes. If False, the first ensemble item is shown. May be given as a
            sequence of axis indices to create a grid of images from the specified axes.
            The default is determined by the axis metadata.
        overlay : bool or sequence of int, optional
            If True, all line profiles in the ensemble are shown in a single plot.
            If False, only the first ensemble item is shown. May be given as a sequence
            of axis indices to specify which line profiles in the ensemble to show
            together. The default is determined by the axis metadata.
        figsize : two int, optional
            The figure size given as width and height in inches, passed to
            `matplotlib.pyplot.figure`.
        title : bool or str, optional
            Set the column title of the images. If True is given instead of a string the
            title will be given by the value corresponding to the "name" key of the axes
            metadata dictionary, if this item exists.
        units : str
            The units used for the x and y axes. The given units must be compatible with
            the axes of the images.
        interact : bool
            If True, create an interactive visualization. This requires enabling the
            ipympl Matplotlib backend.
        display : bool, optional
            If True (default) the figure is displayed immediately.

        Returns
        -------
        measurement_visualization_2d : VisualizationImshow
        """
        if not interact:
            self.compute()

        # scale_axis = self._scale_axis_from_metadata()

        # base_axes_metadata = self._plot_base_axes_metadata(units)

        # array = self.array

        # raise RuntimeError("Cannot infer pixel area from metadata.")

        # if display_axes != (-2, -1):
        #    array = np.moveaxis(self.array, source=display_axes, destination=(-2, -1))

        # display_axes = normalize_axes(display_axes, self.shape)

        # base_axes_metadata = [self.axes_metadata[i] for i in display_axes]
        # ensemble_axes_metadata = [
        #     self.axes_metadata[i]
        #     for i in range(len(self.shape))
        #     if i not in display_axes
        # ]

        artist_type = LinesArtist

        # A measurement without base axes is plotted along one of its ensemble axes,
        # which is overlaid: by default the last one that is not exploded.
        overlaid, exploded = _validate_axes_types(
            overlay, explode, len(self.ensemble_shape)
        )
        if not overlaid:
            free = [i for i in range(len(self.ensemble_shape)) if i not in exploded]
            if not free:
                raise ValueError(
                    "every ensemble axis is exploded, so none is left to plot along; "
                    "leave one out of `explode`"
                )
            overlay = (free[-1],)

        visualization = Visualization(
            measurement=self,
            ax=ax,
            artist_type=artist_type,
            # power=power,
            aspect=False,
            share_x=True,
            share_y=common_scale,
            common_scale=common_scale,
            explode=explode,
            overlay=overlay,
            figsize=figsize,
            # interact=interact,
            title=title,
            units=units,
            **kwargs,
        )

        if common_scale is False and visualization._explode:
            visualization.axes.set_sizes(padding=0.8)

        return visualization


class _BaseMeasurement2D(BaseMeasurements):
    _base_dims = 2

    @property
    def base_shape(self) -> tuple[int, int]:
        return super().base_shape[-2], super().base_shape[-1]

    @abstractmethod
    def _get_1d_equivalent(self):
        pass

    @property
    @abstractmethod
    def sampling(self) -> tuple[float, float]:
        """
        Sampling of the measurements in `x` and `y` [Å] or [1/Å].
        """

    @property
    @abstractmethod
    def extent(self) -> tuple[float, float]:
        """
        Extent of measurements in `x` and `y` [Å] or [1/Å].
        """

    @property
    @abstractmethod
    def offset(self) -> tuple[float, float]:
        """
        The offset of the origin of the measurement coordinates [Å] or [1/Å].
        """

    @property
    def _first_pixel_coordinates(self) -> tuple[float, float]:
        """The coordinates of the array's first pixel [Å] or [1/Å]; positions are
        converted to pixel indices relative to it (periodically)."""
        return self.offset

    def interpolate_line(
        self,
        start: tuple[float, float] | Atom | None = None,
        end: tuple[float, float] | Atom | None = None,
        sampling: float | None = None,
        gpts: int | None = None,
        width: float = 0.0,
        margin: float = 0.0,
        order: int = 3,
        endpoint: bool = False,
        fractional: bool = False,
    ):
        """
        Interpolate image(s) along a given line. Either 'sampling' or 'gpts' must be
        provided.

        Parameters
        ----------
        start : two float, Atom, optional
            Starting position of the line [Å] (alternatively taken from a selected
            atom). Default is (0, 0).
        end : two float, Atom, optional
            Ending position of the line [Å] (alternatively taken from a selected atom).
            Default is (0, y extent): the default line runs along y across the
            whole image.
        sampling : float
            Sampling of grid points along the line [1 / Å].
        gpts : int
            Number of grid points along the line.
        width : float, optional
            The interpolation is averaged across a perpendicular distance equal to
            this width, centred on the line: a midpoint rule with cells no wider
            than ``min(sampling) / 2``, one sample at the centre of each. A width
            of zero takes the line itself.
        margin : float or tuple of float, optional
            Add margin [Å] to the start and end interpolated line.
        order : int, optional
            The spline interpolation order.
        endpoint : bool
            Sets whether the ending position is included or not.
        fractional : bool
            If True, use fractional coordinates with respect to the extent of the
            measurement.

        Returns
        -------
        line_profiles : RealSpaceLineProfiles
            The interpolated line(s).
        """
        from abtem.scan import LineScan

        # if self.is_complex:
        #    raise NotImplementedError

        if (sampling is None) and (gpts is None):
            sampling = min(self.sampling)

        xp = get_array_module(self.array)

        if start is None:
            start = (0.0, 0.0)

        if end is None and fractional:
            end = (0.0, 1.0)
        elif end is None:
            end = (0.0, self.extent[1])

        if fractional:
            extent = self.extent
        else:
            extent = None

        scan = LineScan(
            start=start,
            end=end,
            gpts=gpts,
            sampling=sampling,
            endpoint=endpoint,
            potential=extent,
            fractional=fractional,
        )

        if margin != 0.0:
            scan.add_margin(margin)

        positions = xp.asarray(
            (
                scan.get_positions(lazy=False, dtype=np.float64)
                - self._first_pixel_coordinates
            )
            / self.sampling
        )

        if width < 0:
            raise ValueError(f"width must be >= 0, got {width}.")

        if width:
            direction = xp.array(scan.end) - xp.array(scan.start)
            length = xp.linalg.norm(direction)
            if length == 0:
                raise ValueError(
                    "A line of zero length cannot be averaged over a width."
                )
            direction = direction / length
            perpendicular_direction = xp.array([-direction[1], direction[0]])
            # Midpoint rule over the width: m cells of width / m, no more than
            # min(sampling) / 2 wide, with a sample at the centre of each, so
            # the samples span the width exactly and are symmetric about the
            # line. With two samples per pixel, no single linearly
            # interpolated pixel row weighs more than 1.042 rows (1.125 with
            # one sample per pixel). A single sample is on the line itself.
            # The offsets are physical (Å) along the perpendicular direction
            # and only then converted to pixels (`positions` is in pixels):
            # applying the physical unit vector directly in pixel space tilts
            # and stretches the offsets whenever the sampling is anisotropic.
            m = max(1, int(np.ceil(2 * width / min(self.sampling))))
            offsets = ((xp.arange(m) + 0.5) / m - 0.5) * width
            perpendicular_positions = (
                offsets[:, None]
                * perpendicular_direction[None]
                / xp.asarray(self.sampling)
            )
            positions = perpendicular_positions[None, :] + positions[:, None]

        if self.is_lazy:
            # raise NotImplementedError("Lazy interpolation not implemented.")
            # TDOO: Implement lazy interpolation

            # The base (spatial) axes are the *last* len(self.base_shape) axes
            # of self.array -- any ensemble axes come first. da.map_blocks's
            # drop_axis must name their actual positions; previously this used
            # range(len(self.base_shape)) == (0, 1), i.e. the *first* two axes,
            # which is only correct for a bare 2D array with no ensemble axes.
            # With any ensemble axis present this silently mismatches dask's
            # block bookkeeping: it doesn't raise, but produces wrong output
            # (extra, duplicated blocks) the moment an ensemble axis has more
            # than one chunk, or wrong values once BOTH base axes have more
            # than one chunk each (confirmed by direct reproduction -- e.g. a
            # DiffractionPatterns array whose spatial axes were chunked by a
            # sufficiently large zarr save/reload).
            n_base = len(self.base_shape)
            base_axes = tuple(range(self.array.ndim - n_base, self.array.ndim))
            chunks = self.array.chunks[:-n_base] + (positions.shape[0],)
            new_axis = (base_axes[0],)

            if width:
                new_axis = new_axis + (new_axis[0] + 1,)
                chunks = chunks + (1,)

            array = da.map_blocks(
                _interpolate_stack,
                self.array,
                positions=positions,
                mode="wrap",
                order=order,
                drop_axis=base_axes,
                new_axis=new_axis,
                chunks=chunks,
                meta=xp.array((), dtype=self.array.dtype),
            )
        else:
            array = _interpolate_stack(self.array, positions, mode="wrap", order=order)

        metadata = copy.copy(self.metadata)
        metadata.update(scan.metadata)
        metadata["label"] = "intensity"
        metadata["units"] = "arb. unit"

        if width:
            array = array.mean(-1)
            metadata["width"] = width

        ensemble_axes_metadata = self.ensemble_axes_metadata

        return self._get_1d_equivalent()(
            array=array,
            sampling=scan.sampling,
            ensemble_axes_metadata=ensemble_axes_metadata,
            metadata=metadata,
        )

    def gaussian_filter(
        self,
        sigma: float | tuple[float, float],
        boundary: str = "periodic",
        cval: float = 0.0,
    ):
        """
        Apply 2D gaussian filter to measurements.

        Parameters
        ----------
        sigma : float or two float
            Standard deviation for the Gaussian kernel in the `x` and `y`-direction
            given in physical units (Å for real-space images, 1/Å for diffraction
            patterns). If given as a single number, the standard deviation is equal
            for both axes.

        boundary : {'periodic', 'reflect', 'constant'}
            The boundary parameter determines how the images are extended beyond their
            boundaries when the filter overlaps with a border.

                ``periodic`` :
                    The images are extended by wrapping around to the opposite edge. Use
                    this mode for periodic (default).

                ``reflect`` :
                    The images are extended by reflecting about the edge of the last
                    pixel.

                ``constant`` :
                    The images are extended by filling all values beyond the edge with
                    the same constant value, defined by the 'cval' parameter.
        cval : scalar, optional
            Value to fill past edges in spline interpolation input if boundary is
            'constant' (default is 0.0).

        Returns
        -------
        filtered_images : Images
            The filtered image(s).

        Notes
        -----
        The Gaussian kernel is parameterized by its standard deviation σ
        (``sigma``). The corresponding full-width at half-maximum is
        FWHM_G = 2√(2 ln 2)·σ ≈ 2.3548·σ.

        The Lorentzian and Voigtian filters use the half-width at half-maximum
        (HWHM) γ as their width parameter: for the same FWHM, γ = FWHM / 2
        whereas σ = FWHM / (2√(2 ln 2)) ≈ FWHM / 2.3548.
        """
        xp = get_array_module(self.array)

        if boundary == "periodic":
            mode = "wrap"
        elif boundary in ("reflect", "constant"):
            mode = boundary
        else:
            raise ValueError()

        # dask.array.map_overlap's own `boundary` only understands
        # 'reflect'/'periodic'/'nearest'/'none' or a numeric fill value --
        # not the string "constant" -- so translate that one case to the
        # actual fill value it expects.
        dask_boundary = cval if boundary == "constant" else boundary

        if np.isscalar(sigma):
            sigma = (sigma,) * 2

        sigma = (0,) * (len(self.shape) - 2) + tuple(
            _width_in_pixels(s, d) for s, d in zip(sigma, self.sampling)
        )

        if xp is np:
            gaussian_filter = get_ndimage_module(self.array).gaussian_filter

            if self.is_lazy:
                depth = tuple(
                    min(int(np.ceil(4.0 * s)), n) for s, n in zip(sigma, self.shape)
                )

                array = da.map_overlap(
                    gaussian_filter,
                    self.array,
                    sigma=sigma,
                    boundary=dask_boundary,
                    mode=mode,
                    cval=cval,
                    depth=depth,
                    # `meta` must follow the input dtype, not the configured
                    # precision: a complex measurement declared as real gets
                    # its imaginary part silently discarded when dask
                    # concatenates the blocks into the output buffer.
                    meta=xp.array((), dtype=self.array.dtype),
                )
            else:
                array = gaussian_filter(self.array, sigma=sigma, mode=mode, cval=cval)
        else:
            # cupyx.scipy.ndimage.gaussian_filter bakes each axis's kernel
            # radius (radius = int(truncate * sigma + 0.5)) into an unrolled,
            # shape-specific compiled CUDA kernel, so every distinct
            # sigma/array-shape combination triggers a fresh NVRTC compile --
            # this dominates the runtime when sigma varies from call to call
            # (e.g. across hypothesis-generated examples in the test suite).
            # The Gaussian is separable, so build the same kernels
            # scipy.ndimage would (see _gaussian_kernels_1d) and apply them via
            # the FFT-based convolution already used by lorentzian_filter,
            # which only depends on array shape (cuFFT plans are cheaply
            # cached) and not on the kernel radius.
            axes = (self.array.ndim - 2, self.array.ndim - 1)
            kernels_1d = _gaussian_kernels_1d(sigma[-2:])
            pad_mode = {
                "wrap": "wrap",
                "reflect": "symmetric",
                "constant": "constant",
            }[mode]

            if self.is_lazy:
                depth = tuple(
                    min(int(np.ceil(4.0 * s)), n) for s, n in zip(sigma, self.shape)
                )

                array = da.map_overlap(
                    functools.partial(
                        _apply_convolve_2d_on_axes,
                        kernel_2d=None,
                        kernels_1d=kernels_1d,
                        axes=axes,
                        mode=pad_mode,
                        cval=cval,
                    ),
                    self.array,
                    depth=depth,
                    boundary=dask_boundary,
                    meta=xp.array((), dtype=self.array.dtype),
                )
            else:
                array = _apply_convolve_2d_on_axes(
                    self.array,
                    None,
                    axes=axes,
                    mode=pad_mode,
                    cval=cval,
                    kernels_1d=kernels_1d,
                )

        kwargs = self._copy_kwargs(exclude=("array",))
        kwargs["array"] = array
        return self.__class__(**kwargs)

    def lorentzian_filter(
        self,
        half_width: float | tuple[float, float],
        truncate: float = 10.0,
        boundary: str = "periodic",
        cval: float = 0.0,
    ):
        """
        Apply a 2D Lorentzian (Cauchy) filter to measurements.

        The filter convolves the image with the **true** 2-D Lorentzian profile

            L(x, y) = 1 / (1 + (x/γ_x)² + (y/γ_y)²)

        which is **not** separable into a product of 1-D Lorentzians (unlike a
        Gaussian). A separable implementation would produce a cross-shaped
        impulse response — several times brighter along the x and y axes than
        along the diagonal at the same radius — which manifests as visible
        halos/lines around sharp features.

        Parameters
        ----------
        half_width : float or two float
            Half-width at half-maximum (HWHM) of the Lorentzian kernel in the ``x``
            and ``y``-direction given in physical units (Å for real-space images,
            1/Å for diffraction patterns). If given as a single number, the
            half-width is equal for both axes (isotropic kernel); otherwise the
            kernel is elliptical.
        truncate : float, optional
            Truncate the kernel at this many half-widths (default is 10.0). The
            Lorentzian has heavier tails than the Gaussian, so a larger truncation
            is recommended.
        boundary : {'periodic', 'reflect', 'constant'}
            How the image is extended beyond its boundary (default is 'periodic'),
            as in :meth:`gaussian_filter`: 'reflect' reflects about the edge of the
            last pixel.
        cval : float, optional
            Constant value used when ``boundary`` is ``'constant'`` (default 0.0).

        Returns
        -------
        filtered : same type as input
            The filtered measurement(s).

        Notes
        -----
        The Lorentzian kernel is parameterized by its half-width at half-maximum
        (HWHM) γ (``half_width``). The corresponding full-width at half-maximum
        is FWHM_L = 2γ.

        Note that :meth:`gaussian_filter` uses the standard deviation σ as its
        width parameter. For the same FWHM one needs γ = FWHM / 2 whereas
        σ = FWHM / (2√(2 ln 2)) ≈ FWHM / 2.3548.
        """
        xp = get_array_module(self.array)

        # 'reflect' is about the edge of the last pixel, the edge sample being
        # repeated, as in gaussian_filter (scipy.ndimage's 'reflect'). That is
        # numpy.pad's 'symmetric' and dask's map_overlap 'reflect'; numpy.pad's
        # own 'reflect' mirrors about the last pixel centre (scipy's 'mirror').
        if boundary == "periodic":
            mode = "wrap"
        elif boundary == "reflect":
            mode = "symmetric"
        elif boundary == "constant":
            mode = "constant"
        else:
            raise ValueError(
                f"boundary must be 'periodic', 'reflect', or 'constant', got {boundary!r}"
            )

        if np.isscalar(half_width):
            half_width = (half_width,) * 2

        hw_pixels = tuple(
            _width_in_pixels(hw, d) for hw, d in zip(half_width, self.sampling)
        )

        # Two spatial axes are the trailing dims; build a true 2-D kernel.
        axes = (self.array.ndim - 2, self.array.ndim - 1)
        kernel_2d = _lorentzian_kernel_2d(hw_pixels, truncate)

        if self.is_lazy:
            depth = [0] * self.array.ndim
            depth[axes[0]] = min(kernel_2d.shape[0] // 2, self.shape[axes[0]])
            depth[axes[1]] = min(kernel_2d.shape[1] // 2, self.shape[axes[1]])

            # dask.array.map_overlap's own `boundary` only understands
            # 'reflect'/'periodic'/'nearest'/'none' or a numeric fill value --
            # not the string "constant" -- so translate that one case to the
            # actual fill value it expects.
            dask_boundary = cval if boundary == "constant" else boundary

            array = da.map_overlap(
                functools.partial(
                    _apply_convolve_2d_on_axes,
                    kernel_2d=kernel_2d,
                    axes=axes,
                    mode=mode,
                    cval=cval,
                ),
                self.array,
                depth=tuple(depth),
                boundary=dask_boundary,
                meta=xp.array((), dtype=self.array.dtype),
            )
        else:
            # Use FFT-based convolution: cost is independent of kernel size,
            # which matters because the heavy-tailed Lorentzian kernel can
            # easily be comparable in size to the image itself. The helper
            # dispatches to scipy.signal or cupyx.scipy.signal based on the
            # array's backend.
            array = _apply_convolve_2d_on_axes(
                self.array, kernel_2d, axes=axes, mode=mode, cval=cval
            )

        kwargs = self._copy_kwargs(exclude=("array",))
        kwargs["array"] = array
        return self.__class__(**kwargs)

    def voigtian_filter(
        self,
        gaussian_sigma: float | tuple[float, float],
        lorentzian_gamma: float | tuple[float, float],
        truncate: float = 10.0,
        boundary: str = "periodic",
        cval: float = 0.0,
    ):
        """
        Apply a 2D Voigtian filter to measurements.

        The Voigt profile is the convolution of a Gaussian and a Lorentzian.
        Exploiting the associativity of convolution, the filter is implemented
        as :meth:`gaussian_filter` followed by :meth:`lorentzian_filter`, which
        uses the true 2-D (non-separable) Lorentzian kernel and therefore
        avoids the cross-shaped artefacts a naively separable Voigt filter
        would produce.

        Parameters
        ----------
        gaussian_sigma : float or two float
            Standard deviation (σ) of the Gaussian component in physical units
            (Å for real-space images, 1/Å for diffraction patterns). If given
            as a single number it is equal for both axes.
        lorentzian_gamma : float or two float
            Half-width at half-maximum (HWHM, γ) of the Lorentzian component in
            physical units. If given as a single number it is equal for both axes.
        truncate : float, optional
            Truncate the Lorentzian component at this many half-widths
            (default is 10.0). The Gaussian component uses the SciPy default
            (4·σ).
        boundary : {'periodic', 'reflect', 'constant'}
            How the image is extended beyond its boundary (default is 'periodic'),
            as in :meth:`gaussian_filter`: 'reflect' reflects about the edge of the
            last pixel.
        cval : float, optional
            Constant value used when ``boundary`` is ``'constant'`` (default 0.0).

        Returns
        -------
        filtered : same type as input
            The filtered measurement(s).

        Notes
        -----
        The Voigt kernel has two independent width parameters:

        * ``gaussian_sigma`` (σ): standard deviation of the Gaussian component,
          FWHM_G = 2√(2 ln 2)·σ ≈ 2.3548·σ.
        * ``lorentzian_gamma`` (γ): half-width at half-maximum (HWHM) of the
          Lorentzian component, FWHM_L = 2γ.

        Because the two components use different parameterizations, σ and γ are
        *not* directly comparable: for the same FWHM, γ = FWHM / 2 whereas
        σ = FWHM / (2√(2 ln 2)) ≈ FWHM / 2.3548.
        """
        return self.gaussian_filter(
            gaussian_sigma, boundary=boundary, cval=cval
        ).lorentzian_filter(
            lorentzian_gamma, truncate=truncate, boundary=boundary, cval=cval
        )

    def pseudo_voigtian_filter(
        self,
        gaussian_sigma: float | tuple[float, float],
        lorentzian_gamma: float | tuple[float, float],
        eta: float,
        truncate: float = 10.0,
        boundary: str = "periodic",
        cval: float = 0.0,
    ):
        """
        Apply a 2D pseudo-Voigtian filter to measurements.

        The pseudo-Voigt profile is a weighted linear sum of a Gaussian and a
        Lorentzian — PV = (1-η)·G + η·L — as proposed by Nguyen et al. (2014).
        Exploiting the linearity of convolution, the filter is implemented as
        the linear combination of :meth:`gaussian_filter` and
        :meth:`lorentzian_filter`, which uses the true 2-D (non-separable)
        Lorentzian kernel and therefore avoids the cross-shaped artefacts a
        naively separable filter would produce.

        Parameters
        ----------
        gaussian_sigma : float or two float
            Standard deviation (σ) of the Gaussian component in physical units
            (Å for real-space images, 1/Å for diffraction patterns). If given
            as a single number it is equal for both axes.
        lorentzian_gamma : float or two float
            Half-width at half-maximum (HWHM, γ) of the Lorentzian component in
            physical units. If given as a single number it is equal for both axes.
        eta : float
            Lorentzian mixing fraction η ∈ [0, 1]. η = 0 gives a pure Gaussian
            (equivalent to :meth:`gaussian_filter`); η = 1 gives a pure
            Lorentzian (equivalent to :meth:`lorentzian_filter`).
        truncate : float, optional
            Truncate the Lorentzian component at this many half-widths
            (default 10.0). The Gaussian component uses the SciPy default (4·σ).
        boundary : {'periodic', 'reflect', 'constant'}
            How the image is extended beyond its boundary (default is 'periodic'),
            as in :meth:`gaussian_filter`: 'reflect' reflects about the edge of the
            last pixel.
        cval : float, optional
            Constant value used when ``boundary`` is ``'constant'`` (default 0.0).

        Returns
        -------
        filtered : same type as input
            The filtered measurement(s).

        Notes
        -----
        Width parameterization:

        * ``gaussian_sigma`` (σ): standard deviation; FWHM_G = 2√(2 ln 2)·σ ≈ 2.3548·σ.
        * ``lorentzian_gamma`` (γ): HWHM; FWHM_L = 2γ.

        For the same FWHM, γ = FWHM / 2 whereas σ = FWHM / (2√(2 ln 2)) ≈ FWHM / 2.3548.
        """
        if eta == 0.0:
            return self.gaussian_filter(gaussian_sigma, boundary=boundary, cval=cval)
        if eta == 1.0:
            return self.lorentzian_filter(
                lorentzian_gamma, truncate=truncate, boundary=boundary, cval=cval
            )

        g = self.gaussian_filter(gaussian_sigma, boundary=boundary, cval=cval)
        l = self.lorentzian_filter(
            lorentzian_gamma, truncate=truncate, boundary=boundary, cval=cval
        )
        kwargs = self._copy_kwargs(exclude=("array",))
        kwargs["array"] = (1.0 - eta) * g.array + eta * l.array
        return self.__class__(**kwargs)

    def interpolate_line_at_position(
        self,
        center: tuple[float, float] | Atom,
        angle: float,
        extent: float,
        gpts: Optional[int] = None,
        sampling: Optional[float] = None,
        width: float = 0.0,
        order: int = 3,
        endpoint: bool = True,
    ):
        """
        Interpolate image(s) along a line centered at a specified position.

        Parameters
        ----------
        center : two float
            Center position of the line [Å]. May be given as an Atom.
        angle : float
            Angle of the line [deg.].
        extent : float
            Extent of the line [Å].
        gpts : int
            Number of grid points along the line.
        sampling : float
            Sampling of grid points along the line [Å].
        width : float, optional
            The interpolation is averaged across a perpendicular distance equal to
            this width, centred on the line (see :meth:`interpolate_line`).
        order : int, optional
            The spline interpolation order.
        endpoint : bool
            Sets whether the ending position is included or not.

        Returns
        -------
        line_profiles : RealSpaceLineProfiles or ReciprocalSpaceProfiles
            The interpolated line(s).
        """

        from abtem.scan import LineScan

        scan = LineScan.at_position(center=center, extent=extent, angle=angle)

        return self.interpolate_line(
            scan.start,
            scan.end,
            gpts=gpts,
            sampling=sampling,
            width=width,
            order=order,
            endpoint=endpoint,
        )

    def show(
        self,
        ax: Optional[Axes] = None,
        cbar: bool = False,
        cmap: Optional[str] = None,
        vmin: Optional[float] = None,
        vmax: Optional[float] = None,
        power: float = 1.0,
        logscale: bool = False,
        common_color_scale: bool = False,
        explode: bool | Sequence[int] = (),
        overlay: bool | Sequence[int] = (),
        figsize: Optional[tuple[int, int]] = None,
        title: bool | str = True,
        suptitle: Optional[str] = None,
        units: Optional[str] = None,
        interact: bool = False,
        display: bool = True,
        **kwargs,
    ) -> Visualization:
        """
        Show the image(s) using matplotlib.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            If given the plots are added to the axis. This is not available for exploded
            plots.
        cbar : bool, optional
            Add colorbar(s) to the image(s). The size and padding of the colorbars may
            be adjusted using the `set_cbar_size` and `set_cbar_padding` methods.
        cmap : str, optional
            Matplotlib colormap name used to map scalar data to colors. If the
            measurement is complex the colormap must be one of 'hsv' or 'hsluv'.
        vmin : float, optional
            Minimum of the intensity color scale. Default is the minimum of the array
            values.
        vmax : float, optional
            Maximum of the intensity color scale. Default is the maximum of the array
            values.
        power : float
            Show image on a power scale. Cannot be used together with ``logscale``.
        logscale : bool
            If True, show image on a logarithmic intensity scale. Cannot be used
            together with ``power != 1.0``.
        common_color_scale : bool, optional
            If True all images in an image grid are shown on the same colorscale, and a
            single colorbar is created (if it is requested). Default is False.
        explode : bool, optional
            If True, a grid of images is created for all the items of the last two
            ensemble axes. If False, the first ensemble item is shown. May be given as a
            sequence of axis indices to create a grid of images from the specified axes.
            The default is determined by the axis metadata.
        overlay : bool or sequence of int, optional
            If True, all line profiles in the ensemble are shown in a single plot.
            If False, only the first ensemble item is shown. May be given as a sequence
            of axis indices to specify which line profiles in the ensemble to show
            together. The default is determined by the axis metadata.
        figsize : two int, optional
            The figure size given as width and height in inches, passed to
            `matplotlib.pyplot.figure`.
        title : bool or str, optional
            Set the column title of the images. If True is given instead of a string the
            title will be given by the
            value corresponding to the "name" key of the axes metadata dictionary, if
            this item exists.
        suptitle : str, optional
            An overall title for the whole figure (``Figure.suptitle``), distinct from
            the per-panel/column titles set by ``title``. Not set by default.
        units : str
            The units used for the x and y axes. The given units must be compatible with
            the axes of the images.
        interact : bool
            If True, create an interactive visualization. This requires enabling the
            ipympl Matplotlib backend.
        display : bool, optional
            If True (default) the figure is displayed immediately.

        Returns
        -------
        measurement_visualization_2d : VisualizationImshow
        """

        visualization = Visualization(
            measurement=self,
            ax=ax,
            common_scale=common_color_scale,
            figsize=figsize,
            title=title,
            suptitle=suptitle,
            aspect=True,
            share_x=True,
            share_y=True,
            explode=explode,
            overlay=overlay,
            interactive=not interact and display,
            value_limits=(vmin, vmax),
            power=power,
            logscale=logscale,
            cmap=cmap,
            cbar=cbar,
            units=units,
            **kwargs,
        )

        if interact:
            from abtem.visualize.widgets import ImageGUI

            visualization.interact(ImageGUI, display=display)

        return visualization


class Images(_BaseMeasurement2D):
    """
    A collection of 2D measurements such as HRTEM or STEM-ADF images. May be used to
    represent a reconstructed phase.

    Parameters
    ----------
    array : numpy.ndarray
        2D or greater array containing data of type `float` or `complex`. The
        second-to-last and last
        dimensions are the image `y`- and `x`-axis, respectively.
    sampling : two float
        Lateral sampling of images in `x` and `y` [Å].
    ensemble_axes_metadata : list of AxisMetadata, optional
        List of metadata associated with the ensemble axes. The length and item order
        must match the ensemble axes.
    metadata : dict, optional
        A dictionary defining measurement metadata.
    """

    def __init__(
        self,
        array: da.core.Array | np.array,
        sampling: float | tuple[float, float],
        ensemble_axes_metadata: Optional[list[AxisMetadata]] = None,
        metadata: Optional[Dict] = None,
    ):
        if np.isscalar(sampling):
            sampling = (float(sampling),) * 2
        else:
            sampling = float(sampling[0]), float(sampling[1])

        self._sampling = sampling

        super().__init__(
            array=array,
            ensemble_axes_metadata=ensemble_axes_metadata,
            metadata=metadata,
        )

    @classmethod
    def from_array_and_metadata(
        cls,
        array: np.ndarray | da.core.Array,
        axes_metadata: list[AxisMetadata],
        metadata: Optional[dict] = None,
    ) -> "Images":
        """
        Creates an image from a given array and metadata.

        Parameters
        ----------
        array : array
            Complex array defining one or more 2D wave functions. The second-to-last and
            last dimensions are the `y`- and `x`-axis.
        axes_metadata : list of AxesMetadata
            Axis metadata for each axis. The axis metadata must be compatible with the
            shape of the array. The last two axes must be RealSpaceAxis.
        metadata : dict
            A dictionary defining the measurement metadata.

        Returns
        -------
        images : Images
            Images from the array and metadata.
        """
        x_axis, y_axis = axes_metadata[-2:]

        if isinstance(x_axis, LinearAxis) and isinstance(y_axis, LinearAxis):
            sampling = (x_axis.sampling, y_axis.sampling)
        else:
            raise RuntimeError()

        return cls(
            array,
            sampling=sampling,
            ensemble_axes_metadata=axes_metadata[:-2],
            metadata=metadata,
        )

    def _get_1d_equivalent(self):
        return RealSpaceLineProfiles

    @property
    def _area_per_pixel(self):
        return np.prod(self.sampling)

    @property
    def sampling(self) -> tuple[float, float]:
        return self._sampling

    @property
    def offset(self) -> tuple[float, float]:
        return 0.0, 0.0

    @property
    def extent(self) -> tuple[float, float]:
        return (
            self.sampling[0] * self.base_shape[0],
            self.sampling[1] * self.base_shape[1],
        )

    @property
    def coordinates(self) -> tuple[np.ndarray, np.ndarray]:
        """Coordinates of pixels in `x` and `y` [Å]."""
        x = np.arange(self.shape[-2]) * self.sampling[0]
        y = np.arange(self.shape[-1]) * self.sampling[1]
        return x, y

    @property
    def base_axes_metadata(self) -> list[AxisMetadata]:
        return [
            RealSpaceAxis(
                label="x", sampling=self.sampling[0], units="Å", tex_label="$x$"
            ),
            RealSpaceAxis(
                label="y", sampling=self.sampling[1], units="Å", tex_label="$y$"
            ),
        ]

    def integrate_disc(self, position: np.ndarray, radius: float) -> float:
        """
        Integrate the values of the images on a disc-shaped region.

        Parameters
        ----------
        position : two floats
            Center of disc-shaped integration region [Å].
        radius : float
            Radius of disc-shaped integration region [Å].

        Returns
        -------
        float
            Integral value.
        """

        return integrate_disc(self, position=position, radius=radius)

    def integrate_gradient(self):
        """
        Calculate integrated gradients. Requires complex images whose real and imaginary
        parts represent the `x` and `y` components of a gradient. The gradient
        determines the result only up to a constant; each image of an ensemble is
        shifted so that its minimum is zero.

        Returns
        -------
        integrated_gradient : Images
            The integrated gradient.
        """
        self._check_is_complex()
        if self.is_lazy:
            xp = get_array_module(self.array)
            array = self.no_base_chunks().array
            array = array.map_blocks(
                _integrate_gradient_2d,
                sampling=self.sampling,
                # Real on purpose, unlike the dtype-preserving map_blocks
                # elsewhere: the input is required to be complex (its real and
                # imaginary parts are the two gradient components) and
                # _integrate_gradient_2d returns xp.real(...) of the result,
                # in the precision of the gradient.
                meta=xp.array((), dtype=np.finfo(self.array.dtype).dtype),
            )
        else:
            array = _integrate_gradient_2d(self.array, sampling=self.sampling)

        kwargs = self._copy_kwargs(exclude=("array",))
        kwargs["array"] = array
        kwargs["metadata"].update({"label": "iCOM", "units": "arb. unit"})
        return self.__class__(**kwargs)

    def crop(
        self,
        extent: tuple[float, float],
        offset: tuple[float, float] = (0.0, 0.0),
        centered: bool = False,
    ):
        """
        Crop images to a smaller extent.

        Parameters
        ----------
        extent : tuple of float
            Extent of rectangular cropping region in `x` and `y` [Å].
        offset : tuple of float
            Lower corner of cropping region in `x` and `y` [Å] (default is (0,0)).

        Returns
        -------
        cropped_images : Images
            The cropped images.
        """
        if centered and offset == (0.0, 0.0):
            offset = (
                self.extent[0] / 2 - extent[0] / 2,
                self.extent[1] / 2 - extent[1] / 2,
            )
        elif centered:
            raise ValueError("Offset is not used when centered is True.")

        if extent[0] > self.extent[0] or extent[1] > self.extent[1]:
            raise ValueError("Extent must be smaller than the original extent.")

        offset = (
            int(np.round(self.base_shape[0] * offset[0] / self.extent[0])),
            int(np.round(self.base_shape[1] * offset[1] / self.extent[1])),
        )
        new_shape = (
            int(np.round(self.base_shape[0] * extent[0] / self.extent[0])),
            int(np.round(self.base_shape[1] * extent[1] / self.extent[1])),
        )

        array = self.array[
            ...,
            offset[0] : offset[0] + new_shape[0],
            offset[1] : offset[1] + new_shape[1],
        ]

        kwargs = self._copy_kwargs(exclude=("array",))
        kwargs["array"] = array
        return self.__class__(**kwargs)

    @staticmethod
    def _interpolate_spline(array, old_gpts, new_gpts, pad_mode, order, cval):
        xp = get_array_module(array)
        x = xp.linspace(0.0, old_gpts[0], new_gpts[0], endpoint=False)
        y = xp.linspace(0.0, old_gpts[1], new_gpts[1], endpoint=False)
        positions = xp.meshgrid(x, y, indexing="ij")
        positions = xp.stack(positions, axis=-1)
        return _interpolate_stack(array, positions, pad_mode, order=order, cval=cval)

    def interpolate(
        self,
        sampling: Optional[float | tuple[float, float]] = None,
        gpts: Optional[int | tuple[int, int]] = None,
        method: str = "fft",
        boundary: str = "periodic",
        order: int = 3,
        normalization: str = "values",
        cval: float = 0.0,
    ) -> Images:
        """
        Interpolate images producing equivalent images with a different sampling.
        Either 'sampling' or 'gpts' must be provided (but not both).

        Parameters
        ----------
        sampling : float or two float
            Sampling of images after interpolation in `x` and `y` [Å].
        gpts : int or two int
            Number of grid points of images after interpolation in `x` and `y`.
            Do not use if 'sampling' is used.
        method : {'fft', 'spline'}
            The interpolation method.

                ``fft`` :
                    Interpolate by cropping or zero-padding in reciprocal space.
                    This method should be preferred for periodic images.

                ``spline`` :
                    Interpolate using spline interpolation. This method should be
                    preferred for non-periodic images.

        boundary : {'periodic', 'reflect', 'constant'}
            The boundary parameter determines how the input array is extended beyond its
            boundaries for spline interpolation.

                ``periodic`` :
                    The images are extended by wrapping around to the opposite edge.
                    Use this mode for periodic images (default).

                ``reflect`` :
                    The images are extended by reflecting about the edge of the last
                    pixel.

                ``constant`` :
                    The images are extended by filling all values beyond the edge with
                    the same constant value, defined by the 'cval' parameter.

        order : int
            The order of the spline interpolation (default is 3). The order has to be in
            the range 0-5.
        normalization : {'values', 'amplitude'}
            The normalization parameter determines which quantity is preserved after
            normalization.

                ``values`` :
                    The pixel-wise values of the images are preserved.

                ``intensity`` :
                    The total intensity of the images is preserved.

        cval : scalar, optional
            Value to fill past edges in spline interpolation input if boundary is
            'constant' (default is 0.0).

        Returns
        -------
        interpolated_images : Images
            The interpolated images.
        """
        if method == "fft" and boundary != "periodic":
            raise ValueError(
                "Only periodic boundaries available for FFT interpolation."
            )

        if sampling is None and gpts is None:
            raise ValueError()

        if gpts is None and sampling is not None:
            gpts = _image_resampling_gpts(self.extent, sampling)

        elif gpts is not None:
            if np.isscalar(gpts):
                gpts = (gpts,) * 2
        else:
            raise ValueError()

        xp = get_array_module(self.array)

        sampling = (self.extent[0] / gpts[0], self.extent[1] / gpts[1])

        if boundary == "periodic":
            boundary = "grid-wrap"

        array = None
        if self.is_lazy:
            array = self.no_base_chunks().array
            if method == "fft":
                array = array.map_blocks(
                    fft_interpolate,
                    new_shape=gpts,
                    normalization=normalization,
                    chunks=array.chunks[:-2] + ((gpts[0],), (gpts[1],)),
                    # fft_interpolate works in the configured precision
                    meta=xp.array(
                        (), dtype=get_dtype(complex=np.iscomplexobj(self.array))
                    ),
                )

            elif method == "spline":
                array = array.map_blocks(
                    self._interpolate_spline,
                    old_gpts=self.shape[-2:],
                    new_gpts=gpts,
                    order=order,
                    cval=cval,
                    pad_mode=boundary,
                    chunks=array.chunks[:-2] + ((gpts[0],), (gpts[1],)),
                    meta=xp.array((), dtype=self.array.dtype),
                )

        else:
            if method == "fft":
                array = fft_interpolate(self.array, gpts, normalization=normalization)
            elif method == "spline":
                array = self._interpolate_spline(
                    self.array,
                    old_gpts=self.shape[-2:],
                    new_gpts=gpts,
                    pad_mode=boundary,
                    order=order,
                    cval=cval,
                )

        if array is None:
            raise RuntimeError()

        kwargs = self._copy_kwargs(exclude=("array",))
        kwargs["sampling"] = sampling
        kwargs["array"] = array
        return self.__class__(**kwargs)

    def tile(self, repetitions: tuple[int, int]) -> Images:
        """
        Tile image(s).

        Parameters
        ----------
        repetitions : tuple of int
            The number of repetitions of the images along the `x`- and `y`-axis,
            respectively.

        Returns
        -------
        tiled_images : Images
            The tiled image(s).
        """
        if len(repetitions) != 2:
            raise RuntimeError()
        kwargs = self._copy_kwargs(exclude=("array",))
        kwargs["array"] = np.tile(
            self.array, (1,) * (len(self.array.shape) - 2) + repetitions
        )
        return self.__class__(**kwargs)

    def scan_noise(
        self,
        dwell_time: float,
        flyback_time: float,
        rms_power: float,
        max_frequency: float = 500.0,
        num_components: int = 200,
        seed: Optional[int] = None,
    ):
        """
        Apply scan noise to images.

        Parameters
        ----------
        dwell_time : float
            Dwell time of the beam [s].
        flyback_time : float
            Flyback time of the beam [s].
        rms_power : float
            Strength of the scan distortion: the FWHM of the local
            magnification deviation across the frame, in percent (235.5 times
            its RMS value).
        max_frequency : float
            Maximum frequency of the scan noise [Hz].
        num_components : int
            Number of random frequency components in each of the x and y
            distortions. Default is 200.
        seed : int, optional
            Seed for the random distortion. If given, the result has a sample
            axis of length 1.
        """
        transform = ScanNoiseTransform(
            dwell_time=dwell_time,
            flyback_time=flyback_time,
            rms_power=rms_power,
            max_frequency=max_frequency,
            num_components=num_components,
            seeds=seed,
        )
        return transform.apply(self)

    @staticmethod
    def _diffractograms(array):
        xp = get_array_module(array)
        array = xp.fft.fft2(array)
        return xp.fft.fftshift(xp.abs(array), axes=(-2, -1))

    def diffractograms(self) -> DiffractionPatterns:
        """
        Calculate diffractograms (i.e. power spectra) from image(s).

        Returns
        -------
        diffractograms : DiffractionPatterns
            Diffractograms of image(s).
        """
        xp = get_array_module(self.array)

        if self.is_lazy:
            array = self.no_base_chunks().array
            # Real on purpose, unlike the dtype-preserving map_blocks
            # elsewhere: _diffractograms returns xp.abs(...), so the output is
            # a power spectrum even when the image itself is complex, with the
            # precision of the image's FFT.
            array = array.map_blocks(
                self._diffractograms,
                meta=xp.array((), dtype=np.finfo(_fft_dtype(self.array.dtype)).dtype),
            )
        else:
            array = self._diffractograms(self.array)

        sampling = 1 / self.extent[0], 1 / self.extent[1]
        return DiffractionPatterns(
            array=array,
            sampling=sampling,
            fftshift=True,  # _diffractograms fftshifts
            ensemble_axes_metadata=self.ensemble_axes_metadata,
            metadata=self.metadata,
        )

    # def _plot_base_axes_metadata(self, units: str = None):
    #     return self.base_axes_metadata


class _BaseMeasurement1D(BaseMeasurements):
    _base_dims = 1

    def __init__(
        self,
        array: np.ndarray,
        sampling: Optional[float] = None,
        ensemble_axes_metadata: Optional[list[AxisMetadata]] = None,
        metadata: Optional[dict] = None,
    ):
        self._sampling = sampling

        super().__init__(
            array=array,
            ensemble_axes_metadata=ensemble_axes_metadata,
            metadata=metadata,
        )

    @property
    def _area_per_pixel(self):
        raise RuntimeError("Cannot infer pixel area from metadata.")

    @classmethod
    def from_array_and_metadata(
        cls,
        array: np.ndarray,
        axes_metadata: list[AxisMetadata],
        metadata: Optional[dict] = None,
    ) -> Self:
        """
        Creates line profile(s) from a given array and metadata.

        Parameters
        ----------
        array : array
            Complex array defining one or more 1D line profiles.
        axes_metadata : list of AxesMetadata
            Axis metadata for each axis. The axis metadata must be compatible with the
            shape of the array. The last two axes must be RealSpaceAxis.
        metadata : dict, optional
            A dictionary defining the measurement metadata.

        Returns
        -------
        line_profiles : RealSpaceLineProfiles
            Line profiles from the array and metadata.
        """
        x_axis = axes_metadata[-1]
        if isinstance(x_axis, LinearAxis):
            sampling = x_axis.sampling
        else:
            raise RuntimeError()

        axes_metadata = axes_metadata[:-1]
        return cls(
            array,
            sampling=sampling,
            ensemble_axes_metadata=axes_metadata,
            metadata=metadata,
        )

    @property
    def extent(self) -> float:
        """
        Extent of measurements [Å] or [1/Å].
        """
        return self.sampling * self.shape[-1]

    @property
    def sampling(self) -> float:
        """
        Extent of measurements [Å] or [1/Å].
        """
        return self._sampling

    @property
    @abstractmethod
    def base_axes_metadata(self) -> list[RealSpaceAxis | ReciprocalSpaceAxis]:
        pass

    def _line_scan(self, sampling=None):
        start, end = self.metadata["start"], self.metadata["end"]
        from abtem.scan import LineScan

        return LineScan(start=start, end=end, sampling=sampling)

    def _add_to_plot(self, *args, **kwargs):
        if not all(key in self.metadata for key in ("start", "end")):
            raise RuntimeError(
                "The metadata does not contain the keys 'start' and 'end'"
            )

        if "width" in self.metadata:
            kwargs["width"] = self.metadata["width"]

        self._line_scan().add_to_plot(*args, **kwargs)

    @staticmethod
    def _calculate_widths(array, sampling, height):
        xp = get_array_module(array)
        array = array - xp.max(array, axis=-1, keepdims=True) * height

        widths = xp.zeros(array.shape[:-1], dtype=get_dtype(complex=False))
        for i in np.ndindex(array.shape[:-1]):
            zero_crossings = xp.where(xp.diff(xp.sign(array[i]), axis=-1))[0]
            left, right = zero_crossings[0], zero_crossings[-1]
            widths[i] = (right - left) * sampling

        return widths

    def width(self, height: float = 0.5):
        """
        Calculate the width of line(s) at a given height, e.g. full width at half
        maximum (the default).

        Parameters
        ----------
        height : float
            Fractional height at which the width is calculated.

        Returns
        -------
        width : float
            The calculated width.
        """

        if self.is_lazy:
            return self.array.map_blocks(
                self._calculate_widths,
                drop_axis=(len(self.array.shape) - 1,),
                # A width is real whatever the profile is, but it still has
                # to follow the configured precision.
                dtype=get_dtype(complex=False),
                sampling=self.sampling,
                height=height,
            )
        else:
            return self._calculate_widths(self.array, self.sampling, height)

    @staticmethod
    def _interpolate(array, gpts, endpoint, order):
        xp = get_array_module(array)
        map_coordinates = get_ndimage_module(array).map_coordinates

        old_shape = array.shape
        array = array.reshape((-1, array.shape[-1]))

        array = xp.pad(array, ((0,) * 2, (3,) * 2), mode="wrap")
        new_points = xp.linspace(3.0, array.shape[-1] - 3.0, gpts, endpoint=endpoint)[
            None
        ]

        # Follow the input dtype: hardcoding float32 downgrades a float64
        # profile and makes map_coordinates reject a complex one outright
        # ("output must have complex dtype").
        new_array = xp.zeros(array.shape[:-1] + (gpts,), dtype=array.dtype)
        for i in range(len(array)):
            # By keyword: Metal's map_coordinates is SciPy's run on the host, and
            # takes `output` only as a keyword. Passed positionally it is copied
            # to the host like any other argument, written there and discarded.
            member = _cupy_double_precision(array[i])
            map_coordinates(member, new_points, output=new_array[i], order=order)

        return new_array.reshape(old_shape[:-1] + (gpts,))

    def interpolate(
        self,
        sampling: Optional[float] = None,
        gpts: Optional[int] = None,
        order: int = 3,
        endpoint: bool = False,
    ) -> BaseMeasurementsSubclass:
        """
        Interpolate line profile(s) producing equivalent line profile(s) with a
        different sampling. Either 'sampling' or 'gpts' must be provided (but not both).

        Parameters
        ----------
        sampling : float, optional
            Sampling of line profiles after interpolation [Å].
        gpts : int, optional
            Number of grid points of line profiles after interpolation. Do not use if
            'sampling' is used.
        order : int, optional
            The order of the spline interpolation (default is 3). The order has to be in
            the range 0-5.
        endpoint : bool, optional
            If True, end is the last position. Otherwise, it is not included.
            Default is False.

        Returns
        -------
        interpolated_profiles : RealSpaceLineProfiles
            The interpolated line profile(s).
        """

        xp = get_array_module(self.array)

        if (gpts is not None) and (sampling is not None):
            raise RuntimeError()

        if sampling is None and gpts is None:
            sampling = self.sampling

        if gpts is None:
            gpts = max(safe_ceiling_int(self.extent / sampling), 1)

        if sampling is None:
            sampling = self.extent / gpts

        if self.is_lazy:
            array = self.no_base_chunks().array
            array = array.map_blocks(
                self._interpolate,
                gpts=gpts,
                endpoint=endpoint,
                order=order,
                chunks=array.chunks[:-1] + (gpts,),
                meta=xp.array((), dtype=self.array.dtype),
            )
        else:
            array = self._interpolate(self.array, gpts, endpoint, order)

        kwargs = self._copy_kwargs(exclude=("array",))
        kwargs["array"] = array
        kwargs["sampling"] = sampling
        return self.__class__(**kwargs)

    def show(
        self,
        ax: Optional[Axes] = None,
        common_scale: bool = True,
        explode: bool | Sequence[int] = False,
        overlay: Optional[bool | Sequence[int]] = None,
        figsize: Optional[tuple[int, int]] = None,
        title: str | bool = True,
        units: Optional[str] = None,
        legend: bool = False,
        interact: bool = False,
        display: bool = True,
        **kwargs,
    ) -> Visualization:
        """
        Show the reciprocal-space line profile(s) using matplotlib.

        Parameters
        ----------
        ax : matplotlib Axes, optional
            If given the plots are added to the Axes. This is not available for image
            grids.
        common_scale : bool
            If True all plots are shown with a common y-axis. Default is False.
        explode : bool or sequence of bool, optional
            If True, a grid of plots is created for all the items of the last two
            ensemble axes. If False, only the one plot is created. May be given as a
            sequence of axis indices to create a grid of plots from the specified
            axes. The default is determined by the axis metadata.
        overlay : bool or sequence of int, optional
            If True, all line profiles in the ensemble are shown in a single plot.
            If False, only the first ensemble item is shown. May be given as a sequence
            of axis indices to specify which line profiles in the ensemble to show
            together. The default is determined by the axis metadata.
        figsize : two int, optional
            The figure size given as width and height in inches, passed to
            `matplotlib.pyplot.figure`.
        title : bool or str, optional
            Set the column title of the plots. If True is given instead of a string the
            title will be given by the value corresponding to the "name" key of the axes
            metadata dictionary, if this item exists.
        legend : bool
            Add a legend to the plot. The labels will be derived from
        units : str, optional
            The units used for the x-axis. The given units must be compatible.
        interact : bool
            If True, create an interactive visualization. This requires enabling the
            `ipympl` Matplotlib backend.
        display : bool, optional
            If True (default) the figure is displayed immediately.

        Returns
        -------
        visualization : Visualization
        """

        if overlay is None and explode is False:
            overlay = True
        elif overlay is False or overlay is None:
            overlay = ()

        visualization = Visualization(
            measurement=self,
            ax=ax,
            figsize=figsize,
            title=title,
            aspect=False,
            share_x=True,
            share_y=common_scale,
            explode=explode,
            overlay=overlay,
            interactive=not interact and display,
            legend=legend,
            common_scale=common_scale,
            units=units,
            **kwargs,
        )

        if interact:
            from abtem.visualize.widgets import LinesGUI

            visualization.interact(LinesGUI, display=display)

        if common_scale is False and visualization._explode:
            visualization.axes.set_sizes(padding=0.8)

        return visualization


class RealSpaceLineProfiles(_BaseMeasurement1D):
    """
    A collection of real-space line profile(s).

    Parameters
    ----------
    array : numpy.ndarray
        1D or greater array containing data of type `float` or `complex`.
    sampling : float
        Sampling of line profiles [Å].
    ensemble_axes_metadata : list of AxisMetadata, optional
        List of metadata associated with the ensemble axes. The length and item order
        must match the ensemble axes.
    metadata : dict, optional
        A dictionary defining measurement metadata.
    """

    def __init__(
        self,
        array: np.ndarray,
        sampling: Optional[float] = None,
        ensemble_axes_metadata: Optional[list[AxisMetadata]] = None,
        metadata: Optional[dict] = None,
    ):
        super().__init__(
            array=array,
            sampling=sampling,
            ensemble_axes_metadata=ensemble_axes_metadata,
            metadata=metadata,
        )

    @property
    def base_axes_metadata(self) -> list[RealSpaceAxis]:
        return [
            RealSpaceAxis(label="r", sampling=self.sampling, units="Å", tex_label="$r$")
        ]

    def tile(self, repetitions: int) -> "RealSpaceLineProfiles":
        """
        Tile line profiles(s).

        Parameters
        ----------
        repetitions : int
            The number of repetitions of the line profiles.

        Returns
        -------
        tiled_line_profiles : RealSpaceLineProfiles
            The tiled line profiles(s).
        """

        kwargs = self._copy_kwargs(exclude=("array",))
        xp = get_array_module(self.array)
        reps = (1,) * (len(self.array.shape) - 1) + (repetitions,)

        if self.is_lazy:
            kwargs["array"] = da.tile(self.array, reps)
        else:
            kwargs["array"] = xp.tile(self.array, reps)

        return self.__class__(**kwargs)

    # def _plot_extent(self, units=None):
    #     scale = get_conversion_factor(units, "Å")
    #     return [0, self.extent * scale]
    #
    # # def _plot_extent(self, units=None):
    # #     scale = {"Å": 1, "nm": 0.1}[_validate_real_space_units(units)]
    # #     return [0, self.extent * scale]
    #
    # def _plot_x_label(self, units=None):
    #     return f"x [{_validate_units(units, 'Å')}]"
    #
    # def _plot_y_label(self, units=None):
    #     return f"y [{_validate_units(units, 'Å')}]"


class ReciprocalSpaceLineProfiles(_BaseMeasurement1D):
    """
    A collection of reciprocal-space line profile(s).

    Parameters
    ----------
    array : numpy.ndarray
        1D or greater array containing data of type `float` or `complex`.
    sampling : float
        Sampling of line profiles [1 / Å].
    ensemble_axes_metadata : list of AxisMetadata, optional
        List of metadata associated with the ensemble axes. The length and item order
        must match the ensemble axes.
    metadata : dict, optional
        A dictionary defining measurement metadata.
    """

    def __init__(
        self,
        array: np.ndarray,
        sampling: Optional[float] = None,
        ensemble_axes_metadata: Optional[list[AxisMetadata]] = None,
        metadata: Optional[dict] = None,
    ):
        super().__init__(
            array=array,
            sampling=sampling,
            ensemble_axes_metadata=ensemble_axes_metadata,
            metadata=metadata,
        )

    @property
    def base_axes_metadata(self) -> list[AxisMetadata]:
        return [
            ReciprocalSpaceAxis(
                label="k", sampling=self.sampling, units="1/Å", tex_label="$k$"
            )
        ]

    @property
    def angular_extent(self):
        """Extent of line profiles given as scattering angels [mrad]."""
        wavelength = energy2wavelength(self._get_energy())
        return self.extent * wavelength * 1e3

    # def _plot_x_label(self, units=None):
    #     return f"x [{_validate_units(units, '1/Å')}]"
    #
    # def _plot_y_label(self, units=None):
    #     return f"y [{_validate_units(units, '1/Å')}]"
    #
    # def _plot_extent(self, units=None):
    #     if units is None:
    #         units = "1/Å"
    #
    #     if units == "mrad":
    #         return [0, self.angular_extent]
    #     elif units == "1/Å":
    #         return [0, self.extent]


def _integrate_gradient_2d(gradient, sampling):
    xp = get_array_module(gradient)
    gx, gy = gradient.real, gradient.imag
    (nx, ny) = gx.shape[-2:]
    # fftfreq is float64: cast it, so that single-precision gradients stay so.
    ikx = xp.fft.fftfreq(nx, d=sampling[0]).astype(gx.dtype)
    iky = xp.fft.fftfreq(ny, d=sampling[1]).astype(gx.dtype)
    grid_ikx, grid_iky = xp.meshgrid(ikx, iky, indexing="ij")
    k = grid_ikx**2 + grid_iky**2
    k[k == 0] = 1e-12
    That = (xp.fft.fft2(gx) * grid_ikx + xp.fft.fft2(gy) * grid_iky) / (2j * np.pi * k)
    T = xp.real(xp.fft.ifft2(That))
    T -= xp.min(T, axis=(-2, -1), keepdims=True)
    return T


def _fourier_space_bilinear_nodes_and_weight(
    old_shape: tuple[int, int],
    new_shape: tuple[int, int],
    old_angular_sampling: tuple[float, float],
    new_angular_sampling: tuple[float, float],
    xp,
    dtype,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    nodes = []
    weights = []

    old_sampling = (
        1 / old_angular_sampling[0] / old_shape[0],
        1 / old_angular_sampling[1] / old_shape[1],
    )
    new_sampling = (
        1 / new_angular_sampling[0] / new_shape[0],
        1 / new_angular_sampling[1] / new_shape[1],
    )

    # In float64 on the host whatever `dtype`: a frequency n / 2 steps from zero
    # rounded to float32 is off by about eps * n / 2 steps, and so is its weight.
    for n, m, r, d in zip(old_shape, new_shape, old_sampling, new_sampling):
        k = np.fft.fftshift(np.fft.fftfreq(n, r))
        k_new = np.fft.fftshift(np.fft.fftfreq(m, d))
        # the node at or below each new frequency; node 0, weight 0 below the first
        node = np.maximum(np.searchsorted(k, k_new, side="right") - 1, 0)
        w = np.maximum(k_new - k[node], 0.0) / (k[1] - k[0])
        nodes.append(xp.asarray(node))
        weights.append(xp.asarray(w, dtype=dtype))

    v, u = nodes
    vw, uw = weights
    v, u, vw, uw = xp.broadcast_arrays(v[:, None], u[None, :], vw[:, None], uw[None, :])
    return v, u, vw, uw


def _gaussian_kernel_1d(sigma: float, truncate: float = 4.0) -> np.ndarray:
    """Build a normalized 1-D Gaussian convolution kernel in pixel units.

    Matches ``scipy.ndimage``'s internal kernel exactly (same radius formula
    and same ``exp(-0.5 * (x / sigma) ** 2)`` profile, normalized to sum to
    one), so an FFT-based convolution built from this kernel reproduces
    ``scipy.ndimage.gaussian_filter``'s per-axis result.

    An axis with ``sigma <= 1e-15`` is treated as a no-op and returns a
    single-tap delta kernel -- matching scipy.ndimage.gaussian_filter's own
    threshold (it skips filtering an axis outright when
    ``sigma <= 1e-15``), which also avoids ``sigma**2`` underflowing to
    0.0 for subnormal sigma and raising a ZeroDivisionError.
    """
    if sigma <= 1e-15:
        return np.array([1.0])

    radius = int(truncate * sigma + 0.5)
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 / sigma**2 * x**2)
    return kernel / kernel.sum()


def _gaussian_kernels_1d(
    sigma_pixels: tuple[float, float],
    truncate: float = 4.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build the pair of normalized 1-D Gaussian kernels (axis 0, axis 1) in
    the dtype configured via ``abtem.config['precision']``.

    The Gaussian is separable, so the filters pass this pair around rather
    than the 2-D outer product: the kernel radius scales with
    ``sigma / sampling`` and can be far larger than the array itself, and the
    dense 2-D kernel would then cost O(radius**2) while every use of it here
    (folding onto the array's own extent, or a separable convolution) only
    needs O(radius).
    """
    dtype = get_dtype(complex=False)
    return (
        _gaussian_kernel_1d(sigma_pixels[0], truncate).astype(dtype),
        _gaussian_kernel_1d(sigma_pixels[1], truncate).astype(dtype),
    )


def _gaussian_kernel_2d(
    sigma_pixels: tuple[float, float],
    truncate: float = 4.0,
) -> np.ndarray:
    """Build a normalized 2-D Gaussian kernel as the outer product of the two
    1-D kernels from :func:`_gaussian_kernels_1d`.

    Prefer passing the 1-D pair itself where possible -- this materializes an
    O(radius**2) array.
    """
    ky, kx = _gaussian_kernels_1d(sigma_pixels, truncate)
    return np.outer(ky, kx).astype(get_dtype(complex=False))


# Threshold below which (1/hw)^2 would overflow float64.
# For the Lorentzian kernel the minimum radius is 1, so the maximum operand
# is x/hw = 1/hw; squaring overflows when hw < 1/sqrt(float_max).
_LORENTZIAN_SAFE_HW = 1.0 / np.sqrt(np.finfo(np.float64).max)  # ≈ 7.5e-155


def _width_in_pixels(width: float, sampling: float) -> float:
    """A filter width [Å] in pixels of `sampling` [Å]. An axis sampled at 0 Å,
    such as that of a scan whose positions coincide (a zero-length line scan), is
    constant along it, so a filter does nothing there: 0 pixels."""
    if sampling == 0.0:
        return 0.0
    return width / sampling


def _lorentzian_kernel_2d(
    hw_pixels: tuple[float, float],
    truncate: float = 10.0,
) -> np.ndarray:
    """Build a normalized 2-D Lorentzian (Cauchy) convolution kernel in pixel units.

    The kernel is the **true** 2-D Lorentzian profile

        L(x, y) = 1 / (1 + (x/γ_x)² + (y/γ_y)²)

    which is **not** separable into a product of 1-D Lorentzians. Filtering with
    a separable Lorentzian (outer product of two 1-D kernels) produces a
    non-rotationally-symmetric impulse response that is several times brighter
    along the axes than along the diagonal at the same radius, manifesting as
    cross-shaped halos around sharp features. This 2-D kernel avoids that
    artefact (it is elliptical when γ_x ≠ γ_y, isotropic when γ_x = γ_y).

    The returned kernel uses the dtype configured via ``abtem.config['precision']``
    (``float32`` or ``float64``), so the filter respects the global precision
    setting.

    Parameters
    ----------
    hw_pixels : tuple of two float
        Half-width at half-maximum along each axis (axis 0, axis 1) in pixel
        units. An axis with HWHM below ``_LORENTZIAN_SAFE_HW`` is treated as
        zero and contributes a delta along that axis.
    truncate : float
        Truncate the kernel at this many half-widths along each axis.
    """
    out_dtype = get_dtype(complex=False)

    hw0, hw1 = hw_pixels

    zero0 = hw0 < _LORENTZIAN_SAFE_HW
    zero1 = hw1 < _LORENTZIAN_SAFE_HW

    if zero0 and zero1:
        return np.array([[1.0]], dtype=out_dtype)

    radius0 = 0 if zero0 else int(np.ceil(truncate * hw0))
    radius1 = 0 if zero1 else int(np.ceil(truncate * hw1))
    # Always compute the kernel in float64 to keep the small-tail values
    # accurate, then cast down to the configured precision at the end.
    y = np.arange(-radius0, radius0 + 1, dtype=np.float64)[:, None]
    x = np.arange(-radius1, radius1 + 1, dtype=np.float64)[None, :]

    denom = np.broadcast_to(np.ones(()), (y.shape[0], x.shape[1])).copy()
    if not zero0:
        denom = denom + (y / hw0) ** 2
    if not zero1:
        denom = denom + (x / hw1) ** 2
    kernel = 1.0 / denom
    return (kernel / kernel.sum()).astype(out_dtype)


def _fold_kernel_1d(kernel_1d, n):
    """Alias a 1-D kernel (center tap at index ``len // 2``) onto a periodic
    domain of length ``n``, summing taps that land on the same residue.

    Uses a one-hot matmul rather than a scatter-add (e.g. bincount): every
    shape involved is already a plain Python int known without touching the
    device, so this stays fully asynchronous. bincount is the wrong tool here
    even though it looks like a natural fit -- it always falls back to a
    slower kernel whenever ``weights`` is passed, and (even given
    ``minlength``) still computes ``int(xp.max(...))`` internally, which
    forces a blocking device sync on every single call.
    """
    xp = get_array_module(kernel_1d)
    m = kernel_1d.shape[0]
    idx = (xp.arange(m) - m // 2) % n
    fold = (idx[:, None] == xp.arange(n)[None, :]).astype(kernel_1d.dtype)
    return kernel_1d @ fold


def _circular_convolve_2d_on_axes(array, kernel_2d, axes, kernels_1d=None):
    """Exact circular (periodic) 2-D convolution via FFT, without ever
    padding ``array``.

    The general pad-then-``'valid'``-fftconvolve approach in
    :func:`_apply_convolve_2d_on_axes` pads ``array`` by the kernel's own
    radius on each side before convolving. For a periodic (``"wrap"``)
    boundary that is not just wasteful but can be catastrophic: the kernel
    radius scales with ``sigma / pixel_sampling`` (or ``half_width /
    sampling``), and the sampling can be far smaller than the array's own
    axis length along ``axes`` -- e.g. a handful of scan positions smoothed
    with sub-pixel-scale sampling -- so the radius can vastly exceed that
    axis length. Padding then inflates that axis (and, multiplicatively,
    every other axis of the resulting buffer) by orders of magnitude, which
    is exactly what caused ``OutOfMemoryError`` on GPU for
    ``gaussian_source_size`` (which always uses ``"wrap"``) even on
    otherwise tiny arrays.

    A period-N domain makes padding unnecessary: wrap-around is already what
    a circular convolution computes, for *any* kernel size, without
    touching the array's own extent. We only need to fold ("alias") the
    kernel's taps onto the array's own ``[0, N)`` index range first -- taps
    that land on the same residue after wrapping around a short axis
    (possibly more than once) simply sum, matching the aliasing
    scipy.ndimage's index-based wrap boundary already does internally.
    """
    xp = get_array_module(array)
    ay, ax = axes
    sy, sx = array.shape[ay], array.shape[ax]

    if kernels_1d is not None:
        # Separable kernel: fold each axis on its own, so the dense O(radius**2)
        # kernel is never built (folding it would only collapse it to (sy, sx)
        # anyway). fold(outer(ky, kx)) == outer(fold(ky), fold(kx)).
        ky = _fold_kernel_1d(xp.asarray(kernels_1d[0]), sy)
        kx = _fold_kernel_1d(xp.asarray(kernels_1d[1]), sx)
        embedded = ky[:, None] * kx[None, :]
    else:
        kernel_2d = xp.asarray(kernel_2d)
        kh, kw = kernel_2d.shape
        iy = (xp.arange(kh) - kh // 2) % sy
        ix = (xp.arange(kw) - kw // 2) % sx
        fold_y = (iy[:, None] == xp.arange(sy)[None, :]).astype(kernel_2d.dtype)
        fold_x = (ix[:, None] == xp.arange(sx)[None, :]).astype(kernel_2d.dtype)
        embedded = fold_y.T @ kernel_2d @ fold_x

    # The real-input transforms are cheaper, but they reject complex input --
    # and complex measurements are a supported case here (e.g. the complex
    # Images that DiffractionPatterns.center_of_mass returns).
    if xp.iscomplexobj(array):
        forward, inverse = xp.fft.fftn, xp.fft.ifftn
    else:
        forward, inverse = xp.fft.rfftn, xp.fft.irfftn

    freq = forward(array, axes=axes)
    kernel_freq = forward(embedded, s=(sy, sx), axes=(0, 1))
    kernel_shape = [1] * array.ndim
    kernel_shape[ay] = kernel_freq.shape[0]
    kernel_shape[ax] = kernel_freq.shape[1]
    result = inverse(freq * kernel_freq.reshape(kernel_shape), s=(sy, sx), axes=axes)
    return result.astype(array.dtype, copy=False)


def _mirror_extend(array, axes, mode):
    """Extend ``array`` along ``axes`` to one full period of its mirrored
    extension: ``2N`` for ``"symmetric"`` (edge sample duplicated) and
    ``2N - 2`` for numpy's ``"reflect"`` (edge sample not duplicated).

    A mirrored boundary extension is periodic, so a circular convolution on
    this extended domain reproduces it exactly -- for any kernel size, and
    with the cost bounded by the array rather than by the kernel radius.
    """
    xp = get_array_module(array)

    for axis in axes:
        if array.shape[axis] < 2:
            # The mirrored extension of a single sample is that sample
            # repeated, i.e. already periodic with period 1.
            continue

        tail = xp.flip(array, axis=axis)
        if mode == "reflect":
            index = [slice(None)] * array.ndim
            index[axis] = slice(1, -1)
            tail = tail[tuple(index)]

        if tail.shape[axis]:
            array = xp.concatenate([array, tail], axis=axis)

    return array


def _crop_kernel_to_extent(kernel_2d, kernels_1d, extent):
    """Drop kernel taps that can never reach inside an array of the given
    ``extent`` along the two filtered axes.

    An output pixel of a length-``n`` axis only ever samples offsets in
    ``[-(n - 1), n - 1]``; every tap beyond that lies outside the array for
    *every* output pixel. Under a ``"constant"`` boundary those taps all
    sample ``cval``, so dropping them and adding back ``cval`` times their
    summed weight is exact -- and it bounds the padding (and therefore the
    memory) by the array's own extent instead of the kernel radius, which
    scales with ``sigma / sampling`` and can be far larger.

    Returns ``(kernel_2d, kernels_1d, dropped_weight)``.
    """

    def crop_1d(kernel, n):
        radius = kernel.shape[0] // 2
        keep = min(radius, max(n - 1, 0))
        return kernel[radius - keep : radius + keep + 1]

    if kernels_1d is not None:
        cropped = tuple(crop_1d(k, n) for k, n in zip(kernels_1d, extent))
        dropped = float(
            kernels_1d[0].sum() * kernels_1d[1].sum()
            - cropped[0].sum() * cropped[1].sum()
        )
        return None, cropped, dropped

    ry, rx = kernel_2d.shape[0] // 2, kernel_2d.shape[1] // 2
    ky = min(ry, max(extent[0] - 1, 0))
    kx = min(rx, max(extent[1] - 1, 0))
    cropped = kernel_2d[ry - ky : ry + ky + 1, rx - kx : rx + kx + 1]
    return cropped, None, float(kernel_2d.sum() - cropped.sum())


_cupyx_signal_lock = threading.Lock()
_cupyx_signal_imported = False


def _import_cupyx_signal() -> None:
    # cupyx.scipy does not import its signal submodule itself, and importing it
    # loads cuBLAS (about 150 MB resident on CUDA), so it is imported on first
    # use rather than with abtem. The import warns that the cupyx.jit interface
    # it uses is experimental. catch_warnings swaps the process-wide filter
    # list, so the import runs once per process: the first caller imports under
    # the lock, and later callers, concurrent ones included, return without
    # entering catch_warnings.
    global _cupyx_signal_imported
    if _cupyx_signal_imported:
        return
    with _cupyx_signal_lock:
        if not _cupyx_signal_imported:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", FutureWarning)
                import cupyx.scipy.signal  # noqa: F401, PLC0415
            _cupyx_signal_imported = True


def _apply_convolve_2d_on_axes(array, kernel_2d, axes, mode, cval=0.0, kernels_1d=None):
    """Apply a 2-D convolution on a specified pair of axes of an n-D array.

    Uses FFT-based convolution (``scipy.signal.fftconvolve`` on CPU,
    ``cupyx.scipy.signal.fftconvolve`` on GPU) so the cost is O(N log N) per
    spatial slice — independent of kernel size. The heavy tails of the
    Lorentzian and Voigtian kernels can make them comparable in size to the
    image itself, which would be prohibitively slow with direct convolution.
    The image is first padded according to ``mode`` so that the valid-mode
    convolution returns the same shape as the input.

    The kernel is either a dense 2-D array (``kernel_2d``) or, for a
    separable kernel, the pair of 1-D kernels it would be the outer product
    of (``kernels_1d``); the latter avoids ever materializing an
    O(radius**2) array. The kernel is broadcast to ``array.ndim`` with
    size-1 dimensions on all axes other than ``axes``. Suitable for
    ``dask.array.map_overlap``.

    Padding by the kernel radius is only safe while that radius is smaller
    than the array's own extent along ``axes``. It need not be: the radius
    scales with ``sigma / sampling`` (or ``half_width / sampling``), so a
    short axis -- a handful of scan positions, say -- combined with a fine
    sampling can make it orders of magnitude larger, inflating the padded
    buffer to many GB for an array of a few KB. Each boundary mode therefore
    has a bounded route for that case: ``"wrap"`` always goes to
    :func:`_circular_convolve_2d_on_axes` (no padding at all), the mirrored
    modes fall back to a circular convolution on one period of
    :func:`_mirror_extend`, and ``"constant"`` crops the unreachable taps via
    :func:`_crop_kernel_to_extent`.
    """
    xp = get_array_module(array)
    if xp is cp:
        _import_cupyx_signal()
    scipy_signal = get_scipy_module(array).signal

    if kernels_1d is not None:
        kh, kw = kernels_1d[0].shape[0], kernels_1d[1].shape[0]
    else:
        kh, kw = kernel_2d.shape

    # Delta kernel → no-op shortcut.
    if kh == 1 and kw == 1:
        if kernels_1d is not None:
            scale = float(kernels_1d[0][0] * kernels_1d[1][0])
        else:
            scale = float(kernel_2d[0, 0])
        return (array * scale).astype(array.dtype, copy=False)

    if mode == "wrap":
        return _circular_convolve_2d_on_axes(
            array, kernel_2d, axes, kernels_1d=kernels_1d
        )

    extent = (array.shape[axes[0]], array.shape[axes[1]])
    offset = 0.0

    if mode in ("reflect", "symmetric"):
        if kh // 2 >= extent[0] or kw // 2 >= extent[1]:
            original_shape = array.shape
            extended = _mirror_extend(array, axes, mode)
            result = _circular_convolve_2d_on_axes(
                extended, kernel_2d, axes, kernels_1d=kernels_1d
            )
            index = [slice(None)] * array.ndim
            for axis in axes:
                index[axis] = slice(0, original_shape[axis])
            return result[tuple(index)]
    elif mode == "constant":
        kernel_2d, kernels_1d, dropped_weight = _crop_kernel_to_extent(
            kernel_2d, kernels_1d, extent
        )
        if kernels_1d is not None:
            kh, kw = kernels_1d[0].shape[0], kernels_1d[1].shape[0]
        else:
            kh, kw = kernel_2d.shape
        offset = cval * dropped_weight
    elif mode != "reflect":
        raise ValueError(f"Unknown convolution mode: {mode!r}")

    if kernels_1d is not None:
        kernel_2d = xp.asarray(kernels_1d[0])[:, None] * xp.asarray(kernels_1d[1])[
            None, :
        ]

    # Kernels from _lorentzian_kernel_2d always have odd sizes; `valid`-mode
    # convolution on a (kh//2, kw//2)-padded array then returns the original
    # shape exactly.
    ph = kh // 2
    pw = kw // 2

    pad_widths = [(0, 0)] * array.ndim
    pad_widths[axes[0]] = (ph, ph)
    pad_widths[axes[1]] = (pw, pw)

    if mode == "reflect":
        padded = xp.pad(array, pad_widths, mode="reflect")
    elif mode == "symmetric":
        # Edge-duplicated mirror (d c b a | a b c d | d c b a), matching
        # scipy.ndimage's own mode="reflect" convention -- distinct from
        # numpy/this function's "reflect" above, which does not duplicate
        # the edge sample.
        padded = xp.pad(array, pad_widths, mode="symmetric")
    else:
        padded = xp.pad(array, pad_widths, mode="constant", constant_values=cval)

    shape = [1] * array.ndim
    shape[axes[0]] = kh
    shape[axes[1]] = kw
    kernel_nd = xp.asarray(kernel_2d).reshape(shape)

    # Convolve over all axes (no ``axes=`` kwarg). The size-1 dims of the
    # kernel make the FFT along non-target axes a length-1 no-op, so the
    # result is numerically identical to passing ``axes=axes`` — verified
    # against scipy.signal.fftconvolve with explicit axes.
    #
    # cupyx.scipy.signal.fftconvolve internally uses cupyx.jit.rawkernel,
    # which emits a FutureWarning at import / decorator-application time
    # ("cupyx.jit.rawkernel is experimental ..."). That warning is purely
    # an upstream API-stability notice, so it is silenced project-wide via
    # the ``filterwarnings`` block in pyproject.toml. If CuPy changes the
    # warning text, the category, or the fftconvolve interface itself, the
    # filter stops matching and the GPU tests catch the change.
    result = scipy_signal.fftconvolve(padded, kernel_nd, mode="valid")

    if offset:
        # Weight of the taps _crop_kernel_to_extent dropped, all of which
        # sample `cval` for every output pixel.
        result = result + offset

    return result.astype(array.dtype, copy=False)


def _lorentzian_source_size(
    measurements,
    half_width: float | tuple[float, float],
    truncate: float = 10.0,
):
    """Apply a true 2-D Lorentzian convolution across the two scan axes.

    Mirrors :func:`_gaussian_source_size` but uses the non-separable 2-D
    Lorentzian kernel from :func:`_lorentzian_kernel_2d`, avoiding the
    cross-shaped artefacts that a separable 1-D × 1-D Lorentzian would
    produce around sharp features.
    """
    scan_axes = _scan_axes(measurements)
    if len(scan_axes) < 2:
        raise RuntimeError(
            "Lorentzian source size not implemented for diffraction patterns with less"
            " than two scan axes."
        )

    if np.isscalar(half_width):
        half_width = (half_width,) * 2

    xp = get_array_module(measurements.array)

    scan_sampling = _scan_sampling(measurements)
    hw_pixels = (
        _width_in_pixels(half_width[0], scan_sampling[0]),
        _width_in_pixels(half_width[1], scan_sampling[1]),
    )
    kernel_2d = _lorentzian_kernel_2d(hw_pixels, truncate)

    axes = (scan_axes[0], scan_axes[1])

    if measurements.is_lazy:
        depth = [0] * measurements.array.ndim
        depth[axes[0]] = min(kernel_2d.shape[0] // 2, measurements.shape[axes[0]])
        depth[axes[1]] = min(kernel_2d.shape[1] // 2, measurements.shape[axes[1]])

        array = measurements.array.map_overlap(
            functools.partial(
                _apply_convolve_2d_on_axes,
                kernel_2d=kernel_2d,
                axes=axes,
                mode="wrap",
            ),
            depth=tuple(depth),
            boundary="periodic",
            meta=xp.array((), dtype=measurements.array.dtype),
        )
    else:
        array = _apply_convolve_2d_on_axes(
            measurements.array, kernel_2d, axes=axes, mode="wrap"
        )

    kwargs = measurements._copy_kwargs(exclude=("array",))
    return measurements.__class__(array, **kwargs)


def _voigtian_source_size(
    measurements,
    gaussian_sigma: float | tuple[float, float],
    lorentzian_gamma: float | tuple[float, float],
    truncate: float = 10.0,
):
    """Apply a Voigtian source-size convolution via Gaussian then Lorentzian.

    Exploits the associativity of convolution: convolving with a Voigt profile
    (Gaussian ∗ Lorentzian) is equivalent to convolving sequentially with a
    Gaussian and then with a Lorentzian. The Lorentzian step uses the true
    2-D non-separable kernel.
    """
    if len(_scan_axes(measurements)) < 2:
        raise RuntimeError(
            "Voigtian source size not implemented for diffraction patterns with less"
            " than two scan axes."
        )
    g = _gaussian_source_size(measurements, gaussian_sigma)
    return _lorentzian_source_size(g, lorentzian_gamma, truncate)


def _pseudo_voigtian_source_size(
    measurements,
    gaussian_sigma: float | tuple[float, float],
    lorentzian_gamma: float | tuple[float, float],
    eta: float,
    truncate: float = 10.0,
):
    """Apply a pseudo-Voigtian source-size convolution via a linear combination.

    Exploits the linearity of convolution: PV = (1−η)·G + η·L, so the
    pseudo-Voigt-filtered image is the same weighted combination of the
    Gaussian- and Lorentzian-filtered images. Each component is computed
    with its proper (separable Gaussian / true-2-D Lorentzian) kernel.
    """
    if len(_scan_axes(measurements)) < 2:
        raise RuntimeError(
            "Pseudo-Voigtian source size not implemented for diffraction patterns"
            " with less than two scan axes."
        )
    if eta == 0.0:
        return _gaussian_source_size(measurements, gaussian_sigma)
    if eta == 1.0:
        return _lorentzian_source_size(measurements, lorentzian_gamma, truncate)

    g = _gaussian_source_size(measurements, gaussian_sigma)
    l = _lorentzian_source_size(measurements, lorentzian_gamma, truncate)
    kwargs = measurements._copy_kwargs(exclude=("array",))
    return measurements.__class__(
        (1.0 - eta) * g.array + eta * l.array, **kwargs
    )


def _gaussian_source_size(measurements, sigma: float | tuple[float, float]):
    if len(_scan_axes(measurements)) < 2:
        raise RuntimeError(
            "Gaussian source size not implemented for diffraction patterns with less"
            "than two scan axes."
        )

    if np.isscalar(sigma):
        sigma = (sigma,) * 2

    xp = get_array_module(measurements.array)

    ensemble_axes = tuple(range(len(measurements.ensemble_shape)))
    padded_sigma = ()
    depth = ()
    i = 0
    for axis, n in zip(ensemble_axes, measurements.ensemble_shape):
        if axis in _scan_axes(measurements):
            scan_sampling = _scan_sampling(measurements)[i]
            sigma_pixels = _width_in_pixels(sigma[i], scan_sampling)
            padded_sigma += (sigma_pixels,)
            depth += (min(int(np.ceil(4.0 * sigma_pixels)), n),)
            i += 1
        else:
            padded_sigma += (0.0,)
            depth += (0,)

    padded_sigma += (0.0,) * 2
    depth += (0,) * 2

    if xp is np:
        gaussian_filter = get_ndimage_module(measurements._array).gaussian_filter

        if measurements.is_lazy:
            array = measurements.array.map_overlap(
                gaussian_filter,
                sigma=padded_sigma,
                mode="wrap",
                depth=depth,
                boundary="periodic",
                meta=xp.array((), dtype=measurements.array.dtype),
            )
        else:
            array = gaussian_filter(measurements.array, sigma=padded_sigma, mode="wrap")
    else:
        # See the matching comment in Images.gaussian_filter: avoid
        # cupyx.scipy.ndimage.gaussian_filter's per-(sigma, shape) NVRTC
        # recompilation by using an FFT-based separable convolution instead.
        axes = _scan_axes(measurements)
        kernels_1d = _gaussian_kernels_1d(
            (padded_sigma[axes[0]], padded_sigma[axes[1]])
        )

        if measurements.is_lazy:
            # `boundary="periodic"` makes the overlap wrap at the true array
            # edges, matching the eager path's `mode="wrap"`.
            array = measurements.array.map_overlap(
                functools.partial(
                    _apply_convolve_2d_on_axes,
                    kernel_2d=None,
                    kernels_1d=kernels_1d,
                    axes=axes,
                    mode="wrap",
                    cval=0.0,
                ),
                depth=depth,
                boundary="periodic",
                meta=xp.array((), dtype=measurements.array.dtype),
            )
        else:
            array = _apply_convolve_2d_on_axes(
                measurements.array,
                None,
                axes=axes,
                mode="wrap",
                cval=0.0,
                kernels_1d=kernels_1d,
            )

    kwargs = measurements._copy_kwargs(exclude=("array",))

    return measurements.__class__(array, **kwargs)


def _infer_lines(b, H, W, out_H, out_W, kH, kW):
    target_size = 2**17
    line_size = b * (H * W // out_H + kH * kW * out_W)
    target_lines = target_size // line_size

    if target_lines < out_H:
        lines = 1
        while True:
            next_lines = lines * 2
            if next_lines > target_lines:
                break
            lines = next_lines
    else:
        lines = out_H

    return lines


def _interpolate_bilinear(x, v, u, vw, uw):
    B, H, W = x.shape
    out_H, out_W = v.shape

    # Interpolation is done by each output panel (i.e. multi lines)
    # in order to better utilize CPU cache memory.
    lines = _infer_lines(B, H, W, out_H, out_W, 2, 2)

    vcol = np.empty((2, lines, out_W), dtype=v.dtype)
    ucol = np.empty((2, lines, out_W), dtype=u.dtype)
    wcol = np.empty((2, 2, lines, out_W), dtype=x.dtype)

    y = np.empty((B, out_H * out_W), dtype=x.dtype)

    for i in range(0, out_H, lines):
        n = min(lines, out_H - i)
        vcol = vcol[:, :n]
        ucol = ucol[:, :n]
        wcol = wcol[:, :, :n]
        i_end = i + n

        # indices
        vcol[0] = v[i:i_end]
        ucol[0] = u[i:i_end]
        np.add(vcol[0], 1, out=vcol[1])
        np.add(ucol[0], 1, out=ucol[1])
        np.minimum(vcol[1], H - 1, out=vcol[1])
        np.minimum(ucol[1], W - 1, out=ucol[1])

        wcol[0, 1] = uw[i:i_end]
        np.subtract(1, wcol[0, 1], out=wcol[0, 0])
        np.multiply(wcol[0], vw[i:i_end], out=wcol[1])
        wcol[0] -= wcol[1]

        # packing to the panel whose shape is (B, C, 2, 2, l, out_W)
        panel = x[:, vcol[:, None], ucol[None, :]]

        # interpolation
        panel = panel.reshape((B, 4, n * out_W))
        weights = wcol.reshape((4, n * out_W))
        iout = i * out_W
        iout_end = i_end * out_W
        np.einsum("ijk,jk->ik", panel, weights, out=y[:, iout:iout_end])
        del panel, weights

    return y.reshape((B, out_H, out_W))


def _interpolate_bilinear_gather(x, v, u, vw, uw):
    """Device counterpart of :func:`_interpolate_bilinear` for Metal.

    The NumPy routine writes panel by panel into host buffers through ``out=``,
    which the Metal namespace does not offer; CuPy has its own kernel. This
    computes the same weighted sum of the four neighbors with whole-array
    gathers instead.
    """
    xp = get_array_module(x)
    H, W = x.shape[-2:]
    v1 = xp.minimum(v + 1, H - 1)
    u1 = xp.minimum(u + 1, W - 1)
    vw = vw.astype(x.dtype, copy=False)
    uw = uw.astype(x.dtype, copy=False)
    return (
        (1 - vw) * (1 - uw) * x[:, v, u]
        + (1 - vw) * uw * x[:, v, u1]
        + vw * (1 - uw) * x[:, v1, u]
        + vw * uw * x[:, v1, u1]
    )


def _image_resampling_gpts(
    extent: tuple[float, float], sampling: float | tuple[float, float]
) -> tuple[int, int]:
    """Grid points of images of `extent` [Å] interpolated to `sampling` [Å], as
    `Images.interpolate` resamples them; the sampling becomes `extent / gpts`."""
    if np.isscalar(sampling):
        sampling = (sampling,) * 2
    return tuple(max(safe_ceiling_int(e / d), 1) for d, e in zip(sampling, extent))


def _diffraction_pattern_resampling_gpts(
    old_sampling: tuple[float, float],
    old_gpts: tuple[int, int],
    sampling: str | float | tuple[float, float],
    gpts: Optional[tuple[int, int]] = None,
    adjust_sampling: bool = True,
):
    if gpts is None:
        if sampling == "uniform":
            validated_sampling = (max(old_sampling),) * 2

        elif isinstance(sampling, float):
            validated_sampling = (sampling,) * 2
        elif isinstance(sampling, (tuple, list)) and len(sampling) == 2:
            validated_sampling = tuple(float(d) for d in sampling)
        else:
            raise ValueError("Invalid sampling.")

        assert isinstance(validated_sampling, tuple)

        adjusted_sampling, gpts = adjusted_gpts(
            validated_sampling, old_sampling, old_gpts
        )

        if adjust_sampling:
            validated_sampling = adjusted_sampling
    else:
        if np.isscalar(gpts):
            gpts = (gpts,) * 2

        validated_sampling = tuple(
            d * old_n / new_n for d, old_n, new_n in zip(old_sampling, old_gpts, gpts)
        )

    return gpts, validated_sampling


def _refuse_max_angle_for_several_energies(
    measurements: "DiffractionPatterns | IndexedDiffractionPatterns",
    alternatives: str,
) -> None:
    """Raise if `measurements` hold several energies, for a crop to a scattering
    angle: the pixels (or spots) within an angle depend on the wavelength, so the
    energies would not stack, and using one wavelength for all of them would crop
    the others to the wrong angle."""
    from abtem.array import _multi_energy_axis

    if _multi_energy_axis(measurements) is not None:
        raise ValueError(
            "`max_angle` cannot crop diffraction patterns of several energies, since "
            "the pixels or spots within an angle differ between the energies: "
            f"pass {alternatives}, or index one energy first."
        )


def _per_energy(method=None, *, shared_outer: bool = False):
    """Evaluate a `DiffractionPatterns` method for each energy of a multi-energy
    ensemble on its own, and restack the results along the energy axis.

    The angular sampling of diffraction patterns scales with the wavelength, and
    an `EnergyAxis` of several energies has no single wavelength: the sampling of
    the ensemble as a whole is that of its highest energy (see
    `BaseMeasurements._get_energy`). A method that takes or returns scattering
    angles must therefore see one energy at a time.

    Parameters
    ----------
    shared_outer : bool
        The method has radial bins up to its `outer` argument. The default, the
        maximum angle, differs between energies, and the members stack along one
        radial axis, so it is resolved once for the whole ensemble, to the
        maximum angle of its highest energy, which every energy reaches.
    """

    def decorator(method):
        signature = inspect.signature(method)

        @functools.wraps(method)
        def wrapper(self, *args, **kwargs):
            from abtem.array import _multi_energy_axis

            index = _multi_energy_axis(self)
            if index is None:
                return method(self, *args, **kwargs)

            if shared_outer:
                bound = signature.bind(self, *args, **kwargs)
                bound.apply_defaults()
                if bound.arguments["outer"] is None:
                    bound.arguments["outer"] = min(self.max_angles)
                args, kwargs = bound.args[1:], bound.kwargs

            axis = self.ensemble_axes_metadata[index]
            members = [
                method(self[(slice(None),) * index + (j,)], *args, **kwargs)
                for j in range(len(axis.values))
            ]
            # A method may move ensemble axes into the base (the scan axes of a
            # center of mass), which can only be ones that follow the energy axis.
            position = min(index, len(members[0].ensemble_shape))
            return stack(members, axis, axis=position)

        return wrapper

    return decorator if method is None else decorator(method)


class UnshiftedExportWarning(UserWarning):
    """`DiffractionPatterns` with `fftshift=False` are exported with the zero
    frequency moved to the centre. Filter it out for patterns that are unshifted
    as said, e.g. ``warnings.filterwarnings("ignore",
    category=UnshiftedExportWarning)``."""


class DiffractionPatterns(_BaseMeasurement2D):
    """
    One or more diffraction patterns.

    Parameters
    ----------
    array : numpy.ndarray
        2D or greater array containing data with `float` type. The second-to-last and
        last dimensions are the reciprocal space `y`- and `x`-axis of the diffraction
        pattern.
    sampling : float or two float
        The reciprocal-space sampling of the diffraction patterns [1 / Å].
    fftshift : bool, optional
        If True, the diffraction patterns are assumed to have the zero-frequency
        component to the center of the spectrum, otherwise the center(s) are assumed to
        be at `(0, 0)`. With False, `to_hyperspy`, `to_data_array` and `to_quantem`
        export an fftshifted copy, with increasing `kx` and `ky` coordinates, and
        warn (`UnshiftedExportWarning`) that they do. Data that are already
        centred must therefore be given with True: with the default they are
        shifted a second time on export, while the coordinates and plots in
        memory look right.
    ensemble_axes_metadata : list of AxisMetadata, optional
        List of metadata associated with the ensemble axes. The length and item order
        must match the ensemble axes.
    metadata : dict, optional
        A dictionary defining measurement metadata.
    """

    def __init__(
        self,
        array: np.ndarray | da.core.Array,
        sampling: float | tuple[float, float],
        fftshift: bool = False,
        ensemble_axes_metadata: Optional[list[AxisMetadata]] = None,
        metadata: Optional[dict] = None,
    ):
        if np.isscalar(sampling):
            sampling = (float(sampling),) * 2
        else:
            sampling = float(sampling[0]), float(sampling[1])

        self._fftshift = fftshift
        self._sampling = sampling

        self._base_axes = (-2, -1)

        super().__init__(
            array=array,
            ensemble_axes_metadata=ensemble_axes_metadata,
            metadata=metadata,
        )

    @property
    def _area_per_pixel(self):
        return _scan_area_per_pixel(self)

    @classmethod
    def from_array_and_metadata(
        cls,
        array: np.ndarray,
        axes_metadata: list[AxisMetadata],
        metadata: Optional[dict] = None,
    ) -> Self:
        """
        Creates diffraction pattern(s) from a given array and metadata.

        Parameters
        ----------
        array : array
            Complex array defining one or more 2D diffraction patterns. The
            second-to-last and last dimensions are the diffraction pattern `y`- and
            `x`-axis.
        axes_metadata : list of AxesMetadata
            Axis metadata for each axis. The axis metadata must be compatible with the
            shape of the array. The last two axes must be `RealSpaceAxis`.
        metadata : dict
            A dictionary defining the measurement metadata.

        Returns
        -------
        diffraction_patterns : DiffractionPatterns
            Diffraction pattern(s) from the array and metadata.
        """
        x_axis, y_axis = axes_metadata[-2:]

        if isinstance(x_axis, ReciprocalSpaceAxis) and isinstance(
            y_axis, ReciprocalSpaceAxis
        ):
            sampling = (x_axis.sampling, y_axis.sampling)
            fftshift = x_axis.fftshift
        else:
            raise RuntimeError()

        axes_metadata = axes_metadata[:-2]
        return cls(
            array,
            sampling=sampling,
            ensemble_axes_metadata=axes_metadata,
            fftshift=fftshift,
            metadata=metadata,
        )

    def _get_1d_equivalent(self):
        return ReciprocalSpaceLineProfiles

    @property
    def base_axes_metadata(self):
        limits = self.limits
        return [
            ReciprocalSpaceAxis(
                sampling=self.sampling[0],
                offset=limits[0][0],
                label="kx",
                units="1/Å",
                fftshift=self.fftshift,
                tex_label="$k_x$",
            ),
            ReciprocalSpaceAxis(
                sampling=self.sampling[1],
                offset=limits[1][0],
                label="ky",
                units="1/Å",
                fftshift=self.fftshift,
                tex_label="$k_y$",
            ),
        ]

    def _fftshifted(self) -> DiffractionPatterns:
        """A copy of unshifted diffraction patterns with the zero frequency at the
        centre, so that the coordinates of the base axes increase. The exports
        convert these: the unshifted (``np.fft.fftfreq``) order is not a uniform
        axis."""
        if self.is_lazy:
            array = da.fft.fftshift(self.array, axes=(-2, -1))
        else:
            array = get_array_module(self.array).fft.fftshift(self.array, axes=(-2, -1))
        kwargs = self._copy_kwargs(exclude=("array",))
        kwargs["array"] = array
        kwargs["fftshift"] = True
        return self.__class__(**kwargs)

    def _warn_unshifted_export(self, method: str) -> None:
        # The export shifts unshifted patterns. Patterns that are already centred
        # but were made with the default fftshift=False are shifted by half the
        # grid, which nothing else shows: the coordinates and plots in memory
        # follow the flag (#603).
        warnings.warn(
            f"{method} exports these diffraction patterns with the zero frequency "
            "moved from index 0 to the centre, because they have fftshift=False. "
            "If the zero frequency is already at the centre, make them with "
            "fftshift=True.",
            UnshiftedExportWarning,
            stacklevel=3,
        )

    def to_hyperspy(self, transpose: bool = True):
        if not self.fftshift:
            self._warn_unshifted_export("to_hyperspy")
            return self._fftshifted().to_hyperspy(transpose)
        return super().to_hyperspy(transpose)

    def to_data_array(self):
        if not self.fftshift:
            self._warn_unshifted_export("to_data_array")
            return self._fftshifted().to_data_array()
        return super().to_data_array()

    def to_quantem(self):
        if not self.fftshift:
            self._warn_unshifted_export("to_quantem")
            return self._fftshifted().to_quantem()
        return super().to_quantem()

    def tile_scan(self, repetitions: tuple[int, int]) -> DiffractionPatterns:
        """
        Tile the scan axes of the diffraction patterns. The diffraction patterns must
        have one or more scan axes.

        Parameters
        ----------
        repetitions : two int
            The number of repetitions of the scan positions along the `x`- and `y`-axis.

        Returns
        -------
        tiled_diffraction_patterns : DiffractionPatterns
            The tiled diffraction patterns.
        """

        scan_axes = _scan_axes(self)

        if len(scan_axes) != 2:
            raise NotImplementedError

        tiling = ()
        j = 0
        for i in range(len(self.shape)):
            if i in scan_axes:
                tiling += (repetitions[j],)
                j += 1
            else:
                tiling += (1,)

        # np.tile dispatches to da.tile or cupy.tile; cupy.tile rejects a dask array
        array = np.tile(self.array, tiling)

        kwargs = self._copy_kwargs(exclude=("array",))
        kwargs["array"] = array
        return self.__class__(**kwargs)

    @staticmethod
    def _index_diffraction_spots(
        array,
        orientation_matrices,
        hkl,
        mask_all,
        sampling,
        cell,
        sg_max,
        g_max,
        centering,
        energy,
        radius,
    ):
        from abtem.bloch.indexing import index_diffraction_spots
        from abtem.bloch.utils import filter_reciprocal_space_vectors

        from abtem.bloch.indexing import estimate_necessary_excitation_error

        # bloch.indexing.index_diffraction_spots takes one orientation and one
        # energy. The orientation matrices, and the energies of an energy
        # ensemble, have the block's ensemble shape (or length 1 on an axis)
        # followed by two axes. Split along the first ensemble axis on which
        # either varies and index each member with its own matrix and energy,
        # so its spots are filtered and assigned exactly as for that member
        # indexed on its own.
        energy = np.asarray(energy)
        per_member = (orientation_matrices, energy)
        varying = [
            i
            for i, n in enumerate(
                np.broadcast_shapes(*(x.shape[:-2] for x in per_member if x.ndim))
            )
            if n > 1
        ]
        if varying:
            axis = varying[0]
            take = (slice(None),) * axis
            members = []
            for j in range(array.shape[axis]):
                om, e = (
                    x[take + (slice(j, j + 1),)] if x.ndim and x.shape[axis] > 1 else x
                    for x in per_member
                )
                members.append(
                    DiffractionPatterns._index_diffraction_spots(
                        array=array[take + (slice(j, j + 1),)],
                        orientation_matrices=om,
                        hkl=hkl,
                        mask_all=mask_all,
                        sampling=sampling,
                        cell=cell,
                        sg_max=sg_max,
                        g_max=g_max,
                        centering=centering,
                        energy=e,
                        radius=radius,
                    )
                )
            return get_array_module(members[0]).concatenate(members, axis=axis)

        energy = energy.item()
        if sg_max is None:
            sg_max = estimate_necessary_excitation_error(energy, g_max)

        mask = filter_reciprocal_space_vectors(
            hkl,
            cell,
            energy=energy,
            sg_max=sg_max,
            g_max=g_max,
            centering=centering,
            orientation_matrices=orientation_matrices,
        )

        array = index_diffraction_spots(
            array=array,
            hkl=hkl[mask],
            sampling=sampling,
            cell=cell,
            energy=energy,
            radius=radius,
            orientation_matrices=orientation_matrices,
        )

        xp = get_array_module(array)
        array_all = xp.zeros(array.shape[:-1] + (mask_all.sum(),), dtype=array.dtype)
        array_all[..., mask[mask_all]] = array

        return array_all

    def index_diffraction_spots(
        self,
        cell: Cell | float | tuple[float, float, float],
        sg_max: Optional[float] = None,
        g_max: Optional[float] = None,
        orientation_matrices: Optional[np.ndarray] = None,
        radius: Optional[float] = None,
        centering: str = "P",
        energy: Optional[float] = None,
    ) -> IndexedDiffractionPatterns:
        """
        Indexes the Bragg reflections (diffraction spots) by their Miller indices.

        Parameters
        ----------
        cell : ase.cell.Cell or float or tuple of float
            The assumed unit cell with respect to the diffraction pattern should be
            indexed. Must be one of ASE `Cell` object, float (for a cubic unit cell) or
            three floats (for orthorhombic unit cells).
        orientation_matrices : numpy.ndarray, optional
            Orientation matrices used for indexing the diffraction spots. The shape of
            the orientation matrices, without the last two axes, must broadcast to the
            ensemble shape of the diffraction patterns: each axis has length 1 or the
            length of that ensemble axis. Extra leading axes of length 1 beyond the
            ensemble axes are dropped; longer ones raise an error. Each pattern is
            indexed with its own matrix.
        sg_max : float, optional
            Maximum excitation error [1/Å] of the indexed diffraction spots.
            The default is estimated from the energy and `g_max`.
        g_max : float, optional
            Maximum scattering vector [1/Å] of the indexed diffraction spots.
            The default is the maximum frequency of the diffraction patterns.
        radius : float, optional
            Integration Radius of the diffraction spots [1/Å]. The default is the
            reciprocal-space sampling of the diffraction patterns.
        centering : {'P', 'F', 'I', 'A', 'B', 'C'}
            Assumed lattice centering used for determining the reflection conditions.
        energy : float, optional
            The energy of the electrons [eV]. The default is the energy stored in the
            metadata; for an energy ensemble, each member is indexed with its own
            energy (and, if `sg_max` is not given, its own default `sg_max`), and
            the returned reflections are the union over members.

        Return
        -------
        indexed_patterns : IndexedDiffractionPatterns
            The indexed diffraction pattern(s).
        """
        from abtem.bloch.indexing import (
            estimate_necessary_excitation_error,
            validate_cell,
        )
        from abtem.bloch.utils import filter_reciprocal_space_vectors, make_hkl_grid

        # each pattern is indexed with one matrix: leading axes of length 1 beyond
        # the ensemble are dropped, and an axis of the remaining ensemble shape is
        # either 1 or as long as the matching ensemble axis
        if orientation_matrices is not None:
            n_extra = orientation_matrices.ndim - 2 - len(self.ensemble_shape)
            if n_extra > 0:
                if any(n != 1 for n in orientation_matrices.shape[:n_extra]):
                    raise ValueError(
                        "The orientation matrices have more ensemble axes than the "
                        "diffraction patterns, and the extra leading axes are not of "
                        "length 1: the ensemble shape of the matrices is "
                        f"{orientation_matrices.shape[:-2]}, that of the patterns is "
                        f"{self.ensemble_shape}."
                    )
                orientation_matrices = orientation_matrices[(0,) * n_extra]
            if any(
                m not in (1, n)
                for n, m in zip(
                    self.ensemble_shape[::-1], orientation_matrices.shape[-3::-1]
                )
            ):
                raise ValueError(
                    "Every axis of the orientation matrices' ensemble shape must have"
                    " length 1 or the length of the matching ensemble axis."
                )

        ensemble_ndim = len(self.array.shape[:-2])

        # An un-indexed energy ensemble has no single energy: index every
        # member with its own, instead of _get_energy()'s ensemble-wide
        # fallback (the maximum), which mis-assigns overlapping spots and
        # filters the wrong reflections for every other member.
        energies = None
        if energy is None:
            energies = self._member_energies()
            if energies is None:
                energy = self._get_energy()

        if g_max is None:
            g_max = max(self.max_frequency)

        if orientation_matrices is None:
            orientation_matrices = np.eye(3)[(None,) * ensemble_ndim]

        orientation_matrices = orientation_matrices[
            (None,) * (ensemble_ndim - len(orientation_matrices.shape[:-2]))
        ]

        cell = validate_cell(cell)

        hkl = make_hkl_grid(cell, g_max)

        # The returned reflections are the union over members; a member that
        # does not include a reflection records zero for it, as already
        # happens across orientations.
        mask = np.zeros(len(hkl), dtype=bool)
        for member_energy in [energy] if energies is None else np.unique(energies):
            mask |= filter_reciprocal_space_vectors(
                hkl,
                cell,
                energy=member_energy,
                sg_max=(
                    sg_max
                    if sg_max is not None
                    else estimate_necessary_excitation_error(member_energy, g_max)
                ),
                g_max=g_max,
                centering=centering,
                orientation_matrices=orientation_matrices,
            )

        if self.is_lazy:
            array = self.no_base_chunks().array

            def block_chunks(shape):
                return tuple(
                    c if n == sum(c) else 1 for n, c in zip(shape, array.chunks[:-2])
                )

            lazy_args = [
                da.from_array(
                    orientation_matrices,
                    chunks=block_chunks(orientation_matrices.shape) + (3, 3),
                )
            ]
            if energies is not None:
                lazy_args.append(
                    da.from_array(
                        energies[..., None, None],
                        chunks=block_chunks(energies.shape) + (1, 1),
                    )
                )

            # map_blocks passes the energy block (if any) positionally, third
            def index_block(array, orientation_matrices, energy=energy, **kwargs):
                return DiffractionPatterns._index_diffraction_spots(
                    array, orientation_matrices, energy=energy, **kwargs
                )

            intensities = da.map_blocks(
                index_block,
                array,
                *lazy_args,
                hkl=hkl,
                mask_all=mask,
                sampling=self.sampling,
                cell=cell,
                sg_max=sg_max,
                g_max=g_max,
                centering=centering,
                radius=radius,
                drop_axis=len(self.array.shape) - 1,
                chunks=array.chunks[:-2] + (mask.sum(),),
                meta=get_array_module(self.array).array((), dtype=self.dtype),
            )
        else:
            intensities = self._index_diffraction_spots(
                array=self.array,
                orientation_matrices=orientation_matrices,
                hkl=hkl,
                mask_all=mask,
                sampling=self.sampling,
                cell=cell,
                sg_max=sg_max,
                g_max=g_max,
                centering=centering,
                energy=energy if energies is None else energies[..., None, None],
                radius=radius,
            )

        reciprocal_lattice_vectors = np.matmul(
            cell.reciprocal(),
            np.swapaxes(orientation_matrices, -2, -1),
        )

        return IndexedDiffractionPatterns(
            intensities,
            hkl[mask],
            reciprocal_lattice_vectors=reciprocal_lattice_vectors,
            ensemble_axes_metadata=self.ensemble_axes_metadata,
            metadata=self.metadata,
        )

    @property
    def fftshift(self) -> bool:
        """
        True if the zero-frequency is shifted to the center of the array.
        """
        return self._fftshift

    @property
    def sampling(self) -> tuple[float, float]:
        """Sampling of diffraction patterns in `x` and `y` [1 / Å]."""
        return self._sampling

    @property
    def angular_sampling(self) -> tuple[float, float]:
        """
        Angular sampling of diffraction patterns in `x` and `y` [mrad].

        The angular sampling scales with the wavelength. For diffraction patterns of
        several energies it is that of the highest energy, which is not the sampling
        of the other energies: index one energy first to get its own. Methods that
        use scattering angles evaluate each energy with its own sampling.
        """
        wavelength = energy2wavelength(self._get_energy())
        return (
            self.sampling[0] * wavelength * 1e3,
            self.sampling[1] * wavelength * 1e3,
        )

    @property
    def max_angles(self) -> tuple[float, float]:
        """Maximum scattering angle in `x` and `y` [mrad]. For diffraction patterns of
        several energies, that of the highest energy (see `angular_sampling`)."""
        return (
            self.shape[-2] // 2 * self.angular_sampling[0],
            self.shape[-1] // 2 * self.angular_sampling[1],
        )

    @property
    def max_frequency(self):
        """Maximum spatial frequency in `x` and `y` [1 / Å]."""
        return abs(self.limits[0][1]), abs(self.limits[1][1])

    @property
    def limits(self) -> list[tuple[float, float]]:
        """Lowest and highest spatial frequency in `x` and `y` [1 / Å]."""
        limits = []
        for i in (-2, -1):
            if self.shape[i] % 2:
                limits += [
                    (
                        -(self.shape[i] - 1) // 2 * self.sampling[i],
                        (self.shape[i] - 1) // 2 * self.sampling[i],
                    )
                ]
            else:
                limits += [
                    (
                        -self.shape[i] // 2 * self.sampling[i],
                        (self.shape[i] // 2 - 1) * self.sampling[i],
                    )
                ]
        return limits

    @property
    def angular_limits(self) -> list[tuple[float, float]]:
        """Lowest and highest scattering angle in `x` and `y` [mrad]. For diffraction
        patterns of several energies, those of the highest energy (see
        `angular_sampling`)."""

        limits = self.limits
        wavelength = energy2wavelength(self._get_energy())
        limits[0] = (
            limits[0][0] * wavelength * 1e3,
            limits[0][1] * wavelength * 1e3,
        )
        limits[1] = (
            limits[1][0] * wavelength * 1e3,
            limits[1][1] * wavelength * 1e3,
        )
        return limits

    @property
    def offset(self) -> tuple[float, float]:
        limits = self.limits
        return limits[0][0], limits[1][0]

    @property
    def _first_pixel_coordinates(self) -> tuple[float, float]:
        # Unshifted patterns store the zero frequency first; the negative
        # frequencies follow the positive ones and are reached periodically.
        if self.fftshift:
            return self.offset
        return 0.0, 0.0

    @property
    def extent(self) -> tuple[float, float]:
        limits = self.limits
        return limits[0][0] - limits[0][1], limits[1][0] - limits[1][1]

    @property
    def coordinates(self) -> tuple[np.ndarray, np.ndarray]:
        """Reciprocal-space frequency coordinates [1 / Å]."""

        return (
            self.axes_metadata[-2].coordinates(self.base_shape[-2]),
            self.axes_metadata[-1].coordinates(self.base_shape[-1]),
        )

    @property
    def angular_coordinates(self) -> tuple[np.ndarray, np.ndarray]:
        """Scattering angle coordinates [mrad]. For diffraction patterns of several
        energies, those of the highest energy (see `angular_sampling`)."""

        # Derived from `coordinates` so the storage order (shifted or
        # unshifted, even or odd n) is handled in one place.
        xp = get_array_module(self.array)
        wavelength = energy2wavelength(self._get_energy())
        k_x, k_y = self.coordinates
        alpha_x = xp.asarray(k_x, dtype=get_dtype()) * (wavelength * 1e3)
        alpha_y = xp.asarray(k_y, dtype=get_dtype()) * (wavelength * 1e3)
        return alpha_x, alpha_y

    @staticmethod
    def _batch_interpolate_bilinear(array, new_sampling, sampling, new_gpts):
        xp = get_array_module(array)
        v, u, vw, uw = _fourier_space_bilinear_nodes_and_weight(
            array.shape[-2:],
            new_gpts,
            sampling,
            new_sampling,
            xp,
            np.finfo(array.dtype).dtype,  # real, also for complex patterns
        )

        old_shape = array.shape
        array = array.reshape((-1,) + array.shape[-2:])

        old_sums = array.sum((-2, -1), keepdims=True)

        if xp is cp:
            # the kernel types the pattern and the weights alike
            array = interpolate_bilinear_cuda(
                array, v, u, vw.astype(array.dtype), uw.astype(array.dtype)
            )
        elif xp is np:
            array = _interpolate_bilinear(array, v, u, vw, uw)
        else:
            array = _interpolate_bilinear_gather(array, v, u, vw, uw)

        array = array / array.sum((-2, -1), keepdims=True) * old_sums

        return array.reshape(old_shape[:-2] + array.shape[-2:])

    def interpolate(
        self,
        sampling: Optional[str | float | tuple[float, float]] = None,
        gpts: Optional[int | tuple[int, int]] = None,
    ):
        """
        Interpolate diffraction pattern(s) producing equivalent pattern(s) with a
        different sampling. A sampling finer than that of the diffraction patterns, or
        more `gpts`, is accepted: the interpolation is bilinear and adds no angular
        resolution, and the new frequencies outside the range of the patterns'
        frequencies (a pixel or two at the ends of each axis) take the value of the
        nearest edge pixel, up to the renormalisation that keeps the sums.

        Parameters
        ----------
        sampling : 'uniform' or float or two floats
            Sampling of diffraction patterns after interpolation in `x` and `y` [1 / Å].
            If a single value, the same sampling is used for both axes. If 'uniform',
            the diffraction patterns are down-sampled along the axis with the smallest
            pixel size such that the sampling is uniform.
        gpts : int or tuple of int
            Number of grid points of the diffraction patterns after interpolation in
            `x` and `y`.
            Do not use if 'sampling' is used.

        Returns
        -------
        interpolated_diffraction_patterns : DiffractionPatterns
            The interpolated diffraction pattern(s).
        """

        gpts, sampling = _diffraction_pattern_resampling_gpts(
            self.sampling, self.base_shape, sampling, gpts, adjust_sampling=False
        )

        array = self.no_base_chunks().array
        if np.issubdtype(array.dtype, np.integer):
            # counts, e.g. from a detector, are interpolated in the configured
            # precision
            array = array.astype(get_dtype(complex=False))

        if self.is_lazy:
            array = array.map_blocks(
                self._batch_interpolate_bilinear,
                sampling=self.sampling,
                new_sampling=sampling,
                new_gpts=gpts,
                chunks=array.chunks[:-2] + ((gpts[0],), (gpts[1],)),
                # explicit: inference calls the function on a zero-size block,
                # which it cannot interpolate, and would fall back to a NumPy
                # meta, so a CuPy result would report its device as "cpu"
                meta=get_array_module(array).array((), dtype=array.dtype),
            )
        else:
            array = self._batch_interpolate_bilinear(
                array, sampling=self.sampling, new_sampling=sampling, new_gpts=gpts
            )

        kwargs = self._copy_kwargs(exclude=("array",))
        kwargs["sampling"] = sampling
        kwargs["array"] = array
        return self.__class__(**kwargs)

    def _check_integration_limits(self, inner: float, outer: float):
        if inner > outer:
            raise RuntimeError(
                f"Inner detection ({inner} mrad) angle cannot exceed the outer"
                f" detection angle ({outer} mrad)."
            )

        if (outer > self.max_angles[0]) or (outer > self.max_angles[1]):
            if not np.isclose(min(self.max_angles), outer, atol=1e-5):
                raise RuntimeError(
                    f"Outer integration limit cannot exceed the maximum simulated angle"
                    f" ({outer} mrad > {min(self.max_angles)} mrad), increase the"
                    " number of grid points."
                )

    def gaussian_source_size(
        self, sigma: float | tuple[float, float]
    ) -> DiffractionPatterns:
        """
        Simulate the effect of a finite source size on diffraction pattern(s) using a
        Gaussian filter.

        The filter is not applied to diffraction pattern individually, but the intensity
        of diffraction patterns are mixed across scan axes. Applying this filter
        requires two linear scan axes.

        Applying this filter before integrating the diffraction patterns will produce
        the same image as integrating the diffraction patterns first then applying a
        Gaussian filter.

        Parameters
        ----------
        sigma : float or two float
            Standard deviation of Gaussian kernel in the `x` and `y`-direction. If given
            as a single number, the standard deviation is equal for both axes.

        Returns
        -------
        filtered_diffraction_patterns : DiffractionPatterns
            The filtered diffraction pattern(s).
        """

        return _gaussian_source_size(self, sigma)

    def lorentzian_source_size(
        self,
        half_width: float | tuple[float, float],
        truncate: float = 10.0,
    ) -> DiffractionPatterns:
        """
        Simulate the effect of a finite source size on diffraction pattern(s) using a
        Lorentzian (Cauchy) filter.

        The filter mixes intensities across scan axes (not within each diffraction
        pattern) and requires two linear scan axes. Applying this filter before
        integrating gives the same result as integrating first and then applying a
        :meth:`lorentzian_filter` to the resulting images.

        Parameters
        ----------
        half_width : float or two float
            Half-width at half-maximum (HWHM) of the Lorentzian kernel in the ``x``
            and ``y``-direction [Å]. If given as a single number it is equal for
            both axes.
        truncate : float, optional
            Truncate the kernel at this many half-widths (default is 10.0).

        Returns
        -------
        filtered_diffraction_patterns : DiffractionPatterns
            The filtered diffraction pattern(s).

        Notes
        -----
        The Lorentzian kernel is parameterized by its HWHM γ (``half_width``),
        with FWHM_L = 2γ. This differs from :meth:`gaussian_source_size`,
        which uses the standard deviation σ (FWHM_G ≈ 2.3548·σ).
        """
        return _lorentzian_source_size(self, half_width, truncate)

    def voigtian_source_size(
        self,
        gaussian_sigma: float | tuple[float, float],
        lorentzian_gamma: float | tuple[float, float],
        truncate: float = 10.0,
    ) -> DiffractionPatterns:
        """
        Simulate the effect of a finite source size on diffraction pattern(s) using a
        Voigt filter (convolution of Gaussian and Lorentzian).

        The filter mixes intensities across scan axes (not within each diffraction
        pattern) and requires two linear scan axes. Applying this filter before
        integrating gives the same result as integrating first and then applying a
        :meth:`voigtian_filter` to the resulting images.

        Parameters
        ----------
        gaussian_sigma : float or two float
            Standard deviation (σ) of the Gaussian component [Å]. If given as a
            single number it is equal for both axes.
        lorentzian_gamma : float or two float
            Half-width at half-maximum (HWHM, γ) of the Lorentzian component [Å].
            If given as a single number it is equal for both axes.
        truncate : float, optional
            Truncate the Lorentzian component at this many half-widths
            (default 10.0). The Gaussian component uses the SciPy default (4·σ).

        Returns
        -------
        filtered_diffraction_patterns : DiffractionPatterns
            The filtered diffraction pattern(s).

        Notes
        -----
        The Voigt profile combines two width parameters:

        * ``gaussian_sigma`` (σ): standard deviation of the Gaussian component,
          FWHM_G = 2√(2 ln 2)·σ ≈ 2.3548·σ.
        * ``lorentzian_gamma`` (γ): HWHM of the Lorentzian component,
          FWHM_L = 2γ.

        For the same FWHM, γ = FWHM / 2 but σ = FWHM / (2√(2 ln 2)) ≈ FWHM / 2.3548.
        """
        return _voigtian_source_size(self, gaussian_sigma, lorentzian_gamma, truncate)

    def pseudo_voigtian_source_size(
        self,
        gaussian_sigma: float | tuple[float, float],
        lorentzian_gamma: float | tuple[float, float],
        eta: float,
        truncate: float = 10.0,
    ) -> DiffractionPatterns:
        """
        Simulate the effect of a finite source size on diffraction pattern(s) using a
        pseudo-Voigtian filter (weighted sum of Gaussian and Lorentzian).

        The filter mixes intensities across scan axes (not within each diffraction
        pattern) and requires two linear scan axes. Applying this filter before
        integrating gives the same result as integrating first and then applying a
        :meth:`pseudo_voigtian_filter` to the resulting images.

        Parameters
        ----------
        gaussian_sigma : float or two float
            Standard deviation (σ) of the Gaussian component [Å]. If given as a
            single number it is equal for both axes.
        lorentzian_gamma : float or two float
            Half-width at half-maximum (HWHM, γ) of the Lorentzian component [Å].
            If given as a single number it is equal for both axes.
        eta : float
            Lorentzian mixing fraction η ∈ [0, 1]. η = 0 gives a pure Gaussian;
            η = 1 gives a pure Lorentzian.
        truncate : float, optional
            Truncate the kernel at this many effective half-widths (default 10.0).

        Returns
        -------
        filtered_diffraction_patterns : DiffractionPatterns
            The filtered diffraction pattern(s).

        Notes
        -----
        The pseudo-Voigt profile is PV = (1-η)·G + η·L, where G and L are
        Gaussian and Lorentzian profiles with widths σ and γ respectively. Width
        parameterization: FWHM_G = 2√(2 ln 2)·σ ≈ 2.3548·σ; FWHM_L = 2γ.
        """
        return _pseudo_voigtian_source_size(
            self, gaussian_sigma, lorentzian_gamma, eta, truncate
        )

    def poisson_noise(
        self,
        dose_per_area: Optional[float] = None,
        total_dose: Optional[float] = None,
        samples: int = 1,
        seed: Optional[int] = None,
    ):
        """
        Add Poisson noise (i.e. shot noise) to a measurement corresponding to the
        provided `total_dose` (per measurement if applied to an ensemble) or
        `dose_per_area` (not applicable for single measurements).

        Parameters
        ----------
        dose_per_area : float, optional
            The irradiation dose per unit of scan area [electrons per Å:sup:`2`].
            This is only valid if the diffraction patterns has two scan axes.
        total_dose : float, optional
            The irradiation dose per diffraction pattern.
        samples : int, optional
            The number of samples to draw from a Poisson distribution. If this is
            greater than 1, an additional ensemble axis will be added to the
            measurement.
        seed : int, optional
            Seed the random number generator.

        Returns
        -------
        noisy_measurement : BaseMeasurements
            The noisy measurement.
        """

        if len(_scan_shape(self)) < 2 and dose_per_area is not None:
            raise ValueError(
                "diffraction patterns has less than two scan axes, provide `total_dose`"
                " not `dose_per_area`"
            )

        # TODO: normalization

        return super().poisson_noise(
            dose_per_area=dose_per_area,
            total_dose=total_dose,
            samples=samples,
            seed=seed,
        )

    @staticmethod
    def _radial_binning(
        array,
        nbins_radial,
        nbins_azimuthal,
        sampling,
        inner,
        outer,
        fftshift,
        rotation,
        offset,
        sensitivity=None,
    ):
        xp = get_array_module(array)
        dtype = _averaged_dtype(array.dtype)

        if sensitivity is not None:
            weights = _radial_weight_map(
                gpts=array.shape[-2:],
                sampling=sampling,
                sensitivity=sensitivity,
                fftshift=fftshift,
                xp=xp,
                offset=offset,
            )
            array = array * weights

        # The flat index array and the separators are functions of the
        # detector geometry alone, but indexing a device array with a host
        # index array copies it every call -- up to one int64 per grid point.
        flat_indices, separators = _radial_binning_device_arrays(
            array,
            sampling=sampling,
            inner=inner,
            outer=outer,
            nbins_radial=nbins_radial,
            nbins_azimuthal=nbins_azimuthal,
            rotation=rotation,
            offset=offset,
            fftshift=fftshift,
        )
        n_bins = int(len(separators)) - 1

        new_shape = array.shape[:-2] + (nbins_radial, nbins_azimuthal)

        array = array.reshape(
            (
                -1,
                array.shape[-2] * array.shape[-1],
            )
        )[..., flat_indices]

        # The sums keep the precision of the patterns, as _AbstractRadialDetector's
        # declared output dtype does (the real counterpart of the waves' precision),
        # whatever the precision of a sensitivity. Integer counts are summed in the
        # configured precision: their own type wraps around (uint8, uint16), and the
        # GPU kernel reads floating point.
        if array.dtype != dtype:
            array = array.astype(dtype)
        result = xp.zeros(
            (
                array.shape[0],
                n_bins,
            ),
            dtype=dtype,
        )

        if xp is cp:
            sum_run_length_encoded_cuda(array, result, separators)

        elif backend.tp is not None and xp is backend.tp:
            from abtem.core._torch import sum_run_length_encoded

            sum_run_length_encoded(array, result, separators)

        else:
            _sum_run_length_encoded(array, result, separators)

        return result.reshape(new_shape)

    @_per_energy(shared_outer=True)
    def polar_binning(
        self,
        nbins_radial: int,
        nbins_azimuthal: int,
        inner: float = 0.0,
        outer: Optional[float] = None,
        rotation: float = 0.0,
        offset: tuple[float, float] = (0.0, 0.0),
        sensitivity: Optional[Callable] = None,
    ):
        """
        Create polar measurements from the diffraction patterns by binning the
        measurements on a polar grid. This method may be used to simulate a segmented
        detector with a specified number of radial and azimuthal bins.

        Each bin is a segment of an annulus and the bins are spaced equally in the
        radial and azimuthal directions.
        The bins fit between a given inner and outer integration limit, they may be
        rotated around the origin, and their center may be shifted from the origin.

        Parameters
        ----------
        nbins_radial : int
            Number of radial bins.
        nbins_azimuthal : int
            Number of angular bins.
        inner : float
            Inner integration limit of the bins [mrad] (default is 0.0).
        outer : float
            Outer integration limit of the bins [mrad]. If not specified, this is set to
            be the maximum detected angle of the diffraction pattern. For a
            multi-energy ensemble it is the maximum angle of the highest energy, which
            every energy reaches.
        rotation : float
            Rotation of the bins around the origin [rad] (default is 0.0).
        offset : two float
            Offset of the bins from the origin in `x` and `y` [mrad].
            Default is (0.0, 0.0).
        sensitivity : callable, optional
            Function mapping radial scattering angle [mrad] to a per-pixel sensitivity
            weight. If given, the diffraction patterns are weighted by this factor before
            binning, simulating a radially varying detector sensitivity. By default the
            bins are uniformly sensitive.

        Returns
        -------
        polar_measurements : PolarMeasurements
            The polar measurements.

        Raises
        ------
        TypeError
            If the diffraction patterns are complex.
        """

        if nbins_radial <= 0 or nbins_azimuthal <= 0:
            raise RuntimeError("number of bins must be greater than zero")

        if np.iscomplexobj(self.array):
            raise TypeError(
                "polar binning of complex diffraction patterns is not supported, "
                "bin their `.intensity()` instead"
            )

        if outer is None:
            outer = min(self.max_angles)

        self._check_integration_limits(inner, outer)
        xp = get_array_module(self.array)

        if self.is_lazy:
            array = self.array.map_blocks(
                self._radial_binning,
                nbins_radial=nbins_radial,
                nbins_azimuthal=nbins_azimuthal,
                sampling=self.angular_sampling,
                inner=inner,
                outer=outer,
                fftshift=self.fftshift,
                rotation=rotation,
                offset=offset,
                sensitivity=sensitivity,
                drop_axis=(len(self.shape) - 2, len(self.shape) - 1),
                chunks=self.array.chunks[:-2]
                + (
                    (nbins_radial,),
                    (nbins_azimuthal,),
                ),
                new_axis=(
                    len(self.shape) - 2,
                    len(self.shape) - 1,
                ),
                meta=xp.array((), dtype=_averaged_dtype(self.array.dtype)),
            )
        else:
            array = self._radial_binning(
                self.array,
                nbins_radial=nbins_radial,
                nbins_azimuthal=nbins_azimuthal,
                sampling=self.angular_sampling,
                inner=inner,
                outer=outer,
                fftshift=self.fftshift,
                rotation=rotation,
                offset=offset,
                sensitivity=sensitivity,
            )

        radial_sampling = (outer - inner) / nbins_radial
        azimuthal_sampling = 2 * np.pi / nbins_azimuthal

        return PolarMeasurements(
            array,
            radial_sampling=radial_sampling,
            azimuthal_sampling=azimuthal_sampling,
            radial_offset=inner,
            azimuthal_offset=rotation,
            ensemble_axes_metadata=self.ensemble_axes_metadata,
            metadata=self.metadata,
        )

    @_per_energy(shared_outer=True)
    def radial_binning(
        self, step_size: float = 1.0, inner: float = 0.0, outer: Optional[float] = None
    ) -> PolarMeasurements:
        """
        Create polar measurement(s) from the diffraction pattern(s) by binning the
        measurements in annular regions. This method may be used to simulate a segmented
        detector with a specified number of radial bins.

        This is equivalent to detecting a wave function using the
        `FlexibleAnnularDetector`.

        Parameters
        ----------
        step_size : float, optional
            Radial extent of the bins [mrad]. Default is 1.0.
        inner : float, optional
            Inner integration limit of the bins [mrad]. Default is 0.0.
        outer : float, optional
            Outer integration limit of the bins [mrad]. If not specified, this is set to
            be the maximum detected angle of the diffraction pattern. For a
            multi-energy ensemble it is the maximum angle of the highest energy, which
            every energy reaches. Every bin is ``step_size`` wide, so if
            ``outer - inner`` is not a multiple of ``step_size`` the trailing partial
            step is dropped and the last bin ends at ``inner + n * step_size``.

        Returns
        -------
        radially_binned_measurement : PolarMeasurements
            Radially binned polar measurement(s).

        Raises
        ------
        TypeError
            If the diffraction patterns are complex.
        """

        if outer is None:
            outer = min(self.max_angles)

        # Bins are step_size wide, as documented: the last partial step (if
        # outer - inner is not a multiple of step_size) is dropped rather than
        # spread over the others.
        nbins_radial = safe_floor_int((outer - inner) / step_size)
        return self.polar_binning(
            nbins_radial, 1, inner, inner + nbins_radial * step_size
        )

    @staticmethod
    def _integrate_fourier_space(
        array,
        sampling,
        inner,
        outer,
        fftshift,
        offset,
        sensitivity=None,
        result_dtype=None,
    ):
        xp = get_array_module(array)

        bins = _annular_detector_mask(
            gpts=array.shape[-2:],
            sampling=sampling,
            inner=inner,
            outer=outer,
            fftshift=fftshift,
            offset=offset,
            xp=xp,
            sensitivity=sensitivity,
        )

        integrated = xp.sum(array * bins, axis=(-2, -1))
        if result_dtype is None:
            return integrated
        return integrated.astype(result_dtype, copy=False)

    @_per_energy
    def integrate_radial(
        self,
        inner: float,
        outer: float = None,
        offset: tuple[float, float] = (0.0, 0.0),
        sensitivity: Optional[Callable] = None,
    ) -> Images:
        """
        Create images by integrating the diffraction patterns over an annulus defined by
        an inner and outer integration angle.

        Parameters
        ----------
        inner : float
            Inner integration limit [mrad].
        outer : float
            Outer integration limit [mrad].
        offset : tuple of float
            Offset of center of annular integration region [mrad].
        sensitivity : callable, optional
            Function mapping radial scattering angle [mrad] to a per-pixel sensitivity
            weight. If given, the diffraction patterns are weighted by this factor before
            integration, simulating a radially varying detector sensitivity. By default
            the detector is uniformly sensitive within the integration limits.

        Returns
        -------
        integrated_images : Images
            The integrated images.
        """
        if isinstance(inner, Sequence) or isinstance(outer, Sequence):
            if isinstance(inner, Number):
                inners = (inner,) * len(outer)
                outers = outer
            else:
                outers = (outer,) * len(inner)
                inners = inner

            measurements = [
                self.integrate_radial(inner=inner, outer=outer, sensitivity=sensitivity)
                for inner, outer in zip(inners, outers)
            ]

            measurements = stack(
                measurements,
                axis_metadata=NonLinearAxis(
                    label="Limits", values=tuple(zip(inners, outers)), units="mrad"
                ),
            )
            return measurements

        if outer is None:
            outer = min(self.max_angles)

        self._check_integration_limits(inner, outer)

        xp = get_array_module(self.array)
        result_dtype = _integrated_dtype(
            self.array.dtype, weighted=sensitivity is not None
        )

        if self.is_lazy:
            integrated_intensity = self.array.map_blocks(
                self._integrate_fourier_space,
                sampling=self.angular_sampling,
                inner=inner,
                outer=outer,
                fftshift=self.fftshift,
                offset=offset,
                sensitivity=sensitivity,
                result_dtype=result_dtype,
                drop_axis=(len(self.shape) - 2, len(self.shape) - 1),
                meta=xp.array((), dtype=result_dtype),
            )
        else:
            integrated_intensity = self._integrate_fourier_space(
                self.array,
                sampling=self.angular_sampling,
                inner=inner,
                outer=outer,
                fftshift=self.fftshift,
                offset=offset,
                sensitivity=sensitivity,
                result_dtype=result_dtype,
            )

        return _reduced_scanned_images_or_line_profiles(integrated_intensity, self)

    def integrated_center_of_mass(self) -> Images:
        """
        Calculate integrated center-of-mass (iCOM) images from diffraction patterns.
        This method is only implemented for diffraction patterns with exactly two scan
        axes.

        Returns
        -------
        icom_images : Images
            The iCOM images.
        """
        com = self.center_of_mass()

        if isinstance(com, Images):
            return com.integrate_gradient()
        else:
            raise RuntimeError(
                f"Integrated center-of-mass not implemented for DiffractionPatterns"
                f" with {len(_scan_shape(self))} scan axes."
            )

    @staticmethod
    def _com(array: np.ndarray, x: np.ndarray, y: np.ndarray):
        total_intensity = array.sum(axis=(-2, -1))
        com_x = (array * x[:, None]).sum(axis=(-2, -1)) / total_intensity
        com_y = (array * y[None]).sum(axis=(-2, -1)) / total_intensity
        com = com_x + 1.0j * com_y
        # Integer counts are summed in float64 (exact for realistic counts);
        # the centers are returned in the precision of the coordinates.
        return com.astype(np.result_type(x.dtype, y.dtype, np.complex64), copy=False)

    @_per_energy
    def center_of_mass(self, units: str = "1/Å") -> Images | RealSpaceLineProfiles:
        """
        Calculate center-of-mass images or line profiles from diffraction patterns.
        The results are of type `complex` where the real and imaginary part represents
        the `x` and `y` component.

        Parameters
        ----------
        units : {'1/Å', 'mrad'}
            Units of the center-of-mass values of the output images or line profiles.
            Default is '1/Å'.

        Returns
        -------
        com_images : Images
            Center-of-mass images.
        com_line_profiles : RealSpaceLineProfiles
            Center-of-mass line profiles (returned if there is only one scan axis).
        """

        if units == "mrad":
            x, y = self.angular_coordinates
        elif units == "1/Å":
            x, y = self.coordinates
        else:
            raise ValueError("units must be '1/Å' or 'mrad'")

        xp = get_array_module(self.array)

        # Coordinates in the precision of the data, so that float32 patterns give
        # complex64 centers; counts of integer type get the configured precision.
        if np.issubdtype(self.array.dtype, np.floating):
            coordinate_dtype = np.result_type(self.array.dtype, np.float32)
        else:
            coordinate_dtype = get_dtype(complex=False)
        x = xp.asarray(x, dtype=coordinate_dtype)
        y = xp.asarray(y, dtype=coordinate_dtype)

        if self.is_lazy:
            base_axes = tuple(
                range(
                    len(self.ensemble_shape),
                    len(self.base_shape) + len(self.ensemble_shape),
                )
            )
            array = self.array.map_blocks(
                self._com,
                x=x,
                y=y,
                drop_axis=base_axes,
                dtype=np.result_type(x.dtype, y.dtype, np.complex64),
            )
        else:
            array = self._com(self.array, x=x, y=y)

        return _reduced_scanned_images_or_line_profiles(array, self)

    @staticmethod
    def _bandlimit(
        array: np.ndarray,
        inner: float,
        outer: float,
        angular_coordinates: tuple[np.ndarray, np.ndarray],
    ):
        alpha_x, alpha_y = angular_coordinates
        alpha = np.sqrt(alpha_x[:, None] ** 2 + alpha_y[None] ** 2)

        block = alpha > inner

        if outer != np.inf:
            block *= alpha < outer

        return array * block

    @_per_energy
    def bandlimit(
        self, inner: float = 0.0, outer: float = np.inf
    ) -> DiffractionPatterns:
        """
        Bandlimit diffraction pattern(s) by setting everything outside an annulus
        defined by two radial angles to zero.

        Parameters
        ----------
        inner : float
            Inner limit of zero region [mrad].
        outer : float
            Outer limit of zero region [mrad].

        Returns
        -------
        band-limited_diffraction_patterns : DiffractionPatterns
            The band-limited diffraction pattern(s).
        """
        xp = get_array_module(self.array)

        if self.is_lazy:
            array = self.no_base_chunks().array.map_blocks(
                self._bandlimit,
                inner=inner,
                outer=outer,
                angular_coordinates=self.angular_coordinates,
                meta=xp.array((), dtype=self.array.dtype),
            )
        else:
            array = self._bandlimit(self.array, inner, outer, self.angular_coordinates)

        kwargs = self._copy_kwargs(exclude=("array",))
        kwargs["array"] = array
        return self.__class__(**kwargs)

    @staticmethod
    def _crop(array: np.ndarray, gpts: tuple[int, int], fftshift: bool = True):
        # fft_crop keeps the corners of an *unshifted* spectrum (zero
        # frequency at index 0), so only an fftshifted array needs shifting
        # there and back.
        if not fftshift:
            return fft_crop(array, new_shape=gpts)
        xp = get_array_module(array)
        array = xp.fft.fftshift(
            fft_crop(xp.fft.ifftshift(array, axes=(-2, -1)), new_shape=gpts),
            axes=(-2, -1),
        )
        return array

    def crop(
        self,
        max_angle: Optional[float] = None,
        max_frequency: Optional[float] = None,
        gpts: Optional[tuple[int, int]] = None,
    ) -> DiffractionPatterns:
        """
        Crop the diffraction patterns such that they only include spatial frequencies
        (scattering angles) up to a given limit.

        Parameters
        ----------
        max_angle : float, optional
            The maximum included scattering angle in the cropped diffraction patterns.
            Not available for diffraction patterns of several energies.
        max_frequency : float, optional
            The maximum included spatial frequency in the cropped diffraction patterns.
        gpts : tuple of int
            The number of gpts in the cropped diffraction patterns.

        Returns
        -------
        cropped_diffraction_patterns : DiffractionPatterns
            The cropped diffraction pattern(s).
        """

        none_args = (max_angle is None) + (max_frequency is None) + (gpts is None)

        if none_args != 2:
            raise ValueError(
                "provide exactly one of 'max_angle', 'max_frequency' or 'gpts'"
            )

        if max_angle is not None:
            _refuse_max_angle_for_several_energies(self, "`max_frequency` or `gpts`")

        if gpts is None and max_angle is not None:
            gpts = (
                int(2 * np.round(max_angle / self.angular_sampling[0])) + 1,
                int(2 * np.round(max_angle / self.angular_sampling[1])) + 1,
            )
        elif gpts is None and max_frequency is not None:
            gpts = (
                int(2 * np.round(max_frequency / self.sampling[0])) + 1,
                int(2 * np.round(max_frequency / self.sampling[1])) + 1,
            )

        if gpts is None:
            raise ValueError()

        if self.is_lazy:
            xp = get_array_module(self.array)
            array = self.no_base_chunks().array
            array = array.map_blocks(
                self._crop,
                gpts=gpts,
                fftshift=self.fftshift,
                chunks=array.chunks[:-2] + gpts,
                meta=xp.array((), dtype=self.dtype),
            )
        else:
            array = self._crop(self.array, gpts=gpts, fftshift=self.fftshift)

        kwargs = self._copy_kwargs(exclude=("array",))
        kwargs["array"] = array
        return self.__class__(**kwargs)

    @staticmethod
    def _azimuthal_step_row_blocks(
        coordinates: tuple[np.ndarray, np.ndarray],
        radial_sampling: float,
        width: float,
        block_pixels: int = 1 << 16,
    ):
        """Yield `(start, first, last)` for blocks of whole rows of the pattern: the
        first and last step bin of every pixel of the rows starting at row `start`,
        as 2-D int32 arrays.

        Bin k holds r with `k * radial_sampling - width / 2 <= r <
        k * radial_sampling + width / 2`, that is `first <= k <= last`. The radii
        are found in double precision, and the quotients are rounded as in
        `safe_ceiling_int`, so an edge at a decimal multiple of the sampling is not
        missed by rounding noise. The blocks hold about `block_pixels` pixels, so the
        float64 temporaries stay small whatever the size of the pattern.
        """
        x, y = (np.asarray(c, dtype=np.float64) for c in coordinates)

        def bound(q, shift, offset):
            np.add(q, shift, out=q)
            np.divide(q, radial_sampling, out=q)
            np.add(q, offset, out=q)
            np.round(q, 7, out=q)
            np.floor(q, out=q)
            return q.astype(np.int32)

        rows = max(block_pixels // max(len(y), 1), 1)
        for start in range(0, len(x), rows):
            r = np.hypot(x[start : start + rows, None], y[None, :])
            first = bound(r.copy(), -width / 2, 1.0)
            last = bound(r, width / 2, 0.0)  # r itself is not needed after this
            yield start, first, last

    @staticmethod
    def _azimuthal_step_bounds(
        coordinates: tuple[np.ndarray, np.ndarray],
        radial_sampling: float,
        width: float,
        device: str = "cpu",
    ) -> tuple[np.ndarray, np.ndarray]:
        """The first and last step bin of every pixel, as int32 arrays on `device`.
        `coordinates` are the 1-D pixel-unit coordinates of the x and y axes.

        The bins are found in double precision on the host, then copied to the
        device once: every block of a lazy average shares the copy instead of
        transferring both arrays itself. Blocks that find the copy on another device
        than their own (the node ran on a different worker, with several GPUs in one
        process) copy it themselves: see `_on_device_of`.

        The bounds are found a block of rows at a time (see
        `_azimuthal_step_row_blocks`) and written into the int32 results, so the
        peak host memory is the two results and a few small blocks, rather than a
        meshgrid and its pattern-sized temporaries.
        """
        row_blocks = DiffractionPatterns._azimuthal_step_row_blocks
        shape = tuple(len(c) for c in coordinates)
        first = np.empty(shape, dtype=np.int32)
        last = np.empty(shape, dtype=np.int32)
        for start, first_rows, last_rows in row_blocks(
            coordinates, radial_sampling, width
        ):
            first[start : start + len(first_rows)] = first_rows
            last[start : start + len(last_rows)] = last_rows
        return copy_to_device(first, device), copy_to_device(last, device)

    @staticmethod
    def _azimuthal_step_runs(
        coordinates: tuple[np.ndarray, np.ndarray],
        radial_sampling: float,
        width: float,
        num_bins: int,
        device: str = "cpu",
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The pixels of every step bin as runs, for a single-pass average: the
        flat pixel indices ordered by bin, the separators of the bins' runs and
        the number of pixels in each bin, on `device`.

        A pixel is in the bins `first..last` of `_azimuthal_step_bounds`, which
        is one bin with the default `width == radial_sampling` and several for
        overlapping bins; it then appears once in the run of each. With
        overlapping bins (`width > radial_sampling`) the runs, and the gather of
        the pixels they index, are larger than the pattern by a factor of about
        `width / radial_sampling`. Within a bin the pixels keep their order in the
        pattern.

        The runs are sorted a block of rows at a time, in two passes over the
        blocks of `_azimuthal_step_row_blocks`: the first counts the pixels of
        every bin, which places the runs, and the second sorts each block by bin
        and writes it into its place in the runs. Only the runs themselves, int32
        indices when the pattern has fewer than 2**31 pixels, are pattern-sized.
        """
        row_blocks = DiffractionPatterns._azimuthal_step_row_blocks
        size = int(np.prod([len(c) for c in coordinates]))
        index_dtype = np.int32 if size < 2**31 else np.int64

        def clipped(first, last):
            # the bins of a pixel, first..last, within 0..num_bins - 1
            first = np.maximum(first.ravel(), 0)
            last = np.minimum(last.ravel(), num_bins - 1)
            return first, last, np.maximum(last - first + 1, 0)

        # a bin is in the range of a pixel from its first to its last: a bincount
        # of the firsts less a bincount of the bins after the lasts, accumulated
        delta = np.zeros(num_bins + 1, dtype=np.int64)
        for _, first, last in row_blocks(coordinates, radial_sampling, width):
            first, last, counts = clipped(first, last)
            valid = counts > 0
            delta += np.bincount(first[valid], minlength=num_bins + 1)
            delta -= np.bincount(last[valid] + 1, minlength=num_bins + 1)
        bin_counts = np.cumsum(delta)[:num_bins]
        separators = np.concatenate(([0], np.cumsum(bin_counts))).astype(np.int64)

        pixels = np.empty(int(separators[-1]), dtype=index_dtype)
        cursor = separators[:-1].copy()  # next free place in the run of each bin
        for start, first, last in row_blocks(coordinates, radial_sampling, width):
            first, last, counts = clipped(first, last)
            first = first.astype(np.int64)
            if counts.size and counts.max() <= 1:  # no pixel in several bins
                pixel = np.flatnonzero(counts)
                bins = first[pixel]
            else:
                pixel = np.repeat(np.arange(first.size, dtype=np.int64), counts)
                # the bin of each copy of a pixel: its first bin plus the copy's rank
                starts = np.cumsum(counts) - counts
                bins = np.repeat(first - starts, counts)
                bins += np.arange(pixel.size, dtype=np.int64)
            order = np.argsort(bins, kind="stable")
            bins = bins[order]
            block_counts = np.bincount(bins, minlength=num_bins)
            block_starts = np.cumsum(block_counts) - block_counts
            places = cursor[bins] + (np.arange(bins.size) - block_starts[bins])
            pixels[places] = pixel[order] + start * len(coordinates[1])
            cursor += block_counts
        return (
            copy_to_device(pixels, device),
            copy_to_device(separators, device),
            copy_to_device(bin_counts, device),
        )

    @staticmethod
    def _azimuthal_average(
        array: np.ndarray,
        centers: np.ndarray,
        weighting_function: str,
        width: float,
        coordinates: Optional[tuple[np.ndarray, np.ndarray]] = None,
        coordinate_dtype: Optional[np.dtype] = None,
        step_bounds: Optional[tuple[np.ndarray, np.ndarray]] = None,
        step_runs: Optional[tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
        result_dtype: Optional[np.dtype] = None,
    ):
        """Azimuthal averages of the pixel-unit patterns in the last two axes.

        The averages have the dtype `result_dtype`, by default that of `array`.

        `step_runs` (`_azimuthal_step_runs`) average the step bins in one pass;
        `step_bounds` are the first and last bin of every pixel, for averaging
        the step bins one by one. `coordinates` are the 1-D pixel-unit
        coordinates of the x and y axes and `coordinate_dtype` the precision they
        are cast to, for the Gaussian weighting.
        """
        xp = get_array_module(array)
        result_dtype = np.dtype(array.dtype if result_dtype is None else result_dtype)

        if step_runs is not None:
            # One gather of the binned pixels and one summing pass, instead of a
            # pattern-sized mask and masked sum per bin.
            pixels, separators, counts = (
                _on_device_of(run, array) for run in step_runs
            )
            flat = array.reshape((-1, array.shape[-2] * array.shape[-1]))
            gathered = flat[:, pixels]
            if not _is_inexact(gathered.dtype):
                # Integer counts are summed in the precision of the average, not in
                # their own type, which wraps around (uint8, int16, uint16) and which
                # the floating point kernels of the GPU cannot read.
                gathered = gathered.astype(
                    result_dtype if _is_inexact(result_dtype) else get_dtype()
                )
            sums = _sum_runs(gathered, separators)
            # an empty bin averages to 0, as bin by bin
            values = sums / xp.maximum(counts, 1).astype(sums.real.dtype)
            values = values.reshape(array.shape[:-2] + centers.shape)
            return values.astype(result_dtype, copy=False)

        if weighting_function == "step":
            # On the device of the array, unless a node shared by the blocks was
            # computed elsewhere (see _azimuthal_step_bounds).
            first, last = (_on_device_of(bound, array) for bound in step_bounds)
        else:
            # Broadcast rather than meshgrid, which not every array module has.
            x, y = (xp.asarray(c, dtype=coordinate_dtype) for c in coordinates)
            r = np.sqrt(x[:, None] ** 2 + y[None, :] ** 2)

        # The result dtype, not the default float64, which ignores the configured
        # precision and silently drops the imaginary part when the summed values
        # are assigned back in; and not an integer dtype, which would truncate the
        # averages. On the device of the array: a host array cannot take the device
        # sums assigned into it.
        values = xp.zeros(array.shape[:-2] + centers.shape, dtype=result_dtype)
        for i, center in enumerate(centers):
            if weighting_function == "step":
                mask = (first <= i) & (i <= last)
            else:
                mask = np.exp(-((r - center) ** 2) / (width**2 / 2))

            weight = np.sum(mask)

            if weight > 0:
                values[..., i] = np.sum(array * mask, axis=(-2, -1)) / weight
            else:
                values[..., i] = 0.0

        return values

    def azimuthal_average(
        self,
        max_angle: Optional[float] = None,
        radial_sampling: float = 1.0,
        weighting_function: str = "step",
        width: float = 1.0,
    ) -> ReciprocalSpaceLineProfiles:
        """
        Calculate the azimuthal averages of the diffraction patterns.

        The radial bins are centered at multiples of `radial_sampling`, starting at
        zero. Radii are measured in units of the smallest angular sampling, from the
        integer frequency indices of the pixels. The pixels of a step bin are chosen
        from these radii in double precision on the host, with each pixel's position
        in units of `radial_sampling` rounded to 7 decimals. A pixel on the edge of a
        bin belongs to the bin above the edge, at every precision and pattern size.
        With the default bins and equal sampling no pixel is on an edge; pixels are on
        edges for other values of `radial_sampling` and `width`, and for ratios of the
        x and y sampling whose denominator in lowest terms is even (3:2, 5:4).

        Parameters
        ----------
        max_angle : float, optional
            The maximum included scattering angle in the azimuthal averages [mrad].
        radial_sampling : float, optional
            The radial sampling of the azimuthal averages, as a multiple of the
            smallest value of the x and y component of the angular sampling.
            Default is 1.
        weighting_function : str
            The weighting function to determining how to average the diffraction
            patterns. The weighting function determines the shape of the mask that is
            applied to the diffraction patterns before averaging. The options are 'step'
            and 'gaussian'. Default is 'step'.
        width : float, optional
            The width of the weighting function, as a multiple of the smallest value
            of the x and y component of the angular sampling. Default is 1.
            For the 'step' weighting function, this is the full width of the ring: bin
            `k` holds the pixels with
            `k * radial_sampling - width / 2 <= r < k * radial_sampling + width / 2`,
            so the default bins do not overlap. With overlapping bins
            (`width > radial_sampling`) the pixel runs gathered and summed, and
            their memory, grow in proportion to `width / radial_sampling`.
            For the 'gaussian' weighting function, the weight is
            `exp(-(r - c)**2 / (width**2 / 2))`, a Gaussian with a standard deviation
            of `width / 2`.

        Returns
        -------
        azimuthal_averages : ReciprocalSpaceLineProfiles
            The azimuthal averages of the diffraction patterns.
        """

        if weighting_function not in ("step", "gaussian"):
            raise ValueError("weighting function must be 'step' or 'gaussian'")

        unit = min(self.angular_sampling)
        xp = get_array_module(self.array)
        coordinates = tuple(
            np.rint(np.asarray(k) / d) * (a / unit)
            for k, d, a in zip(self.coordinates, self.sampling, self.angular_sampling)
        )

        if max_angle is None:
            max_angle = -min(c.min() for c in coordinates)
        else:
            max_angle = max_angle / unit

        num_bins = safe_ceiling_int(max_angle / radial_sampling)
        centers = np.arange(num_bins) * radial_sampling

        if weighting_function == "step":
            # One node shared by every block, which holds the pattern-sized bounds:
            # two int32 arrays of 2 * 4 * n_pixels bytes (34 MB for 2048 x 2048), on
            # the device of the patterns, for as long as the graph or any of its
            # blocks is alive.
            #
            # By default the node holds the bins as runs instead (#602): the
            # binned pixel indices (int32, 4 * n_pixels bytes with the default
            # non-overlapping bins), averaged in one pass. With overlapping bins
            # (width > radial_sampling) the runs and the gather of the pixels they
            # index scale as width / radial_sampling.
            if AZIMUTHAL_STEP_SINGLE_PASS:
                step_runs = self._azimuthal_step_runs
                if self.is_lazy:
                    step_runs = dask.delayed(step_runs, pure=True)
                kwargs = dict(
                    step_runs=step_runs(
                        coordinates,
                        radial_sampling,
                        width,
                        len(centers),
                        device=self.device,
                    )
                )
            else:
                step_bounds = self._azimuthal_step_bounds
                if self.is_lazy:
                    step_bounds = dask.delayed(step_bounds, pure=True)
                kwargs = dict(
                    step_bounds=step_bounds(
                        coordinates, radial_sampling, width, device=self.device
                    )
                )
        else:
            kwargs = dict(coordinates=coordinates, coordinate_dtype=get_dtype())

        result_dtype = _averaged_dtype(self.array.dtype)

        if self.is_lazy:
            base_axes = tuple(
                range(
                    len(self.ensemble_shape),
                    len(self.ensemble_shape) + len(self.base_shape),
                )
            )
            array = self.array.map_blocks(
                self._azimuthal_average,
                centers=centers,
                weighting_function=weighting_function,
                width=width,
                result_dtype=result_dtype,
                **kwargs,
                drop_axis=base_axes,
                new_axis=base_axes[0],
                chunks=self.array.chunks[:-2] + (len(centers),),
                meta=xp.array((), dtype=result_dtype),
            )
        else:
            array = self._azimuthal_average(
                self.array,
                centers=centers,
                weighting_function=weighting_function,
                width=width,
                result_dtype=result_dtype,
                **kwargs,
            )

        wavelength = energy2wavelength(self._get_energy())

        return ReciprocalSpaceLineProfiles(
            array,
            sampling=radial_sampling * unit / (wavelength * 1e3),
            ensemble_axes_metadata=self.ensemble_axes_metadata,
            metadata=self.metadata,
        )

    # def fourier_shell_correlation(
    #     self,
    #     other: DiffractionPatterns,
    #     radial_sampling: float = 1.0,
    #     width: float = 1.0,
    #     weighting_function: str = "step",
    # ):
    #     fsc = (self**0.5 * other**0.5).azimuthal_average(
    #         radial_sampling=radial_sampling,
    #         width=width,
    #         weighting_function=weighting_function,
    #     ) / (
    #         self.azimuthal_average(
    #             radial_sampling=radial_sampling,
    #             width=width,
    #             weighting_function=weighting_function,
    #         )
    #         * other.azimuthal_average(
    #             radial_sampling=radial_sampling,
    #             width=width,
    #             weighting_function=weighting_function,
    #         )
    #     )
    #     return fsc

    @_per_energy
    def block_direct(
        self, radius: Optional[float] = None, margin: Optional[bool] = None
    ) -> DiffractionPatterns:
        """
        Block the direct beam by setting the pixels of the zeroth-order Bragg reflection
        (non-scattered beam) to zero.

        Parameters
        ----------
        radius : float, optional
            The radius of the zeroth-order reflection to block [mrad]. If not given this
            will be inferred from the metadata, if available. Without a
            `semiangle_cutoff` in the metadata only the zero-angle pixel is blocked,
            unless `margin=True`.
            Must be non-negative. A zero `semiangle_cutoff` in the metadata (a parallel
            beam) raises a `ValueError`; pass `radius=0, margin=False` to block only the
            zero-angle pixel.
        margin : bool, optional
            If True adds a margin to the blocking radius to fully block soft apertures.
            Margin is true by default for diffraction patterns with `semiangle_cutoff`
            in metadata.

        Returns
        -------
        diffraction_patterns : DiffractionPatterns
            The diffraction pattern(s) with the direct beam removed.
        """

        from abtem.transfer import _raise_if_parallel_beam

        if radius is None:
            if "semiangle_cutoff" in self.metadata.keys():
                radius = self.metadata["semiangle_cutoff"]
                _raise_if_parallel_beam(
                    radius,
                    "The direct-beam radius",
                    "Pass `radius` explicitly; `radius=0, margin=False` blocks only "
                    "the zero-angle pixel, which is the whole direct beam of a "
                    "parallel beam.",
                )
            else:
                radius = 0.5 * min(self.angular_sampling)

        if not radius >= 0.0:
            # a negative radius would block nothing
            raise ValueError(
                f"The direct-beam radius must be non-negative, got {radius!r}."
            )

        if "semiangle_cutoff" in self.metadata.keys() and margin is None:
            margin = True

        if margin:
            radius = radius + max(self.angular_sampling)

        return self.bandlimit(radius, outer=np.inf)

    def _apply_block_direct(self, block_direct) -> DiffractionPatterns:
        """Apply the ``block_direct`` argument of ``Waves.diffraction_patterns``,
        ``elastic_diffuse_diffraction_patterns`` and
        ``phonon_loss_diffraction_patterns``.

        A number is the ``radius`` of ``block_direct()`` [mrad], with its margin;
        False, 0 and None block nothing. True (a bool or ``numpy.bool_``) blocks
        the direct beam:

        - With a finite scalar ``semiangle_cutoff`` in the metadata larger than
          half the smaller angular sampling: the bright-field disk and its margin,
          as ``block_direct()`` blocks them. The margin covers the soft edge of the
          aperture, which reaches the nearest pixels from that cutoff on; a hard
          aperture records the same cutoff, so between half and the full sampling
          the margin also blocks its dark nearest pixels. A NaN or negative cutoff
          raises the ``ValueError`` of ``block_direct()``.
        - Otherwise (no cutoff, as for a plane wave or a probe ensemble over
          cutoffs; a cutoff of at most half the smaller angular sampling; an
          infinite one; or an array of cutoffs): the zero-frequency pixel alone,
          so the bright-field disks of an ensemble stay; pass a radius for those.
          This is what ``block_direct()`` blocks without a cutoff: the pixel is
          found by its angular coordinate, within half the smaller angular
          sampling, which reaches no other pixel whatever roundoff the coordinate
          carries.
        """
        if not block_direct:
            return self

        # bool is a subclass of int, so True is checked before it can be taken
        # as a radius of 1 mrad.
        if not isinstance(block_direct, (bool, np.bool_)):
            return self.block_direct(radius=block_direct)

        half_sampling = 0.5 * min(self.angular_sampling)
        cutoff = self.metadata.get("semiangle_cutoff")
        if (
            cutoff is not None
            and np.ndim(cutoff) == 0
            and not (0.0 <= cutoff <= half_sampling or cutoff == np.inf)
        ):
            return self.block_direct()

        return self.block_direct(radius=half_sampling, margin=False)


def _complex_from_real_and_imag(real, imag):
    xp = get_array_module(real)
    array = xp.zeros_like(real, dtype=get_dtype(complex=True))
    array.real = real
    array.imag = imag
    return array


def _polar_bins_to_grid(array, regions, real_dtype):
    """Place polar-bin values (..., nbins_radial, nbins_azimuthal) on a regular grid.

    ``regions`` labels each grid pixel with its flat bin index (radial major, as
    from ``_polar_detector_bins``), or a negative value outside every bin, which
    becomes NaN. The result has the real dtype ``real_dtype``. Gathers with the
    array's own module, so it works for NumPy and CuPy, and per block of a dask array.
    """
    xp = get_array_module(array)
    flat = array.reshape(array.shape[:-2] + (-1,))
    labels = xp.asarray(regions)
    gathered = flat[..., xp.maximum(labels, 0)].astype(real_dtype)
    return xp.where(labels < 0, real_dtype.type(np.nan), gathered)


class PolarMeasurements(BaseMeasurements):
    """
    Class describing polar measurements with a specified number of radial and azimuthal
    bins.

    Each bin is a segment of an annulus and the bins are spaced equally in the radial
    and azimuthal directions. The bins may be rotated around the origin, and their
    center may be shifted from the origin.

    Parameters
    ----------
    array : numpy.ndarray
        Array containing the measurement.
    radial_sampling : float
        Sampling of the radial bins [mrad].
    azimuthal_sampling : int
        Sampling of the azimuthal bins [rad].
    radial_offset : float, optional
        Offset of the bins from the origin [mrad] (default is 0.0).
    azimuthal_offset : float, optional
        Rotation of the bins around the origin [rad] (default is 0.0).
    ensemble_axes_metadata : list of AxisMetadata, optional
        List of metadata associated with the ensemble axes. The length and item order
        must match the ensemble axes.
    metadata : dict, optional
        A dictionary defining measurement metadata.

    Returns
    -------
    polar_measurements : PolarMeasurements
        The polar measurements.
    """

    _base_dims = 2

    def __init__(
        self,
        array: np.ndarray | da.core.Array,
        radial_sampling: float,
        azimuthal_sampling: float,
        radial_offset: float = 0.0,
        azimuthal_offset: float = 0.0,
        ensemble_axes_metadata: Optional[list[AxisMetadata]] = None,
        metadata: Optional[dict] = None,
    ):
        self._radial_sampling = radial_sampling
        self._azimuthal_sampling = azimuthal_sampling
        self._radial_offset = radial_offset
        self._azimuthal_offset = azimuthal_offset

        super().__init__(
            array=array,
            ensemble_axes_metadata=ensemble_axes_metadata,
            metadata=metadata,
        )

    @classmethod
    def from_array_and_metadata(
        cls,
        array: np.ndarray,
        axes_metadata: list[AxisMetadata],
        metadata: Optional[dict] = None,
    ) -> "PolarMeasurements":
        """
        Creates polar measurements(s) from a given array and metadata.

        Parameters
        ----------
        array : array
            Complex array defining one or more polar measurements. The second-to-last
            and last dimensions are the measurement `y`- and `x`-axis.
        axes_metadata : list of AxesMetadata
            Axis metadata for each axis. The axis metadata must be compatible with the
            shape of the array. The last two axes must be RealSpaceAxis.
        metadata : dict
            A dictionary defining the measurement metadata.

        Returns
        -------
        polar_measurements : PolarMeasurements
            Polar measurement(s) from the array and metadata.
        """
        radial_axis, azimuthal_axis = axes_metadata[-2:]

        if isinstance(radial_axis, LinearAxis) and isinstance(
            azimuthal_axis, LinearAxis
        ):
            radial_sampling = radial_axis.sampling
            radial_offset = radial_axis.offset
            azimuthal_sampling = azimuthal_axis.sampling
            azimuthal_offset = azimuthal_axis.offset
        else:
            raise RuntimeError()

        return cls(
            array,
            radial_sampling=radial_sampling,
            radial_offset=radial_offset,
            azimuthal_sampling=azimuthal_sampling,
            azimuthal_offset=azimuthal_offset,
            ensemble_axes_metadata=axes_metadata[:-2],
            metadata=metadata,
        )

    @property
    def _area_per_pixel(self):
        return _scan_area_per_pixel(self)

    @property
    def sampling(self):
        raise RuntimeError("Sampling not defined for polar measurement.")

    @property
    def offset(self):
        raise RuntimeError("Offset not defined for polar measurement.")

    @property
    def extent(self):
        raise RuntimeError("Extent not defined for polar measurement.")

    def _get_1d_equivalent(self):
        raise RuntimeError("Not defined for polar measurement.")

    @property
    def base_axes_metadata(self) -> list[AxisMetadata]:
        return [
            LinearAxis(
                label="Radial scattering angle",
                offset=self.radial_offset,
                sampling=self.radial_sampling,
                _concatenate=False,
                units="mrad",
            ),
            LinearAxis(
                label="Azimuthal scattering angle",
                offset=self.azimuthal_offset,
                sampling=self.azimuthal_sampling,
                _concatenate=False,
                units="rad",
            ),
        ]

    @property
    def radial_offset(self) -> float:
        """Offset of the bins from the origin [mrad]."""
        return self._radial_offset

    @property
    def outer_angle(self) -> float:
        """The outer angle of the outermost radial bin [mrad]."""
        return self._radial_offset + self.radial_sampling * self.shape[-2]

    @property
    def radial_sampling(self) -> float:
        """Sampling of the radial bins [mrad]."""
        return self._radial_sampling

    @property
    def azimuthal_sampling(self) -> float:
        """Sampling of the azimuthal bins [rad]."""
        return self._azimuthal_sampling

    @property
    def azimuthal_offset(self) -> float:
        """Rotation of the bins around the origin [rad]."""
        return self._azimuthal_offset

    def integrate_radial(
        self, inner: float, outer: float
    ) -> Images | RealSpaceLineProfiles:
        """
        Create images by integrating the polar measurements over an annulus defined by
        an inner and outer integration angle.

        Parameters
        ----------
        inner : float
            Inner integration limit [mrad].
        outer : float
            Outer integration limit [mrad].

        Returns
        -------
        integrated_images : Images
            The integrated images.
        real_space_line_profiles : RealSpaceLineProfiles
            Integrated line profiles (returned if there is only one scan axis).
        """
        return self.integrate(radial_limits=(inner, outer))

    def integrate(
        self,
        radial_limits: Optional[tuple[float, float]] = None,
        azimuthal_limits: Optional[tuple[float, float]] = None,
        detector_regions: Optional[int | Sequence[int]] = None,
    ) -> Images | RealSpaceLineProfiles:
        """
        Integrate polar regions to produce an image or line profiles.

        Radial bin ``i`` spans ``[radial_offset + i * radial_sampling,
        radial_offset + (i + 1) * radial_sampling)`` and azimuthal bin ``j`` spans
        ``[azimuthal_offset + j * azimuthal_sampling,
        azimuthal_offset + (j + 1) * azimuthal_sampling)``, as binned by
        :meth:`DiffractionPatterns.polar_binning`. A bin is included if its *center*
        lies in the half-open interval ``[lower, upper)`` of the limits. Limits on
        bin edges therefore select exactly the bins between them, and a limit
        inside a bin includes that bin if it covers at least half of it. Azimuthal
        limits are periodic in 2 pi, so e.g. ``(-pi / 4, pi / 4)`` wraps around
        0; limits spanning 2 pi or more include every azimuthal bin.

        Parameters
        ----------
        radial_limits : tuple of float
            Inner and outer radial angles of the integration limits [mrad].
        azimuthal_limits : tuple of float
            Lower and upper azimuthal angles of the integration limits [rad].
        detector_regions : int or sequence of int
            The explicit detector regions to integrate over.

        Returns
        -------
        integrated_images : Images or RealSpaceLineProfiles
        """

        if detector_regions is not None:
            if (radial_limits is not None) or (azimuthal_limits is not None):
                raise ValueError()

            if np.isscalar(detector_regions):
                detector_regions = [detector_regions]

            array = self.array.reshape(self.shape[:-2] + (-1,))[
                ..., list(detector_regions)
            ].sum(axis=-1)
        else:
            if radial_limits is None:
                radial_slice = slice(None)
            else:
                # Bin i is included iff its center, radial_offset + (i + 0.5) *
                # radial_sampling, lies in [inner, outer).
                inner_index, outer_index = (
                    int(np.ceil((r - self.radial_offset) / self.radial_sampling - 0.5))
                    for r in radial_limits
                )
                radial_slice = slice(max(inner_index, 0), max(outer_index, 0))

                if outer_index > self.shape[-2]:
                    raise RuntimeError("Integration limit exceeded.")

            if azimuthal_limits is None:
                azimuthal_indices = slice(None)
            else:
                # Bin j is included iff its center, azimuthal_offset + (j + 0.5) *
                # azimuthal_sampling, lies in [lower, upper) modulo 2 pi.
                lower, upper = azimuthal_limits
                centers = (
                    self.azimuthal_offset
                    + (np.arange(self.shape[-1]) + 0.5) * self.azimuthal_sampling
                )
                if upper - lower >= 2 * np.pi:
                    included = np.ones(len(centers), dtype=bool)
                else:
                    included = (centers - lower) % (2 * np.pi) < upper - lower
                azimuthal_indices = [int(j) for j in np.flatnonzero(included)]

            array = self.array[..., radial_slice, :][..., azimuthal_indices].sum(
                axis=(-2, -1)
            )

        return _reduced_scanned_images_or_line_profiles(array, self)

    def gaussian_source_size(
        self, sigma: float | tuple[float, float]
    ) -> PolarMeasurements:
        """
        Simulate the effect of a finite source size on diffraction pattern(s) using a
        Gaussian filter.

        The filter is not applied to diffraction pattern individually, but the intensity
        of diffraction patterns are mixed across scan axes. Applying this filter
        requires two linear scan axes.

        Applying this filter before integrating the diffraction patterns will produce
        the same image as integrating the diffraction patterns first then applying a
        Gaussian filter.

        Parameters
        ----------
        sigma : float or two float
            Standard deviation of Gaussian kernel in the `x` and `y`-direction. If given
            as a single number, the standard deviation is equal for both axes.

        Returns
        -------
        filtered_diffraction_patterns : DiffractionPatterns
            The filtered diffraction pattern(s).
        """

        return _gaussian_source_size(self, sigma)

    def lorentzian_source_size(
        self,
        half_width: float | tuple[float, float],
        truncate: float = 10.0,
    ) -> PolarMeasurements:
        """
        Simulate the effect of a finite source size on polar measurement(s) using a
        Lorentzian (Cauchy) filter.

        The filter mixes intensities across scan axes (not within each measurement)
        and requires two linear scan axes.

        Parameters
        ----------
        half_width : float or two float
            Half-width at half-maximum (HWHM) of the Lorentzian kernel in the ``x``
            and ``y``-direction [Å]. If given as a single number it is equal for
            both axes.
        truncate : float, optional
            Truncate the kernel at this many half-widths (default is 10.0).

        Returns
        -------
        filtered_measurements : PolarMeasurements
            The filtered measurement(s).

        Notes
        -----
        The Lorentzian kernel is parameterized by its HWHM γ (``half_width``),
        with FWHM_L = 2γ. This differs from :meth:`gaussian_source_size`,
        which uses the standard deviation σ (FWHM_G ≈ 2.3548·σ).
        """
        return _lorentzian_source_size(self, half_width, truncate)

    def voigtian_source_size(
        self,
        gaussian_sigma: float | tuple[float, float],
        lorentzian_gamma: float | tuple[float, float],
        truncate: float = 10.0,
    ) -> PolarMeasurements:
        """
        Simulate the effect of a finite source size on polar measurement(s) using a
        Voigt filter (convolution of Gaussian and Lorentzian).

        The filter mixes intensities across scan axes (not within each measurement)
        and requires two linear scan axes.

        Parameters
        ----------
        gaussian_sigma : float or two float
            Standard deviation (σ) of the Gaussian component [Å]. If given as a
            single number it is equal for both axes.
        lorentzian_gamma : float or two float
            Half-width at half-maximum (HWHM, γ) of the Lorentzian component [Å].
            If given as a single number it is equal for both axes.
        truncate : float, optional
            Truncate the Lorentzian component at this many half-widths
            (default 10.0). The Gaussian component uses the SciPy default (4·σ).

        Returns
        -------
        filtered_measurements : PolarMeasurements
            The filtered measurement(s).

        Notes
        -----
        The Voigt profile combines two width parameters:

        * ``gaussian_sigma`` (σ): standard deviation of the Gaussian component,
          FWHM_G = 2√(2 ln 2)·σ ≈ 2.3548·σ.
        * ``lorentzian_gamma`` (γ): HWHM of the Lorentzian component,
          FWHM_L = 2γ.

        For the same FWHM, γ = FWHM / 2 but σ = FWHM / (2√(2 ln 2)) ≈ FWHM / 2.3548.
        """
        return _voigtian_source_size(self, gaussian_sigma, lorentzian_gamma, truncate)

    def pseudo_voigtian_source_size(
        self,
        gaussian_sigma: float | tuple[float, float],
        lorentzian_gamma: float | tuple[float, float],
        eta: float,
        truncate: float = 10.0,
    ) -> PolarMeasurements:
        """
        Simulate the effect of a finite source size on polar measurement(s) using a
        pseudo-Voigtian filter (weighted sum of Gaussian and Lorentzian).

        The filter mixes intensities across scan axes (not within each measurement)
        and requires two linear scan axes.

        Parameters
        ----------
        gaussian_sigma : float or two float
            Standard deviation (σ) of the Gaussian component [Å]. If given as a
            single number it is equal for both axes.
        lorentzian_gamma : float or two float
            Half-width at half-maximum (HWHM, γ) of the Lorentzian component [Å].
            If given as a single number it is equal for both axes.
        eta : float
            Lorentzian mixing fraction η ∈ [0, 1]. η = 0 gives a pure Gaussian;
            η = 1 gives a pure Lorentzian.
        truncate : float, optional
            Truncate the kernel at this many effective half-widths (default 10.0).

        Returns
        -------
        filtered_measurements : PolarMeasurements
            The filtered measurement(s).

        Notes
        -----
        The pseudo-Voigt profile is PV = (1-η)·G + η·L, where G and L are
        Gaussian and Lorentzian profiles with widths σ and γ respectively. Width
        parameterization: FWHM_G = 2√(2 ln 2)·σ ≈ 2.3548·σ; FWHM_L = 2γ.
        """
        return _pseudo_voigtian_source_size(
            self, gaussian_sigma, lorentzian_gamma, eta, truncate
        )

    def poisson_noise(
        self,
        dose_per_area: Optional[float] = None,
        total_dose: Optional[float] = None,
        samples: int = 1,
        seed: Optional[int] = None,
    ):
        """
        Add Poisson noise (i.e. shot noise) to a measurement corresponding to the provided 'total_dose' (per measurement
        if applied to an ensemble) or 'dose_per_area' (not applicable for single measurements).

        Parameters
        ----------
        dose_per_area : float, optional
            The irradiation dose per unit of scan area [electrons per Å:sup:`2`]. This is only valid if the diffraction
            patterns has two scan axes.
        total_dose : float, optional
            The irradiation dose per diffraction pattern.
        samples : int, optional
            The number of samples to draw from a Poisson distribution. If this is greater than 1, an additional
            ensemble axis will be added to the measurement.
        seed : int, optional
            Seed the random number generator.

        Returns
        -------
        noisy_measurement : BaseMeasurements
            The noisy measurement.
        """

        if len(_scan_shape(self)) < 2 and dose_per_area is not None:
            raise ValueError(
                "Polar measurement has less than two scan axes, provide 'total_dose' not 'dose_per_area'."
            )

        return super().poisson_noise(
            dose_per_area=dose_per_area,
            total_dose=total_dose,
            samples=samples,
            seed=seed,
        )

    def to_diffraction_patterns(
        self, gpts: int | tuple[int, int], margin: float | tuple[float, float] = 0.1
    ):
        """
        Convert the polar measurements to diffraction patterns by discretizing the polar
        bins on a regular grid.

        Parameters
        ----------
        gpts : int or two int
            Number of grid points describing the diffraction patterns.
        margin : float or two float, optional
            The margin as a fraction of the outer angle of the polar measurements to add
            to the maximum angle of the diffraction patterns.

        Returns
        -------
        diffraction_patterns : DiffractionPatterns
            The diffraction patterns discretized from the polar measurements, in the
            real precision of the polar bins (the configured precision for integer
            counts). Pixels outside every bin are NaN.
        """

        if np.isscalar(gpts):
            gpts = (gpts,) * 2

        if np.isscalar(margin):
            margin = (margin,) * 2

        angular_sampling = (
            (1 + margin[0]) * self.outer_angle / gpts[0] * 2,
            (1 + margin[1]) * self.outer_angle / gpts[1] * 2,
        )

        nbins_radial, nbins_azimuthal = self.base_shape

        regions = _polar_detector_bins(
            gpts=gpts,
            sampling=angular_sampling,
            inner=self.radial_offset,
            outer=self.outer_angle,
            nbins_radial=nbins_radial,
            nbins_azimuthal=nbins_azimuthal,
            fftshift=True,
            rotation=self.azimuthal_offset,
            offset=(0.0, 0.0),
            return_indices=False,
        )

        # The real precision of the bins; counts get the configured precision, which
        # holds the NaN outside the bins.
        if np.issubdtype(self.array.dtype, np.integer):
            dtype = np.dtype(get_dtype(complex=False))
        else:
            dtype = np.finfo(self.array.dtype).dtype

        if self.is_lazy:
            # per block, over whole polar bins, so the graph runs once and the
            # result stays lazy
            array = self.no_base_chunks().array
            xp = get_array_module(array)
            new_array = array.map_blocks(
                _polar_bins_to_grid,
                regions=regions,
                real_dtype=dtype,
                chunks=array.chunks[:-2] + ((regions.shape[0],), (regions.shape[1],)),
                meta=xp.array((), dtype=dtype),
            )
        else:
            new_array = _polar_bins_to_grid(self.array, regions, dtype)

        wavelength = energy2wavelength(self._get_energy())
        sampling = (
            angular_sampling[0] / (wavelength * 1e3),
            angular_sampling[1] / (wavelength * 1e3),
        )

        return DiffractionPatterns(
            new_array,
            sampling=sampling,
            fftshift=True,  # the regions are built centred (fftshift=True above)
            ensemble_axes_metadata=self.ensemble_axes_metadata,
            metadata=self.metadata,
        )

    def differentials(
        self,
        direction_1: tuple[int | tuple[int, ...], int | tuple[int, ...]],
        direction_2: tuple[int | tuple[int, ...], int | tuple[int, ...]],
        return_complex: bool = True,
    ) -> Images:
        """
        Calculate the differential signal by subtracting the intensity of specified
        detector regions.

        Parameters
        ----------
        direction_1 : tuple of int or tuple of tuple of int
            The detector regions used for calculating the differential signal for the
            first direction. The first item is the detector region(s) contributing to
            the positive term and the second item is the detector region(s) contributing
            to the negative terms.
        direction_2 : tuple of int or tuple of tuple of int
            The detector regions used for calculating the differential signal for the
            second direction. The first item is the detector region(s) contributing to
            the positive term and the second item is the detector region(s) contributing
            to the negative terms.
        return_complex : bool, optional
            If True, return a complex image where the real and imaginary part represents
            `direction_1` and `direction_2`. If False, return images with an ensemble
            dimension for the directions.

        Returns
        -------
        differential_image : Images
            The (complex) differential image(s).
        """
        differential_1 = self.integrate(
            detector_regions=direction_1[1]
        ) - self.integrate(detector_regions=direction_1[0])

        differential_2 = self.integrate(
            detector_regions=direction_2[1]
        ) - self.integrate(detector_regions=direction_2[0])

        if not return_complex:
            stacked = stack(
                (differential_1, differential_2), ("direction_1", "direction_2")
            )
            return stacked

        if differential_1.is_lazy:
            array = da.map_blocks(
                _complex_from_real_and_imag,
                differential_1.array,
                differential_2.array,
                dtype=get_dtype(complex=True),
                meta=_complex_from_real_and_imag(
                    da.utils.meta_from_array(differential_1.array),
                    da.utils.meta_from_array(differential_2.array),
                ),
            )
        else:
            array = _complex_from_real_and_imag(
                differential_1.array, differential_2.array
            )

        return Images(array, **differential_1._copy_kwargs(exclude=("array",)))

    def to_image_ensemble(self):
        """
        Convert the polar measurements to an ensemble of images, where the radial and
        azimuthal angles becomes ensemble axes.

        Returns
        -------
        image_ensemble : Images
        """

        image_axes = _scan_axes(self)

        # np.moveaxis dispatches to da.moveaxis or cupy.moveaxis; cupy.moveaxis
        # rejects a dask array
        array = self.array
        index = _increasing_scan_index(self)
        if index is not None:
            array = array[index]
        array = np.moveaxis(array, image_axes, (-2, -1))[..., 0, :, :]

        ensemble_axes_metadata = [
            axis.copy()
            for i, axis in enumerate(self.axes_metadata[:-1])
            if i not in image_axes
        ]
        ensemble_axes_metadata[-1]._default_type = "range"

        sampling = _scan_sampling(self)

        return Images(
            array,
            sampling=(sampling[0], sampling[1]),
            ensemble_axes_metadata=ensemble_axes_metadata,
            metadata=self.metadata,
        )

    def show(
        self,
        ax: Optional[Axes] = None,
        gpts: int | tuple[int, int] = (512, 512),
        cbar: bool = False,
        cmap: Optional[str] = None,
        vmin: Optional[float] = None,
        vmax: Optional[float] = None,
        power: float = 1.0,
        logscale: bool = False,
        common_color_scale: bool = False,
        explode: bool | Sequence[bool] = (),
        overlay: bool | Sequence[int] = (),
        figsize: Optional[tuple[int, int]] = None,
        title: bool | str = True,
        units: Optional[str] = None,
        interact: bool = False,
        display: bool = True,
    ) -> Visualization:
        """
        Show the polar measurements as an image or a grid of images. The images are
        shown by discretizing the polar bins on a regular grid.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            If given the plots are added to the axis. This is not available for exploded
            plots.
        gpts : int or tuple of int, optional
            Number of grid points in the image(s).
        cbar : bool, optional
            Add colorbar(s) to the image(s). The size and padding of the colorbars may
            be adjusted using the `set_cbar_size` and `set_cbar_padding` methods.
        cmap : str, optional
            Matplotlib colormap name used to map scalar data to colors. If the
            measurement is complex the colormap must be one of 'hsv' or 'hsluv'.
        vmin : float, optional
            Minimum of the intensity color scale. Default is the minimum of the array
            values.
        vmax : float, optional
            Maximum of the intensity color scale. Default is the maximum of the array
            values.
        power : float
            Show image on a power scale. Cannot be used together with ``logscale``.
        logscale : bool
            If True, show image on a logarithmic intensity scale. Cannot be used
            together with ``power != 1.0``.
        common_color_scale : bool, optional
            If True all images in an image grid are shown on the same colorscale, and a
            single colorbar is created (if it is requested). Default is False.
        explode : bool, optional
            If True, a grid of images is created for all the items of the last two
            ensemble axes. If False, the first ensemble item is shown. May be given as a
            sequence of axis indices to create a grid of images from the specified axes.
            The default is determined by the axis metadata.
        overlay : bool or sequence of int, optional
            If True, all line profiles in the ensemble are shown in a single plot.
            If False, only the first ensemble item is shown. May be given as a sequence
            of axis indices to specify which line profiles in the ensemble to show
            together. The default is determined by the axis metadata.
        figsize : two int, optional
            The figure size given as width and height in inches, passed to
            `matplotlib.pyplot.figure`.
        title : bool or str, optional
            Set the column title of the images. If True is given instead of a string the
            title will be given by the value corresponding to the "name" key of the axes
            metadata dictionary, if this item exists.
        units : str
            The units used for the x and y axes. The given units must be compatible with
            the axes of the images.
        interact : bool
            If True, create an interactive visualization. This requires enabling the
            `ipympl` Matplotlib backend.
        display : bool, optional
            If True (default) the figure is displayed immediately.

        Returns
        -------
        measurement_visualization_2d : MeasurementVisualizationImshow
        """

        diffraction_patterns = self.to_diffraction_patterns(gpts=gpts)

        if not interact:
            diffraction_patterns.compute()

        return diffraction_patterns.show(
            ax=ax,
            cbar=cbar,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            power=power,
            logscale=logscale,
            common_color_scale=common_color_scale,
            explode=explode,
            overlay=overlay,
            figsize=figsize,
            title=title,
            units=units,
            interact=interact,
            display=display,
        )


@jit(nopython=True, nogil=True, fastmath=True)
def calculate_max_reciprocal_space_vector(hkl, reciprocal_lattice_vectors):
    k_max = 0.0
    for i in range(len(hkl)):
        lengths = (
            (
                hkl[i, 0] * reciprocal_lattice_vectors[..., 0, :]
                + hkl[i, 1] * reciprocal_lattice_vectors[..., 1, :]
                + hkl[i, 2] * reciprocal_lattice_vectors[..., 2, :]
            )
            ** 2
        ).sum(-1)

        if hasattr(lengths, "max"):
            lengths = lengths.max()

        k_max = max(k_max, lengths)

    return np.sqrt(k_max)


# @jit(nopython=True, nogil=True)
def _reciprocal_lattice_vector_lengths(max_lengths, hkl, reciprocal_lattice_vectors):
    for i in range(len(hkl)):  # pylint: disable=not-an-iterable
        lengths = np.sqrt(
            (
                (
                    hkl[i, 0] * reciprocal_lattice_vectors[..., 0, :]
                    + hkl[i, 1] * reciprocal_lattice_vectors[..., 1, :]
                    + hkl[i, 2] * reciprocal_lattice_vectors[..., 2, :]
                )
                ** 2
            ).sum(-1)
        )
        max_lengths[i] = lengths.max()

    return max_lengths


def reciprocal_lattice_vector_lengths(hkl, reciprocal_lattice_vectors):
    max_lengths = np.zeros(len(hkl))
    return _reciprocal_lattice_vector_lengths(
        max_lengths, hkl, reciprocal_lattice_vectors
    )


# cache=True keeps the compiled kernel on disk: compiling it took seconds on the
# first call in every process and pytest-xdist worker.
@jit(nopython=True, nogil=True, cache=True)
def _reciprocal_lattice_vector_mask(mask, hkl, reciprocal_lattice_vectors, k_max):
    for i in range(len(hkl)):  # pylint: disable=not-an-iterable
        lengths = (
            (
                hkl[i, 0] * reciprocal_lattice_vectors[..., 0, :]
                + hkl[i, 1] * reciprocal_lattice_vectors[..., 1, :]
                + hkl[i, 2] * reciprocal_lattice_vectors[..., 2, :]
            )
            ** 2
        ).sum(-1)

        new_mask = lengths < k_max**2

        if isinstance(new_mask, bool):
            mask[i] = new_mask
        else:
            mask[i] = new_mask.any()


class IndexedDiffractionPatterns(BaseMeasurements):
    """
    Diffraction patterns indexed by their Miller indices.

    Parameters
    ----------
    array : numpy.ndarray
        1D or greater array of type `float` or `complex`. The last axis represents the
        diffraction spots and should have the same length as the number of miller
        indices, any preceding axis represents an ensemble axis.
    miller_indices : numpy.ndarray
        The miller indices of the diffraction spots as an N x 3 array where N is the
        number of miller indices. The order of the miller indices must correspond to the
        array of intensities. The second axis represents each hkl miller index.
    reciprocal_lattice_vectors : numpy.ndarray
        The reciprocal lattice vectors of the crystal as a 3 x 3 array. The first axis
        represents miller indices and the order of the items must correspond to the
        array of intensities. The second axis represents the reciprocal space positions
        in x, y and z [1/Å].
    ensemble_axes_metadata : list of AxisMetadata, optional
        List of metadata associated with the ensemble axes. The length and item order
        must match the ensemble axes.
    metadata : dict, optional
        A dictionary defining measurement metadata.
    """

    _base_dims = 1

    def __init__(
        self,
        array: da.core.Array | np.ndarray,
        miller_indices: np.ndarray,
        reciprocal_lattice_vectors: np.ndarray,
        ensemble_axes_metadata: Optional[list[AxisMetadata]] = None,
        metadata: Optional[dict] = None,
    ):
        if isinstance(reciprocal_lattice_vectors, Cell):
            reciprocal_lattice_vectors = np.array(reciprocal_lattice_vectors)

        if len(reciprocal_lattice_vectors.shape) <= len(array.shape):
            reciprocal_lattice_vectors = reciprocal_lattice_vectors[
                (None,) * (len(reciprocal_lattice_vectors.shape) - len(array.shape) + 1)
            ]

        if not is_broadcastable(
            array.shape[:-1], reciprocal_lattice_vectors.shape[:-2]
        ):
            raise ValueError()

        if not len(miller_indices) == array.shape[-1]:
            raise ValueError(
                "The number of miller indices must be equal to the number of"
                " diffraction spots."
            )

        super().__init__(
            array=array,
            ensemble_axes_metadata=ensemble_axes_metadata,
            metadata=metadata,
        )

        self._miller_indices = miller_indices
        self._reciprocal_lattice_vectors = reciprocal_lattice_vectors

    def __setstate__(self, state):
        # abTEM 1.0.11 and earlier kept `_intensities`, an alias of the array.
        state.pop("_intensities", None)
        self.__dict__.update(state)

    @classmethod
    def from_array_and_metadata(
        cls, array: np.ndarray, axes_metadata: list[AxisMetadata], metadata: dict
    ) -> BaseMeasurements:
        raise NotImplementedError

    @property
    def _area_per_pixel(self):
        raise RuntimeError("Cannot infer pixel area for indexed diffraction patterns.")

    @property
    def base_axes_metadata(self) -> list[AxisMetadata]:
        return [AxisMetadata(label="hkl")]

    @property
    def intensities(self) -> np.ndarray:
        """
        Intensities of the diffraction spots.
        """
        return self._array

    @property
    def reciprocal_lattice_vectors(self) -> np.ndarray:
        """
        Reciprocal lattice vectors of the diffraction spots.
        """
        return self._reciprocal_lattice_vectors

    @property
    def positions(self) -> np.ndarray:
        """
        Reciprocal space positions of the diffraction spots.
        """
        positions = self.miller_indices @ self.reciprocal_lattice_vectors
        return positions

    @property
    def all_positions(self) -> np.ndarray:
        """
        Reciprocal space positions of the diffraction spots.
        """
        repeats = ()
        for n, m in zip(self.shape[:-1], self.reciprocal_lattice_vectors.shape[:-2]):
            if n == m:
                repeats += (1,)
            elif m == 1:
                repeats += (n,)
            else:
                raise RuntimeError("Incompatible shapes.")

        positions = np.tile(self.positions, repeats + (1, 1))
        return positions

    @property
    def miller_indices(self) -> np.ndarray:
        """
        Miller indices of the diffraction spots.
        """
        return self._miller_indices

    @property
    def angular_positions(self):
        """
        Scattering angles of the diffraction spots.
        """
        wavelength = energy2wavelength(self._get_energy())
        return self.positions * wavelength * 1e3

    @property
    def ensemble_shape(self) -> tuple:
        return self.intensities.shape[:-1]

    @classmethod
    def _pack_kwargs(cls, kwargs):
        kwargs["miller_indices"] = kwargs["miller_indices"].tolist()
        # kwargs["reciprocal_lattice_vectors"] = [
        #    (float(position[0]), float(position[1]), float(position[2]))
        #    for position in kwargs["reciprocal_lattice_vectors"]
        # ]

        kwargs["reciprocal_lattice_vectors"] = kwargs[
            "reciprocal_lattice_vectors"
        ].tolist()

        packed_kwargs = super()._pack_kwargs(kwargs)

        return packed_kwargs

    @classmethod
    def _unpack_kwargs(cls, attrs):
        kwargs = super()._unpack_kwargs(attrs)
        kwargs["miller_indices"] = np.array(kwargs["miller_indices"], dtype=int)
        kwargs["reciprocal_lattice_vectors"] = np.array(
            kwargs["reciprocal_lattice_vectors"], dtype=float
        )
        return kwargs

    def __getitem__(self, items):
        items = _validate_array_items(items, self.shape)
        kwargs = self.get_items(items)

        new_items = ()
        for i, n in zip(items, self.reciprocal_lattice_vectors.shape):
            if n == 1:
                if isinstance(i, int):
                    new_items += (0,)
                else:
                    new_items += (slice(None),)
            else:
                new_items += (i,)

        # items = tuple(
        #    0 if (isinstance(i, int) and (n == 1)) else slice(None)
        #    for i, n in zip(items, self.reciprocal_lattice_vectors.shape)
        # )
        kwargs["reciprocal_lattice_vectors"] = self.reciprocal_lattice_vectors[
            new_items
        ]

        return self.__class__(**kwargs)

    def _reduction(
        self,
        reduction_func,
        axes,
        keepdims: bool = False,
        split_every: int = 2,
        **kwargs,
    ):
        reciprocal_lattice_vectors = getattr(np, reduction_func)(
            self.reciprocal_lattice_vectors, axis=axes, keepdims=keepdims
        )

        kwargs["reciprocal_lattice_vectors"] = reciprocal_lattice_vectors

        return super()._reduction(reduction_func, axes, keepdims, split_every, **kwargs)

    def remove_low_intensity(self, threshold: float = 1e-3):
        """
        Remove diffraction spots with intensity below a threshold for all ensemble
        dimensions.

        Parameters
        ----------
        threshold : float
            Intensity threshold for removing diffraction spots.

        Returns
        -------
        thresholded_spots : IndexedDiffractionPatterns
            The indexed diffraction spots with an intensity above the given threshold.
        """
        if self.is_lazy:
            raise RuntimeError("Cannot threshold lazy IndexedDiffractionPatterns.")

        ensemble_axes = tuple(range(self.ensemble_dims))

        xp = get_array_module(self.intensities)
        mask = xp.max(self.intensities, axis=ensemble_axes) > threshold

        mask = asnumpy(mask)

        miller_indices = self.miller_indices[mask]
        intensities = self.intensities[..., mask]

        return self.__class__(
            intensities,
            miller_indices,
            reciprocal_lattice_vectors=self.reciprocal_lattice_vectors,
            ensemble_axes_metadata=self.ensemble_axes_metadata,
            metadata=self._metadata,
        )

    def sort(self, criterion: str = "distance"):
        """
        Sort the diffraction spots according to a given criterion.

        Parameters
        ----------
        criterion : {'distance', 'intensity'}
            The sort key, descending:

                ``distance`` :
                    Sort according to the distance in reciprocal space from the zero
                    frequency.

                ``intensity`` :
                    Sort according to the intensity of the diffraction spots.

        Returns
        -------
        sorted_spots : IndexedDiffractionPatterns
            The indexed diffraction spots sorted according to the given criterion.
        """
        if self.is_lazy:
            raise RuntimeError("Cannot sort lazy IndexedDiffractionPatterns.")

        if criterion == "distance":
            # |g| over x, y, z; any ensemble prefix of the lattice vectors (e.g.
            # one per orientation) leaves it unchanged, so reduce it away
            distance = np.linalg.norm(self.positions, axis=-1)
            key = -distance.reshape(-1, distance.shape[-1]).max(axis=0)
        elif criterion == "intensity":
            ensemble_axes = tuple(range(len(self.ensemble_shape)))
            key = -asnumpy(self.intensities.max(axis=ensemble_axes))
        else:
            raise ValueError(
                f"criterion must be 'distance' or 'intensity', not {criterion!r}"
            )

        order = np.argsort(key)
        array = self.array[..., order]
        miller_indices = self.miller_indices[order]

        # the lattice vectors are per ensemble member, (..., 3, 3), not per spot
        return self.__class__(
            array,
            miller_indices,
            reciprocal_lattice_vectors=self.reciprocal_lattice_vectors,
            ensemble_axes_metadata=self.ensemble_axes_metadata,
            metadata=self._metadata,
        )

    def crop(self, max_angle: Optional[float] = None, k_max: Optional[float] = None):
        """
        Crop the indexed diffraction patterns such that they only include spots with
        spatial frequencies (scattering angles) up to a given limit.

        Parameters
        ----------
        max_angle : float, optional
            The maximum included scattering angle in the cropped diffraction patterns.
            Not available for diffraction patterns of several energies.
        k_max : float, optional
            The maximum included reciprocal lattice vector in the cropped diffraction
            spots.

        Returns
        -------
        cropped : IndexedDiffractionPatterns
            The cropped indexed diffraction spots.
        """

        if max_angle is not None and k_max is None:
            _refuse_max_angle_for_several_energies(self, "`k_max`")
            wavelength = energy2wavelength(self._get_energy())
            k_max = max_angle / wavelength / 1e3

        elif not k_max or max_angle:
            raise ValueError("Either 'max_angle' or 'k_max' must be given.")

        mask = np.zeros(len(self.miller_indices), dtype=bool)

        _reciprocal_lattice_vector_mask(
            mask,
            self.miller_indices.astype(self.reciprocal_lattice_vectors.dtype),
            self.reciprocal_lattice_vectors,
            k_max,
        )

        miller_indices = self.miller_indices[mask]
        array = self.array[..., mask]

        return self.__class__(
            array,
            miller_indices,
            reciprocal_lattice_vectors=self.reciprocal_lattice_vectors,
            ensemble_axes_metadata=self.ensemble_axes_metadata,
            metadata=self._metadata,
        )

    def normalize_to_spot(self, spot: Optional[tuple[int, int, int]] = None):
        """
        Normalize the intensity of the diffraction spots.

        Parameters
        ----------
        spot : tuple of three int
            The intensities will be normalized with respect to the intensity of this
            spot. Defaults to the most intense spot.

        Returns
        -------
        normalized_indexed_diffraction_patterns : IndexedDiffractionPatterns
        """
        intensities_dict = self.intensities_dict

        if spot is None:
            c = np.max(self.intensities)
        else:
            c = intensities_dict[spot]

        kwargs = self._copy_kwargs(exclude=("array",))
        return self.__class__(array=self.intensities / c, **kwargs)

    def to_data_array(self):
        """
        Convert the indexed diffraction patterns to xarray DataArray.

        Returns
        -------
        data_array_of_indexed_spots : xarray.DataArray
        """
        try:
            import xarray as xr
        except ImportError as error:
            raise RuntimeError("xarray is required to convert to DataArray.") from error

        coords = []
        for axes_metadata, n in zip(self.ensemble_axes_metadata, self.ensemble_shape):
            new_coords = list(axes_metadata.coordinates(n))
            new_coords = xr.DataArray(
                new_coords,
                dims=[axes_metadata.label],
                attrs={"units": axes_metadata.units},
            )
            coords.append(new_coords)

        hkl = list([f"{h} {k} {l}" for h, k, l in self.miller_indices])
        hkl = xr.DataArray(hkl, name="hkl", dims=("hkl",))
        coords.append(hkl)

        dims = [axes_metadata.label for axes_metadata in self.ensemble_axes_metadata]

        dims = dims + ["hkl"]

        data = xr.DataArray(
            self.array,
            dims=dims,
            coords=coords,
            attrs={
                "long_name": "intensity",
                "units": self.metadata.get("units", "arb. unit"),
            },
        )
        k = reciprocal_lattice_vector_lengths(
            self.miller_indices, self.reciprocal_lattice_vectors
        )
        data = data.assign_coords(k=("hkl", k))
        return data

    def _miller_indices_to_string(self):
        return [f"{h} {k} {l}" for h, k, l in self.miller_indices]

    def to_dataframe(self):
        """
        Convert the indexed diffraction patterns to pandas DataFrame.

        Returns
        -------
        data_frame : pd.DataFrame

        """
        try:
            import pandas as pd  # type: ignore
        except ImportError as error:
            raise RuntimeError("pandas is required to convert to DataFrame.") from error

        if self.ensemble_shape:
            if len(self.ensemble_shape) > 1:
                raise RuntimeError(
                    "cannot convert indexed diffraction patterns with more than one"
                    " ensemble axis to dataframe"
                )

            intensities = {
                hkl: self.intensities[..., i]
                for i, hkl in enumerate(self._miller_indices_to_string())
            }

            axes_metadata = self.ensemble_axes_metadata[0]

            if hasattr(axes_metadata, "values"):
                index = axes_metadata.values
            else:
                index = list(range(len(self.intensities)))

            df = pd.DataFrame(intensities, index=index)

            with config.set({"visualize.use_tex": False}):
                df.index.name = self.axes_metadata[0].format_label()
                df.columns.name = self.axes_metadata[1].format_label()

            return df
        else:
            intensities = {
                hkl: intensity
                for hkl, intensity in zip(
                    self._miller_indices_to_string(), self.intensities
                )
            }
            return pd.DataFrame(intensities, index=[0])

    def block_direct(self):
        """
        Remove the zero-order spot.

        Returns
        -------
        blocked : IndexedDiffractionPatterns
            The indexed diffraction spots without the zero-order spot.
        """

        to_delete = np.where(np.all(self.miller_indices == 0, axis=1))[0]

        miller_indices = np.delete(self.miller_indices, to_delete, axis=0)
        intensities = np.delete(self.intensities, to_delete, axis=-1)

        return self.__class__(
            intensities,
            miller_indices,
            reciprocal_lattice_vectors=self.reciprocal_lattice_vectors,
            ensemble_axes_metadata=self.ensemble_axes_metadata,
            metadata=self._metadata,
        )

    def max_reciprocal_space_vector_length(self):
        return calculate_max_reciprocal_space_vector(
            self.miller_indices, self.reciprocal_lattice_vectors
        )

    def show(
        self,
        ax: Optional[Axes] = None,
        cbar: bool = False,
        cmap: Optional[str] = None,
        vmin: Optional[float] = None,
        vmax: Optional[float] = None,
        power: float = 1.0,
        logscale: bool = False,
        common_color_scale: bool = False,
        scale: float = 0.5,
        explode: bool | Sequence[bool] = (),
        overlay: bool | Sequence[bool] = (),
        figsize: Optional[tuple[int, int]] = None,
        title: bool | str = True,
        units: Optional[str] = None,
        interact: bool = False,
        display: bool = True,
        **kwargs,
    ):
        """
        Show the diffraction spots as an EllipseCollection using matplotlib.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            If given the plots are added to the axis. This is not available for exploded
            plots.
        cbar : bool, optional
            Add colorbar(s) to the image(s). The size and padding of the colorbars may
            be adjusted using the `set_cbar_size` and `set_cbar_padding` methods.
        cmap : str, optional
            Matplotlib colormap name used to map scalar data to colors. If the
            measurement is complex the colormap must be one of 'hsv' or 'hsluv'.
        vmin : float, optional
            Minimum of the intensity color scale. Default is the minimum of the array
            values.
        vmax : float, optional
            Maximum of the intensity color scale. Default is the maximum of the array
            values.
        power : float
            Show diffraction spots intensities on a power scale. Cannot be used
            together with ``logscale``.
        logscale : bool
            If True, show diffraction spots on a logarithmic intensity scale.
            Cannot be used together with ``power != 1.0``.
        common_color_scale : bool, optional
            If True all images in an image grid are shown on the same colorscale, and a
            single colorbar is created (if it is requested). Default is False.
        scale : float, optional
            Scale the radii of the circles representing the diffraction spots.
        explode : bool or sequence of bool, optional
            If True, a grid of plots is created for all the items of the last two
            ensemble axes. If False, the first ensemble item is shown. May be given as a
            sequence of axis indices to create a grid of plots from the specified axes.
            The default is determined by the axis metadata.
        overlay : bool or sequence of int, optional
            If True, all line profiles in the ensemble are shown in a single plot.
            If False, only the first ensemble item is shown. May be given as a sequence
            of axis indices to specify which line profiles in the ensemble to show
            together. The default is determined by the axis metadata.
        figsize : two int, optional
            The figure size given as width and height in inches, passed to
            `matplotlib.pyplot.figure`.
        title : bool or str, optional
            Set the column title of the plots. If True is given instead of a string the
            title will be given by the value corresponding to the "name" key of the axes
            metadata dictionary, if this item exists.
        units : str
            The units used for the x and y axes. The given units must be compatible with
            the axes of the plots.
        interact : bool
            If True, create an interactive visualization. This requires enabling the
            `ipympl` Matplotlib backend.
        display : bool, optional
            If True (default) the figure is displayed immediately.

        Returns
        -------
        visualization : Visualization
        """

        k_max = self.max_reciprocal_space_vector_length() * get_conversion_factor(
            units, "1/Å", self.metadata.get("energy", None)
        )

        xlim = (-k_max, k_max)
        ylim = (-k_max, k_max)

        visualization = Visualization(
            measurement=self,
            ax=ax,
            common_scale=common_color_scale,
            figsize=figsize,
            title=title,
            aspect=True,
            share_x=True,
            share_y=True,
            explode=explode,
            overlay=overlay,
            interactive=not interact and display,
            value_limits=(vmin, vmax),
            power=power,
            logscale=logscale,
            cmap=cmap,
            cbar=cbar,
            scale=scale,
            units=units,
            xlim=xlim,
            ylim=ylim,
            **kwargs,
        )

        if interact:
            from abtem.visualize.widgets import ScatterGUI

            visualization.interact(ScatterGUI, display=display)

        return visualization

    @property
    def intensities_dict(self) -> dict[tuple, np.ndarray]:
        """
        A dictionary mapping miller indices to intensities.
        """
        intensities = {
            tuple(hkl): intensity
            for hkl, intensity in zip(
                self.miller_indices,
                np.moveaxis(self.intensities, -1, 0),
            )
        }

        values = np.zeros(self.shape[:-1], dtype=np.float32)
        intensities = defaultdict(lambda: values, intensities)
        return intensities

    @property
    def positions_dict(self) -> dict[tuple, np.ndarray]:
        """
        A dictionary mapping miller indices to reciprocal space positions [1/Å].
        """

        # positions are (..., spots, 3): iterate over the spot axis (zipping
        # with the (..., 3, 3) lattice vectors gave 3 entries, whatever the
        # number of spots)
        positions = {
            tuple(hkl): position
            for hkl, position in zip(
                self.miller_indices,
                np.moveaxis(self.positions, -2, 0),
            )
        }
        return positions

    @classmethod
    def _stack(
        cls,
        diffraction_spots: IndexedDiffractionPatterns,
        axis_metadata: list[AxisMetadata],
        axis: int,
    ):
        intensities = [spots.intensities_dict for spots in diffraction_spots]
        # positions = [spots.positions_dict for spots in diffraction_spots]

        # def merge_dicts_no_overwrite(dict1, dict2):
        #     return {**dict1, **{k: v for k, v in dict2.items() if k not in dict1}}

        # merged = {}
        # for positions1 in positions:
        #     merged = merge_dicts_no_overwrite(merged, positions1)

        # positions = [
        #     merge_dicts_no_overwrite(positions1, merged) for positions1 in positions
        # ]

        miller_indices = list(
            set(itertools.chain(*[intensities1.keys() for intensities1 in intensities]))
        )

        new_intensities = {}
        for hkl in miller_indices:
            new_intensities[hkl] = []

            for intensities1 in intensities:
                new_intensities[hkl].append(intensities1[hkl])

            new_intensities[hkl] = np.stack(new_intensities[hkl], axis=axis)

        miller_indices = np.stack(list(new_intensities.keys()), axis=0)

        intensities = np.stack(list(new_intensities.values()), axis=-1)

        positions = np.stack(
            [spots.reciprocal_lattice_vectors for spots in diffraction_spots], axis=0
        )

        ensemble_axes_metadata = [
            axis_metadata.copy()
            for axis_metadata in diffraction_spots[0].ensemble_axes_metadata
        ]
        ensemble_axes_metadata.insert(axis, axis_metadata)
        metadata = diffraction_spots[0].metadata
        if isinstance(axis_metadata, EnergyAxis) and len(axis_metadata.values) > 1:
            # the axis carries every member's energy (see ArrayObject._stack)
            metadata = {**metadata, "energy": None}

        return IndexedDiffractionPatterns(
            intensities, miller_indices, positions, ensemble_axes_metadata, metadata
        )


def _axis_range_mask(
    values: np.ndarray, value_range: Optional[tuple[float, float]], param_name: str
) -> np.ndarray:
    if value_range is None:
        return np.ones(len(values), dtype=bool)

    lo, hi = value_range
    if lo > hi:
        raise ValueError(f"{param_name}={value_range}: min must not exceed max")

    mask = (values >= lo) & (values <= hi)
    if not mask.any():
        raise ValueError(
            f"{param_name}={value_range} selects no data -- values span "
            f"[{values.min()}, {values.max()}]"
        )
    return mask


class MomentumResolvedSpectrum(BaseMeasurements):
    """
    Momentum-resolved energy-loss spectrum S(q, E).

    Stores a 2D intensity array whose last two dimensions correspond to
    scattering-vector bins (q) and energy bins (E). Additional leading
    dimensions are ensemble axes.

    Use :meth:`crop` to restrict the q/energy-loss range before plotting
    with :meth:`show` -- besides zooming in, this also rescales the
    colour scale (and, for an exploded grid, every panel's shared colour
    scale) to the cropped region instead of the full data.

    Parameters
    ----------
    array : numpy.ndarray or dask array
        Array of shape ``(..., n_q, n_E)``.
    q_values : sequence of float
        Scattering-vector values [mrad] for each q bin.
    e_values : sequence of float
        Energy-loss values [eV] for each energy bin.
    ensemble_axes_metadata : list of AxisMetadata, optional
    metadata : dict, optional
    """

    _base_dims = 2

    def __init__(
        self,
        array: np.ndarray | da.core.Array,
        q_values: Sequence[float] | np.ndarray,
        e_values: Sequence[float] | np.ndarray,
        ensemble_axes_metadata: Optional[list[AxisMetadata]] = None,
        metadata: Optional[dict] = None,
    ):
        self._q_values = tuple(float(v) for v in q_values)
        self._e_values = tuple(float(v) for v in e_values)

        if metadata is None:
            metadata = {}
        metadata.setdefault("label", "intensity")
        metadata.setdefault("units", "arb. unit")

        super().__init__(
            array=array,
            ensemble_axes_metadata=ensemble_axes_metadata,
            metadata=metadata,
        )

    @property
    def q_values(self) -> tuple[float, ...]:
        """Scattering-vector values [mrad]."""
        return self._q_values

    @property
    def e_values(self) -> tuple[float, ...]:
        """Energy-loss values [eV]."""
        return self._e_values

    @property
    def _area_per_pixel(self):
        raise RuntimeError("Cannot infer pixel area for a spectrum.")

    @property
    def base_axes_metadata(self) -> list[AxisMetadata]:
        return [
            NonLinearAxis(
                label="q",
                values=self._q_values,
                units="mrad",
            ),
            NonLinearAxis(
                label="energy loss",
                values=self._e_values,
                units="eV",
            ),
        ]

    @classmethod
    def from_array_and_metadata(
        cls,
        array: np.ndarray | da.core.Array,
        axes_metadata: list[AxisMetadata],
        metadata: Optional[dict] = None,
    ) -> "MomentumResolvedSpectrum":
        q_axis = axes_metadata[-2]
        e_axis = axes_metadata[-1]
        return cls(
            array,
            q_values=q_axis.values,
            e_values=e_axis.values,
            ensemble_axes_metadata=axes_metadata[:-2] or None,
            metadata=metadata,
        )

    def crop(
        self,
        q_range: Optional[tuple[float, float]] = None,
        e_range: Optional[tuple[float, float]] = None,
    ) -> "MomentumResolvedSpectrum":
        """
        Crop the spectrum to a q and/or energy-loss range.

        Parameters
        ----------
        q_range : tuple of float, optional
            Inclusive ``(min, max)`` scattering-vector range [mrad] to keep.
            If None (default), the full q range is kept.
        e_range : tuple of float, optional
            Inclusive ``(min, max)`` energy-loss range [eV] to keep -- note
            this is in eV (the unit ``e_values`` is stored in) regardless of
            the ``e_units`` display option of :meth:`show`. If None
            (default), the full energy range is kept.

        Returns
        -------
        cropped : MomentumResolvedSpectrum
            The cropped spectrum.
        """
        q = np.array(self._q_values)
        e = np.array(self._e_values)

        q_mask = _axis_range_mask(q, q_range, "q_range")
        e_mask = _axis_range_mask(e, e_range, "e_range")

        array = self.array[..., q_mask, :][..., :, e_mask]

        kwargs = self._copy_kwargs(exclude=("array", "q_values", "e_values"))
        kwargs["array"] = array
        kwargs["q_values"] = q[q_mask]
        kwargs["e_values"] = e[e_mask]
        return self.__class__(**kwargs)

    def show(
        self,
        ax: Optional[Axes] = None,
        cbar: bool = True,
        cmap: Optional[str] = "viridis",
        vmin: Optional[float] = None,
        vmax: Optional[float] = None,
        power: float = 1.0,
        logscale: bool = False,
        explode: bool | Sequence[int] = (),
        figsize: Optional[tuple[int, int]] = None,
        title: bool | str = True,
        suptitle: Optional[str] = None,
        e_units: str = "meV",
        rasterized: bool = True,
        **kwargs,
    ) -> tuple:
        """
        Show the spectrum as a 2D heatmap with q on the x-axis and energy
        on the y-axis.

        Unlike other abTEM measurements this method plots directly with
        matplotlib (the q and energy axes are non-linear, so the shared
        :class:`.Visualization` imshow machinery does not apply) and therefore
        returns the raw matplotlib objects rather than a :class:`.Visualization`.

        Parameters
        ----------
        ax : matplotlib Axes, optional
            Only used for the single-panel case (ignored when exploding).
        cbar : bool
            Show colorbar. Default True.
        cmap : str, optional
            Colormap name. Default 'viridis'.
        vmin, vmax : float, optional
            Colour-scale limits.  When exploding, a value left as None is filled
            from the global min/max across all panels so the shared colorbar is
            meaningful.
        power : float
            Display on a power scale. Cannot be used together with ``logscale``.
        logscale : bool
            If True, show the spectrum on a logarithmic intensity scale. Cannot
            be used together with ``power != 1.0``. Non-positive values are
            masked (log scale is undefined there).
        explode : bool or sequence of int
            If True, explode all ensemble axes into a panel grid. If a sequence
            of ints, explode only those ensemble-axis indices (the remaining
            ensemble axes collapse to their first element). If falsy (default),
            a single panel is shown.
        figsize : (width, height), optional
        title : bool or str
            If a string, used as the (base) title. If True, a default title is
            generated. If False, no title is set.
        suptitle : str, optional
            An overall title for the whole figure (``Figure.suptitle``), distinct
            from the per-panel ``title``. Not set by default. Note this is a named
            parameter, not part of ``**kwargs`` -- ``kwargs`` here goes straight to
            ``pcolormesh`` (an Axes/Artist-level call), which has no notion of a
            whole-figure title, so passing ``suptitle`` that way raises an
            ``AttributeError`` from matplotlib rather than doing what you want.
        e_units : str
            Units for the energy axis ('meV' or 'eV'). Default 'meV'.
        rasterized : bool, optional
            Rasterize the mesh (default True). ``pcolormesh`` draws each cell as
            a separate vector polygon, which in vector output formats (PDF, SVG,
            EPS -- not PNG, already raster) can show up as a fine grid of seams
            between cells from anti-aliasing at their edges. Rasterizing embeds
            the mesh as a bitmap instead, avoiding this; there is no benefit to
            keeping a heatmap of this kind as scalable vector graphics. Passing
            ``rasterized=False`` restores true vector output for every cell if
            you specifically need it.
        kwargs
            Forwarded to :meth:`matplotlib.axes.Axes.pcolormesh`.

        Returns
        -------
        fig, ax : matplotlib Figure and Axes (single panel) or ndarray of Axes
            (exploded grid).
        """
        import itertools
        import warnings

        import matplotlib.pyplot as plt

        from abtem.visualize.artists import _get_norm

        array = self.array
        if hasattr(array, "compute"):
            array = array.compute()

        q = np.array(self._q_values)
        e = np.array(self._e_values)
        if e_units == "meV":
            e = e * 1000.0
            e_label = "Energy loss [meV]"
        else:
            e_label = "Energy loss [eV]"

        n_q, n_e = len(q), len(e)
        ensemble_shape = array.shape[: -self._base_dims]
        n_ensemble = len(ensemble_shape)

        # Resolve which ensemble axes to explode into a panel grid.
        if explode is True:
            explode_axes: tuple[int, ...] = tuple(range(n_ensemble))
        elif not explode:
            explode_axes = ()
        else:
            explode_axes = tuple(int(a) % n_ensemble for a in explode)

        cbar_label = (
            f"{self.metadata.get('label', '')} [{self.metadata.get('units', '')}]"
        )

        if logscale:
            # LogNorm masks values <= 0 (log is undefined there) rather than
            # raising -- phonon-loss TDS intensity (incoherent - coherent) is
            # routinely exactly zero, or, from floating-point noise, a tiny
            # negative value. Masked entries render with the colormap's "bad"
            # colour, which defaults to fully transparent -- i.e. the figure's
            # white background shows through, easy to mistake for missing
            # data. These pixels are real, valid, just-below-the-log-floor
            # intensity, not missing data, so colour them as the darkest end
            # of the scale instead of leaving a blank gap. with_extremes()
            # returns a new Colormap rather than mutating in place (set_bad()
            # does the latter and is being deprecated), so this can never
            # affect the shared, globally registered colormap. Resolved here
            # rather than in pcolormesh itself so it applies uniformly to
            # every panel below.
            resolved_cmap = plt.get_cmap(cmap)
            cmap = resolved_cmap.with_extremes(bad=resolved_cmap(0.0))

        def panel_data(grid_index: tuple[int, ...]) -> np.ndarray:
            # Exploded axes take their grid value; other ensemble axes collapse
            # to their first element. grid_index is positional in explode_axes
            # order (matching how indices was built below), not ascending axis
            # order, so map by axis identity rather than consuming positionally.
            axis_to_value = dict(zip(explode_axes, grid_index))
            full = tuple(
                axis_to_value.get(d, 0) for d in range(n_ensemble)
            )
            data = array[full] if full else array
            # array may be GPU-resident (cupy); np.asarray() cannot convert a
            # cupy array implicitly (cupy deliberately blocks it). Duck-type
            # on .get() rather than using asnumpy(), which is a no-op when
            # the cupy package itself isn't installed and so would not
            # convert a genuinely GPU-resident array in that environment.
            data = data.get() if hasattr(data, "get") else np.asarray(data)
            if data.shape != (n_q, n_e):
                raise ValueError(
                    f"Shape mismatch in MomentumResolvedSpectrum.show(): "
                    f"data.shape={data.shape} but expected ({n_q}, {n_e}) from "
                    f"q_values (len {n_q}) and e_values (len {n_e}). "
                    f"Full array shape: {array.shape}"
                )
            return data

        if explode_axes:
            grid_sizes = [ensemble_shape[a] for a in explode_axes]
            indices = list(itertools.product(*[range(s) for s in grid_sizes]))
            n = len(indices)
            ncols = min(n, 4)
            nrows = (n + ncols - 1) // ncols
            if figsize is None:
                figsize = (4 * ncols, 3.5 * nrows)
            # Axes are linked explicitly below rather than via plt.subplots'
            # own sharex=True/sharey=True: that path reads back the object
            # array slot it just allocated (matplotlib/gridspec.py's
            # `axarr[0, 0]`) before every axes is created, and on some numpy
            # builds that slot is not reliably None on first read.
            fig, axes_arr = plt.subplots(
                nrows,
                ncols,
                figsize=figsize,
                squeeze=False,
            )
            axes_flat = axes_arr.flatten()
            for ax in axes_flat[1:]:
                ax.sharex(axes_flat[0])
                ax.sharey(axes_flat[0])

            # Shared colour scale across panels so the single colorbar applies to
            # every panel (otherwise the norm autoscales to the first panel only).
            panels = [panel_data(idx).T for idx in indices]
            _vmin = min(float(p.min()) for p in panels) if vmin is None else vmin
            _vmax = max(float(p.max()) for p in panels) if vmax is None else vmax
            norm = _get_norm(vmin=_vmin, vmax=_vmax, power=power, logscale=logscale)

            im = None
            for k, (idx, data_t) in enumerate(zip(indices, panels)):
                a = axes_flat[k]
                im = a.pcolormesh(
                    q, e, data_t, shading="nearest", cmap=cmap, norm=norm,
                    rasterized=rasterized, **kwargs
                )
                a.set_xlabel("q [mrad]")
                a.set_ylabel(e_label)
                parts = [
                    self.ensemble_axes_metadata[a_idx][idx[j]].format_title(
                        include_label=(idx[j] == 0)
                    )
                    for j, a_idx in enumerate(explode_axes)
                ]
                panel_title = ", ".join(parts)
                if isinstance(title, str):
                    panel_title = f"{title} — {panel_title}" if panel_title else title
                if title:
                    a.set_title(panel_title)
            for k in range(len(indices), len(axes_flat)):
                axes_flat[k].set_visible(False)

            # Hide the x/y tick labels and axis labels of interior panels
            # (kept only on the bottom row / left column), since sharex/sharey
            # above already makes them redundant on every other panel.
            for a in axes_flat[: len(indices)]:
                a.label_outer()

            if suptitle:
                # Set before tight_layout() so it reserves room for it,
                # rather than the title overlapping the top row of panels.
                fig.suptitle(suptitle)

            # tight_layout() must run before fig.colorbar(): colorbar()
            # shrinks the given panel axes via their gridspec to make room for
            # the new colorbar axes, and a tight_layout() call afterwards
            # would re-layout every axes from scratch -- including the
            # colorbar axes, which it has no special handling for -- and can
            # end up overlapping it with the last panel instead of leaving it
            # in its own strip.
            fig.tight_layout()
            if cbar and im is not None:
                fig.colorbar(
                    im,
                    ax=axes_flat[: len(indices)].tolist(),
                    label=cbar_label,
                    pad=0.015,
                )
            return fig, axes_arr

        # Single panel — collapse any ensemble axes to their first element.
        if n_ensemble > 0:
            warnings.warn(
                "MomentumResolvedSpectrum.show(): array has ensemble axes "
                f"{ensemble_shape}; showing member {(0,) * n_ensemble} only. Pass "
                "explode=True (or a sequence of ensemble-axis indices) to see all.",
                stacklevel=2,
            )
        data = panel_data(())

        if ax is None:
            if figsize is None:
                figsize = (6, 4)
            fig, ax = plt.subplots(figsize=figsize)
        else:
            fig = ax.get_figure()

        norm = _get_norm(vmin=vmin, vmax=vmax, power=power, logscale=logscale)
        im = ax.pcolormesh(
            q, e, data.T, shading="nearest", cmap=cmap, norm=norm,
            rasterized=rasterized, **kwargs
        )
        ax.set_xlabel("q [mrad]")
        ax.set_ylabel(e_label)
        if isinstance(title, str):
            ax.set_title(title)
        elif title is True:
            ax.set_title("S(q, E)")
        if cbar:
            fig.colorbar(im, ax=ax, label=cbar_label)
        if suptitle:
            fig.suptitle(suptitle)
        fig.tight_layout()
        return fig, ax


def _validate_temperature(temperature) -> float:
    """The temperature [K] as a Python float, so that k_B T is formed in double
    precision. A negative or non-finite value raises; a negative temperature
    would swap the loss and gain weights."""
    temperature = float(temperature)
    if not (np.isfinite(temperature) and temperature >= 0.0):
        raise ValueError(
            f"temperature must be finite and non-negative [K], got {temperature!r}"
        )
    return temperature


_SNAPSHOT_STATISTICS = ("quantum", "classical")

#: Label of the axis stacking the parity-projected phonon-loss channels.
#: Its presence is what marks a measurement as still holding all three
#: channels, rather than one selected from them.
_PHONON_ORDER_LABEL = "Phonon order"


def _select_one_phonon_channel(measurement):
    """Select the one-phonon channel of a parity-projected stack, or return
    ``measurement`` unchanged when it carries no such stack.

    Loss/gain unfolding is meaningful for the one-phonon channel alone: the
    ``"multi"`` channel's energy axis is the bin's mode energy rather than
    the energy transfer -- its same-mode two-phonon processes sit at ``+2E``,
    ``0`` and ``-2E``, none at ``+/-E`` -- and ``"all"`` contains it. Since
    ``"one"`` is therefore the only channel the weights *can* apply to, the
    selection is unambiguous and is made here rather than pushed onto the
    caller, which would otherwise have to index the axis by hand to unfold
    a stack it is holding for every other purpose.

    The returned measurement no longer carries the
    :data:`_PHONON_ORDER_LABEL` axis, and its ``frozen_phonon_component``
    metadata records which channel it is.
    """
    axes_metadata = measurement.ensemble_axes_metadata
    for i, ax in enumerate(axes_metadata):
        if getattr(ax, "label", None) != _PHONON_ORDER_LABEL:
            continue
        values = tuple(getattr(ax, "values", ()))
        if "one" not in values:
            raise ValueError(
                f"the {_PHONON_ORDER_LABEL!r} axis has values {values}, with "
                "no 'one' channel to unfold. Loss/gain unfolding applies to "
                "the one-phonon channel only."
            )
        selected = measurement[
            tuple(
                values.index("one") if j == i else slice(None)
                for j in range(len(axes_metadata))
            )
        ]
        selected.metadata["frozen_phonon_component"] = "one"
        return selected
    return measurement


def _validate_snapshot_statistics(snapshot_statistics: str) -> None:
    """Check ``snapshot_statistics`` against the accepted names.

    Called from the public entry points as well as from
    :func:`_loss_gain_weights`, so that a misspelled name is rejected even
    when no unfolding runs (``temperature=None``) and the argument would
    otherwise be silently ignored.
    """
    if snapshot_statistics not in _SNAPSHOT_STATISTICS:
        raise ValueError(
            f"snapshot_statistics must be one of {_SNAPSHOT_STATISTICS}, got "
            f"{snapshot_statistics!r}."
        )


def _loss_gain_weights(
    e_values: np.ndarray, temperature: float, snapshot_statistics: str
) -> tuple[np.ndarray, np.ndarray]:
    """Loss and gain weights for energy magnitudes ``e_values`` [eV] at
    ``temperature`` [K], given how the snapshot amplitudes were drawn.

    A frozen-phonon snapshot is time-reversal symmetric, so one multislice
    run per energy magnitude gives the combined loss + gain intensity; the
    split is imposed afterwards from the Bose-Einstein occupation
    ``n(E)``. What the combined intensity is proportional to depends on the
    sampling of the mode amplitudes:

    - ``"quantum"``: mode variance proportional to ``2n + 1`` (zero-point
      motion included, e.g. `rattling` with ``quantum=True``). The combined
      intensity is the quantum total ``(n + 1) + n``, so the weights are
      ``(n + 1) / (2n + 1)`` and ``n / (2n + 1)``, summing to 1. At
      ``T = 0`` (also where k_B T underflows) ``n = 0``: the whole signal is
      loss.
    - ``"classical"``: mode variance proportional to ``2 k_B T / E``
      (equipartition, e.g. molecular-dynamics snapshots). With
      ``x = E / (2 k_B T)`` the combined intensity is the classical total
      ``2 n_cl = 1 / x``, and the weights are ``x (n + 1)`` and ``x n``.
      They sum to ``x coth x``, the standard quantum correction of a
      classical spectrum, tend to ``1/2`` each at high temperature, and
      restore the zero-point contribution the classical sampling lacks at
      low temperature. They diverge as ``T -> 0``, where the classical
      amplitudes vanish, so a temperature at which ``x`` is not finite
      raises.

    Both choices satisfy detailed balance, ``loss / gain = exp(E / k_B T)``.
    """
    from ase import units

    _validate_snapshot_statistics(snapshot_statistics)
    k_t = units.kB * _validate_temperature(temperature)

    if snapshot_statistics == "quantum":
        if k_t == 0.0:
            n_occ = np.zeros_like(e_values)
        else:
            # Where E / k_B T overflows the exponential, n -> 0 is the correct
            # limit; expm1 keeps n finite where E / k_B T is tiny.
            with np.errstate(over="ignore"):
                n_occ = 1.0 / np.expm1(e_values / k_t)
        loss_weight = (n_occ + 1.0) / (2.0 * n_occ + 1.0)
        gain_weight = n_occ / (2.0 * n_occ + 1.0)
        return loss_weight, gain_weight

    with np.errstate(divide="ignore", over="ignore"):
        x = e_values / (2.0 * k_t)
    if not np.all(np.isfinite(x)):
        raise ValueError(
            "snapshot_statistics='classical' needs a temperature above 0 K, got "
            f"{temperature!r}: equipartition amplitudes vanish at T = 0, and the "
            "weights x (n + 1) and x n, with x = E / (2 k_B T), diverge."
        )
    with np.errstate(over="ignore"):
        n_occ = 1.0 / np.expm1(2.0 * x)
    return x * (n_occ + 1.0), x * n_occ


def _thermal_weight_tds(
    I_tds: np.ndarray,
    e_values: np.ndarray,
    energy_axis_idx: int,
    temperature: float,
    snapshot_statistics: str = "quantum",
) -> tuple[np.ndarray, np.ndarray]:
    """Unfold a frozen-phonon (loss/gain-symmetric) TDS intensity, computed
    at energy magnitudes ``|E|`` only, into loss (``+E``) and gain (``-E``)
    sides with the weights of :func:`_loss_gain_weights`, which depend on
    whether the snapshots were sampled with quantum or classical
    statistics. The zero-energy bin is passed through unweighted: there is
    no loss/gain asymmetry at zero energy transfer.
    """
    if e_values[0] != 0.0 or np.any(np.diff(e_values) <= 0):
        raise ValueError(
            "temperature-based loss/gain unfolding requires energies "
            "starting at 0 and strictly increasing (one multislice run per "
            "|energy loss|, unfolded into +/- sides here)."
        )

    xp = get_array_module(I_tds)
    is_lazy = isinstance(I_tds, da.core.Array)
    concatenate = _array_module_fn(I_tds, xp, "concatenate")
    flip = _array_module_fn(I_tds, xp, "flip")

    nonzero_e = e_values[1:]
    loss_weight, gain_weight = _loss_gain_weights(
        nonzero_e, temperature, snapshot_statistics
    )

    def _broadcast(weight):
        # In the intensities' precision, so that float32 intensities stay float32.
        shape = [1] * I_tds.ndim
        shape[energy_axis_idx] = len(weight)
        return xp.asarray(weight.reshape(shape), dtype=I_tds.dtype)

    zero_slice = tuple(
        slice(0, 1) if i == energy_axis_idx else slice(None)
        for i in range(I_tds.ndim)
    )
    nonzero_slice = tuple(
        slice(1, None) if i == energy_axis_idx else slice(None)
        for i in range(I_tds.ndim)
    )

    I_zero = I_tds[zero_slice]
    I_loss = I_tds[nonzero_slice] * _broadcast(loss_weight)
    # Reverse along the energy axis: ascending |E| -> descending (most
    # negative first), so the final signed axis comes out ascending overall.
    I_gain = flip(I_tds[nonzero_slice] * _broadcast(gain_weight), axis=energy_axis_idx)

    result_array = concatenate([I_gain, I_zero, I_loss], axis=energy_axis_idx)
    if is_lazy:
        # I_gain/I_zero/I_loss each inherit exit_waves' original per-config
        # chunking along the energy axis (e.g. one chunk per energy value),
        # so the concatenated result ends up with many tiny chunks there.
        # Downstream dask operations on this axis (e.g. interpolate_line in
        # momentum_resolved_spectrum) mishandle that level of fragmentation,
        # so consolidate it into a single chunk here at the source rather
        # than relying on every consumer to work around it.
        result_array = result_array.rechunk({energy_axis_idx: -1})
    e_values_signed = np.concatenate([-nonzero_e[::-1], [0.0], nonzero_e])

    return result_array, e_values_signed


def _unfold_loss_gain_array(
    array, axes_metadata, energy_axis_idx, temperature, snapshot_statistics="quantum"
):
    """Core of the loss/gain unfolding: reweight ``array`` along
    ``energy_axis_idx`` via :func:`_thermal_weight_tds` and replace that
    axis's :class:`~abtem.core.axes.EnergyLossAxis` with its signed
    unfolding. Shared by the public :func:`unfold_loss_gain` (operates on a
    finished measurement object) and ``phonon_loss_diffraction_patterns``'s
    inline ``temperature`` handling (operates mid-construction, before a
    measurement object exists yet) so the two can't independently drift."""
    from abtem.core.axes import EnergyLossAxis

    energy_axis = axes_metadata[energy_axis_idx]
    e_values = np.asarray(energy_axis.values, dtype=float)
    array, e_values_signed = _thermal_weight_tds(
        array, e_values, energy_axis_idx, temperature, snapshot_statistics
    )
    axes_metadata = list(axes_metadata)
    axes_metadata[energy_axis_idx] = EnergyLossAxis(
        values=tuple(e_values_signed), units=energy_axis.units
    )
    return array, axes_metadata


def unfold_loss_gain(
    measurement, temperature: float, snapshot_statistics: str = "quantum"
):
    """Unfold an energy-resolved TDS measurement, computed at energy
    magnitudes ``|E|`` only, into signed loss (``+E``) and gain (``-E``)
    sides using Bose-Einstein detailed balance.

    A frozen-phonon run per energy bin gives the *combined* loss + gain
    intensity of that bin; the split between the two sides is a quantum
    statistical effect governed by the phonon occupation ``n(E)`` at
    ``temperature``, with weights ``(n+1)/(2n+1)`` for loss and
    ``n/(2n+1)`` for gain, which sum to 1 so the total spectral weight per
    energy magnitude is preserved. The zero-energy bin is passed through
    unweighted. This is what ``phonon_loss_diffraction_patterns(...,
    temperature=...)`` does internally for ``components="diffuse"``.

    Given a parity-projected result -- one still carrying the
    ``"Phonon order"`` axis ``("all", "one", "multi")``, whether a
    :class:`DiffractionPatterns` or a :class:`MomentumResolvedSpectrum`
    built from one -- the one-phonon channel is selected automatically and
    the returned measurement no longer carries that axis. One-phonon Bose
    weights are meaningful for that channel alone, so there is nothing to
    choose: ``"multi"``'s energy axis is the bin's mode energy rather than
    the energy transfer, and ``"all"`` contains it. Passing the ``"one"``
    slot explicitly gives the same result.

    Parameters
    ----------
    measurement : ArrayObject
        Any array object with an :class:`~abtem.core.axes.EnergyLossAxis`
        among its ensemble axes (typically :class:`DiffractionPatterns`), or
        a :class:`MomentumResolvedSpectrum`, whose energy is its last base
        axis. The energies must start at 0 and strictly increase. Unfolding
        commutes with :func:`momentum_resolved_spectrum`, since the spectrum
        integrates every energy independently.
    temperature : float
        Sample temperature [K].
    snapshot_statistics : {"quantum", "classical"}
        How the frozen-phonon snapshot amplitudes were sampled. ``"quantum"``
        (default): mode variance proportional to ``2n + 1``, zero-point
        motion included; weights ``(n+1)/(2n+1)`` and ``n/(2n+1)``.
        ``"classical"``: equipartition variance ``2 k_B T / E``, as in
        molecular-dynamics snapshots; weights ``x (n+1)`` and ``x n`` with
        ``x = E / (2 k_B T)``, which together apply the quantum correction
        ``x coth x`` to the classical intensity. Both obey detailed balance.

    Returns
    -------
    unfolded : same type as ``measurement``
        With the ``EnergyLossAxis`` replaced by its signed unfolding
        (``-E_max, ..., 0, ..., +E_max``).
    """
    from abtem.core.axes import EnergyLossAxis

    # up front, so a misspelled name is reported as such rather than behind
    # whichever validation of the energies happens to fail first
    _validate_snapshot_statistics(snapshot_statistics)
    # before either branch: the stacked channels survive into the spectrum,
    # and only the one-phonon one can be unfolded
    measurement = _select_one_phonon_channel(measurement)

    if isinstance(measurement, MomentumResolvedSpectrum):
        # the energy is the last *base* axis here, not an ensemble axis
        array, e_values_signed = _thermal_weight_tds(
            measurement.array,
            np.asarray(measurement.e_values, dtype=float),
            measurement.array.ndim - 1,
            temperature,
            snapshot_statistics,
        )
        kwargs = measurement._copy_kwargs(exclude=("array", "e_values"))
        return measurement.__class__(array, e_values=e_values_signed, **kwargs)

    energy_axis_idx = next(
        (
            i
            for i, ax in enumerate(measurement.ensemble_axes_metadata)
            if isinstance(ax, EnergyLossAxis)
        ),
        None,
    )
    if energy_axis_idx is None:
        raise ValueError(
            "unfold_loss_gain requires an EnergyLossAxis among the ensemble "
            f"axes, got {measurement.ensemble_axes_metadata}."
        )

    array, ensemble_axes_metadata = _unfold_loss_gain_array(
        measurement.array,
        measurement.ensemble_axes_metadata,
        energy_axis_idx,
        temperature,
        snapshot_statistics,
    )
    kwargs = measurement._copy_kwargs(exclude=("array", "ensemble_axes_metadata"))
    return measurement.__class__(
        array, ensemble_axes_metadata=ensemble_axes_metadata, **kwargs
    )


def _find_fp_and_energy_axes(
    axes_metadata: list,
) -> tuple[Optional[int], Optional[int]]:
    """Locate the ``FrozenPhononsAxis`` and ``EnergyLossAxis`` in
    ``axes_metadata``, returning ``None`` for either that is absent.

    Lookup only: the two phonon-loss entry points report a missing axis
    differently -- the non-parity path names each axis separately and can
    suggest ``ensemble_mean=False``, the parity path reports both together
    and relative to the parity axis -- so raising is left to the caller and
    only the scan itself is shared.
    """
    from abtem.core.axes import EnergyLossAxis, FrozenPhononsAxis

    fp_axis_idx = None
    energy_axis_idx = None
    for i, ax in enumerate(axes_metadata):
        if isinstance(ax, FrozenPhononsAxis):
            fp_axis_idx = i
        if isinstance(ax, EnergyLossAxis):
            energy_axis_idx = i
    return fp_axis_idx, energy_axis_idx


def _require_complex_waves(exit_waves) -> None:
    """Refuse exit waves that hold intensities rather than wave functions.

    Every phonon-loss channel is built from complex amplitudes -- the parity
    combinations and the elastic/diffuse split alike -- so intensities
    would silently produce a meaningless result rather than fail.
    """
    if not np.iscomplexobj(exit_waves.array):
        raise ValueError(
            "exit_waves must contain complex wave functions (not intensities). "
            "Pass the Waves object directly, not DiffractionPatterns."
        )


FROZEN_PHONON_COMPONENTS = ("total", "elastic", "diffuse")


def _validate_frozen_phonon_components(components) -> tuple[tuple[str, ...], bool]:
    """The requested component names, in the order given, and whether they are
    stacked along a component axis (``"all"`` or a sequence) or returned alone
    (a single name)."""
    if isinstance(components, str):
        if components == "all":
            return FROZEN_PHONON_COMPONENTS, True
        names, stacked = (components,), False
    elif isinstance(components, (tuple, list)):
        names, stacked = tuple(components), True
        if not names:
            raise ValueError(
                f"components must name at least one of {FROZEN_PHONON_COMPONENTS}"
            )
        if names == ("all",):
            return FROZEN_PHONON_COMPONENTS, True
        if names.count("all") > 1:
            raise ValueError("components gives 'all' more than once")
    else:
        raise TypeError(
            "components must be one of "
            f"{FROZEN_PHONON_COMPONENTS}, 'all', or a tuple or list of those "
            f"names, got {type(components).__name__}"
        )

    for name in names:
        if not isinstance(name, str):
            raise TypeError(
                f"component names must be strings, got {type(name).__name__}"
            )
        if name == "all":
            raise ValueError("'all' cannot be combined with other component names")
        if name not in FROZEN_PHONON_COMPONENTS:
            raise ValueError(
                f"components must be one of {FROZEN_PHONON_COMPONENTS} or 'all', "
                f"got {name!r}"
            )

    if len(set(names)) != len(names):
        raise ValueError(f"components contains a name twice: {names}")

    # Plain str, so that str subclasses such as numpy.str_ do not reach the
    # metadata and the component axis.
    return tuple(str(name) for name in names), stacked


def _validate_reduction_dtype(reduction_dtype) -> Optional[np.dtype]:
    if reduction_dtype is None:
        return None
    try:
        dtype = np.dtype(reduction_dtype)
    except TypeError as error:
        raise TypeError(
            f"reduction_dtype must be float32 or float64, got {reduction_dtype!r}"
        ) from error
    if dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise ValueError(f"reduction_dtype must be float32 or float64, got {dtype}")
    return dtype


def _needs_the_diffuse_part(names: tuple[str, ...], unbiased: bool) -> bool:
    """Whether the components need D = T − E, and with it both moments: the
    diffuse component does, and so does the elastic one with ``unbiased``
    (E_u = T − N/(N − 1)·D)."""
    return "diffuse" in names or (unbiased and "elastic" in names)


def _form_frozen_phonon_components(
    total, elastic, num_configurations: int, names: tuple[str, ...], unbiased: bool
) -> list:
    """The requested components from the frozen-phonon moments.

    With N configurations ψ_j, the mean amplitude m = Σ_j ψ_j / N and the
    total T = Σ_j |ψ_j|² / N, the elastic intensity is E = |m|² and the diffuse
    intensity D = T − E = Σ_j |ψ_j − m|² / N. For independent configurations
    the expectation of E is |⟨ψ⟩|² + σ²/N, so D is low by a factor (N − 1)/N;
    ``unbiased`` uses D_u = N/(N − 1)·D and E_u = T − D_u instead, whose
    expectations are σ² and |⟨ψ⟩|².

    ``total`` or ``elastic`` is None where no requested component needs it.
    """
    parts = {"total": total, "elastic": elastic}
    if _needs_the_diffuse_part(names, unbiased):
        diffuse = total - elastic
        if unbiased:
            diffuse = diffuse * (num_configurations / (num_configurations - 1))
            parts["elastic"] = total - diffuse
        parts["diffuse"] = diffuse
    return [parts[name] for name in names]


def elastic_diffuse_diffraction_patterns(
    exit_waves,
    components: str | Sequence[str] = "all",
    max_angle: str | float = "cutoff",
    parity: str = "odd",
    block_direct: bool | float = False,
    *,
    unbiased: bool = False,
    reduction_dtype=None,
) -> "DiffractionPatterns":
    """
    Elastic, diffuse and total diffraction intensity from frozen-phonon exit
    waves.

    With N configurations ψ_j along the ``FrozenPhononsAxis``, per pixel k of
    the diffraction pattern::

        total   T(k) = Σ_j |FT(ψ_j)(k)|² / N
        elastic E(k) = |FT(Σ_j ψ_j)(k)|² / N²   (the intensity of the mean wave)
        diffuse D(k) = T(k) − E(k)

    The ``FrozenPhononsAxis`` is removed; every other ensemble axis is kept, so
    each of its members gets its own components. With more than one
    ``FrozenPhononsAxis``, the last one is reduced.

    Parameters
    ----------
    exit_waves : Waves
        Complex exit waves with a ``FrozenPhononsAxis`` in their ensemble axes,
        e.g. from a scan or multislice with a ``WavesDetector`` and
        ``FrozenPhonons(..., ensemble_mean=False)``.
    components : {'all', 'total', 'elastic', 'diffuse'} or sequence of str
        A single name returns that component without a component axis. ``'all'``
        or a tuple or list of names stacks the components along a new leading
        ``OrdinalAxis(label='component')``, in the order given (``'all'`` is
        ``('total', 'elastic', 'diffuse')``).
    max_angle : str or float
        Passed to ``Waves.diffraction_patterns``.
    parity : str
        Passed to ``Waves.diffraction_patterns``.
    block_direct : bool or float, optional
        If True, block the direct beam: the bright-field disk and a margin for a probe
        with a semiangle cutoff, otherwise the zero-frequency pixel (the rule is in
        ``DiffractionPatterns._apply_block_direct``). If given as a float, masks up to
        that scattering angle [mrad]. Default is False.
    unbiased : bool, optional
        Correct the (N − 1)/N bias of the diffuse intensity, assuming independent
        configurations: D_u = N/(N − 1)·D and E_u = T − D_u; the total is
        unchanged. The diffuse component, and the elastic one with ``unbiased``,
        need at least 2 configurations. Both components are differences of
        intensities and can be slightly negative: E_u where the elastic intensity
        is close to zero, e.g. between the Bragg reflections of a plane wave, and
        D (or D_u) from roundoff, e.g. down to −2.9e-7 of max T in float32 and
        −5.5e-16 in float64 for three identical configurations of a probe exit
        wave. Clip them before showing them on a logarithmic scale. Default is
        False.
    reduction_dtype : {None, 'float32', 'float64'}, optional
        Precision of the moments. The diffuse part is a difference of two
        intensities, so its relative error grows as max T / max D: where the
        diffuse part is small, e.g. inside a bright-field disk, float32 moments
        can lose most of it. ``'float64'`` casts the exit waves to complex128
        before the diffraction patterns are formed, so |ψ|² and both sums are
        computed in float64. Default is None, the precision of the exit waves.

    Returns
    -------
    DiffractionPatterns
        Intensities without the ``FrozenPhononsAxis``. The metadata records
        ``frozen_phonon_component`` (the name, or the list of names),
        ``num_configurations`` (N) and ``unbiased``.
    """
    from abtem.core.axes import FrozenPhononsAxis, OrdinalAxis

    names, stacked = _validate_frozen_phonon_components(components)
    if not isinstance(unbiased, (bool, np.bool_)):
        raise TypeError(f"unbiased must be a bool, got {type(unbiased).__name__}")
    unbiased = bool(unbiased)
    reduction_dtype = _validate_reduction_dtype(reduction_dtype)

    # With more than one FrozenPhononsAxis, the last one is reduced.
    fp_axis_idx = next(
        (
            i
            for i, ax in reversed(list(enumerate(exit_waves.ensemble_axes_metadata)))
            if isinstance(ax, FrozenPhononsAxis)
        ),
        None,
    )
    if fp_axis_idx is None:
        raise ValueError(
            "exit_waves must have a FrozenPhononsAxis in ensemble_axes_metadata. "
            "Build the frozen phonons with ensemble_mean=False and detect the exit "
            "waves with a WavesDetector."
        )

    _require_complex_waves(exit_waves)

    N = exit_waves.shape[fp_axis_idx]
    needs_diffuse = _needs_the_diffuse_part(names, unbiased)
    if N < 2 and needs_diffuse:
        raise ValueError(
            "the diffuse component, and the elastic component with unbiased=True, "
            f"need at least 2 frozen-phonon configurations, got N={N}. The diffuse "
            "intensity is the variance of the diffracted amplitude across "
            "configurations, which is exactly zero for a single configuration."
        )

    if reduction_dtype is not None:
        complex_dtype = np.result_type(reduction_dtype, np.complex64)
        if exit_waves.array.dtype != complex_dtype:
            kwargs = exit_waves._copy_kwargs(exclude=("array",))
            kwargs["array"] = exit_waves.array.astype(complex_dtype)
            exit_waves = exit_waves.__class__(**kwargs)

    dp_kwargs = dict(max_angle=max_angle, parity=parity, fftshift=True)

    # Both moments' patterns have the same metadata, sampling and fftshift;
    # ``patterns`` is whichever was formed.
    total = elastic = None
    if needs_diffuse or "elastic" in names:
        # Elastic: the intensity of the mean wave, |FT(Σ_j ψ_j)|² / N².
        patterns = exit_waves.sum(axis=fp_axis_idx).diffraction_patterns(**dp_kwargs)
        elastic = patterns.array / N**2

    if needs_diffuse or "total" in names:
        # Total: the mean of the configurations' intensities, Σ_j |FT(ψ_j)|² / N.
        patterns = exit_waves.diffraction_patterns(**dp_kwargs)
        total = patterns.array.sum(axis=fp_axis_idx) / N

    parts = _form_frozen_phonon_components(total, elastic, N, names, unbiased)

    ensemble_axes_metadata = [
        ax for i, ax in enumerate(exit_waves.ensemble_axes_metadata) if i != fp_axis_idx
    ]
    if stacked:
        xp = get_array_module(parts[0])
        stack_fn = _array_module_fn(parts[0], xp, "stack")
        array = stack_fn(parts, axis=0)
        ensemble_axes_metadata = [
            OrdinalAxis(label="component", values=names)
        ] + ensemble_axes_metadata
    else:
        array = parts[0]

    metadata = dict(patterns.metadata)
    metadata["frozen_phonon_component"] = list(names) if stacked else names[0]
    metadata["num_configurations"] = N
    metadata["unbiased"] = unbiased

    result = DiffractionPatterns(
        array,
        sampling=patterns.sampling,
        fftshift=patterns.fftshift,
        ensemble_axes_metadata=ensemble_axes_metadata or None,
        metadata=metadata,
    )

    return result._apply_block_direct(block_direct)


def _finalize_phonon_loss_result(
    result_array,
    reference_dp: "DiffractionPatterns",
    remaining_axes: list,
    frozen_phonon_component: str,
    block_direct: bool | float,
) -> "DiffractionPatterns":
    """Shared tail of ``phonon_loss_diffraction_patterns`` and its parity-
    projection helper: stamp metadata, build the ``DiffractionPatterns``
    result (reusing ``reference_dp``'s sampling/fftshift/metadata, since
    both call sites derive ``result_array`` from a diffraction pattern
    computed with the same ``max_angle``/``parity``), and apply
    ``block_direct``. Factored out so the two call sites can't silently
    diverge on this bookkeeping the way they once did."""
    metadata = dict(reference_dp.metadata)
    metadata["frozen_phonon_component"] = frozen_phonon_component

    result = DiffractionPatterns(
        result_array,
        sampling=reference_dp.sampling,
        fftshift=reference_dp.fftshift,
        ensemble_axes_metadata=remaining_axes or None,
        metadata=metadata,
    )

    return result._apply_block_direct(block_direct)


def _phonon_loss_diffraction_patterns_parity_projection(
    exit_waves,
    parity_axis_idx: int,
    max_angle: str | float,
    parity: str,
    block_direct: bool | float,
    temperature: Optional[float],
) -> "DiffractionPatterns":
    """Separate one-phonon from multi-phonon scattering (issue #373) from
    ``exit_waves`` carrying a ``("real", "twin")``
    :class:`~abtem.core.axes.PhononParityAxis` -- see
    :class:`~abtem.inelastic.phonons.EnergyResolvedAtomsEnsemble`'s
    ``parity_projection``.

    With ``psi_real_j = psi[+u_j]`` and ``psi_twin_j = psi[-u_j]`` for
    configuration ``j``, define the odd and even parts

        psi_odd_j  = (psi_real_j - psi_twin_j) / 2     # u, u^3, ...
        psi_even_j = (psi_real_j + psi_twin_j) / 2     # u^0, u^2, u^4, ...

    Returns an ensemble of diffraction patterns stacked along a new
    ``"Phonon order"`` axis with values ``("all", "one", "multi")``:

    - ``"one"`` (one-phonon): ``mean_j |FT psi_odd_j|^2``. No coherent
      subtraction is needed: the elastic/Bragg term is even in the
      displacement, so it cancels exactly, and the mean of ``psi_odd`` over
      the symmetric ``(+u, -u)`` set vanishes identically.
    - ``"multi"`` (multi-phonon): the variance of the even part over
      configurations, ``mean_j |FT psi_even_j|^2 - |FT mean_j psi_even_j|^2``.
      The subtraction is essential: ``mean_j psi_even_j`` is the bin's
      coherent (Debye-Waller-damped) elastic wave, and its intensity -- an
      O(u^4) term living on the reciprocal-lattice points -- is elastic,
      not multi-phonon, and is of the same order as the two-phonon signal.
      The variance involves a cancellation of O(1) intensities at the
      Bragg positions down to O(u^4), which single precision cannot
      resolve, so this channel is evaluated in complex128 regardless of the
      configured precision (an upcast of the exit waves for the
      diffraction-pattern step only; the multislice itself is unchanged)
      and cast back to the working precision afterwards.
    - ``"all"``: ``one + multi``. For the symmetric ``(+u, -u)`` set this is
      *exactly* the ordinary ``I_incoherent - I_coherent`` TDS estimator
      evaluated over all ``2 N`` members (the odd part of the mean and the
      odd-even cross term in the intensity cancel pairwise), so it uses
      twice the statistics of the real configurations alone and needs no
      further diffraction-pattern passes.

    ``components``, ``unbiased`` and ``reduction_dtype`` are not exposed here:
    once the parity axis has forced ``ensemble_mean=False`` the
    elastic/diffuse split is no longer the interesting choice, and the
    multi-phonon channel is always formed in complex128 with the biased
    variance.
    """
    from abtem.core.axes import OrdinalAxis
    from abtem.core.utils import get_dtype

    if temperature is not None:
        raise ValueError(
            "temperature-based loss/gain unfolding is not available for a "
            "parity-projected ensemble. The unfolding splits the intensity "
            "of energy bin E into +E and -E with one-phonon Bose weights; "
            "that is meaningful for the 'one' channel only. The 'multi' "
            "channel's energy axis is the mode energy of the bin, not the "
            "energy transfer -- its same-mode two-phonon processes sit at "
            "+2E, 0 and -2E with weights (n+1)^2, 2n(n+1) and n^2 over "
            "(2n+1)^2, none at +/-E -- so unfolding it with one-phonon "
            "weights mislabels it. Call this function without temperature, "
            "select the 'one' slot of the 'Phonon order' axis, and apply "
            "abtem.measurements.unfold_loss_gain(one, temperature) to it."
        )

    parity_axis = exit_waves.ensemble_axes_metadata[parity_axis_idx]
    parity_values = tuple(parity_axis.values)
    if parity_values != ("real", "twin"):
        raise ValueError(
            "phonon_loss_diffraction_patterns requires a PhononParityAxis "
            f"with values ('real', 'twin'), got {parity_values}. Build "
            "the Potential from a parity_projection=True "
            "EnergyResolvedAtomsEnsemble and run multislice (with a "
            "WavesDetector, so the exit waves stay complex) before calling "
            "this function."
        )

    _require_complex_waves(exit_waves)

    n_axes = len(exit_waves.ensemble_axes_metadata)

    def _select(index):
        slicing = tuple(
            index if j == parity_axis_idx else slice(None) for j in range(n_axes)
        )
        return exit_waves[slicing]

    waves_real = _select(0)
    waves_twin = _select(1)

    fp_axis_idx, energy_axis_idx = _find_fp_and_energy_axes(
        waves_real.ensemble_axes_metadata
    )
    if fp_axis_idx is None or energy_axis_idx is None:
        raise ValueError(
            "exit_waves must have both a FrozenPhononsAxis and an "
            "EnergyLossAxis in addition to the PhononParityAxis."
        )

    N = waves_real.shape[fp_axis_idx]
    # The multi-phonon channel is a variance across configurations.
    if N < 2:
        raise ValueError(
            "parity projection requires at least 2 frozen-phonon "
            f"configurations per energy, got N={N}. The multi-phonon channel "
            "is the variance of the even part of the exit wave across "
            "configurations, which is identically zero for a single "
            "configuration."
        )

    dp_kwargs = dict(max_angle=max_angle, parity=parity, fftshift=True)
    wave_kwargs = waves_real._copy_kwargs(exclude=("array",))
    real_dtype = get_dtype(complex=False)

    # --- "one": psi_odd = (real - twin) / 2, no coherent subtraction ---
    psi_odd = (waves_real.array - waves_twin.array) / 2
    dp_one = waves_real.__class__(psi_odd, **wave_kwargs).diffraction_patterns(
        **dp_kwargs
    )
    I_one = dp_one.array.mean(axis=fp_axis_idx)
    # Full real-space (uncropped) grid, no longer needed once dp_one (the
    # much smaller, already max_angle-cropped result) exists -- freed here
    # rather than left alive for the rest of the function, which would
    # otherwise coexist in memory with psi_even below.
    del psi_odd

    remaining_axes = [
        ax for i, ax in enumerate(waves_real.ensemble_axes_metadata) if i != fp_axis_idx
    ]

    # --- "multi": variance of psi_even = (real + twin) / 2, in complex128 ---
    try:
        psi_even = ((waves_real.array + waves_twin.array) / 2).astype(np.complex128)
    except RuntimeError as error:
        # A single-precision-only backend (Metal) cannot hold complex128 at
        # all, and the error it raises names only the dtype. Say which
        # channel needs it and why, so the limitation is attributable: the
        # multi-phonon channel is an O(u^4) quantity recovered by cancelling
        # O(1) Bragg intensities, which single precision cannot resolve, so
        # there is no meaningful float32 fallback to offer.
        raise RuntimeError(
            "the multi-phonon channel of the parity projection is evaluated "
            "in complex128, which this device cannot represent at the "
            "configured precision: the channel is the variance of the even "
            "part of the exit wave, an O(u^4) quantity left over from "
            "cancelling O(1) Bragg intensities, which single precision "
            "cannot resolve, so there is no float32 fallback to take. On "
            "Metal set precision 'float64', whose emulated double precision "
            "holds complex128 as pairs of float32; otherwise run on 'cpu' or "
            f"'gpu'. Backend error: {error}"
        ) from error
    waves_even = waves_real.__class__(psi_even, **wave_kwargs)
    # The intensities below are float64, eagerly and lazily: diffraction
    # patterns keep the precision of complex128 waves.
    #   total of the even part = sum_j |FT psi_even_j|^2 / N
    I_even_total = waves_even.diffraction_patterns(**dp_kwargs).array.mean(
        axis=fp_axis_idx
    )
    #   elastic of the even part = |FT sum_j psi_even_j|^2 / N^2
    I_even_elastic = (
        waves_even.sum(axis=fp_axis_idx).diffraction_patterns(**dp_kwargs).array
        / N**2
    )
    I_multi = (I_even_total - I_even_elastic).astype(real_dtype)
    # Full real-space (uncropped), complex128-upcast grid -- twice the
    # working precision's byte size -- no longer needed once I_multi exists.
    del psi_even, waves_even

    # --- "all" = one + multi, exact for the symmetric (+u, -u) set ---
    I_all = I_one + I_multi

    xp = get_array_module(I_one)
    stack_fn = _array_module_fn(I_one, xp, "stack")
    result_array = stack_fn([I_all, I_one, I_multi], axis=0)

    phonon_order_axis = OrdinalAxis(
        label=_PHONON_ORDER_LABEL, values=("all", "one", "multi")
    )
    remaining_axes = [phonon_order_axis] + remaining_axes

    return _finalize_phonon_loss_result(
        result_array, dp_one, remaining_axes, "parity_projection", block_direct
    )


def _frozen_phonon_components_from_moments(
    measurements: BaseMeasurements, num_configurations: Optional[int] = None
):
    """The components a ``PixelatedDetector`` with ``components`` detected, from its
    measurements with the ``frozen_phonon_moments`` metadata.

    The measurements hold, per configuration, the real quantities named in
    ``metadata["frozen_phonon_moments"]["channels"]`` stacked along the first base
    axis: the real and imaginary part of the amplitude ψ and its intensity |ψ|². The
    ``FrozenPhononsAxis`` is averaged first, over that axis alone, which gives the
    mean amplitude m and the total T, and the components are formed from these as
    in :func:`elastic_diffuse_diffraction_patterns`. Every other ensemble axis is
    kept for the incoherent reduction of ``reduce_ensemble`` that follows.

    ``num_configurations`` is the number of configurations N when the measurements
    hold their mean already, as the eager PRISM scan accumulates it member by member
    along a frozen-phonon axis of length 1; by default N is the length of that axis.
    """
    from abtem.core.axes import FrozenPhononsAxis, OrdinalAxis

    info = measurements.metadata["frozen_phonon_moments"]
    names = tuple(info["components"])
    unbiased = info["unbiased"]
    channels = info["channels"]

    axes = measurements.ensemble_axes_metadata
    # With more than one FrozenPhononsAxis, the last one is reduced.
    fp_axis_idx = next(
        (
            i
            for i, ax in reversed(list(enumerate(axes)))
            if isinstance(ax, FrozenPhononsAxis)
        ),
        None,
    )
    if fp_axis_idx is None:
        raise ValueError(
            "a PixelatedDetector with components needs a FrozenPhononsAxis in the "
            "ensemble axes, e.g. from FrozenPhonons as the potential of the "
            "multislice simulation."
        )
    if not axes[fp_axis_idx]._ensemble_mean:
        raise ValueError(
            "a PixelatedDetector with components needs the frozen phonons averaged: "
            "build them with ensemble_mean=True. With ensemble_mean=False, detect "
            "the exit waves with a WavesDetector and use "
            "elastic_diffuse_diffraction_patterns."
        )

    N = (
        measurements.shape[fp_axis_idx]
        if num_configurations is None
        else num_configurations
    )
    if N < 2 and _needs_the_diffuse_part(names, unbiased):
        raise ValueError(
            "the diffuse component, and the elastic component with unbiased=True, "
            f"need at least 2 frozen-phonon configurations, got N={N}. The diffuse "
            "intensity is the variance of the diffracted amplitude across "
            "configurations, which is exactly zero for a single configuration."
        )

    # The averages of ψ and |ψ|² over the configurations, in the reduction of the
    # array (a dask tree reduction when lazy).
    mean = measurements.reduce_ensemble(axis=fp_axis_idx)
    array = mean.array
    size = array.shape[-2] // len(channels)
    quantities = {
        name: array[..., i * size : (i + 1) * size, :]
        for i, name in enumerate(channels)
    }

    elastic = None
    if "real" in quantities:
        elastic = quantities["real"] ** 2 + quantities["imag"] ** 2
    parts = _form_frozen_phonon_components(
        quantities.get("intensity"), elastic, N, names, unbiased
    )

    ensemble_axes_metadata = list(mean.ensemble_axes_metadata)
    if info["stacked"]:
        xp = get_array_module(parts[0])
        array = _array_module_fn(parts[0], xp, "stack")(parts, axis=0)
        ensemble_axes_metadata = [
            OrdinalAxis(label="component", values=names)
        ] + ensemble_axes_metadata
    else:
        array = parts[0]

    metadata = {
        key: value
        for key, value in mean.metadata.items()
        if key != "frozen_phonon_moments"
    }
    metadata["frozen_phonon_component"] = list(names) if info["stacked"] else names[0]
    metadata["num_configurations"] = N
    metadata["unbiased"] = unbiased

    return mean.__class__.from_array_and_metadata(
        array,
        axes_metadata=ensemble_axes_metadata + mean.base_axes_metadata,
        metadata=metadata,
    )


def phonon_loss_diffraction_patterns(
    exit_waves,
    components: str | Sequence[str] = "diffuse",
    max_angle: str | float = "cutoff",
    parity: str = "odd",
    block_direct: bool | float = False,
    temperature: Optional[float] = None,
    snapshot_statistics: str = "quantum",
    *,
    unbiased: bool = False,
    reduction_dtype=None,
) -> "DiffractionPatterns":
    """
    Energy-resolved phonon-loss diffraction patterns from frozen-phonon exit
    waves.

    The components are those of :func:`elastic_diffuse_diffraction_patterns`,
    formed for each energy bin of the ``EnergyLossAxis``: the diffuse intensity
    is the phonon-loss signal. With ``temperature``, the diffuse intensity is
    unfolded into signed loss and gain sides.

    Note that the diffuse intensity is the variance of the diffracted amplitude
    across frozen-phonon configurations: with a single configuration per energy
    it is exactly zero everywhere, so the diffuse component (and ``'all'``), and
    the elastic component with ``unbiased=True``, require at least 2
    configurations per energy (enforced with a ``ValueError``); in practice many
    more are needed for good statistics.

    Parameters
    ----------
    exit_waves : Waves
        Complex exit waves from a multislice simulation with an
        ``EnergyResolvedAtomsEnsemble`` (``ensemble_mean=False``).
        Must contain both a ``FrozenPhononsAxis`` and an ``EnergyLossAxis``
        in its ensemble axes. If the potential used more than one slice,
        prefer building it with ``projection="finite"`` — see the
        :class:`~abtem.inelastic.phonons.EnergyResolvedAtomsEnsemble` notes
        on slice-boundary artifacts with out-of-plane displacement.
    components : {'diffuse', 'total', 'elastic', 'all'} or sequence of str
        Which components to return; see
        :func:`elastic_diffuse_diffraction_patterns`. Default is ``'diffuse'``.
    max_angle : str or float
        Passed to ``Waves.diffraction_patterns``.
    parity : str
        Passed to ``Waves.diffraction_patterns``.
    block_direct : bool or float, optional
        If True, block the direct beam: the bright-field disk and a margin for a probe
        with a semiangle cutoff, otherwise the zero-frequency pixel (the rule is in
        ``DiffractionPatterns._apply_block_direct``). If given as a float, masks up to
        that scattering angle [mrad]. Default is False.
    temperature : float, optional
        Sample temperature [K]. If given, unfolds the diffuse signal — computed
        from a single frozen-phonon run per energy *magnitude* — into signed
        quantum loss (``+E``) and gain (``-E``) sides using Bose-Einstein
        detailed balance, following P. Zeiger's approach. Requires
        ``components="diffuse"`` and an ``EnergyLossAxis`` whose values start at
        0 and strictly increase (the classical diffuse signal is symmetric in
        loss/gain; only their *split* is a quantum effect). The zero-energy bin
        is unweighted. Must be finite and non-negative; at 0 the whole signal is on
        the loss side. Default is None (no unfolding — the returned energies are
        the ones in ``exit_waves``).
        For a parity-projected ensemble it raises, because the one-phonon
        weights are wrong for the ``"multi"`` channel, whose energy axis is
        the bin's mode energy rather than the energy transfer -- apply
        :func:`unfold_loss_gain` to the result instead, which selects the
        ``"one"`` channel.
    snapshot_statistics : {"quantum", "classical"}
        How the snapshot amplitudes were sampled, used by the unfolding:
        ``"quantum"`` (default) for amplitudes drawn with the Bose-Einstein
        variance ``2n + 1`` (zero-point motion included), ``"classical"``
        for equipartition amplitudes such as molecular-dynamics snapshots,
        in which case the unfolding also applies the quantum correction
        ``x coth x``, ``x = E / (2 k_B T)``, and needs a temperature above
        0 K. See :func:`unfold_loss_gain`.
    unbiased : bool, optional
        See :func:`elastic_diffuse_diffraction_patterns`.
    reduction_dtype : {None, 'float32', 'float64'}, optional
        See :func:`elastic_diffuse_diffraction_patterns`.

    Returns
    -------
    DiffractionPatterns
        Intensity patterns with the ``FrozenPhononsAxis`` removed and the
        ``EnergyLossAxis`` preserved (or replaced by its signed loss/gain
        unfolding if ``temperature`` is given). If ``exit_waves`` carries a
        :class:`~abtem.core.axes.PhononParityAxis` (built from a
        ``parity_projection=True``
        :class:`~abtem.inelastic.phonons.EnergyResolvedAtomsEnsemble` and
        run through multislice), this instead returns an ensemble stacked
        along a new ``"Phonon order"`` axis with values ``("all", "one",
        "multi")`` -- separating one-phonon from multi-phonon scattering
        (issue #373). In that case ``components`` is ignored, and ``unbiased``
        and ``reduction_dtype`` must be left at their defaults: ``"one"`` is
        the odd-in-displacement intensity, ``"multi"`` the variance of the
        even part, and ``"all"`` their sum, which equals the ordinary TDS
        estimator over the full ``(+u, -u)`` set.
    """
    from abtem.core.axes import EnergyLossAxis, PhononParityAxis

    # Validated before the parity-axis dispatch below: a PhononParityAxis makes
    # the parity-projection path ignore `components` (see the Returns section
    # above), but an invalid value (e.g. a typo or a renamed component such as
    # 'tds') must still be caught rather than silently accepted and dropped.
    names, stacked = _validate_frozen_phonon_components(components)

    # Likewise: `snapshot_statistics` is only consumed by the unfolding, so with
    # `temperature=None` a typo would otherwise be accepted and silently ignored.
    _validate_snapshot_statistics(snapshot_statistics)
    if temperature is not None:
        temperature = _validate_temperature(temperature)

    for i, ax in enumerate(exit_waves.ensemble_axes_metadata):
        if isinstance(ax, PhononParityAxis):
            if unbiased or reduction_dtype is not None:
                raise ValueError(
                    "unbiased and reduction_dtype do not apply to a "
                    "parity-projected ensemble: its multi-phonon channel is "
                    "always formed in complex128 with the biased variance."
                )
            return _phonon_loss_diffraction_patterns_parity_projection(
                exit_waves,
                i,
                max_angle=max_angle,
                parity=parity,
                block_direct=block_direct,
                temperature=temperature,
            )

    energy_axis_idx = next(
        (
            i
            for i, ax in enumerate(exit_waves.ensemble_axes_metadata)
            if isinstance(ax, EnergyLossAxis)
        ),
        None,
    )
    if energy_axis_idx is None:
        raise ValueError(
            "exit_waves must have an EnergyLossAxis in ensemble_axes_metadata."
        )

    if temperature is not None and (stacked or names != ("diffuse",)):
        raise ValueError(
            "temperature-based loss/gain unfolding requires components='diffuse'."
        )

    result = elastic_diffuse_diffraction_patterns(
        exit_waves,
        components=names if stacked else names[0],
        max_angle=max_angle,
        parity=parity,
        # A per-pixel mask, so blocking before the temperature unfolding below
        # gives the same result as blocking after it.
        block_direct=block_direct,
        unbiased=unbiased,
        reduction_dtype=reduction_dtype,
    )

    if temperature is not None:
        remaining_energy_axis_idx = next(
            i
            for i, ax in enumerate(result.ensemble_axes_metadata)
            if isinstance(ax, EnergyLossAxis)
        )
        array, ensemble_axes_metadata = _unfold_loss_gain_array(
            result.array,
            result.ensemble_axes_metadata,
            remaining_energy_axis_idx,
            temperature,
            snapshot_statistics,
        )
        result = DiffractionPatterns(
            array,
            sampling=result.sampling,
            fftshift=result.fftshift,
            ensemble_axes_metadata=ensemble_axes_metadata,
            metadata=result.metadata,
        )

    return result


def momentum_resolved_spectrum(
    tds_diffraction_patterns: "DiffractionPatterns",
    detector,
) -> "MomentumResolvedSpectrum":
    """
    Build S(q, E) from energy-resolved TDS diffraction patterns.

    Dispatches on the type of *detector*:

    * :class:`~abtem.detectors.SpectralAnnularDetector` — sweeps an offset
      circular acceptance disk (acceptance **radius** ``outer``, inner always 0)
      along a radial direction at each q-step.  The q-axis runs from
      ``q_min`` to ``q_max`` in steps of ``outer`` (one disk-radius per step).
    * :class:`~abtem.detectors.SpectralSlitDetector` — uses
      :meth:`DiffractionPatterns.interpolate_line` (spline interpolation) to
      integrate strips along the slit's long axis.  Samples directly from
      ``q_min`` to ``q_max`` (default ``q_min=0`` includes the direct beam).
      The integration aperture perpendicular to q has **full width** ``width``
      (= ``2 * outer`` of an equivalent annular detector).

    Both detector types share the same ``q_min`` / ``q_max`` convention — the
    same numerical values yield the same q-range in the output spectrum::

        SpectralAnnularDetector(outer=r, q_min=Q0, q_max=Q)
        SpectralSlitDetector(q_min=Q0, q_max=Q, width=2*r)

    Parameters
    ----------
    tds_diffraction_patterns : DiffractionPatterns
        Energy-resolved TDS diffraction patterns as returned by
        :func:`phonon_loss_diffraction_patterns`.  Must have an
        ``EnergyLossAxis`` in its ensemble axes. From a component axis, the
        diffuse component is used. Without one, patterns recorded as the total or
        elastic component (``frozen_phonon_component``), which contain the
        elastic (Bragg) intensity, raise a ``ValueError``; anything else is used
        as given.
    detector : SpectralAnnularDetector or SpectralSlitDetector
        Detector that controls the integration strategy and q-range.

    Returns
    -------
    MomentumResolvedSpectrum
    """
    from abtem.core.axes import EnergyLossAxis, OrdinalAxis
    from abtem.core.energy import energy2wavelength
    from abtem.detectors import SpectralAnnularDetector, SpectralSlitDetector

    dp = tds_diffraction_patterns

    # --- select the diffuse component from a stack of components ---
    for i, ax in enumerate(dp.ensemble_axes_metadata):
        if isinstance(ax, OrdinalAxis) and ax.label == "component":
            if "diffuse" not in ax.values:
                raise ValueError(
                    "tds_diffraction_patterns has a component axis without the "
                    f"'diffuse' component: {tuple(ax.values)}"
                )
            diffuse_idx = list(ax.values).index("diffuse")
            slicing = tuple(
                diffuse_idx if j == i else slice(None)
                for j in range(len(dp.ensemble_axes_metadata))
            )
            dp = dp[slicing]
            break
    else:
        # The total and elastic components contain the elastic (Bragg) intensity.
        component = dp.metadata.get("frozen_phonon_component")
        if component in ("total", "elastic"):
            raise ValueError(
                f"tds_diffraction_patterns is the {component!r} component, which "
                "contains the elastic (Bragg) intensity. Pass components='diffuse' "
                "(the default) to phonon_loss_diffraction_patterns."
            )

    # --- find the energy axis ---
    energy_axis_idx = None
    for i, ax in enumerate(dp.ensemble_axes_metadata):
        if isinstance(ax, EnergyLossAxis):
            energy_axis_idx = i
            break
    if energy_axis_idx is None:
        raise ValueError(
            "tds_diffraction_patterns must have an EnergyLossAxis in "
            "ensemble_axes_metadata.  Use phonon_loss_diffraction_patterns first."
        )

    energy_axis = dp.ensemble_axes_metadata[energy_axis_idx]
    e_values = np.array(energy_axis.values)

    # Guard against a mismatch between axis metadata and actual array size
    # (e.g. a frozen-phonon axis that was not fully collapsed).
    n_e_array = dp.array.shape[energy_axis_idx]
    n_e_axis = len(e_values)
    if n_e_array != n_e_axis:
        raise ValueError(
            f"EnergyLossAxis at position {energy_axis_idx} has {n_e_axis} values "
            f"but dp.array has size {n_e_array} along that axis.  "
            f"Make sure the input was produced by phonon_loss_diffraction_patterns "
            f"with all FrozenPhonons axes collapsed."
        )

    remaining_ensemble = [
        ax for i, ax in enumerate(dp.ensemble_axes_metadata) if i != energy_axis_idx
    ]

    # ---- SpectralSlitDetector: interpolated strip integration ----
    if isinstance(detector, SpectralSlitDetector):
        # interpolate_line works in the DP's internal coordinate system (Å⁻¹).
        # Convert mrad → Å⁻¹ using the electron wavelength.
        energy = dp.metadata.get("energy")
        if energy is None:
            raise ValueError(
                "DiffractionPatterns metadata must contain 'energy' [eV] for "
                "mrad → Å⁻¹ conversion in SpectralSlitDetector mode."
            )
        wavelength = energy2wavelength(energy)  # Å
        mrad_to_inv_ang = 1.0 / (wavelength * 1e3)

        offset_inv = (
            detector.offset[0] * mrad_to_inv_ang,
            detector.offset[1] * mrad_to_inv_ang,
        )
        q_min_inv = detector.q_min * mrad_to_inv_ang
        q_max_inv = detector.q_max * mrad_to_inv_ang
        width_inv = detector.width * mrad_to_inv_ang
        sampling_inv = min(dp.sampling)

        cos_a, sin_a = cos_sin_deg(detector.angle)

        # Sample directly from q_min to q_max along the slit direction.
        # For q_min=0 this naturally includes q=0 as the first point.
        N = max(2, int(round((q_max_inv - q_min_inv) / sampling_inv)) + 1)

        start_inv = (offset_inv[0] + q_min_inv * cos_a, offset_inv[1] + q_min_inv * sin_a)
        end_inv = (offset_inv[0] + q_max_inv * cos_a, offset_inv[1] + q_max_inv * sin_a)

        # A fragmented energy axis (e.g. one chunk per energy value, as
        # EnergyResolvedAtomsEnsemble produces by default, or as
        # _thermal_weight_tds's concatenate leaves it) causes dask's
        # interpolate_line + the q-binning reshape below to compute an
        # incorrect result size. Consolidate it into a single chunk first.
        dp_for_interp = dp.rechunk({energy_axis_idx: -1}) if dp.is_lazy else dp

        line_profiles = dp_for_interp.interpolate_line(
            start=start_inv,
            end=end_inv,
            gpts=N,
            width=width_inv,
            endpoint=True,
            order=1,  # linear interp — cubic splines ring around sharp peaks
        )

        # interpolate_line with width>0 returns the AVERAGE across the
        # perpendicular direction.  Convert to a SUM over pixels to be
        # consistent with the annular detector path (which sums all pixels
        # inside the mask): each sample stands for the area of the strip cell
        # around it, line_step (along the N line samples, endpoint included)
        # times width_inv (across, the whole slit), divided by the pixel area,
        # whatever number of samples the average takes across.  A slit of width
        # 0 is a line cut, weighted as a strip min(sampling) wide (one pixel
        # row for square pixels): a special case, not the limit of small widths.
        line_step = (q_max_inv - q_min_inv) / (N - 1)
        pixel_area = dp.sampling[0] * dp.sampling[1]
        strip_width_inv = width_inv if width_inv > 0 else sampling_inv
        samples_to_sum = line_step * strip_width_inv / pixel_area

        # energy dim is at energy_axis_idx; move it last → (...other, n_q, n_E)
        xp = get_array_module(line_profiles.array)
        moveaxis = _array_module_fn(line_profiles.array, xp, "moveaxis")
        spectrum_array = moveaxis(
            line_profiles.array * samples_to_sum, energy_axis_idx, -1
        )
        q_values_fine = np.linspace(detector.q_min, detector.q_max, N)

        # Optionally bin along q to reduce the number of points
        if detector.q_sampling is not None:
            q_sampling_mrad = detector.q_sampling
            native_step = (detector.q_max - detector.q_min) / max(N - 1, 1)
            bin_size = max(1, int(round(q_sampling_mrad / native_step)))
            n_q_fine = spectrum_array.shape[-2]
            n_q_binned = n_q_fine // bin_size
            # Trim to a multiple of bin_size, then reshape and sum
            trimmed = spectrum_array[..., : n_q_binned * bin_size, :]
            new_shape = trimmed.shape[:-2] + (n_q_binned, bin_size, trimmed.shape[-1])
            spectrum_array = trimmed.reshape(new_shape).sum(axis=-2)
            # Bin centres for q_values
            q_trimmed = q_values_fine[: n_q_binned * bin_size]
            q_values = q_trimmed.reshape(n_q_binned, bin_size).mean(axis=1)
        else:
            q_values = q_values_fine

    # ---- SpectralAnnularDetector: offset-disk sweep ----
    elif isinstance(detector, SpectralAnnularDetector):
        outer = detector.outer
        q_max = detector.q_max if detector.q_max is not None else min(dp.max_angles)
        q_step = detector.q_sampling if detector.q_sampling is not None else outer
        n_steps = max(2, round((q_max - detector.q_min) / q_step) + 1)
        q_values = np.linspace(detector.q_min, q_max, n_steps)

        cos_a, sin_a = cos_sin_deg(detector.sweep_angle)

        xp = get_array_module(dp.array)
        gpts = dp.shape[-2:]
        sampling = dp.angular_sampling

        # The spatial-frequency grid is the same for every q-step (only the
        # offset/roll differs), so compute it once rather than inside the
        # per-q loop below.
        k2 = _spatial_frequency_squared(gpts, sampling, xp)

        # Build all masks at once and stack: (n_q, gy, gx)
        masks = xp.stack(
            [
                _annular_detector_mask(
                    gpts=gpts,
                    sampling=sampling,
                    inner=0.0,
                    outer=outer,
                    offset=(float(q * cos_a), float(q * sin_a)),
                    fftshift=dp.fftshift,
                    xp=xp,
                    k2=k2,
                )
                for q in q_values
            ],
            axis=0,
        )

        # Single batched contraction: (...ens, gy, gx) × (n_q, gy, gx) → (...ens, n_q)
        tensordot = _array_module_fn(dp.array, xp, "tensordot")
        # dask (as of 2025.11.0) silently computes the wrong result for
        # da.tensordot with negative axis indices -- declared shape is
        # correct but the actual data is not. Positive indices are
        # unaffected and work identically for numpy/cupy's own tensordot,
        # so always use them here rather than only when routed through dask.
        dp_axes = (dp.array.ndim - 2, dp.array.ndim - 1)
        mask_axes = (masks.ndim - 2, masks.ndim - 1)
        spectrum_array = tensordot(dp.array, masks, axes=(dp_axes, mask_axes))
        moveaxis = _array_module_fn(spectrum_array, xp, "moveaxis")
        spectrum_array = moveaxis(spectrum_array, energy_axis_idx, -1)  # (...ens, n_q, n_E)

    else:
        raise TypeError(
            f"detector must be a SpectralAnnularDetector or SpectralSlitDetector, "
            f"got {type(detector).__name__}"
        )

    # Validate: last two dims must be (n_q, n_e)
    expected_tail = (len(q_values), len(e_values))
    if spectrum_array.shape[-2:] != expected_tail:
        raise RuntimeError(
            f"momentum_resolved_spectrum internal error: spectrum_array.shape="
            f"{spectrum_array.shape} but expected last two dims {expected_tail} "
            f"(n_q={len(q_values)}, n_e={len(e_values)}).  "
            f"dp.array.shape={dp.array.shape}, energy_axis_idx={energy_axis_idx}"
        )

    return MomentumResolvedSpectrum(
        array=spectrum_array,
        q_values=q_values,
        e_values=e_values,
        ensemble_axes_metadata=remaining_ensemble or None,
        metadata={"label": "intensity", "units": "arb. unit"},
    )
