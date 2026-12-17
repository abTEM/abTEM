"""Module for running the multislice algorithm."""

from __future__ import annotations

import copy
import warnings
import weakref
from bisect import bisect_left
from collections import OrderedDict
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any, Callable, Literal, Optional, TypeGuard, cast

import numpy as np
from ase import Atoms

from abtem.antialias import AntialiasAperture, antialias_aperture
from abtem.core import config
from abtem.core.axes import AxisMetadata
from abtem.core.backend import emulates_float64, get_array_module
from abtem.core.chunks import Chunks, ValidatedChunks, validate_chunks
from abtem.core.complex import abs2, complex_exponential
from abtem.core.diagnostics import TqdmWrapper
from abtem.core.energy import energy2wavelength
from abtem.core.ensemble import (
    _wrap_with_array,
    shared_constant_arg,
    unpack_blockwise_args,
)
from abtem.core.fft import CachedFFTWConvolution, fft2_convolve
from abtem.core.grid import spatial_frequencies
from abtem.core.utils import (
    _stacklevel_outside_package,
    expand_dims_to_broadcast,
    get_dtype,
)
from abtem.detectors import BaseDetector, WavesDetector, validate_detectors
from abtem._exact_root import _exact_root_step, _member_tilts
from abtem.finite_difference import LaplaceOperator
from abtem.finite_difference import multislice_step as realspace_multislice_step
from abtem.inelastic.core_loss import (
    TransitionPotential,
    TransitionPotentialArray,
    _resolve_scattering_sites,
    _SitesPerConfiguration,
)
from abtem.inelastic.plasmons import _update_plasmon_axes
from abtem.measurements import BaseMeasurements
from abtem.potentials.iam import (
    BasePotential,
    PotentialArray,
    TransmissionFunction,
    validate_potential,
)
from abtem.slicing import SliceIndexedAtoms
from abtem.tilt import _get_tilt_axes
from abtem.transform import WavesTransform

if TYPE_CHECKING:
    from abtem.waves import Waves


def _free_space_propagator_array(
    thickness: float,
    gpts: tuple[int, int],
    sampling: tuple[float, float],
    energy: float,
    device: str,
    order: Literal[1, 2, "exact"] = "exact",
):

    xp = get_array_module(device)
    wavelength = energy2wavelength(energy)

    kx, ky = spatial_frequencies(gpts, sampling, xp=xp)
    kx, ky = kx[:, None], ky[None]
    k2 = kx**2 + ky**2

    # Split into propagating and evanescent waves
    x = wavelength**2 * k2
    propagating = x <= 1.0
    evanescent = x > 1.0

    if order == "exact":
        phase = xp.empty_like(x, dtype=get_dtype(complex=True))

        x_prop = x[propagating]
        x_evan = x[evanescent]

        # Evaluate √(1-x) - 1 numerically stable as - x /(√(1-x) + 1)
        phase[propagating] = (2.0 * np.pi * thickness / wavelength) * (
            -x_prop / (xp.sqrt(1.0 - x_prop) + 1.0)
        )
        # Evaluate imaginary part of √(1-x) as i √(x-1), which decays with the
        # thickness for either sign of it, so that the propagator of a negative
        # thickness is the adjoint of that of the positive one, not an inverse that
        # grows without bound for the evanescent waves.
        phase[evanescent] = (2.0 * np.pi / wavelength) * (
            1.0j * abs(thickness) * xp.sqrt(x_evan - 1.0) - thickness
        )

        f = complex_exponential(phase)

    else:
        exact = xp.sqrt(1.0 - x[propagating])

        f = complex_exponential(-k2 * np.pi * thickness * wavelength)

        if order == 1:
            approx = 1.0 - x[propagating] / 2.0
        elif order == 2:
            f = f * complex_exponential(
                (-np.pi * thickness * wavelength**3) / 4.0 * k2**2
            )
            approx = 1.0 - x[propagating] / 2.0 - x[propagating] ** 2 / 8.0
        else:
            raise ValueError(
                """
                Only order 1, 2, and 'exact' are supported in Fourier space.
                For higher orders, use the realspace multislice instead.
                """
            )

        phase_error = (2.0 * np.pi * thickness / wavelength) * xp.abs(exact - approx)

        aperture = antialias_aperture(
            gpts,
            sampling,
            get_array_module(device),
        )[propagating]

        max_phase_error = float((phase_error * aperture).max())

        if max_phase_error > 1e-2:
            warnings.warn(
                f"Maximum propagator phase error is "
                f"{max_phase_error:.3e} rad. "
                f"Consider using order='exact'."
            )

    return f


def _tilted_exact_free_space_propagator_array(
    thickness: float,
    gpts: tuple[int, int],
    sampling: tuple[float, float],
    energy: float,
    tilt: np.ndarray,
    device: str,
) -> np.ndarray:
    """Exact (non-paraxial) propagator in the frame co-moving with tilted beams.

    A beam tilted by (theta_x, theta_y) travels along (tan theta_x, tan theta_y, 1),
    so its transverse and longitudinal wave numbers are k_t = K (tan theta_x,
    tan theta_y) / N and k_zt = K / N, with N = sqrt(1 + tan^2 theta_x +
    tan^2 theta_y) and K = 1 / lambda. Its wave is stored without the carrier
    exp(2 pi i (k_t . r + k_zt z)), so the stored component k is the plane wave
    k + k_t, which advances by

        exp(2 pi i dz [sqrt(K^2 - |k + k_t|^2) - k_zt])

    and is evanescent where |k + k_t| > K. To first order in k this is the
    translation exp(-2 pi i dz k . tan(theta)) of the paraxial tilt model.

    Parameters
    ----------
    thickness : float
        Distance to propagate [Å].
    gpts : two int
        Number of grid points.
    sampling : two float
        Real-space sampling [Å].
    energy : float
        Electron energy [eV].
    tilt : np.ndarray
        Tilts [mrad] of shape (n, 2).
    device : str
        Device of the returned array.

    Returns
    -------
    np.ndarray
        Propagators of shape (n, *gpts).
    """
    xp = get_array_module(device)
    complex_dtype = get_dtype(complex=True)
    K = 1 / energy2wavelength(energy)

    real_dtype = get_dtype(complex=False)
    tan = np.tan(np.asarray(tilt).reshape(-1, 2) / 1e3)
    norm = np.sqrt(1.0 + (tan**2).sum(-1))
    ktx = xp.asarray(K * tan[:, 0] / norm, dtype=real_dtype)[:, None, None]
    kty = xp.asarray(K * tan[:, 1] / norm, dtype=real_dtype)[:, None, None]
    kzt = xp.asarray(K / norm, dtype=real_dtype)[:, None, None]

    kx, ky = spatial_frequencies(gpts, sampling, xp=xp)
    kx, ky = kx[None, :, None], ky[None, None]

    # sqrt(a) - sqrt(b) = (a - b) / (sqrt(a) + sqrt(b)), with a - b = -(|k + k_t|^2
    # - |k_t|^2), is stable for small k; the principal branch of the complex root
    # makes the evanescent components decay
    dk2 = kx * (kx + 2 * ktx) + ky * (ky + 2 * kty)
    kz = xp.sqrt((K**2 - (kx + ktx) ** 2 - (ky + kty) ** 2).astype(complex_dtype))
    q = dk2 / (kz + kzt)
    # The evanescent components decay with the thickness for either sign of it, so that
    # a negative thickness gives the adjoint of the propagator of the positive one.
    phase = -(2.0 * np.pi) * (thickness * q.real + 1.0j * abs(thickness) * q.imag)

    return complex_exponential(phase.astype(complex_dtype))


def _apply_tilt_to_free_space_propagator_array(
    array: np.ndarray,
    sampling: tuple[float, float],
    thickness: float,
    tilt: tuple[float, float] | tuple[tuple[float, float], ...] | np.ndarray,
):
    xp = get_array_module(array)
    tilt = cast(np.ndarray, xp.array(tilt))

    squeeze = False
    if tilt.shape == (2,):
        squeeze = True
        tilt = tilt[None]

    kx, ky = spatial_frequencies(array.shape[-2:], sampling, xp=xp)
    kx, ky = kx[None, :, None], ky[None, None]

    tilt = complex_exponential(
        -kx * xp.tan(tilt[:, 0, None, None] / 1e3) * thickness * 2 * np.pi
    ) * complex_exponential(
        -ky * xp.tan(tilt[:, 1, None, None] / 1e3) * thickness * 2 * np.pi
    )

    tilt, array = expand_dims_to_broadcast(tilt, array, match_dims=((-2, -1), (-2, -1)))

    array = tilt * array

    if squeeze:
        array = array[0]

    return array


def _apply_tilt_of_waves(array: np.ndarray, waves: Waves, thickness: float):
    """Multiply a Fourier-space array by the translation of the beams of ``waves`` by
    ``tan(tilt) * thickness``, for the base tilt and every tilt axis. The array gets
    the ensemble axes of the tilts; without tilt it is returned as it is."""
    if waves.base_tilt != (0.0, 0.0):
        array = _apply_tilt_to_free_space_propagator_array(
            array,
            sampling=waves._valid_sampling,
            thickness=thickness,
            tilt=waves.base_tilt,
        )

    xp = get_array_module(waves.device)

    tilt_axes = _get_tilt_axes(waves)
    if not tilt_axes:
        return array

    for axis in reversed(waves.ensemble_axes_metadata):
        if hasattr(axis, "tilt"):
            tilt = xp.asarray(axis.tilt)
            array = _apply_tilt_to_free_space_propagator_array(
                array,
                sampling=waves._valid_sampling,
                tilt=tilt,
                thickness=thickness,
            )

        else:
            array = array[..., None, :, :]

    return array


def _translate_tilted_waves(waves: Waves, thickness: float) -> Waves:
    """Translate the beams of tilted ``waves`` by ``tan(tilt) * thickness``, the
    tilt of the paraxial propagator (orders 1 and 2), for algorithms that do not
    apply it in a propagator. Untilted waves are returned as they are."""
    if waves.base_tilt == (0.0, 0.0) and not _get_tilt_axes(waves):
        return waves

    xp = get_array_module(waves.device)
    ones = xp.ones(waves._valid_gpts, dtype=get_dtype(complex=True))
    factor = _apply_tilt_of_waves(ones, waves, thickness)
    waves._array = fft2_convolve(waves._array, factor, overwrite_x=True)
    return waves


class FreeSpacePropagator:
    """
    Propagates wave functions through free space, in Fourier space.

    With ``order="exact"`` (the angular spectrum method) every plane-wave component
    advances with its exact longitudinal wave number, also for tilted beams, whose
    components are the plane waves k + k_t. ``order=1`` is the Fresnel (paraxial)
    approximation and ``order=2`` adds the next term of its expansion; both apply
    tilt as a translation.

    Formerly ``FresnelPropagator``, a name that is deprecated.
    """

    def __init__(self):
        self._array = None
        self._key = None
        self._cached_fftw_convolution = CachedFFTWConvolution()

    def get_array(
        self,
        waves: Waves,
        thickness: float,
        order: Literal[1, 2, "exact"] = "exact",
    ) -> np.ndarray:
        """
        Get the free-space propagator as an array for the given wave functions and
        thickness.

        Parameters
        ----------
        waves : Waves
            The wave functions to propagate.
        thickness : float
            Distance in free space to propagate [Å].

        Returns
        -------
        array : numpy.ndarray
            The free-space propagator as an array.
        """
        key: tuple[Any, ...] = (
            waves._valid_gpts,
            waves._valid_sampling,
            thickness,
            waves.base_tilt,
            waves._valid_energy,
            waves.device,
        )

        tilt_axes_metadata = _get_tilt_axes(waves)
        if len(tilt_axes_metadata) > 0:
            key = key + copy.deepcopy(tilt_axes_metadata)

        if key == self._key:
            return self._array

        self._array = self._calculate_array(waves, thickness, order=order)
        self._key = key

        return self._array

    @staticmethod
    def _calculate_array(
        waves: Waves,
        thickness: float,
        order: Literal[1, 2, "exact"] = "exact",
    ) -> np.ndarray:
        tilted = waves.base_tilt != (0.0, 0.0) or bool(_get_tilt_axes(waves))
        if order == "exact" and tilted:
            return FreeSpacePropagator._calculate_tilted_exact_array(waves, thickness)

        array = _free_space_propagator_array(
            thickness=thickness,
            gpts=waves._valid_gpts,
            sampling=waves._valid_sampling,
            energy=waves._valid_energy,
            device=waves.device,
            order=order,
        )

        array *= antialias_aperture(
            waves._valid_gpts,
            waves._valid_sampling,
            get_array_module(waves.device),
        )

        return _apply_tilt_of_waves(array, waves, thickness)

    @staticmethod
    def _calculate_tilted_exact_array(waves: Waves, thickness: float) -> np.ndarray:
        # The exact kernel is not a product of per-axis factors, so it is built from
        # the total tilt of every ensemble member: the base tilt plus the values of
        # each tilt axis [mrad], broadcast over the ensemble axes in their order
        # (other ensemble axes get length 1, as in the paraxial branch).
        tilt = np.asarray(waves.base_tilt)
        tilt_axes = _get_tilt_axes(waves)
        if tilt_axes:
            ensemble_axes = waves.ensemble_axes_metadata
            n = len(ensemble_axes)
            tilt = tilt.reshape((1,) * n + (2,))
            for i, axis in enumerate(ensemble_axes):
                if hasattr(axis, "tilt"):
                    values = np.asarray(axis.tilt).reshape(-1, 2)
                    shape = [1] * n + [2]
                    shape[i] = len(values)
                    tilt = tilt + values.reshape(shape)

        array = _tilted_exact_free_space_propagator_array(
            thickness=thickness,
            gpts=waves._valid_gpts,
            sampling=waves._valid_sampling,
            energy=waves._valid_energy,
            tilt=tilt.reshape(-1, 2),
            device=waves.device,
        )
        array *= antialias_aperture(
            waves._valid_gpts,
            waves._valid_sampling,
            get_array_module(waves.device),
        )
        return array.reshape(tilt.shape[:-1] + array.shape[-2:])

    def propagate(
        self,
        waves: Waves,
        thickness: float,
        in_place: bool = False,
        order: Literal[1, 2, "exact"] = "exact",
    ) -> Waves:
        """
        Propagate wave functions through free space.

        Parameters
        ----------
        waves : Waves
            The wave functions to propagate.
        thickness : float
            Distance in free space to propagate.
        in_place : bool
            If True, the waves are overwritten.

        Returns
        -------
        propagated_wave_functions : Waves
            Propagated wave functions.
        """
        kernel = self.get_array(waves, thickness, order=order)
        if (config.get("fft") == "fftw") and isinstance(waves._array, np.ndarray):
            array = self._cached_fftw_convolution(
                waves._array, kernel, overwrite_x=in_place
            )
        else:
            array = fft2_convolve(waves._array, kernel, overwrite_x=in_place)

        if in_place:
            waves._array = array
        else:
            kwargs = waves._copy_kwargs(exclude=("array",))
            waves = waves.__class__(array, **kwargs)

        return waves


#: Names renamed since the exact order is not a Fresnel propagator, and their new
#: names; the old ones resolve, with a warning, for one release. They are left
#: out of dir(), so that introspecting the module does not warn.
_RENAMED = {
    "FresnelPropagator": "FreeSpacePropagator",
    "_fresnel_propagator_array": "_free_space_propagator_array",
    "_tilted_exact_fresnel_propagator_array": (
        "_tilted_exact_free_space_propagator_array"
    ),
    "_apply_tilt_to_fresnel_propagator_array": (
        "_apply_tilt_to_free_space_propagator_array"
    ),
}


def __getattr__(name: str):
    if name in _RENAMED:
        warnings.warn(
            f"{name} is deprecated and will be removed in a future release; use "
            f"{_RENAMED[name]}, the same object under its new name.",
            FutureWarning,
            stacklevel=2,
        )
        return globals()[_RENAMED[name]]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def allocate_measurement(
    waves: Waves,
    detector: BaseDetector,
    extra_ensemble_axes_shape: tuple[int, ...],
    extra_ensemble_axes_metadata: list[AxisMetadata],
) -> BaseMeasurements | Waves:
    """
    Allocate a measurement matching the given wave functions and detector.

    Parameters
    ----------
    waves : BaseWaves
        The wave functions to derive the allocated measurement from.
    detector : BaseDetector
        The detector to derive the allocated measurement from.
    extra_ensemble_axes_shape : tuple of int, optional
        The shape of additional ensemble axes not in the waves.
    extra_ensemble_axes_metadata : list of AxisMetadata
        The axes metadata of additional ensemble axes not in the waves.

    Returns
    -------
    allocated_measurement : BaseMeasurements or Waves
        The allocated measurement
    """
    xp = get_array_module(detector._out_meta(waves)[0])

    measurement_type = detector._out_type(waves)[0]

    axes_metadata = detector._out_axes_metadata(waves)[0]

    shape = detector._out_shape(waves)[0]

    if extra_ensemble_axes_shape is not None:
        shape_len = len(extra_ensemble_axes_shape)
        meta_len = len(extra_ensemble_axes_metadata)
        if shape_len != meta_len:
            raise ValueError(
                f"extra_ensemble_axes_shape length ({shape_len}) "
                f"!= extra_ensemble_axes_metadata length ({meta_len})"
            )
        shape = extra_ensemble_axes_shape + shape
        axes_metadata = extra_ensemble_axes_metadata + axes_metadata

    metadata = detector._out_metadata(waves)[0]

    array = xp.zeros(shape, dtype=detector._out_dtype(waves)[0])

    out_measurement = measurement_type.from_array_and_metadata(
        array=array, axes_metadata=axes_metadata, metadata=metadata
    )

    return out_measurement


def _potential_ensemble_shape_and_metadata(
    potential: BasePotential,
) -> tuple[tuple[int, ...], list[AxisMetadata]]:
    extra_ensemble_axes_shape = potential.ensemble_shape
    extra_ensemble_axes_metadata = potential.ensemble_axes_metadata

    if len(potential.exit_planes) > 1:
        extra_ensemble_axes_shape = (
            *extra_ensemble_axes_shape,
            len(potential.exit_planes),
        )
        extra_ensemble_axes_metadata = [
            *extra_ensemble_axes_metadata,
            potential._get_exit_planes_axes_metadata(),
        ]

    return extra_ensemble_axes_shape, extra_ensemble_axes_metadata


def allocate_multislice_measurements(
    waves: Waves,
    detectors: list[BaseDetector],
    extra_ensemble_axes_shape: tuple[int, ...],
    extra_ensemble_axes_metadata: list[AxisMetadata],
) -> list[BaseMeasurements | Waves]:
    """
    Allocate the multislice measurements that would be produced by detecting the given
    set of wave functions with the given set of detectors.

    Parameters
    ----------
    waves : Waves
        The waves to derive the allocated measurement from.
    detectors : list of BaseDetector
        The detectors to derive the allocated measurement from.
    extra_ensemble_axes_shape : tuple of int, optional
        The shape of additional ensemble axes not in the waves.
    extra_ensemble_axes_metadata : list of AxisMetadata
        The axes metadata of additional ensemble axes not in the waves.

    Returns
    -------
    allocated_measurements : list
        List of allocated to measurements.
    """

    measurements = []
    for detector in detectors:
        measurements.append(
            allocate_measurement(
                waves, detector, extra_ensemble_axes_shape, extra_ensemble_axes_metadata
            )
        )

    return measurements


def _device_of(potential) -> str | None:
    """The device a potential was made for, None when it does not say."""
    try:
        device = potential.device
    except Exception:  # noqa: BLE001 -- a potential without a device is no error
        return None
    return device if isinstance(device, str) else None


def _warn_multislice_stays_on_the_host(reason: str) -> None:
    """Say, once per reason, that double precision on Metal runs a multislice on
    the host: the result is the same float64, only not computed on the GPU."""
    from abtem.core.fft import _warn_once

    _warn_once(
        ("host multislice", reason),
        "Double precision on Metal runs this multislice on the host, not the GPU: "
        f"{reason}.",
    )


class _EmulatedDoubleMultislice:
    """The Fourier multislice of float64 waves on the Metal GPU, by double-float.

    The waves live on the device for as long as they are stepped and come back to
    the host only where something reads them (:meth:`sync`), so the host-to-device
    copies are paid once per run of steps, not once per slice. The transmission
    function is formed on the host in float64, and everything the slice loop adds
    (the antialiasing aperture, the free-space propagator) is uploaded from float64
    arrays, so the only approximation is the arithmetic of
    :mod:`abtem.core._double_float`.

    Waves that go through the same slices together, as the elastic wave and the
    batches of waves scattered from it in the core-loss multislice, share what is
    uploaded for the slices: :meth:`fork` makes the stepper of another batch.
    """

    # Device memory the transmission functions of the slices may take together.
    _TRANSMISSION_BYTES = 256 * 2**20

    def __init__(self, waves: Waves, propagator, antialias_aperture, order):
        from abtem.core import _double_float as double_float

        self._df = double_float
        self._propagator = propagator
        self._order = order
        self._antialias_aperture = antialias_aperture
        self._psi = double_float.from_numpy(waves._array)
        self._aperture = double_float.from_numpy(
            np.asarray(antialias_aperture.get_array(waves), dtype=np.float64)
        )
        self._propagators: dict = {}
        # Slices seen again (the tiles of a crystal, the slices the scattered
        # waves of every site batch revisit) keep their transmission function on
        # the device. Entries go with their slice (weak references), and the
        # oldest go when the device memory is spent.
        # Shared by the forks, so a dict that holds the byte count with them.
        self._cache: dict = {"entries": OrderedDict(), "bytes": 0}
        self._stale = False

    def fork(self, waves: Waves) -> "_EmulatedDoubleMultislice":
        """A stepper of other waves through the same slices, sharing the uploads."""
        other = object.__new__(_EmulatedDoubleMultislice)
        other.__dict__.update(self.__dict__)
        other._psi = self._df.from_numpy(waves._array)
        other._stale = False
        return other

    @staticmethod
    def unsupported_reason(
        waves: Waves, algorithm, return_backscattered: bool = False
    ) -> str | None:
        """Why this class cannot run ``waves`` through ``algorithm``, or None if it
        can. Then the multislice runs on the host, in the same float64."""
        from abtem.core import _double_float as double_float

        if not isinstance(algorithm, FourierMultislice):
            return "only the Fourier multislice runs on the GPU"
        if algorithm.conjugate or algorithm.transpose:
            return "the conjugate and transpose multislice do not run on the GPU"
        if return_backscattered:
            return "backscattered waves are not calculated on the GPU"
        if not (
            isinstance(waves._array, np.ndarray) and waves._array.dtype == np.complex128
        ):
            return "the waves are not a complex128 NumPy array on the host"
        try:
            double_float.check_transform(waves._array.shape)
        except ValueError:
            gpts = tuple(waves._array.shape[-2:])
            return (
                f"the grid {gpts[0]} x {gpts[1]} has a side the GPU's FFT cannot do "
                "(a prime factor above 7)"
            )
        return None

    def _propagator_array(self, waves: Waves, thickness: float):
        if thickness not in self._propagators:
            array = np.asarray(
                self._propagator.get_array(waves, thickness, order=self._order),
                dtype=np.complex128,
            )
            # One propagator per image of the batch at most (a tilt axis has one
            # for each tilt), and no more than the waves have.
            if np.broadcast_shapes(array.shape, waves._array.shape) != tuple(
                waves._array.shape
            ):
                raise NotImplementedError(
                    "torch.emulate-float64 supports propagators that broadcast "
                    f"over the waves, got shape {array.shape} for waves of shape "
                    f"{waves._array.shape}."
                )
            self._propagators[thickness] = self._df.from_numpy(array)
        return self._propagators[thickness]

    def _transmission(self, waves: Waves, potential_slice):
        """The transmission function of the slice on the device, as it multiplies
        the waves, and the thickness of the slice."""
        cache = self._cache
        entries = cache["entries"]
        key = (id(potential_slice), waves._valid_energy)
        entry = entries.get(key)
        if entry is not None and entry[0]() is potential_slice:
            entries.move_to_end(key)
            return entry[1], entry[2]

        df = self._df
        # As conventional_multislice_step: a transmission function is used as
        # given, one made here from a potential slice is band-limited.
        given = isinstance(potential_slice, TransmissionFunction)
        if given:
            transmission = potential_slice
        else:
            transmission = potential_slice.transmission_function(
                energy=waves._valid_energy
            )
        array = np.asarray(transmission.array)
        if array.shape != waves._array.shape[-2:] and array.shape[0] != 1:
            raise NotImplementedError(
                "torch.emulate-float64 supports a single potential configuration "
                f"per slice, got a transmission function of shape {array.shape}."
            )
        t = df.from_numpy(array.reshape(waves._array.shape[-2:]).astype(np.complex128))
        if not given:
            # Band-limit on the device, the aperture riding on the transform.
            t = df.fft2(df.fft2(t, post=self._aperture), inverse=True)
        thickness = transmission.slice_thickness[0]

        size = int(np.prod(t.shape)) * 16
        if size <= self._TRANSMISSION_BYTES:

            def forget(_, key=key):
                entry = entries.pop(key, None)
                if entry is not None:
                    cache["bytes"] -= entry[3]

            entries[key] = (weakref.ref(potential_slice, forget), t, thickness, size)
            cache["bytes"] += size
            while cache["bytes"] > self._TRANSMISSION_BYTES:
                _, oldest = entries.popitem(last=False)
                cache["bytes"] -= oldest[3]
        return t, thickness

    def step(self, waves: Waves, potential_slice) -> Waves:
        """Transmit through and propagate across one slice; ``waves`` itself is
        not updated until :meth:`sync`."""
        df = self._df
        t, thickness = self._transmission(waves, potential_slice)

        # The product with the transmission function and with the propagator ride
        # on the loads of the forward transform and on its stores.
        self._psi = df.fft2(
            self._psi, pre=t, post=self._propagator_array(waves, thickness)
        )
        self._psi = df.fft2(self._psi, inverse=True)
        self._stale = True
        return waves

    def sync(self, waves: Waves) -> Waves:
        """Bring the waves on the device back to the host."""
        if self._stale:
            waves._array = self._df.to_numpy(self._psi)
            self._stale = False
        return waves


def conventional_multislice_step(
    waves: Waves,
    potential_slice: PotentialArray | TransmissionFunction,
    propagator: FreeSpacePropagator,
    antialias_aperture: AntialiasAperture,
    conjugate: bool = False,
    transpose: bool = False,
    order: Literal[1, 2, "exact"] = "exact",
) -> Waves:
    """
    Calculate one step of the multislice algorithm for the given batch of wave functions
    through a given potential slice.

    Parameters
    ----------
    waves : Waves
        A batch of wave functions as a :class:`.Waves` object.
    potential_slice : PotentialArray or TransmissionFunction
        A potential slice as a :class:`.PotentialArray` or
        :class:`.TransmissionFunction`.
    propagator : FreeSpacePropagator, optional
        A free-space propagator matching the wave functions. The main reason for using
        this argument is to reuse a previously calculated propagator. If not provided a
        new propagator is created.
    antialias_aperture : AntialiasAperture, optional
        An antialias aperture type matching the wave functions. The main reason for
        using this argument is to reuse a previously calculated antialias aperture.
        If not provided a new antialias aperture is created.
    conjugate : bool, optional
        If True, use the conjugate of the transmission function (default is False).
    transpose : bool, optional
        If True, reverse the order of propagation and transmission (default is False).

    Returns
    -------
    forward_stepped_waves : Waves
        Wave functions propagated and transmitted through the potential slice.
    """
    if waves.device != potential_slice.device:
        potential_slice = potential_slice.copy_to_device(device=waves.device)

    if isinstance(potential_slice, TransmissionFunction):
        transmission_function = potential_slice

    else:
        transmission_function = potential_slice.transmission_function(
            energy=waves._valid_energy
        )
        transmission_function = antialias_aperture.bandlimit(
            transmission_function, in_place=True
        )

    thickness = transmission_function.slice_thickness[0]

    if conjugate:
        thickness = -thickness

    if transpose:
        waves = propagator.propagate(
            waves, thickness=thickness, in_place=True, order=order
        )
        waves = transmission_function.transmit(waves, conjugate=conjugate)
    else:
        waves = transmission_function.transmit(waves, conjugate=conjugate)
        waves = propagator.propagate(
            waves, thickness=thickness, in_place=True, order=order
        )

    return waves


def _update_measurements(
    waves: Waves,
    detectors: list[BaseDetector],
    measurements: list[BaseMeasurements | Waves],
    measurement_index: tuple[int, ...] = (0,),
    additive: bool = False,
) -> None:
    assert len(detectors) == len(measurements)

    # All detectors here see the same, not-yet-mutated ``waves`` -- share one
    # diffraction-pattern FFT across them (see Waves._share_diffraction_pattern_fft).
    with waves._share_diffraction_pattern_fft():
        for i, detector in enumerate(detectors):
            new_measurement = detector.detect(waves)

            if additive:
                measurements[i].array[measurement_index] += new_measurement.array
            else:
                measurements[i].array[measurement_index] = new_measurement.array
    return


def _validate_potential_ensemble_indices(
    potential_index: int | tuple[int, ...],
    exit_plane_index: int | slice | tuple[int | slice, ...],
    potential: BasePotential,
) -> tuple[int | slice, ...]:
    """Index into a measurement's leading potential-ensemble and exit-plane axes.

    The measurement is allocated with the potential's ensemble axes *before*
    the exit-plane axis (see ``_potential_ensemble_shape_and_metadata``), so
    both have to be indexed together; indexing the plane axis alone silently
    addresses the ensemble axis instead whenever the potential has one.

    ``exit_plane_index`` may be a ``slice`` for accumulations that contribute
    to every plane at or beyond a depth, as the single-channel core-loss
    driver does.
    """
    if not potential.ensemble_shape:
        potential_index = ()
    elif not isinstance(potential_index, tuple):
        potential_index = (potential_index,)

    # This whole family of defects was one caller passing too few leading
    # indices, so refuse that rather than silently letting the exit-plane part
    # land on an ensemble axis.
    if len(potential_index) != len(potential.ensemble_shape):
        raise ValueError(
            f"potential_index {potential_index!r} has "
            f"{len(potential_index)} entries for an ensemble of "
            f"{len(potential.ensemble_shape)} axes {potential.ensemble_shape!r}"
        )

    if len(potential.exit_planes) == 1:
        exit_plane_index = ()
    elif not isinstance(exit_plane_index, tuple):
        exit_plane_index = (exit_plane_index,)

    measurement_indices = potential_index + exit_plane_index

    return measurement_indices


def _generate_potential_configurations(potential):
    # generate_blocks() is called with its default chunks=1, which validates to
    # a size-1 chunk along every ensemble axis (see Ensemble.generate_blocks),
    # so potential_index from np.ndindex(shape) is already the full per-axis
    # index tuple. Re-unraveling it here previously scrambled the index for any
    # potential ensemble with more than one non-trivial axis (each element of
    # the tuple got treated as an independent flat index into the full shape).
    for potential_index, _, potential_configuration in potential.generate_blocks():
        potential_configuration = potential_configuration.item()

        yield potential_index, potential_configuration


def lookahead(iterable):
    """
    Generator that yields (current, next) items from an iterable.
    The last item is yielded as (last, None).
    """
    it = iter(iterable)
    try:
        current_item = next(it)
    except StopIteration:
        return

    for next_item in it:
        yield current_item, next_item
        current_item = next_item

    yield current_item, None


@dataclass(frozen=True)
class FourierMultislice:
    """
    Multislice algorithm computed fast in Fourier space.

    Parameters
    ----------
    order : int, optional
        Propagator order, one of 1, 2, or 'exact' (default 'exact'). With 'exact',
        tilted beams are propagated exactly as well; orders 1 and 2 apply the tilt as
        the paraxial translation by tan(theta) per unit depth.
    conjugate : bool, optional
        If True, use the conjugate of the transmission function (default is False)
    transpose : bool, optional
        If True, reverse the order of propagation and transmission (default is False)
    expansion_scope : str, optional
        Deprecated, and without effect: the Fourier multislice always takes the split
        step (``"propagator"``, the only value it takes). Stored as None.
    """

    order: Literal[1, 2, "exact"] = "exact"
    expansion_scope: Optional[str] = None
    conjugate: bool = False
    transpose: bool = False

    def __post_init__(self):
        if self.expansion_scope not in (None, "propagator"):
            raise ValueError(
                "FourierMultislice takes the split step only: expansion_scope must be "
                f"'propagator', got {self.expansion_scope!r}"
            )
        if self.expansion_scope is not None:
            warnings.warn(
                "FourierMultislice(expansion_scope=...) is deprecated, has no effect "
                "and will be removed in abTEM 1.2; leave it out.",
                FutureWarning,
                stacklevel=_stacklevel_outside_package(),
            )
        # None, as when it is left out: so the instances compare equal, and
        # dataclasses.replace passes on no argument to warn about
        object.__setattr__(self, "expansion_scope", None)


@dataclass(frozen=True)
class RealSpaceMultislice:
    """
    Multislice algorithm computed in real-space: the split step, with the propagator
    as a Taylor series of the finite-difference Laplacian.

    Parameters
    ----------
    order : int, optional
        Order of the series of the propagator (default 1).
    derivative_accuracy : int, optional
        Finite-difference accuracy for Laplace operator (default 6)
    max_terms: int, optional
        Max terms in exponent Taylor series expansion (default 80)
    tolerance: float, optional
        Amplitude below which the exponent Taylor series is truncated
        (default 1e-16). Raise it to stop the expansion early at the cost of
        accuracy; the series also stops at `max_terms` regardless.
    expansion_scope : {"propagator", "full"}, optional
        Deprecated. ``"full"`` expands the transmission operator too, with the
        backscatter correction of each slice (Eq. 10 in Micron 190 (2025) 103778):
        the series of the full operator, which diverges below about 5 keV and will be
        removed. The inverse wave number of the backscatter is the series of Eq. 13,
        which converges only for in-plane frequencies below 1/wavelength; above it the
        truncated series grows with the order. The antialiasing aperture passes such
        frequencies when the sampling is below about wavelength / 3.
        ``LanczosMultislice`` evaluates that operator exactly and keeps only the
        frequencies below 0.95/wavelength. The reflected wave needs vacuum slices
        around the specimen, see :class:`.BaseDetector`.
        The split step (``"propagator"``, or the argument left out) is stored as None.
    """

    order: int = 1
    expansion_scope: Optional[Literal["propagator", "full"]] = None
    derivative_accuracy: int = 6
    max_terms: int = 80
    tolerance: float = 1e-16

    def __post_init__(self):
        if self.expansion_scope not in (None, "propagator", "full"):
            raise ValueError(
                f"expansion_scope must be 'propagator' or 'full', got "
                f"{self.expansion_scope!r}"
            )
        if self.expansion_scope == "full":
            message = (
                "RealSpaceMultislice(expansion_scope='full'), the series of the full "
                "operator, is deprecated and will be removed in abTEM 1.2; "
                "LanczosMultislice evaluates the full operator exactly."
            )
        elif self.expansion_scope == "propagator":
            message = (
                "RealSpaceMultislice(expansion_scope=...) is deprecated and will be "
                "removed in abTEM 1.2; 'propagator' is what RealSpaceMultislice does, "
                "so leave it out."
            )
            # None, as when it is left out: so the instances compare equal, and
            # dataclasses.replace passes on no argument to warn about
            object.__setattr__(self, "expansion_scope", None)
        else:
            return
        warnings.warn(message, FutureWarning, stacklevel=_stacklevel_outside_package())


@dataclass(frozen=True)
class LanczosMultislice:
    """
    Multislice algorithm with the exact one-way root of the full operator,
    ``sqrt(k^2 + laplacian + 2 k sigma V) - k``, evaluated by a Lanczos iteration on
    the Fourier coefficients of the wave (where the Laplacian is exact), with the
    backscatter correction of every slice (Eq. 10 in Micron 190 (2025) 103778).

    The potential is inside the root, not a phase grating after it, and the wave
    backscattered at each slice is subtracted from the forward wave. Against an exact
    two-way solution with the same beams (graphene, MoS2 and SrTiO3), the beams at
    large angles are within 4.4 % from 1 to 5 keV and within 3.7 % at 10 keV, where
    the split step is up to 63 % off at 1 keV and the Taylor series of the operator
    diverges. Only the beams below ``propagating_cutoff / wavelength`` are kept; the
    grazing and evanescent beams beyond it, which couple to them, are left out.
    Detectors with ``reflected=True`` measure the reflected wave, which needs vacuum
    slices around the specimen (see :class:`.BaseDetector`). A tilted wave is
    propagated in the frame of its direction, as in ``FourierMultislice``.

    The potential per unit thickness enters the root, so the potential needs a finite
    projection (``projection="finite"``): with the infinite projection the result does
    not converge with the slice thickness, and the multislice warns. The iteration
    keeps a Krylov basis of up to ``max_iterations + 1`` waves for each wave, which
    the automatic ``max_batch`` allows for; on a CPU it takes about three times as
    long as ``FourierMultislice`` (graphene at 1 keV: 13.8 s against 4.4 s).

    Parameters
    ----------
    propagating_cutoff : float, optional
        Fraction of the wave number 1 / wavelength kept (default 0.95): beams beyond
        it, evanescent and grazing, are removed.
    tolerance : float, optional
        Change of the coefficients of the Lanczos iteration below which a function of
        the operator is converged (default 1e-8). The functions of the backscattered
        component, itself a correction of a few percent, are converged to at most
        1e-5.
    max_iterations : int, optional
        Maximum number of Lanczos iterations (default 60).
    """

    propagating_cutoff: float = 0.95
    tolerance: float = 1e-8
    max_iterations: int = 60

    def __post_init__(self):
        if not 0.0 < self.propagating_cutoff < 1.0:
            raise ValueError("propagating_cutoff must be between 0 and 1")
        if self.tolerance <= 0.0:
            raise ValueError("tolerance must be positive")
        if self.max_iterations < 2:
            raise ValueError("max_iterations must be at least 2")


def _projection_integrator(potential):
    """The integrator of `potential`, or of the unit that a `CrystalPotential` repeats
    (through any nesting); None for a potential without one, such as a built array."""
    while potential is not None:
        integrator = getattr(potential, "integrator", None)
        if integrator is not None:
            return integrator
        potential = getattr(potential, "potential_unit", None)
    return None


def _warn_if_infinite_projection(potential) -> None:
    """Warn that the full operator does not converge with the infinite projection."""
    from abtem.core.utils import _stacklevel_outside_package
    from abtem.integrals import ScatteringFactorProjectionIntegrals

    integrator = _projection_integrator(potential)
    if isinstance(integrator, ScatteringFactorProjectionIntegrals):
        warnings.warn(
            "the full operator needs the potential per unit thickness, but the "
            "infinite projection (the default) puts the whole projected potential of "
            "an atom in the slice that holds it, which grows as 1 / thickness when the "
            "slices get thinner, so the result does not converge. Build the potential "
            "with projection='finite'.",
            UserWarning,
            stacklevel=_stacklevel_outside_package(),
        )


def _uses_phase_scramble_mixing(potential) -> bool:
    """Whether `potential` yields phase-scrambled slices (see `CrystalPotential`)."""
    return getattr(potential, "_phase_scrambles", False)


def _total_intensity(waves: Waves):
    """The total intensity of every member of ``waves``."""
    xp = get_array_module(waves.device)
    return xp.sum(abs2(waves._array), axis=(-2, -1), keepdims=True)


def _rescale_total_intensity(waves: Waves, target) -> None:
    """Rescale every member of ``waves`` in place to the total intensity ``target``.

    The transmission functions of ``mixing="phase_scramble"`` are an average of
    the pool's transmission functions with random phases, so they are not unitary,
    and the intensity of the wave would decay geometrically with depth. Every step
    of the multislice is linear in the wave, so rescaling a member after a slice
    changes only its overall intensity, which is held at the incident one. Each
    member is rescaled by itself, as each is a separate measurement, such as one
    probe position.
    """
    xp = get_array_module(waves.device)
    total = xp.maximum(_total_intensity(waves), np.finfo(get_dtype()).tiny)
    waves._array = waves._array * xp.sqrt(target / total)


def _require_no_phase_scramble_mixing(potential, method: str) -> None:
    if _uses_phase_scramble_mixing(potential):
        raise NotImplementedError(
            f"mixing='phase_scramble' is not supported by {method}; it is "
            "supported by the multislice with FourierMultislice."
        )


def multislice_and_detect(
    waves: Waves,
    potential: BasePotential,
    detectors: Optional[list[BaseDetector]] = None,
    algorithm: (
        FourierMultislice | RealSpaceMultislice | LanczosMultislice
    ) = FourierMultislice(),
    return_backscattered: Optional[bool] = None,
    pbar: bool = False,
    potential_chunk_size: int | str = "auto",
    _return_backscattered: bool = False,
) -> BaseMeasurements | Waves | list[BaseMeasurements | Waves]:
    """
    Calculate the full multislice algorithm for the given batch of wave functions
    through a given potential, detecting at each of the exit planes specified in the
    potential.

    The potential is consumed in chunks of contiguous slices. For an unbuilt
    :class:`.Potential`, each chunk is eagerly computed into memory, the wave
    functions are propagated through those slices, and the chunk is discarded
    before the next one is built. This keeps peak memory bounded — previously,
    ``build()`` placed the entire slice dimension into a single dask chunk, so
    the full potential had to fit in memory (or VRAM) at once.

    On GPU, where dask uses a synchronous scheduler and the full dask chunk is
    materialized at once, this chunking is critical for simulations whose
    potential exceeds available VRAM.

    When the potential is already a pre-built :class:`.PotentialArray` (eager or
    dask-backed), the chunks are views into the existing array and the memory
    savings only apply if an unbuilt :class:`.Potential` is passed instead.

    Parameters
    ----------
    waves : Waves
        A batch of wave functions as a :class:`.Waves` object.
    potential : BasePotential
        A potential as :class:`.BasePotential` object. Pass an unbuilt
        :class:`.Potential` to benefit from memory-bounded slice chunking.
        A pre-built :class:`.PotentialArray` is also supported but its full
        data is already in memory, so chunking only controls iteration
        grouping.
    detectors : (list of) BaseDetector, optional
        A detector or a list of detectors defining how the wave functions should be
        converted to measurements after running the multislice algorithm. A detector
        with ``reflected=True`` measures the wave reflected at the entrance, once per
        potential configuration (it has no exit-plane axis); it needs an algorithm
        that reflects, and the backscattered wave of every slice is kept until the
        end of the pass.
    algorithm : FourierMultislice, RealSpaceMultislice or LanczosMultislice, optional
        Algorithm used for multislice operator (default is FourierMultislice()).
        Detectors with ``reflected=True`` need one that reflects:
        ``LanczosMultislice`` (or the deprecated
        ``RealSpaceMultislice(expansion_scope="full")``).
    return_backscattered : bool, optional
        Deprecated: use a detector with ``reflected=True``. If True, the backscattered
        waves at every exit plane go to the last detector, a ``WavesDetector``.
        Requires ``expansion_scope="full"`` and ``exit_planes=1``.
    pbar : bool, optional
        If True, display a progress bar.
    potential_chunk_size : int or str, optional
        Number of potential slices to eagerly build and hold in memory at once
        during propagation. ``"auto"`` (default) selects based on the configured
        memory budget (``dask.chunk-size`` / ``dask.chunk-size-gpu``). Can also
        be set globally via the ``potential.slice-chunk-size`` configuration key.

    """
    # MultisliceTransform has warned and passes _return_backscattered
    if return_backscattered is not None:
        _warn_return_backscattered()
        _return_backscattered = bool(return_backscattered)
    return_backscattered = _return_backscattered

    waves = waves.ensure_real_space()
    detectors = validate_detectors(detectors, allow_reflected=True)
    reflected = [detector.reflected for detector in detectors]
    if any(reflected):
        if not _reflects(algorithm):
            raise ValueError(_REFLECTED_DETECTORS_MESSAGE)
        if return_backscattered:
            raise ValueError(
                "give detectors with reflected=True or return_backscattered, not both"
            )
    waves = waves.copy()

    if return_backscattered:
        # the deprecated flag is only for the deprecated series of the full operator
        if not _is_full_expansion_scope(algorithm):
            raise ValueError(
                "Backscattering contributions require expansion_scope='full'; "
                "for LanczosMultislice use a detector with reflected=True."
            )
        # A slice's backscattered wave is kept only at an exit plane, and the
        # back-propagation sums the kept waves into the entrance plane.
        if tuple(potential.exit_planes) != tuple(range(-1, potential.num_slices)):
            raise ValueError(
                "Backscattering contributions require potential.exit_planes after "
                "every slice, starting with the entrance plane -1 (exit_planes=1)."
            )

        # moved to MultisliceTransform
        # detectors = list(detectors) + [WavesDetector()]

    if not isinstance(algorithm, FourierMultislice):
        # the mixed slices are transmission functions, which only the Fourier
        # step can apply
        _require_no_phase_scramble_mixing(potential, "RealSpaceMultislice")

    if isinstance(algorithm, FourierMultislice):
        antialias_aperture = AntialiasAperture()
        propagator = FreeSpacePropagator()

        def multislice_step(waves, potential_slice, next_slice=None):
            return conventional_multislice_step(
                waves,
                potential_slice=potential_slice,
                antialias_aperture=antialias_aperture,
                propagator=propagator,
                conjugate=algorithm.conjugate,
                transpose=algorithm.transpose,
                order=algorithm.order,
            )

    elif isinstance(algorithm, LanczosMultislice):
        _warn_if_infinite_projection(potential)

        # the operator has the tilt of the beams in it: no translation
        def multislice_step(waves, potential_slice, next_slice=None):
            return _exact_root_step(
                waves,
                potential_slice,
                next_slice,
                algorithm.propagating_cutoff,
                algorithm.tolerance,
                algorithm.max_iterations,
            )

    else:
        if _is_full_expansion_scope(algorithm):
            _warn_if_infinite_projection(potential)
        laplace_operator = LaplaceOperator(algorithm.derivative_accuracy)

        def multislice_step(waves, potential_slice, next_slice=None):
            result = realspace_multislice_step(
                waves,
                potential_slice=potential_slice,
                next_slice=next_slice,
                laplace=laplace_operator,
                tolerance=algorithm.tolerance,
                max_terms=algorithm.max_terms,
                order=algorithm.order,
                fully_corrected=algorithm.expansion_scope == "full",
            )
            # the stencil knows nothing of the tilt of the beams, which the Fourier
            # propagator applies as a translation
            if isinstance(result, tuple):
                _translate_tilted_waves(result[0], potential_slice.thickness)
            else:
                _translate_tilted_waves(result, potential_slice.thickness)
            return result

    (
        extra_ensemble_axes_shape,
        extra_ensemble_axes_metadata,
    ) = _potential_ensemble_shape_and_metadata(potential)

    if sum(extra_ensemble_axes_shape) == 1:
        measurements = None
    else:
        # a reflected wave has the potential's ensemble axes, but no exit planes
        measurements = [
            (
                allocate_measurement(
                    waves,
                    detector,
                    potential.ensemble_shape,
                    potential.ensemble_axes_metadata,
                )
                if detector.reflected
                else allocate_measurement(
                    waves,
                    detector,
                    extra_ensemble_axes_shape,
                    extra_ensemble_axes_metadata,
                )
            )
            for detector in detectors
        ]

    transmitted_detectors = [d for d, r in zip(detectors, reflected) if not r]
    reflected_detectors = [d for d, r in zip(detectors, reflected) if r]
    if measurements is not None:
        transmitted_measurements = [m for m, r in zip(measurements, reflected) if not r]
        reflected_measurements = [m for m, r in zip(measurements, reflected) if r]

    n_waves = np.prod(waves.shape[:-2])
    n_slices = n_waves * potential.num_slices * potential.num_configurations

    tqdm_pbar = TqdmWrapper(
        enabled=pbar, total=int(n_slices), leave=False, desc="multislice"
    )

    # Keep a pristine reference to the incoming batch. It is only ever read:
    # each potential configuration below works on its own copy, so no copy is
    # needed here -- copying would just hold a redundant duplicate of the
    # batch in memory for the whole loop (a full extra batch of VRAM on GPU).
    waves_input = waves

    emulate_float64 = emulates_float64(_device_of(potential))
    if emulate_float64:
        reason = _EmulatedDoubleMultislice.unsupported_reason(
            waves, algorithm, return_backscattered
        )
        if reason is None and _uses_phase_scramble_mixing(potential):
            reason = "phase-scrambled waves are rescaled on the host after every slice"
        if reason is not None:
            _warn_multislice_stays_on_the_host(reason)
            emulate_float64 = False

    for potential_index, potential_configuration in _generate_potential_configurations(
        potential
    ):
        # The incoming batch may be a task input shared with other tasks
        # (e.g. frozen-phonon configurations partitioned across tasks), so the
        # in-place multislice steps must operate on a copy.
        waves = waves_input.copy()
        exit_plane_index = 0

        emulated = (
            _EmulatedDoubleMultislice(
                waves, propagator, antialias_aperture, algorithm.order
            )
            if emulate_float64
            else None
        )

        # Handle entrance plane detection (before first slice)
        if potential.exit_planes[0] == -1:
            measurement_index = _validate_potential_ensemble_indices(
                potential_index, exit_plane_index, potential
            )

            if measurements is not None:
                _update_measurements(
                    waves,
                    transmitted_detectors,
                    transmitted_measurements,
                    measurement_index,
                )

            exit_plane_index += 1

        depth = 0.0
        # The slices of this configuration's forward pass and the waves they
        # backscatter, for the back-propagation of the backscattered waves.
        forward_slices = []
        backscattered = []

        phase_scramble = _uses_phase_scramble_mixing(potential_configuration)
        if phase_scramble:
            # the mixed transmission functions depend on the energy, which the
            # chunked slices are not given
            incident_intensity = _total_intensity(waves)
            potential_slices = potential_configuration.generate_slices(
                energy=waves._valid_energy
            )
        else:
            # One stream of slices across the chunks: the last slice of a chunk
            # looks ahead to the first slice of the next one, so only the exit
            # face is stepped without a next slice.
            potential_slices = (
                potential_slice
                for potential_chunk in potential_configuration.generate_chunked_slices(
                    chunk_size=potential_chunk_size
                )
                for potential_slice in potential_chunk.generate_slices()
            )

        for potential_slice, next_slice in lookahead(potential_slices):
            if emulated is not None:
                waves = emulated.step(waves, potential_slice)
            elif _reflects(algorithm):
                waves, backscatter_waves = multislice_step(
                    waves, potential_slice, next_slice=next_slice
                )
            else:
                waves = multislice_step(waves, potential_slice, next_slice=None)
            if phase_scramble:
                _rescale_total_intensity(waves, incident_intensity)
            tqdm_pbar.update_if_exists(int(n_waves))

            if return_backscattered or reflected_detectors:
                # a copy, so no view keeps the potential chunk alive
                forward_slices.append(potential_slice.copy())
            if reflected_detectors:
                backscattered.append(backscatter_waves)

            depth += potential_slice.axes_metadata[0].values[0]

            _update_plasmon_axes(waves, depth)

            if potential_slice.exit_planes:
                measurement_index = _validate_potential_ensemble_indices(
                    potential_index, exit_plane_index, potential
                )

                if emulated is not None:
                    emulated.sync(waves)

                if measurements is not None:
                    if return_backscattered:
                        _update_measurements(
                            waves,
                            detectors[:-1],
                            measurements[:-1],
                            measurement_index,
                        )
                        _update_measurements(
                            backscatter_waves,
                            detectors[-1:],
                            measurements[-1:],
                            measurement_index,
                        )
                    else:
                        _update_measurements(
                            waves,
                            transmitted_detectors,
                            transmitted_measurements,
                            measurement_index,
                        )
                exit_plane_index += 1

        if emulated is not None:
            emulated.sync(waves)

        if return_backscattered:
            _back_propagate_backscattered_waves(
                measurements[-1][  # type: ignore
                    _validate_potential_ensemble_indices(potential_index, (), potential)
                ],
                forward_slices,
                multislice_step,
                _reference_wave_numbers(waves_input),
            )

        if reflected_detectors:
            reflected_waves = _reflected_waves(
                backscattered,
                forward_slices,
                multislice_step,
                _reference_wave_numbers(waves_input),
            )
            del backscattered
            if measurements is not None:
                _update_measurements(
                    reflected_waves,
                    reflected_detectors,
                    reflected_measurements,
                    _validate_potential_ensemble_indices(
                        potential_index, (), potential
                    ),
                )

    # Handle final output if not using intermediate measurements
    if measurements is None:
        leading = (None,) * len(potential.ensemble_shape)
        with waves._share_diffraction_pattern_fft():
            measurements = [
                detector.detect(reflected_waves if r else waves)[leading]
                for detector, r in zip(detectors, reflected)
            ]

    tqdm_pbar.close_if_exists()

    return measurements


_REFLECTED_DETECTORS_MESSAGE = (
    "a detector with reflected=True needs an algorithm that reflects: "
    "LanczosMultislice (or the deprecated RealSpaceMultislice(expansion_scope='full'))"
)


def _warn_return_backscattered() -> None:
    warnings.warn(
        "return_backscattered is deprecated and will be removed in abTEM 1.2: add a "
        "detector with reflected=True, e.g. WavesDetector(reflected=True), which gives "
        "the wave reflected at the entrance without exit_planes=1.",
        FutureWarning,
        stacklevel=_stacklevel_outside_package(),
    )


def _reflects(algorithm) -> bool:
    """Whether a multislice algorithm makes a backscattered wave at every slice."""
    return isinstance(algorithm, LanczosMultislice) or _is_full_expansion_scope(
        algorithm
    )


def _with_round_trip_phase(waves: Waves, depth: float, reference_wave_number):
    """Multiply `waves`, backscattered at `depth` [Å], in place by the round-trip
    phase exp(2 i K depth) with which they leave the forward wave. `K` [rad/Å] is the
    wave number that the step takes out, k_z of each member for a tilted wave
    (`reference_wave_number`, as a number or per member; 2 pi / wavelength if None)."""
    xp = get_array_module(waves.device)
    if reference_wave_number is None:
        reference_wave_number = 2 * np.pi / waves.wavelength
    reference = np.asarray(reference_wave_number, dtype=float)[..., None, None]
    phase = np.exp(2j * reference * depth).astype(waves._array.dtype)
    waves._array *= xp.asarray(phase)
    return waves


def _reflected_waves(
    backscattered: list[Waves],
    forward_slices: list[BasePotential],
    multislice_step: Callable,
    reference_wave_number: Optional[float | np.ndarray] = None,
) -> Waves:
    """
    The wave reflected at the entrance: `backscattered[i]` is the component B psi
    (Eq. 7 in Micron 190 (2025) 103778) that slice `i` of `forward_slices`
    backscatters at its exit. The reflected wave has the carrier exp(-i K z), and its
    envelope obeys the forward step, so the reflection of every plane, with its
    round-trip phase, is added to those from below it and stepped through the slice
    above it (see `_with_round_trip_phase`). The reflection of an interface is -B, so
    the result is the negative of the sum of the components.
    """
    depths = np.cumsum([float(s.thickness) for s in forward_slices])
    reflected = None
    for i in range(len(forward_slices) - 1, -1, -1):
        contribution = _with_round_trip_phase(
            backscattered[i].copy(), depths[i], reference_wave_number
        )
        if reflected is not None:
            contribution._array += reflected._array
        reflected, _ = multislice_step(contribution, forward_slices[i], next_slice=None)
    reflected._array *= -1
    # a new dict: the metadata may be shared with the transmitted waves
    reflected._metadata = {**reflected.metadata, "reflected": True}
    return reflected


def _reference_wave_numbers(waves: Waves) -> np.ndarray:
    """The longitudinal wave number k_z = k / N [rad/Å] of every member of `waves`,
    with N = sqrt(1 + tan^2(tilt_x) + tan^2(tilt_y)) of its base tilt plus its tilt
    axes: the wave number that a step takes out of a wave along its direction."""
    tilts = _member_tilts(waves)
    tangent = np.tan(tilts / 1e3)
    return 2 * np.pi / waves.wavelength / np.sqrt(1 + np.sum(tangent**2, axis=-1))


def _back_propagate_backscattered_waves(
    backscattered_waves: Waves,
    forward_slices: list[BasePotential],
    multislice_step: Callable,
    reference_wave_number: Optional[float | np.ndarray] = None,
) -> Waves:
    """
    Carry the waves backscattered at every plane back towards the entrance, so that
    plane `i` holds the wave reflected by the slices below it (the deprecated
    ``return_backscattered``; see `_reflected_waves`).

    `backscattered_waves` are those of one configuration, with one exit plane after
    every slice and the entrance plane first, and `forward_slices` are the slices its
    forward pass used. The reflected wave has the carrier exp(-i K z), and its envelope
    obeys the forward step, so it is stepped through slice `i` from plane `i + 1` to
    plane `i`. A wave backscattered at depth z leaves the forward wave, of carrier
    exp(i K z), with the round-trip phase exp(2 i K z). `K` [rad/Å] is the wave number
    that the step takes out, k_z = k cos(theta) of each member for a tilted wave
    (`reference_wave_number`, as a number or per member; 2 pi / wavelength if None).

    The stored waves are the backscattered components B psi of Eq. 7 in Micron 190
    (2025) 103778, which are minus the reflected wave: the reflection of an interface
    is -B to first order.
    """
    depths = np.cumsum([0.0] + [float(s.thickness) for s in forward_slices])

    # nothing is reflected before the wave enters
    backscattered_waves[0]._array[:] = 0
    for j in range(1, len(depths)):
        _with_round_trip_phase(backscattered_waves[j], depths[j], reference_wave_number)

    for i in range(len(forward_slices) - 1, -1, -1):
        contribution, _ = multislice_step(
            backscattered_waves[i + 1].copy(), forward_slices[i], next_slice=None
        )
        backscattered_waves[i].array += contribution.array

    return backscattered_waves


_DETECTORS_ELASTIC_MESSAGE = (
    # Declared but never read: elastic detectors passed here were accepted in
    # silence and only the inelastic measurement came back, so a caller
    # expecting a simultaneous elastic image got a short list and no
    # explanation. Every other unsupported keyword reaching this function
    # through **multislice_func_kwargs raises TypeError; this one spelling
    # quietly absorbed the caller's intent. Say so until it is implemented.
    "detectors_elastic is not implemented: the core-loss multislice returns "
    "only the inelastic measurement. Run a separate Probe.scan() with the "
    "same scan and potential for the elastic image."
)


_FULL_OPERATOR_CORE_LOSS_MESSAGE = (
    "LanczosMultislice and RealSpaceMultislice(expansion_scope='full') are not "
    "supported by the core-loss multislice. Use FourierMultislice or "
    "RealSpaceMultislice()."
)


def _is_full_expansion_scope(algorithm) -> bool:
    return (
        isinstance(algorithm, RealSpaceMultislice)
        and algorithm.expansion_scope == "full"
    )


def transition_potential_multislice_and_detect(
    waves: Waves,
    potential: BasePotential,
    transition_potential: TransitionPotential | TransitionPotentialArray,
    detectors: Optional[list[BaseDetector]] = None,
    detectors_elastic: Optional[list[BaseDetector]] = None,
    double_channel: bool = True,
    threshold: float = 1.0,
    sites: Optional[SliceIndexedAtoms | Atoms] = None,
    algorithm: FourierMultislice | RealSpaceMultislice = FourierMultislice(),
    scatter_max_batch: int | str = 1,
    pbar: bool = False,
) -> list[BaseMeasurements | Waves] | BaseMeasurements | Waves:
    """
    Calculate the full multislice algorithm for the given batch of wave functions
    through a given potential, detecting at each of the exit planes specified in the
    potential.

    Parameters
    ----------
    waves : Waves
        A batch of wave functions as a :class:`.Waves` object.
    potential : BasePotential
        A potential as :class:`.BasePotential` object.
    detectors : (list of) BaseDetector, optional
        A detector or a list of detectors defining how the wave functions should be
        converted to measurements after running the multislice algorithm.
    algorithm: FourierMultislice or RealSpaceMultislice, optional
        Algorithm used for multislice operator (default is FourierMultislice()). A
        RealSpaceMultislice must take the split step (no ``expansion_scope="full"``).

    Returns
    -------
    measurements : :class:`.Waves` or tuple of :class:`.BaseMeasurements`
        Exit waves or detected measurements or lists of measurements.
    """

    if detectors_elastic:
        # Belt and braces: Waves.transition_potential_multislice refuses this
        # before a graph is built, but the driver is also a public entry point.
        raise NotImplementedError(_DETECTORS_ELASTIC_MESSAGE)

    if _reflects(algorithm):
        raise NotImplementedError(_FULL_OPERATOR_CORE_LOSS_MESSAGE)

    _require_no_phase_scramble_mixing(potential, "the core-loss multislice")

    def _update_loss_measurements(
        measurements, waves, detectors, potential, slice_index, potential_index
    ):
        if slice_index in potential.exit_planes:
            exit_plane_index = potential.exit_planes.index(slice_index)

            measurement_index = _validate_potential_ensemble_indices(
                potential_index, exit_plane_index, potential
            )

            # All detectors here see the same, not-yet-mutated ``waves`` at
            # this exit plane -- share one diffraction-pattern FFT across
            # them (see Waves._share_diffraction_pattern_fft). The block is
            # re-entered fresh each call, so a later call at a *different*
            # slice_index/depth (waves whose ``.array`` some in-place
            # multislice steps reuse across depths) never sees a value
            # computed for an earlier one.
            with waves._share_diffraction_pattern_fft():
                for i, detector in enumerate(detectors):
                    new_measurement = detector.detect(waves)
                    new_measurement = new_measurement.sum((0,))
                    measurements[i].array[measurement_index] += new_measurement.array

    waves = waves.ensure_real_space()

    if isinstance(algorithm, FourierMultislice):
        antialias_aperture = AntialiasAperture()
        propagator = FreeSpacePropagator()

        def multislice_step(waves, potential_slice):
            return conventional_multislice_step(
                waves,
                potential_slice=potential_slice,
                antialias_aperture=antialias_aperture,
                propagator=propagator,
                conjugate=algorithm.conjugate,
                transpose=algorithm.transpose,
                order=algorithm.order,
            )

    else:
        laplace_operator = LaplaceOperator(algorithm.derivative_accuracy)

        def multislice_step(waves, potential_slice):
            waves = realspace_multislice_step(
                waves,
                potential_slice=potential_slice,
                next_slice=None,
                laplace=laplace_operator,
                tolerance=algorithm.tolerance,
                max_terms=algorithm.max_terms,
                order=algorithm.order,
                fully_corrected=False,
            )
            return _translate_tilted_waves(waves, potential_slice.thickness)

    if detectors is None:
        detectors = [WavesDetector()]

    (
        extra_ensemble_axes_shape,
        extra_ensemble_axes_metadata,
    ) = _potential_ensemble_shape_and_metadata(potential)

    measurements = allocate_multislice_measurements(
        waves,
        detectors,
        extra_ensemble_axes_shape,
        extra_ensemble_axes_metadata,
    )

    # Arrives as one graph node shared by every task on this worker, so
    # match on a private view rather than mutating it. See _task_local.
    #
    # A built TransitionPotentialArray cannot be matched: build() bakes
    # self.energy into the array's form factors (k0, kn, the relativistic
    # mass correction, the interaction parameter), and its array shape is
    # fixed, so the match below can only change the private view's grid or
    # accelerator, never recompute the array to agree with them. Checking
    # first, while grid/accelerator still report what the array actually is,
    # catches both -- the grid case already failed with an opaque broadcast
    # ValueError inside scatter below; this gives it (and the previously
    # unguarded energy case) the same clear RuntimeError as the PRISM-EELS
    # driver's identical guard in abtem/inelastic/core_loss.py.
    if not isinstance(transition_potential, TransitionPotential):
        transition_potential.grid.check_match(waves)
        transition_potential.accelerator.check_match(waves)

    transition_potential = transition_potential._task_local(match_to=waves)

    if isinstance(transition_potential, TransitionPotential):
        transition_potential = transition_potential.build()

    transition_potential = transition_potential.copy_to_device(waves.device)

    # With sites=None, the sites of a frozen-phonon ensemble are resolved per
    # configuration: each configuration ionises its own displaced atoms, not
    # those of the first (abTEM issue #581).
    sites = _resolve_scattering_sites(potential, sites)

    if isinstance(sites, _SitesPerConfiguration):
        if sites.shape != tuple(potential.ensemble_shape):
            raise RuntimeError(
                f"scattering sites for an ensemble of shape {sites.shape} given "
                f"for a potential ensemble of shape {potential.ensemble_shape}"
            )
        all_sites = sites.configurations()
    else:
        all_sites = [sites]

    if not all(np.any(s.atoms.numbers == transition_potential.Z) for s in all_sites):
        raise RuntimeError(
            "No scattering sites matching transition potential for element"
            f"{transition_potential.Z}"
        )

    n_waves = np.prod(waves.shape[:-2])
    n_slices = n_waves * potential.num_slices * potential.num_configurations

    tqdm_pbar = TqdmWrapper(
        enabled=pbar, total=int(n_slices), leave=False, desc="multislice"
    )

    waves_input = waves.copy()

    emulate_float64 = emulates_float64(_device_of(potential))
    if emulate_float64:
        reason = _EmulatedDoubleMultislice.unsupported_reason(waves, algorithm)
        if reason is not None:
            _warn_multislice_stays_on_the_host(reason)
            emulate_float64 = False

    for (
        potential_index,
        potential_configuration,
    ) in _generate_potential_configurations(potential):
        waves = waves_input.copy()
        emulated = (
            _EmulatedDoubleMultislice(
                waves, propagator, antialias_aperture, algorithm.order
            )
            if emulate_float64
            else None
        )

        if isinstance(sites, _SitesPerConfiguration):
            configuration_sites = sites.configuration(potential_index)
        else:
            configuration_sites = sites

        # The entrance exit plane at t = 0 stays zero: no material has been
        # traversed, so no ionisation has happened. Detecting the incident
        # *elastic* wave here, as the elastic driver correctly does, wrote the
        # full unscattered intensity into the t = 0 bin of a core-loss
        # measurement. Measurements are allocated zeroed, so there is nothing
        # to do.

        # The double-channel inner multislice re-visits slices [scatter_index+1 …]
        # once per site batch; pre-building (and bandlimiting) the transmission
        # functions saves N_sites rebuilds per outer step in that case (for
        # FourierMultislice the cache short-circuits the rebuild inside
        # conventional_multislice_step, see iam.py:1300-1302). Single-channel
        # visits each slice exactly once, so caching is pure memory overhead and
        # we stream slices instead.
        if double_channel:
            if isinstance(algorithm, FourierMultislice):
                # Dedup transmissions across z-repetitions. CrystalPotential's
                # tile cache (iam.py CrystalPotential.generate_slices) yields the
                # *same* PotentialArray object for every z-repetition of a unit
                # slice in the no-frozen-phonon case, so id(slice_obj) collapses
                # to one entry per unique unit slice. The bandlimit FFT then
                # runs O(n_unique) times instead of O(n_outer), and the
                # transmission cache footprint drops by repetitions[2].
                # For SrTiO3 reps=(4,4,25): 50 transmissions -> 2 unique
                # (-24 MB cache, -48 bandlimit FFTs per configuration); a unit
                # with a finite projection also has the slices of its surfaces
                # (see CrystalPotential, correct_surfaces), which are unique.
                # The EELS driver reads exit_planes off ``potential`` globally,
                # never off the slice (compare standard_multislice_and_detect
                # at multislice.py:672), so sharing TransmissionFunction
                # instances across slice indices is safe here.
                # An id identifies an object only while the object lives: a
                # generator that yields a new slice every time (a frozen-phonon
                # mosaic, a Potential) frees each slice, and a later slice can
                # get its id and with it the wrong transmission function. Each
                # entry therefore keeps a weak reference to its slice and is used
                # only while that slice is the one looked up. A weak reference,
                # so that the cache holds no slice the generator has let go of.
                tx_dedup: dict[
                    int, tuple[weakref.ref[PotentialArray], TransmissionFunction]
                ] = {}
                slice_cache = []
                for slice_obj in potential_configuration.generate_slices():
                    key = id(slice_obj)
                    entry = tx_dedup.get(key)
                    if entry is not None and entry[0]() is slice_obj:
                        cached = entry[1]
                    else:
                        cached = antialias_aperture.bandlimit(
                            slice_obj.transmission_function(energy=waves._valid_energy),
                            in_place=False,
                        )
                        tx_dedup[key] = (weakref.ref(slice_obj), cached)
                    slice_cache.append(cached)
            else:
                slice_cache = list(potential_configuration.generate_slices())
            n_outer = len(slice_cache)
            outer_iter = enumerate(slice_cache)
        else:
            slice_cache = None
            n_outer = None
            outer_iter = enumerate(potential_configuration.generate_slices())

        depth = 0.0
        for scatter_index, potential_slice in outer_iter:
            if emulated is not None:
                waves = emulated.step(waves, potential_slice)
            else:
                waves = multislice_step(
                    waves,
                    potential_slice,
                )
            depth += potential_slice.axes_metadata[0].values[0]

            _update_plasmon_axes(waves, depth)

            sites_slice = configuration_sites.get_atoms_in_slices(
                scatter_index, atomic_number=transition_potential.Z
            )

            tqdm_pbar.update_if_exists(int(n_waves))

            if len(sites_slice) == 0:
                continue

            # The scattering reads the elastic wave on the host.
            if emulated is not None:
                emulated.sync(waves)

            # The overlap cut is ranked on the very waves the sites of this
            # slice scatter. A cut ranked once on the entrance wave and
            # applied at every depth drifted as the probe propagated: a
            # symmetry-tied group of sites at the cut fell below it together
            # (in one 1 A vacuum slice, threshold=0.1 kept 4.8% of the signal),
            # and as the probe spreads with depth it dropped ever more sites.
            absolute_threshold = transition_potential.absolute_threshold(
                waves, threshold=threshold
            )

            for (
                included_sites,
                scattered_waves,
            ) in transition_potential.generate_scattered_waves(
                waves,
                sites_slice,
                max_batch=scatter_max_batch,
                threshold=absolute_threshold,
            ):
                if len(scattered_waves) == 0:
                    continue

                if double_channel:
                    _update_loss_measurements(
                        measurements,
                        scattered_waves,
                        detectors,
                        potential,
                        scatter_index,
                        potential_index,
                    )

                    # Nothing left to propagate through on the final outer slice.
                    if scatter_index + 1 == n_outer:
                        continue

                    # The batch goes through the remaining slices on the device,
                    # and comes back to the host at the exit planes.
                    inner = (
                        emulated.fork(scattered_waves) if emulated is not None else None
                    )

                    for inner_offset, inner_potential_slice in enumerate(
                        slice_cache[scatter_index + 1 :]
                    ):
                        if inner is not None:
                            scattered_waves = inner.step(
                                scattered_waves, inner_potential_slice
                            )
                            slice_index = scatter_index + 1 + inner_offset
                            if slice_index in potential.exit_planes:
                                inner.sync(scattered_waves)
                        else:
                            scattered_waves = multislice_step(
                                scattered_waves,
                                inner_potential_slice,
                            )

                        _update_plasmon_axes(waves, depth)

                        _update_loss_measurements(
                            measurements,
                            scattered_waves,
                            detectors,
                            potential,
                            scatter_index + 1 + inner_offset,
                            potential_index,
                        )

                else:
                    exit_plane_index = bisect_left(potential.exit_planes, scatter_index)

                    # Single-channel ionisation at this depth contributes to
                    # every exit plane at or beyond it, hence a slice over the
                    # plane axis. The potential's ensemble axes come first in
                    # the measurement, so they must be indexed as well -- the
                    # double-channel branch above gets this right by going
                    # through _update_loss_measurements. Indexing the plane
                    # axis alone meant that with a single exit plane the index
                    # was empty and every configuration's contribution was
                    # broadcast across all configurations (giving num_configs
                    # times the correct result), while with several exit planes
                    # the plane slice landed on the configuration axis and
                    # dropped the contribution entirely (giving zeros).
                    measurement_indices = _validate_potential_ensemble_indices(
                        potential_index,
                        slice(exit_plane_index, len(potential.exit_planes)),
                        potential,
                    )
                    # Only the slice entries survive the indexing and need
                    # broadcasting; integer ensemble indices drop their axis.
                    n_slice_axes = sum(
                        isinstance(i, slice) for i in measurement_indices
                    )

                    # All detectors here see the same, not-yet-mutated
                    # ``scattered_waves`` -- share one diffraction-pattern
                    # FFT across them (see Waves._share_diffraction_pattern_fft).
                    with scattered_waves._share_diffraction_pattern_fft():
                        for i, detector in enumerate(detectors):
                            new_measurement = detector.detect(scattered_waves).sum(
                                (0,)
                            )
                            # Only the plane axis is a slice and so survives
                            # the indexing; the ensemble axes are integers and
                            # are dropped, so broadcast over the plane axis
                            # alone.
                            measurements[i].array[measurement_indices] += (
                                new_measurement.array[(None,) * n_slice_axes]
                            )

    tqdm_pbar.close_if_exists()

    return measurements


def is_waves_base_measurements_or_list(
    value: Any,
) -> TypeGuard["Waves | BaseMeasurements | list[Waves | BaseMeasurements]"]:
    waves_class_name = "Waves"
    base_measurements_class_name = "BaseMeasurements"
    waves_module_name = "abtem.waves"
    base_measurements_module_name = "abtem.measurements"

    def is_instance_of_waves_or_base_measurements(obj: Any) -> bool:
        return (
            obj.__class__.__name__ == waves_class_name
            and obj.__class__.__module__ == waves_module_name
        ) or (
            obj.__class__.__name__ == base_measurements_class_name
            and obj.__class__.__module__ == base_measurements_module_name
        )

    if is_instance_of_waves_or_base_measurements(value):
        return True
    if isinstance(value, list) and all(
        is_instance_of_waves_or_base_measurements(item) for item in value
    ):
        return True
    return False


# Keyword arguments of a multislice function that are shipped as their own
# graph node rather than baked into every task's partial. Listing a name here
# is the whole opt-in: _partition_args appends it, _from_partitioned_args
# leaves it out of the partial, and the member function restores it.
#
# The value must be an ordinary object (abTEM's potentials, transition
# potentials, Atoms). A bare numpy array or scalar is not suitable: the
# blockwise machinery unwraps zero-dimensional object arrays by calling
# .item(), which such a payload would answer itself.
_GRAPH_NODE_KWARGS = ("transition_potential",)


class MultisliceTransform(WavesTransform[BaseMeasurements]):
    """
    Transformation applying the multislice algorithm to wave functions, producing new
    wave functions or measurements.

    Parameters
    ----------
    potential : BasePotential
        A potential as :class:`.BasePotential` object.
    detectors : (list of) BaseDetector, optional
        A detector or a list of detectors defining how the wave functions should be
        converted to measurements after running the multislice algorithm.
    multislice_func : callable, optional
        The multislice function defining the multislice algorithm used
        (default is :func:`.multislice_and_detect`).
    **multislice_func_kwargs
        Additional keyword arguments passed to the multislice function.
    """

    _splits_energy_ensembles = True

    def __init__(
        self,
        potential: BasePotential,
        detectors: Optional[BaseDetector | list[BaseDetector]] = None,
        multislice_func: Optional[Callable] = None,
        **multislice_func_kwargs,
    ):
        if multislice_func is None:
            multislice_func = multislice_and_detect

        potential = validate_potential(potential)
        # refused here as well as in the drivers, so that a lazy run fails when it
        # is set up rather than when it is computed
        if multislice_func is transition_potential_multislice_and_detect:
            _require_no_phase_scramble_mixing(potential, "the core-loss multislice")
        elif not isinstance(
            multislice_func_kwargs.get("algorithm", FourierMultislice()),
            FourierMultislice,
        ):
            _require_no_phase_scramble_mixing(potential, "RealSpaceMultislice")

        self._potential = potential

        detectors = validate_detectors(detectors, allow_reflected=True)
        self._user_detectors = detectors

        # refused here, before a graph is built, rather than at compute time
        if any(detector.reflected for detector in detectors):
            if multislice_func is not multislice_and_detect:
                raise ValueError(
                    "detectors with reflected=True are only for the elastic multislice"
                )
            if not _reflects(multislice_func_kwargs.get("algorithm")):
                raise ValueError(_REFLECTED_DETECTORS_MESSAGE)

        # warned once, here: the private name keeps the tasks from warning again
        if (
            "return_backscattered" in multislice_func_kwargs
            and multislice_func is multislice_and_detect
        ):
            _warn_return_backscattered()
            multislice_func_kwargs["_return_backscattered"] = bool(
                multislice_func_kwargs.pop("return_backscattered")
            )
        if multislice_func_kwargs.get("_return_backscattered", False):
            detectors = detectors + [WavesDetector()]

        if "pbar" not in multislice_func_kwargs:
            multislice_func_kwargs["pbar"] = config.get(
                "diagnostics.task_progress", False
            )

        self._detectors = detectors
        self._multislice_func = multislice_func
        self._multislice_func_kwargs = multislice_func_kwargs

    @property
    def multislice_func(self) -> Callable:
        """The multislice function defining the multislice algorithm used."""
        return self._multislice_func

    @property
    def _num_outputs(self):
        return len(self._detectors)

    @property
    def potential(self) -> BasePotential:
        """Electrostatic potential for each multislice slice."""
        return self._potential

    @property
    def detectors(self) -> list[BaseDetector]:
        """List of detectors defining how the wave functions should be converted to
        measurements."""
        return self._detectors

    @property
    def ensemble_axes_metadata(self):
        ensemble_axes_metadata = self.potential.ensemble_axes_metadata

        if len(self.potential.exit_planes) > 1:
            exit_planes_metadata = [self.potential._get_exit_planes_axes_metadata()]
        else:
            exit_planes_metadata = []

        ensemble_axes_metadata = [
            *ensemble_axes_metadata,
            *exit_planes_metadata,
        ]
        return ensemble_axes_metadata

    @property
    def ensemble_shape(self):
        ensemble_shape = self._potential.ensemble_shape
        if len(self._potential.exit_planes) > 1:
            ensemble_shape = (*ensemble_shape, len(self._potential.exit_planes))
        return ensemble_shape

    def _out_metadata(self, waves: Waves) -> tuple[dict, ...]:
        return tuple(
            (
                {**detector._out_metadata(waves)[0], "reflected": True}
                if detector.reflected
                else detector._out_metadata(waves)[0]
            )
            for detector in self.detectors
        )

    def _leading_shape(self, detector: BaseDetector) -> tuple[int, ...]:
        """The leading ensemble axes of an output: the potential's, and its exit
        planes unless the detector measures the reflected wave."""
        if detector.reflected:
            return self._potential.ensemble_shape
        return self.ensemble_shape

    def _out_dropped_ensemble_axes(self, waves: Waves) -> tuple[tuple[int, ...], ...]:
        # a reflected output has no exit-plane axis, which follows the potential's
        # ensemble axes (and is one chunk, so it can be dropped)
        exit_axis = len(self._potential.ensemble_shape)
        return tuple(
            (
                (exit_axis,)
                if detector.reflected and len(self._potential.exit_planes) > 1
                else ()
            )
            for detector in self.detectors
        )

    def _out_dtype(self, waves: Waves) -> tuple[np.dtype, ...]:
        waves = waves._in_configured_precision()
        return tuple(detector._out_dtype(waves)[0] for detector in self.detectors)

    def _out_meta(self, waves: Waves) -> tuple[np.ndarray, ...]:
        waves = waves._in_configured_precision()
        return tuple(detector._out_meta(waves)[0] for detector in self.detectors)

    def _out_type(self, waves: Waves) -> tuple[type, ...]:
        return tuple(detector._out_type(waves)[0] for detector in self.detectors)

    def _out_ensemble_shape(self, waves: Waves) -> tuple[tuple[int, ...], ...]:
        shape = tuple(
            self._leading_shape(detector) + detector._out_ensemble_shape(waves)[0]
            for detector in self.detectors
        )
        return shape

    def _out_base_shape(self, waves: Waves) -> tuple[tuple[int, ...], ...]:
        base_shape = tuple(
            detector._out_base_shape(waves)[0] for detector in self.detectors
        )
        return base_shape

    def _out_ensemble_source(self, waves: Waves) -> tuple[tuple[int, ...], ...]:
        # Each output starts with the potential's ensemble axes (and the exit
        # planes), which stay in place; a detector's permutation refers to the
        # waves' axes that follow them.
        sources = []
        for detector in self.detectors:
            n = len(self._leading_shape(detector))
            sources.append(
                tuple(range(n))
                + tuple(i + n for i in detector._out_ensemble_source(waves)[0])
            )
        return tuple(sources)

    def _out_base_axes_metadata(self, waves: Waves) -> tuple[list[AxisMetadata], ...]:
        return tuple(
            detector._out_base_axes_metadata(waves)[0] for detector in self.detectors
        )

    def _out_ensemble_axes_metadata(
        self, waves: Waves
    ) -> tuple[list[AxisMetadata], ...]:
        if len(self.potential.exit_planes) > 1:
            potential_axes_metadata = self.potential.ensemble_axes_metadata + [
                self.potential._get_exit_planes_axes_metadata()
            ]
        else:
            potential_axes_metadata = self.potential.ensemble_axes_metadata

        ensemble_axes_metadata = tuple(
            (
                self.potential.ensemble_axes_metadata
                if detector.reflected
                else potential_axes_metadata
            )
            + detector._out_ensemble_axes_metadata(waves)[0]
            for detector in self.detectors
        )

        return ensemble_axes_metadata

    @property
    def _default_ensemble_chunks(self) -> Chunks:
        chunks: tuple[int, ...] = ()

        if len(self.potential.ensemble_shape) > 0:
            chunks = chunks + (1,) * len(self.potential.ensemble_shape)

        if len(self.potential.exit_planes) > 1:
            chunks = chunks + (len(self.potential.exit_planes),)

        return chunks

    def _validate_ensemble_chunks(
        self, chunks: Optional[Chunks] = None, limit: str | int = "auto"
    ) -> ValidatedChunks:
        if chunks is None:
            chunks = self._default_ensemble_chunks

        if (
            isinstance(chunks, int)
            and len(self.ensemble_shape) > 1
            and self.potential.num_exit_planes > 1
        ):
            chunks = (chunks, self.potential.num_exit_planes)

        chunks = validate_chunks(self.ensemble_shape, chunks, max_elements=limit)

        if self.potential.num_exit_planes > 1:
            chunks = chunks[:-1] + ((self.potential.num_exit_planes,),)

        return chunks

    def _graph_node_keys(self) -> tuple[str, ...]:
        """Names of multislice_func kwargs shipped as their own graph node."""
        return tuple(
            key
            for key in _GRAPH_NODE_KWARGS
            if self._multislice_func_kwargs.get(key) is not None
        )

    def _pairs_sites_with_potential(self) -> bool:
        return isinstance(
            self._multislice_func_kwargs.get("sites"), _SitesPerConfiguration
        )

    def _partition_args(self, chunks: Optional[Chunks] = None, lazy: bool = True):
        chunks = self._validate_ensemble_chunks(chunks)

        if self.potential.num_exit_planes > 1:
            chunks = chunks[:-1]

        args = self._potential._partition_args(chunks=chunks, lazy=lazy)

        # Scattering sites resolved per configuration travel with the block of
        # the potential holding those configurations. See
        # _SitesPerConfiguration._pair_with_potential_blocks.
        if self._pairs_sites_with_potential():
            args = self._multislice_func_kwargs["sites"]._pair_with_potential_blocks(
                args, chunks, lazy
            )

        if len(self._potential.exit_planes) > 1:
            args = (args[0][..., None],)

        # Trailing zero-dimensional args, one per large kwarg: dask sees
        # these (unlike anything baked into the partial below) and keeps a
        # single copy in the graph. See shared_constant_arg.
        for key in self._graph_node_keys():
            args += (
                shared_constant_arg(self._multislice_func_kwargs[key], lazy=lazy),
            )

        return args

    @staticmethod
    def _multislice_transform_member(
        *args,
        potential_partial: Callable,
        graph_node_keys: tuple[str, ...] = (),
        paired_sites: bool = False,
        **kwargs,
    ):
        args = unpack_blockwise_args(args)

        if paired_sites:
            # The potential's block arrives paired with the sites of its
            # configurations; see _partition_args.
            potential_block, kwargs["sites"] = args[0]
            args = unpack_blockwise_args((potential_block,)) + args[1:]

        if graph_node_keys:
            # The trailing args are the values _partition_args shipped as
            # their own graph nodes; restore them as keyword arguments.
            split = len(args) - len(graph_node_keys)
            if split < 1:
                raise ValueError(
                    f"expected at least {len(graph_node_keys) + 1} partitioned "
                    f"arguments ({len(graph_node_keys)} shipped as graph nodes "
                    f"plus the potential), got {len(args)}. The callable "
                    "returned by _from_partitioned_args must be given the args "
                    "from _partition_args of the same transform."
                )
            kwargs.update(zip(graph_node_keys, args[split:]))
            args = args[:split]

        potential = potential_partial(*args)
        potential = potential.item()
        transform = MultisliceTransform(potential, **kwargs)

        ndims = len(transform.ensemble_shape)
        wrapped_transform = _wrap_with_array(transform, ndims)
        return wrapped_transform

    def _from_partitioned_args(self) -> Callable:
        potential_partial = self._potential._from_partitioned_args()
        graph_node_keys = self._graph_node_keys()
        # Whatever _partition_args ships as its own graph node must not also
        # be baked in here, or dask re-embeds a copy of it in every task.
        func_kwargs = {
            key: value
            for key, value in self._multislice_func_kwargs.items()
            if key not in graph_node_keys
        }
        # Sites paired with the potential's blocks arrive with them, the sites
        # of each block's configurations only.
        paired_sites = self._pairs_sites_with_potential()
        if paired_sites:
            del func_kwargs["sites"]
        return partial(
            self._multislice_transform_member,
            potential_partial=potential_partial,
            graph_node_keys=graph_node_keys,
            paired_sites=paired_sites,
            detectors=self._user_detectors,
            multislice_func=self.multislice_func,
            **func_kwargs,
        )

    def _match_ensemble(self, waves: Waves) -> MultisliceTransform:
        """This transform with its detectors matched against the whole ensemble.

        The detectors are matched before a multi-energy ensemble is split into
        its energies (see `abtem.array._calculate_new_array_per_energy`), so a
        radial detector with an auto-sized outer angle raises, eagerly and
        lazily alike, and a pixelated detector crops every energy to the
        pixel count of the ensemble.
        """
        matched = [detector._match_ensemble(waves) for detector in self._detectors]
        if all(new is old for new, old in zip(matched, self._detectors)):
            return self

        transform = copy.copy(self)
        transform._detectors = matched
        transform._user_detectors = matched[: len(self._user_detectors)]
        return transform

    def _calculate_new_array(self, waves: Waves):
        # The slices are applied in place, so waves in another precision would
        # be propagated and returned in that precision.
        waves = waves._in_configured_precision()
        measurements = self.multislice_func(
            waves=waves,
            potential=self.potential,
            detectors=self.detectors,
            **self._multislice_func_kwargs,
        )

        if len(measurements) != len(self.detectors):
            raise RuntimeError(
                f"Expected {len(self.detectors)} outputs, got {len(measurements)}"
            )

        from abtem.array import _transpose_from_ensemble_source

        # multislice_func allocates each output in the order its detector
        # declares, which moves the scan axes behind any ensemble axis that
        # follows them in the waves (a lazy block's length-1 slice of a probe's
        # energy ensemble). Return the waves' own order, like every
        # _calculate_new_array; ArrayObject.apply_transform reorders once.
        arrays = tuple(
            _transpose_from_ensemble_source(measurement.array, order)
            for measurement, order in zip(
                measurements, self._out_ensemble_source(waves)
            )
        )
        if len(arrays) == 1:
            arrays = arrays[0]

        return arrays

    def apply(
        self, waves: Waves, max_batch: int | str = "auto"
    ) -> Waves | BaseMeasurements | list[Waves | BaseMeasurements]:
        """
        Run the multislice algorithm on the given wave functions. An output is returned
        for each detector.

        Parameters
        ----------
        waves : Waves
            The wave functions to run the multislice algorithm on.
        max_batch : int or str, optional
            The maximum batch size to use for the multislice algorithm. If 'auto' the
            batch size is chosen automatically based on the available memory.

        Returns
        -------
        waves : tuple of Waves and BaseMeasurements
            The wave functions after running the multislice algorithm.
        """
        output = waves.apply_transform(self, max_batch=max_batch)
        # assert is_waves_base_measurements_or_list(output)

        return output
