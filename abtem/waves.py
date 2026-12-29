"""Module for describing wave functions of the electron beam and the exit wave."""

from __future__ import annotations

import contextlib
import itertools
import numbers
import warnings
from abc import abstractmethod
from copy import copy
from functools import partial
from numbers import Number
from typing import TYPE_CHECKING, Any, Callable, Optional, Sequence, overload

import dask.array as da
import numpy as np
from ase import Atoms

from abtem.array import ArrayObject, ComputableList, _expand_dims, validate_lazy
from abtem.array import stack as stack_array_object
from abtem.core.axes import (
    AxesMetadataList,
    AxisMetadata,
    FrozenPhononsAxis,
    OrdinalAxis,
    RealSpaceAxis,
    ReciprocalSpaceAxis,
    ThicknessAxis,
)
from abtem.core.backend import (
    device_name_from_array_module,
    get_array_module,
    validate_device,
)
from abtem.core.chunks import estimate_potential_chunk_size, validate_chunks
from abtem.core.complex import abs2
from abtem.core.energy import Accelerator, HasAcceleratorMixin
from abtem.core.ensemble import Ensemble, _wrap_with_array, unpack_blockwise_args
from abtem.core.fft import (
    fft2,
    fft_crop,
    fft_interpolate,
    get_shared_diffraction_pattern_fft,
    ifft2,
    share_diffraction_pattern_fft,
)
from abtem.core.grid import Grid, HasGrid2DMixin, polar_spatial_frequencies
from abtem.core.utils import (
    CopyMixin,
    EqualityMixin,
    get_dtype,
    safe_floor_int,
    tuple_range,
)
from abtem.detectors import BaseDetector, FlexibleAnnularDetector
from abtem.inelastic.core_loss import (
    BaseTransitionPotential,
    _resolve_scattering_sites,
)
from abtem.measurements import (
    BaseMeasurements,
    DiffractionPatterns,
    Images,
    RealSpaceLineProfiles,
    _increasing_scan_index,
)
from abtem.multislice import (
    _DETECTORS_ELASTIC_MESSAGE,
    _FULL_EXPANSION_SCOPE_MESSAGE,
    MultisliceTransform,
    _is_full_expansion_scope,
    _uses_phase_scramble_mixing,
    transition_potential_multislice_and_detect,
)
from abtem.potentials.iam import BasePotential, PotentialArray, validate_potential
from abtem.scan import BaseScan, CustomScan, GridScan, validate_scan
from abtem.slicing import SliceIndexedAtoms
from abtem.distributions import (
    BaseDistribution,
    EnsembleFromDistributions,
    validate_distribution,
)
from abtem.tilt import TiltType2D, validate_tilt
from abtem.transfer import CTF, Aberrations, Aperture, BaseAperture
from abtem.transform import WavesToWavesTransform

if TYPE_CHECKING:
    from abtem.visualize import Visualization


def _ensure_parity(n: int, even: bool, v: int = 1) -> int:
    assert (v == 1) or (v == -1)
    assert isinstance(even, bool)

    if n % 2 == 0 and not even:
        return n + v
    elif not n % 2 == 0 and even:
        return n + v
    return n


def _ensure_parity_of_gpts(
    new_gpts: tuple[int, int], old_gpts: tuple[int, int], parity: str
) -> tuple[int, int]:
    if parity == "same":
        return (
            _ensure_parity(new_gpts[0], old_gpts[0] % 2 == 0),
            _ensure_parity(new_gpts[1], old_gpts[1] % 2 == 0),
        )
    elif parity == "odd":
        return (
            _ensure_parity(new_gpts[0], even=False),
            _ensure_parity(new_gpts[1], even=False),
        )
    elif parity == "even":
        return (
            _ensure_parity(new_gpts[0], even=True),
            _ensure_parity(new_gpts[1], even=True),
        )
    else:
        raise ValueError("parity must be one of 'same', 'odd', 'even', 'none'")


def _antialias_cutoff_gpts(
    gpts: tuple[int, int],
    sampling: tuple[float, float],
    extent: Optional[tuple[float, float]] = None,
) -> tuple[int, int]:
    """The number of points within the antialias cutoff of a grid of the given
    ``sampling``, on a grid of ``gpts`` points spanning ``extent`` (by default the
    grid of ``gpts`` points at ``sampling``).

    The count takes the parity of the number of points of the grid at ``sampling``
    that spans ``extent`` when that number is an integer, as it is for downsampled or
    tiled waves, and the parity of ``gpts`` otherwise."""
    kcut = 2.0 / 3.0 / max(sampling)
    if extent is None:
        extent = gpts[0] * sampling[0], gpts[1] * sampling[1]
    new_gpts = safe_floor_int(kcut * extent[0]), safe_floor_int(kcut * extent[1])
    ratio = extent[0] / sampling[0], extent[1] / sampling[1]
    parity_gpts = tuple(
        round(r) if abs(r - round(r)) < 1e-6 else n for r, n in zip(ratio, gpts)
    )
    return _ensure_parity_of_gpts(new_gpts, parity_gpts, parity="same")


def _max_batch_with_exit_planes(
    waves_builder: WavesBuilder,
    potential: BasePotential,
    detectors: Optional[BaseDetector | list[BaseDetector]],
    max_batch: int | str,
) -> int | str:
    """An automatic ``max_batch`` divided so that a block of detector output fits
    the chunk size.

    A block returns one output per exit plane and detector for each of its waves, all
    in one chunk. The automatic batch of waves is divided by the output of the
    block, in units of one wave, when that exceeds one wave; an integer
    ``max_batch`` is returned as it is.
    """
    if max_batch != "auto":
        return max_batch

    from abtem.core.chunks import estimate_scan_batch_size
    from abtem.detectors import validate_detectors

    wave_bytes = (
        int(np.prod(waves_builder.gpts)) * np.dtype(waves_builder.dtype).itemsize
    )

    # The detectors of a multi-energy ensemble are sized by its highest energy.
    sized = waves_builder
    if isinstance(waves_builder.energy, BaseDistribution):
        sized = waves_builder.copy()
        sized.energy = float(max(waves_builder.energy.values))

    output_bytes = sum(
        int(np.prod(detector._out_base_shape(sized)[0]))
        * np.dtype(detector._out_dtype(sized)[0]).itemsize
        for detector in validate_detectors(detectors, sized)
    )
    ratio = -(-potential.num_exit_planes * output_bytes // wave_bytes)

    if ratio <= 1:
        return max_batch

    return max(
        1,
        estimate_scan_batch_size(
            waves_builder.gpts, waves_builder.dtype, waves_builder.device
        )
        // ratio,
    )


def _prebuild_reused_potential(
    potential: Optional[BasePotential], waves: Waves
) -> Optional[BasePotential]:
    """Build an unbuilt potential once, up front, if it is about to be reused
    across more than one lazy chunk of ``waves`` (e.g. a scan over many probe
    positions).

    Without this, each chunk's multislice task independently rebuilds the full
    potential from atoms, since the atom-projection integration happens eagerly
    inside the per-chunk dask task body rather than as a shared, cached dask
    node (see abTEM issue #339). Only pre-build when the whole potential fits
    within the same per-chunk memory budget that ``generate_chunked_slices``
    already uses, so this never risks exceeding memory for potentials too
    large to build in one piece.

    A phase-scrambled crystal is not built (`CrystalPotential.build` refuses it):
    every chunk generates its mixed slices itself, from the same seeds (see
    `CrystalPotential._draw_scramble_phases`).
    """
    if (
        potential is None
        or isinstance(potential, PotentialArray)
        or _uses_phase_scramble_mixing(potential)
        or not waves.is_lazy
    ):
        return potential

    if int(np.prod(waves.array.numblocks)) <= 1:
        return potential

    chunk_size = estimate_potential_chunk_size(potential.gpts, potential.device)

    if potential.num_slices <= chunk_size:
        potential = potential.build()

    return potential


def _refuse_unsupported_core_loss_options(multislice_func_kwargs: dict):
    # Refused before any wave function is built or a graph is made: a check in the
    # per-chunk driver alone would fail only at compute time, inside a dask
    # traceback, and after an eager probe was built at every scan position.
    if multislice_func_kwargs.get("detectors_elastic"):
        raise NotImplementedError(_DETECTORS_ELASTIC_MESSAGE)

    if _is_full_expansion_scope(multislice_func_kwargs.get("algorithm")):
        raise NotImplementedError(_FULL_EXPANSION_SCOPE_MESSAGE)


class BaseWaves(HasGrid2DMixin, HasAcceleratorMixin):
    """Base class of all wave functions.

    Documented in the subclasses.
    """

    # @property
    # @abstractmethod
    # def axes_metadata(self) -> AxesMetadataList:
    #     pass

    @property
    @abstractmethod
    def device(self) -> str:
        """The device where the waves are built or stored."""
        pass

    @property
    def dtype(self) -> np.dtype:
        """The datatype of waves."""
        return get_dtype(complex=True)

    @property
    @abstractmethod
    def metadata(self) -> dict:
        """Metadata stored as a dictionary."""
        pass

    @property
    def base_axes_metadata(self) -> list[AxisMetadata]:
        """AxisMetadata of the real-space grid the waves are defined on, also when
        `reciprocal_space` is True."""
        self.grid.check_is_defined()
        assert self.sampling is not None
        return [
            RealSpaceAxis(
                label="x", sampling=self.sampling[0], units="Å", endpoint=False
            ),
            RealSpaceAxis(
                label="y", sampling=self.sampling[1], units="Å", endpoint=False
            ),
        ]

    @property
    def reciprocal_space_axes_metadata(self) -> list[AxisMetadata]:
        """List of AxisMetadata for base axes in reciprocal space."""
        self.grid.check_is_defined()
        self.accelerator.check_is_defined()
        return [
            ReciprocalSpaceAxis(
                label="scattering angle x",
                sampling=self.angular_sampling[0],
                units="mrad",
            ),
            ReciprocalSpaceAxis(
                label="scattering angle y",
                sampling=self.angular_sampling[1],
                units="mrad",
            ),
        ]

    @property
    def _antialias_sampling(self) -> tuple[float, float]:
        """The sampling of the grid whose antialias aperture band-limits the waves:
        their own, or that of the grid they were resampled from."""
        return self.metadata.get("antialias_sampling", self._valid_sampling)

    @property
    def _coarsest_sampling(self) -> tuple[float, float]:
        """The sampling of the coarsest grid the waves were resampled onto, at which
        their content ends: their own, if they were not resampled."""
        return self.metadata.get("coarsest_sampling", self._valid_sampling)

    def _resampling_metadata(self, gpts: tuple[int, int]) -> dict:
        """The metadata of these waves resampled to ``gpts`` points over their
        extent that keeps the band limit of the content."""
        sampling = (self._valid_extent[0] / gpts[0], self._valid_extent[1] / gpts[1])
        return {
            "antialias_sampling": self._antialias_sampling,
            "coarsest_sampling": tuple(
                max(coarsest, new)
                for coarsest, new in zip(self._coarsest_sampling, sampling)
            ),
        }

    @property
    def antialias_cutoff_gpts(self) -> tuple[int, int]:
        """The number of grid points along the x and y direction in the simulation grid
        at the antialiasing cutoff scattering angle."""
        if "adjusted_antialias_cutoff_gpts" in self.metadata:
            # waves stored with the pixel count itself
            cutoff_gpts = self.metadata["adjusted_antialias_cutoff_gpts"]
        else:
            cutoff_gpts = _antialias_cutoff_gpts(
                self._valid_gpts, self._antialias_sampling, self._valid_extent
            )
        # the content ends at the edge of the coarsest grid it was resampled onto
        content_gpts = [
            round(length / sampling)
            for length, sampling in zip(self._valid_extent, self._coarsest_sampling)
        ]
        return (
            min(cutoff_gpts[0], content_gpts[0], self._valid_gpts[0]),
            min(cutoff_gpts[1], content_gpts[1], self._valid_gpts[1]),
        )

    @property
    def antialias_valid_gpts(self) -> tuple[int, int]:
        """The number of grid points along the x and y direction in the simulation grid
        for the largest rectangle that fits within antialiasing cutoff scattering
        angle."""
        cutoff_gpts = self.antialias_cutoff_gpts
        valid_gpts = (
            safe_floor_int(cutoff_gpts[0] / np.sqrt(2)),
            safe_floor_int(cutoff_gpts[1] / np.sqrt(2)),
        )

        valid_gpts = _ensure_parity_of_gpts(valid_gpts, self._valid_gpts, parity="same")

        if "adjusted_antialias_cutoff_gpts" in self.metadata:
            n = min(self.metadata["adjusted_antialias_cutoff_gpts"][0], valid_gpts[0])
            m = min(self.metadata["adjusted_antialias_cutoff_gpts"][1], valid_gpts[1])
            return n, m

        return valid_gpts

    def _gpts_within_angle(
        self, angle: float | str, parity: str = "same"
    ) -> tuple[int, int]:
        if angle is None or angle == "full":
            return self._valid_gpts

        elif isinstance(angle, (Number, float)):
            gpts = (
                int(2 * np.ceil(angle / self.angular_sampling[0])) + 1,
                int(2 * np.ceil(angle / self.angular_sampling[1])) + 1,
            )

        elif angle == "cutoff":
            gpts = self.antialias_cutoff_gpts

        elif angle == "valid":
            gpts = self.antialias_valid_gpts

        else:
            raise ValueError(
                "Angle must be a number or one of 'cutoff', 'valid' or 'full'"
            )

        return _ensure_parity_of_gpts(gpts, self._valid_gpts, parity=parity)

    @property
    def cutoff_angles(self) -> tuple[float, float]:
        """Scattering angles at the antialias cutoff [mrad]."""
        return (
            self.antialias_cutoff_gpts[0] // 2 * self.angular_sampling[0],
            self.antialias_cutoff_gpts[1] // 2 * self.angular_sampling[1],
        )

    @property
    def rectangle_cutoff_angles(self) -> tuple[float, float]:
        """Scattering angles corresponding to the sides of the largest rectangle within
        the antialias cutoff [mrad]."""
        return (
            self.antialias_valid_gpts[0] // 2 * self.angular_sampling[0],
            self.antialias_valid_gpts[1] // 2 * self.angular_sampling[1],
        )

    @property
    def full_cutoff_angles(self) -> tuple[float, float]:
        """Scattering angles corresponding to the full wave function size [mrad]."""
        return (
            self._valid_gpts[0] // 2 * self.angular_sampling[0],
            self._valid_gpts[1] // 2 * self.angular_sampling[1],
        )

    @property
    def cutoff_frequencies(self) -> tuple[float, float]:
        """Spatial frequencies at the antialias cutoff [1/Å]."""
        return (
            self.antialias_cutoff_gpts[0] // 2 * self.reciprocal_space_sampling[0],
            self.antialias_cutoff_gpts[1] // 2 * self.reciprocal_space_sampling[1],
        )

    @property
    def angular_sampling(self) -> tuple[float, float]:
        """Reciprocal-space sampling in units of scattering angles [mrad]."""
        self.accelerator.check_is_defined()
        return (
            self.reciprocal_space_sampling[0] * self.wavelength * 1e3,
            self.reciprocal_space_sampling[1] * self.wavelength * 1e3,
        )

    def _angular_grid(self) -> tuple[np.ndarray, np.ndarray]:
        xp = get_array_module(self.device)
        alpha, phi = polar_spatial_frequencies(
            self._valid_gpts, self._valid_sampling, xp=xp
        )
        alpha *= self.wavelength
        return alpha, phi


def _squeeze_flagged_axes(ensemble: Waves | BaseMeasurements):
    """The ensemble without its axes flagged ``_squeeze`` (the position axis of a
    bare scan position)."""
    return ensemble.squeeze(
        tuple(
            i
            for i, axes_metadata in enumerate(ensemble.ensemble_axes_metadata)
            if axes_metadata._squeeze
        )
    )


def _average_frozen_phonon_waves(waves: Waves) -> Waves:
    """The configuration-averaged wave function <ψ> of waves from a ``WavesDetector``
    with ``average_frozen_phonons``: the last ``FrozenPhononsAxis`` is averaged,
    coherently and over that axis alone, and every other ensemble axis is kept."""
    axes = waves.ensemble_axes_metadata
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
            "a WavesDetector with average_frozen_phonons needs a FrozenPhononsAxis in "
            "the ensemble axes, e.g. from FrozenPhonons as the potential of the "
            "multislice simulation."
        )
    if not axes[fp_axis_idx]._ensemble_mean:
        raise ValueError(
            "a WavesDetector with average_frozen_phonons needs the frozen phonons "
            "averaged: build them with ensemble_mean=True."
        )

    num_configurations = waves.shape[fp_axis_idx]
    # The mean of the array (a dask tree reduction when lazy).
    averaged = waves._weighted_ensemble_mean(fp_axis_idx)

    metadata = {
        key: value
        for key, value in averaged.metadata.items()
        if key != "frozen_phonon_average"
    }
    metadata["num_configurations"] = num_configurations
    kwargs = averaged._copy_kwargs(exclude=("metadata",))
    return averaged.__class__(**kwargs, metadata=metadata)


def _average_ensemble_axes(ensemble: Waves | BaseMeasurements):
    """The ensemble with its axes flagged for averaging averaged, without squeezing
    any axis. Wave functions keep every member of an ensemble, except the frozen
    phonons of those from a ``WavesDetector`` with ``average_frozen_phonons``."""
    if isinstance(ensemble, BaseMeasurements):
        return ensemble.reduce_ensemble()
    if ensemble.metadata.get("frozen_phonon_average"):
        return _average_frozen_phonon_waves(ensemble)
    return ensemble


def _deprecated_normalization(
    normalization, function: str, hint: str, stacklevel: int = 3
):
    """Warn that the ``normalization`` keyword of ``function`` is deprecated, and
    return it validated; None when it was not given. The warning points ``stacklevel``
    frames up from here, the default being the caller of ``function``."""
    if normalization is None:
        return None
    warnings.warn(
        f"The `normalization` argument of `{function}` is deprecated and will be "
        f"removed in a future release. {hint}",
        FutureWarning,
        stacklevel=stacklevel,
    )
    if normalization not in ("values", "amplitude", "intensity"):
        raise ValueError(
            f"normalization {normalization!r} not recognized; use 'values' or "
            "'amplitude'"
        )
    return normalization


def _normalize_with_deprecated_normalization(normalize, normalization, function: str):
    """The ``normalize`` flag of an exit-wave calculation. The ``normalization``
    argument it replaced ('values' or 'amplitude', also still accepted in the
    position of ``normalize``) only wrote a label to the metadata and never changed
    the array, so it is validated and otherwise ignored."""
    if isinstance(normalize, str):
        normalize, normalization = False, normalize
    _deprecated_normalization(
        normalization,
        function,
        "It only set a metadata label and did not change the exit waves, which have "
        "a value of one in the incident wave: use `normalize=True` for waves with "
        "a reciprocal space intensity that sums to one.",
        stacklevel=4,
    )
    return bool(normalize)


@overload
def reduce_ensemble(ensemble: Waves) -> Waves: ...


@overload
def reduce_ensemble(ensemble: BaseMeasurements) -> BaseMeasurements: ...


@overload
def reduce_ensemble(
    ensemble: list[Waves | BaseMeasurements],
) -> list[Waves | BaseMeasurements]: ...


def reduce_ensemble(
    ensemble: Waves | BaseMeasurements | list[Waves | BaseMeasurements],
) -> Waves | BaseMeasurements | list[Waves | BaseMeasurements]:
    """
    Reduce an ensemble of wave functions or measurements by squeezing or averaging
    ensemble axes tagged for reduction with the "_squeeze" or "_ensemble_mean"
    attribute of the axis metadata. Wave functions are passed through unchanged, except
    those of a ``WavesDetector`` with ``average_frozen_phonons``, whose frozen-phonon
    axis is averaged, and the measurements of a ``PixelatedDetector`` with
    ``components``, which are split into elastic and diffuse intensity after the
    frozen-phonon average.

    Parameters
    ----------
    ensemble : Waves, BaseMeasurements, list[Waves | BaseMeasurements]
        The ensemble to reduce.

    Returns
    -------
    reduced_output : Waves, BaseMeasurements, list[Waves | BaseMeasurements]
        The reduced ensemble.
    """

    if isinstance(ensemble, (ComputableList, list, tuple)):
        outputs = [reduce_ensemble(x) for x in ensemble]

        if isinstance(ensemble, ComputableList):
            outputs = ComputableList(outputs)

        return outputs

    output = _squeeze_flagged_axes(ensemble)

    if not isinstance(output, BaseMeasurements) and output.metadata.get(
        "frozen_phonon_average"
    ):
        return _average_frozen_phonon_waves(output)

    if not isinstance(output, BaseMeasurements) and any(
        isinstance(ax, FrozenPhononsAxis) and not ax._ensemble_mean
        for ax in output.ensemble_axes_metadata
    ):
        warnings.warn(
            "ensemble_mean=False returns the full frozen-phonon ensemble as "
            "individual wave functions. Use detectors to obtain averaged "
            "measurements."
        )

    return _average_ensemble_axes(output)


class _WavesNormalization(WavesToWavesTransform):
    def __init__(self, space: str, in_place: bool):
        self._space = space
        self._in_place = in_place
        super().__init__()

    @property
    def space(self) -> str:
        return self._space

    @property
    def in_place(self) -> bool:
        return self._in_place

    @property
    def metadata(self) -> dict:
        # the wave functions are now normalized as those of a builder with
        # `normalize=True` are, which `diffraction_patterns` must not divide again
        if self._space == "reciprocal":
            return {"normalization": "reciprocal_space"}
        return {}

    def _calculate_new_array(self, waves: Waves) -> np.ndarray:
        array = waves._eager_array

        xp = get_array_module(array)

        if self._space == "reciprocal":
            if not waves._reciprocal_space:
                array = fft2(array, overwrite_x=self._in_place)

            # waves = self.ensure_reciprocal_space(overwrite_x=in_place)
            f = xp.sqrt(abs2(array).sum((-2, -1), keepdims=True))
            if self._in_place:
                array /= f
            else:
                array = array / f

            if not waves._reciprocal_space:
                array = ifft2(array, overwrite_x=self._in_place)

        elif self._space == "real":
            raise NotImplementedError
        else:
            raise ValueError()

        return array


# The tapers of `Waves.window`, which a thickness series applies at every exit plane.
# Two at most: a taper of an 8000 x 8000 grid is 256 MB at single precision.
_window_tapers = None


def _window_taper(window, shape, array):
    """The separable window taper of the grid `shape`, as an array of the type, device
    and precision of `array`; kept for the next call of the same window, grid, device
    and precision."""
    from scipy.signal import windows as scipy_windows

    xp = get_array_module(array)
    dtype = array.real.dtype

    def build():
        window_x = scipy_windows.get_window(window, shape[0])
        window_y = scipy_windows.get_window(window, shape[1])
        return xp.asarray(window_x[:, None] * window_y[None, :], dtype=dtype)

    try:
        hash(window)
    except TypeError:  # nothing to key it by
        return build()

    if isinstance(array, da.Array):  # no device to key a lazy array by
        return build()

    from abtem.integrals import _DeviceArrayCache, _device_cache_key

    global _window_tapers
    if _window_tapers is None:
        _window_tapers = _DeviceArrayCache(maxsize=2)

    key = (window, tuple(shape), np.dtype(dtype).str, _device_cache_key(array, array))
    taper = _window_tapers.get(key)
    if taper is None:
        taper = _window_tapers.put(key, build())
    return taper


class Waves(BaseWaves, ArrayObject):
    """Waves define a batch of arbitrary 2D wave functions defined by a complex array.

    Parameters
    ----------
    array : array
        Complex array defining one or more 2D wave functions. The second-to-last and
        last dimensions are the wave function `y`- and `x`-axes, respectively.
    energy : float
        Electron energy [eV].
    extent : one or two float
        Extent of wave functions in `x` and `y` [Å].
    sampling : one or two float
        Sampling of wave functions in `x` and `y` [Å].
    reciprocal_space : bool, optional
        If True, the wave functions are assumed to be represented in reciprocal space
        instead of real space (default is False). Their exports (`to_data_array`,
        `to_hyperspy`, `to_quantem`) are those of the corresponding
        `DiffractionPatterns` [1/Å]: the fftshifted Fourier coefficients on
        spatial-frequency axes `kx` and `ky`, with the zero frequency at the centre.
    ensemble_axes_metadata : list of AxesMetadata
        Axis metadata for each ensemble axis. The axis metadata must be compatible with
        the shape of the array.
    metadata : dict
        A dictionary defining wave function metadata. All items will be added to the
        metadata of measurements derived from the waves.
    """

    _base_dims = 2

    # The dtype of the array, as for every ArrayObject. BaseWaves.dtype, the
    # precision a builder builds in, would otherwise precede it in the MRO.
    dtype = ArrayObject.dtype

    def __init__(
        self,
        array: np.ndarray | da.core.Array,
        energy: Optional[float] = None,
        extent: Optional[float | tuple[float, float]] = None,
        sampling: Optional[float | tuple[float, float]] = None,
        reciprocal_space: bool = False,
        ensemble_axes_metadata: Optional[list[AxisMetadata]] = None,
        metadata: Optional[dict] = None,
    ):
        from abtem.core.axes import EnergyAxis

        if ensemble_axes_metadata is None:
            ensemble_axes_metadata = []

        # Normalise energy: list/array/distribution → EnergyAxis in ensemble_axes_metadata
        if isinstance(energy, (list, tuple, np.ndarray)):
            energy = validate_distribution(energy)
        if isinstance(energy, BaseDistribution):
            energy_axis = EnergyAxis.from_distribution(
                energy, values=tuple(float(v) for v in energy.values)
            )
            ensemble_axes_metadata = [energy_axis] + list(ensemble_axes_metadata)
            energy = None  # energy stored in ensemble axis, not accelerator

        if sampling is not None and extent is not None:
            extent = None

        self._grid = Grid(
            extent=extent, gpts=array.shape[-2:], sampling=sampling, lock_gpts=True
        )
        self._accelerator = Accelerator(energy=energy)
        self._reciprocal_space = reciprocal_space

        super().__init__(
            array=array,
            ensemble_axes_metadata=ensemble_axes_metadata,
            metadata=metadata,
        )

    @property
    def device(self) -> str:
        """The device where the array is stored."""
        if hasattr(self, "_device"):
            return self._device
        return device_name_from_array_module(get_array_module(self.array))

    def apply_transform(self, transform, max_batch: int | str = "auto"):
        """Apply a transform to the waves. A scan with reversed axes is put in
        increasing order for the transform; outputs that reduce the scan to images or
        line profiles keep that order, and every output that keeps the scan gets the
        reversed order back.

        Parameters
        ----------
        transform : ArrayObjectTransform
            The transformation to apply to the waves.
        max_batch : int, optional
            The number of wave functions in each chunk of the Dask array.
            If 'auto' (default), the batch size is automatically chosen based on the
            abtem user configuration settings "dask.chunk-size" and
            "dask.chunk-size-gpu".

        Returns
        -------
        transformed_array_object : ArrayObject or list of ArrayObject
            The transformed waves, or the measurements or waves the transform
            produces.
        """
        # The transform runs on the scan in increasing order, flipped once here, so
        # a lazy block and the per-block detection of a multislice see increasing
        # axes. An output that still carries the ensemble axes of the waves,
        # unchanged, after those of the transform keeps the scan and gets the
        # reversed order back; any other output (one that reduces the scan to
        # images or line profiles) keeps the increasing order.
        index = _increasing_scan_index(self)
        if index is None:
            return super().apply_transform(transform, max_batch)

        waves = self[index]
        outputs = waves.apply_transform(transform, max_batch)
        num_ensemble_axes = len(waves.ensemble_axes_metadata)

        def restore(output):
            lead = len(output.ensemble_axes_metadata) - num_ensemble_axes
            if (
                lead < 0
                or output.ensemble_axes_metadata[lead:] != waves.ensemble_axes_metadata
            ):
                return output
            return output[(slice(None),) * lead + index]

        if isinstance(outputs, list):
            return type(outputs)(restore(output) for output in outputs)
        return restore(outputs)

    @property
    def base_tilt(self) -> tuple[float, float]:
        """The base small-angle beam tilt (i.e. the beam tilt not associated with an
        ensemble axis) applied to the free-space propagator [mrad]."""
        return (
            self.metadata.get("base_tilt_x", 0.0),
            self.metadata.get("base_tilt_y", 0.0),
        )

    @property
    def reciprocal_space(self) -> bool:
        """True if the waves are represented in reciprocal space."""
        return self._reciprocal_space

    @property
    def metadata(self) -> dict:
        # Only write energy when it is a concrete scalar value.  For
        # energy-ensemble Waves (self.energy is None) we must *not* overwrite
        # the "energy" key: it may have been populated with the per-member
        # value by EnergyAxis.item_metadata when this object was produced by
        # indexing a multi-energy ensemble.
        if self.energy is not None:
            self._metadata["energy"] = self.energy
        self._metadata["reciprocal_space"] = self.reciprocal_space
        return self._metadata

    @property
    def _valid_energy(self) -> float:
        """Return a scalar energy [eV] for this object.

        See :func:`abtem.core.energy.resolve_energy` for the resolution
        order.
        """
        from abtem.core.energy import EnergyUndefinedError, resolve_energy

        energy = resolve_energy(
            self.energy, self._metadata, self.ensemble_axes_metadata
        )
        if energy is None:
            raise EnergyUndefinedError("Energy is not defined")
        return energy

    @property
    def angular_sampling(self) -> tuple[float, float]:
        """Reciprocal-space sampling in units of scattering angles [mrad].

        For a single-energy object the exact energy is used.  For an indexed
        member of an energy ensemble the per-member energy stored in
        ``metadata["energy"]`` is used.  For the full multi-member ensemble the
        maximum energy (shortest wavelength) is used so that the grid is
        conservative — it covers all members without aliasing.
        """
        from abtem.core.axes import EnergyAxis
        from abtem.core.energy import EnergyUndefinedError, energy2wavelength

        energy = self.accelerator.energy
        if energy is None:
            energy = self._metadata.get("energy")
        if energy is None:
            for axis in self.ensemble_axes_metadata:
                if isinstance(axis, EnergyAxis):
                    energy = float(max(axis.values))
                    break
        if energy is None:
            raise EnergyUndefinedError("Energy is not defined")
        wl = energy2wavelength(energy)
        return (
            self.reciprocal_space_sampling[0] * wl * 1e3,
            self.reciprocal_space_sampling[1] * wl * 1e3,
        )

    @property
    def wavelength(self) -> float:
        """Relativistic electron wavelength [Å].

        Resolves the per-member energy (``metadata["energy"]`` or a single-value
        ``EnergyAxis``) for an indexed energy-ensemble member, mirroring
        :attr:`angular_sampling`.  A full multi-energy ensemble has no single
        wavelength and raises ``EnergyUndefinedError``.
        """
        from abtem.core.energy import energy2wavelength

        return energy2wavelength(self._valid_energy)

    @classmethod
    def from_array_and_metadata(
        cls,
        array: np.ndarray | da.core.Array,
        axes_metadata: list[AxisMetadata],
        metadata: Optional[dict] = None,
    ) -> Waves:
        """Creates wave functions from a given array and metadata.

        Parameters
        ----------
        array : array
            Complex array defining one or more 2D wave functions. The second-to-last and
            last dimensions are the wave function `y`- and `x`-axis, respectively.
        axes_metadata : list of AxesMetadata
            Axis metadata for each axis. The axis metadata must be compatible with the
            shape of the array. The last two axes must be RealSpaceAxis.
        metadata :
            A dictionary defining wave function metadata. All items will be added to the
            metadata of measurements derived from the waves. The electron energy [eV]
            is read from the metadata; without it, or with None, the waves have no
            scalar energy, as for a probe built with several energies.

        Returns
        -------
        wave_functions : Waves
            The created wave functions.
        """
        if metadata is None:
            raise ValueError("metadata must be provided to create Waves")

        energy = metadata.get("energy")
        reciprocal_space = metadata.get("reciprocal_space", False)

        x_axis, y_axis = axes_metadata[-2], axes_metadata[-1]

        if isinstance(x_axis, RealSpaceAxis) and isinstance(y_axis, RealSpaceAxis):
            sampling = x_axis.sampling, y_axis.sampling
        else:
            raise ValueError()

        return cls(
            array,
            sampling=sampling,
            energy=energy,
            reciprocal_space=reciprocal_space,
            ensemble_axes_metadata=axes_metadata[:-2],
            metadata=metadata,
        )

    def _as_diffraction_patterns(self) -> DiffractionPatterns:
        """The Fourier coefficients of reciprocal-space waves, as unshifted
        diffraction patterns on spatial-frequency axes [1/Å]. The exports shift
        them directly: they are unshifted by construction, so the warning of
        `DiffractionPatterns` about unshifted exports does not apply."""
        return DiffractionPatterns(
            self.array,
            sampling=self.reciprocal_space_sampling,
            fftshift=False,
            ensemble_axes_metadata=self.ensemble_axes_metadata,
            metadata=copy(self.metadata),
        )

    def to_hyperspy(self, transpose: bool = True):
        """Convert to a Hyperspy signal, see `ArrayObject.to_hyperspy`.

        Reciprocal-space waves are exported as described under `reciprocal_space` in
        `Waves`.
        """
        if self.reciprocal_space:
            return self._as_diffraction_patterns()._fftshifted().to_hyperspy(transpose)
        return super().to_hyperspy(transpose)

    def to_data_array(self):
        """Convert to a xarray DataArray, see `ArrayObject.to_data_array`.

        Reciprocal-space waves are exported as described under `reciprocal_space` in
        `Waves`.
        """
        if self.reciprocal_space:
            return self._as_diffraction_patterns()._fftshifted().to_data_array()
        return super().to_data_array()

    def to_quantem(self):
        """Convert to a quantem Dataset, see `ArrayObject.to_quantem`.

        Reciprocal-space waves are exported as described under `reciprocal_space` in
        `Waves`.
        """
        if self.reciprocal_space:
            return self._as_diffraction_patterns()._fftshifted().to_quantem()
        return super().to_quantem()

    def convolve(
        self,
        kernel: np.ndarray,
        axes_metadata: Optional[list[AxisMetadata]] = None,
        out_space: str = "in_space",
        in_place: bool = False,
    ) -> Waves:
        """Convolve the wave-function array with a given array.

        Parameters
        ----------
        kernel : numpy.ndarray
            Array to be convolved with.
        axes_metadata : list of AxisMetadata, optional
            Metadata for the resulting convolved array. Needed only if the given array
            has more than two dimensions.
        out_space : str, optional
            Space in which the convolved array is represented. Options are
            'reciprocal_space' and 'real_space' (default is the space of the
            wave functions).
        in_place : bool, optional
            If True, the array representing the waves may be modified in-place.

        Returns
        -------
        convolved : Waves
            The convolved wave functions.
        """

        if out_space == "in_space":
            fourier_space_out = self.reciprocal_space
        elif out_space in ("reciprocal_space", "real_space"):
            fourier_space_out = out_space == "reciprocal_space"
        else:
            raise ValueError

        if axes_metadata is None:
            axes_metadata = []

        if (len(kernel.shape) - 2) != len(axes_metadata):
            raise ValueError("provide axes metadata for each ensemble axis")

        waves = self.ensure_reciprocal_space(overwrite_x=in_place)
        waves_dims = tuple(range(len(kernel.shape) - 2))
        kernel_dims = tuple(
            range(
                len(kernel.shape) - 2,
                len(waves.array.shape) - 2 + len(kernel.shape) - 2,
            )
        )

        kernel = _expand_dims(kernel, axis=kernel_dims)
        array = _expand_dims(waves._array, axis=waves_dims)

        xp = get_array_module(self.device)

        kernel = xp.array(kernel)

        if in_place and (array.shape == kernel.shape):
            array *= kernel
        else:
            array = array * kernel

        if not fourier_space_out:
            array = ifft2(array, overwrite_x=in_place)

        d = waves._copy_kwargs(exclude=("array",))
        d["reciprocal_space"] = fourier_space_out
        d["array"] = array
        d["ensemble_axes_metadata"] = axes_metadata + d["ensemble_axes_metadata"]
        return waves.__class__(**d)

    def normalize(self, space: str = "reciprocal", in_place: bool = False) -> Waves:
        """Normalize the wave functions in real or reciprocal space.

        Parameters
        ----------
        space : str
            Should be one of 'real' or 'reciprocal' (default is 'reciprocal'). Defines
            whether the wave function should be normalized such that the intensity sums
            to one in real or reciprocal space.
        in_place : bool, optional
            If True, the array representing the waves may be modified in-place.

        Returns
        -------
        normalized_waves : Waves
            The normalized wave functions.
        """
        transform = _WavesNormalization(space=space, in_place=in_place)
        return transform.apply(self)

    def tile(self, repetitions: tuple[int, int], renormalize: bool = False) -> Waves:
        """Tile the wave functions. Can only be applied in real space.

        Parameters
        ----------
        repetitions : two int
            The number of repetitions of the wave functions along the `x`- and `y`-axes.
        renormalize : bool, optional
            If True, preserve the total intensity of the wave function
            (default is False).

        Returns
        -------
        tiled_wave_functions : Waves
            The tiled wave functions.
        """

        xp = get_array_module(self.device)

        if self.reciprocal_space:
            raise NotImplementedError

        if self.is_lazy:
            tile_func = da.tile
        else:
            tile_func = xp.tile

        array = tile_func(self.array, (1,) * len(self.ensemble_shape) + repetitions)

        if hasattr(array, "rechunk"):
            array = array.rechunk(array.chunks[:-2] + (-1, -1))

        kwargs = self._copy_kwargs(exclude=("array", "extent"))
        kwargs["array"] = array

        if renormalize:
            # A Python scalar, not a NumPy one and not a 0-d array: under NEP 50
            # both of those take part in promotion, so dividing a complex64 wave
            # by them returns complex128 -- silently doubling the precision and
            # the memory of the result, against the configured precision. A
            # Python int leaves the dtype alone. It also keeps the divisor off
            # the device, which is what let a dask array and a Metal array meet
            # here as operands neither of them could accept.
            kwargs["array"] /= int(np.prod(repetitions))

        return self.__class__(**kwargs)

    def crop(
        self,
        extent: tuple[float, float],
        offset: tuple[float, float] = (0.0, 0.0),
        centered: bool = False,
    ) -> Waves:
        """Crop the wave functions to a smaller extent in real space.

        Parameters
        ----------
        extent : tuple of float
            Extent of the rectangular cropping region in `x` and `y` [Å].
        offset : tuple of float, optional
            Lower corner of the cropping region in `x` and `y` [Å] (default is
            (0, 0)). Ignored if `centered` is True.
        centered : bool, optional
            If True, the cropping region is centered on the wave functions instead
            of using `offset` (default is False).

        Returns
        -------
        cropped_waves : Waves
            The cropped wave functions.
        """
        if self.reciprocal_space:
            raise NotImplementedError("crop can only be applied in real space")

        if centered and offset != (0.0, 0.0):
            raise ValueError("offset is not used when centered is True")
        elif centered:
            offset = (
                self.extent[0] / 2 - extent[0] / 2,
                self.extent[1] / 2 - extent[1] / 2,
            )

        if extent[0] > self.extent[0] or extent[1] > self.extent[1]:
            raise ValueError("extent must not be larger than the current extent")

        offset_gpts = (
            int(np.round(self.base_shape[0] * offset[0] / self.extent[0])),
            int(np.round(self.base_shape[1] * offset[1] / self.extent[1])),
        )
        new_shape = (
            int(np.round(self.base_shape[0] * extent[0] / self.extent[0])),
            int(np.round(self.base_shape[1] * extent[1] / self.extent[1])),
        )

        if min(new_shape) < 1:
            raise ValueError(
                f"extent {tuple(extent)} Å is smaller than one grid point of the waves"
            )
        if min(offset_gpts) < 0 or any(
            o + n > b for o, n, b in zip(offset_gpts, new_shape, self.base_shape)
        ):
            raise ValueError(
                f"the cropping region (offset {tuple(offset)} Å, extent "
                f"{tuple(extent)} Å) is not within the waves"
            )

        array = self.array[
            ...,
            offset_gpts[0] : offset_gpts[0] + new_shape[0],
            offset_gpts[1] : offset_gpts[1] + new_shape[1],
        ]

        kwargs = self._copy_kwargs(exclude=("array", "extent"))
        kwargs["array"] = array
        return self.__class__(**kwargs)

    def window(
        self,
        window: str | tuple = "hann",
        margin: float | tuple[float, float] = 0.0,
    ) -> Waves:
        """Apply a separable real-space window function to the wave functions,
        optionally after first cropping a margin from each side.

        Windowing tapers the wave functions to (near-)zero at the edges before a
        Fourier transform, suppressing the truncation-rod streaks a hard-edged,
        finite (non-periodic) structure would otherwise produce in its diffraction
        pattern. See :func:`scipy.signal.windows.get_window` for the available
        window functions.

        Parameters
        ----------
        window : str or tuple, optional
            The window function to apply, as accepted by
            :func:`scipy.signal.windows.get_window` (default is `'hann'`). Use
            `None` to disable windowing (only the `margin` crop is applied, if
            given).
        margin : float or tuple of float, optional
            Margin cropped from each side in `x` and `y` [Å] before windowing
            (default is 0.0, i.e. no cropping). A single float applies the same
            margin to both axes.

        Returns
        -------
        windowed_waves : Waves
            The windowed (and optionally cropped) wave functions.
        """
        if isinstance(margin, (int, float)):
            margin = (float(margin), float(margin))

        waves = self
        if margin[0] != 0.0 or margin[1] != 0.0:
            waves = waves.crop(
                extent=(
                    waves.extent[0] - 2 * margin[0],
                    waves.extent[1] - 2 * margin[1],
                ),
                centered=True,
            )

        if window is None:
            return waves

        if waves.reciprocal_space:
            raise NotImplementedError("window can only be applied in real space")

        taper = _window_taper(window, waves.base_shape, waves.array)

        kwargs = waves._copy_kwargs(exclude=("array",))
        kwargs["array"] = waves.array * taper
        return waves.__class__(**kwargs)

    def ensure_reciprocal_space(self, overwrite_x: bool = False) -> Waves:
        """Transform to reciprocal space if the wave functions are represented in real
        space.

        Parameters
        ----------
        overwrite_x : bool, optional
            If True, modify the array in place; otherwise a copy is created
            (default is False).

        Returns
        -------
        waves_in_reciprocal_space : Waves
            The wave functions in reciprocal space.
        """

        if self.reciprocal_space:
            return self

        d = self._copy_kwargs(exclude=("array",))
        d["array"] = fft2(self.array, overwrite_x=overwrite_x)
        d["reciprocal_space"] = True
        return self.__class__(**d)

    def ensure_real_space(self, overwrite_x: bool = False) -> Waves:
        """Transform to real space if the wave functions are represented in reciprocal
        space.

        Parameters
        ----------
        overwrite_x : bool, optional
            If True, modify the array in place; otherwise a copy is created
            (default is False).

        Returns
        -------
        waves_in_real_space : Waves
            The wave functions in real space.
        """

        if not self.reciprocal_space:
            return self

        d = self._copy_kwargs(exclude=("array",))
        d["array"] = ifft2(self.array, overwrite_x=overwrite_x)
        d["reciprocal_space"] = False
        waves = self.__class__(**d)
        return waves

    def _in_configured_precision(self) -> Waves:
        # The multislice algorithm runs in the configured precision.
        dtype = get_dtype(complex=True)
        if self.array.dtype == dtype:
            return self

        d = self._copy_kwargs(exclude=("array",))
        d["array"] = self.array.astype(dtype)
        return self.__class__(**d)

    def phase_shift(self, amount: float) -> Waves:
        """Shift the phase of the wave functions.

        Parameters
        ----------
        amount : float
            Amount of phase shift [rad].

        Returns
        -------
        phase_shifted_waves : Waves
            The shifted wave functions.
        """

        def _phase_shift(array):
            # np.exp of a Python complex is a NumPy complex128 scalar, which
            # under NEP 50 promotes complex64 waves to complex128 (and that
            # dtype is refused outright by the Metal backend). The factor is a
            # host scalar in the waves' own dtype, which every backend and dask
            # multiply into the array without changing its dtype.
            factor = np.exp(1.0j * amount).astype(array.dtype)
            return factor * array

        d = self._copy_kwargs(exclude=("array",))
        d["array"] = _phase_shift(self.array)
        return self.__class__(**d)

    def to_images(self, convert_complex: Optional[str] = None) -> Images:
        """The complex array of the wave functions at the image plane.

        Returns
        -------
        images : Images
            The wave functions as an image.
        """
        waves = self.ensure_real_space()
        # The inverse FFT of reciprocal-space waves is already a new array.
        array = waves.array.copy() if waves is self else waves.array
        metadata = copy(waves.metadata)
        metadata["label"] = "intensity"
        metadata["units"] = "arb. unit"

        images = Images(
            array,
            sampling=waves._valid_sampling,
            ensemble_axes_metadata=waves.ensemble_axes_metadata,
            metadata=metadata,
        )

        if not convert_complex:
            return images

        if convert_complex in ("intensity", "phase", "real", "imag"):
            return getattr(images, convert_complex)()
        else:
            raise ValueError(
                "convert_complex must be one of 'intensity', 'phase', 'real', 'imag'"
            )

    def intensity(self) -> Images:
        """Calculate the intensity of the wave functions.

        Returns
        -------
        intensity_images : Images
            The intensity of the wave functions.
        """
        return self.to_images(convert_complex="intensity")

    def phase(self) -> Images:
        """Calculate the phase of the wave functions.

        Returns
        -------
        phase_images : Images
            The phase of the wave functions.
        """
        return self.to_images(convert_complex="phase")

    def real(self) -> Images:
        """Calculate the real part of the wave functions.

        Returns
        -------
        real_images : Images
            The real part of the wave functions.
        """
        return self.to_images(convert_complex="real")

    def imag(self) -> Images:
        """Calculate the imaginary part of the wave functions.

        Returns
        -------
        imaginary_images : Images
            The imaginary part of the wave functions.
        """
        return self.to_images(convert_complex="imag")

    def depth_profile(
        self,
        projection_axis: str = "y",
        depth: Optional[float] = None,
        convert_complex: str = "intensity",
    ) -> Images:
        """Create a depth profile by projecting wave functions along a spatial axis.

        Requires wave functions with a thickness dimension, i.e. from a multislice
        simulation with ``exit_planes``.

        Parameters
        ----------
        projection_axis : str
            Spatial axis to project (sum) along. ``"y"`` (default) produces an
            x–z cross-section; ``"x"`` produces a y–z cross-section.
        depth : float, optional
            If given, project only over a finite slab of this thickness [Å],
            centered on the midpoint of the projected axis. The number of grid
            points is rounded to the nearest integer. If ``None``, the full
            extent is projected.
        convert_complex : str
            How to convert the complex wave function before projecting. One of
            ``"intensity"`` (default), ``"phase"``, ``"real"``, or ``"imag"``.

        Returns
        -------
        depth_profile : Images
            2D image(s) with the remaining spatial axis as the first base axis
            and the depth (z) as the second, with one z row per exit plane.
            The z sampling is the exit-plane spacing. Since images have no
            coordinate offset, z is measured from the first exit plane (the
            entrance surface, z = 0, for integer ``exit_planes``). Any
            additional ensemble axes (e.g. scan positions) are preserved.
        """
        thickness_idx = None
        for i, ax in enumerate(self.ensemble_axes_metadata):
            if isinstance(ax, ThicknessAxis):
                thickness_idx = i
                break

        if thickness_idx is None:
            raise ValueError(
                "Wave functions must have a ThicknessAxis (use exit_planes "
                "in the potential to record waves at each slice)."
            )

        if projection_axis not in ("x", "y"):
            raise ValueError("projection_axis must be 'x' or 'y'.")

        if convert_complex in ("domain_coloring", "none", None):
            images = self.to_images(convert_complex=None)
        else:
            images = self.to_images(convert_complex=convert_complex)
        array = images.array

        if projection_axis == "y":
            sum_axis = -1
            spatial_sampling = self.sampling[0]
            spatial_gpts = self.gpts[0]
        else:
            sum_axis = -2
            spatial_sampling = self.sampling[1]
            spatial_gpts = self.gpts[1]

        if depth is not None:
            proj_sampling = self.sampling[1] if projection_axis == "y" else self.sampling[0]
            proj_gpts = self.gpts[1] if projection_axis == "y" else self.gpts[0]
            n = max(1, min(proj_gpts, round(depth / proj_sampling)))
            start = (proj_gpts - n) // 2
            slices = [slice(None)] * len(array.shape)
            slices[sum_axis] = slice(start, start + n)
            array = array[tuple(slices)]

        array = array.sum(axis=sum_axis)

        xp = get_array_module(array)
        if hasattr(array, "rechunk"):
            array = da.moveaxis(array, thickness_idx, -1)
        else:
            array = xp.moveaxis(array, thickness_idx, -1)

        thickness_values = np.array(
            self.ensemble_axes_metadata[thickness_idx].values, dtype=float
        )
        n_z = len(thickness_values)
        if n_z > 1:
            # One row per exit plane: n_z points spanning [t_0, t_{n_z-1}] are
            # separated by n_z - 1 intervals. For uniformly spaced exit planes
            # this is exactly their spacing.
            z_sampling = (thickness_values[-1] - thickness_values[0]) / (n_z - 1)
            if not np.allclose(np.diff(thickness_values), z_sampling):
                warnings.warn(
                    "The exit planes are not uniformly spaced (thicknesses "
                    f"{np.round(thickness_values, 3).tolist()} Å), but the depth "
                    "profile has a uniform z-axis with their mean spacing "
                    f"({z_sampling:.3f} Å); intermediate rows are not drawn at "
                    "their exact thickness. Use exit_planes that evenly divide "
                    "the number of slices for an exact z-axis."
                )
        else:
            z_sampling = thickness_values[0] if thickness_values[0] > 0 else 1.0

        remaining_metadata = [
            ax
            for i, ax in enumerate(self.ensemble_axes_metadata)
            if i != thickness_idx
        ]

        metadata = copy(self.metadata)
        metadata["label"] = convert_complex
        metadata["units"] = "arb. unit"

        return Images(
            array,
            sampling=(spatial_sampling, z_sampling),
            ensemble_axes_metadata=remaining_metadata,
            metadata=metadata,
        )

    def show_depth_profile(
        self,
        projection_axis: str = "y",
        depth: Optional[float] = None,
        convert_complex: str = "intensity",
        z_scale: float = 1.0,
        slice_lines: bool = False,
        ax=None,
        cbar: bool = False,
        cmap: Optional[str] = None,
        vmin: Optional[float] = None,
        vmax: Optional[float] = None,
        power: float = 1.0,
        common_color_scale: bool = False,
        explode: bool | Sequence[int] = (),
        figsize: Optional[tuple[int, int]] = None,
        title: bool | str = True,
        **kwargs,
    ) -> Visualization:
        """Show a depth propagation profile of the wave functions.

        Requires wave functions with a thickness dimension, i.e. from a multislice
        simulation with ``exit_planes``.

        Parameters
        ----------
        projection_axis : str
            Spatial axis to project (sum) along. ``"y"`` (default) produces an
            x–z cross-section; ``"x"`` produces a y–z cross-section.
        depth : float, optional
            If given, project only over a finite slab of this thickness [Å],
            centered on the midpoint of the projected axis. The number of grid
            points is rounded to the nearest integer. If ``None``, the full
            extent is projected.
        convert_complex : str
            How to convert the complex wave function before projecting. One of
            ``"intensity"`` (default), ``"phase"``, ``"real"``, or ``"imag"``.
        z_scale : float
            Scaling factor for the z-axis relative to the spatial axis.
            Values less than 1 compress the z-axis, making panels of thick
            specimens more compact. Default is 1.0 (equal scaling).
        slice_lines : bool
            If True, draw horizontal lines at slice boundaries. Default is
            False.
        ax : matplotlib.axes.Axes, optional
            If given the plot is added to the axis.
        cbar : bool, optional
            Add a colorbar to the plot. Default is False.
        cmap : str, optional
            Matplotlib colormap name.
        vmin : float, optional
            Minimum of the intensity color scale.
        vmax : float, optional
            Maximum of the intensity color scale.
        power : float
            Show image on a power scale.
        common_color_scale : bool, optional
            If True, all images in a grid share the same color scale.
        explode : bool or sequence of int, optional
            If True, create a grid of images for ensemble items.
        figsize : two int, optional
            Figure size as (width, height) in inches.
        title : bool or str, optional
            Column title for the images.
        **kwargs
            Additional keyword arguments passed to the show method.

        Returns
        -------
        visualization : Visualization
        """
        profile = self.depth_profile(
            projection_axis=projection_axis,
            depth=depth,
            convert_complex=convert_complex,
        )

        if figsize is None and ax is None:
            spatial_extent = profile.extent[0]
            z_extent = profile.extent[1]

            if explode is True or (isinstance(explode, Sequence) and explode):
                n_panels = (
                    profile.ensemble_shape[0] if profile.ensemble_shape else 1
                )
            else:
                n_panels = 1

            visual_ratio = (z_extent * z_scale) / spatial_extent
            panel_width = 3.0
            panel_height = panel_width * visual_ratio
            if panel_height < 1.0:
                panel_width = min(5.0, 1.0 / visual_ratio)
                panel_height = panel_width * visual_ratio
            elif panel_height > 8.0:
                panel_height = 8.0
                panel_width = panel_height / visual_ratio

            figsize = (
                panel_width * n_panels + 1.0 * n_panels + 0.5,
                max(2.5, panel_height + 1.5),
            )

        from abtem.visualize import Visualization

        viz_complex = convert_complex if convert_complex in (
            "domain_coloring", "none", None
        ) else "none"

        visualization = Visualization(
            measurement=profile,
            ax=ax,
            common_scale=common_color_scale,
            figsize=figsize,
            title=title,
            aspect=False,
            share_x=True,
            share_y=True,
            explode=explode,
            overlay=(),
            interactive=True,
            value_limits=(vmin, vmax),
            power=power,
            cmap=cmap,
            cbar=cbar,
            convert_complex=viz_complex,
            **kwargs,
        )

        spatial_label = "x" if projection_axis == "y" else "y"
        visualization.set_xlabel(f"{spatial_label} [Å]")
        visualization.set_ylabel("z [Å]")

        # The profile's z-axis starts at 0 with row i centred on
        # i * sampling; shift it so that row i is centred on the thickness of
        # exit plane i, which need not start at 0 for explicit exit_planes.
        z_offset = float(
            next(
                ax_meta.values[0]
                for ax_meta in self.ensemble_axes_metadata
                if isinstance(ax_meta, ThicknessAxis)
            )
        )
        for idx in np.ndindex(visualization.axes.shape):
            artist = visualization.artists[idx]
            xlim = artist.get_xlim()
            ylim = artist.get_ylim()
            artist.set_extent(
                (xlim[0], xlim[1], ylim[0] + z_offset, ylim[1] + z_offset)
            )

        visualization.adjust_coordinate_limits_to_artists()

        for idx in np.ndindex(visualization.axes.shape):
            visualization.axes[idx].set_aspect(z_scale)

        if slice_lines:
            thickness_idx = None
            for i, ax_meta in enumerate(self.ensemble_axes_metadata):
                if isinstance(ax_meta, ThicknessAxis):
                    thickness_idx = i
                    break
            if thickness_idx is not None:
                z_positions = self.ensemble_axes_metadata[thickness_idx].values
                for idx in np.ndindex(visualization.axes.shape):
                    for z in z_positions:
                        visualization.axes[idx].axhline(
                            z, color="white", linewidth=0.5, alpha=0.5
                        )

        return visualization

    def downsample(
        self,
        max_angle: str | float = "cutoff",
        gpts: Optional[tuple[int, int]] = None,
        normalization: Optional[str] = None,
    ) -> Waves:
        """Downsample the wave functions to a lower maximum scattering angle.

        The normalization of the wave functions is kept: with the normalization of
        ``PlaneWave()``, where the wave function takes a value of one everywhere, the
        pixel values are preserved; with that of ``PlaneWave(normalize=True)``, which
        ``Probe`` waves have, the reciprocal space intensity keeps its sum.

        Parameters
        ----------
        max_angle : {'cutoff', 'valid'} or float, optional
            Controls the downsampling of the wave functions.

                ``cutoff`` :
                    Downsample to the antialias cutoff scattering angle (default).

                ``valid`` :
                    Downsample to the largest rectangle that fits inside the circle with
                    a radius defined by the antialias cutoff scattering angle.

                float :
                    Downsample to a maximum scattering angle specified by a float
                    [mrad].

        gpts : two int, optional
            Number of grid points of the wave functions after downsampling.
            If given, `max_angle` is not used.

        normalization : {'values', 'amplitude'}, optional
            Deprecated. Overrides what is preserved: ``values`` the pixel values,
            ``amplitude`` the total amplitude. By default the normalization of the
            waves is kept, as described above.

        Returns
        -------
        downsampled_waves : Waves
            The downsampled wave functions.
        """

        waves = self.ensure_real_space().no_base_chunks()
        xp = get_array_module(waves.array)

        if gpts is None:
            gpts = waves._gpts_within_angle(max_angle)

        normalization = _deprecated_normalization(
            normalization,
            "Waves.downsample",
            "The normalization of the waves is kept by default.",
        ) or Waves._fft_resampling_normalization(waves.metadata)
        if waves.is_lazy:
            array = da.map_blocks(
                fft_interpolate,
                waves.array,
                new_shape=gpts,
                normalization=normalization,
                chunks=waves._lazy_array.chunks[:-2] + gpts,
                meta=xp.array((), dtype=get_dtype(complex=True)),
            )
        else:
            array = fft_interpolate(
                waves._eager_array, new_shape=gpts, normalization=normalization
            )

        kwargs = waves._copy_kwargs(exclude=("array",))
        kwargs["array"] = array
        kwargs["sampling"] = (
            waves._valid_extent[0] / gpts[0],
            waves._valid_extent[1] / gpts[1],
        )
        kwargs["metadata"].update(waves._resampling_metadata(gpts))
        downsampled = self.__class__(**kwargs)
        if self.reciprocal_space:
            return downsampled.ensure_reciprocal_space()
        return downsampled

    @staticmethod
    def _diffraction_pattern_fft(array, normalize, reciprocal_space):
        """Compute the (un-cropped) FFT that all diffraction-pattern flavours
        (full/cutoff/valid crop, real or complex, block-direct or not) are
        derived from. Factored out of ``_diffraction_pattern`` so it can be
        shared (and cached) across several downstream cropping calls that
        differ only in ``new_gpts``/``return_complex``/``fftshift``.

        A reciprocal-space ``array`` already holds these Fourier coefficients:
        it is only normalized, into a new array as the FFT would return.
        """
        if normalize:
            array = array / float(np.prod(array.shape[-2:]))
        elif reciprocal_space:
            array = array.copy()

        return array if reciprocal_space else fft2(array, overwrite_x=False)

    @staticmethod
    def _diffraction_pattern_from_fft(fft_array, new_gpts, return_complex, fftshift):
        """Crop/intensity/shift an already-computed FFT (see
        ``_diffraction_pattern_fft``) into the requested diffraction pattern.
        This part is comparatively cheap, so sharing the FFT above across
        multiple detectors is what makes a second (or third) radial
        detector nearly free.
        """
        xp = get_array_module(fft_array)

        array = fft_array
        if array.shape[-2:] != new_gpts:
            array = fft_crop(array, new_shape=array.shape[:-2] + new_gpts)

        if not return_complex:
            array = abs2(array)

        if fftshift:
            return xp.fft.fftshift(array, axes=(-1, -2))

        return array

    @staticmethod
    def _diffraction_pattern(
        array, new_gpts, return_complex, fftshift, normalize, reciprocal_space
    ):
        fft_array = Waves._diffraction_pattern_fft(array, normalize, reciprocal_space)
        return Waves._diffraction_pattern_from_fft(
            fft_array, new_gpts=new_gpts, return_complex=return_complex, fftshift=fftshift
        )

    @staticmethod
    def _fft_resampling_normalization(metadata) -> str:
        """What `fft_interpolate` preserves when resampling waves with this metadata:
        the pixel values of waves with the normalization of ``PlaneWave()``, otherwise
        the reciprocal space intensity, as `diffraction_patterns` takes the waves."""
        if Waves._diffraction_pattern_should_normalize(metadata):
            return "values"
        return "amplitude"

    @staticmethod
    def _diffraction_pattern_should_normalize(metadata, renormalize=True):
        """Whether ``diffraction_patterns`` should renormalize the intensity
        for the given ``metadata`` (see its ``renormalize`` parameter).
        Factored out so callers sharing a diffraction-pattern FFT across
        several detectors (see ``abtem.core.fft.share_diffraction_pattern_fft``)
        can compute the same boolean the shared FFT must be keyed on.
        """
        if renormalize and "normalization" in metadata:
            if metadata["normalization"] == "values":
                return True
            elif metadata["normalization"] != "reciprocal_space":
                raise RuntimeError(
                    f"normalization {metadata['normalization']} not recognized"
                )
        return False

    @contextlib.contextmanager
    def _share_diffraction_pattern_fft(self, renormalize: bool = True):
        """Precompute this waves object's diffraction-pattern FFT once and
        share it with every ``detector.detect(self)`` call made inside this
        block, instead of each detector computing its own (see
        ``abtem.core.fft.share_diffraction_pattern_fft``).

        Wrap exactly a loop over several detectors that are known, by
        construction, to see this exact, not-yet-mutated waves object --
        e.g. one pass over several detectors at a fixed multislice depth.
        Do not mutate ``self.array`` (e.g. run a multislice step) while this
        block is active.
        """
        normalize = self._diffraction_pattern_should_normalize(
            self.metadata, renormalize
        )
        with share_diffraction_pattern_fft(
            self,
            normalize,
            lambda: self._diffraction_pattern_fft(
                self.array, normalize, self.reciprocal_space
            ),
        ):
            yield

    def diffraction_patterns(
        self,
        max_angle: Optional[str | float] = "cutoff",
        # max_frequency: str | float = None,
        block_direct: bool | float = False,
        fftshift: bool = True,
        parity: str = "odd",
        return_complex: bool = False,
        renormalize: bool = True,
    ) -> DiffractionPatterns:
        """Calculate the intensity of the wave functions at the diffraction plane.

        Parameters
        ----------
        max_angle : {'cutoff', 'valid', 'full'} or float
            Control the maximum scattering angle of the diffraction patterns.

                ``cutoff`` :
                    Downsample to the antialias cutoff scattering angle (default).

                ``valid`` :
                    Downsample to the largest rectangle that fits inside the circle with
                    a radius defined by the antialias cutoff scattering angle.

                ``full`` :
                    The diffraction patterns are not cropped, and hence the antialiased
                    region is included.

                float :
                    Downsample to a maximum scattering angle specified by a float
                    [mrad].

        block_direct : bool or float, optional
            If True, block the direct beam: the bright-field disk and a margin for a
            probe with a semiangle cutoff, otherwise the zero-frequency pixel (the rule
            is in ``DiffractionPatterns._apply_block_direct``). If given as a float,
            masks up to that scattering angle [mrad]. Default is False.
        fftshift : bool, optional
            If False, do not shift the direct beam to the center of the diffraction
            patterns (default is True).
        parity : {'same', 'even', 'odd', 'none'}
            The parity of the shape of the diffraction patterns. Default is 'odd', so
            that the shape of the diffraction pattern is odd with the zero at the
            middle.
        renormalize : bool, optional
            If true and the wave function intensities were normalized to sum to the
            number of pixels in real space, i.e. the default normalization of a plane
            wave, the intensities are to sum to one in reciprocal space.
        return_complex : bool
            If True, return complex-valued diffraction patterns (i.e. the wave function
            in reciprocal space) (default is False).

        Returns
        -------
        diffraction_patterns : DiffractionPatterns
            The diffraction pattern(s).
        """
        if max_angle is None:
            max_angle = "full"

        new_gpts = self._gpts_within_angle(max_angle, parity=parity)
        diffraction_patterns = self._diffraction_patterns(
            new_gpts,
            fftshift=fftshift,
            return_complex=return_complex,
            renormalize=renormalize,
        )

        return diffraction_patterns._apply_block_direct(block_direct)

    def _diffraction_patterns(
        self,
        new_gpts: tuple[int, int],
        fftshift: bool = True,
        return_complex: bool = False,
        renormalize: bool = True,
    ) -> DiffractionPatterns:
        """The diffraction patterns cropped to `new_gpts` pixels around the zero
        frequency, without blocking the direct beam (see `diffraction_patterns`).
        """
        xp = get_array_module(self.array)

        metadata = copy(self.metadata)
        metadata["label"] = "intensity"
        metadata["units"] = "arb. unit"

        normalize = self._diffraction_pattern_should_normalize(metadata, renormalize)

        if self.is_lazy:
            # Declare the precision the blocks return, which follows the waves
            # as in the eager branch: complex128 waves give float64 patterns
            # under a float32 configuration. A declared dtype below the blocks'
            # would make later dask reductions (e.g. sum) accumulate in it.
            dtype = (
                self.array.dtype
                if return_complex
                else np.finfo(self.array.dtype).dtype
            )

            array = self.no_base_chunks()._lazy_array
            pattern = da.map_blocks(
                self._diffraction_pattern,
                array,
                new_gpts=new_gpts,
                fftshift=fftshift,
                return_complex=return_complex,
                normalize=normalize,
                reciprocal_space=self.reciprocal_space,
                chunks=array.chunks[:-2] + ((new_gpts[0],), (new_gpts[1],)),
                meta=xp.array((), dtype=dtype),
            )
        else:
            # Reuse the FFT precomputed for this exact ``self`` by an
            # enclosing ``share_diffraction_pattern_fft(self, ...)`` (see
            # abtem.core.fft), if one is active -- e.g. another detector
            # evaluated against the same waves in the same detection pass.
            # Only the FFT is shared; cropping/intensity/shift below still
            # runs per call, so this is bit-for-bit identical to calling
            # ``_diffraction_pattern`` directly.
            fft_array = get_shared_diffraction_pattern_fft(
                self,
                normalize,
                lambda: self._diffraction_pattern_fft(
                    self.array, normalize, self.reciprocal_space
                ),
            )
            pattern = self._diffraction_pattern_from_fft(
                fft_array,
                new_gpts=new_gpts,
                return_complex=return_complex,
                fftshift=fftshift,
            )

        diffraction_patterns = DiffractionPatterns(
            pattern,
            sampling=(
                self.reciprocal_space_sampling[0],
                self.reciprocal_space_sampling[1],
            ),
            fftshift=fftshift,
            ensemble_axes_metadata=self.ensemble_axes_metadata,
            metadata=metadata,
        )

        return diffraction_patterns

    def elastic_diffuse_diffraction_patterns(self, **kwargs):
        """Elastic, diffuse and total diffraction intensity from frozen-phonon
        exit waves. See
        :func:`abtem.measurements.elastic_diffuse_diffraction_patterns` for full
        documentation."""
        from abtem.measurements import elastic_diffuse_diffraction_patterns

        return elastic_diffuse_diffraction_patterns(self, **kwargs)

    def phonon_loss_diffraction_patterns(self, **kwargs):
        """Energy-resolved phonon-loss diffraction patterns from frozen-phonon
        exit waves. See
        :func:`abtem.measurements.phonon_loss_diffraction_patterns` for full
        documentation."""
        from abtem.measurements import phonon_loss_diffraction_patterns

        return phonon_loss_diffraction_patterns(self, **kwargs)

    def apply_ctf(
        self, ctf: Optional[CTF] = None, max_batch: int | str = "auto", **kwargs: Any
    ) -> Waves:
        """Apply the aberrations and apertures of a contrast transfer function to the
        wave functions.

        Parameters
        ----------
        ctf : CTF, optional
            Contrast transfer function to be applied. For a multi-energy ensemble
            of wave functions it is evaluated for each energy member at its own
            wavelength; its energy must then be unset, or a distribution of
            exactly the ensemble's energies. Only the energy values are matched:
            the ensemble's own weights decide its ensemble mean, and those of the
            CTF's distribution are not used.
        max_batch : int, optional
            The number of wave functions in each chunk of the Dask array. If 'auto'
            (default), the batch size is automatically chosen based on the abtem user
            configuration settings "dask.chunk-size" and "dask.chunk-size-gpu".
        kwargs :
            Provide the parameters of the contrast transfer function as keyword
            arguments (see :class:`.CTF`).

        Returns
        -------
        aberrated_waves : Waves
            The wave functions with the contrast transfer function applied.
        """

        if ctf is None:
            ctf = CTF(**kwargs)

        # The energies are matched and checked in
        # `BaseTransferFunction._match_ensemble`; a multi-energy ensemble is then
        # evaluated one energy at a time, each at its own wavelength.
        waves = self.apply_transform(ctf, max_batch=max_batch)
        assert isinstance(waves, Waves)  # Type narrowing for MyPy
        return waves

    @staticmethod
    def _stack_over_transitions(measurements, transition_potentials):
        """Stack one detector's measurements over the transition-potential axis."""
        if len(measurements) == 1:
            return reduce_ensemble(measurements[0])

        axis_metadata = OrdinalAxis(
            label="Z, n, l",
            values=tuple(
                ",".join(
                    (
                        str(transition_potential.metadata["Z"]),
                        str(transition_potential.metadata["n"]),
                        str(transition_potential.metadata["l"]),
                    )
                )
                for transition_potential in transition_potentials
            ),
            tex_label=r"$Z, n, \ell$",
        )
        return reduce_ensemble(stack_array_object(measurements, axis_metadata))

    def transition_potential_multislice(
        self,
        potential: BasePotential,
        transition_potentials: BaseTransitionPotential | list[BaseTransitionPotential],
        detectors: Optional[BaseDetector | list[BaseDetector]] = None,
        sites: Optional[SliceIndexedAtoms | Atoms] = None,
        **multislice_func_kwargs,
    ) -> Waves | BaseMeasurements:
        """Run the inelastic multislice algorithm from these wave functions; see
        :meth:`Probe.transition_potential_scan` for the parameters."""
        if not isinstance(transition_potentials, (list, tuple)):
            transition_potentials = [transition_potentials]

        _refuse_unsupported_core_loss_options(multislice_func_kwargs)

        potential = validate_potential(potential, self)

        # Resolve sites from the potential's atoms before it is potentially
        # pre-built into a bare PotentialArray below, which carries no atoms
        # and would otherwise make site extraction fail (abTEM issue #340).
        # With sites=None, a frozen-phonon ensemble gets the sites of each of
        # its configurations, which the multislice pairs with that
        # configuration's slices (abTEM issue #581). Resolved once for the
        # ensemble, every configuration ionised the first one's atoms.
        sites = _resolve_scattering_sites(potential, sites)

        potential = _prebuild_reused_potential(potential, self)

        # One entry per transition potential, each a list over detectors. The
        # expensive part -- the elastic multislice and forming the scattered
        # waves -- is shared across detectors, so an EELS aperture and an
        # angle-unrestricted (EDX) detector can be filled in a single pass.
        per_transition: list[list[Waves | BaseMeasurements]] = []
        for transition_potential in transition_potentials:
            multislice_transform = MultisliceTransform(
                potential=potential,
                detectors=detectors,
                multislice_func=transition_potential_multislice_and_detect,
                transition_potential=transition_potential,
                sites=sites,
                **multislice_func_kwargs,
            )
            new_measurements = self.apply_transform(multislice_transform)
            if not isinstance(new_measurements, list):
                new_measurements = [new_measurements]
            per_transition.append(new_measurements)

        num_detectors = len(per_transition[0])
        if any(len(entry) != num_detectors for entry in per_transition):
            raise RuntimeError(
                "every transition potential must produce the same number of "
                "measurements"
            )

        if num_detectors > 1:
            return [
                self._stack_over_transitions(
                    [entry[i] for entry in per_transition], transition_potentials
                )
                for i in range(num_detectors)
            ]

        measurements = [entry[0] for entry in per_transition]

        if len(measurements) > 1:
            axis_metadata = OrdinalAxis(
                label="Z, n, l",
                values=tuple(
                    ",".join(
                        (
                            str(transition_potential.metadata["Z"]),
                            str(transition_potential.metadata["n"]),
                            str(transition_potential.metadata["l"]),
                        )
                    )
                    for transition_potential in transition_potentials
                ),
                tex_label=r"$Z, n, \ell$",
            )

            assert isinstance(measurements, list)
            stacked_measurements = stack_array_object(
                measurements,
                axis_metadata,
            )
        else:
            stacked_measurements = measurements[0]

        return reduce_ensemble(stacked_measurements)

    def ionization_multislice(
        self,
        potential: BasePotential,
        transition_potentials: BaseTransitionPotential | list[BaseTransitionPotential],
        sites: Optional[SliceIndexedAtoms | Atoms] = None,
        **multislice_func_kwargs,
    ) -> Waves | BaseMeasurements:
        """Ionisation probability accumulated through an elastic multislice.

        Integrates the wave intensity against the effective local ionisation
        potential at every slice rather than scattering and propagating a wave
        per site per final state. Equivalent for a measurement that collects all
        scattering angles, which is the case for X-ray emission, and much
        cheaper; see
        :func:`~abtem.inelastic.core_loss.effective_ionization_multislice_and_detect`.

        Parameters
        ----------
        potential : BasePotential
            The elastic potential.
        transition_potentials : BaseTransitionPotential or list of BaseTransitionPotential
            Transition potential(s) of the ionised subshell(s).
        sites : SliceIndexedAtoms or Atoms, optional
            The ionised atoms. Taken from the potential if not given.

        Returns
        -------
        measurement : BaseMeasurements
            Ionisation probability per incident electron.
        """
        from abtem.detectors import IonizationDetector
        from abtem.inelastic.core_loss import (
            effective_ionization_multislice_and_detect,
        )

        if not isinstance(transition_potentials, (list, tuple)):
            transition_potentials = [transition_potentials]

        potential = validate_potential(potential, self)
        # Per configuration for a frozen-phonon ensemble, as in
        # ionization_scan's transition-potential route (abTEM issue #581).
        sites = _resolve_scattering_sites(potential, sites)
        potential = _prebuild_reused_potential(potential, self)

        measurements: list[Waves | BaseMeasurements] = []
        for transition_potential in transition_potentials:
            multislice_transform = MultisliceTransform(
                potential=potential,
                detectors=[IonizationDetector()],
                multislice_func=effective_ionization_multislice_and_detect,
                transition_potential=transition_potential,
                sites=sites,
                **multislice_func_kwargs,
            )
            new_measurements = self.apply_transform(multislice_transform)
            assert isinstance(new_measurements, (Waves, BaseMeasurements))
            measurements.append(new_measurements)

        if len(measurements) == 1:
            return measurements[0]

        axis_metadata = OrdinalAxis(
            label="Z, n, l",
            values=tuple(
                ",".join(
                    (
                        str(transition_potential.metadata["Z"]),
                        str(transition_potential.metadata["n"]),
                        str(transition_potential.metadata["l"]),
                    )
                )
                for transition_potential in transition_potentials
            ),
            tex_label=r"$Z, n, \ell$",
        )
        return reduce_ensemble(stack_array_object(measurements, axis_metadata))

    def multislice(
        self,
        potential: Atoms | BasePotential,
        detectors: Optional[BaseDetector | list[BaseDetector]] = None,
        **multislice_func_kwargs,
    ) -> Waves | BaseMeasurements | list[Waves | BaseMeasurements]:
        """Propagate and transmit wave function through the provided potential using the
        multislice algorithm. When detector(s) are given, output will be the
        corresponding measurement.

        Parameters
        ----------
        potential : BasePotential or ASE.Atoms
            The potential through which to propagate the wave function. Optionally atoms
            can be directly given.
        detectors : BaseDetector or list of BaseDetector, optional
            A detector or a list of detectors defining how the wave functions should be
            converted to measurements after running the multislice algorithm.
            See `abtem.measurements.detect` for a list of implemented detectors. If
            not given, returns the wave functions themselves.
        potential_chunk_size : int or str, optional
            Number of potential slices to build and hold in memory at once.
            ``"auto"`` (default) selects a size based on the available memory
            budget. Smaller values reduce peak memory at the cost of more
            build overhead. Can be set globally via the
            ``potential.slice-chunk-size`` configuration key.
        **multislice_func_kwargs
            Additional keyword arguments passed to the multislice function.

        Returns
        -------
        detected_waves : BaseMeasurements or list of BaseMeasurements
            The detected measurement (if detector(s) given).
        exit_waves : Waves
            Wave functions at the exit plane(s) of the potential
            (if no detector(s) given).
        """
        potential = validate_potential(potential, self)
        potential = _prebuild_reused_potential(potential, self)

        multislice_transform = MultisliceTransform(
            potential=potential, detectors=detectors, **multislice_func_kwargs
        )

        waves = multislice_transform.apply(self)

        return reduce_ensemble(waves)

    def scan(
        self,
        scan: BaseScan | np.ndarray,
        potential: Optional[Atoms | BasePotential] = None,
        detectors: Optional[BaseDetector | list[BaseDetector]] = None,
        max_batch: int | str = "auto",
        **multislice_func_kwargs,
    ) -> Waves | BaseMeasurements | list[Waves | BaseMeasurements]:
        """Run the multislice algorithm from probe wave functions over the provided
        scan.

        Parameters
        ----------
        scan : BaseScan or np.ndarray
            Positions of the probe wave functions.
        potential : BasePotential or Atoms, optional
            The scattering potential. If not given, the shifted wave functions are
            returned without running the multislice algorithm.
        detectors : BaseDetector, list of BaseDetector, optional
            A detector or a list of detectors defining how the wave functions should be
            converted to measurements after running the multislice algorithm. If not
            given, the exit wave functions are returned (equivalent to
            :class:`WavesDetector`).
            See abtem.measurements.detect for a list of implemented detectors.
        max_batch : int, optional
            The number of wave functions in each chunk of the Dask array.
            If 'auto' (default), the batch size is automatically chosen based on the
            abtem user configuration settings "dask.chunk-size" and
            "dask.chunk-size-gpu".
        **multislice_func_kwargs
            Additional keyword arguments passed to the multislice function.

        Returns
        -------
        detected_waves : BaseMeasurements or list of BaseMeasurements
            The detected measurement (if detector(s) given).
        exit_waves : Waves
            Wave functions at the exit plane(s) of the potential
            (if no detector(s) given).
        """
        scan = validate_scan(scan)

        waves = scan.apply(self, max_batch=max_batch)

        if potential is None:
            return waves

        measurements = waves.multislice(
            potential=potential, detectors=detectors, **multislice_func_kwargs
        )

        return measurements

    def show(self, convert_complex: str = "intensity", **kwargs) -> Visualization:
        """Show the wave-function intensities.

        kwargs :
            Keyword arguments for `abtem.measurements.Images.show`.
        """
        return self.to_images(convert_complex=convert_complex).show(**kwargs)


class EnergyEnsemble(EnsembleFromDistributions):
    """
    Wraps electron energy for use inside the WavesBuilder ensemble machinery.

    Accepts a scalar float, a list/array of floats, or a
    :class:`.BaseDistribution`.  When a single value is given, the object
    behaves like a plain scalar.  When multiple values are given, it acts as
    an ensemble axis and causes :class:`.WavesBuilder` subclasses to produce
    output with a leading :class:`.EnergyAxis`.

    The :attr:`energy` property returns:

    * ``float`` — for a scalar energy or a single-element sequence.
    * :class:`.BaseDistribution` — for a genuine multi-energy ensemble.
    * ``None`` — if no energy has been set.
    """

    def __init__(self, energy=None):
        self._energy = self._validate(energy)
        super().__init__(distributions=("energy",))

    @staticmethod
    def _validate(energy):
        """A one-value distribution is stored as its float."""
        if energy is None:
            return None
        energy = validate_distribution(energy)
        if isinstance(energy, BaseDistribution) and len(energy) == 1:
            return float(energy.values[0])
        return energy

    @property
    def energy(self):
        """Return the energy value(s).

        Returns
        -------
        float
            The scalar energy [eV] if a single value was given.
        BaseDistribution
            The full distribution if multiple values were given.
        None
            If no energy has been set.
        """
        return self._energy

    @energy.setter
    def energy(self, value):
        self._energy = self._validate(value)

    @property
    def ensemble_axes_metadata(self) -> list:
        from abtem.core.axes import EnergyAxis
        e = self.energy
        if isinstance(e, BaseDistribution):
            return [
                EnergyAxis.from_distribution(
                    e, values=tuple(float(v) for v in e.values)
                )
            ]
        return []


def validate_energy(energy) -> EnergyEnsemble:
    """Convert energy (float, list, distribution, or EnergyEnsemble) to EnergyEnsemble."""
    if isinstance(energy, EnergyEnsemble):
        return energy
    return EnergyEnsemble(energy)


class WavesBuilder(BaseWaves, Ensemble, CopyMixin, EqualityMixin):
    def __init__(
        self,
        ensemble_names: tuple[str, ...],
        device: str | None,
        tilt: TiltType2D = (0.0, 0.0),
    ):
        self._ensemble_names = ensemble_names
        self._device = validate_device(device)
        self.tilt = validate_tilt(tilt)
        super().__init__()

    @property
    def tilt(self):
        """The small-angle tilt of applied to the free-space propagator [mrad]."""
        return self._tilt

    @tilt.setter
    def tilt(self, value):
        self._tilt = validate_tilt(value)

    @abstractmethod
    def build(self, *args, **kwargs) -> Waves:
        pass

    def apply_transform(
        self, transform, max_batch: int | str = "auto", lazy: bool = True
    ):
        # Resolve VRAM-aware batch size *before* building so that
        # _build_validated receives the correct probe count and creates
        # the right dask chunks.  If we let max_batch="auto" reach
        # _build_validated it falls back to the dask.chunk-size-gpu config
        # (512 MB default → batch≈2 at 4096²), ignoring free CUDA memory.
        if max_batch == "auto" and self._device == "gpu":
            from abtem.core.chunks import estimate_scan_batch_size

            max_batch = estimate_scan_batch_size(self.gpts, self.dtype, "gpu")

        built = self.build(lazy=lazy, max_batch=max_batch)
        # Keep _device so that ArrayObject.apply_transform can select the
        # synchronous scheduler for GPU work and propagate device to outputs.
        built._device = self._device
        return built.apply_transform(transform, max_batch=max_batch)

    def check_can_build(self):
        """Check whether the wave functions can be built."""
        self.grid.check_is_defined()
        self.accelerator.check_is_defined()

    @property
    def _valid_energy(self) -> float:
        """Electron acceleration energy [eV]. Uses accelerator.energy directly to
        bypass the energy property override in subclasses (which may return
        EnergyEnsemble rather than a scalar float)."""
        from abtem.core.energy import EnergyUndefinedError

        if self.accelerator.energy is None:
            raise EnergyUndefinedError("Energy is not defined")
        return self.accelerator.energy

    @property
    def _ensembles(self):
        # "energy" is special-cased to read the private EnergyEnsemble wrapper
        # directly: the public `.energy` property (defined by subclasses)
        # unwraps it to a plain float/BaseDistribution for external
        # consumers, but the ensemble machinery here needs the wrapper
        # itself (it has `.ensemble_shape`, `.ensemble_axes_metadata`, etc.).
        return {
            name: self._energy if name == "energy" else getattr(self, name)
            for name in self._ensemble_names
        }

    @property
    def _ensemble_shapes(self):
        return tuple(ensemble.ensemble_shape for ensemble in self._ensembles.values())

    @property
    def ensemble_shape(self):
        """Shape of the ensemble axes of the waves."""
        return tuple(itertools.chain(*self._ensemble_shapes))

    @property
    def ensemble_axes_metadata(self) -> list[AxisMetadata]:
        """List of AxisMetadata of the ensemble axes."""
        return list(
            itertools.chain(
                *tuple(
                    ensemble.ensemble_axes_metadata
                    for ensemble in self._ensembles.values()
                )
            )
        )

    def _chunk_splits(self):
        shapes = (0,) + tuple(
            len(ensemble_shape) for ensemble_shape in self._ensemble_shapes
        )
        cumulative_shapes = np.cumsum(shapes)
        return [
            (cumulative_shapes[i], cumulative_shapes[i + 1])
            for i in range(len(cumulative_shapes) - 1)
        ]

    def _arg_splits(self):
        shapes = (0,)
        for arg_split, ensemble in zip(self._chunk_splits(), self._ensembles.values()):
            shapes += (len(ensemble._partition_args(1, lazy=True)),)
        cumulative_shapes = np.cumsum(shapes)
        return [
            (cumulative_shapes[i], cumulative_shapes[i + 1])
            for i in range(len(cumulative_shapes) - 1)
        ]

    def _partition_args(self, chunks=(1,), lazy: bool = True):
        if chunks is None:
            chunks = self._default_ensemble_chunks
            chunks = validate_chunks(
                self.ensemble_shape,
                chunks,
                max_elements="auto",
                dtype=get_dtype(complex=True),
                device=self.device,
            )

        chunks = validate_chunks(self.ensemble_shape, chunks, device=self.device)

        args = ()
        for arg_split, ensemble in zip(self._chunk_splits(), self._ensembles.values()):
            arg_chunks = chunks[slice(*arg_split)]
            args += ensemble._partition_args(arg_chunks, lazy=lazy)
            # print(args)

        return args

    @classmethod
    def _from_partitioned_args_func(
        cls,
        *args,
        partials: dict[str, Callable],
        arg_splits,
        ndims: int,
        **kwargs,
    ) -> np.ndarray:
        args = unpack_blockwise_args(args)
        for arg_split, (name, partial_item) in zip(arg_splits, partials.items()):
            kwargs[name] = partial_item(*args[slice(*arg_split)]).item()

        if "semiangle_cutoff" in kwargs and "aperture" in kwargs:
            del kwargs["semiangle_cutoff"]

        new_probe = cls(
            **kwargs,
        )
        # Not _wrap_with_array(new_probe) (ndims=None default -> len(new_probe.
        # ensemble_shape)): a reconstructed sub-ensemble can keep non-trivial
        # structure even for a single block -- a GridScan position stays a
        # (1, 1) grid, not a squeezed (), unlike a scalar energy value -- so
        # new_probe.ensemble_shape does not reliably reflect "one block along
        # each of the combined ensemble axes this call fills". Use the fixed,
        # combined axis count instead, matching ensemble_blocks's own out_ind.
        wrapped_new_probe = _wrap_with_array(new_probe, ndims)
        return wrapped_new_probe

    def _from_partitioned_args(self, *args, **kwargs):
        partials = {
            name: ensemble._from_partitioned_args()
            for name, ensemble in self._ensembles.items()
        }

        ndims = len(self.ensemble_shape)
        kwargs = self._copy_kwargs(exclude=tuple(self._ensembles.keys()))
        return partial(
            self._from_partitioned_args_func,
            partials=partials,
            arg_splits=self._arg_splits(),
            ndims=ndims,
            **kwargs,
        )

    @property
    def _default_ensemble_chunks(self) -> tuple:
        # Collect per-ensemble default chunks so each ensemble can specify its own
        return tuple(
            c
            for ensemble in self._ensembles.values()
            for c in ensemble._default_ensemble_chunks
        )

    @property
    def device(self) -> str:
        """The device where the waves are created."""
        return self._device

    @property
    def shape(self) -> tuple[int, ...]:
        """Shape of the waves."""
        return self.ensemble_shape + self.base_shape

    @property
    def base_shape(self) -> tuple[int, int]:
        """Shape of the base axes of the waves."""
        return self._valid_gpts

    @property
    def axes_metadata(self) -> AxesMetadataList:
        """List of AxisMetadata."""
        return AxesMetadataList(
            self.ensemble_axes_metadata + self.base_axes_metadata, self.shape
        )

    @staticmethod
    @abstractmethod
    def _calculate_array(waves_builder: WavesBuilder) -> np.ndarray:
        pass

    def _build_validated(
        self, lazy: Optional[bool] = None, max_batch: int | str = "auto"
    ) -> Waves:
        self.check_can_build()

        lazy = validate_lazy(lazy)
        array: np.ndarray | da.core.Array
        if lazy:
            if isinstance(max_batch, numbers.Integral):
                max_batch = int(max_batch * np.prod(self._valid_gpts))
            elif max_batch == "auto" and self.device == "gpu":
                # Query free CUDA memory to pick a probe batch that fits in
                # VRAM.  The config-based fallback (dask.chunk-size-gpu,
                # default 512 MB) gives only ~2 probes at 4096², which is
                # far below the GPU-optimal batch size.
                from abtem.core.chunks import estimate_scan_batch_size

                n_probes = estimate_scan_batch_size(self.gpts, self.dtype, "gpu")
                max_batch = int(n_probes * np.prod(self._valid_gpts))

            chunks = self._default_ensemble_chunks + self._valid_gpts

            valid_chunks = validate_chunks(
                shape=self.ensemble_shape + self.gpts,
                chunks=chunks,
                max_elements=max_batch,
                dtype=self.dtype,
                device=self.device,
            )

            blocks = self.ensemble_blocks(chunks=valid_chunks[:-2])

            xp = get_array_module(self.device)

            calculate_array = self._calculate_array
            gpts = self.gpts
            assert gpts is not None

            def _calculate_array_block(
                block: np.ndarray, block_info=None
            ) -> np.ndarray:
                # _calculate_array's per-block result can omit a size-1
                # placeholder axis for an ensemble member that is already
                # fully resolved to a scalar within this block (e.g. one
                # energy value out of several, each its own chunk) -- it
                # only has to be aware of the axes it itself iterates over.
                # da.map_blocks still declares that axis as part of this
                # block's own *logical* chunk shape (from `blocks.chunks`),
                # so reshape here rather than require every _calculate_array
                # override to track it. Read the declared chunk shape from
                # block_info rather than block.shape: `blocks` is an
                # object-dtype array whose per-task wrapping (_wrap_with_
                # array) always produces a raw (1,)*ndims array regardless
                # of how many logical ensemble values that one task's chunk
                # actually covers (adjust_chunks in ensemble_blocks can make
                # those differ, e.g. one unsplit block covering every value
                # of an axis) -- block.shape would be wrong whenever they do.
                # reshape on its own only guarantees equal total size, not
                # equal non-1 dimensions in the same order -- e.g. (2, 3, 2)
                # reshapes into (3, 2, 2) without error, silently remapping
                # real data across axes. Only inserting or resizing size-1
                # axes is actually safe here, so assert that explicitly:
                # every non-1 dimension of the two shapes must already
                # match, in order, before reshape is allowed to run.
                result = calculate_array(block)
                chunk_shape = tuple(
                    end - start for start, end in block_info[0]["array-location"]
                )
                expected_shape = chunk_shape + gpts
                if result.shape != expected_shape:
                    non1_result = tuple(d for d in result.shape if d != 1)
                    non1_expected = tuple(d for d in expected_shape if d != 1)
                    if non1_result != non1_expected:
                        # not an assert, which `python -O` removes
                        raise RuntimeError(
                            f"cannot safely reshape {result.shape} to "
                            f"{expected_shape}: non-size-1 dimensions differ"
                        )
                    result = result.reshape(expected_shape)
                return result

            array = da.map_blocks(
                _calculate_array_block,
                blocks,
                meta=xp.array((), dtype=get_dtype(complex=True)),
                new_axis=tuple_range(length=2, offset=len(self.ensemble_shape)),
                chunks=blocks.chunks + self.gpts,
                block_info=True,
            )

        else:
            array = self._calculate_array(self)

        waves = Waves(
            array,
            energy=self.accelerator.energy,
            extent=self.extent,
            reciprocal_space=False,
            metadata=self.metadata,
            ensemble_axes_metadata=self.ensemble_axes_metadata,
        )

        waves = reduce_ensemble(waves)
        return waves


class PlaneWave(WavesBuilder):
    """Represents electron probe wave functions for simulating experiments with a plane-
    wave probe, such as HRTEM and SAED.

    Parameters
    ----------
    extent : two float, optional
        Lateral extent of the wave function [Å].
    gpts : two int, optional
        Number of grid points describing the wave function.
    sampling : two float, optional
        Lateral sampling of the wave functions [Å]. If 'gpts' is also given, will be
        ignored.
    energy : float or list of float, optional
        Electron energy [eV]. A single float gives a standard single-energy
        simulation. A list or array of floats runs the simulation at each
        energy in turn and returns output with a leading :class:`.EnergyAxis`
        ensemble dimension. If not provided, the energy must be inferred from
        attached wave functions.
    normalize : bool, optional
        If true, normalizes the wave function such that its reciprocal space intensity
        sums to one. If false, the
        wave function takes a value of one everywhere.
    tilt : two float, optional
        Small-angle beam tilt [mrad] (default is (0., 0.)). Implemented by shifting the
        wave functions at every slice.
    device : str, optional
        The wave functions are stored on this device ('cpu' or 'gpu'). The default is
        determined by the user configuration.
    """

    def __init__(
        self,
        extent: Optional[float | tuple[float, float]] = None,
        gpts: Optional[int | tuple[int, int]] = None,
        sampling: Optional[float | tuple[float, float]] = None,
        energy: float | list | np.ndarray | None = None,
        normalize: bool = False,
        tilt: tuple[float, float] = (0.0, 0.0),
        device: Optional[str] = None,
    ):
        self._grid = Grid(extent=extent, gpts=gpts, sampling=sampling)
        self._energy = validate_energy(energy)
        _e = self._energy.energy
        self._accelerator = Accelerator(energy=_e if not isinstance(_e, BaseDistribution) else None)

        self._normalize = normalize
        device = validate_device(device)

        super().__init__(ensemble_names=("tilt", "energy"), device=device, tilt=tilt)

    @property
    def tilt(self):
        """The small-angle tilt of applied to the free-space propagator [mrad]."""
        return self._tilt

    @tilt.setter
    def tilt(self, value):
        self._tilt = validate_tilt(value)

    @property
    def energy(self):
        return self._energy.energy

    @energy.setter
    def energy(self, value):
        self._energy = validate_energy(value)
        _e = self._energy.energy
        self._accelerator.energy = _e if not isinstance(_e, BaseDistribution) else None

    def check_can_build(self):
        self.grid.check_is_defined()
        if self.accelerator.energy is None and self._energy.energy is None:
            raise RuntimeError("Energy is not defined")

    @property
    def metadata(self):
        metadata = {
            "energy": self.accelerator.energy,
            **self._tilt.metadata,
            "normalization": ("reciprocal_space" if self._normalize else "values"),
        }
        return metadata

    @property
    def normalize(self):
        """True if the created waves are normalized in reciprocal space."""
        return self._normalize

    @staticmethod
    def _calculate_array(waves_builder) -> np.ndarray:
        if hasattr(waves_builder, "item"):
            waves_builder = waves_builder.item()

        xp = get_array_module(waves_builder.device)

        # Multi-energy case: iterate over energies and stack results
        if (
            waves_builder.accelerator.energy is None
            and waves_builder._energy.energy is not None
        ):
            arrays = []
            for e_val in waves_builder._energy.energy.values:
                e_float = float(e_val)
                if waves_builder.normalize:
                    arr = xp.full(
                        waves_builder.gpts,
                        1 / np.prod(waves_builder.gpts),
                        dtype=get_dtype(complex=True),
                    )
                else:
                    arr = xp.ones(waves_builder.gpts, dtype=get_dtype(complex=True))
                single_waves = Waves(
                    arr,
                    energy=e_float,
                    extent=waves_builder.extent,
                    metadata={**waves_builder.metadata, "energy": e_float},
                    reciprocal_space=False,
                )
                single_waves = waves_builder.tilt.apply(single_waves)
                arrays.append(single_waves._eager_array)
            # Energy is the last ensemble axis: insert it after the other ensemble
            # dims, which is not the first when the tilt is an ensemble.
            stack_axis = len(waves_builder.ensemble_shape) - len(
                waves_builder._energy.ensemble_shape
            )
            return xp.stack(arrays, axis=stack_axis)

        if waves_builder.normalize:
            array = xp.full(
                waves_builder.gpts,
                1 / np.prod(waves_builder.gpts),
                dtype=get_dtype(complex=True),
            )

        else:
            array = xp.ones(waves_builder.gpts, dtype=get_dtype(complex=True))

        waves = Waves(
            array,
            energy=waves_builder.accelerator.energy,
            extent=waves_builder.extent,
            metadata=waves_builder.metadata,
            reciprocal_space=False,
        )

        waves = waves_builder.tilt.apply(waves)

        return waves._eager_array

    def build(
        self,
        lazy: Optional[bool] = None,
        max_batch: int | str = "auto",
    ) -> Waves:
        """Build plane-wave wave functions.

        Parameters
        ----------
        lazy : bool, optional
            If True, create the wave functions lazily, otherwise, calculate instantly.
            If not given, defaults to the setting in the user configuration file.
        max_batch : int or str, optional
            The number of wave functions in each chunk of the Dask array.
            If 'auto' (default), the batch size is automatically chosen based on the
            abtem user configuration settings "dask.chunk-size" and
            "dask.chunk-size-gpu".

        Returns
        -------
        plane_waves : Waves
            The wave functions.
        """

        waves = self._build_validated(lazy=lazy, max_batch=max_batch)

        return waves

    def multislice(
        self,
        potential: BasePotential | Atoms,
        detectors: Optional[BaseDetector] = None,
        max_batch: int | str = "auto",
        lazy: Optional[bool] = None,
        **multislice_func_kwargs,
    ) -> BaseMeasurements | Waves | list[BaseMeasurements | Waves]:
        """Run the multislice algorithm, after building the plane-wave wave function as
        needed. The grid of the wave functions will be set to the grid of the potential.

        Parameters
        ----------
        potential : BasePotential, Atoms
            The potential through which to propagate the wave function.
            Optionally atoms can be directly given.
        detectors : Detector, list of detectors, optional
            A detector or a list of detectors defining how the wave functions should be
            converted to measurements after running the multislice algorithm.
        max_batch : int, optional
            The number of wave functions in each chunk of the Dask array.
            If 'auto' (default), the batch size is automatically chosen based on the
            abtem user configuration settings "dask.chunk-size" and
            "dask.chunk-size-gpu", and divided so that the output of a block, one for
            every exit plane of the potential, fits the chunk size.
        lazy : bool, optional
            If True, create the wave functions lazily, otherwise, calculate instantly.
            If None, this defaults to the setting in the user configuration file.
        potential_chunk_size : int or str, optional
            Number of potential slices to build and hold in memory at once.
            ``"auto"`` (default) selects a size based on the available memory
            budget. Smaller values reduce peak memory at the cost of more
            build overhead. Can be set globally via the
            ``potential.slice-chunk-size`` configuration key.
        **multislice_func_kwargs
            Additional keyword arguments passed to the multislice function.

        Returns
        -------
        measurements : BaseMeasurements or ComputableList of BaseMeasurements
            The detected measurement (if detector(s) given).
        exit_waves : Waves
            Wave functions at the exit plane(s) of the potential
            (if no detector(s) given).
        """
        potential = validate_potential(potential)

        self.grid.match(potential)

        max_batch = _max_batch_with_exit_planes(self, potential, detectors, max_batch)

        waves = self._build_validated(lazy=lazy, max_batch=max_batch)

        # Give each energy its own dask chunk, so the energies are propagated as
        # separate tasks rather than one after another within a task (see
        # abtem.array._calculate_new_array_per_energy).
        if waves.is_lazy:
            from abtem.core.axes import EnergyAxis
            for i, ax in enumerate(waves.ensemble_axes_metadata):
                if isinstance(ax, EnergyAxis) and len(ax.values) > 1:
                    chunks = list(waves._lazy_array.chunks)
                    chunks[i] = (1,) * len(ax.values)
                    waves = waves.rechunk(tuple(chunks))
                    break

        multislice = MultisliceTransform(potential, detectors, **multislice_func_kwargs)

        measurements = multislice.apply(waves)

        return reduce_ensemble(measurements)

    def ionization_multislice(
        self,
        potential: BasePotential | Atoms,
        transition_potentials: BaseTransitionPotential | list[BaseTransitionPotential],
        sites: Optional[SliceIndexedAtoms | Atoms] = None,
        max_batch: int | str = "auto",
        lazy: Optional[bool] = None,
        **multislice_func_kwargs,
    ) -> BaseMeasurements | Waves:
        """Ionisation probability of a plane wave passing through the potential.

        The plane-wave counterpart of :meth:`abtem.Probe.ionization_scan`. With
        an incident plane wave of unit intensity the result is the ionisation
        cross-section per unit area, which is the natural way to obtain absolute
        cross-sections; a probe scan gives the position-resolved map instead.

        Uses the effective local ionisation potential, which is exact for a
        measurement collecting all scattering angles -- what X-ray emission
        requires. Pass the result to :meth:`abtem.XrayDetector.to_counts` to
        convert it into detected counts.

        Parameters
        ----------
        potential : BasePotential or Atoms
            The scattering potential.
        transition_potentials : BaseTransitionPotential or list of BaseTransitionPotential
            Transition potential(s) of the ionised subshell(s). Give ``epsilon``
            as an :class:`~abtem.EnergyIntegral` to integrate over the edge.
        sites : SliceIndexedAtoms or Atoms, optional
            The ionised atoms. Taken from the potential if not given.
        max_batch : int or str, optional
            Chunk size for the wave functions.
        lazy : bool, optional
            Build a lazy dask graph instead of computing eagerly.

        Returns
        -------
        measurement : BaseMeasurements
            Ionisation probability per incident electron.
        """
        potential = validate_potential(potential)
        self.grid.match(potential)

        waves = self._build_validated(lazy=lazy, max_batch=max_batch)

        return waves.ionization_multislice(
            potential=potential,
            transition_potentials=transition_potentials,
            sites=sites,
            **multislice_func_kwargs,
        )


class Probe(WavesBuilder):
    """Represents electron-probe wave functions for simulating experiments with a
    convergent beam, such as CBED and STEM.

    Parameters
    ----------
    semiangle_cutoff : float, optional
        The cutoff semiangle of the aperture [mrad]. A cutoff of 0 gives a parallel
        beam (a plane wave); scanning it needs an explicit scan `sampling` or `gpts`.
        Ignored if a custom aperture is given.
    extent : float or two float, optional
        Lateral extent of wave functions [Å] in `x` and `y` directions. If a single
        float is given, both are set equal.
    gpts : two ints, optional
        Number of grid points describing the wave functions.
    sampling : two float, optional
        Lateral sampling of wave functions [Å]. If 'gpts' is also given, will be
        ignored.
    energy : float or list of float, optional
        Electron energy [eV]. A single float gives a standard single-energy
        simulation. A list or array of floats runs the simulation at each
        energy in turn and returns output with a leading :class:`.EnergyAxis`
        ensemble dimension. If not provided, the energy must be inferred from
        attached wave functions.
    soft : bool, optional
        If True, the edge of the default aperture is softened (default is True). Ignored
        if a custom aperture is given.
    tilt : two float, two 1D :class:`.BaseDistribution`, 2D :class:`.BaseDistribution`,
    optional
        Small-angle beam tilt [mrad]. This value should generally not exceed one degree.
    device : str, optional
        The probe wave functions will be build and stored on this device
        ('cpu' or 'gpu'). The default is determined by the user configuration.
    aperture : BaseAperture, optional
        An optional custom aperture. The provided aperture should be a subtype of
        :class:`.BaseAperture`.
    aberrations : dict or Aberrations
        The phase aberrations as a dictionary.
    transforms : list of :class:`.WaveTransform`
        A list of additional wave function transforms which will be applied after
        creation of the probe wave functions.
    kwargs :
        Provide the aberrations as keyword arguments, forwarded to the
        :class:`.Aberrations`.
    """

    def __init__(
        self,
        semiangle_cutoff: Optional[float] = None,
        extent: Optional[float | tuple[float, float]] = None,
        gpts: Optional[int | tuple[int, int]] = None,
        sampling: Optional[float | tuple[float, float]] = None,
        energy: float | list | np.ndarray | None = None,
        soft: bool = True,
        tilt: TiltType2D = (0.0, 0.0),
        device: Optional[str] = None,
        aperture: Optional[BaseAperture] = None,
        aberrations: Optional[Aberrations | dict] = None,
        scan_positions: Optional[BaseScan] = None,
        metadata: Optional[dict] = None,
        **kwargs,
    ):
        self._energy = validate_energy(energy)
        _e = self._energy.energy
        self._accelerator = Accelerator(energy=_e if not isinstance(_e, BaseDistribution) else None)

        if (semiangle_cutoff is not None) and (aperture is not None):
            if not np.allclose(aperture.semiangle_cutoff, semiangle_cutoff):
                raise ValueError(
                    "provide only one of `semiangle_cutoff` or `aperture`",
                    aperture.semiangle_cutoff,
                    semiangle_cutoff,
                )

        if semiangle_cutoff is None:
            semiangle_cutoff = 30.0

        if aperture is None:
            aperture = Aperture(semiangle_cutoff=semiangle_cutoff, soft=soft)

        aperture._accelerator = self._accelerator

        if aberrations is None:
            aberrations = {}

        if isinstance(aberrations, dict):
            aberrations = Aberrations(energy=_e if not isinstance(_e, BaseDistribution) else None, **aberrations, **kwargs)

        aberrations._accelerator = self._accelerator
        self._grid = Grid(extent=extent, gpts=gpts, sampling=sampling)

        self._aperture = aperture
        self._aberrations = aberrations

        self._metadata = {} if metadata is None else metadata

        if scan_positions is None:
            scan_positions = CustomScan(np.zeros((0, 2)), squeeze=True)

        self._scan_positions = scan_positions

        self.accelerator.match(self.aperture)

        ensemble_names = (
            "tilt",
            "aberrations",
            "aperture",
            "scan_positions",
            "energy",
        )

        super().__init__(ensemble_names=ensemble_names, device=device, tilt=tilt)

    @property
    def energy(self):
        return self._energy.energy

    @energy.setter
    def energy(self, value):
        self._energy = validate_energy(value)
        _e = self._energy.energy
        self._accelerator.energy = _e if not isinstance(_e, BaseDistribution) else None

    def check_can_build(self):
        self.grid.check_is_defined()
        if self.accelerator.energy is None and self._energy.energy is None:
            raise RuntimeError("Energy is not defined")

    @property
    def scan_positions(self) -> BaseScan:
        """The position(s) of the probe."""
        return self._scan_positions

    @scan_positions.setter
    def scan_positions(self, scan_positions: Sequence | BaseScan):
        self._scan_positions = validate_scan(scan_positions)

    @property
    def soft(self):
        """True if the aperture has a soft edge."""
        return self.aperture.soft

    @classmethod
    def _from_ctf(cls, ctf, **kwargs):
        if (ctf.angular_spread != 0.0) or (ctf.focal_spread != 0.0):
            raise ValueError("The CTF should have a zero focal or angular spread.")

        return cls(
            semiangle_cutoff=ctf.semiangle_cutoff,
            soft=ctf.soft,
            aberrations=ctf.aberration_coefficients,
            **kwargs,
        )

    @property
    def ctf(self):
        """Contrast transfer function describing the probe."""
        return CTF(
            aberration_coefficients=self.aberrations.aberration_coefficients,
            semiangle_cutoff=self.semiangle_cutoff,
            energy=self.energy,
        )

    @property
    def semiangle_cutoff(self):
        """The semiangle cutoff [mrad]."""
        return self.aperture.semiangle_cutoff

    @semiangle_cutoff.setter
    def semiangle_cutoff(self, value):
        self.aperture.semiangle_cutoff = value

    @property
    def aperture(self) -> BaseAperture:
        """Condenser or probe-forming aperture."""
        return self._aperture

    @aperture.setter
    def aperture(self, aperture: Aperture):
        self._aperture = aperture

    @property
    def aberrations(self) -> Aberrations:
        """Phase aberrations of the probe wave functions."""
        return self._aberrations

    @aberrations.setter
    def aberrations(self, aberrations: Aberrations):
        self._aberrations = aberrations

    @property
    def metadata(self) -> dict:
        """Metadata describing the probe wave functions."""
        return {
            **self._metadata,
            "energy": self.accelerator.energy,
            **self.aperture.metadata,
            **self._tilt.metadata,
        }

    @staticmethod
    def _calculate_array(waves_builder) -> np.ndarray:
        if hasattr(waves_builder, "item"):
            waves_builder = waves_builder.item()

        xp = get_array_module(waves_builder.device)

        # Multi-energy case: iterate over energies and stack results.
        # NOTE: aperture and aberrations share waves_builder._accelerator (set in
        # __init__: aberrations._accelerator = self._accelerator), so mutating
        # _accelerator.energy propagates to all three. try/finally guarantees
        # restoration even on exceptions.
        if (
            waves_builder.accelerator.energy is None
            and waves_builder._energy.energy is not None
        ):
            kernel = waves_builder.scan_positions._evaluate_kernel(waves_builder)
            arrays = []
            original_energy = waves_builder._accelerator.energy
            try:
                for e_val in waves_builder._energy.energy.values:
                    e_float = float(e_val)
                    waves_builder._accelerator.energy = e_float
                    single_waves = Waves(
                        kernel.copy(),
                        energy=e_float,
                        extent=waves_builder.extent,
                        metadata={**waves_builder.metadata, "energy": e_float},
                        reciprocal_space=True,
                        ensemble_axes_metadata=waves_builder.scan_positions.ensemble_axes_metadata,
                    )
                    single_waves = waves_builder.aperture.apply(single_waves)
                    single_waves = waves_builder.tilt.apply(single_waves)
                    single_waves = waves_builder.aberrations.apply(single_waves)
                    single_waves = single_waves.normalize()
                    single_waves = single_waves.ensure_real_space()
                    arrays.append(single_waves._eager_array)
            finally:
                waves_builder._accelerator.energy = original_energy
            # Energy is the last ensemble axis; insert it after the non-energy ensemble dims
            stack_axis = len(waves_builder.ensemble_shape) - len(waves_builder._energy.ensemble_shape)
            return xp.stack(arrays, axis=stack_axis)

        array = waves_builder.scan_positions._evaluate_kernel(waves_builder)

        waves = Waves(
            array,
            energy=waves_builder.accelerator.energy,
            extent=waves_builder.extent,
            metadata=waves_builder.metadata,
            reciprocal_space=True,
            ensemble_axes_metadata=waves_builder.scan_positions.ensemble_axes_metadata,
        )

        waves = waves_builder.aperture.apply(waves)

        waves = waves_builder.tilt.apply(waves)

        waves = waves_builder.aberrations.apply(waves)

        waves = waves.normalize()

        waves = waves.ensure_real_space()

        return waves._eager_array

    def build(
        self,
        scan: Optional[Sequence | BaseScan] = None,
        max_batch: int | str = "auto",
        lazy: Optional[bool] = None,
    ) -> Waves:
        """Build probe wave functions at the provided positions.

        Parameters
        ----------
        scan : array of `xy`-positions or BaseScan, optional
            Positions of the probe wave functions. If not given, scans across the entire
            potential at Nyquist sampling.
        max_batch : int, optional
            The number of wave functions in each chunk of the Dask array.
            If 'auto' (default), the batch size is automatically chosen based on the
            abtem user configuration settings "dask.chunk-size" and
            "dask.chunk-size-gpu".
        lazy : bool, optional
            If True, create the wave functions lazily, otherwise, calculate instantly.
            If not given, defaults to the setting in the user configuration file.

        Returns
        -------
        probe_wave_functions : Waves
            The built probe wave functions.
        """

        probe = self.copy()

        probe.scan_positions = validate_scan(scan, probe)

        waves = probe._build_validated(max_batch=max_batch, lazy=lazy)

        return waves

    def multislice(
        self,
        potential: BasePotential | Atoms,
        scan: Optional[Sequence | BaseScan] = None,
        detectors: Optional[BaseDetector | list[BaseDetector]] = None,
        max_batch: int | str = "auto",
        lazy: Optional[bool] = None,
        **multislice_func_kwargs,
    ) -> Waves | BaseMeasurements | list[Waves | BaseMeasurements]:
        """Run the multislice algorithm for probe wave functions at the provided
        positions.

        Parameters
        ----------
        potential : BasePotential or Atoms
            The scattering potential. Optionally atoms can be directly given.
        scan : array of xy-positions or BaseScan, optional
            Positions of the probe wave functions. If not given, scans across the entire
            potential at Nyquist sampling.
        detectors : BaseDetector or list of BaseDetector, optional
            A detector or a list of detectors defining how the wave functions should be
            converted to measurements after running the multislice algorithm. If not
            given, the exit wave functions are returned (equivalent to
            :class:`WavesDetector`). Use :meth:`Probe.scan` for a STEM simulation
            that defaults to the :class:`FlexibleAnnularDetector`.
        max_batch : int, optional
            The number of wave functions in each chunk of the Dask array.
            If 'auto' (default), the batch size is automatically chosen based on the
            abtem user configuration settings "dask.chunk-size" and
            "dask.chunk-size-gpu", and divided so that the output of a block, one for
            every exit plane of the potential, fits the chunk size.
        lazy : bool, optional
            If True, create the wave functions lazily, otherwise, calculate instantly.
            If None, this defaults to the setting in the user configuration file.
        **multislice_func_kwargs
            Additional keyword arguments passed to the multislice function.

        Returns
        -------
        measurements : BaseMeasurements or Waves or list of BaseMeasurements
            The detected measurement(s), or the exit wave functions if no detector is
            given.
        """
        probe = self.copy()

        potential = validate_potential(potential)
        if potential is not None:
            probe.grid.match(potential)

        max_batch = _max_batch_with_exit_planes(probe, potential, detectors, max_batch)

        waves = probe.build(scan=scan, max_batch=max_batch, lazy=lazy)

        # Give each energy its own dask chunk, so the energies are propagated as
        # separate tasks rather than one after another within a task (see
        # abtem.array._calculate_new_array_per_energy). Do this before
        # _prebuild_reused_potential below, so it sees the true final chunk
        # count (and therefore how many times the potential will actually be
        # reused) rather than the pre-rechunk chunking.
        if waves.is_lazy:
            from abtem.core.axes import EnergyAxis
            for i, ax in enumerate(waves.ensemble_axes_metadata):
                if isinstance(ax, EnergyAxis) and len(ax.values) > 1:
                    chunks = list(waves._lazy_array.chunks)
                    chunks[i] = (1,) * len(ax.values)
                    waves = waves.rechunk(tuple(chunks))
                    break

        potential = _prebuild_reused_potential(potential, waves)

        multislice = MultisliceTransform(potential, detectors, **multislice_func_kwargs)

        measurements = multislice.apply(waves)

        return reduce_ensemble(measurements)

    def transition_potential_scan(
        self,
        potential: BasePotential | Atoms,
        transition_potentials: BaseTransitionPotential | list[BaseTransitionPotential],
        scan: Optional[BaseScan | Sequence] = None,
        detectors: Optional[BaseDetector | list[BaseDetector]] = None,
        sites: Optional[SliceIndexedAtoms | Atoms] = None,
        max_batch: int | str = "auto",
        lazy: Optional[bool] = None,
        **multislice_func_kwargs,
    ) -> Waves | BaseMeasurements | list[Waves | BaseMeasurements]:
        """Run the inelastic multislice algorithm for probe wave functions over the
        provided scan, using transition potentials to model core-loss excitations.

        Parameters
        ----------
        potential : BasePotential or Atoms
            The scattering potential through which to propagate the probe.
        transition_potentials : BaseTransitionPotential or list of BaseTransitionPotential
            The transition potential(s) describing the core-loss excitation(s).
        scan : array of xy-positions or BaseScan, optional
            Positions of the probe wave functions. If not given, scans across the entire
            potential at Nyquist sampling.
        detectors : BaseDetector or list of BaseDetector, optional
            A detector or list of detectors defining how the wave functions are
            converted to measurements. If not given, defaults to
            :class:`FlexibleAnnularDetector`. See :mod:`abtem.measurements` for the
            implemented detectors.
        sites : SliceIndexedAtoms or Atoms, optional
            The sites at which inelastic scattering events are evaluated. If not given,
            all atoms of the species matching the transition potential are used.
        max_batch : int or str, optional
            The number of probe wave functions in each chunk of the Dask array. If
            'auto' (default), the batch size is chosen from the abtem configuration
            (``dask.chunk-size`` / ``dask.chunk-size-gpu``), and divided so that the
            output of a block, one for every exit plane of the potential, fits the
            chunk size.
        lazy : bool, optional
            If True, build measurements lazily; otherwise compute eagerly. Defaults to
            the value set in the user configuration file.
        **multislice_func_kwargs
            Additional keyword arguments forwarded to the inelastic multislice function
            (e.g. ``double_channel``, ``threshold``, ``algorithm``). ``algorithm`` is
            a :class:`.FourierMultislice` (default) or a
            :class:`.RealSpaceMultislice` with ``expansion_scope="propagator"``.

        Returns
        -------
        measurements : BaseMeasurements or Waves or list of BaseMeasurements
            The detected measurements for each scan position. If multiple transition
            potentials are given, an additional ensemble axis distinguishes them.
        """
        if scan is None:
            scan = GridScan()

        if detectors is None:
            detectors = FlexibleAnnularDetector()

        _refuse_unsupported_core_loss_options(multislice_func_kwargs)

        probe = self.copy()
        potential = validate_potential(potential)
        if potential is not None:
            probe.grid.match(potential)

        max_batch = _max_batch_with_exit_planes(probe, potential, detectors, max_batch)

        waves = probe.build(scan=scan, max_batch=max_batch, lazy=lazy)

        return waves.transition_potential_multislice(
            potential=potential,
            transition_potentials=transition_potentials,
            detectors=detectors,
            sites=sites,
            **multislice_func_kwargs,
        )

    def ionization_scan(
        self,
        potential: BasePotential | Atoms,
        transition_potentials: BaseTransitionPotential | list[BaseTransitionPotential],
        scan: Optional[BaseScan | Sequence] = None,
        sites: Optional[SliceIndexedAtoms | Atoms] = None,
        max_batch: int | str = "auto",
        lazy: Optional[bool] = None,
        **multislice_func_kwargs,
    ) -> BaseMeasurements | Waves:
        """Scan the probe, accumulating the ionisation probability per position.

        Uses the effective local ionisation potential rather than explicit
        scattered waves, which is exact for a measurement collecting all
        scattering angles and is what X-ray emission requires. Pass the result
        to :meth:`abtem.XrayDetector.to_counts` to convert it into detected counts.

        For an angle-resolved (EELS) measurement use
        :meth:`transition_potential_scan` instead.

        Parameters
        ----------
        potential : BasePotential or Atoms
            The scattering potential.
        transition_potentials : BaseTransitionPotential or list of BaseTransitionPotential
            Transition potential(s) of the ionised subshell(s). Give ``epsilon``
            as an :class:`~abtem.EnergyIntegral` to integrate over the edge,
            which X-ray emission requires.
        scan : BaseScan or array of xy-positions, optional
            Probe positions. Defaults to the whole potential at Nyquist sampling.
        sites : SliceIndexedAtoms or Atoms, optional
            The ionised atoms. Taken from the potential if not given.
        max_batch : int or str, optional
            Maximum number of probe positions per batch.
        lazy : bool, optional
            Build a lazy dask graph instead of computing eagerly.

        Returns
        -------
        measurement : BaseMeasurements
            Ionisation probability per incident electron.

        Examples
        --------
        >>> integral = abtem.EnergyIntegral(stop=7000.0, num=8)  # doctest: +SKIP
        >>> transitions = SubshellTransitions(14, 1, 0, epsilon=integral)  # doctest: +SKIP
        >>> ionisation = probe.ionization_scan(potential, transitions)  # doctest: +SKIP
        >>> counts = abtem.XrayDetector(0.7).to_counts(ionisation, "Si", 1, 0)  # doctest: +SKIP
        """
        probe = self
        if potential is not None:
            potential = validate_potential(potential, probe)
            probe.grid.match(potential)

        waves = probe.build(scan=scan, max_batch=max_batch, lazy=lazy)

        return waves.ionization_multislice(
            potential=potential,
            transition_potentials=transition_potentials,
            sites=sites,
            **multislice_func_kwargs,
        )

    def scan(
        self,
        potential: Atoms | BasePotential,
        scan: Optional[Sequence | BaseScan] = None,
        detectors: Optional[BaseDetector | list[BaseDetector]] = None,
        max_batch: int | str = "auto",
        lazy: Optional[bool] = None,
        **multislice_func_kwargs,
    ) -> BaseMeasurements | Waves | list[BaseMeasurements | Waves]:
        """Run the multislice algorithm from probe wave functions over the provided
        scan.

        Parameters
        ----------
        potential : BasePotential or Atoms
            The scattering potential.
        scan : BaseScan
            Positions of the probe wave functions. If not given, scans across the entire
            potential at Nyquist sampling.
        detectors : BaseDetector, list of BaseDetector, optional
            A detector or a list of detectors defining how the wave functions should be
            converted to measurements after running the multislice algorithm. If not
            given, defaults to the :class:`FlexibleAnnularDetector`. To obtain the
            exit wave functions, pass :class:`WavesDetector` or use
            :meth:`Probe.multislice`.
            See abtem.measurements.detect for a list of implemented detectors.
        max_batch : int, optional
            The number of wave functions in each chunk of the Dask array.
            If 'auto' (default), the batch size is automatically chosen based on the
            abtem user configuration settings "dask.chunk-size" and
            "dask.chunk-size-gpu", and divided so that the output of a block, one for
            every exit plane of the potential, fits the chunk size.
        lazy : bool, optional
            If True, create the measurements lazily, otherwise, calculate instantly.
            If None, this defaults to the value set in the configuration file.
        **multislice_func_kwargs
            Additional keyword arguments passed to the multislice function.

        Returns
        -------
        detected_waves : BaseMeasurements or Waves or list of BaseMeasurements or Waves
            The detected measurement(s). These are :class:`Waves` only if a
            :class:`WavesDetector` is given.
        """

        if scan is None:
            scan = GridScan()

        if detectors is None:
            detectors = FlexibleAnnularDetector()

        measurements = self.multislice(
            scan=scan,
            potential=potential,
            detectors=detectors,
            lazy=lazy,
            max_batch=max_batch,
            **multislice_func_kwargs,
        )

        return measurements

    @staticmethod
    def _line_intersect_rectangle(
        point0: tuple[float, float],
        point1: tuple[float, float],
        lower_corner: tuple[float, float],
        upper_corner: tuple[float, float],
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        if point0[0] == point1[0]:
            return (point0[0], lower_corner[1]), (point0[0], upper_corner[1])

        m = (point1[1] - point0[1]) / (point1[0] - point0[0])

        def _y(x):
            return m * (x - point0[0]) + point0[1]

        def _x(y):
            return (y - point0[1]) / m + point0[0]

        if _y(0) < lower_corner[1]:
            intersect0 = (_x(lower_corner[1]), _y(_x(lower_corner[1])))
        else:
            intersect0 = (0, _y(lower_corner[0]))

        if _y(upper_corner[0]) > upper_corner[1]:
            intersect1 = (_x(upper_corner[1]), _y(_x(upper_corner[1])))
        else:
            intersect1 = (upper_corner[0], _y(upper_corner[0]))

        return intersect0, intersect1

    def profiles(self, angle: float = 0.0) -> RealSpaceLineProfiles:
        """Create a line profile through the center of the probe.

        Parameters
        ----------
        angle : float, optional
            Angle with respect to the `x`-axis of the line profile [degree].
        """

        point1 = (self._valid_extent[0] / 2, self._valid_extent[1] / 2)

        measurement = self.build(point1).intensity()

        point2 = (
            point1[0] + np.cos(np.pi * angle / 180),
            point1[1] + np.sin(np.pi * angle / 180),
        )

        point1, point2 = self._line_intersect_rectangle(
            point1, point2, (0.0, 0.0), self._valid_extent
        )
        return measurement.interpolate_line(point1, point2)

    def show(self, convert_complex: str = "intensity", **kwargs) -> Visualization:
        """Show the intensity of the probe wave function.

        Parameters
        ----------
        complex_images : bool
            If true shows complex images using domain-coloring instead of the intensity.
        kwargs : Keyword arguments for the :func:`.Images.show` function.
        """
        self.grid.check_is_defined()
        wave = self.build((self._valid_extent[0] / 2, self._valid_extent[1] / 2))
        return wave.to_images(convert_complex=convert_complex).show(**kwargs)
