"""Module for applying noise to measurements."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Self

import numpy as np
from scipy.interpolate import RegularGridInterpolator  # type: ignore

from abtem.core.axes import NonLinearAxis, SampleAxis
from abtem.core.backend import asnumpy, get_array_module
from abtem.core.utils import get_dtype
from abtem.distributions import BaseDistribution, validate_distribution
from abtem.inelastic.phonons import validate_seeds
from abtem.transform import EnsembleTransform

if TYPE_CHECKING:
    from abtem.array import ArrayObject
    from abtem.core.axes import AxisMetadata


def _poisson_sample(
    expected: np.ndarray,
    base_dims: int,
    offset: tuple[int, ...],
    seeds: int | tuple[int, ...],
    sample_axis: Optional[int],
) -> np.ndarray:
    """
    Draw Poisson counts, one base array (image, diffraction pattern, ...) at a
    time, each from its own random generator keyed on its global ensemble
    index. The draw of a base array therefore does not depend on how the full
    array is chunked, so a lazy result equals the eager one for the same seeds.

    Parameters
    ----------
    expected : np.ndarray
        Expected counts; a block of the full array when evaluated lazily.
    base_dims : int
        Number of trailing base dimensions, sampled whole.
    offset : tuple of int
        Global index of the first entry of the block along each ensemble axis.
    seeds : int or tuple of int
        A single seed, or one seed per entry of the sample axis.
    sample_axis : int, optional
        The ensemble axis indexing `seeds`, if there is one.
    """
    xp = get_array_module(expected)
    # Poisson sampling requires CPU arrays; move back to GPU afterwards
    expected = np.clip(asnumpy(expected), a_min=0.0, a_max=None)
    counts = np.empty(expected.shape, dtype=get_dtype())

    for index in np.ndindex(expected.shape[: expected.ndim - base_dims]):
        global_index = tuple(i + o for i, o in zip(index, offset))
        seed = seeds if sample_axis is None else seeds[global_index[sample_axis]]
        rng = np.random.default_rng(
            np.random.SeedSequence(seed, spawn_key=global_index)
        )
        counts[index] = rng.poisson(expected[index])

    return xp.asarray(counts)


def _block_offset(block_info: dict, base_dims: int) -> tuple[int, ...]:
    """Global index of a dask block's first entry along each ensemble axis."""
    location = block_info[None]["array-location"]
    return tuple(start for start, _ in location[: len(location) - base_dims])


def _poisson_sample_block(block, block_info=None, **kwargs):
    offset = _block_offset(block_info, kwargs["base_dims"])
    return _poisson_sample(block, offset=offset, **kwargs)


def _map_whole_base_arrays(array_object: ArrayObject, func, **kwargs) -> ArrayObject:
    """
    Apply `func(block, block_info=..., **kwargs)` to a lazy array object whose
    base arrays (images, diffraction patterns, ...) are each whole in one block, as
    the output of `ArrayObject.apply_transform` is.

    A block inside `apply_transform` does not know its global position, which
    the chunk-independent noise draws need; dask's `map_blocks` provides it.
    """
    array = array_object.array
    xp = get_array_module(array)
    dtype = kwargs.pop("dtype", array.dtype)
    array = array.map_blocks(
        func, dtype=dtype, meta=xp.array((), dtype=dtype), **kwargs
    )

    new_array_object = array_object.__class__.from_array_and_metadata(
        array,
        axes_metadata=array_object.axes_metadata,
        metadata=array_object.metadata,
    )
    if array_object.device != "cpu":
        new_array_object._device = array_object.device
    return new_array_object


class NoiseTransform(EnsembleTransform):
    # `samples` is implied by `seeds` (one seed per sample), so it is not passed
    # on when the transform is rebuilt for a chunk: a chunk receives a sub-block
    # of the seeds, which would not match the full sample count
    _exclude_from_copy = ("samples",)

    def __init__(
        self,
        dose: float | np.ndarray | BaseDistribution,
        samples: Optional[int] = None,
        seeds: Optional[int | tuple[int, ...]] = None,
    ):
        self._dose = validate_distribution(dose)

        seeds_distribution: None | int | BaseDistribution
        if (isinstance(seeds, int) or seeds is None) and (
            samples is None or samples == 1
        ):
            seeds_distribution = seeds

        elif seeds is not None or samples is not None:
            seeds = validate_seeds(seeds, samples)
            seeds_distribution = validate_distribution(seeds)

        else:
            seeds_distribution = None

        self._seeds = seeds_distribution

        super().__init__(
            distributions=(
                "dose",
                "seeds",
            )
        )

    @property
    def dose(self) -> float | np.ndarray | BaseDistribution:
        return self._dose

    @property
    def seeds(self) -> Optional[BaseDistribution | int]:
        return self._seeds

    @property
    def samples(self) -> int:
        if isinstance(self.seeds, BaseDistribution):
            return len(self.seeds.values)
        else:
            return 1

    @property
    def ensemble_axes_metadata(self) -> list[AxisMetadata]:
        ensemble_axes_metadata: list[AxisMetadata] = []

        if isinstance(self.dose, BaseDistribution):
            ensemble_axes_metadata += [
                NonLinearAxis(label="Dose", values=tuple(self.dose.values), units="e")
            ]

        if isinstance(self.seeds, BaseDistribution):
            ensemble_axes_metadata += [SampleAxis()]

        return ensemble_axes_metadata

    @property
    def metadata(self) -> dict:
        return {"units": "electrons", "label": "Counts"}

    def _expected_counts(self, array: np.ndarray) -> np.ndarray:
        xp = get_array_module(array)

        if isinstance(self.seeds, BaseDistribution):
            array = xp.tile(array[None], (self.samples,) + (1,) * len(array.shape))

        if isinstance(self.dose, BaseDistribution):
            dose = xp.array(self.dose.values, dtype=get_dtype())
            array = array[None] * xp.expand_dims(
                dose, tuple(range(1, len(array.shape) + 1))
            )
        else:
            array = array * xp.asarray(self.dose, dtype=get_dtype())

        return array

    def _sampling_kwargs(self, base_dims: int) -> dict:
        if isinstance(self.seeds, BaseDistribution):
            # the sample axis follows the dose axis, see _expected_counts
            seeds = tuple(int(seed) for seed in self.seeds.values)
            sample_axis = 1 if isinstance(self.dose, BaseDistribution) else 0
        else:
            # unseeded: draw fresh entropy once, shared by all blocks, so that
            # blocks are not correlated with each other
            seeds = (
                np.random.SeedSequence().entropy if self.seeds is None else self.seeds
            )
            sample_axis = None

        return {"base_dims": base_dims, "seeds": seeds, "sample_axis": sample_axis}

    def _calculate_new_array(self, array_object: ArrayObject) -> np.ndarray:
        # called on the whole (eager) array, which starts at the global origin;
        # lazy arrays are sampled per block in `apply`
        expected = self._expected_counts(array_object._eager_array)
        base_dims = len(array_object.base_shape)
        return _poisson_sample(
            expected,
            offset=(0,) * (expected.ndim - base_dims),
            **self._sampling_kwargs(base_dims),
        )

    def apply(
        self, array_object: ArrayObject, max_batch: int | str = "auto"
    ) -> ArrayObject:
        if not array_object.is_lazy:
            new_array_object = array_object.apply_transform(self)
            if TYPE_CHECKING:
                assert isinstance(new_array_object, self.__class__)
            return new_array_object

        # build the expected counts through the ensemble machinery, then draw
        # them with their global positions, see _map_whole_base_arrays
        expected = array_object.apply_transform(
            _PoissonExpectedCounts(**self._copy_kwargs()), max_batch=max_batch
        )
        base_dims = len(expected.base_shape)
        return _map_whole_base_arrays(
            expected,
            _poisson_sample_block,
            dtype=get_dtype(),
            **self._sampling_kwargs(base_dims),
        )


class _PoissonExpectedCounts(NoiseTransform):
    """The deterministic part of `NoiseTransform`: sample tiling and dose
    scaling, without the Poisson draw. `NoiseTransform.apply` uses it for lazy
    arrays."""

    def _calculate_new_array(self, array_object: ArrayObject) -> np.ndarray:
        return self._expected_counts(array_object._eager_array)


def _pixel_times(
    dwell_time: float, flyback_time: float, shape: tuple[int, int]
) -> np.ndarray:
    """
    Pixel times internal function

    Function for calculating scan pixel times.

    Parameters
    ----------
    dwell_time : float
        Dwell time on a single pixel in s.
    flyback_time : float
        Flyback time for the scanning probe at the end of each scan line in s.
    shape : two ints
        Dimensions of a scan in pixels. The first axis (x) is the fast scan axis,
        i.e. a scan line runs along axis 0, and the second axis (y) is the slow
        axis indexing the scan lines.

    Returns
    -------
    times : np.ndarray
        Time at each pixel. Consecutive pixels along a line are separated by
        `dwell_time`, and consecutive lines by `shape[0] * dwell_time +
        flyback_time`.
    """

    line_time = (dwell_time * shape[0]) + flyback_time
    slow_time = np.linspace(line_time, shape[1] * line_time, shape[1])
    fast_time = np.linspace(dwell_time, line_time - flyback_time, shape[0])
    return fast_time[:, None] + slow_time[None, :]


def _separable_sinusoid_sum(
    t_x: np.ndarray,
    t_y: np.ndarray,
    frequencies: np.ndarray,
    amplitudes: np.ndarray,
    displacements: np.ndarray,
    max_work_elements: int = 8_000_000,
) -> np.ndarray:
    """Evaluate ``sum_k a_k * sin(2*pi * (t_x[i] + t_y[j] + d_k) * f_k)`` via GEMM."""
    n_x = t_x.shape[0]
    n_y = t_y.shape[0]
    num_components = frequencies.shape[0]

    # Bound temporary trig buffers (left + right = 2 * block * (n_x + n_y) float64s)
    # so large frames or large `num_components` stay within a modest memory budget.
    block_size = max(1, min(num_components, max_work_elements // (2 * (n_x + n_y))))

    out: Optional[np.ndarray] = None
    two_pi = 2.0 * np.pi
    for start in range(0, num_components, block_size):
        stop = min(start + block_size, num_components)
        m = stop - start
        f = frequencies[start:stop]
        a = amplitudes[start:stop]
        d = displacements[start:stop]

        omega = two_pi * f
        phase_x = np.outer(t_x, omega)
        phase_y = two_pi * (t_y[None, :] + d[:, None]) * f[:, None]

        left = np.empty((n_x, 2 * m), dtype=np.float64)
        np.sin(phase_x, out=left[:, :m])
        np.cos(phase_x, out=left[:, m:])

        right = np.empty((2 * m, n_y), dtype=np.float64)
        np.cos(phase_y, out=right[:m, :])
        right[:m, :] *= a[:, None]
        np.sin(phase_y, out=right[m:, :])
        right[m:, :] *= a[:, None]

        block = left @ right
        if out is None:
            out = block
        else:
            out += block

    assert out is not None
    return out


def _chunked_sinusoid_sum(
    time: np.ndarray,
    frequencies: np.ndarray,
    amplitudes: np.ndarray,
    displacements: np.ndarray,
    max_work_elements: int = 2_000_000,
) -> np.ndarray:
    """Evaluate ``sum_k a_k * sin(2*pi * (time + d_k) * f_k)`` with bounded memory."""
    num_components = frequencies.shape[0]
    block_size = max(1, min(num_components, max_work_elements // time.size))
    out = np.zeros(time.shape, dtype=np.float64)
    shape_prefix = (-1,) + (1,) * time.ndim
    for start in range(0, num_components, block_size):
        stop = min(start + block_size, num_components)
        f = frequencies[start:stop].reshape(shape_prefix)
        a = amplitudes[start:stop].reshape(shape_prefix)
        d = displacements[start:stop].reshape(shape_prefix)
        out += (a * np.sin(2.0 * np.pi * (time + d) * f)).sum(axis=0)
    return out


def _single_axis_distortion(
    time: np.ndarray,
    max_frequency: float,
    num_components: int,
    seed: Optional[int] = None,
) -> np.ndarray:
    """
    Single axis distortion internal function

    Function for emulating a scan distortion along a single axis.

    Parameters
    ----------
    time : numpy.ndarray
        Time at each scan pixel in s.
    max_frequency : float
        Maximum noise frequency in 1 / s.
    num_components : int
        Number of frequency components.
    seed : int, optional
        Seed for the random number generator.

    Returns
    -------
    distortion : numpy.ndarray
        Distortion profile with the same shape as ``time``.
    """

    time = np.asarray(time, dtype=np.float64)
    if num_components == 0 or time.size == 0:
        return np.zeros(time.shape, dtype=np.float64)

    rng = np.random.RandomState(seed=seed)
    frequencies = rng.rand(num_components) * max_frequency
    amplitudes = rng.rand(num_components) / np.sqrt(frequencies)
    displacements = rng.rand(num_components) / frequencies

    # For a separable raster-scan time grid ``time[i, j] = t_x[i] + t_y[j]``
    # (as produced by `_pixel_times`), the angle-addition identity
    # ``sin(a + b) = sin(a) cos(b) + cos(a) sin(b)`` reduces the evaluation
    # from O(num_components * n_x * n_y) trig calls and memory to
    # O(num_components * (n_x + n_y)) trig calls plus a BLAS matrix product.
    if time.ndim == 2:
        t_x = time[:, 0] - time[0, 0]
        t_y = time[0, :]
        diff = time - t_x[:, None]
        diff -= t_y[None, :]
        np.abs(diff, out=diff)
        residual = float(diff.max())
        if residual == 0.0 or (
            residual <= 1e-12 * max(1.0, float(np.max(np.abs(time))))
            and residual * abs(max_frequency) <= 1e-11
        ):
            return _separable_sinusoid_sum(
                t_x, t_y, frequencies, amplitudes, displacements
            )

    return _chunked_sinusoid_sum(time, frequencies, amplitudes, displacements)


def _make_displacement_field(
    time: np.ndarray,
    max_frequency: float,
    num_components: int,
    rms_power: float,
    seed: Optional[int] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Displacement field creation internal function

    Function to create a displacement field to emulate 2D scan distortion.

    Parameters
    ----------
    time : numpy.ndarray
       Time constant for the distortion in s.
    max_frequency : float
       Maximum noise frequency in 1 / s.
    num_components : int
       Number of frequency components.
    rms_power : float
       Root-mean-square power of the distortion.
    seed : int, optional
       Seed for the random distortions. The x and y distortions are drawn
       independently of each other.

    Returns
    -------
    profile_x, profile_y : np.ndarray
       Displacements in pixels along axis 0 (x) and axis 1 (y).
    """

    if seed is None:
        seed_x = seed_y = None
    else:
        seed_x, seed_y = (
            int(child.generate_state(1)[0])
            for child in np.random.SeedSequence(seed).spawn(2)
        )

    profile_x = _single_axis_distortion(
        time, max_frequency, num_components, seed=seed_x
    )
    profile_y = _single_axis_distortion(
        time, max_frequency, num_components, seed=seed_y
    )

    # profile_x (profile_y) displaces the image along axis 0 (axis 1), see
    # _apply_displacement_field, so its magnification deviation is the
    # derivative along that same axis
    x_mag_deviation = np.gradient(profile_x, axis=0)
    y_mag_deviation = np.gradient(profile_y, axis=1)

    frame_mag_deviation = (1 + x_mag_deviation) * (1 + y_mag_deviation) - 1
    frame_mag_deviation = np.sqrt(np.mean(frame_mag_deviation**2))

    # 235.5 = 2.355 * 100 %; 2.355 converts a standard deviation to a FWHM

    profile_x *= rms_power / (2.355 * 100 * frame_mag_deviation)
    profile_y *= rms_power / (2.355 * 100 * frame_mag_deviation)

    return profile_x, profile_y


def _apply_displacement_field(
    image: np.ndarray, distortion_x: np.ndarray, distortion_y: np.ndarray
) -> np.ndarray:
    """
    Displacement field applying function

    Function to apply a displacement field to an image.

    Parameters
    ----------
    image : ndarray
        Image array.
    distortion_x : ndarray
        Displacement field along the x-axis.
    distortion_y : ndarray
        Displacement field along the y-axis.
    """

    # The image is periodic with period n along each axis: positions wrap
    # modulo n, and the grid carries one wrapped row and column (nodes 0 ... n)
    # so that a position in [n - 1, n) interpolates between the last and the
    # first pixel.
    n_x, n_y = image.shape
    nodes = [np.arange(n_x + 1), np.arange(n_y + 1)]
    padded = np.pad(image, ((0, 1), (0, 1)), mode="wrap")

    interpolating_function = RegularGridInterpolator(nodes, padded)

    y, x = np.meshgrid(np.arange(n_y), np.arange(n_x))
    p = np.array([(x + distortion_x).ravel(), (y + distortion_y).ravel()]).T

    p[:, 0] = p[:, 0] % n_x
    p[:, 1] = p[:, 1] % n_y

    warped = interpolating_function(p)
    return warped.reshape(image.shape)


def _scan_distort(
    images: np.ndarray,
    offset: tuple[int, ...],
    dwell_time: float,
    flyback_time: float,
    max_frequency: float,
    num_components: int,
    rms_powers: np.ndarray,
    rms_axis: Optional[int],
    seeds: int | tuple[int, ...],
    sample_axis: Optional[int],
) -> np.ndarray:
    """
    Distort each image of `images` with its own scan-noise displacement field.

    Parameters
    ----------
    images : np.ndarray
        Images, held whole; a block of the full array when evaluated lazily.
    offset : tuple of int
        Global index of the first entry of the block along each ensemble axis.
    rms_powers : np.ndarray
        The rms powers, indexed along `rms_axis` if given, else a single value.
    seeds : int or tuple of int
        One seed per entry of `sample_axis`, which is then shared by all images
        of that sample; without a sample axis, entropy from which each image
        gets its own seed, keyed on its global index.
    """
    xp = get_array_module(images)
    # the distortion is interpolated with scipy, which requires CPU arrays;
    # move back to the original device afterwards
    images = asnumpy(images)
    distorted = np.zeros_like(images)
    time = _pixel_times(dwell_time, flyback_time, images.shape[-2:])

    for index in np.ndindex(images.shape[:-2]):
        global_index = tuple(i + o for i, o in zip(index, offset))
        rms_power = rms_powers[0 if rms_axis is None else global_index[rms_axis]]

        if sample_axis is None:
            seed = int(
                np.random.SeedSequence(seeds, spawn_key=global_index).generate_state(
                    1
                )[0]
            )
        else:
            seed = seeds[global_index[sample_axis]]

        displacement_x, displacement_y = _make_displacement_field(
            time, max_frequency, num_components, rms_power, seed=seed
        )
        distorted[index] = _apply_displacement_field(
            images[index], displacement_x, displacement_y
        )

    return xp.asarray(distorted)


def _scan_distort_block(block, block_info=None, **kwargs):
    return _scan_distort(block, offset=_block_offset(block_info, 2), **kwargs)


class ScanNoiseTransform(EnsembleTransform):
    # see NoiseTransform._exclude_from_copy
    _exclude_from_copy = ("samples",)

    def __init__(
        self,
        rms_power: float | np.ndarray | BaseDistribution,
        dwell_time: float,
        flyback_time: float,
        samples: Optional[int] = None,
        max_frequency: float = 500,
        num_components: int = 1000,
        seeds: Optional[int | tuple[int, ...]] = None,
    ):
        self._rms_power = validate_distribution(rms_power)
        self._dwell_time = dwell_time
        self._flyback_time = flyback_time
        self._max_frequency = max_frequency
        self._num_components = num_components

        if samples is None and seeds is None:
            samples = 1

        # one seed per sample; unseeded samples > 1 get random per-sample seeds
        if seeds is not None or samples > 1:
            seeds_distribution = validate_distribution(validate_seeds(seeds, samples))
        else:
            seeds_distribution = None

        self._seeds = seeds_distribution

        super().__init__(
            distributions=(
                "rms_power",
                "seeds",
            )
        )

    @property
    def rms_power(self) -> float | np.ndarray | BaseDistribution:
        return self._rms_power

    @property
    def dwell_time(self) -> float:
        return self._dwell_time

    @property
    def flyback_time(self) -> float:
        return self._flyback_time

    @property
    def max_frequency(self) -> float:
        return self._max_frequency

    @property
    def num_components(self) -> int:
        return self._num_components

    @property
    def seeds(self) -> Optional[BaseDistribution]:
        return self._seeds

    @property
    def samples(self) -> int:
        if self.seeds is not None:
            return len(self.seeds.values)
        else:
            return 1

    @property
    def ensemble_axes_metadata(self) -> list[AxisMetadata]:
        ensemble_axes_metadata: list[AxisMetadata] = []
        if isinstance(self.rms_power, BaseDistribution):
            ensemble_axes_metadata += [
                NonLinearAxis(
                    label="RMS power",
                    values=tuple(self.rms_power.values),
                    units=r"\%",
                )
            ]

        if isinstance(self.seeds, BaseDistribution):
            ensemble_axes_metadata += [SampleAxis()]

        return ensemble_axes_metadata

    def _tile_ensemble(self, array: np.ndarray) -> np.ndarray:
        # the sample axis, then the rms-power axis in front of it
        xp = get_array_module(array)
        if isinstance(self.seeds, BaseDistribution):
            array = xp.tile(array[None], (self.samples,) + (1,) * len(array.shape))
        if isinstance(self.rms_power, BaseDistribution):
            array = xp.tile(
                array[None], (len(self.rms_power.values),) + (1,) * len(array.shape)
            )
        return array

    def _distortion_kwargs(self) -> dict:
        if isinstance(self.rms_power, BaseDistribution):
            rms_powers = np.array(self.rms_power.values, dtype=get_dtype())
            rms_axis = 0
        else:
            rms_powers = np.array([self.rms_power], dtype=get_dtype())
            rms_axis = None

        if isinstance(self.seeds, BaseDistribution):
            seeds = tuple(int(seed) for seed in self.seeds.values)
            sample_axis = 0 if rms_axis is None else 1
        else:
            # unseeded: draw entropy once, so that recomputing a lazy result
            # gives the same images and each image still gets its own field
            seeds = np.random.SeedSequence().entropy
            sample_axis = None

        return {
            "dwell_time": self.dwell_time,
            "flyback_time": self.flyback_time,
            "max_frequency": self.max_frequency,
            "num_components": self.num_components,
            "rms_powers": rms_powers,
            "rms_axis": rms_axis,
            "seeds": seeds,
            "sample_axis": sample_axis,
        }

    def _calculate_new_array(self, array_object: ArrayObject) -> np.ndarray:
        # called on the whole (eager) array, which starts at the global origin;
        # lazy arrays are distorted per block in `apply`
        assert len(array_object.base_shape) == 2
        array = self._tile_ensemble(array_object._eager_array)
        return _scan_distort(
            array, offset=(0,) * (array.ndim - 2), **self._distortion_kwargs()
        )

    def apply(
        self, array_object: ArrayObject, max_batch: int | str = "auto"
    ) -> ArrayObject:
        if not array_object.is_lazy:
            return array_object.apply_transform(self)

        # Pixel times, the magnification normalisation and the periodic wrap
        # all span the whole frame, so each image must be distorted whole and
        # know its global position: tile the ensemble through the ensemble
        # machinery, then distort, see _map_whole_base_arrays.
        tiled = array_object.apply_transform(
            _ScanNoiseTiling(**self._copy_kwargs()), max_batch=max_batch
        )
        return _map_whole_base_arrays(
            tiled, _scan_distort_block, **self._distortion_kwargs()
        )


class _ScanNoiseTiling(ScanNoiseTransform):
    """The ensemble part of `ScanNoiseTransform`: tiling over samples and rms
    powers, without the distortion. `ScanNoiseTransform.apply` uses it for
    lazy arrays."""

    def _calculate_new_array(self, array_object: ArrayObject) -> np.ndarray:
        return self._tile_ensemble(array_object._eager_array)
