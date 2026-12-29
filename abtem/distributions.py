"""Module for describing distributions of simulation parameters."""

from __future__ import annotations

from abc import ABCMeta, abstractmethod
import warnings
from functools import partial
from numbers import Number
from typing import Callable, Iterator, Optional, Sequence, SupportsFloat, overload

import dask.array as da
import numpy as np

from abtem.core.backend import ArrayModule, get_array_module
from abtem.core.chunks import Chunks, equal_sized_chunks, is_tuple_of_ints
from abtem.core.ensemble import Ensemble, _wrap_with_array, unpack_blockwise_args
from abtem.core.utils import CopyMixin, EqualityMixin, get_dtype, number_to_tuple


class BaseDistribution(EqualityMixin, CopyMixin, metaclass=ABCMeta):
    """
    Base object for defining distributions of simulation parameters.
    """

    @abstractmethod
    def __neg__(self) -> BaseDistribution:
        """Return the negated distribution."""

    def __len__(self) -> int:
        return self.shape[0]

    def __array__(self) -> np.ndarray:
        return self.values

    def __iter__(self) -> Iterator[float]:
        return iter(self.values)

    @property
    @abstractmethod
    def dimensions(self) -> int:
        """The number of dimensions in the distribution."""

    @property
    @abstractmethod
    def shape(self) -> tuple[int, ...]:
        """The shape of the distribution parameters."""

    @abstractmethod
    def divide(
        self, chunks: int | tuple[int, ...] = 1, lazy: bool = True
    ) -> np.ndarray | da.Array:
        """Divide the distribution into chunks."""

    @property
    @abstractmethod
    def ensemble_mean(self) -> bool:
        """Calculate the mean of the ensemble."""

    @property
    @abstractmethod
    def values(self) -> np.ndarray:
        """Scalar values representing the distribution."""

    @property
    @abstractmethod
    def weights(self) -> np.ndarray:
        """Weight of each of distribution value."""


class DistributionFromValues(BaseDistribution):
    """
    Distribution defined by user-defined values and weights.

    Parameters
    ----------
    values : numpy.ndarray
        The values of the distribution.
    weights : numpy.ndarray, optional
        The probability weights of the values; they must be non-negative and need not
        be normalized. If None, all weights are set to 1 (equal weights).
    ensemble_mean : bool, optional
        If True, the mean of an ensemble of measurements defined by the distribution is
        calculated, otherwise the full ensemble is kept.

    Notes
    -----
    The weights are *probabilities*: every ensemble member is simulated as the
    physically correct (unweighted) wave function for its parameter value, and the
    weights are applied when an ensemble of measurements is reduced, which
    computes the weighted mean ``Σ_i p_i I_i / Σ_i p_i`` (see
    :meth:`abtem.measurements.BaseMeasurements.reduce_ensemble`).
    """

    def __init__(
        self,
        values: np.ndarray,
        weights: np.ndarray | None = None,
        ensemble_mean: bool = False,
    ):
        self._values = np.array(values)

        if weights is None:
            weights = np.ones(len(self._values))

        weights = np.asarray(weights)

        if weights.shape != (len(self._values),):
            raise ValueError(
                f"expected one weight per value ({len(self._values)}), got weights of "
                f"shape {weights.shape}"
            )

        if np.any(weights < 0):
            raise ValueError("distribution weights are probabilities: must be >= 0")

        # No all-zero check here: the blocks built by ``divide`` (and their
        # negations) may hold only zero-weight members of a valid distribution.
        # ``from_values`` rejects an all-zero distribution. An ensemble axis
        # whose weights are all zero (e.g. a slice of zero-weight members) has
        # equal weights and is reduced with the plain mean.
        self._weights = weights

        self._ensemble_mean = ensemble_mean

    def __neg__(self) -> DistributionFromValues:
        return self.__class__(
            values=-self.values, weights=self.weights, ensemble_mean=self.ensemble_mean
        )

    @property
    def dimensions(self) -> int:
        return 1

    @property
    def shape(self) -> tuple[int]:
        return (self.values.shape[0],)

    def divide(
        self, chunks: int | tuple[int, ...] = 1, lazy: bool = True
    ) -> np.ndarray | da.Array:
        if isinstance(chunks, int):
            chunks = equal_sized_chunks(len(self), num_chunks=chunks)
        elif is_tuple_of_ints(chunks):
            assert sum(chunks) == len(self)
        else:
            raise ValueError("chunks must be an int or a tuple of ints")

        blocks = np.empty(len(chunks), dtype=object)
        for i, (start, stop) in enumerate(
            zip(np.cumsum((0,) + chunks), np.cumsum(chunks))
        ):
            blocks[i] = self.__class__(
                self.values[start:stop].copy(),
                weights=self.weights[start:stop].copy(),
                ensemble_mean=self.ensemble_mean,
            )

        if lazy:
            blocks = da.from_array(blocks, chunks=1)

        return blocks

    def __len__(self) -> int:
        return len(self._values)

    @property
    def ensemble_mean(self) -> bool:
        return self._ensemble_mean

    @property
    def values(self) -> np.ndarray:
        return self._values

    @property
    def weights(self) -> np.ndarray:
        return self._weights

    def combine(self, other: DistributionFromValues) -> MultidimensionalDistribution:
        """
        Combine distribution with another distribution to produce a higher-dimensional
        distribution.

        Parameters
        ----------
        other : DistributionFromValues
            The distribution to combine this distribution with.

        Returns
        -------
        combined_distribution : MultidimensionalDistribution
            Higher-dimensional combined distribution.
        """
        return MultidimensionalDistribution([self, other])


class MultidimensionalDistribution(BaseDistribution):
    """
    A multidimensional distribution composed of multiple lower-dimensional
    distributions.

    Parameters
    ----------
    distributions : list of BaseDistribution
        The lower-dimensional distributions composed into a higher-dimensional
        distribution.
    """

    def __init__(self, distributions: Sequence[BaseDistribution]):
        for distribution in distributions:
            assert distribution.dimensions == 1

        self._distributions = distributions

    @property
    def distributions(self):
        """The lower dimensional distributions making up this distribution."""
        return self._distributions

    def _apply_to_distributions(self, method: str) -> MultidimensionalDistribution:
        return self.__class__(
            [getattr(distribution, method)() for distribution in self.distributions]
        )

    def __neg__(self) -> MultidimensionalDistribution:
        return self._apply_to_distributions("__neg__")

    def divide(
        self, chunks: int | tuple[int, ...] = 1, lazy: bool = True
    ) -> np.ndarray | da.Array:
        if self.dimensions == 1:
            return self._distributions[0].divide(chunks, lazy)
        else:
            raise NotImplementedError(
                "Dividing multidimensional distributions is not supported."
            )

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(
            map(sum, tuple(distribution.shape for distribution in self._distributions))
        )

    @property
    def dimensions(self) -> int:
        return len(self._distributions)

    @property
    def values(self) -> np.ndarray:
        if self.dimensions == 1:
            return self._distributions[0].values
        values = [distribution.values for distribution in self._distributions]
        xp = get_array_module(values[0])
        return xp.stack(xp.meshgrid(*values, indexing="ij"), axis=-1)

    @property
    def ensemble_mean(self) -> bool:
        ensemble_means = tuple(
            distribution.ensemble_mean for distribution in self._distributions
        )
        assert all(
            ensemble_mean == ensemble_means[0] for ensemble_mean in ensemble_means
        )
        return ensemble_means[0]

    @property
    def weights(self) -> np.ndarray:
        if self.dimensions == 1:
            return self._distributions[0].weights

        xp = get_array_module(self._distributions[0].weights)

        weights = xp.outer(
            self._distributions[0].weights, self._distributions[1].weights
        )
        for i in range(2, len(self._distributions)):
            weights = xp.outer(weights, self._distributions[i].weights)

        return weights


def from_values(
    values: Sequence[SupportsFloat] | np.ndarray,
    weights: np.ndarray | None = None,
    ensemble_mean: bool = False,
) -> DistributionFromValues:
    """
    Return a distribution from user-defined values and weights.

    Parameters
    ----------
    values : sequence of int or float
        The scalar values of the parameters.
    weights : sequence of float, optional
        The scalar values of the weights (default is None).
    ensemble_mean : bool, optional
        If True, the mean of an ensemble of measurements defined by the distribution is
        calculated, otherwise the full ensemble is kept.
    """
    if weights is None:
        weights = np.ones(len(values))
    values_array = np.array(values)
    distribution = DistributionFromValues(
        values=values_array, weights=weights, ensemble_mean=ensemble_mean
    )
    if len(distribution.weights) and not np.sum(distribution.weights) > 0:
        raise ValueError("distribution weights must not all be zero")
    return distribution


def uniform(
    low: float,
    high: float,
    num_samples: int,
    endpoint: bool = True,
    ensemble_mean: bool = False,
) -> DistributionFromValues:
    """
    Return a distribution with uniformly weighted values evenly spaced over a specified
    interval. As an example, this distribution may be used for simulating a focal
    series.

    Parameters
    ----------
    low : float
        The lowest value of the distribution.
    high : float
        The highest value of the distribution. If endpoint is set to False, the sequence
        consists of all but the last of `num_samples + 1` evenly spaced samples so that
        the high value is excluded.
    num_samples : int
        Number of samples in the distribution.
    endpoint : bool

    ensemble_mean : bool, optional
        If True, the mean of an ensemble of measurements defined by the distribution is
        calculated, otherwise the full ensemble is kept.
    """

    values = np.linspace(start=low, stop=high, num=num_samples, endpoint=endpoint)
    weights = np.ones(len(values))
    values = np.array(values)
    return DistributionFromValues(
        values=values, weights=weights, ensemble_mean=ensemble_mean
    )


def _validate_normalize(normalize: str) -> str:
    if normalize in ("intensity", "amplitude"):
        warnings.warn(
            f"normalize='{normalize}' is deprecated and now equivalent to "
            "normalize='probability'. Distribution weights are probabilities "
            "applied when the ensemble is reduced (the weighted mean "
            "Σ p_i I_i / Σ p_i), not factors on the wave amplitude, so the weights "
            "are normalized to sum to one. Use the default normalize='probability'.",
            FutureWarning,
            stacklevel=3,
        )
    elif normalize != "probability":
        raise ValueError(
            f"Unknown normalization method: {normalize!r}; use 'probability'"
        )
    return "probability"


def _distribution_from_kernel(
    dimension: int,
    num_samples: tuple[int, ...],
    center: tuple[float, ...],
    ensemble_mean: tuple[bool, ...],
    range_width: tuple[float, ...],
    sampling_limit: tuple[float, ...],
    normalize: str,
    kernel: Callable[[int, np.ndarray], np.ndarray],
) -> MultidimensionalDistribution:
    """Shared per-axis grid construction, weighting and normalization used by
    :func:`gaussian`, :func:`lorentzian`, :func:`voigtian` and
    :func:`pseudo_voigtian`.

    Parameters
    ----------
    range_width : tuple of float
        Per-axis half-width of the sampled range before scaling by
        ``sampling_limit`` (e.g. the standard deviation for a Gaussian, or
        the Voigt HWHM estimate for a Voigt profile).
    kernel : callable
        ``kernel(i, x)`` returning the (un-normalized) weights for axis *i*
        given the coordinate array ``x = values - center[i]``.
    """
    distributions: list[BaseDistribution] = []
    for i in range(dimension):
        values = np.linspace(
            -range_width[i] * sampling_limit[i] + center[i],
            range_width[i] * sampling_limit[i] + center[i],
            num_samples[i],
        )

        x = values - center[i]
        weights = kernel(i, x)

        # every caller passes normalize through _validate_normalize
        assert normalize == "probability"
        weights /= weights.sum()

        distributions.append(
            DistributionFromValues(
                values=values, weights=weights, ensemble_mean=ensemble_mean[i]
            )
        )

    return MultidimensionalDistribution(distributions=distributions)


def gaussian(
    standard_deviation: float | tuple[float, ...],
    num_samples: int | tuple[int, ...],
    dimension: int = 1,
    center: float | tuple[float, ...] = 0.0,
    ensemble_mean: bool | tuple[bool, ...] = True,
    sampling_limit: float | tuple[float, ...] = 3.0,
    normalize: str = "probability",
) -> MultidimensionalDistribution:
    """
    Return a distribution with values weighted according to a (multidimensional)
    Gaussian distribution. The values are evenly spaced within a given truncation of the
    Gaussian distribution. As an example, this distribution may be used for simulating
    focal spread.

    Parameters
    ----------
    standard_deviation : float or tuple of float
        The standard deviation of the distribution. The standard deviations may be given
        for each axis as a tuple, or as a single number, in which case it is equal for
        all axes.
    num_samples : int
        Number of samples uniformly spaced samples. The samples may be given for each
        axis as a tuple, or as a single number, in which case it is equal for all axes.
    center : float or tuple of float
        The center of the Gaussian distribution (default is 0.0). The center may be
        given for each axis as a tuple, or as a single number, in which case it is equal
        for all axes.
    dimension : int, optional
        Number of dimensions of the Gaussian distribution.
    ensemble_mean : bool, optional
        If True, the mean of ensemble of measurements defined by the distribution is
        calculated, otherwise the full ensemble is kept. Default is True.
    sampling_limit : float, optional
        Truncate the distribution at this many standard deviations (default is 3.0).
    normalize : str, optional
        Scaling of the stored probability weights: 'probability' (default)
        normalizes them to sum to one. The weights are probabilities applied when
        the ensemble is reduced (Σ p_i I_i / Σ p_i), so the scaling never changes a
        reduced result. 'intensity' and 'amplitude' are deprecated remnants of the
        former convention in which the weights multiplied the wave amplitude; both
        now emit a FutureWarning and behave as 'probability'.

    Notes
    -----
    The Gaussian distribution is parameterized by its standard deviation σ
    (``standard_deviation``). The corresponding full-width at half-maximum is
    FWHM_G = 2√(2 ln 2)·σ ≈ 2.3548·σ.

    The weights are the probabilities p_i ∝ exp(-x_i² / 2σ²) of the sampled values:
    each ensemble member is simulated unweighted and the reduced (incoherently
    averaged) measurement is Σ p_i I(x_i) / Σ p_i, so the parameter seen by the
    intensity has standard deviation σ (up to the truncation at ``sampling_limit``).
    For a defocus spread this corresponds to Kirkland's 1/e focal-spread width
    Δ = √2·σ used by :class:`abtem.transfer.TemporalEnvelope`.

    Note that the Lorentzian and Voigt distributions use the half-width at
    half-maximum (HWHM) γ as their width parameter, so for the same FWHM one
    needs γ = FWHM / 2 but σ = FWHM / (2√(2 ln 2)) ≈ FWHM / 2.3548.
    """
    center = number_to_tuple(center, dimension)
    standard_deviation = number_to_tuple(standard_deviation, dimension)
    ensemble_mean = number_to_tuple(ensemble_mean, dimension)
    sampling_limit = number_to_tuple(sampling_limit, dimension)
    num_samples = number_to_tuple(num_samples, dimension)

    def kernel(i: int, x: np.ndarray) -> np.ndarray:
        return np.exp(-0.5 * x**2 / standard_deviation[i] ** 2)

    return _distribution_from_kernel(
        dimension,
        num_samples,
        center,
        ensemble_mean,
        range_width=standard_deviation,
        sampling_limit=sampling_limit,
        normalize=_validate_normalize(normalize),
        kernel=kernel,
    )


def lorentzian(
    half_width: float | tuple[float, ...],
    num_samples: int | tuple[int, ...],
    dimension: int = 1,
    center: float | tuple[float, ...] = 0.0,
    ensemble_mean: bool | tuple[bool, ...] = True,
    sampling_limit: float | tuple[float, ...] = 10.0,
    normalize: str = "probability",
) -> MultidimensionalDistribution:
    """
    Return a distribution with values weighted according to a (multidimensional)
    Lorentzian (Cauchy) distribution. The values are evenly spaced within a given
    truncation of the distribution. As an example, this distribution may be used for
    simulating focal spread due to an energy-loss spectrum with Lorentzian tails.

    Parameters
    ----------
    half_width : float or tuple of float
        The half-width at half-maximum (HWHM) of the distribution. The half-widths
        may be given for each axis as a tuple, or as a single number, in which case
        it is equal for all axes.
    num_samples : int or tuple of int
        Number of evenly spaced samples. The number of samples may be given for each
        axis as a tuple, or as a single number, in which case it is equal for all axes.
    dimension : int, optional
        Number of dimensions of the distribution.
    center : float or tuple of float
        The center of the distribution (default is 0.0). The center may be given for
        each axis as a tuple, or as a single number, in which case it is equal for
        all axes.
    ensemble_mean : bool or tuple of bool, optional
        If True, the mean of the ensemble of measurements defined by the distribution
        is calculated, otherwise the full ensemble is kept. Default is True.
    sampling_limit : float or tuple of float, optional
        Truncate the distribution at this many half-widths (default is 10.0). The
        Lorentzian has heavier tails than the Gaussian, so a larger truncation is
        recommended.
    normalize : str, optional
        Scaling of the stored probability weights: 'probability' (default)
        normalizes them to sum to one. The weights are probabilities applied when
        the ensemble is reduced (Σ p_i I_i / Σ p_i), so the scaling never changes a
        reduced result. 'intensity' and 'amplitude' are deprecated remnants of the
        former convention in which the weights multiplied the wave amplitude; both
        now emit a FutureWarning and behave as 'probability'.

    Notes
    -----
    The Lorentzian distribution is parameterized by its half-width at half-maximum
    (HWHM) γ (``half_width``). The corresponding full-width at half-maximum is
    FWHM_L = 2γ.

    Note that the Gaussian distribution uses the standard deviation σ as its width
    parameter. For the same FWHM one needs γ = FWHM / 2 but
    σ = FWHM / (2√(2 ln 2)) ≈ FWHM / 2.3548.

    The Lorentzian source-size model is described in Nguyen et al. (2014).

    References
    ----------
    D.T. Nguyen, S.D. Findlay, J. Etheridge, "The spatial coherence function
        in scanning transmission electron microscopy and spectroscopy",
        *Ultramicroscopy* **146**, 6–16 (2014).
        https://doi.org/10.1016/j.ultramic.2014.04.008
    """
    center = number_to_tuple(center, dimension)
    half_width = number_to_tuple(half_width, dimension)
    ensemble_mean = number_to_tuple(ensemble_mean, dimension)
    sampling_limit = number_to_tuple(sampling_limit, dimension)
    num_samples = number_to_tuple(num_samples, dimension)

    def kernel(i: int, x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + (x / half_width[i]) ** 2)

    return _distribution_from_kernel(
        dimension,
        num_samples,
        center,
        ensemble_mean,
        range_width=half_width,
        sampling_limit=sampling_limit,
        normalize=_validate_normalize(normalize),
        kernel=kernel,
    )


def voigtian(
    gaussian_sigma: float | tuple[float, ...],
    lorentzian_gamma: float | tuple[float, ...],
    num_samples: int | tuple[int, ...],
    dimension: int = 1,
    center: float | tuple[float, ...] = 0.0,
    ensemble_mean: bool | tuple[bool, ...] = True,
    sampling_limit: float | tuple[float, ...] = 5.0,
    normalize: str = "probability",
) -> MultidimensionalDistribution:
    """
    Return a distribution with values weighted according to a (multidimensional)
    Voigtian distribution, which is the convolution of a Gaussian and a Lorentzian.
    The values are evenly spaced within a given truncation of the distribution.
    As an example, this distribution may be used for simulating focal spread due
    to an energy-loss spectrum with both Gaussian and Lorentzian contributions.

    Parameters
    ----------
    gaussian_sigma : float or tuple of float
        The standard deviation (σ) of the Gaussian component. The standard deviations
        may be given for each axis as a tuple, or as a single number, in which case
        it is equal for all axes.
    lorentzian_gamma : float or tuple of float
        The half-width at half-maximum (HWHM, γ) of the Lorentzian component. The
        half-widths may be given for each axis as a tuple, or as a single number,
        in which case it is equal for all axes.
    num_samples : int or tuple of int
        Number of evenly spaced samples. The number of samples may be given for each
        axis as a tuple, or as a single number, in which case it is equal for all axes.
    dimension : int, optional
        Number of dimensions of the distribution.
    center : float or tuple of float
        The center of the distribution (default is 0.0). The center may be given for
        each axis as a tuple, or as a single number, in which case it is equal for
        all axes.
    ensemble_mean : bool or tuple of bool, optional
        If True, the mean of the ensemble of measurements defined by the distribution
        is calculated, otherwise the full ensemble is kept. Default is True.
    sampling_limit : float or tuple of float, optional
        Truncate the distribution at this many Voigt half-widths (default is 5.0).
        The Voigt HWHM is estimated using the Thompson et al. (1987) approximation.
    normalize : str, optional
        Scaling of the stored probability weights: 'probability' (default)
        normalizes them to sum to one. The weights are probabilities applied when
        the ensemble is reduced (Σ p_i I_i / Σ p_i), so the scaling never changes a
        reduced result. 'intensity' and 'amplitude' are deprecated remnants of the
        former convention in which the weights multiplied the wave amplitude; both
        now emit a FutureWarning and behave as 'probability'.

    Notes
    -----
    The Voigt profile is the convolution of a Gaussian and a Lorentzian, with two
    independent width parameters:

    * ``gaussian_sigma`` (σ): standard deviation of the Gaussian component;
      FWHM_G = 2√(2 ln 2)·σ ≈ 2.3548·σ.
    * ``lorentzian_gamma`` (γ): half-width at half-maximum (HWHM) of the
      Lorentzian component; FWHM_L = 2γ.

    Because the two components use different parameterizations, σ and γ are
    *not* directly comparable: for the same FWHM one needs γ = FWHM / 2 but
    σ = FWHM / (2√(2 ln 2)) ≈ FWHM / 2.3548.

    The profile is computed exactly via the Faddeeva function
    (``scipy.special.wofz``). The degenerate limits σ → 0 (pure Lorentzian)
    and γ → 0 (pure Gaussian) are handled analytically.

    :func:`pseudo_voigtian` gives a weighted sum of a Gaussian and a Lorentzian
    instead of their convolution.
    """
    from scipy.special import wofz

    center = number_to_tuple(center, dimension)
    gaussian_sigma = number_to_tuple(gaussian_sigma, dimension)
    lorentzian_gamma = number_to_tuple(lorentzian_gamma, dimension)
    ensemble_mean = number_to_tuple(ensemble_mean, dimension)
    sampling_limit = number_to_tuple(sampling_limit, dimension)
    num_samples = number_to_tuple(num_samples, dimension)

    voigt_hwhm = []
    for i in range(dimension):
        sigma = gaussian_sigma[i]
        gamma = lorentzian_gamma[i]

        if sigma == 0.0 and gamma == 0.0:
            raise ValueError(
                "At least one of gaussian_sigma or lorentzian_gamma must be non-zero."
            )

        # Voigt HWHM estimate via Thompson et al. (1987) for the sampling range
        fG = 2.0 * sigma * np.sqrt(2.0 * np.log(2.0))  # Gaussian FWHM
        fL = 2.0 * gamma  # Lorentzian FWHM
        f5 = (
            fG**5
            + 2.69269 * fG**4 * fL
            + 2.42843 * fG**3 * fL**2
            + 4.47163 * fG**2 * fL**3
            + 0.07842 * fG * fL**4
            + fL**5
        )
        voigt_hwhm.append(f5 ** (1.0 / 5.0) / 2.0)

    def kernel(i: int, x: np.ndarray) -> np.ndarray:
        sigma = gaussian_sigma[i]
        gamma = lorentzian_gamma[i]

        if sigma == 0.0:
            return 1.0 / (1.0 + (x / gamma) ** 2)
        elif gamma == 0.0:
            return np.exp(-0.5 * x**2 / sigma**2)
        else:
            z = (x + 1j * gamma) / (sigma * np.sqrt(2.0))
            return np.real(wofz(z))

    return _distribution_from_kernel(
        dimension,
        num_samples,
        center,
        ensemble_mean,
        range_width=tuple(voigt_hwhm),
        sampling_limit=sampling_limit,
        normalize=_validate_normalize(normalize),
        kernel=kernel,
    )


def pseudo_voigtian(
    gaussian_sigma: float | tuple[float, ...],
    lorentzian_gamma: float | tuple[float, ...],
    eta: float | tuple[float, ...],
    num_samples: int | tuple[int, ...],
    dimension: int = 1,
    center: float | tuple[float, ...] = 0.0,
    ensemble_mean: bool | tuple[bool, ...] = True,
    sampling_limit: float | tuple[float, ...] = 10.0,
    normalize: str = "probability",
) -> MultidimensionalDistribution:
    """
    Return a distribution with values weighted according to a (multidimensional)
    pseudo-Voigtian distribution, which is a weighted linear sum of a Gaussian and
    a Lorentzian (not their convolution). The values are evenly spaced within a
    given truncation of the distribution.

    On each axis, a Gaussian plus a Lorentzian, each of unit peak height, weighted
    by η. Verbeeck et al. (2012) model the source as a radial 2D Gaussian plus a
    bivariate Cauchy distribution, weighted by their shares of the intensity;
    Nguyen et al. (2014) use it with equal shares. With ``dimension=1`` this
    function is the line projection of that source, for σ = d/(π√2), γ = c/(2π)
    and η/(1 − η) = 2ad / ((1 − a)√π c), with a, c and d as in Verbeeck et al.,
    Eq. 13. In two dimensions the product of the per-axis profiles is not their
    radial source. See :func:`voigtian` for the true convolution (exact Voigt
    profile).

    Parameters
    ----------
    gaussian_sigma : float or tuple of float
        The standard deviation (σ) of the Gaussian component. May be given for
        each axis as a tuple, or as a single number equal for all axes.
    lorentzian_gamma : float or tuple of float
        The half-width at half-maximum (HWHM, γ) of the Lorentzian component.
        May be given for each axis as a tuple, or as a single number equal for
        all axes.
    eta : float or tuple of float
        The Lorentzian's share η ∈ [0, 1] of the peak height: on each axis the
        kernel is (1 − η)·exp(−x²/2σ²) + η/(1 + x²/γ²), normalized after mixing,
        so η = 0 gives a pure Gaussian and η = 1 a pure Lorentzian. η is not the
        Lorentzian's share of the area, which on an untruncated axis is
        η·πγ / ((1 − η)·√(2π)·σ + η·πγ): 0.556 for σ = γ and η = 0.5 (0.540 with
        201 samples, truncated at ±10 widths). For an area share A, use
        η = A·√(2π)·σ / (A·√(2π)·σ + (1 − A)·πγ). May be given for each axis as a
        tuple, or as a single number equal for all axes.
    num_samples : int or tuple of int
        Number of evenly spaced samples. May be given for each axis as a tuple,
        or as a single number equal for all axes.
    dimension : int, optional
        Number of dimensions of the distribution.
    center : float or tuple of float
        The center of the distribution (default is 0.0). May be given for each
        axis as a tuple, or as a single number equal for all axes.
    ensemble_mean : bool or tuple of bool, optional
        If True, the mean of the ensemble of measurements defined by the
        distribution is calculated, otherwise the full ensemble is kept.
        Default is True.
    sampling_limit : float or tuple of float, optional
        Truncate the distribution at this many widths (default is 10.0). The
        effective width is max(σ, γ), so the range is sampling_limit·max(σ, γ)
        on each side of the center.
    normalize : str, optional
        Scaling of the stored probability weights: 'probability' (default)
        normalizes them to sum to one. The weights are probabilities applied when
        the ensemble is reduced (Σ p_i I_i / Σ p_i), so the scaling never changes a
        reduced result. 'intensity' and 'amplitude' are deprecated remnants of the
        former convention in which the weights multiplied the wave amplitude; both
        now emit a FutureWarning and behave as 'probability'.

    Notes
    -----
    The pseudo-Voigt profile is

        PV(x) = (1 - η) · G(x; σ) + η · L(x; γ)

    where G and L are un-normalized Gaussian and Lorentzian profiles evaluated
    on the same grid, and the result is normalized before use.

    Width parameterization:

    * ``gaussian_sigma`` (σ): standard deviation; FWHM_G = 2√(2 ln 2)·σ ≈ 2.3548·σ.
    * ``lorentzian_gamma`` (γ): HWHM; FWHM_L = 2γ.

    For the same FWHM, γ = FWHM / 2 whereas σ = FWHM / (2√(2 ln 2)) ≈ FWHM / 2.3548.

    References
    ----------
    D.T. Nguyen, S.D. Findlay, J. Etheridge, "The spatial coherence function
        in scanning transmission electron microscopy and spectroscopy",
        *Ultramicroscopy* **146**, 6–16 (2014).
        https://doi.org/10.1016/j.ultramic.2014.04.008
    J. Verbeeck, A. Béché, W. Van den Broek, "A holographic method to measure the
        source size broadening in STEM", *Ultramicroscopy* **120**, 35–40 (2012).
    """
    center = number_to_tuple(center, dimension)
    gaussian_sigma = number_to_tuple(gaussian_sigma, dimension)
    lorentzian_gamma = number_to_tuple(lorentzian_gamma, dimension)
    eta = number_to_tuple(eta, dimension)
    ensemble_mean = number_to_tuple(ensemble_mean, dimension)
    sampling_limit = number_to_tuple(sampling_limit, dimension)
    num_samples = number_to_tuple(num_samples, dimension)

    hw = []
    for i in range(dimension):
        h = max(gaussian_sigma[i], lorentzian_gamma[i])
        if h == 0.0:
            raise ValueError(
                "At least one of gaussian_sigma or lorentzian_gamma must be non-zero."
            )
        hw.append(h)

    def kernel(i: int, x: np.ndarray) -> np.ndarray:
        sigma = gaussian_sigma[i]
        gamma = lorentzian_gamma[i]
        eta_i = eta[i]

        if sigma == 0.0:
            g_weights = np.zeros_like(x)
            # For an even num_samples the symmetric grid has no sample
            # exactly at x=0 (it falls between index n//2-1 and n//2), so
            # use the grid point closest to the center rather than assuming
            # index n//2 lands on it.
            g_weights[np.argmin(np.abs(x))] = 1.0
        else:
            g_weights = np.exp(-0.5 * x**2 / sigma**2)

        if gamma == 0.0:
            l_weights = np.zeros_like(x)
            l_weights[np.argmin(np.abs(x))] = 1.0
        else:
            l_weights = 1.0 / (1.0 + (x / gamma) ** 2)

        return (1.0 - eta_i) * g_weights + eta_i * l_weights

    return _distribution_from_kernel(
        dimension,
        num_samples,
        center,
        ensemble_mean,
        range_width=tuple(hw),
        sampling_limit=sampling_limit,
        normalize=_validate_normalize(normalize),
        kernel=kernel,
    )


@overload
def validate_distribution(
    distribution: BaseDistribution | tuple | list | np.ndarray,
) -> BaseDistribution: ...


@overload
def validate_distribution(distribution: int) -> int: ...


@overload
def validate_distribution(distribution: float) -> float: ...


def validate_distribution(
    distribution: BaseDistribution | tuple | list | np.ndarray | SupportsFloat,
) -> BaseDistribution | float | int:
    """
    Parameters
    ----------
    distribution : BaseDistribution or Iterable or Number
        The input distribution to be validated.

    Returns
    -------
    BaseDistribution or Number
        The validated distribution. If the input distribution is already a
        valid distribution, it is returned as is. If the input distribution is
        a single number, it is returned unchanged. If the input distribution is
        an ndarray with shape (0,), its single element is returned. If the input
        distribution is a tuple, list, or ndarray, it is converted to an ndarray
        and wrapped into a DistributionFromValues object where each value has
        equal weight. Otherwise, a ValueError is raised.

    Raises
    ------
    ValueError
        If the input distribution is not a valid distribution or .
    """
    if isinstance(distribution, (BaseDistribution, Number, str)):
        return distribution

    elif isinstance(distribution, np.ndarray) and len(distribution.shape) == 0:
        return distribution.item()

    elif isinstance(distribution, (tuple, list, np.ndarray)):
        distribution = np.array(distribution)

        # One weight per value (not ``ones_like``: for an (N, 2) array of tilts
        # that would give (N, 2) weights, misaligned with the N values).
        return DistributionFromValues(
            distribution, np.ones(len(distribution), dtype=get_dtype(complex=False))
        )
    else:
        raise ValueError(
            f"value {distribution} is not a single number or could not be converted to",
            "a valid distribution",
        )


def tuple_range_except(n, i):
    return tuple(x for x in range(n) if x != i)


def _unpack_distributions(
    *args: float | BaseDistribution, shape: tuple[int, ...], xp: ArrayModule = np
) -> tuple[float | np.ndarray, ...]:
    """Broadcastable parameter values of the given (distributions of) parameters.

    The distribution weights are not returned: they are probabilities carried by
    the ensemble axis metadata and applied when the ensemble is reduced.
    """
    if len(args) == 0:
        return ()

    xp = get_array_module(xp)
    dtype = get_dtype(complex=False)

    num_new_axes = sum(len(arg.shape) for arg in args if hasattr(arg, "shape"))
    base_axes = tuple(range(num_new_axes, num_new_axes + len(shape)))

    unpacked = []
    i = 0
    for arg in args:
        if not isinstance(arg, BaseDistribution):
            unpacked.append(arg)
        else:
            axis = tuple_range_except(num_new_axes, i) + base_axes
            values = xp.asarray(np.expand_dims(arg.values, axis=axis), dtype=dtype)
            unpacked.append(values)
            i += 1

    return tuple(unpacked)


class EnsembleFromDistributions(Ensemble, EqualityMixin, CopyMixin):
    """
    Base object for ensembles based on distributions.

    Parameters
    ----------
    distributions : tuple of str, optional
        Names of properties that may be described by a distribution.
    """

    def __init__(self, distributions: tuple[str, ...] = (), **kwargs):
        self._distributions = distributions
        super().__init__(**kwargs)

    @property
    def _num_ensemble_axes(self) -> int:
        return sum(
            len(distribution.shape)
            for distribution in self._distribution_properties.values()
        )

    @property
    def _distribution_properties(self) -> dict[str, BaseDistribution]:
        ensemble_parameters = {}
        for parameter in self._distributions:
            value = getattr(self, parameter)
            if hasattr(value, "values"):
                ensemble_parameters[parameter] = value
        return ensemble_parameters

    @property
    def ensemble_shape(self) -> tuple[int, ...]:
        return tuple(
            sum(distribution.shape)
            for distribution in self._distribution_properties.values()
        )

    @property
    def _default_ensemble_chunks(self) -> Chunks:
        return ("auto",) * len(self.ensemble_shape)

    def _partition_args(self, chunks: Optional[Chunks] = 1, lazy: bool = True) -> tuple:
        distributions = self._distribution_properties

        chunks = self._validate_ensemble_chunks(chunks)
        blocks = tuple(
            distribution.divide(n, lazy=lazy)
            for distribution, n in zip(distributions.values(), chunks)
        )
        return blocks

    @classmethod
    def _partial_transform(cls, *args, keys, **kwargs) -> np.ndarray:
        assert len(args) == len(keys)

        args = unpack_blockwise_args(args)
        kwargs = {**kwargs, **{key: arg for key, arg in zip(keys, args)}}

        new_transform = _wrap_with_array(cls(**kwargs), len(keys))

        return new_transform

    def _from_partitioned_args(self) -> Callable[..., np.ndarray]:
        keys = tuple(self._distribution_properties.keys())
        kwargs = self._copy_kwargs()
        return partial(self._partial_transform, keys=keys, **kwargs)
