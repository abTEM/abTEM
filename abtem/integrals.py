"""Module to describe projection integrals of radial potential parametrizations."""

from __future__ import annotations

from abc import ABCMeta, abstractmethod
from collections import OrderedDict
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from typing import TYPE_CHECKING, Callable, Optional

import numba  # type: ignore
import numpy as np
from ase import Atoms
from ase.data import chemical_symbols
from numba import jit  # type: ignore
from scipy.optimize import brentq  # type: ignore
from scipy.special import erf, j0  # type: ignore

from abtem.core import _numba_threads, backend, config
from abtem.core.backend import (
    asnumpy,
    cp,
    device_name_from_array_module,
    get_array_module,
)
from abtem.core.fft import full_spectrum, half_spectrum, real_from_half_spectrum
from abtem.core.grid import (
    disk_meshgrid,
    polar_spatial_frequencies,
    spatial_frequencies,
)
from abtem.core.utils import CopyMixin, EqualityMixin, get_dtype
from abtem.parametrizations import PengParametrization, validate_parametrization
from abtem.potentials.finer_grid import (
    TAPER_START,
    host_irfft2,
    host_rfft2,
    pad_half_spectrum,
    taper,
)

if cp is not None:
    from abtem.core._cuda import (
        interpolate_radial_functions as interpolate_radial_functions_cuda,
    )
else:
    interpolate_radial_functions_cuda = None

if TYPE_CHECKING:
    from abtem.parametrizations import Parametrization


_MAX_CACHE_ENTRIES = 32

# Kept as the name the scattering-factor tests import.
_MAX_SCATTERING_FACTOR_ENTRIES = _MAX_CACHE_ENTRIES


class _CacheStateMixin:
    """Normalise cache attributes restored from an older pickle.

    ``__setstate__`` gets ``__dict__`` verbatim, so an integrator pickled
    before one of these caches existed comes back missing it, and one pickled
    while they were plain dicts comes back with objects that have ``.get`` but
    not ``.put``. The miss path, not the hit path, would then raise. Restore both
    to the current container.
    """

    _cache_attributes: tuple[str, ...] = ()

    def __getstate__(self):
        """Drop the caches on the way out.

        abTEM pickles integrators into every task graph, so a populated cache
        rides along to every worker. Measured on a warm four-configuration
        frozen-phonon graph at 512^2, the caches this file keeps inflate it
        126x (scattering factor), 532x (quadrature) and 39x (gaussian); a
        sampling sweep takes a pickled quadrature integrator to 69 MB. That is
        the same mechanism this commit cites when deleting the two caches that
        never stored -- keeping the others un-dropped while deleting those for
        graph inflation would be incoherent.

        They are pure derived state that any worker can rebuild, and
        __setstate__ below recreates them empty. Same discipline as
        _local_potential_on_device.__getstate__ in core_loss.py (PR #375).

        This also settles the __eq__/tokenize disagreement: two integrators
        that compare equal now tokenize equal, because tokenize pickles.
        """
        state = self.__dict__.copy()
        for name in self._cache_attributes:
            state.pop(name, None)
        return state

    def __setstate__(self, state):
        """Restore, with every cache empty.

        Contents are deliberately not carried over, even when the state dict
        has them. Only a pickle written before __getstate__ existed can, and
        its entries are keyed in the *old* shape -- _sorted_disks without a
        precision component, _tables without sampling -- so reusing them would
        serve a value found under an incomplete key, which is the whole defect
        this commit exists to fix. They are derived state; recomputing costs a
        miss and gives the same answer.

        The attribute still has to be replaced rather than trusted: an
        integrator pickled before one of these caches existed comes back missing it
        entirely, and one pickled while they were plain dicts comes back with an
        object that has .get but not .put, so the miss path -- not the hit path --
        raised AttributeError.
        """
        self.__dict__.update(state)
        for name in self._cache_attributes:
            self.__dict__[name] = _DeviceArrayCache()


class _DeviceArrayCache(Mapping):
    """A bounded, least-recently-used cache of computed arrays.

    Deliberately a plain ``OrderedDict`` rather than ``functools.lru_cache``: a
    per-instance ``lru_cache`` wrapping a bound method is not picklable -- it
    resolves by ``__qualname__`` and no longer matches the class attribute of
    that name -- which breaks dask's processes scheduler and ``distributed``,
    i.e. the multi-GPU layout these device keys exist to serve. It also breaks
    ``EqualityMixin`` comparison and ``deepcopy``. See PR #388.

    Eviction cannot race: ``popitem`` and ``move_to_end`` are single C-level
    dict operations, and the ``KeyError`` a losing thread sees is caught rather
    than escaping to the caller.
    """

    def __init__(self, maxsize: int = _MAX_CACHE_ENTRIES):
        self._maxsize = maxsize
        self._entries: OrderedDict = OrderedDict()

    def get(self, key, default=None):
        """The cached value for ``key``, or ``default``, refreshing its recency.

        The two-argument form matters: ``tables`` and ``scattering_factors``
        are public properties that returned a plain dict before this container
        existed, and keeping them dict-like is the whole reason this is a
        Mapping. A one-argument override shadows ``Mapping.get`` and makes
        ``scattering_factors.get(key, "not cached")`` -- ordinary dict usage --
        raise TypeError instead of returning the default.
        """
        try:
            value = self._entries[key]
        except KeyError:
            return default
        try:
            self._entries.move_to_end(key)
        except KeyError:  # evicted by another thread; the value is still ours
            pass
        return value

    def put(self, key, value):
        """Store ``value`` under ``key`` and return it."""
        while len(self._entries) >= self._maxsize:
            try:
                self._entries.popitem(last=False)
            except KeyError:  # another thread emptied it
                break
        self._entries[key] = value
        return value

    def __len__(self) -> int:
        return len(self._entries)

    def __iter__(self):
        return iter(self._entries)

    # ``QuadratureProjectionIntegrals.tables`` and
    # ``ScatteringFactorProjectionIntegrals.scattering_factors`` are public
    # properties that returned a plain dict before this container existed, so
    # it has to keep behaving like one -- Mapping supplies keys/values/items/
    # __contains__/get on top of __getitem__/__iter__/__len__. Note Mapping
    # also supplies __eq__, which is why ours is defined *after* this in the
    # class body and wins.
    def __getitem__(self, key):
        return self._entries[key]

    def __eq__(self, other) -> bool:
        # A cache is incidental state, never identity: two integrators with the
        # same parametrization are the same integrator whether or not either
        # has been used. Comparing contents would make a used integrator differ
        # from an identical fresh one.
        #
        # This fixes the comparison at the *integrator* level only. A built
        # Potential still compares unequal to an identical unbuilt one, because
        # Potential.build() populates _sliced_atoms lazily -- the same defect
        # shape one level up, and out of scope here.
        return isinstance(other, _DeviceArrayCache)

    __hash__ = None


def _precision_key() -> str:
    """The current precision, as a cache-key component.

    Every cached value here is built through ``get_dtype``, directly or via
    ``spatial_frequencies``, so a key without it serves a float32 entry to a
    float64 request. Silent, and small enough that ``np.allclose`` with default
    tolerances calls the wrong answer correct.
    """
    return str(np.dtype(get_dtype(complex=False)))


def _device_cache_key(device, like=None) -> str | tuple[str, int]:
    """Name the concrete device a cached array belongs to.

    The ``device`` threaded through the integrators is the plain "cpu"/"gpu"
    string, which does not distinguish one GPU from another. Read the device
    off ``like`` -- an array the cached value will be combined with -- the way
    ``_local_potential_on_device`` (core_loss.py) and
    ``_radial_binning_device_arrays`` (measurements.py) read it off theirs.
    That is what makes the key right when one process drives several GPUs: the
    ambient CUDA context can differ from the device an array actually lives on.

    Without ``like`` there is nothing to anchor to and the current device is
    the best available answer. Callers that have an array should pass it.
    """
    xp = get_array_module(device)
    if xp is np:
        return "cpu"
    if backend.tp is not None and xp is backend.tp:
        # Metal exposes a single device, so its identity needs no index -- and
        # a torch device carries no `id` to read one from.
        return "mps"
    if like is not None and get_array_module(like) is not np:
        return ("gpu", int(like.device.id))
    return ("gpu", int(xp.cuda.Device().id))


class FieldIntegrator(EqualityMixin, CopyMixin, metaclass=ABCMeta):
    """Base class for projection integrator object used for calculating projection
    integrals of radial potentials.

    Parameters
    ----------
    periodic : bool
        True indicates that the projection integrals are periodic perpendicular to the
        projection direction.
    finite : bool
        True indicates that the projection integrals are finite along the projection
        direction.
    retain_data : bool, optional
        If True, intermediate calculations are kept.
    """

    def __init__(self, periodic: bool, finite: bool, retain_data: bool = False):
        self._periodic = periodic
        self._finite = finite
        self._retain_data = retain_data

    @abstractmethod
    def integrate_on_grid(
        self,
        atoms: Atoms,
        a: float,
        b: float,
        gpts: tuple[int, int],
        sampling: tuple[float, float],
        device: str = "cpu",
    ) -> np.ndarray:
        """
        Integrate radial potential between two limits at the given atomic positions on
        a grid. The integration limits are only used when the integration method is
        finite.

        Parameters
        ----------
        atoms : ase.Atoms
            The atoms whose radial functions are integrated onto the grid.
        a : float
            Lower integration limit of the projection integrals along z [Å]. The limit
            is given relative to the center of the radial function.
        b : float
            Upper integration limit of the projection integrals along z [Å]. The limit
            is given relative to the center of the radial function.
        gpts : two int
            Number of grid points in `x` and `y` describing each slice of the potential.
        sampling : two float
            Sampling of the potential in `x` and `y` [1 / Å].
        device : str, optional
            The device used for calculating the potential, 'cpu' or 'gpu'. The default
            is determined by the user configuration file.
        """

    def _integrate_on_finer_grid(
        self, atoms: Atoms, a: float, b: float, gpts, sampling, finer, device: str
    ):
        """The integrals on the grid `finer` over the extent of `gpts`, for the
        transmission functions of the multislice: a half spectrum (the layout of
        ``rfft2``) and a real-space field that add up to them, either of which may be
        None. An integrator that can do it with less work overrides this."""
        finer_sampling = tuple(d * n / m for d, n, m in zip(sampling, gpts, finer))
        return None, self.integrate_on_grid(
            atoms, a=a, b=b, gpts=finer, sampling=finer_sampling, device=device
        )

    @property
    def periodic(self) -> bool:
        """True indicates that the created projection integrators are implemented only
        for periodic potentials."""
        return self._periodic

    @property
    def finite(self) -> bool:
        """True indicates that the created projection integrators are implemented only
        for infinite potential projections."""
        return self._finite

    @abstractmethod
    def cutoff(self, symbol: str) -> float:
        """Radial cutoff of the potential for the given chemical symbol."""


def _displacement_window(k2, sigma: float, xp=np):
    """Fourier transform, at the squared frequencies `k2`, of a normalized Gaussian of
    standard deviation `sigma`: what smoothing by it multiplies a spectrum with."""
    return xp.exp(k2 * float(-2 * np.pi**2 * sigma**2))


def correction_projected_scattering_factors(
    symbol, gpts, sampling, short_range="lobato", long_range="peng"
):
    short_range = validate_parametrization(short_range)
    long_range = validate_parametrization(long_range)

    k, _ = polar_spatial_frequencies(gpts, sampling)

    short_range = short_range.projected_scattering_factor(symbol)
    long_range = long_range.projected_scattering_factor(symbol)

    correction = short_range(k**2) - long_range(k**2)
    # Nothing is divided out here: `delta_spectrum` places the atoms exactly, so
    # there is no pixel response to compensate.
    return correction


def gaussian_projected_scattering_factors(
    symbol, gpts, sampling, parametrization="peng"
):
    parametrization = validate_parametrization(parametrization)

    parameters = parametrization.scaled_parameters(
        symbol, "projected_scattering_factor"
    )

    k, _ = polar_spatial_frequencies(gpts, sampling)

    a = parameters[0, :, None, None]
    b = parameters[1, :, None, None]

    projected_gaussians = a * np.exp(-b * k[None] ** 2.0)
    return projected_gaussians


def gaussian_projection_weights(symbol, a, b, parametrization="peng"):
    parametrization = validate_parametrization(parametrization)

    parameters = parametrization.scaled_parameters(
        symbol, "projected_scattering_factor"
    )

    scales = np.pi / np.sqrt(parameters[1])[:, None]

    weights = np.abs(erf(scales * b[None]) - erf(scales * a[None])) / 2
    return weights


# Largest scale-relative deviation between a Gaussian-form parametrization and
# the Gaussian sum rebuilt from its own parameters. Peng reaches 1.8e-07 at
# float32; Kirkland and Lobato are 0.275 and 2.3-3.8.
_GAUSSIAN_FORM_TOLERANCE = 1e-4


def _check_gaussian_form(parametrization, symbol: str, gpts, sampling):
    """Raise if the parametrization's own projected scattering factor is not the
    Gaussian sum of its ``scaled_parameters`` on the grid about to be used.

    The class check in ``GaussianProjectionIntegrals`` admits any Peng subclass,
    including one whose function is not Gaussian-form or whose table has a
    different number of terms from the function. Both sides are evaluated at the
    configured precision, so the verdict does not depend on it.
    """
    fp_dtype = get_dtype(complex=False)
    parameters = np.asarray(
        parametrization.scaled_parameters(symbol, "projected_scattering_factor"),
        dtype=fp_dtype,
    )
    k, _ = polar_spatial_frequencies(gpts, sampling)
    k2 = np.asarray(k, dtype=fp_dtype) ** 2.0
    own = np.asarray(
        parametrization.projected_scattering_factor(symbol)(k2), dtype=fp_dtype
    )
    gaussians = parameters[0][:, None, None] * np.exp(
        -parameters[1][:, None, None] * k2
    )
    # Scale-relative: at large k^2 both sides are ~0 and a per-element relative
    # tolerance compares noise with noise.
    deviation = float(np.abs(gaussians.sum(0) - own).max() / np.abs(own).max())
    if not deviation <= _GAUSSIAN_FORM_TOLERANCE:
        raise ValueError(
            f"{type(parametrization).__name__} is not a superposition of Gaussians "
            f"for {symbol!r}: its projected scattering factor differs from the "
            f"Gaussian sum of its parameters by {deviation:.3g} of the peak "
            f"(tolerance {_GAUSSIAN_FORM_TOLERANCE:g})"
        )


# Å: how far below a slice boundary an atom counts as in the slice above it
_BOUNDARY_TOLERANCE = 1e-6


class GaussianProjectionIntegrals(_CacheStateMixin, FieldIntegrator):
    """
    Parameters
    ----------
    parametrization : str or Parametrization, optional
        The correction radial potential parametrization to integrate. Used for
        correcting the dependence of the potential close to the nuclear core.
        Its `sigmas` smooth the whole potential, in the plane of the slices.
        Default is the Lobato parametrization.
    gaussian_parametrization : str or Parametrization, optional
        The Gaussian radial potential parametrization to integrate. Must be a
        :class:`~abtem.parametrizations.PengParametrization` (or a subclass of it)
        whose projected scattering factor is a superposition of Gaussians, as
        built from its ``scaled_parameters``; other parametrizations raise a
        ValueError, and so do `sigmas` other than those of `parametrization`.
        Default is the Peng parametrization.
    cutoff_tolerance : float, optional
        The error tolerance used for deciding the radial cutoff distance of the
        potential [V]. Default is 1e-3.

    Notes
    -----
    The short-range correction is **not** resolved along z. The Gaussian term is:
    each atom contributes to every slice, weighted by the analytic z-integral of
    each Gaussian between that slice's limits. The correction term is not: the
    whole infinitely-projected difference between the two parametrizations is
    added to the one slice the atom's centre falls in.

    Summed over slices the two terms recover the full projection of
    ``parametrization``. The identity holds where the Gaussian sum built from
    ``scaled_parameters`` equals the parametrization's own
    ``projected_scattering_factor``; for Peng they differ by ~1.8e-07 of the
    peak, and the total is exact to that.

    Distribution between slices is a separate matter, and a worse one: it is a
    good approximation only if the difference between the two parametrizations
    is confined to a region thinner than a slice. It is not. Measured for silicon, the fraction
    of the correction that actually belongs in the atom's own slice is 11 % at
    dz = 0.5 A, 20 % at 1 A and 31 % at 2 A, against 44 / 67 / 90 % for the
    atom's own potential: the correction is *less* localised in z than the atom
    it corrects, because a five-Gaussian fit crosses a different functional form
    repeatedly rather than agreeing with it outside the core.

    The cost is a redistribution of potential between neighbouring slices, not a
    change in the total. Building a single silicon atom against
    ``QuadratureProjectionIntegrals`` at matched cutoff, the largest per-slice
    deviation grows as 1/dz -- 0.16 % for one slice holding the whole atom,
    0.62 % at dz = 1 A, 3.5 % at dz = 0.125 A -- while the total stays within
    1563-1643 ppm throughout. **Refining the slicing makes it worse**, which is
    the signature of a model choice rather than a discretisation error.

    Whether that is acceptable, and whether the correction should carry a real
    z-profile, is an open question: giving it one means a numerical z-quadrature
    for that term, since the difference of the two parametrizations has no
    closed-form z-integral. Until it is settled, prefer
    ``QuadratureProjectionIntegrals`` where the distribution of potential within
    a slice matters, and this class where periodicity does.
    """

    _cache_attributes = ("_gaussians", "_corrections", "_band_limits")

    def __init__(
        self,
        parametrization: str | Parametrization = "lobato",
        gaussian_parametrization: str | Parametrization = "peng",
        cutoff_tolerance: float = 1e-3,
    ):
        self._gaussian_parametrization = validate_parametrization(
            gaussian_parametrization
        )
        # The Gaussians are built from the (2, n) amplitude/width table of
        # scaled_parameters, which other parametrizations (Lobato) also have
        # but which they do not evaluate as a Gaussian sum.
        if not isinstance(self._gaussian_parametrization, PengParametrization):
            raise ValueError(
                "gaussian_parametrization must be a superposition of Gaussians, "
                "such as Peng, got "
                f"{type(self._gaussian_parametrization).__name__}"
            )

        self._correction_parametrization = validate_parametrization(parametrization)

        # The two make up one potential, which has one smoothing width.
        sigmas = self._gaussian_parametrization.sigmas
        if sigmas and sigmas != self._correction_parametrization.sigmas:
            raise ValueError(
                "gaussian_parametrization has other sigmas than parametrization; "
                "give the sigmas to parametrization, which smooths the whole "
                "potential"
            )

        self._cutoff_tolerance = cutoff_tolerance

        super().__init__(periodic=True, finite=True)

        # integrate_on_grid runs once per slice per species and recomputes
        # both parametrization arrays each time -- 46x redundant for a 46-slice
        # cell, and 65-70 % of CPU build time (89 % on GPU at 1024^2, which is
        # why the device could not help). The previous commit deleted these two
        # caches because as written they were unusable: they never stored, their
        # key omitted precision, and they rode into every task graph. Restored
        # here with the key they always needed and excluded from __getstate__.
        self._gaussians = _DeviceArrayCache()
        self._corrections = _DeviceArrayCache()
        self._band_limits = _DeviceArrayCache()

    @property
    def cutoff_tolerance(self):
        """The error tolerance used for deciding the radial cutoff distance of the
        potential [V]."""
        return self._cutoff_tolerance

    @property
    def gaussian_parametrization(self):
        """The Gaussian radial potential parametrization that is superposed to build
        the projected field: a :class:`~abtem.parametrizations.PengParametrization`
        whose projected scattering factor is a superposition of Gaussians."""
        return self._gaussian_parametrization

    @property
    def correction_parametrization(self):
        """The radial potential parametrization the short-range correction is taken
        from. Set by the `parametrization` argument, which is named for consistency
        with the other integrators; the correction is the difference between this
        parametrization and `gaussian_parametrization`."""
        return self._correction_parametrization

    def cutoff(self, symbol: str) -> float:
        return optimize_cutoff(
            self.gaussian_parametrization.potential(symbol),
            self.cutoff_tolerance,
            a=1e-3,
            b=1e3,
        )  # noqa

    def _smooth(self, array, symbol, gpts, sampling):
        """The scattering factors in `array` for atoms smoothed by their sigma."""
        sigma = self._correction_parametrization.sigmas.get(symbol)
        if sigma is None:
            return array
        k, _ = polar_spatial_frequencies(gpts, sampling)
        return array * _displacement_window(k**2, sigma)

    def get_gaussians(self, symbol, gpts, sampling):
        # Host-side: the helper takes no device, so the key needs none -- but
        # it does need the precision, which reaches the value through
        # spatial_frequencies.
        key = (symbol, tuple(gpts), tuple(sampling), _precision_key())
        cached = self._gaussians.get(key)
        if cached is not None:
            return cached

        _check_gaussian_form(self._gaussian_parametrization, symbol, gpts, sampling)

        gaussians = gaussian_projected_scattering_factors(
            symbol, gpts, sampling, parametrization=self._gaussian_parametrization
        )
        return self._gaussians.put(
            key, self._smooth(gaussians, symbol, gpts, sampling)
        )

    def get_corrections(self, symbol, gpts, sampling):
        key = (symbol, tuple(gpts), tuple(sampling), _precision_key())
        cached = self._corrections.get(key)
        if cached is not None:
            return cached

        _check_gaussian_form(self._gaussian_parametrization, symbol, gpts, sampling)

        corrections = correction_projected_scattering_factors(
            symbol,
            gpts,
            sampling,
            short_range=self._correction_parametrization,
            long_range=self._gaussian_parametrization,
        )
        return self._corrections.put(
            key, self._smooth(corrections, symbol, gpts, sampling)
        )

    def _integrate_gaussians(self, positions, symbol, a, b, gpts, sampling, device):
        gaussians = self.get_gaussians(symbol, gpts, sampling)

        shifted_a = a - positions[:, 2]
        shifted_b = b - positions[:, 2]

        weights = gaussian_projection_weights(
            symbol,
            shifted_a,
            shifted_b,
            parametrization=self._gaussian_parametrization,
        )

        xp = get_array_module(device)
        fp_dtype = get_dtype(complex=False)
        cx_dtype = get_dtype(complex=True)
        positions = positions[:, :2] / sampling
        # The parametrization helpers are host-only, so move their results
        # across before they meet a device array. Cast on the way: the
        # parameters are float64 regardless of the configured precision, so
        # transferring them raw moves twice the bytes a float32 run needs.
        # Only on device -- casting on the host path would change CPU results.
        if xp is not np:
            gaussians = xp.asarray(gaussians, dtype=fp_dtype)
            weights = xp.asarray(weights, dtype=fp_dtype)

        spectrum = xp.zeros((gpts[0], gpts[1] // 2 + 1), dtype=cx_dtype)
        # Was hardcoded to 5 while the parametrization became configurable, so
        # a six-term parametrization silently dropped its last Gaussian and a
        # three-term one raised IndexError.
        for i in range(len(gaussians)):
            deltas = delta_spectrum(positions, gpts, weights=weights[i], xp=xp)
            spectrum += deltas * gaussians[i][:, : spectrum.shape[1]].astype(cx_dtype)

        return spectrum

    def _integrate_corrections(self, positions, symbol, a, b, gpts, sampling, device):
        corrections = self.get_corrections(symbol, gpts, sampling)

        xp = get_array_module(device)
        fp_dtype = get_dtype(complex=False)
        if xp is not np:
            # Real, not complex: the imaginary part is identically zero, so a
            # complex cast saved nothing at float32 and doubled the transfer at
            # float64 -- and left cpu and gpu disagreeing on dtype.
            corrections = xp.asarray(corrections, dtype=fp_dtype)

        # Each atom belongs to one slice. The last limit is a sum of thicknesses that
        # may round to just above the height of the cell, and the periodic image of
        # an atom at z = 0 would then be in the last slice, besides the atom in the
        # first. Limits a little lower keep the rounding away from the atomic planes.
        z = positions[:, 2] + _BOUNDARY_TOLERANCE
        positions = positions[(z >= a) & (z < b)]
        deltas = delta_spectrum(positions[:, :2] / sampling, gpts, xp=xp)

        return deltas * corrections[:, : deltas.shape[1]]

    def integrate_on_grid(
        self,
        atoms: Atoms,
        a: float,
        b: float,
        gpts: tuple[int, int],
        sampling: tuple[float, float],
        device: str = "cpu",
    ) -> np.ndarray:
        xp = get_array_module(device)

        spectrum = xp.zeros(
            (gpts[0], gpts[1] // 2 + 1), dtype=get_dtype(complex=True)
        )
        for number in np.unique(atoms.numbers):
            positions = atoms.positions[atoms.numbers == number]
            symbol = chemical_symbols[number]

            spectrum += self._integrate_gaussians(
                positions, symbol, a, b, gpts, sampling, device
            )
            spectrum += self._integrate_corrections(
                positions, symbol, a, b, gpts, sampling, device
            )

        spectrum *= _cached_band_limit(self._band_limits, gpts, spectrum)
        spectrum /= float(sampling[0] * sampling[1])

        return real_from_half_spectrum(spectrum, gpts)


def _emulates_float64_on_metal(xp, gpts, device=None) -> bool:
    """Whether float64 work on the host is to run on the Metal GPU, in emulated
    double precision (the device 'mps' with precision float64): on a grid the
    GPU's FFT can do, and the host does the others."""
    if not (
        xp is np
        and backend.emulates_float64(device if isinstance(device, str) else None)
        and get_dtype(complex=False) == np.float64
    ):
        return False

    from abtem.core import _double_float

    try:
        _double_float.check_transform(tuple(gpts))
    except ValueError:
        return False
    return True


def sinc(
    gpts: tuple[int, int], sampling: tuple[float, float], device: str = "cpu"
) -> np.ndarray:
    """
    Returns an array representing a 2D sinc function centered at [0, 0].

    The function is ``sin(k) / k`` times the area of a pixel, with `k` the spatial
    frequency in cycles per pixel, without the factor of π that the Fourier transform
    of a pixel has (``sin(π k) / (π k)``). It does therefore not compensate for the
    size of the pixels. abTEM no longer uses it: `delta_spectrum` places the atoms at
    their exact positions.

    Parameters
    ----------
    gpts : two int
        Number of grid points in the first and second dimension to evaluate the sinc
        over.
    sampling : two float
        Size of the pixels of the grid determining the scale of the sinc.
    device : str
        The array is created on this device ('cpu' or 'gpu').

    Returns
    -------
    sinc : numpy.ndarray
        2D sinc function.
    """
    xp = get_array_module(device)
    kx, ky = spatial_frequencies(gpts, sampling, return_grid=False, xp=xp)
    k = xp.sqrt((kx[:, None] * sampling[0]) ** 2 + (ky[None] * sampling[1]) ** 2)
    dk2 = sampling[0] * sampling[1]
    k[0, 0] = 1
    sinc = xp.sin(k) / k * dk2
    sinc[0, 0] = dk2
    return sinc


def superpose_deltas(
    positions: np.ndarray,
    array: np.ndarray,
    weights: Optional[np.ndarray] = None,
    round_positions: bool = False,
) -> np.ndarray:
    """
    Add superposition of delta functions at given positions to a 2D array.

    Parameters
    ----------
    positions : numpy.ndarray
        Array of 2D positions as an nx2 array. The positions are given in units of
        pixels.
    array : numpy.ndarray
        The delta functions are added to this 2D array.
    weights : numpy.ndarray, optional
        If given each delta function is weighted by the given factor. Must match the
        length of `positions`.
    round_positions : bool, optional
        If True, the delta function positions are rounded to the center of the nearest
        pixel, otherwise subpixel precision is used.

    Returns
    -------
    array : numpy.ndarray
        The array with the delta functions added.
    """

    xp = get_array_module(array)
    shape = array.shape

    positions = xp.array(positions)

    if round_positions:
        rounded = xp.round(positions).astype(xp.int32)
        i, j = rounded[:, 0][None] % shape[0], rounded[:, 1][None] % shape[1]
        v = xp.array([1.0], dtype=get_dtype(complex=False))[:, None]
    else:
        rounded = xp.floor(positions).astype(xp.int32)
        rows, cols = rounded[:, 0], rounded[:, 1]
        x = positions[:, 0] - rows
        y = positions[:, 1] - cols
        xy = x * y
        i = xp.array([rows % shape[0], (rows + 1) % shape[0]] * 2)
        j = xp.array([cols % shape[1]] * 2 + [(cols + 1) % shape[1]] * 2)
        v = xp.array(
            [1 + xy - y - x, x - xy, y - xy, xy], dtype=get_dtype(complex=False)
        )

    if weights is not None:
        v = v * weights[None]

    xp.add.at(array, (i, j), v)

    return array


# Width in pixels, and shape as a multiple of the width, of the kernel that
# `delta_spectrum` spreads each atom with, by the precision. Its error up to
# `_KERNEL_ACCURATE_UP_TO` is below 1e-6 in single and 1e-12 in double precision.
_SPREADING_KERNELS = {"float32": (10, 2.0), "float64": (18, 2.0625)}
# The same for the finer grid of the transmission functions, whose potential reaches
# nearly to its Nyquist frequency: an error of the transmission function below 1e-4 in
# single and 1e-5 in double precision.
_FINER_GRID_KERNELS = {"float32": (12, 1.75), "float64": (16, 1.6)}
# fraction of the Nyquist frequency of each axis
_KERNEL_ACCURATE_UP_TO = 2 / 3
# Atoms spread at once, which bounds the memory of their weights
_ATOMS_PER_SPREAD = 16384


@lru_cache(maxsize=64)
def _kernel_fourier_transform(n: int, count: int, width: int, beta: float):
    """Fourier transform of the spreading kernel at the first `count` frequencies of
    an axis of `n` points, on the host."""
    nodes, weights = np.polynomial.legendre.leggauss(400)
    kernel = np.exp(beta * (np.sqrt(1.0 - nodes**2) - 1.0))
    j = np.arange(count)
    k = np.minimum(j, n - j) / n
    return (weights * kernel * (width / 2)) @ np.cos(np.pi * width * np.outer(nodes, k))


def _kernel_weights(xp, positions: np.ndarray, n: int, width: int, beta: float):
    """The `width` pixels that each of the positions (in pixels, on the host) is
    spread over along an axis of `n` points, and the kernel there."""
    fp_dtype = get_dtype(complex=False)
    first = np.ceil(positions - width / 2)
    # the distance to the first pixel is small, so it keeps its digits in single
    # precision however large the grid
    shift = xp.asarray(first - positions, dtype=fp_dtype)
    first = xp.asarray((first % n).astype(np.int64))

    offsets = xp.arange(width)
    z = (shift[:, None] + xp.asarray(offsets, dtype=fp_dtype)[None]) * (2.0 / width)
    values = 1.0 - z * z
    values = xp.exp(beta * (xp.sqrt(xp.where(values > 0.0, values, 0.0)) - 1.0))

    # exact at k = 0, which conserves the integral of the potential
    integral = float(_kernel_fourier_transform(n, 1, width, beta)[0])
    values *= integral / values.sum(axis=1)[:, None]
    return (first[:, None] + offsets[None]) % n, values


@jit(nopython=True, nogil=True)
def _add_kernels(grid, rows, row_values, columns, column_values, weights):
    for p in range(rows.shape[0]):
        for a in range(rows.shape[1]):
            row = rows[p, a]
            value = row_values[p, a] * weights[p]
            for b in range(columns.shape[1]):
                grid[row, columns[p, b]] += value * column_values[p, b]


def _spread_delta_spectrum(
    positions: np.ndarray,
    gpts: tuple[int, int],
    weights: Optional[np.ndarray],
    xp,
    finer_grid: bool = False,
) -> np.ndarray:
    """`delta_spectrum` by spreading the atoms over a few pixels each with a smooth
    kernel, transforming, and dividing by the transform of the kernel. On a finer grid
    `ScatteringFactorProjectionIntegrals._finer_factor` holds that division."""
    n, m = gpts
    fp_dtype = get_dtype(complex=False)
    kernels = _FINER_GRID_KERNELS if finer_grid else _SPREADING_KERNELS
    width, shape = kernels[np.dtype(fp_dtype).name]
    beta = shape * width

    # A GPU adds the kernels in no fixed order, and floating-point numbers then round
    # differently from run to run. On CUDA the grid is summed in fixed point, scaled for
    # the largest sum a pixel could hold: integers add exactly in any order. Metal has
    # no 64-bit atomic addition, so there the host adds the kernels.
    fixed_point = cp is not None and xp is cp
    if fixed_point:
        total = len(positions) if weights is None else float(xp.abs(weights).sum())
        peak = float(
            _kernel_fourier_transform(n, 1, width, beta)[0]
            * _kernel_fourier_transform(m, 1, width, beta)[0]
        )
        scale = float(2.0 ** np.floor(np.log2(2.0**62 / max(total * peak, 1.0))))
        flat = xp.zeros(n * m, dtype=np.int64)
    else:
        grid = np.zeros((n, m), dtype=fp_dtype)
        weights = None if weights is None else asnumpy(weights)

    kernel_xp = xp if fixed_point else np
    for start in range(0, len(positions), _ATOMS_PER_SPREAD):
        block = slice(start, start + _ATOMS_PER_SPREAD)
        rows, row_values = _kernel_weights(
            kernel_xp, positions[block, 0], n, width, beta
        )
        columns, column_values = _kernel_weights(
            kernel_xp, positions[block, 1], m, width, beta
        )

        if fixed_point:
            if weights is not None:
                block_weights = xp.asarray(weights[block], dtype=fp_dtype)
                row_values = row_values * block_weights[:, None]
            index = rows[:, :, None] * m + columns[:, None, :]
            values = row_values[:, :, None] * column_values[:, None, :]
            values = xp.rint(values * scale).astype(np.int64)
            xp.add.at(flat, index.reshape(-1), values.reshape(-1))
        else:
            # in the precision they come in: the Gaussian weights are float64
            block_weights = (
                np.ones(len(rows), dtype=fp_dtype)
                if weights is None
                else np.asarray(weights[block])
            )
            _add_kernels(grid, rows, row_values, columns, column_values, block_weights)

    if fixed_point:
        grid = (flat.astype(fp_dtype) / scale).reshape((n, m))
    else:
        grid = xp.asarray(grid)

    if finer_grid:
        return host_rfft2(grid) if xp is np else half_spectrum(grid)

    kx = _kernel_fourier_transform(n, n, width, beta)
    ky = _kernel_fourier_transform(m, m // 2 + 1, width, beta)
    spectrum = half_spectrum(grid)
    spectrum /= xp.asarray(kx, dtype=fp_dtype)[:, None]
    spectrum /= xp.asarray(ky, dtype=fp_dtype)[None]
    return spectrum


# Atoms per matrix product in `_summed_delta_spectrum`, which bounds the memory of the
# phase factors to this many complex numbers per grid point along an axis.
_ATOMS_PER_PRODUCT = 1024


def _phase_factors(xp, positions: np.ndarray, n: int, count: int) -> np.ndarray:
    """``exp(-2πi j x / n)`` for the positions `x` (in pixels, on the host) at the
    first `count` frequency indices `j` of an axis of `n` points: shape
    ``(count, len(positions))``."""
    fp_dtype = get_dtype(complex=False)
    whole = np.floor(positions)
    fraction = xp.asarray(positions - whole, dtype=fp_dtype)
    whole = xp.asarray((whole % n).astype(np.int64))

    j = xp.arange(count)
    j = xp.where(j < (n + 1) // 2, j, j - n)

    # ``j * whole`` is reduced modulo n in integers, which leaves an angle of order
    # one: ``j * x / n`` itself would lose digits in single precision on large grids.
    turns = xp.asarray((j[:, None] * whole[None]) % n, dtype=fp_dtype)
    turns += xp.asarray(j, dtype=fp_dtype)[:, None] * fraction[None]
    # a Python float, which keeps the angle in the precision of `turns`
    angle = turns * float(-2 * np.pi / n)
    phases = xp.cos(angle) + 1j * xp.sin(angle)

    if n % 2 == 0:
        # -n/2 and n/2 are one frequency, of which a real field holds the mean
        # from the angle: CuPy gets `phases[i] = phases[i].real` wrong
        phases[n // 2] = xp.cos(angle[n // 2])

    return phases


def _summed_delta_spectrum(
    positions: np.ndarray,
    gpts: tuple[int, int],
    weights: Optional[np.ndarray],
    xp,
) -> np.ndarray:
    """`delta_spectrum` as the sum of the phase factors of the atoms, exact at every
    frequency, at a cost that grows with the number of atoms times the number of
    pixels."""
    n, m = gpts
    spectrum = xp.zeros((n, m // 2 + 1), dtype=get_dtype(complex=True))

    for start in range(0, len(positions), _ATOMS_PER_PRODUCT):
        block = slice(start, start + _ATOMS_PER_PRODUCT)
        rows = _phase_factors(xp, positions[block, 0], n, n)

        if weights is not None:
            rows = rows * weights[block]

        spectrum += rows @ _phase_factors(xp, positions[block, 1], m, m // 2 + 1).T

    return spectrum


def delta_spectrum(
    positions: np.ndarray,
    gpts: tuple[int, int],
    weights: Optional[np.ndarray] = None,
    xp=np,
) -> np.ndarray:
    """
    Fourier transform of a superposition of periodic delta functions at exact
    positions, as the half spectrum of a real field (the layout of
    ``numpy.fft.rfft2``).

    Each delta function contributes ``exp(-2πi k·r)``, so that the result does not
    depend on where `r` lies within a pixel. This holds up to the antialiasing
    cutoff (`antialias.cutoff`), to about the rounding of the precision: the atoms
    are spread over a few pixels with a smooth kernel, whose transform is divided
    out. Beyond the cutoff the values are approximate, and the projection integrals
    window them to zero at the Nyquist frequency, where a sharp cut would ring in
    real space around a point between pixels. With a cutoff above 2/3, where the
    kernel is not accurate enough, the phase factors are summed directly instead.

    Parameters
    ----------
    positions : numpy.ndarray
        Array of 2D positions as an nx2 array, in units of pixels, on the host.
    gpts : two int
        Number of grid points of the real-space field.
    weights : array, optional
        If given each delta function is weighted by the given factor. An array of
        the module `xp` matching the length of `positions`.
    xp : module, optional
        The array module to compute in (NumPy by default).

    Returns
    -------
    spectrum : array
        Complex array of shape ``(gpts[0], gpts[1] // 2 + 1)``.
    """
    positions = np.asarray(positions, dtype=np.float64)
    # the default, 0.6666666, is just below 2/3
    spread = float(config.get("antialias.cutoff")) <= _KERNEL_ACCURATE_UP_TO

    # A sum rounds differently in a different order. Sorted, the same atoms give the
    # same result bit for bit however they are listed, as in identical slices. The
    # kernels on a CUDA GPU are summed in fixed point, which no order changes.
    if not spread or cp is None or xp is not cp:
        order = np.lexsort((positions[:, 1], positions[:, 0]))
        positions = positions[order]
        if weights is not None:
            weights = weights[xp.asarray(order)]

    if spread:
        return _spread_delta_spectrum(positions, gpts, weights, xp)

    return _summed_delta_spectrum(positions, gpts, weights, xp)


def _band_limit(gpts: tuple[int, int], cutoff: float, xp) -> np.ndarray:
    """Window on the half spectrum of a projected potential: one up to `cutoff`,
    falling as a raised cosine to zero at the Nyquist frequency (both as fractions
    of the Nyquist frequency of each axis)."""
    n, m = gpts
    kx = xp.asarray(2 * np.fft.fftfreq(n), dtype=get_dtype(complex=False))
    ky = xp.asarray(2 * np.arange(m // 2 + 1) / m, dtype=get_dtype(complex=False))
    k = xp.sqrt(kx[:, None] ** 2 + ky[None] ** 2)
    if cutoff >= 1.0:
        return xp.ones(k.shape, dtype=k.dtype)
    phase = (k - cutoff) / (1.0 - cutoff)
    phase = xp.where(phase > 0.0, phase, 0.0)
    phase = xp.where(phase < 1.0, phase, 1.0)
    return 0.5 * (1.0 + xp.cos(np.pi * phase))


def _cached_band_limit(cache, gpts, spectrum) -> np.ndarray:
    """`_band_limit` on the device of `spectrum`, built once per grid. It leaves
    every frequency inside the antialiasing aperture as it is."""
    cutoff = float(config.get("antialias.cutoff"))
    device_key = _device_cache_key(spectrum, like=spectrum)
    key = (tuple(gpts), cutoff, device_key, _precision_key())
    window = cache.get(key)
    if window is None:
        window = cache.put(
            key, _band_limit(gpts, cutoff, get_array_module(spectrum))
        )
    return window


@lru_cache(maxsize=2)
def _finer_grid_window(gpts, sampling, kernel: tuple[int, float]):
    """The squared frequencies of the finer grid `gpts` up to its Nyquist frequencies,
    and what each scattering factor is multiplied by there: the taper of the grid, over
    the area of a pixel and the transform of the spreading `kernel` (its width and
    shape). Both are even along the two axes, so this is one quadrant of the grid."""
    n, m = gpts
    i, j = np.arange(n // 2 + 1), np.arange(m // 2 + 1)
    k2 = (i[:, None] / (n * sampling[0])) ** 2 + (j[None] / (m * sampling[1])) ** 2
    fraction = np.hypot(2 * i[:, None] / n, 2 * j[None] / m)
    window = taper(fraction, TAPER_START) / np.prod(sampling)
    width, shape = kernel
    window /= _kernel_fourier_transform(n, n // 2 + 1, width, shape * width)[:, None]
    window /= _kernel_fourier_transform(m, m // 2 + 1, width, shape * width)[None]
    return k2, window


class ScatteringFactorProjectionIntegrals(_CacheStateMixin, FieldIntegrator):
    """
    A FieldIntegrator calculating infinite projections of radial potential
    parametrizations.

    The scattering factor of each element multiplies the Fourier transform of its
    atoms, as in the hybrid real and reciprocal space method by Wouter Van den Broek
    et al. The atoms are placed differently: at their exact positions, by
    `delta_spectrum`, instead of shared between the nearest pixels.

    Parameters
    ----------
    parametrization : str or Parametrization, optional
        The radial potential parametrization to integrate. Default is the Lobato
        parametrization.

    References
    ----------
    W. Van den Broek et al. Ultramicroscopy, 158:89-97, 2015.
    doi:10.1016/j.ultramic.2015.07.005.
    """

    _cache_attributes = ("_scattering_factors", "_band_limits", "_finer_factors")

    def __init__(self, parametrization: str | Parametrization = "lobato"):
        self._parametrization = validate_parametrization(parametrization)
        # See _DeviceArrayCache for why this is not a functools.lru_cache.
        self._scattering_factors = _DeviceArrayCache()
        self._finer_factors = _DeviceArrayCache()
        self._band_limits = _DeviceArrayCache()
        super().__init__(periodic=True, finite=False)

    @property
    def parametrization(self) -> Parametrization:
        return self._parametrization

    def cutoff(self, symbol: str) -> float:
        return np.inf

    def _calculate_scattering_factor(
        self,
        symbol: str,
        gpts: tuple[int, int],
        sampling: tuple[float, float],
        device: str = "cpu",
    ):
        xp = get_array_module(device)
        kx, ky = spatial_frequencies(gpts, sampling, xp=np)

        k2 = kx[:, None] ** 2 + ky[None] ** 2
        f = self.parametrization.projected_scattering_factor(symbol)(k2)
        f = xp.asarray(f, dtype=get_dtype(complex=False))

        if symbol in self.parametrization.sigmas.keys():
            sigma = self.parametrization.sigmas[symbol]
            k2 = xp.asarray(k2, dtype=get_dtype(complex=False))
            f = f * _displacement_window(k2, sigma, xp)

        return f

    def get_scattering_factor(self, symbol, gpts, sampling, device, like=None):
        # The cached array depends on the grid and on the device it was
        # allocated on, not on the element alone: keying on ``symbol`` served
        # the first grid's array to every later grid (a broadcast error one
        # frame away, in integrate_on_grid) and the first device's array to
        # every later device (a numpy array handed to a cupy kernel).
        #
        # ``device`` itself is deliberately not part of the key: it may be an
        # array or a module (get_array_module accepts both), which is not
        # always hashable, and "gpu" and the cupy module would otherwise take
        # two entries for one physical device. ``device_key`` is canonical.
        device_key = _device_cache_key(device, like)
        key = (
            symbol,
            tuple(gpts),
            tuple(sampling),
            device_key,
            _precision_key(),
        )

        scattering_factor = self._scattering_factors.get(key)
        if scattering_factor is None:
            scattering_factor = self._scattering_factors.put(
                key,
                self._calculate_scattering_factor_on_device(
                    symbol, gpts, sampling, device_key
                ),
            )

        return scattering_factor

    def _calculate_scattering_factor_on_device(
        self, symbol, gpts, sampling, device_key
    ):
        """Build the scattering factor *on the device named by the key*.

        Anchoring only the key on ``like`` would have been half a fix: the key
        would say one device while the allocation followed the ambient CUDA
        context, so under multi-GPU use the array could be cached under a
        device it does not live on. Allocate inside that device's context, as
        ``_local_potential_on_device`` (core_loss.py) does with
        ``with like.device:``.
        """
        if device_key == "cpu":
            return self._calculate_scattering_factor(symbol, gpts, sampling, "cpu")

        if device_key == "mps":
            # Metal has one device and no context to enter, so the allocation
            # needs no steering -- the concern this method exists for does not
            # arise there.
            return self._calculate_scattering_factor(symbol, gpts, sampling, "mps")

        import cupy as cp  # noqa: PLC0415 -- optional dependency

        with cp.cuda.Device(device_key[1]):
            return self._calculate_scattering_factor(symbol, gpts, sampling, "gpu")

    @property
    def scattering_factors(self) -> Mapping[tuple, np.ndarray]:
        """Cached projected scattering factors, keyed by element, grid and
        device."""
        return self._scattering_factors

    def _integrate_spectrum(
        self, atoms: Atoms, gpts, sampling, device, xp
    ) -> np.ndarray:
        """Half spectrum of the projected potential of all the atoms: the delta
        functions of each element times its projected scattering factor."""
        pixel_area = float(sampling[0] * sampling[1])
        spectrum = None
        for number in np.unique(atoms.numbers):
            positions = atoms.positions[atoms.numbers == number]
            deltas = delta_spectrum(positions[:, :2] / sampling, gpts, xp=xp)

            # Anchor the cache's device key on an array the scattering factor
            # will actually be combined with, rather than on the ambient CUDA
            # context, which can name a different device under multi-GPU use.
            scattering_factor = self.get_scattering_factor(
                chemical_symbols[number], gpts, sampling, device, like=deltas
            )
            deltas *= scattering_factor[:, : deltas.shape[1]] / pixel_area

            if spectrum is None:
                spectrum = deltas
            else:
                spectrum += deltas

        spectrum *= _cached_band_limit(self._band_limits, gpts, spectrum)

        return spectrum

    def _finer_factor(self, symbol: str, gpts, sampling, xp, like) -> np.ndarray:
        """The scattering factor over the area of a pixel on the half spectrum of the
        finer grid `gpts`, tapered to zero at its Nyquist frequency, and divided by the
        transform of the kernel that spreads the atoms."""
        key = (
            symbol,
            tuple(gpts),
            tuple(sampling),
            _device_cache_key(like, like),
            _precision_key(),
        )
        factor = self._finer_factors.get(key)
        if factor is None:
            fp_dtype = get_dtype(complex=False)
            kernel = _FINER_GRID_KERNELS[np.dtype(fp_dtype).name]
            k2, window = _finer_grid_window(tuple(gpts), tuple(sampling), kernel)
            quadrant = self.parametrization.projected_scattering_factor(symbol)(k2)
            quadrant = quadrant * window
            sigma = self.parametrization.sigmas.get(symbol, 0.0)
            if sigma:
                quadrant *= _displacement_window(k2, sigma)
            quadrant = xp.asarray(quadrant, dtype=fp_dtype)
            rows = np.arange(gpts[0])
            factor = quadrant[xp.asarray(np.minimum(rows, gpts[0] - rows))]
            self._finer_factors.put(key, factor)
        return factor

    def _integrate_on_finer_grid(
        self, atoms: Atoms, a: float, b: float, gpts, sampling, finer, device: str
    ):
        if len(atoms) == 0:
            return None, None
        xp = get_array_module(device)
        finer_sampling = tuple(d * n / m for d, n, m in zip(sampling, gpts, finer))
        spectrum = None
        for number in np.unique(atoms.numbers):
            positions = atoms.positions[atoms.numbers == number, :2] / finer_sampling
            deltas = _spread_delta_spectrum(positions, finer, None, xp, True)
            deltas *= self._finer_factor(
                chemical_symbols[number], finer, finer_sampling, xp, like=deltas
            )
            if spectrum is None:
                spectrum = deltas
            else:
                spectrum += deltas
        return spectrum, None

    def _integrate_on_grid_emulated(self, atoms: Atoms, gpts, sampling) -> np.ndarray:
        """The same projection as :meth:`integrate_on_grid` on the host, with the
        inverse transform run in emulated double precision on the Metal GPU. The
        spectrum is summed on the host, where float64 is native."""
        from abtem.core import _double_float as double_float

        spectrum = self._integrate_spectrum(atoms, gpts, sampling, "cpu", np)
        field = double_float.fft2(
            double_float.from_numpy(full_spectrum(spectrum, gpts[1])), inverse=True
        )
        return double_float.to_numpy(field).real.copy()

    def integrate_on_grid(
        self,
        atoms: Atoms,
        a: float,
        b: float,
        gpts: tuple[int, int],
        sampling: tuple[float, float],
        device: str = "cpu",
    ):
        xp = get_array_module(device)
        if len(atoms) == 0:
            return xp.zeros(gpts, dtype=get_dtype(complex=False))

        if _emulates_float64_on_metal(xp, gpts, device):
            return self._integrate_on_grid_emulated(atoms, gpts, sampling)

        spectrum = self._integrate_spectrum(atoms, gpts, sampling, device, xp)

        return real_from_half_spectrum(spectrum, gpts)


# Deliberately not numba parallel=True: the workqueue threading layer (the
# fallback when neither TBB nor OpenMP is available) hard-aborts the process
# when parallel kernels are launched concurrently from multiple Python
# threads, which is exactly what happens when dask tasks build potential
# slices in a threaded scheduler. Since the kernel is nogil, thread-level
# parallelism is instead applied by the caller (see
# _threaded_interpolate_radial_functions), which is safe under any layer.
@jit(nopython=True, nogil=True)
def interpolate_radial_functions(
    array: np.ndarray,
    positions: np.ndarray,
    disk_indices: np.ndarray,
    disk_counts: np.ndarray,
    sampling: tuple[float, float],
    radial_gpts: np.ndarray,
    radial_functions: np.ndarray,
    radial_derivative: np.ndarray,
):
    n = radial_gpts.shape[0]
    dt = np.log(radial_gpts[-1] / radial_gpts[0]) / (n - 1)

    for i in range(positions.shape[0]):
        px = int(round(positions[i, 0] / sampling[0]))
        py = int(round(positions[i, 1] / sampling[1]))

        # The disk indices are sorted by radial distance, so the loop may stop
        # after the first disk_counts[i] pixels (those within the lateral
        # cutoff of atom i for the current slice).
        for j in range(disk_counts[i]):
            k = px + disk_indices[j, 0]
            m = py + disk_indices[j, 1]

            if (k < array.shape[0]) & (m < array.shape[1]) & (k >= 0) & (m >= 0):
                r_interp = np.sqrt(
                    (k * sampling[0] - positions[i, 0]) ** 2
                    + (m * sampling[1] - positions[i, 1]) ** 2
                )

                idx = int(np.floor(np.log(r_interp / radial_gpts[0] + 1e-12) / dt))

                if idx < 0:
                    array[k, m] += radial_functions[i, 0]
                elif idx < n - 1:
                    slope = radial_derivative[i, idx]
                    array[k, m] += (
                        radial_functions[i, idx] + (r_interp - radial_gpts[idx]) * slope
                    )


_interpolation_pool: Optional[ThreadPoolExecutor] = None

# Upper bound on the temporary per-thread accumulation buffers used by
# _threaded_interpolate_radial_functions. For very large grids the thread
# count is reduced so the buffers stay below this size, degrading gracefully
# to the serial kernel.
_INTERPOLATION_BUFFER_BUDGET = 256 * 1024**2
# A single thread interpolates fewer pixels than this for each pixel of the grid.
_MIN_PIXELS_PER_BUFFER_PIXEL = 2


def _interpolation_threads() -> int:
    """The thread count of the interpolation pool.

    The cap abTEM derives from ``OMP_NUM_THREADS`` (see
    abtem.core._numba_threads) when there is one, so a job limited to a few
    cores, e.g. by an HPC scheduler or one pytest-xdist worker among many, is
    not oversubscribed by this pool, and the potential does not depend on
    the order in which Numba and abTEM were imported. Otherwise
    ``numba.config.NUMBA_NUM_THREADS``, rather than ``os.cpu_count()``.
    """
    cap = _numba_threads.thread_cap
    if cap is not None:
        return cap
    return max(int(numba.config.NUMBA_NUM_THREADS), 1)


def _get_interpolation_pool() -> ThreadPoolExecutor:
    global _interpolation_pool
    if _interpolation_pool is None:
        _interpolation_pool = ThreadPoolExecutor(max_workers=_interpolation_threads())
    return _interpolation_pool


def _threaded_interpolate_radial_functions(
    array: np.ndarray,
    positions: np.ndarray,
    disk_indices: np.ndarray,
    disk_counts: np.ndarray,
    sampling: tuple[float, float],
    radial_gpts: np.ndarray,
    radial_functions: np.ndarray,
    radial_derivative: np.ndarray,
):
    """Run the (nogil) interpolation kernel across a thread pool.

    The atoms are dealt round-robin to per-thread accumulation buffers so no
    two threads ever write to the same array; the buffers are summed into
    ``array`` afterwards. Since the kernel releases the GIL, plain Python
    threads give full parallelism without involving numba's threading layer
    (whose workqueue backend aborts on concurrent launches, e.g. from dask).
    """
    num_chunks = min(
        _interpolation_threads(),
        len(positions),
        max(int(_INTERPOLATION_BUFFER_BUDGET // max(array.nbytes, 1)), 1),
    )
    if int(np.sum(disk_counts)) < _MIN_PIXELS_PER_BUFFER_PIXEL * array.size:
        # filling and adding the buffers would take longer than the interpolation
        num_chunks = 1

    if num_chunks <= 1:
        interpolate_radial_functions(
            array,
            positions,
            disk_indices,
            disk_counts,
            sampling,
            radial_gpts,
            radial_functions,
            radial_derivative,
        )
        return

    buffers = np.zeros((num_chunks,) + array.shape, dtype=array.dtype)

    def run_chunk(chunk: int):
        # Round-robin selection balances the load when disk sizes vary along
        # the atom order (e.g. sorted by z relative to the slice).
        selection = slice(chunk, None, num_chunks)
        interpolate_radial_functions(
            buffers[chunk],
            np.ascontiguousarray(positions[selection]),
            disk_indices,
            np.ascontiguousarray(disk_counts[selection]),
            sampling,
            radial_gpts,
            np.ascontiguousarray(radial_functions[selection]),
            np.ascontiguousarray(radial_derivative[selection]),
        )

    pool = _get_interpolation_pool()
    futures = [pool.submit(run_chunk, chunk) for chunk in range(num_chunks)]
    for future in futures:
        future.result()

    array += buffers.sum(axis=0)


class ProjectionIntegralTable:
    """
    A ProjectionIntegrator calculating finite projections of radial potential
    parametrizations. An integral table for each used to evaluate the projection
    integrals for each atom in a slice given p integral limits. The projected potential
    evaluated along the

    Parameters
    ----------
    radial_gpts : array
        The points along a radial in the `xy`-plane where the projection integrals of
        the integral table are evaluated.
    limits : array
        The points along the projection direction where the projection integrals are
        evaluated.
    """

    def __init__(self, radial_gpts: np.ndarray, limits: np.ndarray, values: np.ndarray):
        assert values.shape[0] == len(limits)
        assert values.shape[1] == len(radial_gpts)

        self._radial_gpts = radial_gpts
        self._limits = limits
        self._values = values

    @property
    def radial_gpts(self) -> np.ndarray:
        return self._radial_gpts

    @property
    def limits(self) -> np.ndarray:
        return self._limits

    @property
    def values(self) -> np.ndarray:
        return self._values

    def _interpolate(self, x: np.ndarray) -> np.ndarray:
        # Piecewise-linear interpolation along the limits axis with linear
        # extrapolation from the end segments; equivalent to
        # scipy.interpolate.interp1d(limits, values, axis=0, kind="linear",
        # fill_value="extrapolate"), but without rebuilding an interpolator
        # for every slice.
        idx = np.searchsorted(self._limits, x, side="right") - 1
        idx = np.clip(idx, 0, len(self._limits) - 2)
        x0 = self._limits[idx]
        x1 = self._limits[idx + 1]
        weights = (x - x0) / (x1 - x0)
        return self._values[idx] + weights[..., None] * (
            self._values[idx + 1] - self._values[idx]
        )

    def integrate(self, a: float | np.ndarray, b: float | np.ndarray) -> np.ndarray:
        a = np.atleast_1d(np.asarray(a, dtype=self._limits.dtype))
        b = np.atleast_1d(np.asarray(b, dtype=self._limits.dtype))
        return self._interpolate(b) - self._interpolate(a)

    def _brackets(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The limit below each of `x` and the weight of the one above it."""
        idx = np.searchsorted(self._limits, x, side="right") - 1
        idx = np.clip(idx, 0, len(self._limits) - 2)
        x0 = self._limits[idx]
        return idx, (x - x0) / (self._limits[idx + 1] - x0)

    def _integrate_compiled(
        self, a: np.ndarray, b: np.ndarray, dtype: np.dtype
    ) -> np.ndarray:
        """`integrate` on the host in `dtype`, in one pass over the table."""
        out = np.empty((len(a), self._values.shape[1]), dtype=dtype)
        _integrate_rows(out, self._values, *self._brackets(a), *self._brackets(b))
        return out

    def _integrate_on_device(
        self, a: np.ndarray, b: np.ndarray, values, dtype: np.dtype
    ):
        """`integrate` on the device of `values`, a copy of the table there."""
        xp = get_array_module(values)

        def interpolate(x):
            idx, weights = self._brackets(x)
            idx = xp.asarray(idx)
            lower = values[idx]
            upper = values[idx + 1]
            upper -= lower
            upper *= xp.asarray(weights)[:, None]
            upper += lower
            return upper

        # in blocks, which bounds the device memory the double precision takes
        out = xp.empty((len(a), values.shape[1]), dtype=dtype)
        for start in range(0, len(a), _ROWS_PER_INTERPOLATION):
            block = slice(start, start + _ROWS_PER_INTERPOLATION)
            integrals = interpolate(b[block])
            integrals -= interpolate(a[block])
            out[block] = integrals
        return out


@jit(nopython=True, nogil=True)
def _integrate_rows(out, values, lower, lower_weights, upper, upper_weights):
    for p in range(out.shape[0]):
        i, v = lower[p], lower_weights[p]
        j, w = upper[p], upper_weights[p]
        for r in range(out.shape[1]):
            out[p, r] = (values[j, r] + w * (values[j + 1, r] - values[j, r])) - (
                values[i, r] + v * (values[i + 1, r] - values[i, r])
            )


def optimize_cutoff(func: Callable, tolerance: float, a: float, b: float) -> float:
    """
    Calculate the point where a function becomes lower than a given tolerance within a
    given bracketing interval.

    Parameters
    ----------
    func : callable
        The function to calculate the cutoff for.
    tolerance : float
        The tolerance to calculate the cutoff for.
    a : float
        One end of the bracketing interval.
    b : float
        The other end of the bracketing interval.

    Returns
    -------
    cutoff : float
    """
    f = brentq(f=lambda r: np.abs(func(r)) - tolerance, a=a, b=b)
    return f


# Å: the distance from the atom within which the limits of the integral table are
# refined, and the length that sets how close they come at the atom
_REFINED = 1.0
_LIMIT_SCALE = 0.02
# relative step between the radii of the integral table
_RADIAL_STEP = 0.02
_ROWS_PER_INTERPOLATION = 4096


def _integrals_along_z(
    potential: Callable, rho: np.ndarray, limits: np.ndarray, order: int
) -> np.ndarray:
    """
    Integrals of the potential along z from the first of the `limits` to each of
    them, at the distances `rho` from the axis through the atom: shape
    ``(len(rho), len(limits))``. The limits are symmetric about zero.
    """
    half = limits[: len(limits) // 2 + 1]
    # with z = rho sinh(t) the integrand stays smooth however close to the atom
    t = np.arcsinh(half[None] / rho[:, None])
    nodes, weights = np.polynomial.legendre.leggauss(order)
    middle = (t[:, 1:] + t[:, :-1])[..., None] / 2
    width = (t[:, 1:] - t[:, :-1])[..., None] / 2
    radius = rho[:, None, None] * np.cosh(middle + width * nodes)
    pieces = (potential(radius) * radius) @ weights * width[..., 0]
    below = np.concatenate(
        (np.zeros((len(rho), 1)), np.cumsum(pieces, axis=1)), axis=1
    )
    # the potential is even in z
    return np.concatenate((below, 2 * below[:, -1:] - below[:, -2::-1]), axis=1)


def _band_limit_radial(
    values: np.ndarray,
    rho: np.ndarray,
    rho_weights: np.ndarray,
    radial_gpts: np.ndarray,
    k_max: float,
    sigma: float = 0.0,
) -> np.ndarray:
    """
    Remove the frequencies above `k_max` from radial functions in the plane, tapering
    from the antialiasing cutoff as `_band_limit` does, by a Hankel transform from the
    quadrature radii `rho` and one back to `radial_gpts`. The functions are smoothed in
    the plane by a Gaussian of standard deviation `sigma` on the way.

    `values` holds one function per column, at `rho`; the result at `radial_gpts`.
    """
    k_taper = min(float(config.get("antialias.cutoff")), 1.0) * k_max
    cutoff = radial_gpts[-1]
    # the integrands oscillate about 2 k_max cutoff times
    count = max(200, int(7 * k_max * cutoff))

    k, k_weights, window = [], [], []
    for lower, upper in ((0.0, k_taper), (k_taper, k_max)):
        if upper <= lower:
            continue
        x, w = np.polynomial.legendre.leggauss(
            max(32, int(count * (upper - lower) / k_max))
        )
        nodes = (lower + upper) / 2 + (upper - lower) / 2 * x
        k.append(nodes)
        k_weights.append((upper - lower) / 2 * w)
        if lower < k_taper:
            window.append(np.ones_like(nodes))
        else:
            phase = (nodes - k_taper) / (k_max - k_taper)
            window.append(0.5 * (1.0 + np.cos(np.pi * phase)))

    k, k_weights, window = map(np.concatenate, (k, k_weights, window))
    window = window * _displacement_window(k**2, sigma)
    forward = 2 * np.pi * j0(2 * np.pi * np.outer(k, rho)) * (rho * rho_weights)
    backward = 2 * np.pi * j0(2 * np.pi * np.outer(radial_gpts, k))
    backward *= k * k_weights * window
    return backward @ (forward @ values)


def cutoff_taper(radial_gpts, cutoff, taper):
    taper_start = taper * cutoff
    taper_mask = radial_gpts > taper_start
    taper_values = np.ones_like(radial_gpts)
    taper_values[taper_mask] = (
        np.cos(np.pi * (radial_gpts[taper_mask] - taper_start) / (cutoff - taper_start))
        + 1.0
    ) / 2
    return taper_values


class QuadratureProjectionIntegrals(_CacheStateMixin, FieldIntegrator):
    """
    Projection integration plan for calculating finite projection integrals based on
    Gaussian quadrature rule.

    The integrals are tabulated radially for each element, holding no frequency in
    the plane above the Nyquist frequency of the grid (tapered from the antialiasing
    cutoff), and interpolated at the pixels around each atom. The result therefore
    does not depend on where an atom sits inside a pixel.

    Parameters
    ----------
    parametrization : str or Parametrization, optional
        The potential parametrization describing the radial dependence of the potential.
        Its `sigmas` smooth the potential in the plane of the slices, not along z.
        Default is 'lobato'.
    cutoff_tolerance : float, optional
        The error tolerance used for deciding the radial cutoff distance of the
        potential [V]. Default is 1e-3.
    taper : float, optional
        The fraction from the cutoff of the radial distance from the core where the
        atomic potential starts tapering
        to zero. Default is 0.85.
    integration_step : float, optional
        The step between the integration limits along z of the integral table [Å].
        Within 1 Å of the atom the limits are closer, in proportion to the distance.
        Default is 0.02.
    quad_order : int, optional
        Order of the Gauss-Legendre quadrature between two limits. Default is 8.
    inner_cutoff_factor : float, optional
        The smallest radius of the integral table is the finest sampling divided by
        25 times this factor. Default is 2.
    """

    _cache_attributes = ("_tables", "_sorted_disks", "_device_arrays", "_corrections")

    def __init__(
        self,
        parametrization: str | Parametrization = "lobato",
        cutoff_tolerance: float = 1e-4,
        inner_cutoff_factor: float = 2.0,
        taper: float = 0.85,
        integration_step: float = 0.02,
        quad_order: int = 8,
    ):
        self._parametrization = validate_parametrization(parametrization)
        self._taper = taper
        self._quad_order = quad_order
        self._cutoff_tolerance = cutoff_tolerance
        self._inner_cutoff_factor = inner_cutoff_factor
        self._integration_step = integration_step
        # Keyed on the element ALONE until 2026-09: _calculate_integral_table
        # sets inner_limit from min(sampling), which sets the radial grid, so
        # reusing one integrator across a sampling sweep served the first
        # sampling's table and built a potential ~54 % wrong.
        self._tables = _DeviceArrayCache()
        # the integrators of `_integrate_on_finer_grid`, by the grids
        self._corrections = _DeviceArrayCache(maxsize=4)
        # Host-side sorted disk, keyed by (symbol, sampling) -- correct, but
        # previously unbounded, so a sampling sweep accumulated it without
        # limit while its device-resident twin below was capped.
        self._sorted_disks = _DeviceArrayCache()
        # Device-resident copy of the sorted disk, keyed by
        # (symbol, sampling, device). The disk is invariant per (symbol,
        # sampling) across all slices, but integrate_on_grid is called once
        # per slice per species; without this cache each call re-uploads
        # it to the GPU from scratch, which measurably dominated GPU
        # build time (see PR #309 discussion) despite the array never
        # changing between calls. Only disks small enough to fit within
        # the chunked-transfer bound are cached; larger disks are streamed
        # in memory-bounded chunks instead (see integrate_on_grid).
        self._device_arrays = _DeviceArrayCache()

        super().__init__(periodic=False, finite=True)

    @property
    def parametrization(self):
        """The potential parametrization describing the radial dependence of the
        potential."""
        return self._parametrization

    @property
    def quad_order(self):
        """Order of quadrature integration."""
        return self._quad_order

    @property
    def tables(self):
        return self._tables

    @property
    def cutoff_tolerance(self) -> float:
        """The error tolerance used for deciding the radial cutoff distance of the
        potential [V]."""
        return self._cutoff_tolerance

    @property
    def integration_step(self) -> float:
        """The step size between integration limits used for calculating the integral
        table."""
        return self._integration_step

    def cutoff(self, symbol: str) -> float:
        return optimize_cutoff(
            self.parametrization.potential(symbol), self.cutoff_tolerance, a=1e-3, b=1e3
        )

    @staticmethod
    def _radial_gpts(inner_cutoff: float, cutoff: float) -> np.ndarray:
        # geometric, as the interpolation kernels expect, in steps of 2 %
        num_points = int(np.ceil(np.log(cutoff / inner_cutoff) / _RADIAL_STEP)) + 1
        return np.geomspace(inner_cutoff, cutoff, num_points)

    @staticmethod
    def _taper_values(radial_gpts: np.ndarray, cutoff: float, taper: float):
        taper_start = taper * cutoff
        taper_mask = radial_gpts > taper_start
        taper_values = np.ones_like(radial_gpts)
        taper_values[taper_mask] = (
            np.cos(
                np.pi * (radial_gpts[taper_mask] - taper_start) / (cutoff - taper_start)
            )
            + 1.0
        ) / 2
        return taper_values

    def _integral_limits(self, cutoff: float) -> np.ndarray:
        # `integration_step` apart far from the atom. Within _REFINED of it, where
        # the integral turns sharply, closer in proportion to the distance, down to
        # a floor set by _LIMIT_SCALE.
        step = self._integration_step
        refined = min(_REFINED, cutoff)
        extent = np.arcsinh(refined / _LIMIT_SCALE)
        count = int(np.ceil(extent * refined / step))
        near = _LIMIT_SCALE * np.sinh(np.linspace(-extent, 0.0, count + 1))
        near[0] = -refined
        far = np.linspace(-cutoff, -refined, int(np.ceil((cutoff - refined) / step)) + 1)
        half = np.concatenate((far[:-1], near))
        return np.concatenate((half, -half[-2::-1]))

    def _calculate_integral_table(
        self, symbol: str, sampling: tuple[float, float]
    ) -> ProjectionIntegralTable:
        """
        The integrals of the potential along z, band-limited to the grid in the plane.

        The interpolation samples the table at the pixels around each atom. Samples of
        the potential itself would alias its sharp core, by an amount that depends on
        where the atom sits inside a pixel. Samples of the potential holding no
        frequency above the Nyquist frequency of the grid hold its Fourier
        coefficients exactly, wherever the atom sits.
        """
        potential = self.parametrization.potential(symbol)
        cutoff = self.cutoff(symbol)
        # the coarser axis: a radial function has one band limit
        k_max = 0.5 / max(sampling)

        # radii for the Hankel transform, dense at the atom
        x, w = np.polynomial.legendre.leggauss(max(400, int(8 * k_max * cutoff)))
        x, w = (x + 1) / 2, w / 2
        rho, rho_weights = cutoff * x**2, 2 * cutoff * x * w

        limits = self._integral_limits(cutoff)
        values = _integrals_along_z(potential, rho, limits, self._quad_order)
        values *= self._taper_values(rho, cutoff, self._taper)[:, None]

        radial_gpts = self._radial_gpts(
            min(sampling) / (25 * self._inner_cutoff_factor), cutoff
        )
        table = _band_limit_radial(
            values,
            rho,
            rho_weights,
            radial_gpts,
            k_max,
            # exact however narrow it is against a pixel, unlike a filter on the grid
            sigma=self.parametrization.sigmas.get(symbol, 0.0),
        )

        return ProjectionIntegralTable(radial_gpts, limits, table.T)

    def get_integral_table(self, symbol, sampling):
        """
        Build table of projection integrals of the radial atomic potential.

        Parameters
        ----------
        symbol : str
            Chemical symbol to build the integral table.
        inner_limit : float, optional
            Smallest radius from the core at which to calculate the projection integral
            [Å].

        Returns
        -------
        projection_integral_table :
            ProjectionIntegralTable
        """
        # the band limit of the table starts at the antialiasing cutoff
        key = (
            symbol,
            tuple(sampling),
            _precision_key(),
            float(config.get("antialias.cutoff")),
        )
        table = self._tables.get(key)
        if table is None:
            table = self._tables.put(
                key, self._calculate_integral_table(symbol, sampling)
            )

        return table

    def _integrate_on_finer_grid(
        self, atoms: Atoms, a: float, b: float, gpts, sampling, finer, device: str
    ):
        """The integrals on the grid `gpts`, interpolated to the finer one by Fourier
        transforms, and the frequencies beyond it from a small disk around each atom."""
        xp = get_array_module(device)
        if float(config.get("antialias.cutoff")) >= 1.0:
            # nothing is tapered, so the grid is not free of its Nyquist frequency
            return super()._integrate_on_finer_grid(
                atoms, a, b, gpts, sampling, finer, device
            )
        if len(atoms) == 0:
            return None, None

        coarse = self.integrate_on_grid(atoms, a, b, gpts, sampling, device)
        spectrum = host_rfft2(coarse) if xp is np else half_spectrum(coarse)
        spectrum = pad_half_spectrum(spectrum, gpts, finer, xp)

        key = (tuple(gpts), tuple(sampling), tuple(finer))
        correction = self._corrections.get(key)
        if correction is None:
            correction = self._corrections.put(
                key, _FinerGridCorrection(self, sampling)
            )
        z = atoms.positions[:, 2]
        reach = _CORRECTION_RADIUS * max(sampling)
        near = atoms[(z > a - reach) & (z < b + reach)]
        if len(near) == 0:
            return spectrum, None
        finer_sampling = tuple(d * n / m for d, n, m in zip(sampling, gpts, finer))
        return spectrum, correction.integrate_on_grid(
            near, a, b, finer, finer_sampling, device
        )

    def integrate_on_grid(
        self,
        atoms: Atoms,
        a: float,
        b: float,
        gpts: tuple[int, int],
        sampling: tuple[float, float],
        device: str = "cpu",
    ) -> np.ndarray:
        xp = get_array_module(device)

        array = xp.zeros(gpts, dtype=get_dtype(complex=False))
        for number in np.unique(atoms.numbers):
            table = self.get_integral_table(chemical_symbols[number], sampling)

            positions = atoms.positions[atoms.numbers == number]

            shifted_a = a - positions[:, 2]
            shifted_b = b - positions[:, 2]

            fp_dtype = get_dtype(complex=False)

            cutoff = table.radial_gpts[-1]
            # Precision is the one key component this needed; the symbol was
            # already here. It belongs for the same reason as everywhere else
            # in this file, though it takes two steps to get there: the disk is
            # sized int(ceil(cutoff / min(sampling))), and `cutoff` is
            # precision-dependent (optimize_cutoff evaluates the parametrization
            # at the configured dtype) -- 5.066261105906332 against
            # 5.066261205200659 for Si, ~2e-8 relative.
            #
            # That is enough to move the integer. Solving cutoff32/m <= s <
            # cutoff64/m gives a counterexample for every element tried; at
            # sampling 0.281458955844481 Si wants radius 18 at float32 and 19
            # at float64. Serving the float32 disk to a float64 build is then
            # measurably wrong -- 4.6e-05 absolute on a peak of 312, i.e. 1.5e-7
            # relative -- because the missing ring lands just inside the last
            # radial gridpoint, where interpolate_radial_functions still
            # contributes (idx == n - 2) rather than clamping to zero.
            #
            # An earlier version of this key omitted precision, on the argument
            # that a 400-sampling scan found no case where the integer moves.
            # It found none because a linear scan cannot: the cases have to be
            # solved for, not stumbled on.
            #
            # The symbol component is older than this commit and was never
            # missing -- see test_the_sorted_disk_is_not_served_across_elements,
            # which covers it for the first time rather than fixing it.
            disk_key = (
                chemical_symbols[number],
                tuple(sampling),
                _precision_key(),
            )
            cached_disk = self._sorted_disks.get(disk_key)
            if cached_disk is not None:
                disk, disk_radii = cached_disk
            else:
                disk = disk_meshgrid(int(np.ceil(cutoff / np.min(sampling))))
                # Sort the disk pixels by physical radial distance so that the
                # interpolation can stop at each atom's lateral cutoff.
                disk_radii = np.hypot(
                    disk[:, 0] * sampling[0], disk[:, 1] * sampling[1]
                )
                order = np.argsort(disk_radii)
                disk = np.ascontiguousarray(disk[order])
                disk_radii = disk_radii[order]
                self._sorted_disks.put(disk_key, (disk, disk_radii))

            # A pixel at lateral distance r only receives contributions from
            # the part of the radial potential at 3D distance
            # sqrt(r ** 2 + dz ** 2), with dz the distance from the atom to the
            # slice interval. Beyond r = sqrt(cutoff ** 2 - dz ** 2) the
            # potential is below the cutoff tolerance, so those pixels are
            # skipped. The margin accounts for the atom position rounding to
            # the nearest pixel.
            dz = np.maximum(np.maximum(shifted_a, -shifted_b), 0.0)
            lateral_cutoff = np.sqrt(np.maximum(cutoff**2 - dz**2, 0.0))
            margin = np.hypot(sampling[0], sampling[1]) / 2
            disk_counts = np.searchsorted(
                disk_radii, lateral_cutoff + margin, side="right"
            )
            # Cheap host-side reduction: the largest per-atom truncation index
            # bounds how much of the sorted disk the kernels need at all.
            max_disk_count = int(disk_counts.max()) if len(disk_counts) else 0

            # The integrals of each atom between the slice limits, in the compute
            # dtype (float32 or float64 according to the precision config) so that
            # all subsequent GPU operations stay in the configured precision. They
            # are differences of the table's cumulative integrals, taken in double
            # precision before the cast.
            if xp is cp:
                table_key = ("table",) + disk_key + (
                    float(config.get("antialias.cutoff")),
                    _device_cache_key(device, like=array),
                )
                table_device = self._device_arrays.get(table_key)
                if table_device is None:
                    with array.device:
                        table_device = self._device_arrays.put(
                            table_key, cp.asarray(table.values)
                        )
                radial_potential = table._integrate_on_device(
                    shifted_a, shifted_b, table_device, fp_dtype
                )
            else:
                radial_potential = xp.asarray(
                    table._integrate_compiled(shifted_a, shifted_b, fp_dtype)
                )
            radial_gpts_device = xp.asarray(table.radial_gpts, dtype=fp_dtype)

            positions = xp.asarray(positions, dtype=fp_dtype)

            # Compute derivative entirely in the compute dtype.  Using
            # table.radial_gpts (float64 numpy) as the denominator would upcast
            # the division to float64 and then silently downcast back when
            # assigned into the float32 derivative array.
            radial_potential_derivative = xp.zeros_like(radial_potential)
            radial_potential_derivative[:, :-1] = (
                xp.diff(radial_potential, axis=1) / xp.diff(radial_gpts_device)[None]
            )

            if xp is cp:
                # radial_gpts_device already has the correct dtype (computed
                # above); reuse it directly instead of re-converting.
                # The kernel truncates per atom at disk_counts (with the
                # chunk's global offset), so at most the max_disk_count prefix
                # of the radius-sorted disk is ever scanned.
                disk_counts_device = cp.asarray(disk_counts)
                chunk_size = 2_000_000
                if len(disk) <= chunk_size:
                    # Common case: the disk fits comfortably on device, so keep
                    # a cached copy -- re-uploading it every slice measurably
                    # dominated GPU build time (see PR #309 discussion).
                    # disk_counts_device was just allocated for this work, so
                    # it names the device this copy has to live on. Keying on
                    # the plain "gpu" string instead served an array cached for
                    # one GPU to a kernel running on another, whenever a single
                    # process drives several.
                    cache_key = disk_key + (
                        _device_cache_key(device, like=disk_counts_device),
                    )
                    disk_device = self._device_arrays.get(cache_key)
                    if disk_device is None:
                        with disk_counts_device.device:
                            disk_device = self._device_arrays.put(
                                cache_key, cp.asarray(disk)
                            )
                    interpolate_radial_functions_cuda(
                        array=array,
                        positions=positions,
                        disk_indices=disk_device[:max_disk_count],
                        disk_counts=disk_counts_device,
                        sampling=sampling,
                        radial_gpts=radial_gpts_device,
                        radial_functions=radial_potential,
                        radial_derivative=radial_potential_derivative,
                    )
                else:
                    # For very fine sampling the disk can contain hundreds of
                    # millions of pixels (>5 GB) which would exceed device
                    # memory: stream the needed prefix in bounded chunks so the
                    # full disk never resides on the GPU.  The CUDA kernel
                    # accumulates via atomic adds, so multiple calls produce
                    # the same result.
                    for start in range(0, max_disk_count, chunk_size):
                        disk_chunk = cp.asarray(disk[start : start + chunk_size])
                        interpolate_radial_functions_cuda(
                            array=array,
                            positions=positions,
                            disk_indices=disk_chunk,
                            disk_counts=disk_counts_device,
                            sampling=sampling,
                            radial_gpts=radial_gpts_device,
                            radial_functions=radial_potential,
                            radial_derivative=radial_potential_derivative,
                            chunk_offset=start,
                        )
                        del disk_chunk
            elif device_name_from_array_module(xp) == "mps":
                # The threaded interpolation is a numba routine over host
                # memory and Metal has no kernel of its own, so it runs on the
                # host and the result is added back. Finite projections are
                # thereby available on Metal rather than unsupported; the
                # multislice they feed still runs on the device.
                host_array = np.zeros(array.shape, dtype=fp_dtype)
                _threaded_interpolate_radial_functions(
                    array=host_array,
                    positions=asnumpy(positions),
                    disk_indices=disk,
                    disk_counts=disk_counts,
                    sampling=sampling,
                    radial_gpts=np.asarray(table.radial_gpts, dtype=fp_dtype),
                    radial_functions=asnumpy(radial_potential),
                    radial_derivative=asnumpy(radial_potential_derivative),
                )
                array += xp.asarray(host_array)
            else:
                _threaded_interpolate_radial_functions(
                    array=array,
                    positions=positions,
                    disk_indices=disk,
                    disk_counts=disk_counts,
                    sampling=sampling,
                    radial_gpts=np.asarray(table.radial_gpts, dtype=fp_dtype),
                    radial_functions=radial_potential,
                    radial_derivative=radial_potential_derivative,
                )

        return array


# The radius [pixels of the waves' grid] within which an atom has frequencies beyond the
# grid's: 0.6 Å at 0.05 Å sampling. The transmission function is then within 3e-4 of the
# one from the potential interpolated on the whole finer grid.
_CORRECTION_RADIUS = 12.0
# The potential within this radius [Å] of the nucleus makes the correction: cut off
# smoothly from half of it, what is beyond holds no frequency that the grid does not.
_CORRECTION_CUTOFF = 2.0
# The order of the quadrature along z between two limits of the table, which are close
# together this near to the nucleus.
_CORRECTION_ORDER = 6


@lru_cache(maxsize=4)
def _gauss_legendre(order: int) -> tuple[np.ndarray, np.ndarray]:
    return np.polynomial.legendre.leggauss(order)



class _FinerGridCorrection(QuadratureProjectionIntegrals):
    """What `integrator` leaves out on the grid of sampling `sampling` and a finer grid
    holds: the integrals between the band limits of the two grids.

    The frequencies beyond a grid come from close to the nucleus, in the plane and along
    z, so this is interpolated in a small disk around each atom near the slice.
    """

    def __init__(self, integrator: QuadratureProjectionIntegrals, sampling):
        super().__init__(
            parametrization=integrator.parametrization,
            cutoff_tolerance=integrator.cutoff_tolerance,
            inner_cutoff_factor=integrator._inner_cutoff_factor,
            taper=integrator._taper,
            integration_step=integrator.integration_step,
            quad_order=integrator._quad_order,
        )
        self._coarse_sampling = tuple(sampling)

    def _calculate_integral_table(self, symbol, sampling) -> ProjectionIntegralTable:
        radius = min(
            _CORRECTION_RADIUS * max(self._coarse_sampling), self.cutoff(symbol)
        )
        cutoff = min(max(_CORRECTION_CUTOFF, 2 * radius), self.cutoff(symbol))
        k_max = 0.5 / max(sampling)
        k_coarse = 0.5 / max(self._coarse_sampling)
        k_start = min(float(config.get("antialias.cutoff")), 1.0) * k_coarse

        x, w = _gauss_legendre(max(400, int(8 * k_max * cutoff)))
        x, w = (x + 1) / 2, w / 2
        rho, rho_weights = cutoff * x**2, 2 * cutoff * x * w
        limits = self._integral_limits(self.cutoff(symbol))
        # beyond these the integrals of what is corrected no longer change
        limits = limits[np.abs(limits) <= cutoff]
        values = _integrals_along_z(
            self.parametrization.potential(symbol), rho, limits, _CORRECTION_ORDER
        )
        values *= self._taper_values(rho, cutoff, 0.5)[:, None]

        x, w = _gauss_legendre(max(400, int(7 * k_max * cutoff)))
        k = k_start + (k_max - k_start) * (x + 1) / 2
        k_weights = (k_max - k_start) * w / 2
        window = taper(k / k_max, TAPER_START)
        window -= taper(k / k_coarse, k_start / k_coarse)
        window *= _displacement_window(
            k**2, self.parametrization.sigmas.get(symbol, 0.0)
        )

        inner = min(sampling) / (25 * self._inner_cutoff_factor)
        count = int(np.ceil(np.log(radius / inner) / (_RADIAL_STEP / 2))) + 1
        radial_gpts = np.geomspace(inner, radius, count)
        forward = 2 * np.pi * j0(2 * np.pi * np.outer(k, rho)) * (rho * rho_weights)
        backward = 2 * np.pi * j0(2 * np.pi * np.outer(radial_gpts, k))
        backward *= k * k_weights * window
        table = backward @ (forward @ values)
        table *= self._taper_values(radial_gpts, radius, 0.8)[:, None]
        return ProjectionIntegralTable(radial_gpts, limits, table.T)


class FinerGridIntegrator(FieldIntegrator):
    """`integrator` on the finer grid that the transmission functions of a potential
    with `gpts` grid points are evaluated on: `integrate_on_grid` gives what
    `_integrate_on_finer_grid` does, as one real-space field."""

    def __init__(self, integrator: FieldIntegrator, gpts: tuple[int, int]):
        self._integrator = integrator
        self._gpts = tuple(gpts)
        super().__init__(periodic=integrator.periodic, finite=integrator.finite)

    @property
    def parametrization(self):
        return self._integrator.parametrization  # type: ignore[attr-defined]

    def cutoff(self, symbol: str) -> float:
        return self._integrator.cutoff(symbol)

    def integrate_on_grid(
        self,
        atoms: Atoms,
        a: float,
        b: float,
        gpts: tuple[int, int],
        sampling: tuple[float, float],
        device: str = "cpu",
    ) -> np.ndarray:
        coarse_sampling = tuple(
            d * m / n for d, m, n in zip(sampling, gpts, self._gpts)
        )
        spectrum, field = self._integrator._integrate_on_finer_grid(
            atoms, a, b, self._gpts, coarse_sampling, tuple(gpts), device
        )
        if spectrum is None:
            if field is None:
                xp = get_array_module(device)
                return xp.zeros(gpts, dtype=get_dtype(complex=False))
            return field
        if isinstance(spectrum, np.ndarray):
            array = host_irfft2(spectrum, gpts)
        else:
            array = real_from_half_spectrum(spectrum, gpts)
        return array if field is None else array + field
