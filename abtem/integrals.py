"""Module to describe projection integrals of radial potential parametrizations."""

from __future__ import annotations

from abc import ABCMeta, abstractmethod
from collections import OrderedDict
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Callable, Optional

import numba  # type: ignore
import numpy as np
from ase import Atoms
from ase.data import chemical_symbols
from numba import jit  # type: ignore
from scipy import integrate  # type: ignore
from scipy.optimize import brentq  # type: ignore
from scipy.special import erf  # type: ignore

from abtem.atoms import is_cell_orthogonal
from abtem.core import _numba_threads, backend
from abtem.core.backend import (
    asnumpy,
    copy_to_device,
    cp,
    device_name_from_array_module,
    get_array_module,
    get_ndimage_module,
)
from abtem.core.fft import fft2, ifft2, irfft2, real_fft2_available, rfft2
from abtem.core.grid import (
    disk_meshgrid,
    polar_spatial_frequencies,
    spatial_frequencies,
)
from abtem.core.utils import CopyMixin, EqualityMixin, _hashable_cell, get_dtype
from abtem.parametrizations import PengParametrization, validate_parametrization

if cp is not None:
    from abtem.core._cuda import (
        interpolate_radial_functions as interpolate_radial_functions_cuda,
    )
    from abtem.core._cuda import (
        interpolate_radial_functions_skew as interpolate_radial_functions_skew_cuda,
    )
else:
    interpolate_radial_functions_cuda = None
    interpolate_radial_functions_skew_cuda = None

#: Build skewed finite projections on a CUDA device with the native kernel
#: (abTEM issue #599). False builds them on the host and copies them to the
#: device, as torch/Metal always does; kept as a switch for benchmarking and
#: for comparing the two on a GPU.
_NATIVE_SKEW_CUDA_KERNEL = True

if TYPE_CHECKING:
    from abtem.parametrizations import Parametrization


def _require_orthogonal_cell(
    cell: Optional[np.ndarray],
    integrator: str = "this projection integrator",
    workaround: str = "pass non_orthogonal=False to the potential to build it on "
    "the orthogonalised cell, as before, or use the default "
    "ScatteringFactorProjectionIntegrals",
) -> None:
    """Raise if a skewed cell is passed to an integrator that does not support
    skewed grids, naming the integrator and the way round it."""
    if cell is None:
        return
    if not is_cell_orthogonal(cell):
        raise NotImplementedError(
            f"{integrator} does not support a skewed (non-orthogonal) cell; "
            f"{workaround}"
        )


_MAX_CACHE_ENTRIES = 32

# Kept as the name the scattering-factor tests import.
_MAX_SCATTERING_FACTOR_ENTRIES = _MAX_CACHE_ENTRIES


class _CacheStateMixin:
    """Normalise cache attributes restored from an older pickle.

    ``__setstate__`` gets ``__dict__`` verbatim, so an integrator pickled
    before these caches existed -- ``_sinc_cache`` only arrived in PR #269 --
    comes back missing them, and one pickled while they were plain dicts comes
    back with objects that have ``.get`` but not ``.put``. The miss path, not
    the hit path, would then raise. Restore both to the current container.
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
        integrator pickled before these caches existed (_sinc_cache post-dates
        PR #269) comes back missing them entirely, and one pickled while they
        were plain dicts comes back with an object that has .get but not .put,
        so the miss path -- not the hit path -- raised AttributeError.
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


def _gaussian_smooth_slice(
    array, sigma: float, sampling: tuple[float, float], cell: Optional[np.ndarray]
):
    """Smooth a periodic slice with an isotropic Gaussian of standard deviation
    ``sigma`` [Å] per Cartesian direction.

    On an orthogonal grid (``cell`` None) this is a per-axis pixel Gaussian. On a
    skewed grid that would be anisotropic, because the pixel axes are not
    orthogonal in space, so the Gaussian is applied in Fourier space with
    ``exp(-2 pi^2 sigma^2 |k|^2)``, ``k = h1 b1 + h2 b2`` from the reciprocal
    lattice vectors ``b`` of the in-plane cell and the pixel frequencies ``h``.
    Shared by every skew build path (CPU stamping and native kernels alike).
    """
    if cell is None:
        return get_ndimage_module(array).gaussian_filter(
            array, sigma=sigma / np.array(sampling), mode="wrap"
        )

    xp = get_array_module(array)
    in_plane = np.asarray(cell, dtype=float)[:2, :2]
    reciprocal = np.linalg.inv(in_plane).T  # rows b1, b2 [1/Å]
    h1 = np.fft.fftfreq(array.shape[0], 1 / array.shape[0])  # integer indices
    h2 = np.fft.fftfreq(array.shape[1], 1 / array.shape[1])
    k = h1[:, None, None] * reciprocal[0] + h2[None, :, None] * reciprocal[1]
    kernel = np.exp(-2 * np.pi**2 * sigma**2 * np.sum(k**2, axis=-1))
    kernel = xp.asarray(kernel, dtype=array.dtype)
    spectrum = fft2(array.astype(xp.result_type(array.dtype, xp.complex64)))
    return ifft2(spectrum * kernel).real.astype(array.dtype)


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
        cell: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Integrate radial potential between two limits at the given atomic positions on
        a grid. The integration limits are only used when the integration method is
        finite.

        ``cell`` is an optional 2x2 real-space cell (rows are the in-plane lattice
        vectors) for a non-orthogonal grid; ``None`` (default) means an orthogonal grid.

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


def correction_projected_scattering_factors(
    symbol, gpts, sampling, short_range="lobato", long_range="peng"
):
    short_range = validate_parametrization(short_range)
    long_range = validate_parametrization(long_range)

    k, _ = polar_spatial_frequencies(gpts, sampling)

    short_range = short_range.projected_scattering_factor(symbol)
    long_range = long_range.projected_scattering_factor(symbol)

    correction = short_range(k**2) - long_range(k**2)
    # A commented-out `correction /= sinc()` sat here and read like an
    # unfinished step. It is not: integrate_on_grid divides the *summed*
    # gaussian-plus-correction array by sinc once, so dividing here as well
    # double-divides. Restoring it makes the result diverge rather than
    # converge as the sampling is refined -- total ratio against the quadrature
    # integrator goes 2.70 / 7.78 / 28.12 at gpts 128 / 256 / 512.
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


def _sinc_on_device(gpts, sampling, device, device_key, cell=None):
    """``sinc`` built inside the context of the device its key names."""
    if device_key == "cpu":
        return sinc(gpts, sampling, "cpu", cell=cell)

    if device_key == "mps":
        # one Metal device, and no context to enter
        return sinc(gpts, sampling, "mps", cell=cell)

    import cupy as cp  # noqa: PLC0415 -- optional dependency

    with cp.cuda.Device(device_key[1]):
        return sinc(gpts, sampling, "gpu", cell=cell)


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


class GaussianProjectionIntegrals(_CacheStateMixin, FieldIntegrator):
    """
    Parameters
    ----------
    parametrization : str or Parametrization, optional
        The correction radial potential parametrization to integrate. Used for
        correcting the dependence of the potential close to the nuclear core.
        Default is the Lobato parametrization.
    gaussian_parametrization : str or Parametrization, optional
        The Gaussian radial potential parametrization to integrate. Must be a
        :class:`~abtem.parametrizations.PengParametrization` (or a subclass of it)
        whose projected scattering factor is a superposition of Gaussians, as
        built from its ``scaled_parameters``; other parametrizations raise a
        ValueError. Default is the Peng parametrization.
    cutoff_tolerance : float, optional
        The error tolerance used for deciding the radial cutoff distance of the
        potential [eV / e]. Default is 1e-3.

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

    _cache_attributes = ("_gaussians", "_corrections", "_sinc_cache")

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
        self._sinc_cache = _DeviceArrayCache()

    @property
    def cutoff_tolerance(self):
        """The error tolerance used for deciding the radial cutoff distance of the
        potential [eV / e]."""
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

    def get_gaussians(self, symbol, gpts, sampling):
        # Host-side: the helper takes no device, so the key needs none -- but
        # it does need the precision, which reaches the value through
        # spatial_frequencies.
        key = (symbol, tuple(gpts), tuple(sampling), _precision_key())
        cached = self._gaussians.get(key)
        if cached is not None:
            return cached

        _check_gaussian_form(self._gaussian_parametrization, symbol, gpts, sampling)

        return self._gaussians.put(
            key,
            gaussian_projected_scattering_factors(
                symbol, gpts, sampling, parametrization=self._gaussian_parametrization
            ),
        )

    def get_corrections(self, symbol, gpts, sampling):
        key = (symbol, tuple(gpts), tuple(sampling), _precision_key())
        cached = self._corrections.get(key)
        if cached is not None:
            return cached

        _check_gaussian_form(self._gaussian_parametrization, symbol, gpts, sampling)

        return self._corrections.put(
            key,
            correction_projected_scattering_factors(
                symbol,
                gpts,
                sampling,
                short_range=self._correction_parametrization,
                long_range=self._gaussian_parametrization,
            ),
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
        positions = (positions[:, :2] / sampling).astype(fp_dtype)
        # The parametrization helpers are host-only, so move their results
        # across before they meet a device array. Cast on the way: the
        # parameters are float64 regardless of the configured precision, so
        # transferring them raw moves twice the bytes a float32 run needs.
        # Only on device -- casting on the host path would change CPU results.
        if xp is not np:
            gaussians = xp.asarray(gaussians, dtype=fp_dtype)
            weights = xp.asarray(weights, dtype=fp_dtype)

        array = xp.zeros(gpts, dtype=cx_dtype)
        # Was hardcoded to 5 while the parametrization became configurable, so
        # a six-term parametrization silently dropped its last Gaussian and a
        # three-term one raised IndexError.
        for i in range(len(gaussians)):
            # Superpose into a real array and cast afterwards, as the infinite
            # projection does: cupy's scatter-add has no complex overload.
            temp = xp.zeros(gpts, dtype=fp_dtype)
            superpose_deltas(positions, temp, weights=weights[i])
            array += fft2(temp.astype(cx_dtype), overwrite_x=True) * gaussians[
                i
            ].astype(cx_dtype)

        return array

    def _integrate_corrections(self, positions, symbol, a, b, gpts, sampling, device):
        corrections = self.get_corrections(symbol, gpts, sampling)

        xp = get_array_module(device)
        fp_dtype = get_dtype(complex=False)
        cx_dtype = get_dtype(complex=True)
        if xp is not np:
            # Real, not complex: the imaginary part is identically zero, so a
            # complex cast saved nothing at float32 and doubled the transfer at
            # float64 -- and left cpu and gpu disagreeing on dtype.
            corrections = xp.asarray(corrections, dtype=fp_dtype)

        positions = positions[(positions[:, 2] >= a) * (positions[:, 2] < b)]
        positions = (positions[:, :2] / sampling).astype(fp_dtype)

        array = xp.zeros(gpts, dtype=fp_dtype)

        superpose_deltas(positions, array)

        corrections = fft2(array.astype(cx_dtype), overwrite_x=False) * corrections

        return corrections

    def integrate_on_grid(
        self,
        atoms: Atoms,
        a: float,
        b: float,
        gpts: tuple[int, int],
        sampling: tuple[float, float],
        device: str = "cpu",
        cell: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        _require_orthogonal_cell(cell, "GaussianProjectionIntegrals")
        xp = get_array_module(device)

        array = xp.zeros(gpts, dtype=get_dtype(complex=True))
        for number in np.unique(atoms.numbers):
            positions = atoms.positions[atoms.numbers == number]
            symbol = chemical_symbols[number]

            array += self._integrate_gaussians(
                positions, symbol, a, b, gpts, sampling, device
            )
            array += self._integrate_corrections(
                positions, symbol, a, b, gpts, sampling, device
            )

        # `array` is already on the device this result must live on, so use it
        # as the anchor rather than the ambient CUDA context, and build the
        # sinc there too -- keying on one device while allocating on another is
        # the half-fix PR #388 had to correct.
        device_key = _device_cache_key(device, like=array)
        sinc_key = (tuple(gpts), tuple(sampling), device_key, _precision_key())
        sinc_array = self._sinc_cache.get(sinc_key)
        if sinc_array is None:
            sinc_array = self._sinc_cache.put(
                sinc_key, _sinc_on_device(gpts, sampling, device, device_key)
            )

        return ifft2(array / sinc_array).real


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
    gpts: tuple[int, int],
    sampling: tuple[float, float],
    device: str = "cpu",
    cell: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Returns an array representing a 2D sinc function centered at [0, 0]. The result is
    used to compensate for the finite size of single pixels used for representing delta
    functions.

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
    # the interpolation rolloff lives in fractional index space (kx*dx = h1/N1) and is
    # therefore independent of the cell shape; only the pixel area dk2 changes for a
    # skewed cell.
    k = xp.sqrt((kx[:, None] * sampling[0]) ** 2 + (ky[None] * sampling[1]) ** 2)
    if cell is None:
        dk2 = sampling[0] * sampling[1]
    else:
        dk2 = abs(float(np.linalg.det(np.asarray(cell, dtype=float)))) / (
            gpts[0] * gpts[1]
        )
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


class ScatteringFactorProjectionIntegrals(_CacheStateMixin, FieldIntegrator):
    """
    A FieldIntegrator calculating infinite projections of radial potential
    parametrizations. The hybrid real and reciprocal space method by
    Wouter Van den Broek et al. is used.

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

    _cache_attributes = ("_scattering_factors", "_emulated_kernels", "_sinc_cache")

    def __init__(self, parametrization: str | Parametrization = "lobato"):
        self._parametrization = validate_parametrization(parametrization)
        # See _DeviceArrayCache for why this is not a functools.lru_cache.
        self._scattering_factors = _DeviceArrayCache()
        self._emulated_kernels = _DeviceArrayCache()
        # One array per grid, not per element: rebuilding it for every slice and
        # element cost about as much as an FFT of the slice.
        self._sinc_cache = _DeviceArrayCache()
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
        cell: Optional[np.ndarray] = None,
    ):
        xp = get_array_module(device)

        if cell is None:
            kx, ky = spatial_frequencies(gpts, sampling, xp=np)
            k2 = kx[:, None] ** 2 + ky[None] ** 2
        else:
            # non-orthogonal cell: |g|^2 from the reciprocal metric
            from abtem.core.grid import Grid

            k2 = Grid(gpts=gpts, sampling=sampling, cell=cell).k_squared(xp=np)

        f = self.parametrization.projected_scattering_factor(symbol)(k2)
        f = xp.asarray(f, dtype=get_dtype(complex=False))

        if symbol in self.parametrization.sigmas.keys():
            sigma = self.parametrization.sigmas[symbol]
            f = f * xp.exp(
                -xp.asarray(k2, dtype=get_dtype(complex=False))
                * (xp.pi * sigma / xp.sqrt(1 / 2)) ** 2
            )

        return f

    def get_scattering_factor(self, symbol, gpts, sampling, device, cell=None, like=None):
        # The cached array depends on the grid, the (possibly skewed) cell and
        # the device it was allocated on, not on the element alone: keying on
        # ``symbol`` served the first grid's array to every later grid (a
        # broadcast error one frame away, in integrate_on_grid), the first
        # cell's array to every later cell (wrong reciprocal metric for a
        # skewed grid), and the first device's array to every later device (a
        # numpy array handed to a cupy kernel).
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
            _hashable_cell(cell),
            device_key,
            _precision_key(),
        )

        scattering_factor = self._scattering_factors.get(key)
        if scattering_factor is None:
            scattering_factor = self._scattering_factors.put(
                key,
                self._calculate_scattering_factor_on_device(
                    symbol, gpts, sampling, device_key, cell=cell
                ),
            )

        return scattering_factor

    def _calculate_scattering_factor_on_device(
        self, symbol, gpts, sampling, device_key, cell=None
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
            return self._calculate_scattering_factor(
                symbol, gpts, sampling, "cpu", cell=cell
            )

        if device_key == "mps":
            # Metal has one device and no context to enter, so the allocation
            # needs no steering -- the concern this method exists for does not
            # arise there.
            return self._calculate_scattering_factor(
                symbol, gpts, sampling, "mps", cell=cell
            )

        import cupy as cp  # noqa: PLC0415 -- optional dependency

        with cp.cuda.Device(device_key[1]):
            return self._calculate_scattering_factor(
                symbol, gpts, sampling, "gpu", cell=cell
            )

    def _get_sinc(self, gpts, sampling, device, like, cell=None):
        """The `sinc` of the grid, built once on the device of `like` (the key names
        the device as `get_scattering_factor`'s does)."""
        device_key = _device_cache_key(device, like)
        key = (
            tuple(gpts),
            tuple(sampling),
            device_key,
            _precision_key(),
            _hashable_cell(cell),
        )
        sinc_array = self._sinc_cache.get(key)
        if sinc_array is None:
            sinc_array = self._sinc_cache.put(
                key, _sinc_on_device(gpts, sampling, device, device_key, cell=cell)
            )
        return sinc_array

    @property
    def scattering_factors(self) -> Mapping[tuple, np.ndarray]:
        """Cached projected scattering factors, keyed by element, grid and
        device."""
        return self._scattering_factors

    def _emulated_kernel(self, symbol: str, gpts, sampling):
        """The Fourier-space factor ``scattering_factor / sinc`` of an element,
        in float64 on the host, as a double-float array on the device."""
        from abtem.core import _double_float as double_float

        key = (symbol, tuple(gpts), tuple(sampling))
        kernel = self._emulated_kernels.get(key)
        if kernel is None:
            factor = self.get_scattering_factor(
                symbol, gpts, sampling, "cpu", like=np.zeros(gpts)
            )
            kernel = self._emulated_kernels.put(
                key,
                double_float.from_numpy(
                    np.asarray(factor, dtype=np.float64)
                    / np.asarray(sinc(gpts, sampling, "cpu"), dtype=np.float64)
                ),
            )
        return kernel

    def _integrate_on_grid_emulated(self, atoms: Atoms, gpts, sampling) -> np.ndarray:
        """The same projection as :meth:`integrate_on_grid` on the host, with the
        two transforms of each element run in emulated double precision on the
        Metal GPU. The atoms are placed on the host, where float64 is native."""
        from abtem.core import _double_float as double_float

        array = np.zeros(gpts, dtype=np.float64)
        for number in np.unique(atoms.numbers):
            positions = atoms.positions[atoms.numbers == number]
            positions = (positions[:, :2] / sampling).astype(np.float64)
            deltas = superpose_deltas(positions, np.zeros(gpts, dtype=np.float64))

            # The factor rides on the stores of the forward transform.
            spectrum = double_float.fft2(
                double_float.from_numpy(deltas),
                post=self._emulated_kernel(chemical_symbols[number], gpts, sampling),
            )
            array += double_float.to_numpy(
                double_float.fft2(spectrum, inverse=True)
            ).real
        return array

    def integrate_on_grid(
        self,
        atoms: Atoms,
        a: float,
        b: float,
        gpts: tuple[int, int],
        sampling: tuple[float, float],
        device: str = "cpu",
        cell: Optional[np.ndarray] = None,
    ):
        xp = get_array_module(device)
        if len(atoms) == 0:
            return xp.zeros(gpts, dtype=get_dtype(complex=False))

        inverse_cell = None if cell is None else np.linalg.inv(np.asarray(cell, float))

        # The emulated-double-precision path places atoms on the orthogonal grid
        # only: a skewed cell takes the ordinary path below.
        if cell is None and _emulates_float64_on_metal(xp, gpts, device):
            return self._integrate_on_grid_emulated(atoms, gpts, sampling)

        fp_dtype = get_dtype(complex=False)
        # The real transforms sum the elements as half spectra and transform the sum
        # once; the complex ones transform each element and add the real slices.
        # The half spectrum assumes the factor is even under k -> -k, also on the
        # Nyquist rows and columns, where it is not for the cross term of the metric
        # of a skewed cell: the skewed grid takes the complex transforms, so that
        # every device agrees.
        real = cell is None and real_fft2_available(xp.zeros(1, dtype=fp_dtype))
        array = None if real else xp.zeros(gpts, dtype=fp_dtype)
        spectrum = None
        for number in np.unique(atoms.numbers):
            positions = atoms.positions[atoms.numbers == number]

            if inverse_cell is None:
                positions = positions[:, :2] / sampling
            else:
                # skewed grid: place atoms in fractional grid coordinates
                positions = (positions[:, :2] @ inverse_cell) * np.array(gpts)
            positions = positions.astype(fp_dtype)

            temp_array = xp.zeros(gpts, dtype=fp_dtype)

            temp_array = superpose_deltas(positions, temp_array)

            # Anchor the cache's device key on an array the scattering factor
            # will actually be combined with, rather than on the ambient CUDA
            # context, which can name a different device under multi-GPU use.
            scattering_factor = self.get_scattering_factor(
                chemical_symbols[number],
                gpts,
                sampling,
                device,
                cell=cell,
                like=temp_array,
            )
            sinc_array = self._get_sinc(
                gpts, sampling, device, like=temp_array, cell=cell
            )

            if real:
                # The deltas are real and the factor is real and even, so the
                # spectrum is Hermitian and its half holds all of it: the same
                # transform for half the work and memory.
                temp_array = rfft2(temp_array)
                half = temp_array.shape[-1]
                temp_array *= scattering_factor[:, :half] / sinc_array[:, :half]
                if spectrum is None:
                    spectrum = temp_array
                else:
                    spectrum += temp_array
                continue

            temp_array = temp_array.astype(get_dtype(complex=True))

            temp_array = fft2(temp_array, overwrite_x=True)

            temp_array *= scattering_factor / sinc_array

            # if not fourier_space:
            temp_array = ifft2(temp_array, overwrite_x=True).real

            array += temp_array

        if real:
            return irfft2(spectrum, s=tuple(gpts))

        return array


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


@jit(nopython=True, nogil=True)
def interpolate_radial_functions_skew(
    array: np.ndarray,
    positions: np.ndarray,
    disk_indices: np.ndarray,
    disk_counts: np.ndarray,
    sampling_vectors: np.ndarray,
    inv_jacobian: np.ndarray,
    radial_gpts: np.ndarray,
    radial_functions: np.ndarray,
    radial_derivative: np.ndarray,
):
    """Skew-grid version of :func:`interpolate_radial_functions`.

    Pixel ``(k, m)`` sits at Cartesian ``r = k * a1 + m * a2`` where ``a1, a2`` are the
    two real-space sampling vectors (rows of ``sampling_vectors``). ``inv_jacobian`` is
    the inverse of ``[[a1; a2]].T`` (precomputed) and maps a Cartesian position to its
    fractional pixel coordinates. ``disk_indices`` are pixel-index offsets sorted by
    Cartesian distance from the atom and covering the cutoff disk; ``disk_counts[i]``
    is how many of those (nearest-first) offsets fall within atom ``i``'s lateral
    cutoff for the current slice (the radial-out-of-range branch below is a final
    safety net, not the primary truncation).
    """
    n = radial_gpts.shape[0]
    dt = np.log(radial_gpts[-1] / radial_gpts[0]) / (n - 1)

    a1x = sampling_vectors[0, 0]
    a1y = sampling_vectors[0, 1]
    a2x = sampling_vectors[1, 0]
    a2y = sampling_vectors[1, 1]

    for i in range(positions.shape[0]):
        xi = positions[i, 0]
        yi = positions[i, 1]

        # map Cartesian -> fractional pixel coords, then round to the nearest pixel
        fk = inv_jacobian[0, 0] * xi + inv_jacobian[0, 1] * yi
        fm = inv_jacobian[1, 0] * xi + inv_jacobian[1, 1] * yi
        px = int(round(fk))
        py = int(round(fm))

        for j in range(disk_counts[i]):
            k = px + disk_indices[j, 0]
            m = py + disk_indices[j, 1]

            if (k < array.shape[0]) & (m < array.shape[1]) & (k >= 0) & (m >= 0):
                rx = k * a1x + m * a2x - xi
                ry = k * a1y + m * a2y - yi
                r_interp = np.sqrt(rx * rx + ry * ry)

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

    Parameters
    ----------
    parametrization : str or Parametrization, optional
        The potential parametrization describing the radial dependence of the potential.
        Default is 'lobato'.
    cutoff_tolerance : float, optional
        The error tolerance used for deciding the radial cutoff distance of the
        potential [eV / e]. Default is 1e-3.
    taper : float, optional
        The fraction from the cutoff of the radial distance from the core where the
        atomic potential starts tapering
        to zero. Default is 0.85.
    integration_step : float, optional
        The step size between integration limits used for calculating the integral
        table. Default is 0.02.
    quad_order : int, optional
        Order of quadrature integration passed to scipy.integrate.fixed_quad.
        Default is 8.
    """

    _cache_attributes = ("_tables", "_sorted_disks", "_device_arrays")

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
        potential [eV / e]."""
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
        num_points = int(np.ceil(cutoff / inner_cutoff))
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

    def _integral_limits(self, cutoff: float):
        limits = np.linspace(-cutoff, 0, int(np.ceil(cutoff / self._integration_step)))
        return np.concatenate((limits, -limits[::-1][1:]))

    def _calculate_integral_table(
        self, symbol: str, sampling: tuple[float, float]
    ) -> ProjectionIntegralTable:
        potential = self.parametrization.potential(symbol)
        cutoff = self.cutoff(symbol)

        inner_limit = min(sampling) / self._inner_cutoff_factor
        radial_gpts = self._radial_gpts(inner_limit, cutoff)
        limits = self._integral_limits(cutoff)

        # def potential_blurred(r, func):
        #     ri = np.linspace(-4, 4, 101)[(None,) * len(r.shape)]
        #     r = r[..., None]
        #     r = np.abs(r + ri)
        #     f = (
        #         func(r) * r[None, None] ** 2 * np.exp(-(ri**2) / 0.1)[None, None]
        #     ).sum(-1)
        #     return f
        #
        # potential_blurred_ = lambda r: potential_blurred(r, potential)
        #
        # projection = lambda z: potential_blurred_(
        #     np.sqrt(radial_gpts[:, None] ** 2 + z[None] ** 2)
        # )

        # projection = lambda z: potential(
        #    np.sqrt(radial_gpts[:, None] ** 2 + z[None] ** 2)
        # )

        def project_along_z(z):
            return potential(np.sqrt(radial_gpts[:, None] ** 2 + z[None] ** 2))

        # * np.exp(-(radial_gpts[:, None] ** 2) / 10000)

        table = np.zeros((len(limits) - 1, len(radial_gpts)))
        table[0, :] = integrate.fixed_quad(
            project_along_z, -limits[0] * 2, limits[0], n=self._quad_order
        )[0]

        for j, (a, b) in enumerate(zip(limits[1:-1], limits[2:])):
            table[j + 1] = (
                table[j]
                + integrate.fixed_quad(project_along_z, a, b, n=self._quad_order)[0]
            )

        table = table * self._taper_values(radial_gpts, cutoff, self._taper)[None]

        return ProjectionIntegralTable(radial_gpts, limits[1:], table)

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
        key = (symbol, tuple(sampling), _precision_key())
        table = self._tables.get(key)
        if table is None:
            table = self._tables.put(
                key, self._calculate_integral_table(symbol, sampling)
            )

        return table

    def integrate_on_grid(
        self,
        atoms: Atoms,
        a: float,
        b: float,
        gpts: tuple[int, int],
        sampling: tuple[float, float],
        device: str = "cpu",
        cell: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        # Detect a skewed in-plane grid. When the cell is None or orthogonal the original
        # rectangular-grid kernel is used unchanged (bit-identical). Otherwise the radial
        # potential is stamped via a metric-aware pixel <-> Cartesian map.
        skew = cell is not None and not is_cell_orthogonal(cell)

        xp = get_array_module(device)

        if skew:
            native_cuda = xp is cp and _NATIVE_SKEW_CUDA_KERNEL
            if xp is not np and not native_cuda:
                # The CPU skew stamping kernel is a numba routine over host
                # memory, so on torch/Metal (which has no kernel of its own), or
                # on CuPy with the native kernel switched off, the slice is built
                # on the host, smoothing included, and copied to the device: the
                # result is that of the CPU build.
                host_array = self.integrate_on_grid(
                    atoms, a, b, gpts, sampling, device="cpu", cell=cell
                )
                return copy_to_device(host_array, device)
            cell_arr = np.asarray(cell, dtype=float)
            sampling_vectors = np.stack(
                [cell_arr[0] / gpts[0], cell_arr[1] / gpts[1]]
            )
            # inv_jacobian maps a Cartesian (x, y) to fractional pixel coords (k, m)
            inv_jacobian = np.linalg.inv(sampling_vectors.T)

        array = xp.zeros(gpts, dtype=get_dtype(complex=False))
        for number in np.unique(atoms.numbers):
            table = self.get_integral_table(chemical_symbols[number], sampling)

            positions = atoms.positions[atoms.numbers == number]

            shifted_a = a - positions[:, 2]
            shifted_b = b - positions[:, 2]

            fp_dtype = get_dtype(complex=False)

            if skew:
                # the cutoff disk in Cartesian space maps to an ellipse in pixel space;
                # use a square mesh whose operator-norm bound (||inv_J||_op * R) safely
                # contains the ellipse (the radial-out-of-range branch silently skips
                # any pixels that turn out to be outside the actual Cartesian disk).
                # The mesh (and its sort by true Cartesian radius) is cached like
                # the orthogonal case, on the host and, for the CUDA kernel, on the
                # device, and truncated per atom/slice via disk_counts below
                # -- without this a parametrization whose cutoff exceeds the cell (e.g.
                # the Ewald short-range correction) rescans the full, hugely oversized
                # mesh for every slice even though most slices are far enough from the
                # atom in z that only a tiny lateral neighborhood can contribute.
                #
                # The cache key also carries precision (see the non-skew branch's
                # comment for why: `cutoff` is precision-dependent, and serving a
                # float32 disk to a float64 build is measurably wrong).
                cutoff = table.radial_gpts[-1]
                disk_key = (
                    chemical_symbols[number],
                    tuple(sampling_vectors.ravel()),
                    _precision_key(),
                )
                cached_disk = self._sorted_disks.get(disk_key)
                if cached_disk is not None:
                    disk, disk_radii = cached_disk
                else:
                    op_norm = float(np.linalg.norm(inv_jacobian, ord=2))
                    disk_radius_pixels = int(np.ceil(cutoff * op_norm))
                    disk = disk_meshgrid(disk_radius_pixels)
                    cartesian = disk[:, 0:1] * sampling_vectors[0] + disk[
                        :, 1:2
                    ] * sampling_vectors[1]
                    disk_radii = np.linalg.norm(cartesian, axis=1)
                    order = np.argsort(disk_radii)
                    disk = np.ascontiguousarray(disk[order])
                    disk_radii = disk_radii[order]
                    self._sorted_disks.put(disk_key, (disk, disk_radii))

                dz = np.maximum(np.maximum(shifted_a, -shifted_b), 0.0)
                lateral_cutoff = np.sqrt(np.maximum(cutoff**2 - dz**2, 0.0))
                margin = (
                    np.linalg.norm(sampling_vectors[0])
                    + np.linalg.norm(sampling_vectors[1])
                ) / 2
                disk_counts = np.searchsorted(
                    disk_radii, lateral_cutoff + margin, side="right"
                )
            else:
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
            # bounds how much of the sorted disk the kernels need at all (used by
            # the GPU dispatch below; harmless to compute for the CPU paths too).
            max_disk_count = int(disk_counts.max()) if len(disk_counts) else 0

            # Transfer the integral table and radial grid to the compute dtype
            # (float32 or float64 according to the precision config) so that all
            # subsequent GPU operations stay in the configured precision.
            # Without the explicit dtype, table.integrate() returns numpy float64
            # and xp.asarray() would preserve that, creating a full float64 GPU
            # allocation even when precision='float32'.
            radial_potential = xp.asarray(
                table.integrate(shifted_a, shifted_b), dtype=fp_dtype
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

            # An element with a smoothing width is accumulated into its own
            # buffer, smoothed, and then added; every other element goes
            # straight into the slice.
            symbol = chemical_symbols[number]
            smoothed = symbol in self._parametrization.sigmas
            if smoothed:
                temp = xp.zeros(gpts, dtype=fp_dtype)
            else:
                temp = array

            if skew and xp is cp:
                # The native skew kernel (#599), streamed like the orthogonal
                # one below; the sorted disk is cached on the device under the
                # same kind of key.
                disk_counts_device = cp.asarray(disk_counts)
                skew_kwargs = dict(
                    array=temp,
                    positions=positions,
                    disk_counts=disk_counts_device,
                    sampling_vectors=sampling_vectors,
                    inv_jacobian=inv_jacobian,
                    radial_gpts=radial_gpts_device,
                    radial_functions=radial_potential,
                    radial_derivative=radial_potential_derivative,
                )
                chunk_size = 2_000_000
                if len(disk) <= chunk_size:
                    cache_key = disk_key + (
                        _device_cache_key(device, like=disk_counts_device),
                    )
                    disk_device = self._device_arrays.get(cache_key)
                    if disk_device is None:
                        with disk_counts_device.device:
                            disk_device = self._device_arrays.put(
                                cache_key, cp.asarray(disk)
                            )
                    interpolate_radial_functions_skew_cuda(
                        disk_indices=disk_device[:max_disk_count], **skew_kwargs
                    )
                else:
                    for start in range(0, max_disk_count, chunk_size):
                        disk_chunk = cp.asarray(disk[start : start + chunk_size])
                        interpolate_radial_functions_skew_cuda(
                            disk_indices=disk_chunk, chunk_offset=start, **skew_kwargs
                        )
                        del disk_chunk
            elif skew:
                interpolate_radial_functions_skew(
                    array=temp,
                    positions=positions,
                    disk_indices=xp.asarray(disk),
                    disk_counts=disk_counts,
                    sampling_vectors=sampling_vectors,
                    inv_jacobian=inv_jacobian,
                    radial_gpts=radial_gpts_device,
                    radial_functions=radial_potential,
                    radial_derivative=radial_potential_derivative,
                )
            elif xp is cp:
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
                        array=temp,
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
                            array=temp,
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
                host_temp = np.zeros(temp.shape, dtype=fp_dtype)
                _threaded_interpolate_radial_functions(
                    array=host_temp,
                    positions=asnumpy(positions),
                    disk_indices=disk,
                    disk_counts=disk_counts,
                    sampling=sampling,
                    radial_gpts=np.asarray(table.radial_gpts, dtype=fp_dtype),
                    radial_functions=asnumpy(radial_potential),
                    radial_derivative=asnumpy(radial_potential_derivative),
                )
                temp += xp.asarray(host_temp)
            else:
                _threaded_interpolate_radial_functions(
                    array=temp,
                    positions=positions,
                    disk_indices=disk,
                    disk_counts=disk_counts,
                    sampling=sampling,
                    radial_gpts=np.asarray(table.radial_gpts, dtype=fp_dtype),
                    radial_functions=radial_potential,
                    radial_derivative=radial_potential_derivative,
                )

            if smoothed:
                temp = _gaussian_smooth_slice(
                    temp,
                    self._parametrization.sigmas[symbol],
                    sampling,
                    cell if skew else None,
                )
                array += temp

        return array
