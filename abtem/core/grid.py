"""Module for the Grid class and related functions."""

from __future__ import annotations

import warnings
from types import ModuleType
from typing import Callable, Iterable, Optional, Sequence, TypeVar

import dask.array as da
import numpy as np

from abtem.core import config
from abtem.core.backend import device_name_from_array_module, get_array_module
from abtem.core.utils import CopyMixin, EqualityMixin, get_dtype, safe_ceiling_int


def _fast_fft_rounding_mode() -> str:
    """
    Normalize the ``grid.round-to-fast-fft`` configuration to a mode string.

    Returns
    -------
    str
        ``'never'``, ``'auto'`` (only grids abTEM derives on its own) or
        ``'always'`` (additionally grids derived from a numeric sampling).
    """
    value = config.get("grid.round-to-fast-fft", "auto")

    if isinstance(value, str):
        if value.lower() == "auto":
            return "auto"
    elif value in (True, False):  # also 1 and 0, as an environment variable gives
        return "always" if value else "never"

    raise ValueError(
        "configuration 'grid.round-to-fast-fft' must be True, False or 'auto', "
        f"got {value!r}"
    )


def round_auto_derived_gpts() -> bool:
    """
    Whether grids abTEM derives on its own are rounded to fast FFT lengths.

    This covers grids abTEM chooses itself, such as the grid of a ``Potential``
    commensurate with its atoms. Grids that `Grid` derives from a numeric sampling
    are governed separately (they are only rounded in the ``'always'`` mode),
    because rounding those changes the result of an existing script.
    """
    return _fast_fft_rounding_mode() != "never"


def validate_gpts(gpts: tuple[int, ...]) -> tuple[int, ...]:
    """
    Ensure that the prodived grid points are valid.

    Parameters
    ----------
    gpts : tuple of int
        The tuple of integers representing the GPTs (General Purpose Tokens).

    Returns
    -------
    tuple of int
        The validated tuple of integers representing the GPTs.

    Raises
    ------
    ValueError
        If any value in the gpts tuple is not greater than 0.
    """
    gpts = tuple(gpts)

    if not all(n > 0 for n in gpts):
        raise ValueError("gpts must be greater than 0")

    return gpts


def adjusted_gpts(
    target_sampling: tuple[float, ...],
    old_sampling: tuple[float, ...],
    old_gpts: tuple[int, ...],
) -> tuple[tuple[float, ...], tuple[int, ...]]:
    """
    Adjust the number of grid points to match a target sampling.

    Parameters
    ----------
    target_sampling : tuple of float
        The target sampling [Å].
    old_sampling : tuple of float
        The old sampling [Å].
    old_gpts : tuple of int
        The old number of grid points.

    Returns
    -------
    tuple of float
        The new sampling [Å].
    """
    new_gpts = tuple(
        max(safe_ceiling_int(n * (d / d_target)), 1)
        for d_target, d, n in zip(target_sampling, old_sampling, old_gpts)
    )
    new_sampling = tuple(d * n / g for d, n, g in zip(old_sampling, old_gpts, new_gpts))
    return new_sampling, new_gpts


class GridUndefinedError(Exception):
    """
    Exception raised when the grid is not defined.
    """


T = TypeVar("T", int, float)
U = TypeVar("U")


class Grid(CopyMixin, EqualityMixin):
    """
    The Grid object represent the simulation grid on which the wave functions and
    potential are discretized.

    Parameters
    ----------
    extent : two float
        Grid extent in each dimension [Å].
    gpts : two int
        Number of grid points in each dimension.
    sampling : two float
        Grid sampling in each dimension [Å].
    dimensions : int
        Number of dimensions represented by the grid.
    endpoint : bool
        If true include the grid endpoint. Default is False. For periodic grids the
        endpoint should not be included.
    lock_extent : bool
        If true the extent cannot be modified. Default is False.
    lock_gpts : bool
        If true the gpts cannot be modified. Default is False.
    lock_sampling : bool
        If true the sampling cannot be modified. Default is False.
    fft_grid : bool
        Whether this grid is ever Fourier transformed. Governs automatic
        rounding to a fast FFT length (the ``grid.round-to-fast-fft``
        configuration option): grids that are never transformed, such as a
        ``GridScan``'s probe positions, are exempt, since a fast length buys
        them nothing and would silently change what is simulated. Default is
        True.
    cell : np.ndarray, optional
        Optional 2x2 real-space cell whose rows are the two in-plane lattice vectors,
        allowing a non-orthogonal (skewed) grid. If ``None`` (default) the grid is
        orthogonal (axis-aligned) and behaviour is unchanged. Only valid for a
        two-dimensional grid. When given, the row lengths should match ``extent``.
    gpts_is_default : bool
        If true the gpts were chosen automatically rather than requested, so a grid
        that is matched to this one and has an explicit `gpts` or `sampling` of its
        own overrides them, instead of the other way around. Setting the `gpts` or
        `sampling` clears this. Default is False.
    """

    # Where the gpts came from is bookkeeping, not part of the grid.
    _eq_exclude = ("_gpts_is_default", "_gpts_adopted")

    def __init__(
        self,
        extent: Optional[float | Sequence[float]] = None,
        gpts: Optional[int | Sequence[int]] = None,
        sampling: Optional[float | Sequence[float]] = None,
        dimensions: int = 2,
        endpoint: bool | Sequence[bool] = False,
        lock_extent: bool = False,
        lock_gpts: bool = False,
        lock_sampling: bool = False,
        fft_grid: bool = True,
        cell: Optional[np.ndarray] = None,
        gpts_is_default: bool = False,
    ):
        self._dimensions = dimensions
        # Only a grid that is Fourier transformed benefits from a fast FFT
        # length. A scan grid samples probe positions, so rounding it would
        # silently change the number of probes and the scan step for nothing.
        self._fft_grid = fft_grid

        if isinstance(endpoint, bool):
            endpoint = (endpoint,) * dimensions

        self._endpoint = tuple(endpoint)

        self._extent = self._validate(extent, dtype=float)
        self._gpts = self._validate(gpts, dtype=int)
        self._sampling = self._validate(sampling, dtype=float)

        if (
            self._extent is not None
            and self._gpts is not None
            and self._sampling is not None
            and config.get("warnings.overspecified-grid")
            and not np.allclose(np.array(self._extent) / self._gpts, self._sampling)
        ):
            warnings.warn("Overspecified grid, the provided sampling is ignored")

        self._lock_extent = lock_extent
        self._lock_gpts = lock_gpts
        self._lock_sampling = lock_sampling
        self._gpts_is_default = gpts_is_default
        # Whether the gpts were taken from another grid in `match`, in which case
        # they are not something this grid asked for.
        self._gpts_adopted = False

        if self.extent is None:
            self._adjust_extent(self.gpts, self.sampling)

        if self.gpts is None:
            self._adjust_gpts(self.extent, self.sampling)

        if sampling is None or extent is not None:
            self._adjust_sampling(self.extent, self.gpts)

        self._cell = self._validate_cell(cell)

    def _validate_cell(self, cell):
        if cell is None:
            return None

        if self._dimensions != 2:
            raise ValueError("a non-orthogonal cell is only supported for 2D grids")

        cell = np.array(cell, dtype=float)
        if cell.shape != (2, 2):
            raise ValueError(f"cell must be a 2x2 array, got shape {cell.shape}")

        if self.extent is not None:
            lengths = np.linalg.norm(cell, axis=1)
            if not np.allclose(lengths, self.extent, rtol=1e-6):
                raise ValueError(
                    f"cell row lengths {tuple(lengths)} are inconsistent with the grid "
                    f"extent {self.extent}"
                )

        # store as a nested tuple so equality/copy behave (None vs ndarray is brittle)
        return tuple(map(tuple, cell))

    def _validate(
        self, value: Optional[T | Sequence[T]], dtype: Callable[[T], U]
    ) -> Optional[tuple[U, ...]]:
        if isinstance(value, (np.ndarray, list, tuple)):
            if len(value) != self.dimensions:
                raise RuntimeError(
                    f"Grid value length of {len(value)} != {self._dimensions}"
                )
            return tuple((map(dtype, value)))

        if isinstance(value, (int, float)):
            return (dtype(value),) * self.dimensions

        if value is None:
            return value

        raise RuntimeError(f"Invalid grid property ({value})")

    def __len__(self) -> int:
        return self.dimensions

    @property
    def endpoint(self) -> tuple[bool] | tuple[bool, bool] | tuple[bool, ...]:
        """Include the grid endpoint."""
        return self._endpoint

    @property
    def dimensions(self) -> int:
        """Number of dimensions represented by the grid."""
        return self._dimensions

    @property
    def extent(self) -> tuple[float, ...] | None:
        """Grid extent in each dimension [Å]."""
        return self._extent

    @extent.setter
    def extent(self, extent: float | Sequence[float] | None):
        rescaled_cell = None
        if extent is not None:
            if (
                self._lock_extent
                and self.extent is not None
                and not np.allclose(extent, self.extent)
            ):
                raise RuntimeError("Extent cannot be modified")

            validated_extent = self._validate(extent, dtype=float)

            if self._cell is not None and self.extent is not None:
                # Keep an already-set skewed cell consistent with a changed extent:
                # rescale each lattice-vector row to match its axis' new length,
                # preserving direction. Without this a cell's row lengths silently
                # desync from the grid's extent (previously only checked once, at
                # Grid construction, by _validate_cell) -- e.g. via Grid.match()
                # overwriting self.extent to match another grid's slightly different
                # extent.
                old_extent = np.array(self.extent, dtype=float)
                new_extent = np.array(validated_extent, dtype=float)
                cell_arr = np.array(self._cell, dtype=float)
                rescaled_cell = cell_arr * (new_extent / old_extent)[:, None]

            if self._lock_sampling or (self.gpts is None):
                self._adjust_gpts(validated_extent, self.sampling)
                self._adjust_sampling(validated_extent, self.gpts)
            elif self.gpts is not None:
                self._adjust_sampling(validated_extent, self.gpts)
        else:
            validated_extent = None

        self._extent = validated_extent

        if rescaled_cell is not None:
            self._cell = self._validate_cell(rescaled_cell)

    @property
    def gpts_is_default(self) -> bool:
        """Whether the gpts were chosen automatically and yield to an explicit grid."""
        return self._gpts_is_default

    def _clear_gpts_origin(self):
        self._gpts_is_default = False
        self._gpts_adopted = False

    @property
    def gpts(self) -> tuple[int, ...] | None:
        """Number of grid points in each dimension."""
        return self._gpts

    @gpts.setter
    def gpts(self, gpts: int | Sequence[int]):
        if self._lock_gpts:
            raise RuntimeError("Grid gpts cannot be modified")

        validated_gpts = self._validate(gpts, dtype=int)

        if self._lock_sampling:
            self._adjust_extent(validated_gpts, self.sampling)
        elif self.extent is not None:
            self._adjust_sampling(self.extent, validated_gpts)
        else:
            self._adjust_extent(validated_gpts, self.sampling)

        self._gpts = validated_gpts
        self._clear_gpts_origin()

    @property
    def sampling(self) -> tuple[float, ...] | None:
        """Grid sampling in each dimension [Å]."""
        return self._sampling

    @sampling.setter
    def sampling(self, sampling):
        if self._lock_sampling:
            raise RuntimeError("Sampling cannot be modified")

        sampling = self._validate(sampling, dtype=float)

        if self._lock_gpts:
            self._adjust_extent(self.gpts, sampling)
        elif self.extent is not None:
            self._adjust_gpts(self.extent, sampling)
        else:
            self._adjust_extent(self.gpts, sampling)

        if self.extent is None or self.gpts is None:
            self._sampling = sampling
        else:
            self._adjust_sampling(self.extent, self.gpts)

        self._clear_gpts_origin()

    @property
    def reciprocal_space_sampling(self) -> tuple[float, ...]:
        """Reciprocal-space sampling [1/Å]."""
        self.check_is_defined()
        assert (
            self.sampling is not None
            and self.gpts is not None
            and self.extent is not None
        )
        return tuple(1 / (n * d) for n, d in zip(self.gpts, self.sampling))

    @property
    def cell(self) -> np.ndarray | None:
        """Real-space cell (2x2, rows are the in-plane lattice vectors). ``None`` for
        an orthogonal (axis-aligned) grid."""
        if self._cell is None:
            return None
        return np.array(self._cell, dtype=float)

    @property
    def is_orthogonal(self) -> bool:
        """Whether the grid is orthogonal (axis-aligned)."""
        if self._cell is None:
            return True
        return bool(
            abs(self._cell[0][1]) < 1e-12 and abs(self._cell[1][0]) < 1e-12
        )

    def _effective_cell(self) -> np.ndarray:
        """The 2x2 cell, falling back to ``diag(extent)`` for an orthogonal grid."""
        if self._cell is not None:
            return np.array(self._cell, dtype=float)
        return np.diag(np.array(self._valid_extent, dtype=float))

    @property
    def reciprocal_metric(self) -> np.ndarray:
        """Reciprocal metric tensor ``M = (C C^T)^-1`` of the 2D cell ``C``, with
        ``M[i, j] = b_i . b_j`` [1/Å^2]. The squared length of the Fourier component
        with integer indices ``(h1, h2)`` is ``[h1 h2] M [h1 h2]^T``."""
        cell = self._effective_cell()
        return np.linalg.inv(cell @ cell.T)

    def k_squared(self, xp=np) -> np.ndarray:
        """Squared spatial frequency ``|g|^2`` of every Fourier component [1/Å^2].

        Uses the reciprocal metric for a skewed cell; for an orthogonal grid this is
        the sum of the squared per-axis spatial frequencies (identical to
        ``spatial_frequencies``)."""
        self.check_is_defined()
        xp = get_array_module(xp)
        gpts = self._valid_gpts
        dtype = get_dtype(complex=False)

        if self.is_orthogonal:
            freqs = spatial_frequencies(gpts, self._valid_sampling, xp=xp)
            k2 = xp.zeros(gpts, dtype=dtype)
            for i, k in enumerate(freqs):
                shape = [1] * len(gpts)
                shape[i] = -1
                k2 = k2 + xp.reshape(k, shape).astype(dtype) ** 2
            return k2

        metric = self.reciprocal_metric
        h1, h2 = _integer_frequencies(gpts, xp)
        h1, h2 = h1[:, None].astype(dtype), h2[None, :].astype(dtype)
        return (
            metric[0, 0] * h1**2
            + 2.0 * metric[0, 1] * h1 * h2
            + metric[1, 1] * h2**2
        ).astype(dtype)

    def k_components(self, xp=np) -> tuple[np.ndarray, np.ndarray]:
        """Physical reciprocal-space components ``(gx, gy)`` of every Fourier component
        [1/Å]. ``gx**2 + gy**2`` equals :meth:`k_squared`. Two-dimensional grids only."""
        self.check_is_defined()
        xp = get_array_module(xp)
        if self._dimensions != 2:
            raise ValueError("k_components is only defined for 2D grids")

        if self.is_orthogonal:
            return spatial_frequencies(
                self._valid_gpts, self._valid_sampling, return_grid=True, xp=xp
            )

        dtype = get_dtype(complex=False)
        reciprocal = reciprocal_cell(self._effective_cell())
        h1, h2 = _integer_frequencies(self._valid_gpts, xp)
        h1, h2 = h1[:, None].astype(dtype), h2[None, :].astype(dtype)
        gx = h1 * reciprocal[0, 0] + h2 * reciprocal[1, 0]
        gy = h1 * reciprocal[0, 1] + h2 * reciprocal[1, 1]
        return gx, gy

    def polar_spatial_frequencies(self, xp=np) -> tuple[np.ndarray, np.ndarray]:
        """Physical polar spatial frequencies ``(k, phi)`` [1/Å, rad] of every Fourier
        component. For a skewed cell these use the reciprocal metric; for an orthogonal
        grid this reduces exactly to :func:`polar_spatial_frequencies`. 2D grids only."""
        self.check_is_defined()
        xp = get_array_module(xp)
        if self.is_orthogonal:
            return polar_spatial_frequencies(
                self._valid_gpts, self._valid_sampling, xp=xp
            )
        gx, gy = self.k_components(xp=xp)
        k = xp.sqrt(gx**2 + gy**2)
        phi = xp.arctan2(gy, gx)
        return k, phi

    def _adjust_extent(
        self, gpts: tuple[int, ...] | None, sampling: tuple[float, ...] | None
    ):
        if gpts is not None and sampling is not None:
            self._extent = tuple(
                (n - 1) * d if e else n * d
                for n, d, e in zip(gpts, sampling, self._endpoint)
            )
            self._extent = self._validate(self._extent, float)

    def _adjust_gpts(
        self, extent: tuple[float, ...] | None, sampling: tuple[float, ...] | None
    ):
        if extent is not None and sampling is not None:
            self._gpts = tuple(
                max(safe_ceiling_int(r / d) + int(e), 1)
                for r, d, e in zip(extent, sampling, self._endpoint)
            )

            if self._fft_grid and _fast_fft_rounding_mode() == "always":
                from abtem.core.fft import next_fast_fft_size

                # Round upward only, so the realized sampling is never coarser
                # than requested. Endpoint grids are not periodic FFT grids and
                # keep the exact ceil-derived size.
                self._gpts = tuple(
                    n if e else next_fast_fft_size(n)
                    for n, e in zip(self._gpts, self._endpoint)
                )

    def _adjust_sampling(
        self, extent: tuple[float, ...] | None, gpts: tuple[int, ...] | None
    ):
        def _safe_divide(a: float, b: float) -> float:
            if b == 0.0:
                return 0.0
            else:
                return a / b

        if extent is not None and gpts is not None:
            self._sampling = tuple(
                _safe_divide(r, (n - 1)) if e else _safe_divide(r, n)
                for r, n, e in zip(extent, gpts, self._endpoint)
            )
            self._sampling = self._validate(self._sampling, float)

    def check_is_defined(self, raise_error: bool = True):
        """
        Raise error if the grid is not defined.
        """
        is_defined = True
        if self.extent is None:
            is_defined = False

        elif self.gpts is None:
            is_defined = False

        if raise_error and not is_defined:
            raise GridUndefinedError("grid is not defined")

        return is_defined

    def match(self, other: Grid | HasGrid2DMixin, check_match: bool = False):
        """
        Set the parameters of this grid to match another grid.

        Parameters
        ----------
        other : Grid object
            The grid that should be matched.
        check_match : bool
            If true check whether grids can match without overriding already defined
            grid parameters.

        A grid with locked gpts (built `Waves`, `PotentialArray`, `SMatrixArray`) is
        checked, not changed: it raises on a mismatch and is assigned only where its
        own value is undefined.

        If the gpts of the other grid are a default (see `gpts_is_default`), a grid
        with an explicit `gpts` or `sampling` of its own takes precedence: the other
        grid is changed to match it. Without one, this grid adopts the default.
        """
        # Whether this grid asked for particular gpts or sampling, as opposed to
        # having none (yet) or having taken them from a grid it was matched to
        # before, has to be read before the extent is matched below, since that
        # derives gpts from a sampling.
        explicit = (
            self.gpts is not None or self.sampling is not None
        ) and not self._gpts_adopted
        # A sampling without gpts: the gpts derived from it below are not
        # something this grid asked for, so a grid that yields may round them.
        sampling_only = explicit and self.gpts is None

        if check_match or self._lock_gpts:
            # the gpts of a locked grid are those of its data: a grid that differs
            # is refused, not matched, and one that agrees within tolerance is kept
            self.check_match(other)

        # if (self.extent is None) & (other.extent is None):
        #    raise RuntimeError('Grid extent cannot be inferred')

        if other.extent is None:
            other.extent = self.extent
        elif self.extent is None or (
            not self._lock_gpts
            and np.any(
                np.array(self.extent, np.float32) != np.array(other.extent, np.float32)
            )
        ):
            self.extent = other.extent

        # if (self.gpts is None) & (other.gpts is None):
        #    raise RuntimeError('Grid gpts cannot be inferred')

        if other.gpts is None:
            other.gpts = self.gpts
        elif self._yields_gpts_to(other, explicit=explicit):
            if np.any(self.gpts != other.gpts):
                # An object whose gpts are constrained (`CrystalPotential` takes
                # whole units) adopts the grid itself; this grid then follows the
                # gpts it settled on, which differ only for a sampling.
                adopt = getattr(other, "_adopt_explicit_grid", None)
                if adopt is None:
                    other.gpts = self.gpts
                else:
                    adopt(self.gpts, self.sampling if sampling_only else None)
                    if np.any(self.gpts != other.gpts):
                        self.gpts = other.gpts
        elif np.any(self.gpts != other.gpts):
            self.gpts = other.gpts

        if other.sampling is None:
            other.sampling = self.sampling
        elif self.sampling is None or (
            not self._lock_gpts
            and not np.allclose(
                np.array(self.sampling, np.float32),
                np.array(other.sampling, np.float32),
            )
        ):
            self.sampling = other.sampling

        # Propagate a non-orthogonal cell between matched grids. `lock_extent=True`
        # is set only on a built Potential's grid (see _FieldBuilder.__init__), so
        # it reliably marks the authoritative side: a locked grid's cell always
        # wins and is never overwritten, while the other (unlocked) side always
        # adopts it exactly -- including adopting None if the potential is
        # orthogonal. Without the exact-adoption half, a wave/probe re-matched to
        # a second, differently-shaped potential after a first multislice() call
        # would keep the first potential's stale cell (or, worse, silently
        # overwrite the second potential's own grid with it, corrupting an
        # unrelated, independently built Potential object as a side effect).
        other_grid = other if isinstance(other, Grid) else getattr(other, "grid", other)
        other_cell = getattr(other_grid, "_cell", None)
        if self._lock_extent and not other_grid._lock_extent:
            other_grid._cell = self._cell
        elif other_grid._lock_extent and not self._lock_extent:
            self._cell = other_cell
        elif other_cell is not None and self._cell is None:
            self._cell = other_cell
        elif other_cell is None and self._cell is not None:
            other_grid._cell = self._cell

        if not explicit and self.gpts is not None:
            self._gpts_adopted = True

    @staticmethod
    def _has_default_gpts(other: Grid | HasGrid2DMixin) -> bool:
        return bool(getattr(getattr(other, "grid", other), "gpts_is_default", False))

    def _yields_gpts_to(self, other: Grid | HasGrid2DMixin, explicit: bool) -> bool:
        """Whether the other grid should take the gpts of this one, not the reverse."""
        return explicit and self.gpts is not None and self._has_default_gpts(other)

    def check_match(self, other: Grid | HasGrid2DMixin):
        """
        Raise error if the grid of another object is different from this object.

        Parameters
        ----------
        other : Grid object
            The grid that should be checked.
        """

        if self.extent is not None and other.extent is not None:
            if not np.all(np.isclose(self.extent, other.extent)):
                raise RuntimeError(
                    f"Inconsistent grid extent ({self.extent} != {other.extent})"
                )

        # Default gpts yield to the gpts of this grid rather than conflict with them.
        if (
            self.gpts is not None
            and other.gpts is not None
            and not self._has_default_gpts(other)
        ):
            if not np.all(self.gpts == other.gpts):
                raise RuntimeError(
                    f"Inconsistent grid gpts ({self.gpts} != {other.gpts})"
                )

    def round_to_power(
        self, powers: Optional[int | list[int]] = None
    ) -> tuple[int, ...]:
        """
        Round the grid gpts up to a whole power of one of the given bases.

        Each gpts becomes ``base ** k`` for whichever base gives the smallest
        such value at or above it -- a *pure* power, not a product of several
        bases, so 2623 rounds to 4096 rather than to 2625. That is a much
        larger grid than fast FFTs actually require: see
        :meth:`round_to_fast_fft`, which rounds to the nearest length whose
        prime factors all lie in {2, 3, 5, 7} and is what "faster for arrays
        whose size factorizes into small primes" normally means.

        (For a handful of inputs that are already exact powers of 5 or 7 --
        125, 15625, 16807 -- floating-point ``log`` rounds the exponent up and
        the result overshoots to the next power.)

        Parameters
        ----------
        powers : int or list of int, optional
            The bases to consider. Default [2, 3, 5, 7].
        """
        if powers is None:
            powers = [2, 3, 5, 7]

        elif not isinstance(powers, Iterable):
            powers = [powers]

        powers = sorted(powers)

        assert self.gpts is not None

        gpts = tuple(
            int(min(power ** np.ceil(np.log(n) / np.log(power)) for power in powers))
            for n in self.gpts
        )

        self.gpts = gpts

        return gpts

    def round_to_fast_fft(self) -> tuple[int, ...]:
        """
        Round the grid gpts up to the nearest fast FFT lengths.

        Fast lengths factorize completely into the primes 2, 3, 5 and 7, for
        which FFT libraries (FFTW, pocketfft, MKL and cuFFT) ship optimized
        kernels; any other length falls back to a slower generic algorithm --
        on cuFFT the Bluestein algorithm, which additionally allocates a
        workspace of several times the transform size. Rounding is always
        upward, so the realized sampling is never coarser than before.

        Every gpts is rounded, including on an endpoint grid -- unlike the
        automatic rounding, which leaves endpoint grids alone because they are
        not periodic FFT grids.

        Automatic rounding is governed by the configuration option
        ``grid.round-to-fast-fft``: ``'auto'`` (the default) rounds the grids
        abTEM derives on its own, such as the grid of a ``Potential`` of atoms (also
        when a numeric sampling is its target);
        ``True`` additionally rounds gpts ``Grid`` derives from a numeric sampling;
        ``False`` disables it everywhere.

        Grids that are never Fourier transformed (``fft_grid=False``, e.g. the
        probe positions of a ``GridScan``) are returned unchanged: a fast
        length buys them nothing, and changing them would change what is
        simulated rather than how fast it runs.

        Returns
        -------
        tuple of int
            The rounded gpts.
        """
        from abtem.core.fft import next_fast_fft_size

        assert self.gpts is not None

        if not self._fft_grid:
            return self.gpts

        gpts = tuple(next_fast_fft_size(n) for n in self.gpts)

        self.gpts = gpts

        return gpts

    @property
    def _valid_extent(self) -> tuple[float, ...]:
        if self.extent is None:
            raise GridUndefinedError("Grid extent is not defined")
        return self.extent

    @property
    def _valid_gpts(self) -> tuple[int, ...]:
        if self.gpts is None:
            raise GridUndefinedError("Grid gpts is not defined")
        return self.gpts

    @property
    def _valid_sampling(self) -> tuple[float, ...]:
        if self.sampling is None:
            raise GridUndefinedError("Grid sampling is not defined")
        return self.sampling

    def spatial_frequencies(self):
        return spatial_frequencies(self.gpts, self.sampling, False)


# class HasGridMixin:
#     """
#     Mixin class for objects that have a Grid.
#     """

#     _grid: Grid

#     @property
#     def grid(self) -> Grid:
#         """Simulation grid."""
#         return self._grid

#     def match_grid(self, other: HasGridMixin, check_match: bool = False):
#         """Match the grid to another object with a Grid."""
#         self.grid.match(other, check_match=check_match)
#         return self

#     @property
#     def extent(self) -> tuple[float, ...] | None:
#         """Extent of grid for each dimension in Ångstrom."""
#         return self.grid.extent

#     @extent.setter
#     def extent(self, extent: tuple[float, ...] | None):
#         self.grid.extent = extent

#     @property
#     def gpts(self) -> tuple[int, ...] | None:
#         """Number of grid points for each dimension."""
#         return self.grid.gpts

#     @gpts.setter
#     def gpts(self, gpts: tuple[int, ...]):
#         self.grid.gpts = gpts

#     @property
#     def sampling(self) -> tuple[float, ...] | None:
#         """Grid sampling for each dimension in Ångstrom per grid point."""
#         return self.grid.sampling

#     @sampling.setter
#     def sampling(self, sampling: tuple[float, ...]):
#         self.grid.sampling = sampling

#     @property
#     def reciprocal_space_sampling(self) -> tuple[float, ...]:
#         """Reciprocal-space sampling in reciprocal Ångstrom."""
#         return self.grid.reciprocal_space_sampling


class HasGrid2DMixin:
    _grid: Grid

    def match_grid(self, other: HasGrid2DMixin, check_match: bool = False):
        """
        Match the grid to another object with a Grid.

        A grid with locked gpts (built `Waves`, `PotentialArray`, `SMatrixArray`) is
        checked, not changed, and raises on a mismatch.
        """
        self.grid.match(other, check_match=check_match)
        return self

    @property
    def grid(self) -> Grid:
        """Simulation grid."""
        return self._grid

    @property
    def extent(self) -> tuple[float, float] | None:
        """Extent of grid for each dimension in Ångstrom."""
        extent = self.grid.extent
        if extent is not None:
            assert len(extent) == 2
        return extent

    @extent.setter
    def extent(self, extent: tuple[float, float] | None):
        self.grid.extent = extent

    @property
    def _valid_extent(self) -> tuple[float, float]:
        if self.extent is None:
            raise GridUndefinedError("Grid extent is not defined")
        return self.extent

    @property
    def gpts(self) -> tuple[int, int] | None:
        """Number of grid points for each dimension."""
        gpts = self.grid.gpts
        if gpts is not None:
            assert len(gpts) == 2
        return gpts

    @gpts.setter
    def gpts(self, gpts: tuple[int, int]):
        self.grid.gpts = gpts

    @property
    def _valid_gpts(self) -> tuple[int, int]:
        if self.gpts is None:
            raise GridUndefinedError("Grid gpts is not defined")
        return self.gpts

    @property
    def sampling(self) -> tuple[float, float] | None:
        """Grid sampling for each dimension in Ångstrom per grid point."""
        sampling = self.grid.sampling
        if sampling is not None:
            assert len(sampling) == 2
        return sampling

    @sampling.setter
    def sampling(self, sampling: tuple[float, float]):
        self.grid.sampling = sampling

    @property
    def _valid_sampling(self) -> tuple[float, float]:
        if self.sampling is None:
            raise GridUndefinedError("Grid sampling is not defined")
        return self.sampling

    @property
    def reciprocal_space_sampling(self) -> tuple[float, float]:
        """Reciprocal-space sampling in reciprocal Ångstrom."""
        k = self.grid.reciprocal_space_sampling
        assert len(k) == 2
        return k

    @property
    def cell(self) -> np.ndarray | None:
        """Real-space cell (2x2, rows are the in-plane lattice vectors), or ``None``
        for an orthogonal (axis-aligned) grid."""
        return self.grid.cell


def _integer_frequencies(gpts: tuple[int, int], xp=np):
    """Wrapped integer Fourier indices ``(h1, h2)`` matching ``fft2`` order.

    ``rint(n * fftfreq(n))`` reproduces ``[0, 1, ..., n//2-1, -n//2, ..., -1]`` exactly
    (rounding avoids a 94.999...->94 truncation at high frequencies)."""
    n1, n2 = gpts
    h1 = xp.rint(n1 * xp.fft.fftfreq(n1))
    h2 = xp.rint(n2 * xp.fft.fftfreq(n2))
    return h1, h2


def reciprocal_cell(cell: np.ndarray) -> np.ndarray:
    """Reciprocal-lattice basis of a 2x2 real-space cell: rows ``b1, b2`` such that
    ``a_i . b_j = delta_ij``. A reciprocal-space Fourier component with integer
    indices ``(h1, h2)`` sits at physical position ``h1 * b1 + h2 * b2``."""
    return np.linalg.inv(np.asarray(cell, dtype=float)).T


def spatial_frequencies(
    gpts: tuple[int, ...],
    sampling: tuple[float, ...],
    return_grid: bool = False,
    xp: ModuleType | np.ndarray | da.core.Array | str | None = np,
):
    """
    Return the spatial frequencies of a grid.

    Parameters
    ----------
    gpts : tuple of int
        Number of grid points.
    sampling : tuple of float
        Sampling of the grid [Å].
    return_grid : bool
        If True, return the grid as a single meshgrid array.
    xp : module
        Array module to use, options are numpy or cupy. Default is numpy.

    Returns
    -------
    spatial_frequencies : tuple of numpy.ndarray
        Tuple of spatial frequencies in each dimension.
    spatial_frequencies_grid : numpy.ndarray
        If return_grid is True, the spatial frequencies as a single meshgrid array.
    """
    dtype = get_dtype(complex=False)

    xp = get_array_module(xp)

    out = tuple(xp.fft.fftfreq(n, d).astype(dtype) for n, d in zip(gpts, sampling))

    if return_grid:
        return xp.meshgrid(*out, indexing="ij")
    else:
        return out


def real_space_grid(gpts, extent, xp=np):
    out = tuple(xp.linspace(0, L, n, endpoint=False) for n, L in zip(gpts, extent))
    return xp.meshgrid(*out, indexing="ij")


def polar_spatial_frequencies(
    gpts: tuple[int, ...],
    sampling: tuple[float, ...],
    xp: ModuleType | np.ndarray | da.core.Array | str | None = np,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Return the polar spatial frequencies of a grid.

    Parameters
    ----------
    gpts : tuple of int
        Number of grid points.
    sampling : tuple of float
        Sampling of the potential [1 / Å].
    xp : module
        Array module to use, options are numpy or cupy. Default is numpy.

    Returns
    -------
    k_and_phi : tuple of numpy.ndarray
        Tuple of spatial frequencies in polar coordinates. First element is the radial
        frequency and the second element is the azimuthal angle.
    """
    xp = get_array_module(xp)
    kx, ky = spatial_frequencies(
        gpts, sampling, False, device_name_from_array_module(xp)
    )
    k = xp.sqrt(kx[:, None] ** 2 + ky[None] ** 2)
    phi = xp.arctan2(ky[None], kx[:, None])
    return k, phi


def coordinate_grid(
    extent: tuple[float, ...],
    gpts: tuple[int, ...],
    origin: tuple[float, ...],
    endpoint: bool = True,
) -> tuple[np.ndarray, ...]:
    coordinates = [
        np.linspace(0, r, n, endpoint=endpoint) - o
        for r, n, o in zip(extent, gpts, origin)
    ]
    return np.meshgrid(*coordinates, indexing="ij")


def disk_meshgrid(r: int) -> np.ndarray:
    """
    Return all indices inside a disk with a given radius.

    Parameters
    ----------
    r : int
        Radius of disc in pixels.

    Returns
    -------
    disc_indices : numpy.ndarray
    """
    cols = np.zeros((2 * r + 1, 2 * r + 1)).astype(np.int32)
    cols[:] = np.linspace(0, 2 * r, 2 * r + 1) - r
    rows = cols.T
    inside = (rows**2 + cols**2) <= r**2
    return np.array((rows[inside], cols[inside])).T


def disk_meshgrid_iter(r: int, chunk_size: int = 2_000_000):
    """Yield chunks of disk indices without building the full (2r+1)² array.

    For large radii the standard :func:`disk_meshgrid` allocates two
    ``(2r+1, 2r+1)`` intermediate arrays on the CPU and a single output
    that can each be many gigabytes.  This generator builds the result
    row-by-row and yields it in manageable chunks of at most
    *chunk_size* ``(row, col)`` pairs.

    Parameters
    ----------
    r : int
        Disk radius in pixels.
    chunk_size : int, optional
        Maximum number of ``(row, col)`` pairs per yielded chunk.

    Yields
    ------
    numpy.ndarray
        ``(N, 2)`` int32 array of ``(row_offset, col_offset)`` pairs
        where ``row_offset² + col_offset² <= r²``.
    """
    import math as _math

    r_sq = r * r
    buffer: list[np.ndarray] = []
    buffer_count = 0

    for row in range(-r, r + 1):
        max_col = _math.isqrt(r_sq - row * row)
        n_cols = 2 * max_col + 1
        cols = np.arange(-max_col, max_col + 1, dtype=np.int32)
        rows = np.full(n_cols, row, dtype=np.int32)
        buffer.append(np.stack((rows, cols), axis=1))
        buffer_count += n_cols

        if buffer_count >= chunk_size:
            yield np.concatenate(buffer)
            buffer = []
            buffer_count = 0

    if buffer:
        yield np.concatenate(buffer)
