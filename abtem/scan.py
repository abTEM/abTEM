"""Module for describing different types of scans."""

from __future__ import annotations

import itertools
from abc import abstractmethod
from typing import TYPE_CHECKING, Optional, Sequence, Tuple, Union

import dask.array as da
import numpy as np
from ase import Atom, Atoms
from matplotlib.axes import Axes
from matplotlib.patches import Rectangle

from abtem.array import ArrayObject
from abtem.atoms import is_cell_orthogonal
from abtem.core.axes import AxisMetadata, PositionsAxis, ScanAxis
from abtem.core.backend import get_array_module, validate_device
from abtem.core.chunks import validate_chunks
from abtem.core.ensemble import _wrap_with_array, unpack_blockwise_args
from abtem.core.fft import fft_shift_kernel
from abtem.core.grid import Grid, HasGrid2DMixin, validate_gpts
from abtem.core.utils import get_dtype, itemset, safe_ceiling_int
from abtem.potentials.iam import BasePotential, validate_potential
from abtem.transfer import _raise_if_parallel_beam, nyquist_sampling
from abtem.transform import ReciprocalSpaceMultiplication
from abtem.visualize.visualizations import Visualization

if TYPE_CHECKING:
    from abtem.prism.s_matrix import BaseSMatrix
    from abtem.waves import Probe, Waves


ScanWithSampling = Union["LineScan", "GridScan"]


def _validate_scan_gpts(gpts: int | Sequence[int] | None) -> None:
    """Raise a ``ValueError`` for a number of scan positions below 1."""
    if gpts is not None:
        validate_gpts(np.atleast_1d(gpts))


def validate_scan(
    scan: Optional[Sequence | np.ndarray | BaseScan], probe: Probe | None = None
) -> BaseScan:
    """
    Validate that the input is a valid scan or a sequence of valid scan positions.

    Parameters
    ----------
    scan : Sequence or numpy.ndarray or BaseScan
        The scan or scan positions to validate. If None, a scan with a single position
        at (0, 0) is returned.
    probe : Probe or None
        If given the scan is matched to the extent of the probe.

    Returns
    -------
    validated_scan : BaseScan
        The validated scan object.
    """
    if not isinstance(scan, BaseScan) and scan is not None:
        scan = np.array(scan)

        if (
            (len(scan.shape) == 1 and not len(scan) == 2)
            or (len(scan.shape) == 2 and not scan.shape[1] == 2)
            or len(scan.shape) > 2
        ):
            raise ValueError(
                "scan must be a 1D sequence of length 2, a Nx2 array or a BaseScan"
            )

    validated_scan: BaseScan
    if scan is None and probe is None:
        validated_scan = CustomScan(np.zeros((1, 2)), squeeze=True)
    elif scan is None:
        validated_scan = CustomScan(np.zeros((0, 2)), squeeze=True)
    elif not isinstance(scan, BaseScan):
        validated_scan = CustomScan(scan, squeeze=True)
    else:
        validated_scan = scan

    if probe is not None:
        validated_scan = validated_scan.copy()
        validated_scan.match_probe(probe)

    return validated_scan


def _validate_scan_sampling(scan: ScanWithSampling, probe: Probe | BaseSMatrix):
    if scan.sampling is None:
        if not hasattr(probe, "semiangle_cutoff"):
            raise ValueError()

        if hasattr(probe, "dummy_probes"):
            probe = probe.dummy_probes()

        semiangle_cutoff = probe.aperture._max_semiangle_cutoff

        _raise_if_parallel_beam(
            semiangle_cutoff,
            "The default scan sampling (the probe's Nyquist sampling)",
            "Give the scan an explicit `sampling` or `gpts`. A parallel beam is "
            "translation invariant, so a single position (`gpts=1`) gives the whole "
            "result.",
        )
        scan.sampling = nyquist_sampling(semiangle_cutoff, probe._valid_energy)


class BaseScan(ReciprocalSpaceMultiplication):
    """Abstract class to describe scans."""

    def __len__(self) -> int:
        return self.num_positions

    @property
    def num_positions(self) -> int:
        """Number of probe positions in the scan."""
        return len(self.get_positions())

    @property
    @abstractmethod
    def shape(self) -> tuple[int, ...]:
        """The shape the scan."""
        pass

    @property
    def ensemble_shape(self) -> tuple[int, ...]:
        return self.shape

    @property
    def _default_ensemble_chunks(self):
        return ("auto",) * len(self.ensemble_shape)

    @abstractmethod
    def get_positions(self, *args, **kwargs) -> np.ndarray:
        """Get the scan positions as numpy array."""

    def _get_weights(self):
        """Weights of the positions, or None for an unweighted scan."""

        return None

    @abstractmethod
    def match_probe(self, probe: Probe | BaseSMatrix):
        """Match the scan to a probe or s-matrix."""

    @property
    @abstractmethod
    def limits(self):
        """Lower left and upper right corner of the bounding box containing all
        positions in the scan."""

    @abstractmethod
    def _sort_into_extents(
        self,
        extents: tuple[
            tuple[tuple[float, float], ...], tuple[tuple[float, float], ...]
        ],
    ):
        pass

    def _evaluate_kernel(self, waves: Waves) -> np.ndarray:
        """
        Evaluate the array to be multiplied with the waves in reciprocal space.

        Parameters
        ----------
        waves : Waves, optional
            If given, the array will be evaluated to match the provided waves.

        Returns
        -------
        kernel : numpy.ndarray or dask.array.Array
        """
        device = validate_device(waves.device)
        xp = get_array_module(device)

        waves.grid.check_is_defined()

        positions = self.get_positions()
        if len(positions) == 0:
            return xp.ones(waves.gpts, dtype=get_dtype(complex=False))

        cell = waves.grid.cell
        if cell is None:
            positions = xp.asarray(positions) / xp.asarray(waves.sampling)
        else:
            # skewed grid: a Cartesian scan position maps to fractional grid coordinates
            # via inv(cell) (the same mapping as atom placement), so the Fourier-shift
            # phase exp(-2 pi i k . r) lands the probe at the right physical position.
            inverse_cell = xp.asarray(np.linalg.inv(np.asarray(cell, dtype=float)))
            positions = (xp.asarray(positions) @ inverse_cell) * xp.asarray(
                waves._valid_gpts
            )
        positions = positions.astype(get_dtype(complex=False))

        kernel = fft_shift_kernel(positions, shape=waves._valid_gpts)

        weights = self._get_weights()
        if weights is not None:
            kernel *= weights[..., None, None]

        return kernel


#
# class SourceDistribution(BaseScan):
#     """
#     Distribution of electron source offsets.
#
#     Parameters
#     ----------
#     distribution : 2D :class:`.BaseDistribution`
#         Distribution describing the positions and weights of the source offsets.
#     """
#
#     def __init__(self, distribution: BaseDistribution):
#         self._distribution = distribution
#
#     @property
#     def shape(self):
#         return self._distribution.shape
#
#     def get_positions(self):
#         xi = [factor.values for factor in self._distribution.factors]
#         return np.stack(np.meshgrid(*xi, indexing="ij"), axis=-1)
#
#     def _get_weights(self):
#         return self._distribution.weights
#
#     @property
#     def ensemble_axes_metadata(self):
#         return [PositionsAxis()] * len(self.shape)
#
#     def ensemble_blocks(self, chunks=None):
#         if chunks is None:
#             chunks = self._default_ensemble_chunks
#
#         chunks = validate_chunks(self.ensemble_shape, chunks, limit=None)
#
#         blocks = ()
#         for parameter, n in zip(self._distribution.factors, chunks):
#             blocks += (parameter.divide(n, lazy=True),)
#
#         return blocks
#
#     def ensemble_partial(self):
#         def distribution(*args):
#             factors = [arg.item() for arg in args]
#             dist = SourceDistribution(AxisAlignedDistributionND(factors))
#             arr = np.empty((1,) * len(args), dtype=object)
#             arr.itemset(dist)
#             return arr
#
#         return distribution
#
#     @property
#     def limits(self):
#         pass


class CustomScan(BaseScan):
    """
    Custom scan based on explicit 2D probe positions.

    Parameters
    ----------
    positions : numpy.ndarray, optional
        Scan positions [Å]. Anything that can be converted to a ndarray of shape (n, 2)
        is accepted. Default is (0., 0.).
    """

    def __init__(
        self, positions: np.ndarray | Sequence = (0.0, 0.0), squeeze: bool = False
    ):
        positions = np.array(positions, dtype=get_dtype(complex=False))

        if len(positions.shape) == 1:
            positions = positions[None]

        self._positions = positions
        self._squeeze = squeeze

        super().__init__()

    def match_probe(self, probe: Probe | BaseSMatrix):
        """
        Sets the positions to a single position in the center of the probe extent.

        Parameters
        ----------
        probe : Probe or BaseSMatrix
            The matched probe or s-matrix.
        """
        if len(self.positions) == 0:
            probe.grid.check_is_defined()
            self._positions = (
                np.array(probe.extent, dtype=get_dtype(complex=False))[None] / 2.0
            )

    @property
    def ensemble_axes_metadata(self):
        if len(self.positions) == 0:
            return []

        return [
            PositionsAxis(
                values=tuple(
                    (float(position[0]), float(position[1]))
                    for position in self.positions
                ),
                _squeeze=self._squeeze,
            )
        ]

    @staticmethod
    def _from_partitioned_args_func(*args, **kwargs):
        scan = unpack_blockwise_args(args)
        positions = scan[0]["positions"]
        new_scan = CustomScan(positions, **kwargs)
        new_scan = _wrap_with_array(new_scan, 1)
        return new_scan

    def _from_partitioned_args(self):
        if len(self.positions) == 0:
            return lambda *args, **kwargs: _wrap_with_array(self)
        return self._from_partitioned_args_func

    def _partition_args(self, chunks=None, lazy: bool = True):
        if len(self.positions) == 0:
            return ()

        chunks = self._validate_ensemble_chunks(chunks)
        cumchunks = tuple(np.cumsum(chunks[0]))
        positions = np.empty(len(chunks[0]), dtype=object)
        for i, (start_chunk, chunk) in enumerate(zip((0,) + cumchunks, chunks[0])):
            itemset(
                positions,
                i,
                {"positions": self._positions[start_chunk : start_chunk + chunk]},
            )

        if lazy:
            positions = da.from_array(positions, chunks=1)

        return (positions,)

    def _sort_into_extents(self, extents):
        new_positions = np.zeros_like(self.positions)
        chunks = ()
        start = 0
        for x_extents, y_extents in itertools.product(*extents):
            mask = (
                (self.positions[:, 0] >= x_extents[0])
                * (self.positions[:, 0] < x_extents[1])
                * (self.positions[:, 1] >= y_extents[0])
                * (self.positions[:, 1] < y_extents[1])
            )

            n = int(np.sum(mask))
            chunks += (n,)
            stop = start + n
            new_positions[start:stop] = self.positions[mask]
            start = stop

        assert sum(chunks) == len(self)
        return CustomScan(new_positions), (chunks,)

    @property
    def shape(self):
        if len(self.positions) == 0:
            return ()
        return self.positions.shape[:-1]

    @property
    def positions(self):
        """Scan positions [Å]."""
        return self._positions

    @property
    def limits(self):
        return [
            (np.min(self.positions[:, 0]), np.min(self.positions[:, 1])),
            (np.max(self.positions[:, 0]), np.max(self.positions[:, 1])),
        ]

    def get_positions(self) -> np.ndarray:
        return self._positions

    def add_to_plot(self, ax, **kwargs):
        """
        Add a visualization of the scan positions to a matplotlib plot.

        Parameters
        ----------
        ax : matplotlib Axes or Visualization
            The axes of the matplotlib plot the visualization should be added to.
        kwargs :
            Additional options for matplotlib.pyplot.scatter as keyword arguments.
        """
        if isinstance(ax, Visualization):
            for ax in np.array(ax.axes).ravel():
                self.add_to_plot(ax, **kwargs)
            return

        kwargs.setdefault("color", "r")
        kwargs.setdefault("s", 10)
        return ax.scatter(self.positions[:, 0], self.positions[:, 1], **kwargs)


def validate_coordinate(
    coordinate: float | tuple[float, float] | Atom | None,
    potential: BasePotential | Atoms | None = None,
    fractional: bool = False,
) -> tuple[float, float] | None:
    if isinstance(coordinate, Atom):
        if fractional:
            raise ValueError()
        coordinate = coordinate.x, coordinate.y
    elif isinstance(coordinate, (int, float)):
        coordinate = (float(coordinate), float(coordinate))
    elif isinstance(coordinate, (tuple, list, np.ndarray)):
        assert len(coordinate) == 2
        coordinate = (float(coordinate[0]), float(coordinate[1]))
    elif coordinate is None:
        return None
    else:
        raise ValueError(
            f"coordinate must be a float or a tuple of two floats, got {coordinate}"
        )

    if fractional and potential is None:
        raise ValueError("provide potential for fractional coordinates")
    elif fractional and potential is not None:
        potential = validate_potential(potential)

        cell = None
        if isinstance(potential, BasePotential):
            extent = potential._valid_extent
            cell = potential.cell
        else:
            assert potential is not None
            extent = potential

        if cell is not None and not is_cell_orthogonal(
            np.asarray(cell, dtype=float)
        ):
            # A plain per-axis extent scaling (below) assumes an orthogonal grid;
            # for a non-orthogonal (skewed) cell it silently lands on the wrong
            # physical location. Convert fractional (u, v) -> Cartesian (x, y) via
            # the true cell instead (rows are the lattice vectors, so Cartesian =
            # fractional @ cell).
            cell_arr = np.asarray(cell, dtype=float)
            coordinate = tuple(np.asarray(coordinate, dtype=float) @ cell_arr)
        else:
            coordinate = (
                extent[0] * coordinate[0],
                extent[1] * coordinate[1],
            )

    return coordinate


class LineScan(BaseScan):
    """
    A scan along a straight line.

    Parameters
    ----------
    start : two float or Atom, optional
        Start point of the scan [Å]. May be given as fractional coordinate if
        `fractional=True`. Default is (0., 0.).
    end : two float or Atom, optional
        End point of the scan [Å]. May be given as fractional coordinate if
        `fractional=True`.
        Default is None, the scan end point will match the extent of the potential.
    gpts : int, optional
        Number of scan positions. Default is None. Provide one of gpts or sampling.
    sampling : float, optional
        Sampling rate of scan positions [Å]. Provide one of gpts or sampling.
        The number of positions is rounded up to fit the line, so the actual
        sampling is at most the requested one. With `endpoint=True` the number
        includes the end point.
        If not provided the sampling will match the Nyquist sampling of the Probe
        in a multislice simulation, which requires a positive semiangle cutoff.
    endpoint : bool, optional
        If True, end is the last position. Otherwise, it is not included.
        Default is True.
    fractional : bool, optional
        If True, use fractional coordinates with respect to the given potential for
        `start` and `end`.
    potential : BasePotential or Atoms, optional
        Potential defining the grid with respect to which the fractional coordinates
        should be given.
    """

    def __init__(
        self,
        start: tuple[float, float] | Atom = (0.0, 0.0),
        end: tuple[float, float] | Atom | None = None,
        gpts: int | None = None,
        sampling: float | None = None,
        endpoint: bool = True,
        fractional: bool = False,
        potential: BasePotential | Atoms | None = None,
    ):
        _validate_scan_gpts(gpts)
        self._gpts = gpts
        self._sampling = sampling

        self._start = validate_coordinate(start, potential, fractional)
        self._end = validate_coordinate(end, potential, fractional)

        self._endpoint = endpoint
        self._adjust_gpts()
        self._adjust_sampling()

        super().__init__()

    @property
    def direction(self):
        """Normal vector pointing from `start` to `end`. A line of zero length has
        no direction of its own and points along `x`, the default angle of
        `at_position`, so that `angle` is 0 and `add_margin` extends it along
        `x`."""
        direction = np.array(self.end, dtype=float) - np.array(self.start, dtype=float)
        length = np.linalg.norm(direction)
        if length == 0.0:
            return np.array([1.0, 0.0])
        return direction / length

    @property
    def angle(self):
        """Angle of the line from `start` to `end` and the `x`-axis [deg.]."""
        direction = self.direction
        return np.rad2deg(np.arctan2(direction[1], direction[0]))

    def add_margin(self, margin: float | tuple[float, float]):
        """
        Extend the line scan by adding a margin to the start and end of the line scan.

        Parameters
        ----------
        margin : float or tuple of float
            The margin added to the start and end of the linescan [Å]. If float the same
            margin is added.
        """
        if np.isscalar(margin):
            validated_margin = (margin, margin)
        elif isinstance(margin, tuple):
            assert len(margin) == 2
            validated_margin = margin
        else:
            raise ValueError("margin must be a float or a tuple of two floats")

        direction = self.direction

        self.start = tuple(np.array(self.start) - direction * validated_margin[0])
        self.end = tuple(np.array(self.end) + direction * validated_margin[1])
        return self

    @classmethod
    def at_position(
        cls,
        center: tuple[float, float] | Atom,
        extent: float = 1.0,
        angle: float = 0.0,
        gpts: int | None = None,
        sampling: float | None = None,
        endpoint: bool = True,
    ):
        """
        Make a line scan centered at a given position.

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
            Sampling of grid points along the line [Å]. The number of positions is
            rounded up to fit the line, so the actual sampling is at most the
            requested one. With `endpoint=True` the number includes the end point.
        endpoint : bool
            Sets whether the ending position is included or not.

        Returns
        -------
        line_scan : LineScan
        """

        if isinstance(center, Atom):
            center = (center.x, center.y)

        direction = np.array((np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))))

        start = (
            center[0] - extent / 2 * direction[0],
            center[1] - extent / 2 * direction[1],
        )
        end = (
            center[0] + extent / 2 * direction[0],
            center[1] + extent / 2 * direction[1],
        )

        return cls(
            start=start, end=end, gpts=gpts, sampling=sampling, endpoint=endpoint
        )

    def match_probe(self, probe: Probe | BaseSMatrix):
        """
        Sets sampling to the Nyquist frequency. If the start and end point of the scan
        is not given, set them to the lower and upper left corners of the probe extent.

        Parameters
        ----------
        probe : Probe or BaseSMatrix
            The matched probe or s-matrix.
        """
        if self.start is None:
            self.start = (0.0, 0.0)

        if self.end is None and probe.extent is not None:
            self.end = (0.0, probe.extent[1])

        _validate_scan_sampling(self, probe)

    @property
    def extent(self) -> float | None:
        """Grid extent [Å]."""
        if self._start is None or self._end is None:
            return None

        difference = np.array(self._end) - np.array(self._start)
        extent = np.linalg.norm(difference)
        assert isinstance(extent, (float | type(None)))
        return extent

    def _adjust_gpts(self):
        if self.extent is None or self.sampling is None:
            return

        if self.sampling == 0.0:
            # A zero-length line given only `gpts` has the sampling 0, which
            # cannot give a number of positions once the line is lengthened: keep
            # `gpts` and derive the sampling from the new extent instead.
            self._adjust_sampling()
            return

        self._gpts = max(
            safe_ceiling_int(self.extent / self.sampling) + int(self.endpoint), 1
        )

        self._adjust_sampling()

    def _adjust_sampling(self):
        if self.extent is None or self.gpts is None:
            return

        if self.extent == 0.0:
            # The positions of a zero-length line coincide, so they have no
            # spacing of their own: a requested sampling is kept, which also lets
            # `add_margin` or a new `start` or `end` lengthen the line at that
            # sampling. With only `gpts` given it is 0.
            if not self._sampling:
                self._sampling = 0.0
            return

        if self.endpoint and self.gpts > 1:
            self._sampling = self.extent / (self.gpts - 1)
        else:
            self._sampling = self.extent / self.gpts

    @property
    def endpoint(self) -> bool:
        """True if the scan endpoint is the last position. Otherwise, the endpoint is
        not included."""
        return self._endpoint

    @property
    def limits(
        self,
    ) -> Tuple[Optional[Tuple[float, float]], Optional[Tuple[float, float]]]:
        return self.start, self.end

    @property
    def gpts(self) -> int | None:
        """Number of grid points."""
        return self._gpts

    @gpts.setter
    def gpts(self, gpts: int):
        _validate_scan_gpts(gpts)
        self._gpts = gpts
        self._adjust_sampling()

    @property
    def sampling(self) -> float | None:
        """Grid sampling [Å]."""
        return self._sampling

    @sampling.setter
    def sampling(self, sampling: float):
        self._sampling = sampling
        self._adjust_gpts()

    @property
    def shape(self) -> tuple[int]:
        if self.gpts is None:
            raise RuntimeError("gpts is not defined")
        return (self.gpts,)

    @property
    def metadata(self):
        return {"start": self.start, "end": self.end}

    @property
    def start(self) -> tuple[float, float] | None:
        """
        Start point of the scan [Å].
        """
        return self._start

    @start.setter
    def start(self, start: tuple[float, float]):
        if start is not None:
            start = (float(start[0]), float(start[1]))

        self._start = start
        self._adjust_gpts()

    @property
    def end(self) -> tuple[float, float] | None:
        """
        End point of the scan [Å].
        """
        return self._end

    @end.setter
    def end(self, end: tuple[float, float]):
        if end is not None:
            end = (float(end[0]), float(end[1]))
        self._end = end
        self._adjust_gpts()

    @property
    def ensemble_axes_metadata(self) -> list[AxisMetadata]:
        assert self.sampling is not None
        return [
            ScanAxis(
                label="r",
                sampling=self.sampling,
                offset=0.0,
                units="Å",
                endpoint=self.endpoint,
            )
        ]

    @property
    def ensemble_shape(self):
        return self.shape

    def _out_ensemble_shape(self, array_object: ArrayObject) -> tuple[tuple[int, ...]]:
        return (self.ensemble_shape + array_object.ensemble_shape,)

    # def _out_ensemble_axes_metadata(
    #    self, array_object: ArrayObject | ArrayObjectSubclass, index: int = 0
    # ) -> list[AxisMetadata] | tuple[list[AxisMetadata], ...]:
    #    ensemble_axes_metadata = self.ensemble_axes_metadata
    #    #
    #    if len(_scan_axes(array_object)) > 0:
    #        for axis in ensemble_axes_metadata:
    #            axis._main = False
    #
    #    return [*ensemble_axes_metadata, *array_object.ensemble_axes_metadata]

    @property
    def _default_ensemble_chunks(self):
        return ("auto",)

    def _sort_into_extents(self, extents):
        raise NotImplementedError

    @staticmethod
    def _from_partitioned_args_func(*args):
        args = unpack_blockwise_args(args)
        line_scan = args[0]
        return _wrap_with_array(line_scan)

    def _from_partitioned_args(self):
        return self._from_partitioned_args_func

    def _partition_args(self, chunks=None, lazy: bool = True):
        if chunks is None:
            chunks = self._default_ensemble_chunks

        chunks = validate_chunks(self.ensemble_shape, chunks)

        direction = np.array(self.end) - np.array(self.start)
        length = np.linalg.norm(direction)
        if length > 0:
            direction = direction / length

        cumchunks = tuple(np.cumsum(chunks[0]))

        blocks = []
        for i, (start_chunk, chunk) in enumerate(zip((0,) + cumchunks, chunks[0])):
            start = np.array(self.start) + start_chunk * self.sampling * direction

            end = start + self.sampling * chunk * direction

            block = _wrap_with_array(
                LineScan(start=start, end=end, gpts=chunk, endpoint=False)
            )

            if lazy:
                block = da.from_array(block, chunks=1)

            blocks.append(block)

        if lazy:
            blocks = da.concatenate(blocks)
        else:
            blocks = np.concatenate(blocks)

        return (blocks,)

    def get_positions(
        self,
        chunks: int | None = None,
        lazy: bool = False,
        dtype: type | np.dtype | None = None,
    ) -> np.ndarray:
        """
        Get the positions of the scan as an array of shape (gpts, 2) [Å].

        Parameters
        ----------
        dtype : dtype, optional
            The data type of the positions. By default, the real data type of the
            configured precision.
        """
        if self.gpts is None:
            raise RuntimeError("gpts is not defined")

        if self.start is None or self.end is None:
            raise RuntimeError("start and end is not defined")

        if dtype is None:
            dtype = get_dtype(complex=False)

        x = np.linspace(
            self.start[0],
            self.end[0],
            self.gpts,
            endpoint=self.endpoint,
            dtype=dtype,
        )
        y = np.linspace(
            self.start[1],
            self.end[1],
            self.gpts,
            endpoint=self.endpoint,
            dtype=dtype,
        )
        return np.stack((np.reshape(x, (-1,)), np.reshape(y, (-1,))), axis=1)

    def add_to_plot(self, ax, width: float = 0.0, **kwargs):
        """
        Add a visualization of a scan line to a matplotlib plot.

        Parameters
        ----------
        ax : matplotlib Axes or Visualization
            The axes of the matplotlib plot the visualization should be added to.
        width : float, optional
            Width of line [Å].
        kwargs :
            Additional options for matplotlib.pyplot.plot as keyword arguments.
        """
        if isinstance(ax, Visualization):
            for ax in np.array(ax.axes).ravel():
                self.add_to_plot(ax, width=width, **kwargs)
            return

        if self.start is None or self.end is None:
            raise RuntimeError(
                "start or end is not defined, pass explicit 'start' and 'end' "
                "when creating the LineScan"
            )

        if width:
            # Rectangle's xy is a corner, so shift it back by half the width
            # along the perpendicular: the band is then centred on the line,
            # matching the region interpolate_line averages over.
            direction = self.direction
            perpendicular = np.array([-direction[1], direction[0]])
            anchor = np.array(self.start) - perpendicular * width / 2
            rect = Rectangle(anchor, self.extent, width, angle=self.angle, **kwargs)
            ax.add_patch(rect)
            return rect
        else:
            return ax.plot(
                [self.start[0], self.end[0]], [self.start[1], self.end[1]], **kwargs
            )

    def add_to_axes(self, *args, **kwargs):
        """Deprecated: use :meth:`add_to_plot` instead."""
        return self.add_to_plot(*args, **kwargs)


class GridScan(HasGrid2DMixin, BaseScan):
    """
    A scan over a regular grid for calculating scanning transmission electron
    microscopy.

    Parameters
    ----------
    start : two float or Atom, optional
        Start corner of the scan [Å]. May be given as fractional coordinate if
        `fractional=True`. Default is (0., 0.). On a skewed (non-orthogonal) cell, see `cell` of
        :class:`.Probe`, the two values are distances along the lattice vectors a1 and a2.
    end : two float or Atom, optional
        End corner of the scan [Å]. May be given as fractional coordinate
        if `fractional=True`.
        Default is None, the scan end point will match the extent of the potential.
        On a skewed cell the two values are distances along a1 and a2 (their
        default is the lengths |a1|, |a2| of the cell), so the scan covers the
        parallelogram `start + u a1/|a1| + v a2/|a2|`, not a Cartesian rectangle.
        An `end` equal to `start` is a scan of one position, a single point. Its
        `gpts` stay undefined, as for any scan without `gpts` or `sampling`, until
        a probe is matched (as when scanning), which gives (1, 1); more than one
        position along an axis is refused.
    gpts : two int, optional
        Number of scan positions in the `x`- and `y`-direction of the scan. Provide one
        of gpts or sampling.
    sampling : two float, optional
        Sampling rate of scan positions [Å]. Provide one of gpts or sampling.
        If not provided the sampling will match the Nyquist sampling of the Probe
        in a multislice simulation, which requires a positive semiangle cutoff.
        On a skewed cell this is the spacing along a1 and a2, not along `x` and `y`.
    endpoint : bool, optional
        If True, end is the last position. Otherwise, it is not included.
        Default is False.
    fractional : bool, optional
        If True, use fractional coordinates with respect to the given potential for
        `start` and `end`.
    potential : BasePotential or Atoms, optional
        Potential defining the grid with respect to which the fractional coordinates
        should be given.
    """

    def __init__(
        self,
        start: Union[float, Tuple[float, float], Atom] = (0.0, 0.0),
        end: tuple[float, float] | Atom | None = None,
        gpts: int | tuple[int, int] | None = None,
        sampling: float | tuple[float, float] | None = None,
        endpoint: bool | tuple[bool, bool] = False,
        fractional: bool = False,
        potential: BasePotential | Atoms | None = None,
    ):
        super().__init__()

        _validate_scan_gpts(gpts)

        self._start = validate_coordinate(
            coordinate=start, potential=potential, fractional=fractional
        )
        self._end = validate_coordinate(
            coordinate=end, potential=potential, fractional=fractional
        )

        if self._end is None and potential is not None:
            validated = validate_potential(potential)
            self._end = validated._valid_extent

        if self._start is not None and self._end is not None:
            extent = (self._end[0] - self._start[0], self._end[1] - self._start[1])

            # A scan with a single position along every axis is degenerate: its extent
            # is zero, but the position is still well defined. This occurs both for a
            # user-defined one-point scan and when such a scan is partitioned into
            # blocks for lazy evaluation.
            # Without gpts a zero extent gives one position along every axis, as
            # for `LineScan` and `Grid`; `gpts` itself stays undefined until the
            # sampling is, as for any other scan without gpts or sampling.
            single_point = gpts is None or bool(np.all(np.array(gpts) == 1))
            degenerate = all(d == 0.0 for d in extent)

            if all(d <= 0.0 for d in extent) and not (degenerate and single_point):
                raise ValueError(f"scan extent must be positive, got {extent}")
        else:
            extent = None

        self._grid = Grid(
            extent=extent,
            gpts=gpts,
            sampling=sampling,
            dimensions=2,
            endpoint=endpoint,
            fft_grid=False,
        )
        self._cell = None  # set by match_probe for skew grids

    def __len__(self):
        return self.gpts[0] * self.gpts[1]

    @property
    def limits(self):
        return [self.start, self.end]

    @property
    def endpoint(self) -> tuple[bool, bool]:
        """True if the scan endpoint is the last position. Otherwise, the endpoint is
        not included."""
        assert len(self.grid.endpoint) == 2
        return self.grid.endpoint

    @HasGrid2DMixin.gpts.setter
    def gpts(self, gpts: tuple[int, int]):
        _validate_scan_gpts(gpts)
        self.grid.gpts = gpts

    @property
    def shape(self) -> tuple[int, int]:
        return self._valid_gpts

    @property
    def start(self) -> tuple[float, float] | None:
        """Start corner of the scan [Å]."""
        return self._start

    @start.setter
    def start(self, start: tuple[float, float]):
        self._start = start
        self._adjust_extent()

    @property
    def end(self) -> tuple[float, float] | None:
        """End corner of the scan [Å]."""
        return self._end

    @end.setter
    def end(self, end: tuple[float, float]):
        self._end = end
        self._adjust_extent()

    def _adjust_extent(self):
        if self.start is None or self.end is None:
            return

        self.extent = np.array(self.end) - self.start

    def match_probe(self, probe: Probe | BaseSMatrix):
        """
        Sets sampling to the Nyquist frequency. If the start and end point of the scan
        is not given, set them to the lower left and upper right corners of the probe
        extent.

        Parameters
        ----------
        probe : Probe or BaseSMatrix
            The matched probe or s-matrix.
        """
        if self.start is None:
            self.start = (0.0, 0.0)

        if self.end is None:
            self.end = probe.extent

        _validate_scan_sampling(self, probe)

        # store cell for skew-grid coordinate mapping in get_positions
        cell = getattr(probe.grid, "cell", None)
        if cell is not None:
            cell = np.asarray(cell, dtype=float)
            # only store if truly non-orthogonal
            if not np.allclose(cell, np.diag(np.diag(cell))):
                self._cell = cell

    @classmethod
    def commensurate(
        cls,
        matrix: "BaseSMatrix | BasePotential | Atoms",
        gpts: int | tuple[int, int] | None = None,
        sampling: float | tuple[float, float] | None = None,
        start: float | tuple[float, float] | Atom = (0.0, 0.0),
        end: float | tuple[float, float] | Atom | None = None,
    ) -> "GridScan":
        """
        Create a grid scan whose step is a whole number of pixels of the grid
        the given scattering matrix is reduced on.

        Scattering-matrix reductions with ``upsample=True`` are much faster for
        such scans, since every probe position falls on the pixel grid of the
        reduced wave functions. The requested number of positions or sampling
        is snapped to the nearest whole-pixel step; when the scanned span is
        itself a whole number of pixels, the step is snapped to a divisor of
        the span so the scan tiles it exactly, otherwise the end point is
        moved to the nearest lattice point.

        Parameters
        ----------
        matrix : BaseSMatrix or BasePotential or Atoms
            The scattering matrix (built or not) whose reduction grid the scan
            steps along. Given a potential, the grid of a scattering matrix
            with default downsampling is assumed.
        gpts : one or two int, optional
            Requested number of scan positions in the `x`- and `y`-direction.
            Provide either gpts or sampling.
        sampling : one or two float, optional
            Requested sampling rate of the scan positions [Å]. Provide either
            gpts or sampling.
        start : one or two float or Atom, optional
            Start corner of the scan [Å]. Default is (0., 0.).
        end : one or two float or Atom, optional
            End corner of the scan [Å] (not included, as for
            ``endpoint=False``). Default is the scanned extent.
        """
        if (gpts is None) == (sampling is None):
            raise ValueError("provide either gpts or sampling")

        coordinate_potential = None
        if hasattr(matrix, "downsampled_gpts"):
            matrix.grid.check_is_defined()
            grid_gpts = tuple(matrix.downsampled_gpts)
            grid_extent = matrix._valid_extent
        elif hasattr(matrix, "wave_vectors"):
            grid_gpts = matrix._valid_gpts
            grid_extent = matrix._valid_extent
        else:
            validated_potential = validate_potential(matrix)
            assert validated_potential is not None
            validated_potential.grid.check_is_defined()
            coordinate_potential = validated_potential

            from abtem.waves import _antialias_cutoff_gpts

            grid_gpts = tuple(
                n + (-n) % 4
                for n in _antialias_cutoff_gpts(
                    validated_potential._valid_gpts,
                    validated_potential._valid_sampling,
                )
            )
            grid_extent = validated_potential._valid_extent

        pixel = np.array(grid_extent) / np.array(grid_gpts)

        start_coordinate = validate_coordinate(start, coordinate_potential)
        assert start_coordinate is not None
        end_coordinate = validate_coordinate(end, coordinate_potential)
        if end_coordinate is None:
            end_coordinate = grid_extent

        span_pixels = (np.array(end_coordinate) - np.array(start_coordinate)) / pixel
        if np.any(span_pixels <= 0.0):
            raise ValueError(f"scan span must be positive, got {span_pixels * pixel}")

        if gpts is not None:
            gpts_pair = (gpts, gpts) if isinstance(gpts, (int, np.integer)) else gpts
            targets = span_pixels / np.array(gpts_pair)
        else:
            targets = np.array(
                (sampling, sampling)
                if isinstance(sampling, (int, float, np.floating))
                else sampling
            ) / pixel

        scan_gpts = []
        scan_end = []
        for target, span, origin, delta in zip(
            targets, span_pixels, start_coordinate, pixel
        ):
            whole_span = int(round(span))
            if whole_span > 0 and abs(span - whole_span) < 1e-6:
                step = min(
                    (d for d in range(1, whole_span + 1) if whole_span % d == 0),
                    key=lambda d: abs(d - target),
                )
                n = whole_span // step
            else:
                step = max(1, int(round(target)))
                n = max(1, int(round(span / step)))
            scan_gpts.append(n)
            scan_end.append(origin + n * step * delta)

        return cls(
            start=start_coordinate,
            end=(scan_end[0], scan_end[1]),
            gpts=(scan_gpts[0], scan_gpts[1]),
            endpoint=False,
        )

    def _x_coordinates(self):
        return np.linspace(
            self.start[0],
            self.end[0],
            self.gpts[0],
            endpoint=self.endpoint[0],
            dtype=get_dtype(complex=False),
        )

    def _y_coordinates(self):
        return np.linspace(
            self.start[1],
            self.end[1],
            self.gpts[1],
            endpoint=self.endpoint[1],
            dtype=get_dtype(complex=False),
        )

    def get_positions(self) -> np.ndarray:
        if self.start is None or self.end is None or self.gpts is None:
            raise RuntimeError("start, end, or gpts is not defined")

        xi = [
            np.linspace(
                start, end, gpts, endpoint=endpoint, dtype=get_dtype(complex=False)
            )
            for start, end, gpts, endpoint in zip(
                self.start, self.end, self.gpts, self.endpoint
            )
        ]

        if len(xi) == 1:
            return xi[0]

        positions = np.stack(np.meshgrid(*xi, indexing="ij"), axis=-1)

        # For skew cells, map along-axis (u, v) coordinates to Cartesian
        # (x, y) so the probe tiles the parallelogram cell uniformly.
        # The kernel code (BaseScan._build_kernel) maps Cartesian ->
        # fractional via inv(cell), giving uniform fractional sampling
        # (u/|a1|, v/|a2|) that matches the display mesh.
        if self._cell is not None:
            norms = np.linalg.norm(self._cell, axis=1)
            hat1 = self._cell[0] / norms[0]
            hat2 = self._cell[1] / norms[1]
            u = positions[..., 0]
            v = positions[..., 1]
            positions = np.stack(
                [u * hat1[0] + v * hat2[0], u * hat1[1] + v * hat2[1]], axis=-1
            )

        return positions

    def _sort_into_extents(self, extents):
        x = np.linspace(
            self.start[0], self.end[0], self.gpts[0], endpoint=self.endpoint[0]
        )

        separators = [l for _, l in extents[0]]

        unique, x_chunks = np.unique(np.digitize(x, separators), return_counts=True)
        unique = list(unique)

        x_chunks_new = []
        for i in range(len(separators)):
            if i in unique:
                x_chunks_new.append(int(x_chunks[unique.index(i)]))
            else:
                x_chunks_new.append(0)

        y = np.linspace(
            self.start[1], self.end[1], self.gpts[1], endpoint=self.endpoint[1]
        )

        separators = [l for _, l in extents[1]]
        unique, y_chunks = np.unique(np.digitize(y, separators), return_counts=True)
        unique = list(unique)

        y_chunks_new = []
        for i in range(len(separators)):
            if i in unique:
                y_chunks_new.append(int(y_chunks[unique.index(i)]))
            else:
                y_chunks_new.append(0)

        return self, (tuple(x_chunks_new), tuple(y_chunks_new))

    @property
    def ensemble_axes_metadata(self):
        axes_metadata = []
        for label, sampling, offset, endpoint in zip(
            ("x", "y"), self.sampling, self.start, self.endpoint
        ):
            axes_metadata.append(
                ScanAxis(
                    label=label,
                    sampling=sampling,
                    offset=offset,
                    units="Å",
                    endpoint=endpoint,
                )
            )
        return axes_metadata

    # def _out_ensemble_axes_metadata(
    #    self, array_object: ArrayObject | ArrayObjectSubclass, index: int = 0
    # ) -> list[AxisMetadata] | tuple[list[AxisMetadata], ...]:
    #    ensemble_axes_metadata = self.ensemble_axes_metadata
    #
    #    if len(_scan_axes(array_object)) > 0:
    #        for axis in ensemble_axes_metadata:
    #            axis._main = False
    #
    #    return [*ensemble_axes_metadata, *array_object.ensemble_axes_metadata]

    @classmethod
    def _from_partitioned_args_func(cls, *args, **kwargs):
        x_scan, y_scan = unpack_blockwise_args(args)
        start = (x_scan["start"], y_scan["start"])
        end = (x_scan["end"], y_scan["end"])
        gpts = (x_scan["gpts"], y_scan["gpts"])
        endpoint = (x_scan["endpoint"], y_scan["endpoint"])
        new_scan = cls(start=start, end=end, gpts=gpts, endpoint=endpoint, **kwargs)
        # propagate cell for skew-grid coordinate mapping
        cell = x_scan.get("cell", None)
        if cell is not None:
            new_scan._cell = cell
        new_scan = _wrap_with_array(new_scan, 2)
        return new_scan

    def _from_partitioned_args(self):
        return self._from_partitioned_args_func

    @property
    def ensemble_shape(self):
        return self.shape

    @property
    def _default_ensemble_chunks(self):
        return "auto", "auto"

    def _partition_args(self, chunks=None, lazy=True):
        self.grid.check_is_defined()
        chunks = self._validate_ensemble_chunks(chunks)
        blocks = ()
        for i in range(2):
            cumchunks = tuple(np.cumsum(chunks[i]))
            block = np.empty(len(chunks[i]), dtype=object)
            for j, (start_chunk, chunk) in enumerate(zip((0,) + cumchunks, chunks[i])):
                start = self.start[i] + start_chunk * self.sampling[i]
                end = start + self.sampling[i] * chunk
                block[j] = {
                    "start": start,
                    "end": end,
                    "gpts": chunk,
                    "endpoint": False,
                    "cell": self._cell,
                }

            if lazy:
                blocks += (da.from_array(block, chunks=1),)
            else:
                blocks += (block,)

        return blocks

    def add_to_plot(
        self,
        ax,
        alpha: float = 0.33,
        facecolor: str = "r",
        edgecolor: str = "r",
        **kwargs,
    ):
        """
        Add a visualization of the scan area to a matplotlib plot.

        Parameters
        ----------
        ax : matplotlib Axes
            The axes of the matplotlib plot the visualization should be added to.
        alpha : float, optional
            Transparency of the scan area visualization. Default is 0.33.
        facecolor : str, optional
            Color of the scan area visualization.
        edgecolor : str, optional
            Color of the edge of the scan area visualization.
        kwargs :
            Additional options for matplotlib.patches.Rectangle used for scan area
            visualization as keyword arguments.
        """

        if isinstance(ax, Visualization):
            axes = np.array(ax.axes).ravel()
            for ax in axes:
                self.add_to_plot(
                    ax, alpha=alpha, facecolor=facecolor, edgecolor=edgecolor, **kwargs
                )
            return

        if self.start is None or self.extent is None:
            raise RuntimeError(
                "start or extent is not defined, pass 'potential' or explicit "
                "'start'/'end' when creating the GridScan"
            )

        rect = Rectangle(
            xy=self.start,
            width=self.extent[0],
            height=self.extent[1],
            alpha=alpha,
            facecolor=facecolor,
            edgecolor=edgecolor,
            **kwargs,
        )
        ax.add_patch(rect)
        return rect
