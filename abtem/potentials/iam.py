"""Module for describing electrostatic potentials using the independent atom model."""

from __future__ import annotations

import copy
import warnings
import weakref
from abc import ABCMeta, abstractmethod
from contextlib import contextmanager, nullcontext
from functools import partial, reduce
from numbers import Number
from operator import mul
from typing import TYPE_CHECKING, Callable, NamedTuple, Optional, Sequence, Type

import dask
import dask.array as da
import numpy as np
from ase import Atoms
from ase.cell import Cell
from ase.data import chemical_symbols

from abtem.antialias import AntialiasAperture
from abtem.array import ArrayObject, validate_lazy
from abtem.atoms import (
    _box_strain_warning_silenced,
    _box_strain_warning_suppressed,
    _NoWholeRepetitionError,
    _cell_in_plane_frame,
    _rotate_atoms_to_plane,
    _stacklevel_outside_package,
    _warn_if_box_is_strained,
    _wrap_far_atoms,
    wrap_and_snap_atoms,
    best_orthogonal_cell,
    cut_cell,
    is_cell_orthogonal,
    orthogonalize_cell,
    pad_atoms,
    plane_to_axes,
)
from abtem.core.axes import (
    AxisMetadata,
    FrozenPhononsAxis,
    RealSpaceAxis,
    ThicknessAxis,
    _find_axes_type,
)
from abtem.core.backend import asnumpy, get_array_module, validate_device
from abtem.core.chunks import (
    Chunks,
    chunk_ranges,
    generate_chunks,
    validate_chunks,
    validate_slice_chunk_size,
)
from abtem.core.complex import complex_exponential, complex_exponential_scaled
from abtem.core.energy import Accelerator, HasAcceleratorMixin, energy2sigma
from abtem.core.ensemble import Ensemble, _wrap_with_array, unpack_blockwise_args
from abtem.core import config
from abtem.core.grid import Grid, HasGrid2DMixin, round_auto_derived_gpts
from abtem.core.utils import (
    CopyMixin,
    EqualityMixin,
    get_dtype,
    itemset,
    safe_ceiling_int,
)
from abtem.inelastic.phonons import (
    SOURCE_INDEX,
    AtomsEnsemble,
    BaseFrozenPhonons,
    DummyFrozenPhonons,
    EnergyResolvedAtomsEnsemble,
    FrozenPhonons,
    validate_seeds,
)
from abtem.integrals import (
    FinerGridIntegrator,
    QuadratureProjectionIntegrals,
    ScatteringFactorProjectionIntegrals,
)
from abtem.measurements import Images
from abtem.potentials.finer_grid import (
    FinerGridTransmission,
    array_checksum,
    finer_gpts,
    finer_grid_transmission,
    transmission_oversampling,
)
from abtem.slicing import (
    FACE_SLICE_WARNING_DISTANCE,
    BaseSlicedAtoms,
    SlicedAtoms,
    SliceIndexedAtoms,
    _check_finite_positions,
    _far_outside_faces,
    _validate_slice_thickness,
    commensurate_gpts,
    commensurate_slice_thickness,
    commensurate_slicing,
    slice_limits,
)

if TYPE_CHECKING:
    from abtem.integrals import FieldIntegrator
    from abtem.parametrizations import Parametrization
    from abtem.waves import BaseWaves, Waves


class BaseField(Ensemble, HasGrid2DMixin, EqualityMixin, CopyMixin, metaclass=ABCMeta):
    # @property
    # @abstractmethod
    # def device(self) -> str:
    #    pass

    @property
    def base_shape(self):
        """Shape of the base axes of the potential."""
        return (self.num_slices,) + self.gpts

    @property
    @abstractmethod
    def num_configurations(self):
        """Number of frozen phonons in the ensemble of potentials."""
        pass

    @property
    @abstractmethod
    def base_axes_metadata(self):
        pass

    def _get_exit_planes_axes_metadata(self):
        return ThicknessAxis(label="z", values=tuple(self.exit_thicknesses))

    @property
    @abstractmethod
    def exit_planes(self) -> tuple[int, ...]:
        """The "exit planes" of the potential. The indices of slices where a measurement
        is returned."""
        pass

    @property
    def _exit_plane_after(self):
        exit_plane_index = 0
        exit_planes = self.exit_planes

        if len(exit_planes) == 0:
            return np.zeros(len(self), dtype=bool)

        if exit_planes[0] == -1:
            exit_plane_index += 1

        is_exit_plane = np.zeros(len(self), dtype=bool)
        for i in range(len(is_exit_plane)):
            if exit_plane_index < len(exit_planes) and i == exit_planes[exit_plane_index]:
                is_exit_plane[i] = True
                exit_plane_index += 1

        return is_exit_plane

    @property
    def exit_thicknesses(self) -> tuple[float, ...]:
        """The "exit thicknesses" of the potential. The thicknesses in the potential
        where a measurement is returned."""
        thicknesses = np.cumsum(self.slice_thickness)
        exit_indices = np.array(self.exit_planes, dtype=int)
        exit_thicknesses = tuple(thicknesses[i] for i in exit_indices)
        if self.exit_planes[0] == -1:
            return (0.0,) + exit_thicknesses[1:]
        else:
            return exit_thicknesses

    @property
    def num_exit_planes(self) -> int:
        """Number of exit planes."""
        return len(self.exit_planes)

    @abstractmethod
    def generate_slices(self, first_slice: int = 0, last_slice: Optional[int] = None):
        pass

    def generate_chunked_slices(
        self,
        first_slice: int = 0,
        last_slice: Optional[int] = None,
        chunk_size: int | str = "auto",
    ):
        """
        Generate the slices of ``generate_slices``, each as a chunk of its own.

        A class that groups slices into memory-budgeted chunks overrides this;
        ``chunk_size`` is then the number of slices per chunk.

        Parameters
        ----------
        first_slice : int, optional
            Index of the first slice.
        last_slice : int, optional
            Index of the last slice.
        chunk_size : int or str, optional
            Not used: every chunk is a single slice.

        Yields
        ------
        FieldArray
            A single slice, as ``generate_slices`` yields it.
        """
        yield from self.generate_slices(first_slice, last_slice)

    @abstractmethod
    def build(
        self,
        first_slice: int = 0,
        last_slice: Optional[int] = None,
        chunks: int = 1,
        lazy: Optional[bool] = None,
    ):
        pass

    def __len__(self) -> int:
        return self.num_slices

    @property
    def num_slices(self) -> int:
        """Number of projected potential slices."""
        return len(self.slice_thickness)

    def _slice_range(
        self, first_slice: int, last_slice: Optional[int]
    ) -> tuple[int, int]:
        """The range ``first_slice:last_slice`` of slices, ``last_slice=None`` being
        the number of slices; a range outside ``0 <= first_slice <= last_slice <=
        len(self)`` raises a ValueError."""
        if last_slice is None:
            last_slice = len(self)
        if not 0 <= first_slice <= last_slice <= len(self):
            raise ValueError(
                f"slice range {first_slice}:{last_slice} is not within the "
                f"{len(self)} slices"
            )
        return first_slice, last_slice

    @property
    @abstractmethod
    def slice_thickness(self) -> tuple[float, ...]:
        """Slice thicknesses for each slice."""
        pass

    @property
    def slice_limits(self) -> list[tuple[float, float]]:
        """The entrance and exit thicknesses of each slice [Å]."""
        return slice_limits(self.slice_thickness)

    @property
    def thickness(self) -> float:
        """Thickness of the potential [Å]."""
        return sum(self.slice_thickness)

    def __iter__(self):
        for slic in self.generate_slices():
            yield slic

    def _evaluates_finer_grid(self) -> bool:
        """Whether the transmission functions of the slices can be evaluated on a finer
        grid than the field's own, and the configuration asks for it."""
        return False

    def _on_own_grid(self):
        """This field without anything on a finer grid than its own."""
        return self

    def project(self) -> Images:
        """
        Sum of the potential slices as an image.

        Returns
        -------
        projected : Images
            The projected potential.
        """
        return self._on_own_grid().build().project()

    @property
    def _default_ensemble_chunks(self) -> tuple:
        return validate_chunks(self.ensemble_shape, (1,) * len(self.ensemble_shape))

    def to_images(self):
        """
        Converts the potential to an ensemble of images.

        Returns
        -------
        image_ensemble : Images
            The potential slices as images.
        """
        return self._on_own_grid().build().to_images()

    def show(self, project: bool = True, **kwargs):
        """
        Show the potential projection. This requires building all potential slices.

        Parameters
        ----------
        project : bool, optional
            Show the projected potential (True, default) or show all potential slices.
            It is recommended to index a subset of the potential slices when this
            keyword set to False.
        kwargs :
            Additional keyword arguments for the show method of :class:`.Images`.
        """
        kwargs.setdefault("interpolation", "antialiased")
        if project:
            return self.project().show(**kwargs)
        else:
            if "explode" not in kwargs.keys():
                kwargs["explode"] = True

            return self.to_images().show(**kwargs)

    def depth_profile(
        self,
        projection_axis: str = "y",
        depth: Optional[float] = None,
    ) -> Images:
        """Create a depth profile by integrating the potential along a spatial axis.

        The values of each slice are summed along the axis and multiplied by its
        sampling, so they do not depend on the sampling. The units of the profile are
        those of the potential times Å, e.g. V·Å² for a projected potential.

        Parameters
        ----------
        projection_axis : str
            Spatial axis to integrate along. ``"y"`` (default) produces an
            x–z cross-section; ``"x"`` produces a y–z cross-section.
        depth : float, optional
            If given, project only over a finite slab of this thickness [Å],
            centered on the midpoint of the projected axis. The number of grid
            points is rounded to the nearest integer. If ``None``, the full
            extent is projected.

        Returns
        -------
        depth_profile : Images
            2D image(s) with the remaining spatial axis horizontal and depth
            (z) vertical. Any ensemble axes (e.g. frozen phonons) are preserved; for a
            magnetic field or a vector potential the components are an ensemble axis.
        """
        return self._on_own_grid().build().depth_profile(
            projection_axis=projection_axis,
            depth=depth,
        )

    def show_depth_profile(
        self,
        projection_axis: str = "y",
        depth: Optional[float] = None,
        z_scale: float = 1.0,
        slice_lines: bool = True,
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
    ):
        """Show a depth cross-section of the potential.

        Parameters
        ----------
        projection_axis : str
            Spatial axis to integrate along. ``"y"`` (default) produces an
            x–z cross-section; ``"x"`` produces a y–z cross-section.
        depth : float, optional
            If given, project only over a finite slab of this thickness [Å],
            centered on the midpoint of the projected axis. The number of grid
            points is rounded to the nearest integer. If ``None``, the full
            extent is projected.
        z_scale : float
            Scaling factor for the z-axis relative to the spatial axis.
            Values less than 1 compress the z-axis, making panels of thick
            specimens more compact. Default is 1.0 (equal scaling).
        slice_lines : bool
            If True (default), draw horizontal lines at slice boundaries.
        ax : matplotlib.axes.Axes, optional
            If given the plot is added to the axis.
        cbar : bool, optional
            Add a colorbar to the plot. Default is False.
        cmap : str, optional
            Matplotlib colormap name.
        vmin : float, optional
            Minimum of the color scale.
        vmax : float, optional
            Maximum of the color scale.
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
        from abtem.visualize import Visualization

        profile = self.depth_profile(
            projection_axis=projection_axis,
            depth=depth,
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
            **kwargs,
        )

        spatial_label = "x" if projection_axis == "y" else "y"
        visualization.set_xlabel(f"{spatial_label} [Å]")
        visualization.set_ylabel("z [Å]")

        z_sampling = profile.sampling[1]
        for idx in np.ndindex(visualization.axes.shape):
            artist = visualization.artists[idx]
            xlim = artist.get_xlim()
            ylim = artist.get_ylim()
            artist.set_extent(
                (xlim[0], xlim[1], ylim[0] + z_sampling / 2, ylim[1] + z_sampling / 2)
            )

        visualization.adjust_coordinate_limits_to_artists()

        for idx in np.ndindex(visualization.axes.shape):
            visualization.axes[idx].set_aspect(z_scale)

        if slice_lines:
            limits = self.slice_limits
            z_boundaries = sorted({z for lo, hi in limits for z in (lo, hi)})
            for idx in np.ndindex(visualization.axes.shape):
                for z in z_boundaries:
                    visualization.axes[idx].axhline(
                        z, color="white", linewidth=0.5, alpha=0.5
                    )

        return visualization


class BasePotential(BaseField, metaclass=ABCMeta):
    """Base class of all potentials. Documented in the subclasses."""

    def _holding_build_state(self):
        """Context in which the potential keeps state it prepares for the
        multislices of one build call, released on exit."""
        return nullcontext()

    def generate_transmission_functions(
        self, energy: float, first_slice: int = 0, last_slice: Optional[int] = None
    ):
        """
        Generate the transmission functions of the slices, limited to the frequencies
        inside the antialiasing aperture, as the Fourier multislice multiplies the
        waves by them.

        A potential made from atoms, built or not, evaluates them on a finer grid than
        its own, by the factor of the configuration option
        'potential.transmission-oversampling'. They then hold what the slices of
        `generate_slices` cannot: near a heavy nucleus, frequencies of the potential
        beyond its grid change the transmission function inside the aperture.

        Parameters
        ----------
        energy : float
            Electron energy [eV].
        first_slice : int, optional
            Index of the first slice.
        last_slice : int, optional
            Index of the last slice.

        Yields
        ------
        TransmissionFunction
            The transmission function of a single slice.
        """
        aperture = AntialiasAperture()
        for chunk in self.generate_chunked_slices(first_slice, last_slice):
            for slic in chunk.generate_slices():
                transmission = slic.transmission_function(energy)
                if not isinstance(slic, TransmissionFunction):
                    transmission = aperture.bandlimit(transmission, in_place=False)
                transmission._exit_planes = slic._exit_planes
                yield transmission

    @property
    def base_axes_metadata(self):
        """List of AxisMetadata for the base axes."""
        return [
            ThicknessAxis(
                label="z", values=tuple(np.cumsum(self.slice_thickness)), units="Å"
            ),
            RealSpaceAxis(
                label="x", sampling=self.sampling[0], units="Å", endpoint=False
            ),
            RealSpaceAxis(
                label="y", sampling=self.sampling[1], units="Å", endpoint=False
            ),
        ]


def _units_times_length(units: Optional[str]) -> Optional[str]:
    """The unit `units` multiplied by a length in Å: the unit of the integral of a
    quantity in `units` along a spatial axis. ``"V·Å"`` becomes ``"V·Å²"``, ``"ÅT"``
    ``"Å²T"`` and ``"Å²T"`` ``"Å³T"``. No units stay none."""
    if units is None:
        return None
    if "Å²" in units:
        return units.replace("Å²", "Å³", 1)
    if "Å" in units:
        return units.replace("Å", "Å²", 1)
    return f"{units}·Å" if units else "Å"


def validate_potential(
    potential: Atoms | BasePotential, waves: Optional[BaseWaves] = None
) -> BasePotential:
    if isinstance(potential, (Atoms, BaseFrozenPhonons)):
        device = None
        if waves is not None:
            device = waves.device

        potential = Potential(potential, device=device)
    # elif not isinstance(potential, BasePotential):
    #    raise ValueError()

    if waves is not None and potential is not None:
        potential.match_grid(waves)

    return potential


def _validate_exit_planes(exit_planes, num_slices):
    if isinstance(exit_planes, int):
        if exit_planes > num_slices:
            return (num_slices - 1,)

        exit_planes = list(range(exit_planes - 1, num_slices, exit_planes))
        if exit_planes[-1] != (num_slices - 1):
            exit_planes.append(num_slices - 1)
        exit_planes = (-1,) + tuple(exit_planes)
    elif exit_planes is None:
        exit_planes = (num_slices - 1,)

    return exit_planes


def _require_cell_transform(cell, box, plane, origin):
    """
    Whether atoms with the given cell must be transformed (rotated, translated,
    repeated or strained) to fill a potential with the given `box`, `plane` and
    `origin`. A `box` of None stands for the default box.
    """
    if not is_cell_orthogonal(cell):
        return True

    if plane != "xy":
        return True

    if tuple(origin) != (0.0, 0.0, 0.0):
        return True

    if box is not None and tuple(box) != tuple(np.diag(cell)):
        return True

    return False


def _three_floats(values, name) -> tuple[float, float, float]:
    """`values` as three finite floats; strings are not numbers."""
    try:
        if isinstance(values, (str, bytes)) or any(
            isinstance(value, (str, bytes)) for value in values
        ):
            raise TypeError
        floats = tuple(float(value) for value in values)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be three numbers [Å], got {values!r}") from None

    if len(floats) != 3:
        raise ValueError(
            f"{name} must have three elements, got {len(floats)}: {values!r}"
        )

    if not np.all(np.isfinite(floats)):
        raise ValueError(f"{name} must be finite, got {values!r}")

    return floats


def _validate_box(box) -> tuple[float, float, float]:
    """The given box as three positive, finite lengths [Å]."""
    lengths = _three_floats(box, "box")

    if min(lengths) <= 0.0:
        raise ValueError(f"box must be three positive lengths [Å], got {box!r}")

    return lengths


def _validate_origin(origin) -> tuple[float, float, float]:
    """The given origin as three finite floats [Å]; None is the zero origin."""
    if origin is None:
        return (0.0, 0.0, 0.0)

    return _three_floats(origin, "origin")


def _default_box(cell, plane) -> tuple[float, float, float]:
    """
    The box of a potential that needs a cell transform and was given no box: the
    best orthogonal cell of the atoms' cell rotated to `plane`, as
    `orthogonalize_cell` rotates it (axes permuted, then the rotation about the new
    z that `standardize_cell` applies). Raises a RuntimeError for a cell that
    cannot be rotated to `plane`, which every build would otherwise raise later.
    """
    if not isinstance(plane, str):
        raise NotImplementedError
    if plane == "xy":
        return tuple(best_orthogonal_cell(np.array(cell)))
    try:
        cell = _cell_in_plane_frame(cell, plane)
    except RuntimeError as error:
        raise RuntimeError(
            f"The cell cannot be rotated to plane={plane!r} ({error}): a plane "
            "other than 'xy' needs a cell that is orthogonal once rotated to it. "
            "Make the cell orthogonal first, for example with "
            "abtem.orthogonalize_cell(atoms)."
        ) from error
    return tuple(best_orthogonal_cell(cell))


def _target_sampling(sampling, source: str = "sampling") -> tuple[float, float]:
    """A target sampling as two positive floats [Å]."""
    try:
        if isinstance(sampling, (str, bool)):
            raise ValueError
        values = np.asarray(sampling, dtype=float).ravel()
    except (TypeError, ValueError):
        values = np.array([])
    if values.size == 1:
        values = np.repeat(values, 2)
    if values.size != 2 or not np.all(np.isfinite(values)) or np.any(values <= 0):
        raise ValueError(
            f"{source} must be one or two positive numbers [Å], got {sampling!r}"
        )
    return float(values[0]), float(values[1])


def _target_slice_thickness(
    slice_thickness, source: str = "slice_thickness"
) -> float | None:
    """A single target slice thickness [Å], or None for a sequence of them."""
    try:
        if isinstance(slice_thickness, (str, bool)):
            raise ValueError
        values = np.asarray(slice_thickness, dtype=float)
    except (TypeError, ValueError):
        # A configured value is a single number; the argument may be a sequence.
        accepted = "a positive number"
        if not source.startswith("the configuration"):
            accepted += " or a sequence of them"
        raise ValueError(
            f"{source} must be {accepted} [Å], got {slice_thickness!r}"
        ) from None
    if (
        values.size == 1
        and values.ndim <= 1
        and not isinstance(slice_thickness, (tuple, list))
    ):
        value = float(values.item())
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{source} must be positive, got {slice_thickness!r}")
        return value
    return None


def _pbc_in_plane_frame(pbc, plane: str) -> tuple[bool, bool, bool]:
    """The periodicity of the atoms along the x, y and z axes of the potential."""
    return tuple(bool(pbc[axis]) for axis in plane_to_axes(plane))


def _translate_along_z(atoms: Atoms, shift: float) -> None:
    """Translate placed atoms along z by `shift` [Å] in place and wrap them into
    their cell, which is periodic along z."""
    atoms.positions[:, 2] = (atoms.positions[:, 2] + shift) % float(atoms.cell[2, 2])


def _cut_box_keeps_its_atoms(
    atoms: Atoms, placed: Atoms, box, plane, origin, z_shift: float
) -> bool:
    """Whether the box that `cut_cell` cuts out of the repeated `atoms` still holds
    its atoms, `placed`, when they are translated along z by `z_shift`. An atom that
    leaves the box is not wrapped: it is replaced by the plane beyond the other face
    when the height is a whole number of periods, and otherwise lost."""
    if z_shift == 0.0:
        return True

    # Only a plane on a face may change places with its image on the other face.
    height, tolerance = float(box[2]), 1e-6
    z = placed.positions[:, 2]
    inner = z[(z > tolerance) & (z < height - tolerance)] + z_shift
    if np.any((inner < 0.0) | (inner >= height)):
        return False

    frame = _plane_frame(atoms, plane)
    translated = cut_cell(
        atoms,
        cell=box,
        plane=plane,
        origin=tuple(np.asarray(origin, dtype=float) - z_shift * frame[:, 2]),
    )
    return len(translated) == len(placed)


def _warn_if_slicing_of_translated_atoms(atoms: Atoms, slice_thickness) -> None:
    """Warn when the given slice thicknesses are the ones `commensurate_slicing`
    chooses for the atoms translated along z: another potential's `slice_thickness`,
    given without its `z_shift`."""
    given = np.asarray(slice_thickness, dtype=float)
    if given.ndim != 1 or not len(given) or not np.all(given > 0.0):
        return  # refused where the thicknesses are validated
    chosen, z_shift = commensurate_slicing(atoms, target_thickness=float(given.max()))
    if z_shift == 0.0 or len(chosen) != len(given):
        return
    if not np.allclose(chosen, given, rtol=0.0, atol=1e-6):
        return
    warnings.warn(
        "The given slice_thickness fits these atoms translated along z by "
        f"{z_shift:.4g} Å, but no z_shift is given, so slice limits can cut through "
        "atomic planes. If the thicknesses are those of another potential, give its "
        "`z_shift` too; give `z_shift=0.0` to use them as they are.",
        stacklevel=_stacklevel_outside_package(),
    )


def _resolve_grid_and_slicing(
    frozen_phonons: BaseFrozenPhonons,
    gpts,
    sampling,
    slice_thickness,
    num_slices: Optional[int],
    commensurate: bool,
    box,
    plane,
    origin,
    periodic: bool,
    z_shift: Optional[float] = None,
    splits_planes: bool = False,
):
    """
    The `gpts`, `sampling` and `slice_thickness` a field built from atoms is given,
    whether its gpts are a default that yields to the grid of the waves, and the
    translation along z [Å] of the placed atoms that its slicing assumes.

    A numeric `sampling` or `slice_thickness`, or the configured default when none
    is given, is the largest one to accept. With `commensurate` the grid and the
    slices are then chosen commensurate with the atoms (see `commensurate_gpts`
    and `commensurate_slice_thickness`); without it they are the plain grid and
    uniform slices. `gpts`, `num_slices` and a sequence of slice thicknesses are
    used exactly as given.

    Atoms that are periodic along z are sliced as if translated along z, by the
    `z_shift` of `commensurate_slicing`, which describes the rule; the translation
    is returned, and the field applies it to its placed atoms. It is zero for atoms
    that are not periodic along z, for atoms that are not plain `Atoms` or frozen
    phonons of one structure, for a box cut out of the structure that would lose atoms
    by it, and for a slicing that is given. A `z_shift` that is given is used as it
    is, and the slicing is that of the atoms translated by it.

    `splits_planes` says that a slice limit on an atomic plane splits it between two
    slices (a finite projection, or frozen phonons). Slice thicknesses that are given
    without a `z_shift`, but are those of the translated atoms, then raise a warning.
    """
    if num_slices is not None:
        if slice_thickness is not None:
            raise ValueError("Give either slice_thickness or num_slices, not both.")
        if (
            isinstance(num_slices, bool)
            or not isinstance(num_slices, (int, np.integer))
            or num_slices < 1
        ):
            raise ValueError(
                f"num_slices must be a positive integer, got {num_slices!r}"
            )

    gpts_is_default = gpts is None and sampling is None

    if box is not None:
        box = _validate_box(box)
    origin = _validate_origin(origin)

    cell = np.array(frozen_phonons.cell)
    needs_transform = _require_cell_transform(cell, box=box, plane=plane, origin=origin)
    if needs_transform:
        # Raises for a cell that cannot be rotated to the plane, as the builder
        # would, before the atoms are placed in a given box.
        default_box = _default_box(cell, plane)
    else:
        default_box = tuple(float(length) for length in np.diag(cell))
    placed_box = box if box is not None else default_box

    # An ensemble of several independent snapshots has no shared reference lattice:
    # an `AtomsEnsemble` (e.g. an MD trajectory) or an `EnergyResolvedAtomsEnsemble`,
    # counted over all its snapshots (energies times configurations). Each snapshot
    # is a generally non-commensurate structure of its own, and `atoms` here is only
    # the first one, so commensurability is not searched for. A single snapshot is
    # the structure itself, just as it would be if passed as plain `Atoms`.
    # The members of a lazily read trajectory are not known here either.
    # (`FrozenPhonons` displaces one reference structure, so it is searched.)
    has_multiple_configs = (
        isinstance(frozen_phonons, (AtomsEnsemble, EnergyResolvedAtomsEnsemble))
        and np.prod(frozen_phonons.ensemble_shape) > 1
    )
    atoms = frozen_phonons.atoms
    is_atoms = not has_multiple_configs and isinstance(atoms, Atoms)
    search = commensurate and is_atoms
    # Atoms that are not periodic along an axis of the potential (e.g. a
    # nanoparticle, or a slab along its vacuum) are not translationally repeated
    # along it, so commensurability has no meaning there.
    pbc = _pbc_in_plane_frame(atoms.pbc, plane) if search else (False,) * 3

    placed = []

    def get_placed_atoms() -> Atoms | None:
        # The atoms as the potential places them in its box: strained into a
        # periodic box, or cut out of the repeated structure for a non-periodic
        # potential. None for a periodic box that holds no whole repetition of
        # the cell: the builder raises for one that was given, and one abTEM
        # chose is only a problem once the potential is built, so the
        # construction is left to proceed without commensurability, as before.
        if not placed:
            if not needs_transform:
                placed.append(atoms)
            elif periodic:
                try:
                    placed.append(
                        orthogonalize_cell(
                            atoms,
                            box=placed_box,
                            plane=plane,
                            origin=origin,
                            return_transform=False,
                            allow_transform=True,
                        )
                    )
                except _NoWholeRepetitionError:
                    placed.append(None)
            else:
                placed.append(
                    cut_cell(atoms, cell=placed_box, plane=plane, origin=origin)
                )
        return placed[0]

    if gpts is None:
        if sampling is None:
            target = _target_sampling(
                config.get("potential.sampling", 0.05),
                source="the configuration 'potential.sampling'",
            )
        else:
            target = _target_sampling(sampling)

        if not commensurate:
            # The plain grid, as `Grid` derives it from the sampling.
            sampling = target
        else:
            extent = placed_box[:2]
            plain = tuple(
                max(safe_ceiling_int(extent[i] / target[i]), 1) for i in range(2)
            )
            if round_auto_derived_gpts():
                from abtem.core.fft import next_fast_fft_size

                plain = tuple(next_fast_fft_size(n) for n in plain)

            placed_atoms = get_placed_atoms() if search and any(pbc[:2]) else None
            if placed_atoms is not None:
                found = commensurate_gpts(
                    extent,
                    placed_atoms.positions,
                    target_sampling=target,
                    round_to_fast_fft=round_auto_derived_gpts(),
                )
                gpts = tuple(found[i] if pbc[i] else plain[i] for i in range(2))
            else:
                gpts = plain
            sampling = None

    resolved_shift = 0.0 if z_shift is None else float(z_shift)

    if num_slices is not None:
        slice_thickness = (placed_box[2] / num_slices,) * num_slices
    else:
        if slice_thickness is None:
            source = "the configuration 'potential.slice-thickness'"
            target_thickness = _target_slice_thickness(
                config.get("potential.slice-thickness", 1.0), source=source
            )
            if target_thickness is None:
                raise ValueError(f"{source} must be a single number [Å]")
        else:
            target_thickness = _target_slice_thickness(slice_thickness)

        if target_thickness is not None:
            placed_atoms = get_placed_atoms() if search and pbc[2] else None
            if placed_atoms is None:
                slice_thickness = target_thickness
            elif z_shift is not None:
                translated = placed_atoms.copy()
                translated.positions[:, 2] += resolved_shift
                slice_thickness = commensurate_slice_thickness(
                    translated, target_thickness=target_thickness
                )
            else:
                # A non-periodic potential of atoms it does not transform takes the
                # atoms as they are, and never wraps them; one it cuts out of the
                # repeated structure moves the box instead, which must not lose atoms.
                translate = periodic or needs_transform
                if translate:
                    slice_thickness, resolved_shift = commensurate_slicing(
                        placed_atoms, target_thickness=target_thickness
                    )
                    translate = periodic or _cut_box_keeps_its_atoms(
                        atoms, placed_atoms, placed_box, plane, origin, resolved_shift
                    )
                if not translate:
                    resolved_shift = 0.0
                    slice_thickness = commensurate_slice_thickness(
                        placed_atoms, target_thickness=target_thickness
                    )
        elif splits_planes and z_shift is None and periodic:
            pbc_z = _pbc_in_plane_frame(atoms.pbc, plane)[2] if is_atoms else False
            placed_atoms = get_placed_atoms() if pbc_z else None
            if placed_atoms is not None:
                _warn_if_slicing_of_translated_atoms(placed_atoms, slice_thickness)

    return gpts, sampling, slice_thickness, gpts_is_default, resolved_shift


class _FieldBuilder(BaseField):
    # False for builders whose slices are interpolated from a calculator's grid of
    # the atoms' own cell rather than computed from transformed atoms: they place
    # their field in the default box at the default origin only, and reject any
    # other box or origin instead of ignoring it.
    _supports_box_and_origin: bool = True

    def __init__(
        self,
        array_object: Type[FieldArray],
        slice_thickness: float | tuple[float, ...],
        cell: np.ndarray | Cell,
        exit_planes: Optional[int | tuple[int, ...]] = None,
        gpts: Optional[int | tuple[int, int]] = None,
        sampling: Optional[float | tuple[float, float]] = None,
        box: Optional[tuple[float, float, float]] = None,
        plane: (
            str | tuple[tuple[float, float, float], tuple[float, float, float]]
        ) = "xy",
        origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
        periodic: bool = True,
        device: Optional[str] = None,
    ):
        self._array_object = array_object

        origin = _validate_origin(origin)

        box_given = box is not None

        if not self._supports_box_and_origin:
            self._check_default_box_and_origin(cell, box, plane, origin)
            box = None

        if box is not None:
            box = _validate_box(box)

        if _require_cell_transform(cell, box=box, plane=plane, origin=origin):
            if not isinstance(plane, str):
                raise NotImplementedError
            default_box = _default_box(cell, plane)
            if box is None:
                box = default_box
                if periodic and not box_given:
                    _warn_if_box_is_strained(cell, box, plane, default=True)
            elif periodic and box != default_box:
                _warn_if_box_is_strained(cell, box, plane)

        elif box is None:
            box = tuple(np.diag(cell))

        self._grid = Grid(
            extent=box[:2], gpts=gpts, sampling=sampling, lock_extent=True
        )
        self._device = validate_device(device)

        self._box = box
        self._plane = plane
        self._origin = origin
        self._periodic = periodic

        self._slice_thickness = _validate_slice_thickness(
            slice_thickness, thickness=box[2]
        )
        self._exit_planes = _validate_exit_planes(
            exit_planes, len(self._slice_thickness)
        )

    def _check_default_box_and_origin(self, cell, box, plane, origin):
        """Raise unless `box` is the default box and `origin` is zero."""
        if _require_cell_transform(cell, box=None, plane=plane, origin=(0.0,) * 3):
            default_box = _default_box(cell, plane)
        else:
            default_box = tuple(np.diag(cell))

        given_box = None if box is None else _validate_box(box)

        if origin != (0.0, 0.0, 0.0) or (
            given_box is not None
            and not np.allclose(given_box, default_box, rtol=1e-9, atol=0.0)
        ):
            raise NotImplementedError(
                f"{type(self).__name__} supports only its default box "
                f"{tuple(float(b) for b in default_box)} and origin (0, 0, 0), "
                f"got box={given_box} and origin={origin}."
            )

    @property
    def slice_thickness(self) -> tuple[float, ...]:
        return self._slice_thickness

    @property
    def exit_planes(self) -> tuple[int]:
        return self._exit_planes

    @property
    def device(self) -> str:
        """The device where the potential is created."""
        return self._device

    @property
    def periodic(self) -> bool:
        """Specifies whether the potential is periodic."""
        return self._periodic

    @property
    def plane(
        self,
    ) -> str | tuple[tuple[float, float, float], tuple[float, float, float]]:
        """The plane relative to the atoms mapped to `xy` plane of the potential,
        i.e. the plane is perpendicular to the propagation direction."""
        return self._plane

    @property
    def box(self) -> tuple[float, float, float]:
        """The extent of the potential in `x`, `y` and `z`."""
        return self._box

    @property
    def origin(self) -> tuple[float, float, float]:
        """The origin relative to the provided atoms mapped to the origin of the
        potential."""
        # Validated on every read as well as on construction, because a
        # potential restored from a pickle skips `__init__` and may carry the
        # origin exactly as it was passed (None, a list).
        return _validate_origin(self._origin)

    def __getitem__(self, item) -> PotentialArray:
        return self.build(lazy=False)[item]

    @staticmethod
    def _wrap_build_potential(potential, first_slice, last_slice, finer_grid=False):
        potential = potential.item()
        if isinstance(potential, PotentialArray):  # built on both grids already
            return potential._finer_array if finer_grid else potential.array
        if finer_grid:
            potential = potential._on_finer_grid()
        else:
            potential = potential._on_own_grid()
        return potential.build(first_slice, last_slice, lazy=False).array

    # Whether one task of a lazy build makes the slices on both grids, where what they
    # have in common is most of the work. Otherwise those on the finer grid are not
    # calculated when only the array of the built potential is.
    _builds_grids_together = False

    @staticmethod
    def _build_both_grids(potential, first_slice, last_slice):
        built = potential.item().build(first_slice, last_slice, lazy=False)
        return _wrap_with_array(built, potential.ndim)

    def _holding_slices_of_units(self):
        """This field, or a copy of it that holds what its slices on any grid are made
        from (the pool of a `CrystalPotential`)."""
        return self

    def build(
        self,
        first_slice: int = 0,
        last_slice: Optional[int] = None,
        max_batch: int | str | None = None,
        lazy: Optional[bool] = None,
        _members: Optional[list] = None,
    ) -> FieldArray:
        """
        Build the potential.

        Parameters
        ----------
        first_slice : int, optional
            Index of the first slice of the generated potential.
        last_slice : int, optional
            Index of the last slice of the generated potential
        max_batch : int, str or None, optional
            The number of slices in a dask chunk along the slice axis of a lazy
            build; one task builds a chunk. ``None`` (default) puts the whole slice
            range in one chunk, an integer gives at most that many slices per chunk,
            and ``"auto"`` the number that
            ``abtem.core.chunks.estimate_potential_chunk_size`` gives for the members
            of one ensemble chunk, on the finer grid if the built potential holds it.
            Each chunk repeats the setup of the potential for its members: a
            frozen-phonon member is made and its atoms sliced again, and a ``GPAWPotential`` computes its valence
            potential and core-correction interpolators again. Small chunks
            therefore cost build time. A lazy multislice joins the chunks of a
            lazily built potential into one array, as it does a single chunk, so
            chunking saves no memory there. An eager build checks it, and does not
            use it.
        lazy : bool, optional
            If True, create the wave functions lazily, otherwise, calculate instantly.
            If None, this defaults to the value set in the configuration file.

        Returns
        -------
        potential_array : PotentialArray
            The built potential as an array.
        """
        lazy = validate_lazy(lazy)

        if max_batch is not None:
            validate_slice_chunk_size(max_batch)

        self.grid.check_is_defined()

        first_slice, last_slice = self._slice_range(first_slice, last_slice)

        # The slices on the finer grid of the transmission functions go with the built
        # potential, so that it scatters as this one does.
        finer_shape = None
        if self._evaluates_finer_grid():
            finer_shape = self._finer_gpts()  # type: ignore[attr-defined]
        finer_array = None

        if lazy:
            blocks = self.ensemble_blocks(self._default_ensemble_chunks)

            xp = get_array_module(self.device)
            ensemble_chunks = validate_chunks(
                self.ensemble_shape, self._default_ensemble_chunks
            )

            if self.ensemble_shape:
                new_axis = tuple(
                    range(
                        len(self.ensemble_shape),
                        len(self.ensemble_shape) + len(self.base_shape),
                    )
                )
            else:
                new_axis = tuple(range(0, len(self.base_shape)))

            # new_axis = (0, 1, 2) # This was causing problems with FrozenPhonons

            if max_batch is None:
                ranges = [(first_slice, last_slice)]
            else:
                # a task builds the members of one ensemble chunk; an empty range is
                # one empty chunk
                ranges = self._slice_chunk_ranges(
                    first_slice,
                    last_slice,
                    max_batch,
                    tuple(max(chunk) for chunk in ensemble_chunks),
                    gpts=finer_shape,
                ) or [(first_slice, last_slice)]

            sources = [blocks] * len(ranges)
            if finer_shape is not None and self._builds_grids_together:
                sources = [
                    blocks.map_blocks(
                        self._build_both_grids,
                        first_slice=start,
                        last_slice=stop,
                        dtype=object,
                        meta=np.array((), dtype=object),
                    )
                    for start, stop in ranges
                ]

            def build_slices(shape, finer_grid):
                arrays = [
                    da.map_blocks(
                        self._wrap_build_potential,
                        source,
                        new_axis=new_axis,
                        first_slice=start,
                        last_slice=stop,
                        finer_grid=finer_grid,
                        chunks=ensemble_chunks + (stop - start,) + shape,
                        meta=xp.array((), dtype=get_dtype(complex=False)),
                    )
                    for source, (start, stop) in zip(sources, ranges)
                ]
                return da.concatenate(arrays, axis=len(self.ensemble_shape))

            array = build_slices(self.base_shape[1:], False)
            if finer_shape is not None:
                # from the same blocks, hence the same configurations; not computed
                # when only the array is needed
                finer_array = build_slices(finer_shape, True)

        else:
            xp = get_array_module(self.device)

            array = xp.zeros(
                self.ensemble_shape + (last_slice - first_slice,) + self.base_shape[1:],
                dtype=get_dtype(complex=False),
            )
            if finer_shape is not None:
                finer_array = xp.zeros(array.shape[:-2] + finer_shape, array.dtype)

            def fill(index, potential):
                # each configuration is used once for both grids: one of a
                # `GPAWPotential` may hold a calculator that is read from a file
                potential = potential._holding_slices_of_units()
                for j, slic in enumerate(
                    potential.generate_slices(first_slice, last_slice)
                ):
                    array[index + (j,)] = slic.array[0]
                if finer_array is None:
                    return
                # after the other slices, to share the atoms sorted for them
                potential = potential._on_finer_grid()
                for j, slic in enumerate(
                    potential.generate_slices(first_slice, last_slice)
                ):
                    finer_array[index + (j,)] = slic.array[0]

            if self.ensemble_shape:
                # `_members` are the members of the ensemble `generate_chunked_slices`
                # made once for all its chunks; without them each build makes its own
                members = _members
                if members is None:
                    members = (
                        (i, wrapped.item()) for i, _, wrapped in self.generate_blocks(1)
                    )

                for i, potential in members:
                    fill(i, potential)

            else:
                fill((), self)

        # The exit planes index the slices of the whole potential; the range keeps
        # those inside it, counted from its first slice. With none left, the exit
        # plane is the last slice of the range. A range starting at the first slice
        # also keeps the entrance plane (-1, the incident wave) of the potential.
        exit_planes = tuple(
            plane - first_slice
            for plane in self.exit_planes
            if first_slice <= plane < last_slice
        ) or (last_slice - first_slice - 1,)
        if first_slice == 0 and -1 in self.exit_planes:
            exit_planes = (-1,) + exit_planes

        kwargs = {}
        if issubclass(self._array_object, PotentialArray):
            # explicit core-loss sites of the built potential are translated by it
            kwargs["z_shift"] = getattr(self, "z_shift", 0.0)

        output_potential = self._array_object(
            array,
            sampling=self._valid_sampling,
            slice_thickness=self.slice_thickness[first_slice:last_slice],
            exit_planes=exit_planes,
            ensemble_axes_metadata=self.ensemble_axes_metadata,
            **kwargs,
        )
        if finer_array is not None:
            output_potential._set_finer_array(finer_array)  # type: ignore[attr-defined]
        return output_potential

    def _chunk_builder(self):
        """A function that builds the chunk of the given first and last slice, made
        once per call of `generate_chunked_slices`, so that whatever the chunks
        share is made once rather than for each."""
        potential = self._on_own_grid()
        return lambda first_slice, last_slice: potential.build(
            first_slice=first_slice, last_slice=last_slice, lazy=False
        )

    def _slice_chunk_ranges(
        self,
        first_slice: int,
        last_slice: int,
        chunk_size: int | str,
        ensemble_shape: tuple[int, ...],
        gpts: Optional[tuple[int, int]] = None,
    ) -> list[tuple[int, int]]:
        """The ranges of slices that `generate_chunked_slices` builds as chunks, and
        a lazy `build` makes dask chunks of, for a validated slice range.

        ``chunk_size`` is a positive integer or ``"auto"``, which sizes a chunk by the
        memory budget, pricing a slice of the ensemble ``ensemble_shape`` that the
        chunk holds, with `gpts` points if they are not those of the field (see
        `validate_slice_chunk_size`)."""
        from abtem.core.chunks import (
            estimate_potential_chunk_size,
            generate_chunks,
        )

        if validate_slice_chunk_size(chunk_size) == "auto":
            chunk_size = estimate_potential_chunk_size(
                ensemble_shape + (gpts or self.base_shape[1:]), self.device
            )

        # Cap so the whole range is one chunk when it fits in the budget,
        # then distribute evenly so the last chunk is never smaller than
        # necessary (equal_sized_chunks inside generate_chunks handles this).
        chunk_size = min(chunk_size, last_slice - first_slice)

        return list(
            generate_chunks(
                last_slice - first_slice, chunks=chunk_size, start=first_slice
            )
        )

    def generate_chunked_slices(
        self,
        first_slice: int = 0,
        last_slice: Optional[int] = None,
        chunk_size: int | str = "auto",
    ):
        """
        Generate the slices in memory-budgeted chunks.

        Each chunk is built eagerly with ``build(chunk_start, chunk_end,
        lazy=False)``, so it has the sampling and ensemble axes of the built
        field. The caller discards a chunk after use, which bounds the memory
        (on a GPU, the VRAM) held at once to one chunk instead of the whole
        potential that ``build()`` returns. The GPAW magnetic builders compute their
        field once, on the first chunk, and keep its slices for the others.

        Parameters
        ----------
        first_slice : int, optional
            Index of the first slice.
        last_slice : int, optional
            Index of the last slice.
        chunk_size : int or str, optional
            Number of slices per chunk. ``"auto"`` selects based on the
            configured memory budget (``dask.chunk-size`` on CPU,
            ``dask.chunk-size-gpu`` on GPU), priced for a chunk that holds
            every member of the ensemble. Can also be set globally via the
            ``potential.slice-chunk-size`` configuration key.

        Yields
        ------
        FieldArray
            An eagerly computed chunk of contiguous slices, of the class this
            builder builds (``PotentialArray`` for a potential), with exit planes
            counted from its first slice.
        """
        validate_slice_chunk_size(chunk_size)
        return self._generate_chunked_slices(first_slice, last_slice, chunk_size)

    def _generate_chunked_slices(
        self, first_slice: int, last_slice: Optional[int], chunk_size: int | str
    ):
        first_slice, last_slice = self._slice_range(first_slice, last_slice)

        exit_plane_after = self._exit_plane_after
        build_chunk = self._chunk_builder()

        # A chunk holds every member of the ensemble.
        for chunk_start, chunk_end in self._slice_chunk_ranges(
            first_slice, last_slice, chunk_size, self.ensemble_shape
        ):
            chunk = build_chunk(chunk_start, chunk_end)

            # A chunk keeps only the exit planes inside its range, counted from
            # its first slice: build() would add the entrance plane to the first
            # range and, with none in range, the range's last slice.
            chunk._exit_planes = tuple(
                np.where(exit_plane_after[chunk_start:chunk_end])[0]
            )

            yield chunk


def _plane_frame(atoms: Atoms, plane, small_cell_components: float = 0.0) -> np.ndarray:
    """The linear map `rotate_atoms_to_plane` applies to the positions of
    `atoms`, acting on row vectors. Cell components smaller than
    `small_cell_components` are zeroed first, as `orthogonalize_cell` does
    before it rotates the atoms."""
    if plane == "xy":
        return np.eye(3)
    atoms = atoms.copy()
    if small_cell_components:
        cell = np.array(atoms.cell)
        cell[np.abs(cell) < small_cell_components] = 0.0
        atoms.set_cell(cell)
    return _rotate_atoms_to_plane(atoms, plane)[1]


def _pad_atoms_marking_images(
    atoms: Atoms, margins: tuple[float, float, float]
) -> tuple[Atoms, np.ndarray]:
    """`pad_atoms`, and a mask that is True for the atoms of the result that are
    the given atoms rather than images `pad_atoms` added."""
    tagged = atoms.copy()
    tagged.set_array("abtem_pad_index", np.arange(len(atoms)))
    padded = pad_atoms(tagged, margins=margins)
    index = padded.arrays.pop("abtem_pad_index")
    # An image is the given atom shifted by a nonzero multiple of the cell
    # lengths along a padded axis; the given atom itself is not shifted.
    lengths = np.diag(np.array(atoms.cell))
    shifts = np.round((padded.positions - atoms.positions[index]) / lengths)
    return padded, np.all(shifts == 0.0, axis=1)


def _in_cell(atoms: Atoms) -> np.ndarray:
    """A mask of the atoms in the half-open cell, by the interval `atoms_in_cell`
    uses without a margin."""
    scaled_positions = atoms.positions / np.diag(np.array(atoms.cell))
    return np.all(
        (scaled_positions >= -1e-12) & (scaled_positions < 1.0 - 1e-12), axis=1
    )


def _fold_far_outside_faces(atoms: Atoms) -> None:
    """Wrap along z, in place, the atoms more than `FACE_SLICE_WARNING_DISTANCE`
    outside the orthogonal cell along z, onto their image in the cell."""
    height = float(atoms.cell[2, 2])
    z = atoms.positions[:, 2]
    far = _far_outside_faces(z, height)
    z[far] = np.mod(z[far], height)


def _given_configurations(frozen_phonons: BaseFrozenPhonons) -> list[Atoms]:
    """The atoms an ensemble is given, as far as they are known without
    computing anything: every member of an AtomsEnsemble whose trajectory is in
    memory, none of a lazily read one, otherwise the atoms the ensemble
    displaces."""
    trajectory = getattr(frozen_phonons, "trajectory", None)
    if trajectory is None:
        return [frozen_phonons.atoms]
    if isinstance(trajectory, np.ndarray):
        return list(trajectory.ravel())
    return []


def _heights_along_plane_normal(atoms: Atoms, plane) -> tuple[np.ndarray, float]:
    """The heights of the atoms of an orthogonal cell along the axis that
    `rotate_atoms_to_plane` turns along z, and the cell's height along it, as
    they are given: the rotation wraps every atom into the cell. Reversing the
    axis (z to height - z) does not change how far outside the cell an atom is."""
    if plane == "xy":
        return atoms.positions[:, 2], float(np.array(atoms.cell)[2, 2])
    frame = _rotate_atoms_to_plane(Atoms(cell=atoms.cell), plane)[1]
    axis = int(np.argmax(np.abs(frame[:, 2])))
    return atoms.positions[:, axis], float(np.array(atoms.cell)[axis, axis])


def _warn_if_given_atoms_far_outside_along_z(
    configurations: Sequence[Atoms], plane="xy"
) -> None:
    """Warn about the atoms given more than `FACE_SLICE_WARNING_DISTANCE`
    outside the cell along z of a non-periodic potential that does not
    transform its cell, or only rotates it to `plane`. They are folded into the
    cell as images of the repeated structure, which is unlikely to be meant if
    the cell should enclose them."""
    counts = []
    for atoms in configurations:
        heights, height = _heights_along_plane_normal(atoms, plane)
        counts.append(int(_far_outside_faces(heights, height).sum()))
    if not any(counts):
        return

    warnings.warn(
        f"{max(counts)} atom(s) are given more than {FACE_SLICE_WARNING_DISTANCE} "
        f"Å outside the cell along z (0 to {height:.4g} Å). A non-periodic "
        "potential is cut out of the repeated structure, so they are taken as "
        "their images in the cell. If the cell should enclose them, make it "
        "taller.",
        stacklevel=_stacklevel_outside_package(),
    )


class _FieldBuilderFromAtoms(_FieldBuilder):
    # _sliced_atoms is derived state: get_sliced_atoms() builds it lazily from
    # the atoms, the slicing and the cell, all of which are compared already.
    # Declared here, where the attribute is created, so that Potential,
    # MagneticField and VectorPotential all inherit it rather than one of them
    # carrying it for the others. Without it a built field stopped comparing
    # equal to an identical unbuilt one, i.e. equality depended on whether a
    # result had been computed.
    #
    # The exclusion is blunt, and deliberately so for now. get_sliced_atoms()
    # returns this object rather than a copy, so a caller who mutates what it
    # returned changes what the field builds while `==` still reports equal.
    # Both cache classes compare correctly (SliceIndexedAtoms for
    # projection="infinite", SlicedAtoms for "finite"), so the exclusion gives
    # up a real check on either path. Comparing derived state only when both
    # operands have it is the better rule, and belongs with the same question
    # for lazy arrays -- both are abTEM issue #413 -- rather than here.
    _eq_exclude = ("_sliced_atoms",)

    def __init__(
        self,
        atoms: Atoms | BaseFrozenPhonons,
        array_object: Type[FieldArray],
        gpts: Optional[int | tuple[int, int]] = None,
        sampling: Optional[float | tuple[float, float]] = None,
        slice_thickness: Optional[float | tuple[float, ...]] = None,
        exit_planes: Optional[int | tuple[int, ...]] = None,
        plane: (
            str | tuple[tuple[float, float, float], tuple[float, float, float]]
        ) = "xy",
        origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
        box: Optional[tuple[float, float, float]] = None,
        periodic: bool = True,
        integrator=None,
        device: Optional[str] = None,
        num_slices: Optional[int] = None,
        commensurate: bool = True,
        z_shift: Optional[float] = None,
    ):
        self._frozen_phonons = _validate_frozen_phonons(atoms)
        for configuration in _given_configurations(self._frozen_phonons):
            _check_finite_positions(configuration)
        self._integrator = integrator
        self._sliced_atoms: Optional[BaseSlicedAtoms] = None
        self._array_object = array_object

        (
            gpts,
            sampling,
            slice_thickness,
            gpts_is_default,
            z_shift,
        ) = _resolve_grid_and_slicing(
            self._frozen_phonons,
            gpts=gpts,
            sampling=sampling,
            slice_thickness=slice_thickness,
            num_slices=num_slices,
            commensurate=commensurate,
            box=box,
            plane=plane,
            origin=origin,
            periodic=periodic,
            z_shift=z_shift,
            splits_planes=(
                integrator.finite
                or not isinstance(self._frozen_phonons, DummyFrozenPhonons)
            ),
        )
        self._z_shift = float(z_shift)

        super().__init__(
            array_object=array_object,
            gpts=gpts,
            sampling=sampling,
            cell=self._frozen_phonons.cell,
            slice_thickness=slice_thickness,
            exit_planes=exit_planes,
            device=device,
            plane=plane,
            origin=origin,
            box=box,
            periodic=periodic,
        )
        # Without a `gpts` or `sampling` the grid is a default: waves that have a
        # `gpts` or `sampling` of their own override it, see `Grid.match`.
        self.grid._gpts_is_default = gpts_is_default

        # Every build folds atoms given far outside along z into the cell; this
        # says so where the potential is made, which names the caller's line for
        # a lazy build too. A builder rebuilt from this one (a lazy block) does
        # not repeat it. The members of a lazily read trajectory are not known
        # here; each block checks its own as it is made (_from_partitioned_args).
        if not _box_strain_warning_suppressed.get() and self._reports_given_atoms():
            _warn_if_given_atoms_far_outside_along_z(
                _given_configurations(self._frozen_phonons), self.plane
            )

    def _copy_kwargs(self, exclude: tuple[str, ...] = (), cls=None) -> dict:
        # A copy is given the grid and the slicing as they were resolved, i.e. its
        # gpts and slice thicknesses, which it uses exactly as given.
        return super()._copy_kwargs(
            exclude=tuple(exclude) + ("num_slices", "commensurate"), cls=cls
        )

    def _chunk_builder(self):
        # Each build of an ensemble makes its members again, and with them the
        # slicing of their atoms, which the members keep: the chunks of one call
        # share one set of members.
        if not self.ensemble_shape:
            return super()._chunk_builder()

        potential = self._on_own_grid()
        members = [
            (index, wrapped.item())
            for index, _, wrapped in potential.generate_blocks(1)
        ]
        return lambda first_slice, last_slice: potential.build(
            first_slice=first_slice,
            last_slice=last_slice,
            lazy=False,
            _members=members,
        )

    def _reports_given_atoms(self) -> bool:
        """Whether atoms given far outside the cell along z are reported: for a
        non-periodic potential that uses its cell as it is or only rotates it to
        the plane. A cut cell (`cut_cell`) folds them silently."""
        if self.periodic:
            return False
        if not self._requires_cell_transform():
            return True
        # The rotate-only path of _transform_atoms.
        cell = self._frozen_phonons.cell
        if not (
            is_cell_orthogonal(cell)
            and self.plane != "xy"
            and tuple(self.origin) == (0.0, 0.0, 0.0)
        ):
            return False
        rotated = _rotate_atoms_to_plane(Atoms(cell=cell), self.plane)[0]
        return tuple(np.diag(rotated.cell)) == self.box

    @property
    def frozen_phonons(self) -> BaseFrozenPhonons:
        """Ensemble of atomic configurations representing frozen phonons."""
        return self._frozen_phonons

    @property
    def num_configurations(self) -> int:
        """Size of the ensemble of atomic configurations representing frozen phonons."""
        return len(self.frozen_phonons)

    @property
    def integrator(self):
        """The integrator determining how the projection integrals for each slice is
        calculated."""
        return self._integrator

    def _requires_cell_transform(self) -> bool:
        """Whether the atoms are transformed (rotated, translated, repeated or
        strained) to fill the potential."""
        return _require_cell_transform(
            self._frozen_phonons.cell,
            box=self.box,
            plane=self.plane,
            origin=self.origin,
        )

    def _folds_atoms_far_outside_along_z(self) -> bool:
        """Whether atoms given in the potential's own cell, more than
        `FACE_SLICE_WARNING_DISTANCE` outside it along z, are folded into the cell
        (`_fold_far_outside_faces`) when the slices are built: for a non-periodic
        potential that is not cut from a transformed cell
        (`_reports_given_atoms`) and whose integrator is infinite. A finite one
        wraps them by its margins."""
        return self._reports_given_atoms() and not self.integrator.finite

    def _cutoffs(self):
        atoms = self.frozen_phonons.atoms
        unique_numbers = np.unique(atoms.numbers)
        return tuple(
            self._integrator.cutoff(chemical_symbols[number])
            for number in unique_numbers
        )

    @property
    def z_shift(self) -> float:
        """
        The translation along z [Å] that the potential applies to its atoms, after
        they are placed in its box and before they are sliced, wrapping them (the
        atoms are periodic along z). By default the commensurate slicing chooses it,
        by the rule of `abtem.slicing.commensurate_slicing`. It is zero when the
        slicing is given, the atoms are not periodic along z, or a non-periodic
        potential would lose atoms of its box by it.
        Another potential made with this one's `slice_thickness` needs its `z_shift`
        too.

        The potential slices its atoms, `get_transformed_atoms(translate=True)` and
        the configurations of `to_atoms_ensemble`, translated by it. The atoms of
        `get_transformed_atoms()` are not: that is the frame in which explicit
        scattering sites of the core-loss simulations are given, and they translate
        the sites by `z_shift` themselves.
        """
        return self._z_shift

    def get_transformed_atoms(self, translate: bool = False):
        """
        The atoms used in the multislice algorithm, transformed to the given plane,
        origin and box.

        Parameters
        ----------
        translate : bool, optional
            If False (default), the atoms are placed in the box as in abTEM 1.1, in
            the frame of the atoms given. This is the frame that explicit scattering
            sites of the core-loss simulations are given in. If True, the atoms are
            also translated along z by `z_shift`, as the potential slices them, so
            that they go with `slice_thickness` and the slices.

        Returns
        -------
        transformed_atoms : Atoms
            Transformed atoms.
        """
        atoms = self._transform_atoms(translate=translate)[0]
        atoms.arrays.pop(SOURCE_INDEX, None)
        return atoms

    def _margins(self) -> tuple[float, float, float]:
        """The margin the integrator needs along each axis beyond the cell.

        A real-space finite integrator needs every atom within its cutoff of
        the cell in all three directions. One built by FFT in-plane already
        sees the in-plane neighbours through the periodic build, so it needs
        them along z only, and an infinite projection needs none at all.
        """
        if not self.integrator.finite:
            return (0.0, 0.0, 0.0)

        cutoffs = self._cutoffs()
        margin = max(cutoffs) if len(cutoffs) else 0.0

        if self.integrator.periodic:
            return (0.0, 0.0, margin)

        return (margin, margin, margin)

    def _transform_atoms(
        self, translate: bool = True
    ) -> tuple[Atoms, bool, np.ndarray]:
        """The atoms as `_place_atoms` places them, translated along z by the
        `z_shift` unless `translate` is False."""
        z_shift = self._z_shift if translate else 0.0
        atoms, is_cut, frame = self._place_atoms(z_shift)
        # Atoms cut out of the repeated structure are cut at the translated origin
        # instead (see `_place_atoms`): the atoms beyond a face are kept, and not
        # wrapped.
        if z_shift != 0.0 and not is_cut:
            _translate_along_z(atoms, z_shift)
        return atoms, is_cut, frame

    def _place_atoms(self, z_shift: float = 0.0) -> tuple[Atoms, bool, np.ndarray]:
        """The transformed atoms; whether they were cut out of a larger
        repeated structure, in which case they already carry the integrator's
        margin and must not be padded again; and the linear map from the
        Cartesian axes of the frozen phonons' atoms to those of the transformed
        atoms, acting on row vectors.

        Each transformed atom carries, in the ``SOURCE_INDEX`` array, the index
        of the atom of the frozen phonons' atoms it is a copy of.
        """
        atoms = self.frozen_phonons.atoms.copy()
        atoms.set_array(SOURCE_INDEX, np.arange(len(atoms)))

        # An orthogonal cell that only changes plane is rotated, as long as the
        # rotated cell is the box and there is no origin to translate it by.
        if (
            is_cell_orthogonal(atoms.cell)
            and self.plane != "xy"
            and tuple(self.origin) == (0.0, 0.0, 0.0)
        ):
            rotated, frame = _rotate_atoms_to_plane(atoms, self.plane)
            if tuple(np.diag(rotated.cell)) == self.box:
                return rotated, False, frame

        # `diag(atoms.cell) == self.box` is not by itself proof the cell is
        # orthogonal: for a near-orthorhombic cell with off-diagonal noise
        # below ~2e-8 relative, best_orthogonal_cell's box norms round to
        # the exact diagonal entries in float64 (see the matching guard in
        # atoms.py's orthogonalize_cell). _require_cell_transform checks
        # is_cell_orthogonal first, so such noisy cells still reach
        # orthogonalize_cell below instead of being silently used as-is.
        if _require_cell_transform(
            atoms.cell, box=self.box, plane=self.plane, origin=self.origin
        ):
            if self.periodic:
                plane_frame = _plane_frame(
                    atoms, self.plane, small_cell_components=1e-6
                )
                atoms, affine = orthogonalize_cell(
                    atoms,
                    box=self.box,
                    plane=self.plane,
                    origin=self.origin,
                    return_transform_matrix=True,
                    allow_transform=True,
                )
                return atoms, False, plane_frame @ affine
            else:
                # The margin comes from the larger repeated structure, so it
                # is the true neighbourhood of a cell that need not be
                # commensurate with it. Periodic padding on top of it added
                # images of the margin atoms -- in-plane, where an FFT build
                # also wraps them, and in depth -- and inflated the potential
                # of a transformed non-periodic cell many times over. An
                # infinite projection's cutoff is infinite, which cut every
                # atom; it needs no margin.
                plane_frame = _plane_frame(atoms, self.plane)
                # The translation along z of the potential's frame moves the box
                # the other way in the atoms' frame, where its z axis is the third
                # column of the frame (a rotation, as a cut cell is not strained).
                origin = np.asarray(self.origin, dtype=float) - (
                    z_shift * plane_frame[:, 2]
                )
                atoms = cut_cell(
                    atoms,
                    cell=self.box,
                    plane=self.plane,
                    origin=tuple(origin),
                    margin=self._margins(),
                )
                return atoms, True, plane_frame

        return atoms, False, np.eye(3)

    def _displace(self, atoms: Atoms, frame: np.ndarray) -> Atoms:
        """The frozen phonons' displacement of atoms this potential transformed,
        as an object this potential owns."""
        displaced = self.frozen_phonons._randomize_transformed(atoms, frame)
        if displaced is not atoms:
            # Only `atoms` is known to be this potential's own copy; an
            # ensemble may return an object it keeps, such as a stored
            # configuration, which the wrap below must not change.
            displaced = displaced.copy()
        return displaced

    def _configuration(self) -> tuple[Atoms, Atoms, tuple[float, float, float]]:
        """This configuration of the atoms; the atoms as they are sliced; and
        the margin the integrator needs beyond the cell along each axis.

        The configuration is the transformed atoms, displaced, and wrapped
        into the cell when the potential is periodic. When it is non-periodic,
        atoms given outside the cell are images of the repeated structure it is
        cut from, and are folded into the cell before they are displaced: the
        atoms that the padding does not keep with all their images
        (`_wrap_far_atoms`) are wrapped along the axes the integrator pads, and
        for the infinite projection, which does not pad, the atoms given more
        than `FACE_SLICE_WARNING_DISTANCE` outside the cell along z are wrapped
        along z. An atom closer to a face than that keeps its position, and the
        infinite projection puts it in the face slice, as it does an atom the
        frozen phonons displace out of the cell. The atoms to slice add the
        atoms within the margin outside the cell: images of the configuration
        for a periodic potential, and for a non-periodic one the surrounding
        atoms, displaced independently of those in the cell.
        """
        atoms, is_cut, frame = self._transform_atoms()
        margins = self._margins()

        if self.periodic:
            atoms = self._displace(atoms, frame)
            # Shared with SliceIndexedAtoms, which applies the same wrap to the
            # atoms it is handed directly -- e.g. explicit core-loss ``sites``
            # and CrystalPotential's tiled atoms, which do not come through
            # here. In place, because _displace returns atoms this potential
            # owns: neither the atoms the potential stores nor an object the
            # frozen phonons keep can be reached from here.
            configuration = wrap_and_snap_atoms(atoms, copy=False)
            # Repeats exactly the axes with a nonzero margin. A periodic
            # potential's atoms are never cut.
            return configuration, pad_atoms(configuration, margins=margins), margins

        # A non-periodic potential is displaced after padding, so that the
        # atoms in the margin are displaced independently of those in the
        # cell. A cut cell already holds the margin cut_cell supplied.
        if is_cut:
            in_cell = _in_cell(atoms)
        else:
            # The images of an atom given outside the cell come from pad_atoms,
            # which does not reach an atom given far outside: in-plane for a
            # real-space integrator (the build is periodic in-plane), and along
            # z for every finite one.
            directions = ("" if self.integrator.periodic else "xy") + (
                "z" if self.integrator.finite else ""
            )
            _wrap_far_atoms(atoms, margins, directions)
            if not self.integrator.finite:
                _fold_far_outside_faces(atoms)
            atoms, in_cell = _pad_atoms_marking_images(atoms, margins)

        atoms = self._displace(atoms, frame)

        if len(atoms) == len(in_cell):
            configuration = atoms[in_cell]
        else:
            # The frozen phonons returned a different number of atoms.
            configuration = atoms.copy()

        return configuration, atoms, margins

    def _prepare_atoms(self):
        _, atoms, margins = self._configuration()
        atoms.arrays.pop(SOURCE_INDEX, None)

        if self.integrator.finite:
            sliced_atoms = SlicedAtoms(
                atoms=atoms,
                slice_thickness=self.slice_thickness,
                z_padding=margins[2],
            )
        else:
            sliced_atoms = SliceIndexedAtoms(
                atoms=atoms,
                slice_thickness=self.slice_thickness,
                # Non-periodic potentials are randomised after padding and are
                # deliberately never wrapped; see the note in
                # SliceIndexedAtoms.__init__.
                wrap=self.periodic,
            )

        return sliced_atoms

    def to_atoms_ensemble(self) -> AtomsEnsemble | EnergyResolvedAtomsEnsemble:
        """
        The atomic configurations this potential simulates, one for each frozen
        phonon configuration.

        Each configuration is the atoms in the potential's box: transformed to
        its plane, origin and box, translated along z by `z_shift`, displaced by the
        frozen phonons, and wrapped into the box when the potential is periodic, so
        that they go with the slices (`get_transformed_atoms(translate=True)` is the
        undisplaced atoms of the same frame). A potential built from a
        configuration alone, with this potential's `gpts` (as
        ``gpts=potential.gpts``; a `sampling` that derives the grid from the atoms,
        such as a numeric one, may give the displaced atoms another grid)
        and the same slicing, projection and `periodic`, and the default plane,
        origin and box, reproduces that configuration's member of this
        potential's ensemble. A non-periodic potential whose integrator is
        real-space in-plane (quadrature) first wraps in-plane the given atoms
        that the padding does not keep with all their images.

        The exception is a non-periodic potential with a finite projection.
        It also integrates the atoms within its cutoff outside the box, each
        displaced independently, which are not part of a configuration; a
        potential built from a configuration uses images of the configuration's
        own atoms there instead.

        Iterating the frozen phonons gives configurations of the untransformed
        atoms instead, which are different ones whenever the potential
        transforms the cell.

        Returns
        -------
        atoms_ensemble : AtomsEnsemble or EnergyResolvedAtomsEnsemble
            An :class:`~abtem.inelastic.phonons.EnergyResolvedAtomsEnsemble` for
            frozen phonons of that type, with its energies and axes, otherwise an
            :class:`~abtem.inelastic.phonons.AtomsEnsemble` with the axes of the
            frozen phonons.

        Raises
        ------
        NotImplementedError
            For frozen phonons with more than one ensemble axis, other than an
            :class:`~abtem.inelastic.phonons.EnergyResolvedAtomsEnsemble`.
        """
        frozen_phonons = self.frozen_phonons

        def configuration(potential):
            atoms = potential._configuration()[0]
            atoms.arrays.pop(SOURCE_INDEX, None)
            return atoms

        if not self.ensemble_shape:
            return AtomsEnsemble([configuration(self)])

        if len(self.ensemble_shape) > 1 and not isinstance(
            frozen_phonons, EnergyResolvedAtomsEnsemble
        ):
            raise NotImplementedError(
                f"The frozen phonons have {len(self.ensemble_shape)} ensemble "
                "axes; configurations can be returned for one axis, or for an "
                "EnergyResolvedAtomsEnsemble."
            )

        configurations = np.empty(self.ensemble_shape, dtype=object)
        for index, _, wrapped in self.generate_blocks(1):
            itemset(configurations, index, configuration(wrapped.item()))

        axes_metadata = [copy.deepcopy(axis) for axis in self.ensemble_axes_metadata]

        if isinstance(frozen_phonons, EnergyResolvedAtomsEnsemble):
            return EnergyResolvedAtomsEnsemble(
                configurations,
                energies=frozen_phonons.energies,
                ensemble_mean=frozen_phonons.ensemble_mean,
                ensemble_axes_metadata=axes_metadata,
            )

        return AtomsEnsemble(
            list(configurations),
            ensemble_mean=frozen_phonons.ensemble_mean,
            ensemble_axes_metadata=axes_metadata,
        )

    def get_sliced_atoms(self) -> BaseSlicedAtoms:
        """
        The atoms grouped into the slices given by the slice thicknesses.

        Returns
        -------
        sliced_atoms : BaseSlicedAtoms
        """
        if self._sliced_atoms is not None:
            return self._sliced_atoms

        self._sliced_atoms = self._prepare_atoms()

        return self._sliced_atoms

    def generate_slices(
        self,
        first_slice: int = 0,
        last_slice: Optional[int] = None,
        return_depth: float = False,
    ):
        """
        Generate the slices for the potential.

        Parameters
        ----------
        first_slice : int, optional
            Index of the first slice of the generated potential.
        last_slice : int, optional
            Index of the last slice of the generated potential.
        return_depth : bool
            If True, return the depth of each generated slice.

        Yields
        ------
        slices : generator of numpy.ndarray
            Generator for the array of slices.
        """
        first_slice, last_slice = self._slice_range(first_slice, last_slice)

        xp = get_array_module(self.device)

        sliced_atoms = self.get_sliced_atoms()

        exit_plane_after = self._exit_plane_after

        cumulative_thickness = np.cumsum(self.slice_thickness)

        for start, stop in generate_chunks(
            last_slice - first_slice, chunks=1, start=first_slice
        ):
            if stop - start > 1:
                array = xp.zeros(
                    (stop - start,) + self.base_shape[1:],
                    dtype=get_dtype(complex=False),
                )
            else:
                array = None

            for i, slice_idx in enumerate(range(start, stop)):
                atoms = sliced_atoms.get_atoms_in_slices(slice_idx)

                new_array = self._integrator.integrate_on_grid(
                    atoms,
                    a=sliced_atoms.slice_limits[slice_idx][0],
                    b=sliced_atoms.slice_limits[slice_idx][1],
                    gpts=self.gpts,
                    sampling=self.sampling,
                    device=self.device,
                )

                if array is not None:
                    array[i] += new_array
                else:
                    array = new_array[None]

            if array is None:
                array = xp.zeros(
                    (stop - start,) + self.base_shape[1:],
                    dtype=get_dtype(complex=False),
                )

            # array -= array.min()

            exit_planes = tuple(np.where(exit_plane_after[start:stop])[0])

            potential_array = self._array_object(
                array,
                slice_thickness=self.slice_thickness[start:stop],
                exit_planes=exit_planes,
                extent=self.extent,
            )

            if return_depth:
                depth = cumulative_thickness[stop - 1]
                yield depth, potential_array
            else:
                yield potential_array

    @property
    def ensemble_axes_metadata(self):
        return self.frozen_phonons.ensemble_axes_metadata

    @property
    def ensemble_shape(self) -> tuple[int, ...]:
        return self.frozen_phonons.ensemble_shape

    @classmethod
    def _from_partitioned_args_func(
        cls, *args, frozen_phonons_partial, check_given_atoms=False, **kwargs
    ):
        args = unpack_blockwise_args(args)

        frozen_phonons = frozen_phonons_partial(*args)
        frozen_phonons = frozen_phonons.item()

        # The box was reported when the potential was constructed.
        with _box_strain_warning_silenced():
            new_potential = cls(frozen_phonons, **kwargs)

        # The members of a lazily read trajectory, which the construction could
        # not check, are known now: once per block, not per slice.
        if check_given_atoms:
            _warn_if_given_atoms_far_outside_along_z(
                _given_configurations(frozen_phonons), new_potential.plane
            )

        ndims = max(len(new_potential.ensemble_shape), 1)
        new_potential = _wrap_with_array(new_potential, ndims)
        return new_potential

    def _from_partitioned_args(self, *args, **kwargs):
        frozen_phonons_partial = self.frozen_phonons._from_partitioned_args()
        # integrator is excluded from the deep-copied kwargs and passed through
        # by reference: generate_blocks()/ensemble_blocks() reconstruct a fresh
        # Potential per ensemble member, and integrators (e.g.
        # QuadratureProjectionIntegrals) lazily cache per-symbol projection
        # tables and, on GPU, device-resident arrays specifically so repeated
        # calls across many slices don't re-upload them (see the PR #309
        # discussion in integrals.py). Deep-copying the integrator per member
        # silently defeats that cache for every single ensemble member -- on
        # GPU this means a real device-to-device copy of the cached arrays for
        # every member, for no benefit, since the copy is used once and
        # discarded.
        kwargs = self._copy_kwargs(exclude=("atoms", "sampling", "integrator"))
        kwargs["integrator"] = self.integrator

        return partial(
            self._from_partitioned_args_func,
            frozen_phonons_partial=frozen_phonons_partial,
            check_given_atoms=isinstance(
                getattr(self.frozen_phonons, "trajectory", None), da.Array
            )
            and self._reports_given_atoms(),
            **kwargs,
        )

    def _partition_args(self, chunks: Optional[Chunks] = None, lazy: bool = True):
        if chunks is None:
            chunks = (1,)

        return self.frozen_phonons._partition_args(chunks, lazy=lazy)


class _PotentialBuilder(_FieldBuilder, BasePotential):
    # On the finer grid of the transmission functions, the grid points of the
    # potential it was made from (see `_on_finer_grid`).
    _coarse_gpts: Optional[tuple[int, int]] = None
    _coarse_grid: bool = False

    @property
    def coarse_grid(self) -> bool:
        """Whether the transmission functions are evaluated on the grid of the
        potential rather than on a finer one, before and after building it."""
        return self._coarse_grid

    def _on_own_grid(self):
        if self.coarse_grid:
            return self
        new = copy.copy(self)
        new._coarse_grid = True
        return new

    def _evaluates_finer_grid(self) -> bool:
        return (
            not self.coarse_grid
            and self._coarse_gpts is None
            and transmission_oversampling() > 1.0
            # without an aperture the transmission function has modulus one on the
            # grid of the waves, which limiting it to that grid would change
            and float(config.get("antialias.cutoff")) < 1.0
        )

    def _finer_gpts(self) -> tuple[int, int]:
        """The grid points of the finer grid of the transmission functions."""
        return finer_gpts(self._valid_gpts, transmission_oversampling())

    def _on_finer_grid(self):
        """This potential with its slices on the finer grid of the transmission
        functions, with the frequencies beyond its own grid."""
        finer = copy.copy(self)
        finer._coarse_gpts = self._valid_gpts
        finer._grid = Grid(
            extent=self.extent, gpts=self._finer_gpts(), lock_extent=True
        )
        return finer

    def _finer_grid_integrator(
        self, integrator: FieldIntegrator
    ) -> FieldIntegrator:
        """The integrator for this potential's grid, which may be the finer one."""
        if self._coarse_gpts is None:
            return integrator
        return FinerGridIntegrator(integrator, self._coarse_gpts)

    def _finer_grid_fields(self, first_slice: int, last_slice: int):
        """The half spectrum and the real-space field (either may be None) that add up
        to each slice on the finer grid."""
        for slic in self._on_finer_grid().generate_slices(first_slice, last_slice):
            yield None, slic.array[0]

    def _finer_grid_transmission(self) -> FinerGridTransmission:
        return finer_grid_transmission(
            self._valid_gpts, self._valid_sampling, self._finer_gpts(), self.device
        )

    def _transmission_frequencies(
        self, energies: Sequence[float], first_slice: int, last_slice: int
    ):
        """The frequencies inside the aperture of the transmission function of each
        slice (see `FinerGridTransmission.frequencies`), one for each energy."""
        transmission = self._finer_grid_transmission()
        sigmas = [float(energy2sigma(energy)) for energy in energies]
        for spectrum, field in self._finer_grid_fields(first_slice, last_slice):
            # it overwrites the spectrum
            copies = [
                spectrum if spectrum is None else spectrum.copy() for _ in sigmas[1:]
            ] + [spectrum]
            yield tuple(
                transmission.frequencies(spectrum, field, sigma)
                for spectrum, sigma in zip(copies, sigmas)
            )

    def _transmission_functions(self, energy, frequencies, first_slice: int):
        """The transmission functions with the given frequencies, of the slices from
        `first_slice`."""
        transmission = self._finer_grid_transmission()
        exit_plane_after = self._exit_plane_after
        for i, kept in enumerate(frequencies, start=first_slice):
            slic = TransmissionFunction(
                transmission.from_frequencies(kept)[None],
                slice_thickness=self.slice_thickness[i : i + 1],
                extent=self.extent,
                energy=energy,
            )
            slic._exit_planes = tuple(np.where(exit_plane_after[i : i + 1])[0])
            yield slic

    def generate_transmission_functions(
        self, energy: float, first_slice: int = 0, last_slice: Optional[int] = None
    ):
        if not self._evaluates_finer_grid():
            yield from super().generate_transmission_functions(
                energy, first_slice, last_slice
            )
            return

        first_slice, last_slice = self._slice_range(first_slice, last_slice)
        frequencies = self._transmission_frequencies((energy,), first_slice, last_slice)
        yield from self._transmission_functions(
            energy, (kept for (kept,) in frequencies), first_slice
        )


def _share_transmission_functions(
    potential: BasePotential, energies: Sequence[float]
) -> BasePotential:
    """`potential`, which evaluates its transmission functions on a finer grid, for
    tasks that propagate waves of one of `energies` through it: the tasks share what
    they need of it (see `_SharedTransmissionFunctions`).

    The tasks of a crystal share its pool of unit slices already (see
    `CrystalPotential._partition_args`), which is all they need, and a built potential
    holds its slices on the finer grid.
    """
    if isinstance(potential, (CrystalPotential, PotentialArray)):
        return potential
    return _SharedTransmissionFunctions(potential, energies)  # type: ignore[arg-type]


def _evaluate_shared_transmission_functions(
    configuration: BasePotential, energies: Sequence[float]
) -> BasePotential:
    """`_share_transmission_functions` of a potential of one configuration, with what
    is shared evaluated now."""
    shared = _share_transmission_functions(configuration, energies)
    if isinstance(shared, _SharedTransmissionFunctions):
        return shared.evaluate()
    if isinstance(shared, PotentialArray):
        return shared
    assert isinstance(shared, CrystalPotential)
    # its members hold the pool made by partitioning it
    with shared._holding_build_state():
        _, _, member = next(shared.generate_blocks(1))
    return member.item()


class _SharedTransmissionFunctions(BasePotential):
    """`potential` with its transmission functions evaluated once for each of its
    configurations, and shared by the tasks of a lazy graph that propagate waves of one
    of `energies` through it.

    Only the frequencies inside the antialiasing aperture are kept, which take less
    memory than the slices of the built potential for each energy. For more than
    `_MAX_ENERGIES`, the slices on the finer grid are kept instead, about three times
    the memory of the built potential.
    """

    _MAX_ENERGIES = 3

    def __init__(self, potential: _PotentialBuilder, energies, frequencies=None):
        self._potential = potential
        self._energies = tuple(energies)
        # for each configuration of `potential` its slices, and for each slice the
        # frequencies for each energy, or the potential on the finer grid
        self._frequencies = frequencies
        self._grid = potential.grid

    @property
    def _memory(self) -> float:
        """At most the memory it holds, relative to the built potential."""
        if len(self._energies) <= self._MAX_ENERGIES:
            return len(self._energies)
        finer = self._potential._finer_gpts()
        return float(np.prod(finer) / np.prod(self._potential._valid_gpts))

    def evaluate(self) -> _SharedTransmissionFunctions:
        """This potential with what it shares evaluated."""
        potential, frequencies = self._evaluate(self._potential, self._energies)
        return self.__class__(potential, self._energies, frequencies)

    @property
    def device(self):
        return self._potential.device

    @property
    def num_configurations(self):
        return self._potential.num_configurations

    @property
    def exit_planes(self):
        return self._potential.exit_planes

    @property
    def slice_thickness(self):
        return self._potential.slice_thickness

    @property
    def ensemble_shape(self):
        return self._potential.ensemble_shape

    @property
    def ensemble_axes_metadata(self):
        return self._potential.ensemble_axes_metadata

    @property
    def base_axes_metadata(self):
        return self._potential.base_axes_metadata

    def build(self, *args, **kwargs):
        return self._potential.build(*args, **kwargs)

    def generate_slices(self, first_slice: int = 0, last_slice: Optional[int] = None):
        yield from self._potential.generate_slices(first_slice, last_slice)

    def generate_chunked_slices(self, *args, **kwargs):
        yield from self._potential.generate_chunked_slices(*args, **kwargs)

    def _evaluates_finer_grid(self) -> bool:
        return True

    def generate_transmission_functions(
        self, energy: float, first_slice: int = 0, last_slice: Optional[int] = None
    ):
        if self._frequencies is None or energy not in self._energies:
            yield from self._potential.generate_transmission_functions(
                energy, first_slice, last_slice
            )
            return
        first_slice, last_slice = self._slice_range(first_slice, last_slice)
        slices = self._frequencies[0][first_slice:last_slice]
        if len(self._energies) <= self._MAX_ENERGIES:
            e = self._energies.index(energy)
            frequencies = (kept[e] for kept in slices)
        else:
            transmission = self._potential._finer_grid_transmission()
            sigma = float(energy2sigma(energy))
            frequencies = (
                transmission.frequencies(None, field, sigma) for field in slices
            )
        yield from self._potential._transmission_functions(
            energy, frequencies, first_slice
        )

    @classmethod
    def _evaluate(cls, potential, energies):
        frequencies = []
        for _, _, configuration in potential.generate_blocks(1):
            configuration = configuration.item()
            if len(energies) <= cls._MAX_ENERGIES:
                slices = configuration._transmission_frequencies(
                    energies, 0, len(configuration)
                )
            else:
                finer = configuration._on_finer_grid()
                slices = (slic.array[0] for slic in finer.generate_slices())
            frequencies.append(list(slices))
        return potential, frequencies

    @classmethod
    def _evaluate_block(cls, block, potential_partial, energies):
        potential = potential_partial(*unpack_blockwise_args((block,))).item()
        return _wrap_with_array(cls._evaluate(potential, energies), np.ndim(block))

    def _partition_args(self, chunks: Optional[Chunks] = None, lazy: bool = True):
        if chunks is None:
            chunks = self._default_ensemble_chunks

        if lazy and self._frequencies is None:
            (blocks,) = self._potential._partition_args(chunks, lazy=True)
            # One task for each block, which all the tasks that need it depend on. A
            # blockwise layer would be fused into each of them.
            evaluate = dask.delayed(
                partial(
                    self._evaluate_block,
                    potential_partial=self._potential._from_partitioned_args(),
                    energies=self._energies,
                )
            )
            evaluated = [
                da.from_delayed(evaluate(block), (1,) * blocks.ndim, dtype=object)
                for block in blocks.to_delayed().ravel()
            ]
            return (da.concatenate(evaluated) if blocks.ndim else evaluated[0],)

        (blocks,) = self._potential._partition_args(chunks, lazy=False)
        partial_potential = self._potential._from_partitioned_args()

        def member(block, start, stop):
            potential = partial_potential(*unpack_blockwise_args((block,))).item()
            frequencies = self._frequencies
            return potential, None if frequencies is None else frequencies[start:stop]

        paired = np.empty(blocks.shape, dtype=object)
        chunks = validate_chunks(self.ensemble_shape, chunks)
        ranges = chunk_ranges(chunks)[0] if self.ensemble_shape else ((0, 1),)
        for index, (start, stop) in zip(np.ndindex(blocks.shape), ranges):
            itemset(paired, index, member(blocks[index], start, stop))
        return (da.from_array(paired, chunks=1) if lazy else paired,)

    @staticmethod
    def _from_partitioned_args_func(*args, energies):
        ((potential, frequencies),) = unpack_blockwise_args(args)
        new = _SharedTransmissionFunctions(potential, energies, frequencies)
        return _wrap_with_array(new, max(len(new.ensemble_shape), 1))

    def _from_partitioned_args(self):
        return partial(self._from_partitioned_args_func, energies=self._energies)


def _validate_frozen_phonons(atoms):
    if isinstance(atoms, Atoms):
        atoms = atoms.copy()
        atoms.calc = None

    if not hasattr(atoms, "randomize"):
        if isinstance(atoms, (list, tuple)):
            frozen_phonons = AtomsEnsemble(atoms)
        elif isinstance(atoms, Atoms):
            frozen_phonons = DummyFrozenPhonons(atoms)
        else:
            raise ValueError(
                "Frozen phonons should be of types `FrozenPhonons`, `Atoms` or"
                f"`AtomsEnsemble`, not {atoms}"
            )
    else:
        frozen_phonons = atoms

    return frozen_phonons


class Potential(_FieldBuilderFromAtoms, _PotentialBuilder):
    """
    Calculate the electrostatic potential of a set of atoms or frozen phonon
    configurations. The potential is calculated with the Independent Atom Model (IAM)
    using a user-defined parametrization of the atomic potentials.

    Parameters
    ----------
    atoms : ase.Atoms or abtem.FrozenPhonons
        Atoms or FrozenPhonons defining the atomic configuration(s) used in the
        independent atom model for calculating the electrostatic potential(s).
    gpts : one or two int, optional
        Number of grid points in `x` and `y` describing each slice of the potential,
        used exactly as given. Provide either `sampling` or `gpts`.
    sampling : one or two float, optional
        Largest accepted sampling of the potential in `x` and `y` [Å]. Provide
        either `sampling` or `gpts`. The number of grid points is chosen to be
        commensurate with the atom positions, so that translation-equivalent
        atoms are discretized identically: it is the smallest multiple of the
        number of atom-plane periods along each axis that meets the sampling, and
        a fast FFT size (all prime factors in {2, 3, 5, 7}) whenever that is
        compatible with commensurability (see `abtem.slicing.commensurate_gpts`;
        set the configuration option 'grid.round-to-fast-fft' to False for the
        plain commensurate grid). The realized sampling is never coarser than
        requested. Where the commensurate grid would need more than 15 % more grid
        points than the plain grid, or along an axis on which the atoms are not
        periodic (`pbc`), or for an `AtomsEnsemble` or `EnergyResolvedAtomsEnsemble`
        of several independent snapshots (e.g. an MD trajectory), the plain grid is
        used, rounded up to a fast FFT size. With `commensurate=False` the sampling
        gives the plain grid, as for the waves.
        If neither `sampling` nor `gpts` is given, the configured default
        ('potential.sampling', 0.05 Å) is used, but only as a default: waves that
        are matched to the potential adopt it, unless they have a `gpts` or
        `sampling` of their own, which then takes precedence.
    slice_thickness : float or sequence of float, optional
        Largest accepted thickness of the potential slices in the propagation
        direction [Å]. If not given, the configured default
        ('potential.slice-thickness', 1.0 Å) is used. Each atomic plane
        lies inside its own slice, so a slice limit does not cut an atom (except at
        the cell faces), with planes on a lattice along z sliced in equal steps and
        neighbouring planes merged as long as the slice stays within the thickness
        (see `abtem.slicing.commensurate_slice_thickness`). Planes are atoms whose z
        positions agree within 0.2 Å, so with a thickness below that a slice limit
        can fall inside a buckled plane. Atoms that are periodic along z are also
        translated along z so that no plane is in a slice a cell face cuts short
        (see `z_shift`). For
        atoms that are not periodic along the propagation direction, an
        `AtomsEnsemble` or `EnergyResolvedAtomsEnsemble` of several snapshots, or
        with `commensurate=False`,
        the height of the potential is instead divided into the fewest equal
        slices that are no thicker than the thickness.
        The slice thickness may also be given as a sequence of values for each slice,
        which is used exactly as given; an error is raised if the sum of slice
        thicknesses is not equal to the height of the potential. The
        `slice_thickness` of another potential goes with its `z_shift`: give both.
    parametrization : 'lobato' or 'kirkland', optional
        The potential parametrization describes the radial dependence of the potential
        for each element. Two of the most accurate parametrizations are available
        (by Lobato et al. and Kirkland; default is 'lobato').
        See the citation guide for references.
    projection : 'finite' or 'infinite', optional
        If 'finite' the 3D potential is numerically integrated between the slice
        boundaries. If 'infinite' (default), the infinite potential projection of each
        atom will be assigned to a single slice.

        On GPU, ``projection='finite'`` is not bit-reproducible: its radial
        interpolation kernel accumulates overlapping atoms' contributions with
        an atomic add, whose order (and therefore float32 rounding) varies
        from run to run (deviation ~1e-7 relative). ``projection='infinite'``
        has no such accumulation and is deterministic on both CPU and GPU, as
        is ``'finite'`` on CPU. Compare finite-projection GPU results with a
        relative tolerance of at least 1e-6 rather than exact equality, and
        build on CPU (or use ``'infinite'``) where bit-for-bit reproducibility
        matters.
    exit_planes : int or tuple of int, optional
        The `exit_planes` argument can be used to calculate thickness series.
        Providing `exit_planes` as a tuple of int indicates that the tuple contains the
        slice indices after which an exit plane is desired, and hence during a
        multislice simulation a measurement is created. If `exit_planes` is an integer
        `n`, a measurement is collected every `n` slices and after the last slice. The
        first measurement is then taken at the entrance surface (zero thickness),
        before any scattering, so the thickness series has ``1 + ceil(num_slices / n)``
        planes; index it with ``[-1]`` for the exit surface. If `n` exceeds the number
        of slices, only the exit surface is returned and no thickness axis is added.
    plane : str or two tuples of three float, optional
        The plane relative to the provided atoms mapped to `xy` plane of the potential,
        i.e. provided plane is perpendicular to the propagation direction. If string,
        it must be a concatenation of two of 'x', 'y' and 'z'; the default value 'xy'
        indicates that potential slices are cuts along the `xy`-plane of the atoms.
        The atoms are rotated to the plane, never mirrored, so for 'xz', 'yx' and
        'zy' the second axis is reversed (see
        `abtem.atoms.rotate_atoms_to_plane`). The plane may also be specified with two
        arbitrary 3D vectors, which are mapped to the `x` and `y` directions of the
        potential, respectively. The length of the vectors has no influence. If the
        vectors are not perpendicular, the second vector is rotated in the plane to
        become perpendicular to the first. Providing a value of
        ((1., 0., 0.), (0., 1., 0.)) is equivalent to providing 'xy'.
    origin : three float, optional
        The origin relative to the provided atoms mapped to the origin of the potential.
        This is equivalent to translating the atoms. The default is (0., 0., 0.).
    box : three float, optional
        The extent of the potential in `x`, `y` and `z`. If not given this is determined
        from the atoms' cell. If the box size does not match an integer number of the
        atoms' supercell, an affine transformation may be necessary to preserve
        periodicity, determined by the `periodic` keyword. A periodic box must hold at
        least one period of the atoms' cell along each direction (about half the cell
        or more), and is otherwise rejected with a `ValueError`; the atoms are strained
        to fit the box, however large the strain, and a `UserWarning` quotes the stretch
        of each axis and the shear when either exceeds 0.1 %. The same warning is given
        for the box chosen for a non-orthogonal cell when none is given (a box given
        and equal to it is not checked). The box is filled with repetitions of the
        atoms' cell whatever their `pbc`; it never adds vacuum.
    periodic : bool, True
        If a transformation of the atomic structure is required, `periodic` determines
        how the atomic structure is transformed. If True, the periodicity of the Atoms
        is preserved, which may require applying a small affine transformation to the
        atoms. If False, the transformed potential is effectively cut out of a larger
        repeated potential, which may not preserve periodicity. Atoms given outside
        the cell are then images of that repeated structure, folded into the cell,
        except along `z` within 2 Å of a face: such an atom, as frozen phonons
        displace them, is kept where it is, and the infinite projection puts it in
        the face slice. The slice of an atom given outside along `z` therefore jumps
        at 2 Å from the face slice to that of its image; the finite integrators
        spread its potential over the atom and its images at any distance. Atoms
        given more than 2 Å outside along `z` are reported when the potential is
        made.
    integrator : ProjectionIntegrator, optional
        Provide a custom integrator for the projection integrals of the potential
        slicing.
    device : str, optional
        The device used for calculating the potential, 'cpu' or 'gpu'. The default is
        determined by the user configuration file.
    num_slices : int, optional
        Number of slices of equal thickness that the height of the potential is
        divided into, used exactly as given. Provide either `slice_thickness` or
        `num_slices`.
    commensurate : bool, optional
        If True (default), the grid and the slices derived from `sampling` and
        `slice_thickness` (or their defaults) are commensurate with the atoms, as
        described above. If False, they are the plain grid and uniform slices.
        `gpts`, `num_slices` and a sequence of slice thicknesses are not affected.
    z_shift : float, optional
        Translation of the atoms along z [Å], applied after they are placed in the
        box, wrapping them into it; the atoms have to be periodic along z. If not
        given, the commensurate slicing chooses it by the rule of
        `abtem.slicing.commensurate_slicing`, so that no atomic plane is in a slice
        that a cell face cuts short: every ASE `bulk` crystal has a plane on the
        entrance face. The potential's atoms are the translated ones
        (`get_transformed_atoms(translate=True)`, `to_atoms_ensemble`); the atoms
        given and `get_transformed_atoms()` are not translated. A given
        `slice_thickness` sequence, `num_slices` and `commensurate=False` leave it at
        zero, as does a box cut out of the atoms with `periodic=False` that would lose
        atoms by it, and `z_shift=0.0` gives the slicing of abTEM 1.1.
    coarse_grid : bool, optional
        If True, the transmission functions are evaluated on the grid of the potential.
        If False (default), the Fourier multislice and PRISM evaluate them on a finer
        grid (see the configuration `potential.transmission-oversampling`), which is
        more accurate at high scattering angles, above all for heavy elements. The
        built potential then holds its slices on both grids and takes four times the
        memory.
    """

    _exclude_from_copy = ("parametrization", "projection")

    def __init__(
        self,
        atoms: Atoms | BaseFrozenPhonons,
        gpts: int | tuple[int, int] | None = None,
        sampling: float | tuple[float, float] | None = None,
        slice_thickness: float | tuple[float, ...] | None = None,
        parametrization: str | Parametrization = "lobato",
        projection: str = "infinite",
        exit_planes: int | tuple[int, ...] | None = None,
        plane: (
            str | tuple[tuple[float, float, float], tuple[float, float, float]]
        ) = "xy",
        origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
        box: tuple[float, float, float] | None = None,
        periodic: bool = True,
        integrator: FieldIntegrator | None = None,
        device: str | None = None,
        num_slices: int | None = None,
        commensurate: bool = True,
        z_shift: float | None = None,
        coarse_grid: bool = False,
    ):
        self._coarse_grid = bool(coarse_grid)

        if integrator is None:
            if projection == "finite":
                integrator = QuadratureProjectionIntegrals(
                    parametrization=parametrization
                )
            elif projection == "infinite":
                integrator = ScatteringFactorProjectionIntegrals(
                    parametrization=parametrization
                )
            else:
                raise NotImplementedError

        super().__init__(
            atoms=atoms,
            array_object=PotentialArray,
            gpts=gpts,
            sampling=sampling,
            slice_thickness=slice_thickness,
            exit_planes=exit_planes,
            device=device,
            plane=plane,
            origin=origin,
            box=box,
            periodic=periodic,
            integrator=integrator,
            num_slices=num_slices,
            commensurate=commensurate,
            z_shift=z_shift,
        )

    def _on_finer_grid(self):
        finer = super()._on_finer_grid()
        finer._integrator = finer._finer_grid_integrator(self._integrator)
        return finer

    def _finer_grid_fields(self, first_slice: int, last_slice: int):
        sliced_atoms = self.get_sliced_atoms()
        finer = self._finer_gpts()
        for i in range(first_slice, last_slice):
            a, b = sliced_atoms.slice_limits[i]
            yield self._integrator._integrate_on_finer_grid(
                sliced_atoms.get_atoms_in_slices(i),
                a,
                b,
                self._valid_gpts,
                self._valid_sampling,
                finer,
                self.device,
            )


class FieldArray(BaseField, ArrayObject):
    def __init__(
        self,
        array: np.ndarray | da.core.Array,
        slice_thickness: float | Sequence[float],
        extent: Optional[float | tuple[float, float]] = None,
        sampling: Optional[float | tuple[float, float]] = None,
        exit_planes: Optional[int | tuple[int, ...]] = None,
        ensemble_axes_metadata: Optional[list[AxisMetadata]] = None,
        metadata: Optional[dict] = None,
    ):
        # assert len(array.shape) == self._base_dims

        self._slice_thickness = _validate_slice_thickness(
            slice_thickness, num_slices=array.shape[-self._base_dims]
        )

        self._exit_planes = _validate_exit_planes(
            exit_planes, len(self._slice_thickness)
        )
        self._grid = Grid(
            extent=extent, gpts=array.shape[-2:], sampling=sampling, lock_gpts=True
        )

        super().__init__(
            array=array,
            ensemble_axes_metadata=ensemble_axes_metadata,
            metadata=metadata,
        )

    @property
    def num_configurations(self):
        indices = _find_axes_type(self, FrozenPhononsAxis)
        if indices:
            return reduce(mul, tuple(self.array.shape[i] for i in indices))
        else:
            return 1

    @property
    def slice_thickness(self) -> tuple[float, ...]:
        return self._slice_thickness

    @property
    def exit_planes(self) -> tuple[int, ...]:
        return self._exit_planes

    @property
    def _slice_kwargs(self) -> dict:
        """The constructor arguments, besides the array and thicknesses, that a
        slice or chunk of this array shares with it."""
        return {"extent": self.extent, "metadata": self.metadata}

    def _warn_if_ensemble(self):
        if np.prod(self.ensemble_shape) > 1:
            warnings.warn(
                f"{type(self).__name__} has an ensemble axis of shape "
                f"{self.ensemble_shape}; only the slices of its first member are "
                "generated. Index the array to choose a member.",
                stacklevel=_stacklevel_outside_package(),
            )

    def build(
        self,
        first_slice: int = 0,
        last_slice: Optional[int] = None,
        chunks: int = 1,
        lazy: Optional[bool] = None,
    ):
        raise RuntimeError("potential is already built")

    def generate_slices(self, first_slice: int = 0, last_slice: Optional[int] = None):
        """
        Generate the slices for the potential.

        An array with an ensemble axis (frozen phonons) of more than one member
        generates the slices of its first member, with a warning.

        Parameters
        ----------
        first_slice : int, optional
            Index of the first slice of the generated potential.
        last_slice : int, optional
            Index of the last slice of the generated potential.

        Yields
        ------
        FieldArray
            A single slice, of the same class as this array.
        """
        self._warn_if_ensemble()

        first_slice, last_slice = self._slice_range(first_slice, last_slice)

        exit_plane_after = self._exit_plane_after
        # cum_thickness = np.cumsum(self.slice_thickness)
        start = first_slice
        stop = first_slice + 1

        for i in range(first_slice, last_slice):
            s = (0,) * (len(self.array.shape) - self._base_dims) + (i,)
            array = self.array[s][None]

            slic = self.__class__(
                array, self.slice_thickness[i : i + 1], **self._slice_kwargs
            )

            exit_planes = tuple(np.where(exit_plane_after[start:stop])[0])

            slic._exit_planes = exit_planes

            start += 1
            stop += 1

            yield slic

    def generate_chunked_slices(
        self,
        first_slice: int = 0,
        last_slice: Optional[int] = None,
        chunk_size: int | str = "auto",
    ):
        """
        Generate potential slices in memory-budgeted chunks.

        For a pre-built ``PotentialArray`` the data is already in memory
        (or backed by a dask array).
        This method yields views into the existing array without any new
        allocation or copy, so chunking only controls iteration grouping.

        Note: if the array is dask-backed, the full potential is still
        materialized when computed, whatever its dask chunks along the slice
        axis. To benefit from true memory-bounded slice chunking, pass an
        unbuilt :class:`.Potential` to the multislice algorithm instead.

        An array with an ensemble axis (frozen phonons) of more than one member
        generates the chunks of its first member, with a warning.

        Parameters
        ----------
        first_slice : int, optional
            Index of the first slice.
        last_slice : int, optional
            Index of the last slice.
        chunk_size : int or str, optional
            Number of slices per chunk. ``"auto"`` selects based on the
            configured memory budget.

        Yields
        ------
        FieldArray
            A view into the existing array covering a chunk of slices, of the
            same class as this array.
        """
        validate_slice_chunk_size(chunk_size)
        return self._generate_chunked_slices(first_slice, last_slice, chunk_size)

    def _generate_chunked_slices(
        self, first_slice: int, last_slice: Optional[int], chunk_size: int | str
    ):
        self._warn_if_ensemble()

        from abtem.core.chunks import (
            estimate_potential_chunk_size,
            generate_chunks,
        )

        first_slice, last_slice = self._slice_range(first_slice, last_slice)

        if chunk_size == "auto":
            chunk_size = estimate_potential_chunk_size(
                self.base_shape[1:], self.device
            )

        # Cap so the whole range is one chunk when it fits in the budget,
        # then distribute evenly so the last chunk is never smaller than
        # necessary (equal_sized_chunks inside generate_chunks handles this).
        chunk_size = min(chunk_size, last_slice - first_slice)

        exit_plane_after = self._exit_plane_after

        for chunk_start, chunk_end in generate_chunks(
            last_slice - first_slice, chunks=chunk_size, start=first_slice
        ):
            s = (0,) * (len(self.array.shape) - self._base_dims) + (
                slice(chunk_start, chunk_end),
            )
            chunk_array = self.array[s]

            exit_planes = tuple(
                np.where(exit_plane_after[chunk_start:chunk_end])[0]
            )

            chunk = self.__class__(
                chunk_array,
                slice_thickness=self.slice_thickness[chunk_start:chunk_end],
                **self._slice_kwargs,
            )
            chunk._exit_planes = exit_planes
            yield chunk

    def __getitem__(self, items):
        if isinstance(items, (Number, slice)):
            items = (items,)

        if not len(items) <= len(self.ensemble_shape) + 1:
            raise IndexError(
                f"Too many indices for potential array with {len(self.ensemble_shape)}"
                "ensemble axes. Only slice indices and ensemble indices are allowed."
            )

        ensemble_items = items[: len(self.ensemble_shape)]
        slic_items = items[len(self.ensemble_shape) :]

        if len(ensemble_items):
            potential_array = super().__getitem__(ensemble_items)
        else:
            potential_array = self

        if len(slic_items) == 0:
            return potential_array

        padded_items = (slice(None),) * len(potential_array.ensemble_shape) + slic_items

        array = potential_array._array[padded_items]

        slice_thickness = np.array(potential_array.slice_thickness)[slic_items]

        if len(array.shape) < len(potential_array.shape):
            array = array[
                (slice(None),) * len(potential_array.ensemble_shape) + (None,)
            ]
            slice_thickness = slice_thickness[None]

        kwargs = potential_array._copy_kwargs(exclude=("array", "slice_thickness"))
        kwargs["array"] = array
        kwargs["slice_thickness"] = slice_thickness
        kwargs["sampling"] = None

        # the exit planes index the slices, hence they have to be mapped into the
        # sliced potential; those falling outside it are dropped, and if none
        # remain the exit plane defaults to the last slice of the new potential
        selected = np.atleast_1d(
            np.arange(potential_array.num_slices)[slic_items[0]]
        )
        exit_planes = tuple(
            int(np.flatnonzero(selected == plane)[0])
            for plane in potential_array.exit_planes
            if plane in selected
        )
        kwargs["exit_planes"] = exit_planes if exit_planes else None

        return potential_array.__class__(**kwargs)

    def tile(self, repetitions: tuple[int, int] | tuple[int, int, int]):
        """
        Tile the potential.

        Parameters
        ----------
        repetitions: two or three int
            The number of repetitions of the potential along each axis. NOTE: if three
            integers are given, the last represents the number of repetitions along the
            `z`-axis.

        Returns
        -------
        PotentialArray object
            The tiled potential.
        """
        if len(repetitions) == 2:
            repetitions = (repetitions[0], repetitions[1], 1)

        assert len(repetitions) == 3

        tile_reps = [1] * len(self.array.shape)
        tile_reps[-self._base_dims] = repetitions[2]
        tile_reps[-2] = repetitions[0]
        tile_reps[-1] = repetitions[1]

        new_array = np.tile(self.array, tuple(tile_reps))

        if self.extent is not None:
            new_extent = (
                self.extent[0] * repetitions[0],
                self.extent[1] * repetitions[1],
            )
        else:
            new_extent = None
        new_slice_thickness = tuple(np.tile(self.slice_thickness, repetitions[2]))

        kwargs = {**self._slice_kwargs, "extent": new_extent}

        return self.__class__(
            array=new_array,
            slice_thickness=new_slice_thickness,
            ensemble_axes_metadata=self.ensemble_axes_metadata,
            **kwargs,
        )

    def to_hyperspy(self, transpose: bool = True):
        return self.to_images().to_hyperspy(transpose=transpose)

    def to_images(self):
        """Convert slices of the potential to a stack of images."""
        return Images(
            array=self._array,
            sampling=(self.sampling[0], self.sampling[1]),
            metadata=self.metadata,
            ensemble_axes_metadata=self.axes_metadata[:-2],
        )

    def depth_profile(
        self,
        projection_axis: str = "y",
        depth: Optional[float] = None,
    ) -> Images:
        """Create a depth profile by integrating the potential along a spatial axis.

        The values of each slice are summed along the axis and multiplied by its
        sampling, so they do not depend on the sampling. The units of the profile are
        those of the potential times Å, e.g. V·Å² for a projected potential.

        Parameters
        ----------
        projection_axis : str
            Spatial axis to integrate along. ``"y"`` (default) produces an
            x–z cross-section; ``"x"`` produces a y–z cross-section.
        depth : float, optional
            If given, project only over a finite slab of this thickness [Å],
            centered on the midpoint of the projected axis. The number of grid
            points is rounded to the nearest integer. If ``None``, the full
            extent is projected.

        Returns
        -------
        depth_profile : Images
            2D image(s) with the remaining spatial axis horizontal and depth
            (z) vertical. Any ensemble axes (e.g. frozen phonons) are preserved; for a
            magnetic field or a vector potential the components are an ensemble axis.
        """
        from copy import copy

        if projection_axis not in ("x", "y"):
            raise ValueError("projection_axis must be 'x' or 'y'.")

        array = self.array

        if projection_axis == "y":
            sum_axis = -1
            spatial_sampling = self.sampling[0]
        else:
            sum_axis = -2
            spatial_sampling = self.sampling[1]

        if depth is not None:
            proj_sampling = (
                self.sampling[1] if projection_axis == "y" else self.sampling[0]
            )
            proj_gpts = self.gpts[1] if projection_axis == "y" else self.gpts[0]
            n = max(1, min(proj_gpts, round(depth / proj_sampling)))
            start = (proj_gpts - n) // 2
            slices = [slice(None)] * len(array.shape)
            slices[sum_axis] = slice(start, start + n)
            array = array[tuple(slices)]

        # an integral along the axis, in the units of the field times Å, not a sum of
        # pixels, which grows as the sampling gets finer
        integrated_sampling = (
            self.sampling[1] if projection_axis == "y" else self.sampling[0]
        )
        array = array.sum(axis=sum_axis) * float(integrated_sampling)

        # the depth axis, the first base axis, goes last (the vector components of a
        # magnetic field or vector potential, between the depth and the spatial axis,
        # become ensemble axes of the profile)
        depth_axis = -(self._base_dims - 1)
        xp = get_array_module(array)
        if hasattr(array, "rechunk"):
            array = da.moveaxis(array, depth_axis, -1)
        else:
            array = xp.moveaxis(array, depth_axis, -1)

        n_z = self.num_slices
        z_extent = self.thickness
        z_sampling = z_extent / n_z if n_z > 0 else 1.0

        metadata = copy(self.metadata)
        if "units" in metadata:
            metadata["units"] = _units_times_length(metadata["units"])

        return Images(
            array,
            sampling=(spatial_sampling, z_sampling),
            ensemble_axes_metadata=(
                self.ensemble_axes_metadata + self.base_axes_metadata[1:-2]
            ),
            metadata=metadata,
        )

    def project(self) -> Images:
        """
        Create a 2D array representing a projected image of the potential(s).

        Returns
        -------
        images : Images
            One or more images of the projected potential(s).
        """
        array = self.array.sum(-self._base_dims)
        # array -= array.min((-2, -1), keepdims=True)

        ensemble_axes_metadata = (
            self.ensemble_axes_metadata + self.base_axes_metadata[1:-2]
        )

        return Images(
            array=array,
            sampling=self._valid_sampling,
            ensemble_axes_metadata=ensemble_axes_metadata,
            metadata=self.metadata,
        )


class PotentialArray(BasePotential, FieldArray):
    """
    The potential array represents slices of the electrostatic potential as an array.
    All other potentials build potential arrays.

    One built from a potential also holds the slices on the finer grid that the Fourier
    multislice and PRISM evaluate the transmission functions on (see the configuration
    `potential.transmission-oversampling`), so that it scatters as the potential it was
    built from does. They take three times the memory of the array; build a potential
    made with ``coarse_grid=True`` to leave them out. Indexing, tiling, copying between
    devices, saving, and sums with and multiples of built potentials keep them. An
    array given here, or changed after it was built, has its own grid only.

    Parameters
    ----------
    array: 3D numpy.ndarray
        The array representing the potential slices. The first dimension is the slice
        index and the last two are the spatial dimensions.
    slice_thickness: float
        The thicknesses of potential slices [Å]. If a float, the thickness is the same
        for all slices.
        If a sequence, the length must equal the length of the potential array.
    extent: one or two float, optional
        Lateral extent of the potential [Å].
    sampling: one or two float, optional
        Lateral sampling of the potential [1 / Å].
    exit_planes : int or tuple of int, optional
        The `exit_planes` argument can be used to calculate thickness series.
        Providing `exit_planes` as a tuple of int indicates that the tuple contains the
        slice indices after which an exit plane is desired, and hence during a
        multislice simulation a measurement is created. If `exit_planes` is an integer
        `n`, a measurement is collected every `n` slices and after the last slice. The
        first measurement is then taken at the entrance surface (zero thickness),
        before any scattering, so the thickness series has ``1 + ceil(num_slices / n)``
        planes; index it with ``[-1]`` for the exit surface. If `n` exceeds the number
        of slices, only the exit surface is returned and no thickness axis is added.
    ensemble_axes_metadata : list of AxesMetadata
        Axis metadata for each ensemble axis. The axis metadata must be compatible with
        the shape of the array.
    metadata : dict
        A dictionary defining wave function metadata. All items will be added to the
        metadata of measurements derived from the waves.
    z_shift : float, optional
        The translation along z [Å] that the slices have relative to the atoms the
        potential was built from (see `Potential.z_shift`; default is 0). `build` sets
        it. A core-loss simulation translates explicit `sites` by it.
    """

    _base_dims = 3

    # The same slices on the finer grid of the transmission functions, and the checksum
    # of the array they belong to. Set them with `_set_finer_array` only, and read them
    # with `_valid_finer_array`. The class has them for objects pickled without.
    _finer_array: Optional[np.ndarray | da.core.Array] = None
    _finer_checksum: Optional[int] = None

    _eq_exclude = ("_finer_checksum",)

    def __init__(
        self,
        array: np.ndarray | da.core.Array,
        slice_thickness: float | Sequence[float],
        extent: Optional[float | tuple[float, float]] = None,
        sampling: Optional[float | tuple[float, float]] = None,
        exit_planes: Optional[int | tuple[int, ...]] = None,
        ensemble_axes_metadata: Optional[list[AxisMetadata]] = None,
        metadata: Optional[dict] = None,
        z_shift: float = 0.0,
    ):
        if metadata is None:
            metadata = {}
        # Each slice holds the potential integrated along z over its thickness, so its
        # unit is that of a potential times a length, the unit that multiplies the
        # interaction parameter sigma [rad / (V·Å)] to give a phase.
        metadata = {"label": "projected potential", "units": "V·Å", **metadata}

        super().__init__(
            array=array,
            slice_thickness=slice_thickness,
            extent=extent,
            sampling=sampling,
            exit_planes=exit_planes,
            ensemble_axes_metadata=ensemble_axes_metadata,
            metadata=metadata,
        )
        self._z_shift = float(z_shift)
        self._set_finer_array(None)

    @property
    def z_shift(self) -> float:
        """The translation along z [Å] of the slices relative to the atoms the
        potential was built from (see `Potential.z_shift`)."""
        return self._z_shift

    @property
    def _slice_kwargs(self) -> dict:
        return {**super()._slice_kwargs, "z_shift": self.z_shift}

    def _set_finer_array(self, finer_array, checked: bool = True):
        """Give this potential its slices on the finer grid of the transmission
        functions, which belong to its array as it is now. Without `checked` the array
        is trusted not to change."""
        self._finer_array = finer_array
        self._finer_checksum = None
        if checked and finer_array is not None and not self.is_lazy:
            self._finer_checksum = array_checksum(self._array)

    def _valid_finer_array(self):
        """The slices on the finer grid, or None without them. They are dropped when the
        array was changed in place after they were made, which they do not show."""
        if (
            self._finer_checksum is not None
            and array_checksum(self._array) != self._finer_checksum
        ):
            warnings.warn(
                "The array of the built potential was changed after it was built, so "
                "its transmission functions are evaluated on the grid of the array "
                "rather than on a finer one, which is less accurate at high scattering "
                "angles. Build a potential made with coarse_grid=True to always do so.",
                stacklevel=_stacklevel_outside_package(),
            )
            self._set_finer_array(None)
        return self._finer_array

    def _pass_finer_array(self, new: PotentialArray, operation: Callable):
        """`new`, made from this potential by an operation on its array, with the slices
        on the finer grid that the same `operation` makes of this potential there."""
        if self._valid_finer_array() is not None:
            new._set_finer_array(operation(self._on_finer_grid())._array)
        return new

    def _evaluates_finer_grid(self) -> bool:
        return (
            self._finer_array is not None
            and transmission_oversampling() > 1.0
            and float(config.get("antialias.cutoff")) < 1.0
        )

    def _finer_gpts(self) -> tuple[int, int]:
        assert self._finer_array is not None
        return self._finer_array.shape[-2:]

    def _on_finer_grid(self) -> PotentialArray:
        """The slices on the finer grid as a potential of their own."""
        assert self._finer_array is not None
        kwargs = self._copy_kwargs(exclude=("array", "sampling"))
        return PotentialArray(self._finer_array, **kwargs)

    def _on_own_grid(self) -> PotentialArray:
        if self._finer_array is None:
            return self
        new = copy.copy(self)
        new._set_finer_array(None)
        return new

    @classmethod
    def _from_arrays(cls, array, finer_array, kwargs) -> PotentialArray:
        new = cls(array, **kwargs)
        new._set_finer_array(finer_array, checked=False)
        return new

    @property
    def _arrays(self) -> tuple:
        if self._finer_array is None:
            return super()._arrays
        return self.array, self._finer_array

    def _replace_arrays(self, arrays: tuple):
        super()._replace_arrays(arrays[:1])
        self._set_finer_array(*(arrays[1:] or (None,)))

    def _replace_array(self, array):
        # a new array, which the slices on the finer grid do not belong to
        super()._replace_array(array)
        self._set_finer_array(None)

    def __getitem__(self, items):
        return self._pass_finer_array(super().__getitem__(items), lambda p: p[items])

    def tile(self, repetitions: tuple[int, int] | tuple[int, int, int]):
        return self._pass_finer_array(
            super().tile(repetitions), lambda p: p.tile(repetitions)
        )

    tile.__doc__ = FieldArray.tile.__doc__

    def expand_dims(self, axis=None, axis_metadata=None):
        return self._pass_finer_array(
            super().expand_dims(axis, axis_metadata),
            lambda p: p.expand_dims(axis, axis_metadata),
        )

    expand_dims.__doc__ = FieldArray.expand_dims.__doc__

    def squeeze(self, axis=None):
        new = super().squeeze(axis)
        if new is self:
            return new
        return self._pass_finer_array(new, lambda p: p.squeeze(axis))

    squeeze.__doc__ = FieldArray.squeeze.__doc__

    def _finer_chunks(self) -> tuple:
        """The chunks of the slices on the finer grid, for those of the array: the same
        along the ensemble axes and the slices, and one along x and y."""
        return self._lazy_array.chunks[:-2] + (-1, -1)

    def rechunk(self, chunks: Chunks, **kwargs):
        new = super().rechunk(chunks, **kwargs)
        return self._pass_finer_array(
            new,
            lambda p: super(PotentialArray, p).rechunk(new._finer_chunks()),
        )

    rechunk.__doc__ = FieldArray.rechunk.__doc__

    def ensure_lazy(self, chunks: Chunks = "auto"):
        if self.is_lazy:
            return self
        new = super().ensure_lazy(chunks)
        return self._pass_finer_array(
            new, lambda p: p.ensure_lazy(new._finer_chunks())
        )

    ensure_lazy.__doc__ = FieldArray.ensure_lazy.__doc__

    def ensure_computed(self, **kwargs):
        if not self.is_lazy:
            return self
        new = self._from_arrays(
            self._array, self._finer_array, self._copy_kwargs(exclude=("array",))
        )
        return new.compute(**kwargs)

    ensure_computed.__doc__ = FieldArray.ensure_computed.__doc__

    def copy_to_device(self, device: str):
        return self._pass_finer_array(
            super().copy_to_device(device), lambda p: p.copy_to_device(device)
        )

    copy_to_device.__doc__ = FieldArray.copy_to_device.__doc__

    def _arithmetic(self, other, func: str):
        new = super()._arithmetic(other, func)
        if new is NotImplemented:
            return new
        # the operations that are the same whichever grid they are done on
        name = func.strip("_").removeprefix("i")
        if isinstance(other, Number) and name in ("mul", "rmul", "truediv"):
            return self._pass_finer_array(new, lambda p: p._arithmetic(other, func))
        if (
            isinstance(other, PotentialArray)
            and name in ("add", "sub")
            and other._valid_finer_array() is not None
            and self._finer_array is not None
            and self._finer_gpts() == other._finer_gpts()
        ):
            finer = other._on_finer_grid()
            return self._pass_finer_array(new, lambda p: p._arithmetic(finer, func))
        return new

    def _reduction(self, reduction_func: str, axes=None, **kwargs):
        new = super()._reduction(reduction_func, axes, **kwargs)
        if axes is None or reduction_func not in ("mean", "sum"):
            return new
        return self._pass_finer_array(
            new, lambda p: p._reduction(reduction_func, axes, **kwargs)
        )

    def _stack(self, array_objects, axis_metadata, axis):  # type: ignore[override]
        new = super()._stack(array_objects, axis_metadata, axis)
        if any(p._valid_finer_array() is None for p in array_objects):
            return new
        finer = [p._on_finer_grid() for p in array_objects]
        if len({p.shape for p in finer}) == 1:
            new._set_finer_array(finer[0]._stack(finer, axis_metadata, axis)._array)
        return new

    def _partition_args(self, chunks: Optional[Chunks] = None, lazy: bool = True):
        if self._valid_finer_array() is None:
            return super()._partition_args(chunks, lazy)
        if not lazy and self.is_lazy:
            return self.ensure_computed()._partition_args(chunks, lazy)
        if chunks is None and self.is_lazy:
            chunks = self._lazy_array.chunks[: self.ensemble_dims]

        (blocks,) = super()._partition_args(chunks, lazy)
        (finer,) = self._on_finer_grid()._partition_args(chunks, lazy)
        ndims = len(self.ensemble_shape)

        def combine(*args):
            (array, axes_metadata), (finer_array, _) = unpack_blockwise_args(args)
            return _wrap_with_array((array, axes_metadata, finer_array), ndims)

        if lazy:
            axes = tuple(range(ndims))
            combined = da.blockwise(
                combine,
                axes,
                blocks,
                axes,
                finer,
                axes,
                align_arrays=False,
                dtype=object,
                meta=np.array((), dtype=object),
            )
        else:
            combined = np.empty(blocks.shape, dtype=object)
            for index in np.ndindex(blocks.shape):
                array, axes_metadata = blocks[index]
                itemset(combined, index, (array, axes_metadata, finer[index][0]))
        return (combined,)

    @classmethod
    def _from_partitioned_args_func(cls, *args, **kwargs):
        block = unpack_blockwise_args(args)[0]
        if len(block) == 2:
            return super()._from_partitioned_args_func(*args, **kwargs)
        array, axes_metadata, finer_array = block
        new = cls._from_arrays(
            array, finer_array, {**kwargs, "ensemble_axes_metadata": axes_metadata}
        )
        return _wrap_with_array(new, new.ensemble_dims)

    def generate_transmission_functions(
        self, energy: float, first_slice: int = 0, last_slice: Optional[int] = None
    ):
        if not self._evaluates_finer_grid() or self._valid_finer_array() is None:
            yield from super().generate_transmission_functions(
                energy, first_slice, last_slice
            )
            return

        self._warn_if_ensemble()
        first_slice, last_slice = self._slice_range(first_slice, last_slice)
        potential = self.ensure_computed(progress_bar=False)
        transmission = finer_grid_transmission(
            self._valid_gpts, self._valid_sampling, self._finer_gpts(), self.device
        )
        sigma = float(energy2sigma(energy))
        exit_plane_after = self._exit_plane_after
        member = (0,) * len(self.ensemble_shape)
        for i in range(first_slice, last_slice):
            slic = TransmissionFunction(
                transmission(None, potential._finer_array[member + (i,)], sigma)[None],
                slice_thickness=self.slice_thickness[i : i + 1],
                extent=self.extent,
                energy=energy,
            )
            slic._exit_planes = tuple(np.where(exit_plane_after[i : i + 1])[0])
            yield slic

    @staticmethod
    def _transmission_function(array, energy):
        # complex_exponential_scaled fuses the sigma multiplication into the
        # GPU sin/cos kernel, avoiding one slice-sized real temporary.
        array = complex_exponential_scaled(array, energy2sigma(energy))
        return array

    @classmethod
    def from_array_and_metadata(
        cls: type[PotentialArray],
        array: np.ndarray | da.core.Array,
        axes_metadata: list[AxisMetadata],
        metadata: dict,
    ) -> PotentialArray:
        raise NotImplementedError

    def transmission_function(self, energy: float) -> TransmissionFunction:
        """
        Calculate the transmission functions for each slice for a specific energy.

        Parameters
        ----------
        energy: float
            Electron energy [eV].

        Returns
        -------
        transmissionfunction : TransmissionFunction
            Transmission functions for each slice.
        """
        xp = get_array_module(self.array)

        if self.is_lazy:
            array = da.map_blocks(
                self._transmission_function,
                self.array,
                energy=energy,
                meta=xp.array(
                    (), dtype=np.result_type(self.array.dtype, np.complex64)
                ),
            )
        else:
            array = self._transmission_function(self.array, energy=energy)

        t = TransmissionFunction(
            array,
            slice_thickness=self.slice_thickness,
            extent=self.extent,
            energy=energy,
            exit_planes=self.exit_planes,
            ensemble_axes_metadata=self.ensemble_axes_metadata,
            metadata=self.metadata,
        )
        return t

    def transmit(self, waves: Waves, conjugate: bool = False) -> Waves:
        """
        Transmit a wave function through a potential slice.

        Parameters
        ----------
        waves: Waves
            Waves object to transmit.
        conjugate : bool, optional
            If True, use the conjugate of the transmission function. Default is False.

        Returns
        -------
        transmission_function : TransmissionFunction
            Transmission function for the wave function through the potential slice.
        """

        transmission_function = self.transmission_function(waves._valid_energy)

        return transmission_function.transmit(waves, conjugate=conjugate)


class TransmissionFunction(PotentialArray, HasAcceleratorMixin):
    """Class to describe transmission functions.

    Parameters
    ----------
    array : 3D numpy.ndarray
        The array representing the potential slices. The first dimension is the slice
        index and the last two are the spatial dimensions.
    slice_thickness : float
        The thicknesses of potential slices [Å]. If a float, the thickness is the same
        for all slices. If a sequence, the length must equal the length of the potential
        array.
    extent : one or two float, optional
        Lateral extent of the potential [Å].
    sampling : one or two float, optional
        Lateral sampling of the potential [1 / Å].
    energy : float
        Electron energy [eV].
    exit_planes : int or tuple of int, optional
        The slice indices after which an exit plane is desired, as for
        :class:`.PotentialArray`.
    ensemble_axes_metadata : list of AxisMetadata, optional
        Axis metadata for each ensemble axis.
    metadata : dict, optional
        A dictionary defining the metadata of the transmission functions.
    """

    def __init__(
        self,
        array: np.ndarray,
        slice_thickness: float | Sequence[float],
        extent: Optional[float | tuple[float, float]] = None,
        sampling: Optional[float | tuple[float, float]] = None,
        energy: Optional[float] = None,
        exit_planes: Optional[int | tuple[int, ...]] = None,
        ensemble_axes_metadata: Optional[list[AxisMetadata]] = None,
        metadata: Optional[dict] = None,
    ):
        self._accelerator = Accelerator(energy=energy)
        super().__init__(
            array,
            slice_thickness,
            extent,
            sampling,
            exit_planes=exit_planes,
            ensemble_axes_metadata=ensemble_axes_metadata,
            metadata=metadata,
        )

    @property
    def _slice_kwargs(self) -> dict:
        # The constructor takes no metadata: a transmission function always has
        # the default metadata of a potential array.
        return {"extent": self.extent, "energy": self.energy}

    def get_chunk(self, first_slice, last_slice) -> TransmissionFunction:
        ensemble = (slice(None),) * len(self.ensemble_shape)
        return self[ensemble + (slice(first_slice, last_slice),)]

    def transmission_function(self, energy) -> TransmissionFunction:
        """
        Calculate the transmission functions for each slice for a specific energy.

        Parameters
        ----------
        energy: float
            Electron energy [eV].

        Returns
        -------
        transmissionfunction : TransmissionFunction
            Transmission functions for each slice.
        """
        if energy != self.energy:
            raise RuntimeError()
        return self

    def transmit(self, waves: Waves, conjugate: bool = False) -> Waves:
        """
        Transmit a wave function through a potential slice.

        Parameters
        ----------
        waves: Waves
            Waves object to transmit.
        conjugate : bool, optional
            If True, use the conjugate of the transmission function. Default is False.

        Returns
        -------
        transmission_function : Waves
            Transmission function for the wave function through the potential slice.
        """
        self.accelerator.check_match(waves)
        self.grid.check_match(waves)

        transmission = self.array[0]
        if conjugate:
            # the method, not xp.conjugate: a CuPy function rejects a dask array
            transmission = transmission.conj()

        lazy_waves = isinstance(waves._array, da.Array)
        if isinstance(transmission, da.Array) and not lazy_waves:
            # The waves are transmitted in place, and an in-place NumPy or CuPy
            # product cannot take a dask operand. Keep eager waves eager: compute
            # the (single-slice) transmission function, synchronously so CuPy
            # tasks never run concurrently.
            transmission = transmission.compute(scheduler="synchronous")

        waves._array *= transmission

        return waves


def _snapshots_displaced_along_beam(snapshots) -> bool:
    """Whether any snapshot moves an atom along the beam relative to the first.
    Snapshots that are not in memory (a dask array) count as displaced, since
    they cannot be inspected without computing them."""
    if not isinstance(snapshots, np.ndarray):
        return True
    snapshots = [
        atoms.item() if isinstance(atoms, np.ndarray) else atoms
        for atoms in snapshots.ravel()
    ]
    reference = snapshots[0].positions[:, 2]
    for atoms in snapshots[1:]:
        if len(atoms) != len(reference) or not np.allclose(
            atoms.positions[:, 2], reference, rtol=0.0, atol=1e-6
        ):
            return True
    return False


def _displaced_along_beam(unit: BasePotential) -> bool:
    """Whether the configurations of `unit` may displace atoms along the beam:
    frozen phonons with a z direction, or snapshots of an ensemble of atoms whose
    z coordinates differ. The configurations of a precomputed potential cannot be
    inspected."""
    while isinstance(unit, CrystalPotential):
        unit = unit.potential_unit
    frozen_phonons = getattr(unit, "frozen_phonons", None)
    if isinstance(frozen_phonons, FrozenPhonons):
        return "z" in frozen_phonons.directions.lower()
    if isinstance(frozen_phonons, AtomsEnsemble):
        return _snapshots_displaced_along_beam(frozen_phonons.trajectory)
    if isinstance(frozen_phonons, EnergyResolvedAtomsEnsemble):
        return _snapshots_displaced_along_beam(frozen_phonons.snapshots)
    return False


def _has_finite_projection(unit) -> bool:
    """Whether `unit` is an IAM potential with a finite projection, the only kind
    whose slices near a surface depend on the atoms beyond it."""
    return isinstance(unit, Potential) and unit.integrator.finite


class _SurfaceUnits(NamedTuple):
    """How many units of a crystal have slices that depend on its surfaces."""

    # The units, from each surface, within the integration cutoff of it.
    surface: int
    # The units of the stack the surface slices are calculated in: the surface units
    # and their neighbours within the cutoff.
    stack: int
    # The units of vacuum that hold the potential of the atoms of the stack beyond it.
    vacuum: int


def _surface_units(
    unit, correct_surfaces: bool, repetitions_z: int
) -> _SurfaceUnits | None:
    """The units of a crystal of `unit` whose slices are calculated with its
    surfaces, or None when they need not be: when the surfaces are not corrected, for
    a unit that is not an IAM potential, and for one with an infinite projection (an
    atom is in one slice)."""
    if not correct_surfaces or not _has_finite_projection(unit):
        return None
    reach = safe_ceiling_int(unit._margins()[2] / float(unit.box[2]))
    if reach == 0:
        # nothing reaches across a surface
        return None
    return _SurfaceUnits(
        surface=min(reach, repetitions_z),
        stack=min(2 * reach, repetitions_z),
        vacuum=reach,
    )


# The distance from the entrance or exit plane of a crystal, in Å, within which the
# potential of an atom is not corrected well by `correct_surfaces`.
_SURFACE_ATOM_WARNING_DISTANCE = 0.3


def _warn_if_atoms_near_surfaces(unit, repetitions_z: int) -> None:
    """Warn about the atoms of `unit` within `_SURFACE_ATOM_WARNING_DISTANCE` of the
    entrance or exit plane of a crystal that corrects its surfaces.

    The potential that falls beyond a surface is added to the slice next to it, at
    the depth of that slice rather than its own. For an atom on the plane that is
    half of its potential, which doubles the potential of the slice at its column,
    and a focused probe scatters from it much more than from the atom in a slab."""
    if _surface_units(unit, True, repetitions_z) is None:
        return

    atoms = unit.get_transformed_atoms(translate=True)
    height = float(np.array(atoms.cell)[2, 2])
    heights = np.mod(atoms.positions[:, 2], height)
    distances = np.minimum(heights, height - heights)
    near = distances < _SURFACE_ATOM_WARNING_DISTANCE
    if not near.any():
        return

    warnings.warn(
        f"{int(near.sum())} atom(s) of the potential unit are within "
        f"{_SURFACE_ATOM_WARNING_DISTANCE} Å of its entrance or exit plane (the "
        f"nearest {distances.min():.2g} Å away), where correct_surfaces, which is "
        "the default for a finite projection, overestimates their scattering: for "
        "a focused probe the intensity at the columns of atoms on the plane can be "
        "off by 10 % or more. Center the atoms in the cell, e.g. with "
        "`atoms.center(axis=2)`, to move them away from the plane.",
        stacklevel=_stacklevel_outside_package(),
    )


# The distance [Å] from a join of the mosaic of a `CrystalPotential` within which an
# atom is reported: closer, a thermal displacement can take it across the join.
_JOIN_WARNING_DISTANCE = 0.2


def _farthest_edge(
    edges: np.ndarray, positions: np.ndarray, period: float
) -> tuple[int, float]:
    """The first of the `edges` in ``[0, period)`` that is farthest from all of the
    `positions`, which repeat with `period`, and its distance from the nearest one."""
    positions = np.sort(np.mod(positions, period))
    positions = np.concatenate(
        ([positions[-1] - period], positions, [positions[0] + period])
    )
    after = np.searchsorted(positions, edges)
    distances = np.minimum(edges - positions[after - 1], positions[after] - edges)
    index = int(np.argmax(np.round(distances, 6)))
    return index, float(distances[index])


def _mosaic(configurations, tiles: np.ndarray, joins: Sequence[int]):
    """One slice of a crystal whose lateral tiles hold different `configurations` (the
    slice in each of them, along the first axis): `tiles` has the configuration of every
    tile. The tiles start at the pixels `joins` along x and y."""
    xp = get_array_module(configurations)
    # The joins are moved to the edges of the unit to tile it and back afterwards.
    shifted = xp.roll(configurations, (-joins[0], -joins[1]), axis=(-2, -1))
    nx, ny = shifted.shape[-2:]
    mosaic = shifted[xp.asarray(tiles)]  # (tiles along x, along y, nx, ny)
    # Interleave to match the layout of `PotentialArray.tile`.
    mosaic = mosaic.transpose(0, 2, 1, 3).reshape(
        tiles.shape[0] * nx, tiles.shape[1] * ny
    )
    return xp.roll(mosaic, (joins[0], joins[1]), axis=(-2, -1))


class CrystalPotential(_PotentialBuilder):
    """
    The crystal potential may be used to represent a potential consisting of a repeating
    unit. This may allow calculations to be performed with lower computational cost by
    calculating the potential unit once and repeating it.

    If the repeating unit is a potential with frozen phonons, it is treated as a
    pool of displaced configurations: every repetition of the unit (each lateral
    tile of every `z`-repetition) draws a configuration from the pool. Draws are
    balanced over the whole crystal, so reuse of a configuration is the minimum
    the pool size allows -- no two tiles within a layer are identical whenever
    the pool permits, and a pool of at least
    ``repetitions[0] * repetitions[1] * repetitions[2]`` configurations gives
    every repeated unit a distinct configuration (statistically equivalent to
    tiling the displaced atoms directly). The configurations are joined where the
    gap between the atoms of the unit is largest along each axis, not at the faces of
    the unit, so that no atom is put together from pieces of different
    configurations; the atoms of the unit may lie on its faces. A warning is given
    for a unit without a gap along an axis it is repeated along. If
    `num_frozen_phonons` is set, an
    ensemble of crystal potentials is created; each member independently
    rebuilds its own pool of atomic displacement snapshots (reseeded from
    that member's own seed) rather than sharing one fixed pool across the
    ensemble, so members are genuinely independent thermal realisations --
    there is no need to size the pool for the ensemble, only for a single
    crystal (see above).

    Parameters
    ----------
    potential_unit : BasePotential
        The potential unit to assemble the crystal potential from.
    repetitions : three int
        The repetitions of the potential in `x`, `y` and `z`.
    num_frozen_phonons : int, optional
        Number of crystal realisations in the frozen-phonon ensemble; each
        realisation independently rebuilds its own pool of atomic
        displacement snapshots. Without `seeds`, the member seeds are spawned
        from the crystal's root seed (see `seeds`).
    exit_planes : int or tuple of int, optional
        The `exit_planes` argument can be used to calculate thickness series.
        Providing `exit_planes` as a tuple of int indicates that the tuple contains the
        slice indices after which an exit plane is desired, and hence during a
        multislice simulation a measurement is created. If `exit_planes` is an integer
        `n`, a measurement is collected every `n` slices and after the last slice. The
        first measurement is then taken at the entrance surface (zero thickness),
        before any scattering, so the thickness series has ``1 + ceil(num_slices / n)``
        planes; index it with ``[-1]`` for the exit surface. If `n` exceeds the number
        of slices, only the exit surface is returned and no thickness axis is added.
    seeds: int or sequence of int, optional
        One seed for each member of the frozen-phonon ensemble. An int is the seed
        of a one-member ensemble, or, with `num_frozen_phonons`, the seed the
        member seeds are drawn from. Without `seeds`, the crystal is drawn from a
        root seed fixed when it is created, so that every simulation of it sees
        the same crystal: the seeds of the unit's `FrozenPhonons` determine it,
        and a unit with several configurations but no `FrozenPhonons` (a built
        potential ensemble, a list of GPAW calculators) gets a random one. Two
        crystals made from one `FrozenPhonons` unit are therefore the same
        crystal, with the same mosaic; pass different `seeds` for independent
        crystals.
    ensemble_mean : bool, optional
        If True (default), the mean over the frozen-phonon ensemble is calculated.
        If False, the individual configurations are returned.
    correct_surfaces : bool, optional
        Whether to calculate the slices at the surfaces of the crystal as they are in
        a slab. The default is True for a unit that is a :class:`.Potential` with a
        finite projection, and False otherwise.

        The slices of a finite projection hold the potential of the atoms within the
        integration cutoff of them. In a periodic stack of the unit, the first and last
        slices include the periodic images of the unit beyond the surfaces, atoms that
        a slab does not have, and miss the tails of the potential of the surface atoms
        beyond them. With `correct_surfaces`, the slices within the cutoff of a surface
        are calculated without the images, and the tails beyond the surface are added
        to the slice next to it, so that the projected potential of the slab is
        conserved. The crystal itself is unchanged: it has the same slices, `box`,
        `thickness` and `exit_planes` as without.

        The tails are at the depth of the outermost slice, not at their own, so the
        exit wave is not that of a slab with vacuum. The error falls with thinner
        slices and with the distance of the atoms from the entrance and exit plane of
        the unit. For Si at 100 kV the diffraction intensity of a plane wave is closer
        to the slab's than that of the periodic stack by a factor 2.9 for atoms on the
        plane and 7 at 0.3 Å from it on four slices per unit (5.6 and 14 on eight). The
        ADF (50-100 mrad, a 20 mrad probe focused on the entrance) at the column of the
        atoms nearest the plane is within 0.4 % of the slab's from 0.3 Å on, against 3-4
        % for the periodic stack. For atoms on the plane the potential beyond it is
        half of their own, and it is added at the focus of the probe: the ADF at their
        columns is too high by 12 % for Si on four slices per unit (5 % on eight), and
        by 10 % and 38 % for Au on quarter-lattice and half-lattice slices, whereas the
        periodic stack is 28-37 % too low for Si (and right for Au on half-lattice
        slices only by cancellation). A warning is given for atoms within 0.3 Å of the
        plane, and suggests centering them in the cell, with ``atoms.center(axis=2)``.

        A `CrystalPotential` that stacks a unit along z cannot have a unit that
        corrects its surfaces, at any depth of nested crystals, since every junction
        would have the surfaces of a slab. A built crystal (a `PotentialArray` from
        `build()`) is such a slab and carries no flag to check, so it must not be
        stacked along z either.

        The potential of ``1 + min(repetitions[2], 2 * ceil(cutoff / unit height))``
        units is held per configuration of the unit, for the calculation of which
        about ``4 * ceil(cutoff / unit height)`` units are needed, once per pool (so
        once per ensemble member that reseeds its own). An infinite projection assigns
        each atom to one slice, so it has no surface to correct. The potential of a
        unit that is not a `Potential` (a precomputed `PotentialArray`,
        `GPAWPotential`) cannot be recalculated, and its surface slices are left as
        they are.
    mixing : str, optional
        How the configurations of a unit with frozen phonons are combined in
        every slice. ``"random"`` (default) draws one configuration per lateral
        tile, which needs a pool large enough that the tiles rarely
        repeat a configuration; a small, heavily reused pool gives spurious
        coherent features near the HOLZ rings.

        ``"phase_scramble"`` combines all configurations of the unit in every
        slice, as the sum of their transmission functions with independent
        random phases, divided by their number, following the phase scrambling
        algorithm of B.G. Mendis, Microsc. Microanal. 29 (2023) 1111. Its diffuse
        intensity is not equal to that of frozen phonons: it depends on the pool
        size and on the slicing, and it varies strongly from one pass to the
        next. Use it only if you know the method and its limits; ``"random"``
        is the choice for quantitative results. The pool is the unit's own, and a
        unit without frozen phonons is not mixed. One set of phases mixes the
        whole slice, so tiles of a mixed unit would be identical and put all
        the scattering on the unit's reciprocal lattice: the unit must span the
        lateral cell, and ``repetitions[:2]`` other than ``(1, 1)`` raise a
        ValueError for a unit of more than one configuration. The
        configurations should not be displaced along the beam
        (``directions="xy"``), since an atom that crosses a slice
        boundary in some configurations but not others adds pathways that do
        not conserve the atoms, which strongly suppresses the Bragg-disk
        contrast. A warning is given for frozen phonons with a z direction and
        for an ensemble of atoms whose snapshots differ in z (a lazy trajectory,
        which cannot be inspected without computing it, always warns).

        The mixed slices are transmission functions, so they depend on the
        energy and are only generated by ``generate_slices(energy=...)``, which
        the Fourier multislice calls. Building, iterating and chunking the
        crystal raise ``NotImplementedError``, as do the scattering matrix, the
        core-loss multislice and `RealSpaceMultislice`. A mixed transmission
        function is not unitary, so the multislice rescales every wave function
        to its incident intensity after every slice. This also keeps the
        intensity a static potential loses (beyond the antialiasing aperture,
        or to an absorptive potential), so absolute intensities, such as those of
        a thickness series, differ from those of ``mixing="random"``. The
        complex transmission functions of the configurations are made on the
        unit cell as the slices are first needed and are kept for the run, so
        mixing holds up to twice the memory of the pool on top of it.
    """

    # Derived state: the sliced atoms, as on _FieldBuilderFromAtoms (built by
    # this class's own get_sliced_atoms(); CrystalPotential descends from
    # _PotentialBuilder, so it does not inherit that declaration), and the pools
    # that _partition_args builds once, for all members or for each member, and
    # the flag that makes it keep the pools of each member it builds.
    _eq_exclude = (
        "_sliced_atoms",
        "_shared_pool",
        "_member_pools",
        "_hold_member_pools",
    )

    # Appended to a FrozenPhonons unit's seeds to make the root seed of a
    # crystal (see _root_seed_of): "CRYS" in ASCII.
    _root_seed_tag = 0x43525953

    # A crystal pickled without a shared pool or member pools loads with none;
    # `__setstate__` gives one pickled without a root seed that of a fresh crystal
    # of its unit, or none when it has member seeds.
    _shared_pool = None
    _member_pools = None
    _mixing = "random"

    # `_holding_build_state` sets it on the instance for the duration of the
    # context and restores the previous value.
    _hold_member_pools = False

    # A crystal pickled before `correct_surfaces` loads without it.
    _correct_surfaces = False

    def __init__(
        self,
        potential_unit: BasePotential,
        repetitions: tuple[int, int, int],
        num_frozen_phonons: int | None = None,
        exit_planes: int | None = None,
        seeds: int | tuple[int, ...] | None = None,
        ensemble_mean: bool = True,
        correct_surfaces: bool | None = None,
        mixing: str = "random",
        _root_seed: int | tuple[int, ...] | None = None,
    ):
        # _root_seed is given when a crystal is rebuilt, e.g. for a lazy block
        root_seed = None
        if num_frozen_phonons is None and seeds is None:
            root_seed = _root_seed
            if root_seed is None:
                root_seed = self._root_seed_of(potential_unit)
            self._seeds = None
        else:
            if seeds is None:
                root = np.random.SeedSequence(self._root_seed_of(potential_unit))
                # one distinct seed per member: a repeat takes the next child
                members = {}
                while len(members) < num_frozen_phonons:
                    for child in root.spawn(num_frozen_phonons - len(members)):
                        members.setdefault(int(child.generate_state(1)[0]))
                seeds = tuple(members)
            elif num_frozen_phonons is None:
                seeds = validate_seeds(seeds)
                num_frozen_phonons = len(seeds)

            self._seeds = validate_seeds(seeds, num_frozen_phonons)

        if (
            (potential_unit.num_configurations == 1)
            and (num_frozen_phonons is not None)
            and (num_frozen_phonons > 1)
        ):
            warnings.warn(
                "'num_frozen_phonons' is greater than one, but the potential unit does"
                " not have frozen phonons"
            )

        gpts = (
            potential_unit._valid_gpts[0] * repetitions[0],
            potential_unit._valid_gpts[1] * repetitions[1],
        )
        extent = (
            potential_unit._valid_extent[0] * repetitions[0],
            potential_unit._valid_extent[1] * repetitions[1],
        )

        box = extent + (potential_unit.thickness * repetitions[2],)
        slice_thickness = potential_unit.slice_thickness * repetitions[2]

        assert hasattr(potential_unit, "device")

        super().__init__(
            array_object=PotentialArray,
            gpts=gpts,
            cell=Cell(np.diag(box)),
            slice_thickness=slice_thickness,
            exit_planes=exit_planes,
            device=potential_unit.device,
            plane="xy",
            origin=(0.0, 0.0, 0.0),
            box=box,
            periodic=True,
        )

        # A unit without a `gpts` or `sampling` of its own has a default grid, which
        # waves with a `gpts` or `sampling` of their own override (see `Grid.match`):
        # so does the grid of the crystal made of it.
        self.grid._gpts_is_default = bool(
            getattr(potential_unit.grid, "gpts_is_default", False)
        )

        if mixing not in ("random", "phase_scramble"):
            raise ValueError(
                f"mixing must be 'random' or 'phase_scramble', got '{mixing}'"
            )

        self._potential_unit = potential_unit
        self._repetitions = repetitions
        self._ensemble_mean = ensemble_mean
        if correct_surfaces is None:
            correct_surfaces = _has_finite_projection(potential_unit)
        self._correct_surfaces = bool(correct_surfaces)
        if self._correct_surfaces and not _box_strain_warning_suppressed.get():
            _warn_if_atoms_near_surfaces(potential_unit, repetitions[2])
        if repetitions[2] > 1:
            # a crystal anywhere down the chain of units
            unit = potential_unit
            while isinstance(unit, CrystalPotential):
                if (
                    _surface_units(
                        unit.potential_unit, unit.correct_surfaces, unit.repetitions[2]
                    )
                    is not None
                ):
                    raise ValueError(
                        "A CrystalPotential stacked along z from a CrystalPotential "
                        "that corrects its surfaces would have the surfaces of a "
                        "slab at every junction between its repetitions. Pass "
                        "correct_surfaces=False to the crystal that corrects them."
                    )
                unit = unit.potential_unit
        self._mixing = mixing
        if not _box_strain_warning_suppressed.get():
            self._warn_if_joins_cut_atoms()
        if self._phase_scrambles and tuple(repetitions[:2]) != (1, 1):
            raise ValueError(
                "mixing='phase_scramble' mixes every slice with one set of phases, "
                "so the lateral tiles of the unit would be identical and all the "
                "scattering would lie on the unit's reciprocal lattice. Give the "
                "crystal a unit that spans the lateral cell (repetitions[:2] == "
                f"(1, 1), got {tuple(repetitions[:2])}) or use mixing='random'."
            )
        if self._phase_scrambles and _displaced_along_beam(potential_unit):
            warnings.warn(
                "mixing='phase_scramble' combines the configurations of the unit "
                "in every slice, and its frozen phonons are displaced along the "
                "beam: an atom that crosses a slice boundary in some "
                "configurations but not others strongly suppresses the Bragg-disk "
                "contrast. Use frozen phonons with directions='xy'.",
                stacklevel=2,
            )
        self._sliced_atoms: Optional[BaseSlicedAtoms] = None
        self._root_seed = root_seed
        self._shared_pool: Optional[PotentialArray] = None
        self._member_pools: Optional[tuple[PotentialArray, ...]] = None

    def __setstate__(self, state):
        self.__dict__.update(state)
        if "_root_seed" not in state:
            self._root_seed = (
                None
                if self._seeds is not None
                else self._root_seed_of(self._potential_unit)
            )

    @property
    def ensemble_mean(self) -> bool:
        return self._ensemble_mean

    @property
    def correct_surfaces(self) -> bool:
        """Whether the slices at the surfaces are calculated as in a slab."""
        return self._correct_surfaces

    @property
    def ensemble_shape(self) -> tuple[int, ...]:
        if self._seeds is None:
            return ()
        else:
            return (self.num_configurations,)

    @property
    def num_configurations(self):
        if self._seeds is None:
            return 1
        else:
            return len(self._seeds)

    @property
    def mixing(self) -> str:
        """How the configurations of the unit are combined in every slice."""
        return self._mixing

    @property
    def _phase_scrambles(self) -> bool:
        """Whether the slices are phase-scrambled transmission functions: with
        ``mixing="phase_scramble"`` and a unit of more than one configuration."""
        return (
            self._mixing == "phase_scramble"
            and self.potential_unit.num_configurations > 1
        )

    def __iter__(self):
        self._require_unmixed("Iterating over the slices")
        return super().__iter__()

    def _require_unmixed(self, method: str) -> None:
        if self._phase_scrambles:
            raise NotImplementedError(
                f"{method} is not supported for mixing='phase_scramble': the mixed "
                "slices are transmission functions, which depend on the energy. "
                "Use generate_slices(energy=...) or the Fourier multislice."
            )

    def build(
        self,
        first_slice: int = 0,
        last_slice: Optional[int] = None,
        max_batch: int | str | None = None,
        lazy: Optional[bool] = None,
        _members: Optional[list] = None,
    ) -> FieldArray:
        """
        Build the potential.

        Parameters
        ----------
        first_slice : int, optional
            Index of the first slice of the generated potential.
        last_slice : int, optional
            Index of the last slice of the generated potential
        max_batch : int, str or None, optional
            The number of slices in a dask chunk along the slice axis of a lazy
            build. See :meth:`.Potential.build`. An eager build checks it, and does
            not use it.
        lazy : bool, optional
            If True, create the wave functions lazily, otherwise, calculate instantly.
            If None, this defaults to the value set in the configuration file.

        Returns
        -------
        potential_array : PotentialArray
            The built potential as an array.

        Raises
        ------
        NotImplementedError
            For ``mixing="phase_scramble"``, whose slices are transmission
            functions.
        """
        self._require_unmixed("build()")
        return super().build(first_slice, last_slice, max_batch, lazy, _members)

    @property
    def seeds(self):
        return self._seeds

    @property
    def potential_unit(self) -> BasePotential:
        return self._potential_unit

    @property
    def z_shift(self) -> float:
        """The translation along z [Å] that the potential unit applied to its atoms
        (see `Potential.z_shift`), zero for a unit that is not built from atoms."""
        return float(getattr(self._potential_unit, "z_shift", 0.0))

    @property
    def gpts(self) -> tuple[int, int] | None:
        return super().gpts

    @gpts.setter
    def gpts(self, gpts: int | tuple[int, int]):
        gpts = self.grid._validate(gpts, dtype=int)
        if not (
            (gpts[0] % self.repetitions[0] == 0)
            and (gpts[1] % self.repetitions[1] == 0)
        ):
            raise ValueError(
                f"The gpts {tuple(gpts)} are not divisible by the lateral repetitions "
                f"{tuple(self.repetitions[:2])} of the CrystalPotential: the number "
                "of grid points must be divisible by the number of potential "
                "repetitions."
            )
        unit_gpts = (
            gpts[0] // self._repetitions[0],
            gpts[1] // self._repetitions[1],
        )
        if isinstance(self._potential_unit, PotentialArray):
            self._require_the_grid_of_a_built_unit(unit_gpts, self._potential_unit.gpts)
            return
        # The unit first: a unit that rejects its gpts leaves the crystal unchanged.
        self._potential_unit.gpts = unit_gpts
        self.grid.gpts = gpts

    def _adopt_explicit_grid(self, gpts, sampling=None):
        """
        Take the grid of waves that override the default grid of this crystal (see
        `Grid.match`). A `sampling` is rounded up to whole units, as the `sampling`
        setter does; `gpts` must be divisible by the lateral repetitions.
        """
        if sampling is not None:
            self.sampling = sampling
            return
        if any(g % r for g, r in zip(gpts, self.repetitions[:2])):
            raise ValueError(
                f"The waves have gpts {tuple(gpts)}, which the lateral repetitions "
                f"{tuple(self.repetitions[:2])} of the CrystalPotential do not divide. "
                "Give the waves gpts divisible by the repetitions or a sampling, or "
                "give the unit gpts or a sampling of its own."
            )
        self.gpts = gpts

    def match_grid(self, other, check_match: bool = False):
        """Match the grid to another object with a Grid, keeping the unit in step."""
        # The gpts go through the setter, which keeps the unit in step or raises
        # before anything changes; the extent is checked first so that a mismatch
        # leaves the gpts alone as well.
        if check_match:
            self.grid.check_match(other)
        self.grid.check_match(Grid(extent=other.extent))
        if other.extent is None:
            # An object given a sampling works out its gpts from the extent.
            other.extent = self.extent
        if other.gpts is not None and tuple(other.gpts) != self.gpts:
            self.gpts = other.gpts
        self.grid.match(other, check_match=check_match)
        return self

    @staticmethod
    def _require_the_grid_of_a_built_unit(requested, current):
        """
        A built `PotentialArray` has the grid of its data. Setting the grid it has
        changes nothing; any other grid raises, with the unit left untouched.
        """
        if not np.allclose(requested, current):
            raise RuntimeError(
                "The grid of a built PotentialArray unit is that of its data and "
                "cannot be changed; set the gpts or sampling of the unit before "
                "building it."
            )

    @property
    def sampling(self) -> tuple[float, float] | None:
        return super().sampling

    @sampling.setter
    def sampling(self, sampling: tuple[float, float]):
        validated = self.grid._validate(sampling, dtype=float)
        if validated is None or not np.all(
            np.isfinite(validated) & (np.asarray(validated) > 0)
        ):
            raise ValueError(
                f"The sampling must be positive and finite, got {sampling}."
            )
        if isinstance(self._potential_unit, PotentialArray):
            self._require_the_grid_of_a_built_unit(
                validated, self._potential_unit.sampling
            )
            return
        # The unit rounds its own gpts up for the requested sampling, and the
        # crystal takes whole units, so its gpts follow the unit's.
        self._potential_unit.sampling = sampling
        unit_gpts = self._potential_unit._valid_gpts
        self.grid.gpts = (
            unit_gpts[0] * self._repetitions[0],
            unit_gpts[1] * self._repetitions[1],
        )

    @property
    def repetitions(self) -> tuple[int, int, int]:
        return self._repetitions

    @property
    def num_slices(self) -> int:
        return self._potential_unit.num_slices * self.repetitions[2]

    @property
    def ensemble_axes_metadata(self) -> list[AxisMetadata]:
        if self.seeds is None:
            return []
        else:
            return [FrozenPhononsAxis(_ensemble_mean=self._ensemble_mean)]

    def get_sliced_atoms(self) -> BaseSlicedAtoms:
        """
        The atoms of the full crystal grouped into the slices given by the slice
        thicknesses.

        The atoms are those of the crystal that `generate_slices` builds. A unit
        without frozen phonons is tiled: its transformed (orthogonalised) atoms
        are repeated by the crystal repetitions. A unit with frozen phonons is a
        pool of displaced configurations, and every repeated unit (each lateral
        tile of every `z`-repetition) takes the displaced atoms of the pool
        configuration its slices are built from, at the offset of that unit.
        This makes ``CrystalPotential`` work with any code path that derives
        atomic sites from a potential via ``get_sliced_atoms`` -- e.g. the
        core-loss EELS drivers' automatic site extraction, whose sites then sit
        on the displaced atoms the elastic slices hold, as for ``Potential``.

        Notes
        -----
        - The atoms are those of one crystal: of the first member of a
          frozen-phonon ensemble (`seeds`), whose slices `generate_slices`
          yields, as ``Potential.get_sliced_atoms`` returns those of its first
          configuration. Each member of an ensemble is a crystal of its own,
          and the core-loss drivers take the sites of each member from it.
        - The result is cached; the tile is non-trivial for large supercells.

        Returns
        -------
        sliced_atoms : BaseSlicedAtoms
        """
        if self._sliced_atoms is not None:
            return self._sliced_atoms

        if not hasattr(self._potential_unit, "get_transformed_atoms"):
            raise RuntimeError(
                "Cannot derive atoms from a CrystalPotential whose "
                f"potential_unit ({type(self._potential_unit).__name__}) does "
                "not expose 'get_transformed_atoms' (e.g. a precomputed "
                "PotentialArray). Pass the scattering sites explicitly instead."
            )

        if self._has_displaced_atoms:
            tiled_atoms = self._displaced_atoms()
        else:
            unit_atoms = self._potential_unit.get_transformed_atoms(translate=True)
            tiled_atoms = unit_atoms * self._repetitions

        self._sliced_atoms = SliceIndexedAtoms(
            tiled_atoms, slice_thickness=self.slice_thickness
        )

        return self._sliced_atoms

    @property
    def _has_displaced_atoms(self) -> bool:
        """Whether the unit is a pool of displaced configurations of atoms it
        can return (see `_displaced_atoms`): the crystals of the members of an
        ensemble then differ in their atoms."""
        frozen_phonons = getattr(self._potential_unit, "frozen_phonons", None)
        return (
            hasattr(self._potential_unit, "to_atoms_ensemble")
            and isinstance(frozen_phonons, BaseFrozenPhonons)
            and not isinstance(frozen_phonons, DummyFrozenPhonons)
        )

    def _join_edges(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The positions [Å] along each axis of the unit where the configurations of
        the mosaic can be joined: its pixels along x and y and its slice limits."""
        unit = self._potential_unit
        x, y = (
            np.arange(n) * d for n, d in zip(unit._valid_gpts, unit._valid_sampling)
        )
        z = np.cumsum((0.0,) + tuple(unit.slice_thickness)[:-1])
        return x, y, z

    def _joins(self) -> tuple[list[int], list[float]]:
        """Where the configurations of the mosaic are joined along x, y and z, as
        indices of `_join_edges`, and the distance [Å] to the nearest atom there.

        A repeated unit extends from the join of its tile to that of the next, so an
        atom on a face of the unit, whose potential is half on either side of it, is
        taken whole from one configuration.
        """
        atoms = self._potential_unit.get_transformed_atoms(translate=True)
        if len(atoms) == 0:
            return [0, 0, 0], [np.inf] * 3
        periods = tuple(self._potential_unit._valid_extent) + (
            self._potential_unit.thickness,
        )
        joins = [
            _farthest_edge(edges, atoms.positions[:, axis], period)
            for axis, (edges, period) in enumerate(zip(self._join_edges(), periods))
        ]
        return [index for index, _ in joins], [distance for _, distance in joins]

    # The joins of a crystal on the finer grid, which are those on its own.
    _pool_joins: Optional[list[int]] = None

    def _finer_joins(self, pool) -> list[int]:
        """The `_joins_of_pool` on the finer grid: the pixels nearest to them, so that
        the configurations are joined in the same gaps on both grids. `pool` is the
        array of the pool on the crystal's own grid."""
        joins = self._joins_of_pool(pool)
        finer = self.potential_unit._finer_gpts()
        x, y = (round(i * m / n) % m for i, n, m in zip(joins, pool.shape[-2:], finer))
        return [x, y, joins[2]]

    def _joins_of_pool(self, pool) -> list[int]:
        """The `_joins` of a mosaic of the configurations in the array `pool`. A unit
        that does not know its atoms, such as a built potential, is joined where its
        configurations differ least along x and y, and at its faces along z."""
        if self._pool_joins is not None:
            return self._pool_joins

        if hasattr(self._potential_unit, "get_transformed_atoms"):
            return self._joins()[0]

        projected = pool.sum(axis=1)
        spread = ((projected - projected.sum(axis=0) / len(pool)) ** 2).sum(axis=0)
        joins = []
        for axis in (0, 1):
            pixels = asnumpy(spread.sum(axis=1 - axis))
            # the pixels on either side of the join
            joins.append(int(np.argmin(pixels + np.roll(pixels, 1))))
        return joins + [0]

    def _tiles_of_slice(self, drawn_tiles, i: int, joins: list[int]) -> np.ndarray:
        """The configuration of every lateral tile in slice `i` of the crystal, of the
        mosaic `drawn_tiles`. The slices of a unit before the join along z belong to
        the repetition above, those of the first repetition to the last."""
        repetition, j = divmod(i, len(self.potential_unit))
        return drawn_tiles[repetition if j >= joins[2] else repetition - 1]

    def _warn_if_joins_cut_atoms(self) -> None:
        """Warn when the unit has no gap to join its configurations in."""
        if (
            self._potential_unit.num_configurations == 1
            or self._phase_scrambles
            or not hasattr(self._potential_unit, "get_transformed_atoms")
        ):
            return

        distances = self._joins()[1]
        cut = [
            axis
            for axis, distance, repetitions in zip("xyz", distances, self._repetitions)
            if repetitions > 1 and distance < _JOIN_WARNING_DISTANCE
        ]
        if cut:
            warnings.warn(
                "The atoms of the potential unit leave no gap along "
                f"{' and '.join(cut)} in which its frozen-phonon configurations can be "
                f"joined: every {'slice limit' if cut == ['z'] else 'plane'} is within "
                f"{_JOIN_WARNING_DISTANCE} Å of an atom. The atoms there are cut, left "
                "out or doubled, and the scattering to high angles is too strong. Use "
                "slices that do not start on the atomic planes, a larger unit, which "
                "has fewer such atoms, or frozen phonons of the whole crystal, "
                "`Potential(FrozenPhonons(atoms * repetitions, ...))`.",
                stacklevel=_stacklevel_outside_package(),
            )

    def _displaced_atoms(self) -> Atoms:
        """The displaced atoms of the crystal `generate_slices` builds: for
        every repeated unit, the configuration of the pool that `_draw_mosaic`
        draws for it, translated to the offset of the unit."""
        member_seed = None if self.seeds is None else int(self.seeds[0])
        pool_unit = self._pool_unit_for_member(member_seed)
        # The configurations of the pool, in the order its build stacks them:
        # transformed to the unit's box, displaced, and wrapped into it (see
        # Potential.to_atoms_ensemble), exactly as the pool's slices hold them.
        configurations = list(
            np.asarray(pool_unit.to_atoms_ensemble().trajectory, dtype=object).ravel()
        )
        drawn_tiles = self._draw_mosaic(len(configurations))
        if drawn_tiles is None:
            drawn_tiles = np.zeros(
                (self.repetitions[2],) + tuple(self.repetitions[:2]), dtype=int
            )

        # The unit's box, as the mosaic places it: lateral tile (a, b) of
        # z-repetition k is offset by (a, b, k) times the box, and holds the atoms
        # from its joins to those of the next tile (see `_joins`).
        box = np.asarray(pool_unit.box, dtype=float)
        joins = np.array(
            [edges[i] for edges, i in zip(self._join_edges(), self._joins()[0])]
        )
        arrays: dict[str, list[np.ndarray]] = {
            key: [] for key in configurations[0].arrays
        }
        for (k, a, b), config_idx in np.ndenumerate(drawn_tiles):
            configuration = configurations[config_idx]
            offset = box * (a, b, k) + box * (configuration.positions < joins)
            for key in arrays:
                value = configuration.arrays[key]
                arrays[key].append(value + offset if key == "positions" else value)

        displaced = Atoms(cell=np.diag(box * np.array(self.repetitions)), pbc=True)
        for key, values in arrays.items():
            displaced.arrays[key] = np.concatenate(values)
        displaced.arrays.pop(SOURCE_INDEX, None)
        return displaced

    @classmethod
    def _from_partitioned_args_func(cls, *args, **kwargs):
        args = unpack_blockwise_args(args)
        potential, seed, shared_pool, member_pools = args[0]
        if hasattr(potential, "item"):
            potential = potential.item()

        if seed is not None:
            num_frozen_phonons = len(seed)
        else:
            num_frozen_phonons = None

        # the atoms near a surface were reported where the crystal was made
        with _box_strain_warning_silenced():
            new = cls(
                potential_unit=potential,
                seeds=seed,
                num_frozen_phonons=num_frozen_phonons,
                **kwargs,
            )
        new._shared_pool = shared_pool
        new._member_pools = member_pools
        return _wrap_with_array(new)

    def _from_partitioned_args(self):
        kwargs = self._copy_kwargs(
            exclude=("potential_unit", "seeds", "num_frozen_phonons")
        )
        output = partial(self._from_partitioned_args_func, **kwargs)
        return output

    def _partition_args(self, chunks: Optional[Chunks] = None, lazy: bool = True):
        if chunks is None:
            chunks = 1

        chunks = validate_chunks(self.ensemble_shape, chunks)
        # print(self.ensemble_shape)

        if chunks == ():
            old_chunks = ()
            chunks = ((1,),)
        else:
            old_chunks = chunks

        potential_unit = self.potential_unit
        # A lazily built PotentialArray unit is computed once, here, for all
        # ensemble members. Left lazy, every member's generate_slices would
        # compute it again, as a nested compute inside that member's task.
        unit_is_lazy = (
            isinstance(potential_unit, PotentialArray) and potential_unit.is_lazy
        )
        # Unless every member reseeds its own frozen-phonon pool (see
        # _pool_unit_for_member), the members of an unbuilt unit draw from one
        # pool. It is built once, here, for all members and blocks, rather
        # than by every member's generate_slices. Members that reseed their
        # pools are given them in a lazy graph or hold them in
        # _holding_build_state (see below).
        shared_pool = self._shared_pool
        member_pools = self._member_pools
        fp = getattr(potential_unit, "frozen_phonons", None)
        pool_per_member = (
            self.seeds is not None
            and isinstance(fp, FrozenPhonons)
            and fp.num_configs > 1
        )
        build_pool = (
            shared_pool is None
            and not pool_per_member
            and not isinstance(potential_unit, PotentialArray)
        )

        if lazy:
            if unit_is_lazy:
                # one task of this graph, which every block depends on
                lazy_unit = dask.delayed(potential_unit._from_arrays)(
                    potential_unit.array,
                    potential_unit._finer_array,
                    potential_unit._copy_kwargs(exclude=("array",)),
                )
            else:
                lazy_unit = dask.delayed(potential_unit)

            if build_pool:
                # one task of this graph, which every block depends on; it
                # derives the pool from the graph's one copy of the unit
                shared_pool = dask.delayed(self._build_shared_pool)(
                    lazy_unit, self._min_pool_size, self._surface_repetitions
                )
            elif shared_pool is not None:
                shared_pool = dask.delayed(shared_pool)

            if pool_per_member and member_pools is None:
                # One task per member, which every block of the member depends
                # on, so that each member's pool is built once per graph rather
                # than once per block. Like the shared pool, it is derived from
                # the graph's one copy of the unit. A pool is held until the last
                # block of its member has run.
                member_pools = self._build_member_pools(
                    lazy_unit, dask.delayed(self._build_member_pool)
                )

            arrays = []

            for i, (start, stop) in enumerate(chunk_ranges(chunks)[0]):
                if self.seeds is not None:
                    seeds = self.seeds[start:stop]
                else:
                    seeds = None

                lazy_args = dask.delayed(_wrap_with_array)(
                    (
                        lazy_unit,
                        seeds,
                        shared_pool,
                        None if member_pools is None else member_pools[start:stop],
                    ),
                    ndims=1,
                )
                lazy_array = da.from_delayed(lazy_args, shape=(1,), dtype=object)
                arrays.append(lazy_array)

            array = da.concatenate(arrays)

            if old_chunks == ():
                array = array[0]

        else:
            if unit_is_lazy:
                potential_unit = potential_unit.ensure_computed(progress_bar=False)
            if build_pool:
                shared_pool = self._build_shared_pool(
                    potential_unit, self._min_pool_size, self._surface_repetitions
                )
            elif pool_per_member and member_pools is None and self._hold_member_pools:
                member_pools = self._member_pools = self._build_member_pools(
                    potential_unit, self._build_member_pool
                )

            array = np.zeros((len(chunks[0]),), dtype=object)
            for i, (start, stop) in enumerate(chunk_ranges(chunks)[0]):
                if self.seeds is not None:
                    seeds = self.seeds[start:stop]
                else:
                    seeds = None

                # An eager ensemble runs its members one after another. A member
                # that reseeds its pool builds it for each multislice it runs,
                # unless it was given its pool as a member of a lazy block, or
                # runs them inside _holding_build_state, which keeps the pool
                # built above.
                itemset(
                    array,
                    i,
                    (
                        potential_unit,
                        seeds,
                        shared_pool,
                        None if member_pools is None else member_pools[start:stop],
                    ),
                )

            if old_chunks == ():
                array = _wrap_with_array(array[0], ndims=0)

        return (array,)

    def _build_member_pools(self, unit, build) -> tuple:
        """The pools of the members of this crystal, one for each seed, made by
        `build` (`_build_member_pool`, or a delayed version of it)."""
        return tuple(
            build(unit, self._min_pool_size, int(seed), self._surface_repetitions)
            for seed in self.seeds
        )

    @contextmanager
    def _holding_build_state(self):
        """Holds the pools of the members that reseed their own for the
        multislices inside the context (see `_partition_args`); on exit the
        crystal holds the pools and the hold it had on entry. A crystal with N
        members holds N pools inside the context; `SMatrix.build` enters it with
        crystals of one member."""
        prior_pools, prior_hold = self._member_pools, self._hold_member_pools
        self._hold_member_pools = True
        try:
            yield
        finally:
            self._hold_member_pools = prior_hold
            self._member_pools = prior_pools

    @property
    def _min_pool_size(self) -> int:
        """The number of configurations the pool is enlarged to (see `_pool_unit`):
        the number of lateral tiles, which is 1 for a phase-scrambled crystal, since
        `__init__` refuses its lateral repetitions. A unit of one configuration is
        not enlarged, whatever this returns."""
        return self.repetitions[0] * self.repetitions[1]

    @classmethod
    def _root_seed_of(
        cls, potential_unit: BasePotential
    ) -> int | tuple[int, ...] | None:
        """The entropy of the ``np.random.SeedSequence`` that draws the mosaic
        of a crystal without ``seeds``, and from which the member seeds of one
        with only ``num_frozen_phonons`` are spawned.

        It is fixed when the crystal is created, so that every
        ``generate_slices`` call of one crystal (every lazy block, every pass
        of a simulation) draws the same crystal. For a ``FrozenPhonons`` unit
        it is all of the unit's seeds followed by a tag, so a seeded
        ``FrozenPhonons`` makes the crystal reproducible, and its streams are
        independent of the ``default_rng(seed)`` streams ``FrozenPhonons``
        draws its configurations from. Any other unit with more than one
        configuration gets fresh entropy. A unit with one configuration draws
        no mosaic and gets none.
        """
        fp = getattr(potential_unit, "frozen_phonons", None)
        if isinstance(fp, FrozenPhonons):
            return (*(int(seed) for seed in fp.seed), cls._root_seed_tag)
        if potential_unit.num_configurations > 1:
            return np.random.SeedSequence().entropy
        return None

    def _pool_unit_for_member(self, member_seed: Optional[int]) -> BasePotential:
        """The unit to draw pool configurations from for one ensemble member, or
        for the single default builder (see `_pool_unit`)."""
        return self._pool_unit(self.potential_unit, self._min_pool_size, member_seed)

    @classmethod
    def _build_shared_pool(
        cls, unit: BasePotential, n_tiles: int, surface_repetitions: int | None
    ) -> PotentialArray:
        """The pool every member draws from, unless each reseeds its own."""
        return cls._build_pool_array(
            cls._pool_unit(unit, n_tiles, None), surface_repetitions
        )

    @classmethod
    def _build_member_pool(
        cls,
        unit: BasePotential,
        n_tiles: int,
        member_seed: int,
        surface_repetitions: int | None,
    ) -> PotentialArray:
        """The pool of the member with seed `member_seed`, which reseeds its own."""
        return cls._build_pool_array(
            cls._pool_unit(unit, n_tiles, member_seed), surface_repetitions
        )

    @property
    def _surface_repetitions(self) -> int | None:
        """What a pool needs to know of the surfaces of this crystal: its number of
        z-repetitions when they are corrected, otherwise None."""
        return self.repetitions[2] if self._correct_surfaces else None

    @classmethod
    def _build_pool_array(
        cls, pool_unit: BasePotential, surface_repetitions: int | None
    ) -> PotentialArray:
        """
        Build the pool of configurations the slices of a crystal are drawn from.

        The pool holds the slices of the unit. For a crystal with corrected surfaces
        (`surface_repetitions` is its number of z-repetitions), the slices of a
        stack of units follow them along the slice axis, calculated as in a slab: the
        atoms of the stack alone, and the potential that falls beyond its ends added
        to the slices next to them. A crystal takes the slices within the cutoff of
        its surfaces from the stack (see `_pool_indices`), and the others from the
        unit.
        """
        units = None
        if surface_repetitions is not None:
            units = _surface_units(pool_unit, True, surface_repetitions)

        potentials = pool_unit.build(lazy=False)

        if units is not None:
            finer_array = potentials._finer_array
            if finer_array is not None:
                finer_array = cls._append_surface_stack(
                    finer_array,
                    pool_unit._on_finer_grid(),  # type: ignore[attr-defined]
                    units,
                )
            potentials = potentials.__class__(
                cls._append_surface_stack(potentials.array, pool_unit, units),
                slice_thickness=tuple(pool_unit.slice_thickness) * (1 + units.stack),
                extent=potentials.extent,
                ensemble_axes_metadata=potentials.ensemble_axes_metadata,
            )
            potentials._set_finer_array(finer_array, checked=False)
        return potentials

    @classmethod
    def _append_surface_stack(cls, array, pool_unit: BasePotential, units):
        """`array`, the slices of the unit, followed by those of the stack of units."""
        configurations = np.asarray(
            pool_unit.to_atoms_ensemble().trajectory,  # type: ignore[attr-defined]
            dtype=object,
        ).ravel()
        stack = cls._build_surface_stack(pool_unit, configurations, units)
        single = array.ndim == 3
        if single:
            array = array[None]
        array = get_array_module(pool_unit.device).concatenate([array, stack], axis=1)
        return array[0] if single else array

    @staticmethod
    def _build_surface_stack(
        pool_unit: Potential,
        configurations: Sequence[Atoms],
        units: _SurfaceUnits,
    ):
        """The slices of a stack of `units.stack` copies of each configuration of the
        unit, with the configuration axis first.

        The stack is between layers of vacuum, `units.vacuum` units thick, that hold the
        potential of its atoms beyond it, and keep its periodic images out of reach.
        What falls in them is added to the slice of the stack next to them, which is
        where a slab without the vacuum would put it.
        """
        xp = get_array_module(pool_unit.device)
        unit_slice_thickness = tuple(pool_unit.slice_thickness)
        n_unit = len(unit_slice_thickness)
        n_vacuum = n_unit * units.vacuum
        slice_thickness = unit_slice_thickness * (units.stack + 2 * units.vacuum)

        box = np.asarray(pool_unit.box, dtype=float)
        height = box[2] * units.vacuum

        stacks = []
        for configuration in configurations:
            atoms = configuration * (1, 1, units.stack)
            atoms.positions[:, 2] += height
            atoms.set_cell([box[0], box[1], sum(slice_thickness)], scale_atoms=False)
            atoms.pbc = True

            potential = Potential(
                atoms,
                gpts=pool_unit._valid_gpts,
                slice_thickness=slice_thickness,
                z_shift=0.0,  # the configurations are in the frame of the slices
                integrator=pool_unit.integrator,
                device=pool_unit.device,
            )
            array = potential._on_own_grid().build(lazy=False).array
            stack = array[n_vacuum : n_vacuum + n_unit * units.stack].copy()
            stack[0] += array[:n_vacuum].sum(0)
            stack[-1] += array[array.shape[0] - n_vacuum :].sum(0)
            stacks.append(stack)

        return xp.stack(stacks)

    def _evaluates_finer_grid(self) -> bool:
        return (
            super()._evaluates_finer_grid()
            and not self._phase_scrambles
            and self.potential_unit._evaluates_finer_grid()
        )

    @property
    def coarse_grid(self) -> bool:
        return getattr(self.potential_unit, "coarse_grid", False)

    def _on_own_grid(self):
        new = copy.copy(self)
        new._potential_unit = self.potential_unit._on_own_grid()
        return new

    def _holding_slices_of_units(self):
        new = copy.copy(self)
        new._shared_pool = self._built_pool()
        return new

    def _finer_gpts(self) -> tuple[int, int]:
        n, m = self.potential_unit._finer_gpts()  # type: ignore[attr-defined]
        return n * self.repetitions[0], m * self.repetitions[1]

    def _on_finer_grid(self):
        finer = super()._on_finer_grid()
        finer._potential_unit = self.potential_unit._on_finer_grid()
        pool = self._built_pool()
        finer._shared_pool = pool._on_finer_grid()
        if pool.shape[0] > 1:
            finer._pool_joins = self._finer_joins(pool.array)
        finer._member_pools = None
        return finer

    def generate_transmission_functions(
        self, energy: float, first_slice: int = 0, last_slice: Optional[int] = None
    ):
        pool = self._built_pool() if self._evaluates_finer_grid() else None
        if pool is None or pool._finer_array is None:
            yield from BasePotential.generate_transmission_functions(
                self, energy, first_slice, last_slice
            )
            return

        first_slice, last_slice = self._slice_range(first_slice, last_slice)
        xp = get_array_module(self.device)
        unit = self.potential_unit
        finer_array = pool._finer_array
        tile_xy = self.repetitions[:2]
        drawn_tiles = self._draw_mosaic(finer_array.shape[0])
        if drawn_tiles is not None:
            joins = self._finer_joins(pool.array)
        # the transmission function of a mosaic of configurations has frequencies that
        # those of its tiles do not, so it is evaluated whole
        grid = unit if drawn_tiles is None else self
        transmission = finer_grid_transmission(
            grid._valid_gpts, grid._valid_sampling, grid._finer_gpts(), self.device
        )
        sigma = float(energy2sigma(energy))
        pool_indices = self._pool_indices()
        exit_plane_after = self._exit_plane_after

        # The transmission functions of the unit are kept, and those of the crystal for
        # as long as someone else does, so that repeated slices are one object.
        units: dict[int, np.ndarray] = {}
        tiled: weakref.WeakValueDictionary = weakref.WeakValueDictionary()

        for i in range(first_slice, last_slice):
            j = int(pool_indices[i])
            slic = None
            # an object has one set of exit planes
            exit_planes = tuple(np.where(exit_plane_after[i : i + 1])[0])
            if drawn_tiles is None:
                slic = tiled.get((j, exit_planes))
            if slic is None:
                if drawn_tiles is None:
                    if j not in units:
                        units[j] = transmission(None, finer_array[0, j], sigma)
                    array = xp.tile(units[j], tile_xy)
                else:
                    tiles = self._tiles_of_slice(drawn_tiles, i, joins)
                    field = _mosaic(finer_array[:, j], tiles, joins)
                    array = transmission(None, field, sigma)
                slic = TransmissionFunction(
                    array[None],
                    slice_thickness=self.slice_thickness[i : i + 1],
                    extent=self.extent,
                    energy=energy,
                )
                slic._exit_planes = exit_planes
                if drawn_tiles is None:
                    tiled[(j, exit_planes)] = slic
            yield slic

    def _pool_indices(self) -> np.ndarray:
        """The slice of the pool (see `_build_pool_array`) of every slice of the
        crystal."""
        n_unit = len(self.potential_unit)
        n_repetitions = self.repetitions[2]
        indices = np.tile(np.arange(n_unit), n_repetitions)

        units = _surface_units(
            self.potential_unit, self._correct_surfaces, n_repetitions
        )
        if units is None:
            return indices

        crystal = np.arange(n_unit * n_repetitions)
        repetition = crystal // n_unit
        # The stack follows the unit in the pool; its first units are the entrance
        # surface, and its last the exit surface.
        exit_surface = repetition >= n_repetitions - units.surface
        indices[exit_surface] = (
            n_unit + crystal[exit_surface] - (n_repetitions - units.stack) * n_unit
        )
        entrance_surface = repetition < units.surface
        indices[entrance_surface] = n_unit + crystal[entrance_surface]
        return indices

    @staticmethod
    def _pool_unit(
        unit: BasePotential, n_tiles: int, member_seed: Optional[int]
    ) -> BasePotential:
        """Return the unit potential to draw pool configurations from for one
        ensemble member (``member_seed`` is that member's seed), or for the
        single default builder (``member_seed`` is None), of a crystal of
        ``n_tiles`` lateral tiles of ``unit``.

        Two independent adjustments are made when the unit carries frozen
        phonons; a precomputed ``PotentialArray`` unit has a fixed pool and is
        always returned unchanged.

        1. **Enlarge to the tile count.** A frozen-phonon ``CrystalPotential``
           assembles each slice as a mosaic: every lateral tile draws an
           independent pool configuration. If the pool holds fewer
           configurations than there are lateral tiles
           (``repetitions[0] * repetitions[1]``), some tiles must reuse a
           configuration -- reintroducing the artificial in-plane periodicity
           the mosaic is meant to remove. The pool is transparently enlarged
           to the tile count (warning).

        2. **Reseed per ensemble member.** Every ensemble member is built from
           the *same* ``potential_unit`` object, so without reseeding every
           member would draw from an identical, fixed pool of configurations
           -- differing only in how those same snapshots are arranged across
           the crystal, not in which atomic displacements exist. That is a
           much weaker form of independence than a frozen-phonon ensemble is
           supposed to provide, and sizing the pool cannot fix it (drawing
           from a bigger *shared* pool still shares it). Instead, when this
           call belongs to an ensemble (``member_seed`` is not None), the pool
           is quietly rebuilt with ``member_seed`` as its root seed, so each
           member gets its own independent set of atomic snapshots. This adds
           no cost: the pool was already rebuilt once per member.
        """
        fp = getattr(unit, "frozen_phonons", None)
        if not isinstance(fp, FrozenPhonons) or fp.num_configs <= 1:
            return unit

        enlarge = fp.num_configs < n_tiles
        reseed = member_seed is not None
        if not enlarge and not reseed:
            return unit

        if enlarge:
            warnings.warn(
                f"frozen-phonon pool ({fp.num_configs}) is smaller than the "
                f"number of lateral tiles ({n_tiles}); enlarging the pool to "
                f"{n_tiles} so each tile draws a distinct configuration and no "
                "lateral duplication occurs. Pass a unit with "
                f"num_configs >= {n_tiles} to silence this."
            )

        new_fp = FrozenPhonons(
            fp.atoms,
            num_configs=n_tiles if enlarge else fp.num_configs,
            sigmas=fp.sigmas,
            directions=fp.directions,
            ensemble_mean=fp.ensemble_mean,
            seed=int(member_seed) if reseed else int(fp.seed[0]),
        )
        if "frozen_phonons" in unit._arg_keys(type(unit)):
            # ``GPAWPotential`` takes its frozen phonons next to its calculators,
            # which may be unread ``.gpw`` paths that its constructor cannot take
            # back. Only the frozen phonons differ, so the calculators are shared.
            pool_unit = copy.copy(unit)
            pool_unit._frozen_phonons = new_fp
            return pool_unit

        kwargs = unit._copy_kwargs(exclude=("atoms",))
        # The unit's box was reported when the potential was constructed.
        with _box_strain_warning_silenced():
            return type(unit)(new_fp, **kwargs)

    def _built_pool(self) -> PotentialArray:
        """The configurations the slices are drawn from, in memory, with a leading
        configuration axis."""
        if self._shared_pool is not None:
            pool_unit = self._shared_pool
        elif self._member_pools is not None:
            pool_unit = self._member_pools[0]
        else:
            member_seed = None if self.seeds is None else int(self.seeds[0])
            pool_unit = self._pool_unit_for_member(member_seed)
        if not isinstance(pool_unit, PotentialArray):
            potentials = self._build_pool_array(pool_unit, self._surface_repetitions)
        else:
            potentials = pool_unit

        assert isinstance(potentials, PotentialArray)

        if len(potentials.shape) == 3:
            potentials = potentials.expand_dims(axis=0)

        # A lazily-built PotentialArray unit (the default of Potential.build())
        # carries a dask array, and tiling it would yield dask-backed slices:
        # eager consumers such as build(lazy=False) cannot place those into a
        # CuPy array, and on CPU compute them one slice at a time. The unit cell
        # is small; materialise it once, into a new object, so that the caller's
        # unit stays lazy. Blocks from _partition_args already receive it in
        # memory; this covers direct calls. The synchronous scheduler keeps a
        # compute that runs inside a task from starting a nested thread pool,
        # and CuPy kernels from running concurrently.
        potentials = potentials.ensure_computed(
            scheduler="synchronous", progress_bar=False
        )
        potentials._valid_finer_array()
        return potentials

    def _mixing_rng(self) -> np.random.Generator:
        # The seed of the first member, as the pool uses (see `_built_pool`), or,
        # without seeds, the crystal's root seed, so every call draws the same.
        if self.seeds is None:
            return np.random.default_rng(np.random.SeedSequence(self._root_seed))
        return np.random.default_rng(int(self.seeds[0]))

    def _draw_scramble_phases(self, n_configs: int) -> np.ndarray:
        """The random phases [cycles] with which ``mixing="phase_scramble"``
        combines the pool configurations: ``n_configs - 1`` for every slice of
        the crystal (the first configuration keeps phase zero). Drawn for the
        whole crystal at once, so every chunk of it sees the same phases."""
        return self._mixing_rng().random((len(self._pool_indices()), n_configs - 1))

    def _draw_mosaic(self, n_configs: int) -> Optional[np.ndarray]:
        """The pool configuration of every repeated unit of the crystal, drawn
        from a pool of `n_configs` configurations: an index into the pool for
        every lateral tile of every z-repetition, with axes z-repetition,
        ``repetitions[0]`` and ``repetitions[1]``. None for a pool of one
        configuration, which is tiled instead.

        The draws come from the seed of the first member, as the pool does (see
        `_built_pool`), or, without seeds, from the crystal's root seed, so
        every call draws the same mosaic. `generate_slices` assembles the slices
        from it and `get_sliced_atoms` places the displaced atoms on it; both
        must take it from here, or the core-loss sites stop following the
        configurations the elastic slices are built from.
        """
        if n_configs <= 1:
            return None

        rng = self._mixing_rng()

        tile_xy = self.repetitions[:2]
        n_tiles = tile_xy[0] * tile_xy[1]

        # Balanced global drawing: every pool configuration receives a total
        # usage budget of floor/ceil(total_slots / n_configs) over the whole
        # crystal (all lateral tiles x all z-repetitions), and each z-layer
        # draws the ``n_tiles`` configurations with the most budget remaining
        # (random tie-breaking keeps assignments uniform). Drawing each layer
        # independently instead (i.e. with replacement across z) lets the
        # same configuration recur in many layers even when the pool is large
        # enough to avoid it, correlating slices along z and measurably
        # inflating thermal-diffuse statistics above the tiled-atoms ground
        # truth. With budgets, reuse is the minimum the pool size allows and
        # is spread evenly: once ``n_configs >= n_tiles * repetitions[2]``
        # every unit cell in the crystal receives a distinct configuration --
        # statistically identical to tiling the displaced atoms directly.
        # Within a layer draws remain distinct whenever the pool allows (no
        # in-plane duplication), as before.
        total_slots = n_tiles * self.repetitions[2]
        base, extra = divmod(total_slots, n_configs)
        budgets = np.full(n_configs, base, dtype=np.int64)
        if extra:
            budgets[rng.permutation(n_configs)[:extra]] += 1

        def _draw_config_tiles() -> np.ndarray:
            if n_configs >= n_tiles:
                # The ``n_tiles`` most-underused configurations, in random
                # order (permute first; the stable sort then orders by budget
                # only, keeping ties shuffled).
                order = rng.permutation(n_configs)
                chosen = order[np.argsort(-budgets[order], kind="stable")[:n_tiles]]
            else:
                # Pool smaller than a single layer: in-plane repeats are
                # unavoidable; cycle freshly shuffled permutations to spread
                # them as evenly as possible.
                n_perms = -(-n_tiles // n_configs)  # ceil
                chosen = np.concatenate(
                    [rng.permutation(n_configs) for _ in range(n_perms)]
                )[:n_tiles]
            np.subtract.at(budgets, chosen, 1)
            return chosen.reshape(tile_xy)

        # One layer after another, in z order: the draws of a layer depend on
        # the budgets the layers before it left.
        return np.stack([_draw_config_tiles() for _ in range(self.repetitions[2])])

    def generate_slices(
        self,
        first_slice: int = 0,
        last_slice: Optional[int] = None,
        return_depth: bool = False,
        energy: Optional[float] = None,
    ):
        """
        Generate the slices for the potential.

        Parameters
        ----------
        first_slice : int, optional
            Index of the first slice of the generated potential.
        last_slice : int, optional
            Index of the last slice of the generated potential.
        return_depth : bool
            If True, return the depth of each generated slice.
        energy : float, optional
            Electron energy [eV]. Required for ``mixing="phase_scramble"``, whose
            slices are transmission functions; not used otherwise.

        Returns
        -------
        slices : generator of PotentialArray or TransmissionFunction
            Generator for the array of slices, which are `TransmissionFunction`
            objects for ``mixing="phase_scramble"``.
        """
        if self._phase_scrambles and energy is None:
            self._require_unmixed("generate_slices() without energy")
        return self._generate_slices(first_slice, last_slice, return_depth, energy)

    def _generate_slices(
        self,
        first_slice: int,
        last_slice: Optional[int],
        return_depth: bool,
        energy: Optional[float],
    ):
        potentials = self._built_pool()

        first_slice, last_slice = self._slice_range(first_slice, last_slice)

        exit_plane_after = self._exit_plane_after
        cum_thickness = np.cumsum(self.slice_thickness)
        unit_slices = len(self.potential_unit)
        global_idx = 0  # global slice counter across all z-repetitions
        pool_indices = self._pool_indices()

        # Lazy cache of tiled pool slices, keyed by (config_idx, slice_idx).
        # Without it each (z-rep, unit-slice) pair re-tiles the same array via
        # ``.tile(self.repetitions[:2])`` — for the no-frozen-phonon case
        # (n_configs == 1) every z-rep produces an identical result so the
        # cost scales linearly with ``repetitions[2]``. The cache turns this
        # into ``n_configs * len(pool)`` unique tile calls.
        # For the SrTiO3 tutorial (reps=(4,4,25), 2 unit slices, no FP) this
        # is 2 tiles instead of 50; the cache footprint is bounded by the
        # tiled-unit byte size and released with the generator.
        tiled_cache: dict[tuple[int, int], PotentialArray] = {}
        tile_xy = self.repetitions[:2]

        n_configs = potentials.shape[0]

        # The mosaic path (frozen-phonon pools, n_configs > 1) needs random
        # per-tile access into the pool; the pool array is eager (see above).
        xp = get_array_module(self.device)
        _pool_array = potentials.array

        def _tiled_slice(config_idx: int, j: int) -> PotentialArray:
            key = (config_idx, j)
            cached = tiled_cache.get(key)
            if cached is not None:
                return cached
            slic = potentials.__class__(
                xp.tile(_pool_array[config_idx, j], tile_xy)[None],
                potentials.slice_thickness[j : j + 1],
                extent=self.extent,
            )
            tiled_cache[key] = slic
            return slic

        use_phase_scramble = self._phase_scrambles

        if use_phase_scramble:
            sigma = float(energy2sigma(energy))
            antialias = AntialiasAperture()

            finer_array = potentials._finer_array
            if finer_array is not None:
                unit = self.potential_unit
                finer_grid = finer_grid_transmission(
                    unit._valid_gpts,
                    unit._valid_sampling,
                    finer_array.shape[-2:],
                    self.device,
                )

            def _combined_on_finer_grid(global_idx: int, j: int):
                # as in `_phase_scrambled_slice`, of transmission functions that are
                # inside the antialiasing aperture already
                combined = finer_grid.frequencies(None, finer_array[0, j], sigma)
                for n, phase in enumerate(scramble_phases[global_idx], start=1):
                    combined += complex(np.exp(2j * np.pi * phase)) * (
                        finer_grid.frequencies(None, finer_array[n, j], sigma)
                    )
                return TransmissionFunction(
                    finer_grid.from_frequencies(combined / n_configs)[None],
                    slice_thickness=(potentials.slice_thickness[j],),
                    extent=self.extent,
                    energy=energy,
                )

            def _phase_scrambled_slice(global_idx: int, j: int) -> TransmissionFunction:
                if finer_array is not None:
                    return _combined_on_finer_grid(global_idx, j)
                # Mendis 2023, eq. 7c: Q'(r) = (1 / N) sum_n exp(i theta_n) Q_n(r),
                # one set of phases over the whole slice (`__init__` refuses
                # lateral tiles). The Q_n are made one at a time and not kept:
                # each lazy block runs its own generator, so a cache of them would
                # be held once per block computed at the same time.
                combined = complex_exponential(sigma * _pool_array[0, j])
                for n, phase in enumerate(scramble_phases[global_idx], start=1):
                    # a Python scalar keeps the precision of the array on every
                    # backend
                    combined += complex(np.exp(2j * np.pi * phase)) * (
                        complex_exponential(sigma * _pool_array[n, j])
                    )
                combined = combined[None] / n_configs
                # the multislice step does not bandlimit a TransmissionFunction
                return antialias.bandlimit(
                    TransmissionFunction(
                        combined,
                        slice_thickness=(potentials.slice_thickness[j],),
                        extent=self.extent,
                        energy=energy,
                    ),
                    in_place=True,
                )

        def _mosaic_slice(config_tiles: np.ndarray, j: int) -> PotentialArray:
            # Assemble pool slice ``j`` of the lateral supercell by placing an
            # *independently drawn* pool configuration at every lateral
            # repetition (a mosaic), rather than replicating a single displaced
            # unit across all tiles. This is what reproduces genuine lateral
            # (in-plane) thermal disorder: with plain ``.tile()`` every one of
            # the ``repetitions[0] * repetitions[1]`` tiles is a bit-identical
            # copy, so there is no in-plane disorder at all and no diffuse
            # (Kikuchi) scattering can form. ``config_tiles`` holds one pool
            # index per lateral tile, shaped ``repetitions[:2]``.
            return potentials.__class__(
                _mosaic(_pool_array[:, j], config_tiles, joins)[None],
                potentials.slice_thickness[j : j + 1],
                extent=self.extent,
            )

        # The whole mosaic is drawn up front, whatever the requested window, so
        # that different chunks of the same crystal see the same per-layer
        # configuration draws (see _draw_mosaic). Phase scrambling combines every
        # pool configuration in every slice instead of drawing a mosaic; its
        # phases are drawn up front for the same reason.
        if use_phase_scramble:
            drawn_tiles = None
            scramble_phases = self._draw_scramble_phases(n_configs)
        else:
            drawn_tiles = self._draw_mosaic(n_configs)
            if drawn_tiles is not None:
                joins = self._joins_of_pool(_pool_array)

        for i in range(self.repetitions[2]):
            # An independent displaced realisation per unit cell in the x, y
            # and z supercell directions. For a single-config pool this
            # collapses to the cheap cached ``.tile()`` path below.
            if global_idx + unit_slices <= first_slice:
                # This entire z-repetition is before the requested window;
                # advance the counter and skip.
                global_idx += unit_slices
                continue

            if global_idx >= last_slice:
                # Past the requested window; nothing more to yield.
                return

            for j in range(unit_slices):
                if global_idx >= first_slice:
                    # The slice of the pool this slice of the crystal is drawn
                    # from: its unit's, or one calculated with a surface.
                    pool_idx = int(pool_indices[global_idx])
                    if use_phase_scramble:
                        slic = _phase_scrambled_slice(global_idx, pool_idx)
                    elif drawn_tiles is None:
                        slic = _tiled_slice(0, pool_idx)
                    else:
                        layer = self._tiles_of_slice(drawn_tiles, global_idx, joins)
                        slic = _mosaic_slice(layer, pool_idx)

                    exit_planes = tuple(
                        np.where(exit_plane_after[global_idx : global_idx + 1])[0]
                    )
                    # Mutating the cached slice's exit_planes is safe: consumer
                    # reads exit_planes immediately on each yield and holds no
                    # back-reference across iterations.
                    slic._exit_planes = exit_planes

                    if return_depth:
                        yield cum_thickness[global_idx], slic
                    else:
                        yield slic

                global_idx += 1

                if global_idx >= last_slice:
                    return

    def generate_chunked_slices(
        self,
        first_slice: int = 0,
        last_slice: Optional[int] = None,
        chunk_size: int | str = "auto",
    ):
        """
        Generate potential slices in memory-budgeted chunks.

        The chunks hold exactly the slices of ``generate_slices``, each written
        into one preallocated array rather than stacked from a list of slices.
        A unit with one configuration is built once and each slice is tiled
        straight into its chunk. A frozen-phonon unit takes its slices from one
        ``generate_slices`` call (the pool is built and the mosaic drawn once
        for all chunks), and its pool, enlarged to the number of lateral tiles
        when smaller, is held on top of the chunk budget for the whole call. With
        `correct_surfaces` the pool also holds the slices of the surface stack, so
        it has ``1 + min(repetitions[2], 2 * ceil(cutoff / unit height))`` times the
        slices of the unit.

        The dtype of the output follows the unit potential's array dtype,
        which is set by the abtem ``precision`` config key (float32 / float64).
        ``mixing="phase_scramble"`` raises ``NotImplementedError``: the chunks
        are potentials, and the mixed slices are transmission functions.
        """
        self._require_unmixed("generate_chunked_slices()")
        validate_slice_chunk_size(chunk_size)
        return self._generate_chunked_slices(first_slice, last_slice, chunk_size)

    def _generate_chunked_slices(
        self,
        first_slice: int,
        last_slice: Optional[int],
        chunk_size: int | str,
    ):
        from abtem.core.chunks import estimate_potential_chunk_size

        first_slice, last_slice = self._slice_range(first_slice, last_slice)

        if chunk_size == "auto":
            chunk_size = estimate_potential_chunk_size(self.gpts, self.device)
        chunk_size = min(chunk_size, last_slice - first_slice)

        xp = get_array_module(self.device)
        exit_plane_after = self._exit_plane_after
        if self.potential_unit.num_configurations == 1:
            pool = self._built_pool()
            pool_array = pool.array[0]
            pool_thickness = pool.slice_thickness
            pool_indices = self._pool_indices()
            slices = (
                (
                    xp.tile(pool_array[pool_indices[i]], self.repetitions[:2]),
                    pool_thickness[pool_indices[i]],
                )
                for i in range(first_slice, last_slice)
            )
        else:
            slices = (
                (slic.array[0], slic.slice_thickness[0])
                for slic in self.generate_slices(first_slice, last_slice)
            )

        for chunk_start, chunk_end in generate_chunks(
            last_slice - first_slice, chunks=chunk_size, start=first_slice
        ):
            out = None
            slice_thicknesses = []

            for k in range(chunk_end - chunk_start):
                array, thickness = next(slices)
                if out is None:
                    out = xp.empty(
                        (chunk_end - chunk_start,) + array.shape, dtype=array.dtype
                    )
                out[k] = array
                slice_thicknesses.append(thickness)

            exit_planes = tuple(
                np.where(exit_plane_after[chunk_start:chunk_end])[0]
            )
            chunk = PotentialArray(
                out,
                slice_thickness=tuple(slice_thicknesses),
                extent=self.extent,
            )
            chunk._exit_planes = exit_planes
            yield chunk
