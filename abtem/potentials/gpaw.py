"""Module to handle ab initio electrostatic potentials from the DFT code GPAW."""

from __future__ import annotations

import io
import os
import threading
import traceback
import warnings
from collections import defaultdict
from dataclasses import dataclass
from functools import partial
from numbers import Number
from pathlib import Path
from typing import Any, List, Optional, Tuple, Union

import dask
import dask.array as da
import numpy as np
from ase import Atoms, units
from ase.data import atomic_numbers, chemical_symbols
from dask.delayed import Delayed
from scipy.interpolate import interp1d

from abtem.atoms import (
    _box_strain_warning_silenced,
    _grid_to_plane,
    is_cell_orthogonal,
    plane_to_axes,
)
from abtem.core.axes import AxisMetadata
from abtem.core.backend import copy_to_device
from abtem.core.electron_configurations import (
    config_str_to_config_tuples,
    electron_configurations,
)
from abtem.core.ensemble import _wrap_with_array
from abtem.core.fft import fft_crop
from abtem.core.utils import EqualityMixin, values_equal, itemset
from abtem.inelastic.phonons import (
    SOURCE_INDEX,
    BaseFrozenPhonons,
    DummyFrozenPhonons,
    FrozenPhonons,
    _safe_read_atoms,
)
from abtem.parametrizations import LobatoParametrization
from abtem.potentials.charge_density import _interpolate_slice
from abtem.potentials.iam import Potential, PotentialArray, _PotentialBuilder
from abtem.slicing import _integrate_planes

# The import error is kept and chained into the error raised when GPAW is used.
_gpaw_import_error: ImportError | None = None
try:
    from gpaw import GPAW
except ImportError as error:
    GPAW = None
    _gpaw_import_error = error


if GPAW is not None:
    from gpaw.atom.shapefunc import shape_functions
    from gpaw.mpi import SerialCommunicator


# GPAW keeps one FFT plan per grid shape and dtype for the whole process
# (``gpaw.fftw.create_plans`` caches them in a module-level dict), and each plan
# owns the scratch arrays (``tmp_R``, ``tmp_Q``) that every transform writes its
# input to and reads its output from. All calculators on the same grid share
# these arrays, so two threads evaluating GPAW at once overwrite each other's
# transforms: a read gives a wrong potential without an error, and concurrent
# ``_DummyGPAW.setups`` calls can make GPAW itself fail. Dask's threaded
# scheduler runs the tasks of a multi-file ``GPAWPotential`` in parallel, and
# tasks of an earlier build can still be running when the caller's thread
# returns to GPAW. Every abTEM call that makes a GPAW calculator compute on its
# grids (reading a ``.gpw`` file, initializing, evaluating a density or
# potential) therefore holds this lock; attribute reads, and GPAW's radial atom
# solvers, which create no FFT plans, do not. The lock is re-entrant because
# ``_read_gpw`` calls ``_DummyGPAW.from_gpaw``.
_GPAW_LOCK = threading.RLock()


def _settings(value):
    """The settings of a GPAW mode or xc object, else the value itself."""
    return value.todict() if hasattr(value, "todict") else value


@dataclass(eq=False)
class _DummyGPAW(EqualityMixin):
    # GPAW's grid descriptor and its mode and xc parameter objects define no
    # __eq__, so a copy would differ from the original by identity. `gd` is the
    # density's grid, fixed by `nt_sG`'s shape and the atoms' cell, and is not
    # compared; the mode and xc are compared by their `todict()`, the settings
    # that both the old-style and the new-style GPAW objects define, or by
    # themselves when they are plain values, by the rules of `safe_equality`.
    # Settings that are spelled differently (an old-style and a new-style
    # `PW(250)`, `XC("PBE")` and `"PBE"`) differ.
    _eq_exclude = ("gd", "setup_mode", "setup_xc")

    setup_mode: str
    setup_xc: str
    nt_sG: np.ndarray
    gd: Any
    D_asp: np.ndarray
    atoms: Atoms
    Q_aL: dict
    valence_potential: np.ndarray

    def __eq__(self, other):
        return (
            isinstance(other, _DummyGPAW)
            and values_equal(_settings(self.setup_mode), _settings(other.setup_mode))
            and values_equal(_settings(self.setup_xc), _settings(other.setup_xc))
            and super().__eq__(other)
        )

    def __len__(self):
        return 1

    @property
    def setups(self):
        with _GPAW_LOCK:
            gpaw = GPAW(txt=None, mode=self.setup_mode, xc=self.setup_xc)
            gpaw.initialize(self.atoms)
            return gpaw.setups

    @classmethod
    def from_gpaw(cls, gpaw, lazy: bool = True):
        # if lazy:
        #    return dask.delayed(cls.from_gpaw)(gpaw, lazy=False)

        with _GPAW_LOCK:
            return cls._from_gpaw(gpaw)

    @classmethod
    def _from_gpaw(cls, gpaw):
        atoms = gpaw.atoms.copy()
        atoms.calc = None

        # GPAW's new-style calculator (default since GPAW 26) renames the
        # compensation charge coefficients from Q_aL to ccc_aL.
        Q_aL = getattr(gpaw.density, "Q_aL", None)
        if Q_aL is None:
            Q_aL = getattr(gpaw.density, "ccc_aL", None)
        if Q_aL is None:
            # Neither attribute is populated: on old-style GPAW (Density.Q_aL
            # starts as None) this happens for a calculator restarted from a
            # .gpw file without rerunning the SCF loop, since Q_aL is filled
            # in as a side effect of calculate() rather than eagerly on load.
            # Compute it explicitly instead of assuming it is already cached.
            if hasattr(gpaw.density, "calculate_multipole_moments"):
                _, Q_aL = gpaw.density.calculate_multipole_moments()
            elif hasattr(gpaw.density, "calculate_compensation_charge_coefficients"):
                Q_aL = gpaw.density.calculate_compensation_charge_coefficients()
            else:
                raise AttributeError(
                    "could not find or compute GPAW's compensation charge "
                    "coefficients (Q_aL/ccc_aL) on this density object"
                )

        kwargs = {
            "setup_mode": gpaw.parameters.mode,
            "setup_xc": gpaw.parameters.xc,
            "nt_sG": gpaw.density.nt_sG.copy(),
            "gd": gpaw.density.gd.new_descriptor(comm=SerialCommunicator()),
            "D_asp": dict(gpaw.density.D_asp),
            "atoms": atoms,
            "valence_potential": gpaw.get_electrostatic_potential(),
            "Q_aL": dict(Q_aL),
        }

        return cls(**kwargs)

    @classmethod
    def from_file(cls, path: str, lazy: bool = True):
        if lazy:
            # pure, on the resolved path: the key follows the file, so reads of
            # one file compare equal however its path is spelled.
            return dask.delayed(_read_gpw, pure=True)(os.fspath(Path(path).resolve()))

        return _read_gpw(path)

    @classmethod
    def from_generic(cls, calculator, lazy: bool = True):
        if isinstance(calculator, str):
            return cls.from_file(calculator, lazy=lazy)
        elif hasattr(calculator, "density"):
            return cls.from_gpaw(calculator, lazy=lazy)
        elif isinstance(calculator, cls):
            return calculator
        else:
            raise RuntimeError()


def _read_gpw(path: str) -> _DummyGPAW:
    # Module level, so that a task calling it pickles it by reference; a
    # classmethod in a task is pickled by value together with the globals it
    # uses, and the lock cannot be pickled.
    with _GPAW_LOCK:
        return _DummyGPAW.from_gpaw(GPAW(path))


class _LastRead:
    # Reads the ``.gpw`` placeholders of one eager ``_partition_args`` call and
    # keeps only the calculator read last. Consecutive blocks that share a
    # placeholder (one path with ``FrozenPhonons``) reuse it; a block with
    # another placeholder drops it before reading. An eager build therefore
    # holds one read calculator while it generates slices, and two while it
    # reads the next file, since the caller still holds the previous block's
    # potential. The object lives in that call's block array and goes with
    # it, so no calculator outlives the build.
    def __init__(self):
        self._lock = threading.Lock()
        self._placeholder = None
        self._calculator = None

    def read(self, placeholder: Delayed) -> "_DummyGPAW":
        with self._lock:
            if placeholder is not self._placeholder:
                self._placeholder = None
                self._calculator = None
                # Synchronous: one task, and no thread pool started from
                # inside a caller's task. ``_read_gpw`` takes the GPAW lock.
                self._calculator = placeholder.compute(scheduler="synchronous")
                self._placeholder = placeholder
            return self._calculator


class _PendingRead:
    # A ``.gpw`` placeholder in an eager block, read when the block's potential
    # is made (``GPAWPotential._gpaw_potential``), not when the blocks are.
    __slots__ = ("placeholder", "reads")

    def __init__(self, placeholder: Delayed, reads: _LastRead):
        self.placeholder = placeholder
        self.reads = reads


def _defer_placeholders(calculators, reads: _LastRead):
    # ``from_file`` leaves each ``.gpw`` path as a ``Delayed`` read. A lazy
    # graph resolves it as a task argument; eager blocks read it one block at
    # a time through ``reads``.
    if isinstance(calculators, list):
        return [_defer_placeholders(calculator, reads) for calculator in calculators]
    if isinstance(calculators, Delayed):
        return _PendingRead(calculators, reads)
    return calculators


def _read_pending(calculators):
    if isinstance(calculators, list):
        return [_read_pending(calculator) for calculator in calculators]
    if isinstance(calculators, _PendingRead):
        return calculators.reads.read(calculators.placeholder)
    return calculators


def get_core_correction_interpolators(setups, D_asp, Q_aL, rcgauss):
    interpolators = []
    for a, D_sp in D_asp.items():
        setup = setups[a]
        c = setup.xc_correction

        rgd = c.rgd
        params = setup.data.shape_function.copy()
        params["lmax"] = 0
        ghat_g = shape_functions(rgd, **params)[0]
        Z_g = shape_functions(rgd, "gauss", rcgauss, lmax=0)[0] * setup.Z
        D_q = np.dot(D_sp.sum(0), c.B_pqL[:, :, 0])

        dn_g = np.dot(D_q, (c.n_qg - c.nt_qg)) * np.sqrt(4 * np.pi)
        dn_g += 4 * np.pi * (c.nc_g - c.nct_g)
        dn_g -= Z_g
        dn_g -= Q_aL[a][0] * ghat_g * np.sqrt(4 * np.pi)

        dv_g = rgd.poisson(dn_g) / np.sqrt(4 * np.pi)
        dv_g[1:] /= rgd.r_g[1:]
        dv_g[0] = dv_g[1]
        dv_g[-1] = 0.0

        interpolator = interp1d(
            units.Bohr * rgd.r_g,
            -dv_g / np.sqrt(4 * np.pi) * units.Ha,
            fill_value=0,
            bounds_error=False,
        )
        interpolators.append(interpolator)

    return interpolators


def _refine_grid(array: np.ndarray, new_shape: tuple[int, int, int]) -> np.ndarray:
    """
    Upsample a real-space array onto `new_shape` via band-limited (Fourier
    zero-padding) interpolation.

    `GPAW.get_electrostatic_potential()` returns the electrostatic potential on
    GPAW's own real-space grid -- already refined once relative to the coarse
    density grid `gd` (GPAW's standard "fine grid" convention), but still often
    coarse in absolute terms. `integrate_slice`/`_interpolate_slice` then resample
    that array onto the requested multislice `gpts`/`slice_thickness` -- but
    resampling from a coarse source only smooths what is already there; it cannot
    recover missing detail, and (for `integrate_slice`, which weights each source
    plane by the part of its cell inside the slice) a target slice thinner than the
    source's own z spacing gets its fraction of the plane whose cell it lies in,
    with the potential treated as constant within that cell. Refining the source
    grid first (adding no new information, but interpolating on a common,
    sufficiently fine basis) reduces that under-resolution within a cell.

    This is the modern, plane-wave-native equivalent of the `gridrefinement`
    mechanism used by the (now removed) old all-electron-density reconstruction,
    which refined the *density* via GPAW's real-space `Transformer` prolongation
    operator (`gd.refine()` + `Transformer(gd, finegd, 3)`, iterated). That
    real-space, finite-difference-grid interpolation was appropriate for the
    smooth pseudo-density on GPAW's native FD/LCAO grid; `valence_potential` here
    is instead reconstructed from a plane-wave (reciprocal-space) representation,
    for which Fourier zero-padding is the exact, natural analogue -- verified to
    agree with GPAW's own `Transformer` to 1 part in 1e6 when applied to the same
    array.

    Zero-padding assumes the array is periodic along every axis. A GPAW cell that is
    not periodic along z (a slab or molecule in vacuum) has a potential that is not
    equal at the two z faces, and the refinement may ring near them.
    """
    old_shape = array.shape
    if tuple(new_shape) == old_shape:
        return array

    array_hat = np.fft.fftn(array)
    array_hat = fft_crop(array_hat, new_shape)
    return np.fft.ifftn(array_hat).real * (np.prod(new_shape) / np.prod(old_shape))


def _same_elements_and_cell(atoms, other):
    """Whether two atoms have the same elements in the same order and cell."""
    return (
        len(atoms) == len(other)
        and np.array_equal(atoms.numbers, other.numbers)
        and np.allclose(np.array(atoms.cell), np.array(other.cell))
    )


def integrate_slice(array, gpts, a, b, thickness, repetitions=(1, 1, 1)):
    """
    Integrate the planes of `array` along its last axis between the heights `a`
    and `b`, and Fourier interpolate the result to `gpts`.

    Plane k is the sample at the height k * dz, with dz the plane spacing, and
    stands for the heights from k * dz - dz / 2 to k * dz + dz / 2; the grid is
    periodic, so plane 0 also stands for the heights within dz / 2 below the
    thickness. A slice takes each plane times the length of the plane's heights
    that lie between `a` and `b`. Consecutive slices share their limit, so the
    weights of every plane add up to dz. A limit on a plane splits it between the
    slices on either side (the trapezoidal rule), so the integral of a slice is
    centred on the slice. Taking the planes from floor(a / dz) to floor(b / dz)
    whole (a left Riemann sum) put it dz / 2 below the slice.

    `array` is one period of a grid repeated `repetitions` times along its three
    axes, and `thickness` is the length of the repeated grid along the last axis.
    The planes are taken from the one period and the integral is repeated in the
    plane, which gives the same values as integrating the repeated grid, up to
    the order of the float sum.
    """
    nz = array.shape[2] * repetitions[2]
    dz = thickness / nz
    # The limits in plane spacings; the repeated grid ends at plane nz.
    start, stop = a / dz, min(b / dz, nz)

    if stop <= start:
        return np.zeros(gpts, dtype=array.dtype)

    summed = _integrate_planes(array, start, stop)

    slice_array = np.tile(summed * dz, repetitions[:2])
    old_shape = slice_array.shape
    slice_array = np.fft.fftn(slice_array)
    slice_array = fft_crop(slice_array, gpts)
    slice_array = np.fft.ifftn(slice_array).real * np.prod(gpts) / np.prod(old_shape)
    return slice_array


class _DummyParametrization:
    def __init__(self, potential):
        self._potential = potential
        super().__init__()

    def potential(self, symbol):
        return self._potential

    @property
    def sigmas(self):
        return {}


def _drops_directions(frozen_phonons: BaseFrozenPhonons) -> bool:
    """Whether the frozen phonons displace the atoms along fewer than three axes."""
    return (
        isinstance(frozen_phonons, FrozenPhonons)
        and len(set(frozen_phonons.directions.lower())) < 3
    )


def _slice_axes_frame(atoms: Atoms, plane, gpts) -> np.ndarray:
    """The linear map from the Cartesian axes of `atoms` to those of the potentials
    `_generate_slices` builds from them, acting on row vectors."""
    # The default box was reported when the GPAWPotential was constructed.
    with _box_strain_warning_silenced():
        potential = Potential(
            atoms=atoms[:1], gpts=gpts, projection="finite", plane=plane
        )
    if potential.plane != "xy" and not is_cell_orthogonal(atoms.cell):
        raise NotImplementedError
    return potential._transform_atoms()[2]


def _generate_slices(
    interpolators,
    valence_potential,
    atoms,
    gpts,
    slice_thickness,
    plane="xy",
    first_slice=0,
    last_slice=None,
    device=None,
    repetitions=(1, 1, 1),
    box=None,
    origin=(0.0, 0.0, 0.0),
):
    # `atoms` is the calculator's atoms or whole copies of them one after another
    # (`atoms * repetitions`), so atom i of every copy, atoms[i::n], takes the core
    # correction of atom i of the calculator. `valence_potential` is that of one
    # calculator cell.
    n = len(interpolators)
    potentials = []
    for i, interpolator in enumerate(interpolators):
        parametrization = _DummyParametrization(interpolator)
        # The default box was reported when the GPAWPotential was constructed.
        with _box_strain_warning_silenced():
            potential = Potential(
                gpts=gpts,
                atoms=atoms[i::n],
                parametrization=parametrization,
                slice_thickness=slice_thickness,
                projection="finite",
                plane=plane,
                box=box,
                origin=origin,
                device=device,
            )
        potentials.append(potential)

    if last_slice is None:
        last_slice = len(potential)

    potential_generators = [
        potential.generate_slices(first_slice, last_slice) for potential in potentials
    ]

    transform_valence_potential = None
    if potential.plane != "xy":
        if not is_cell_orthogonal(atoms.cell):
            raise NotImplementedError(
                "GPAW valence-potential projection along a non-xy plane is not "
                "supported on non-orthogonal cells; use plane='xy' (matching the "
                "general non-orthogonal Potential support, which is also xy-only)."
            )

        # The valence potential is rotated with the atoms, including the reversal
        # of the axis that `_plane_rotation` reverses for the planes that need it.
        axes = plane_to_axes(potential.plane)
        valence_potential = _grid_to_plane(valence_potential, potential.plane)
        repetitions = tuple(repetitions[axis] for axis in axes)
        transform_valence_potential = False
    # else:
    #    atoms = ewald_potential.frozen_phonons.atoms

    transformed_atoms = potential.get_transformed_atoms()

    if np.allclose(transformed_atoms.cell, atoms.cell):
        transform_valence_potential = False
    elif transform_valence_potential is None:
        transform_valence_potential = True

    if transform_valence_potential and repetitions != (1, 1, 1):
        # `_interpolate_slice` maps the grid points of the slice into the cell of
        # `atoms`, so it takes the valence potential of the repeated cell.
        valence_potential = np.tile(valence_potential, repetitions)

    for i, slice_idx in enumerate(range(first_slice, last_slice)):
        slic = next(potential_generators[0])

        a, b = potential.get_sliced_atoms().slice_limits[slice_idx]

        for potential_generator in potential_generators[1:]:
            slic.array[:] += next(potential_generator).array

        # The valence potential is on the host; its slice is moved to the device
        # of the slice array.
        if transform_valence_potential:
            # The slice spans the box of the potential, not the cell of `atoms`.
            valence_slice = _interpolate_slice(
                valence_potential,
                atoms.cell,
                potential.gpts,
                potential.sampling,
                a,
                b,
                slice_cell=transformed_atoms.cell,
                origin=origin,
            )
        else:
            valence_slice = integrate_slice(
                valence_potential,
                potential.gpts,
                a,
                b,
                potential.thickness,
                repetitions,
            )
        slic.array[:] -= copy_to_device(valence_slice, slic.array)

        yield slic


class GPAWPotential(_PotentialBuilder):
    """
    Calculate the electrostatic potential from a (set of) converged GPAW DFT
    calculation(s). Frozen phonons can be included either by specifying multiple GPAW
    calculators corresponding to the different phonon configurations, or approximately
    for a single calculator by using the `frozen_phonons` keyword.

    Parameters
    ----------
    calculators : (list of) gpaw.calculator.GPAW or (list of) str
        GPAW calculator or path to GPAW calculator or list of calculators or paths.
        Atoms are read from the calculator.
    gpts : one or two int, optional
        Number of grid points in `x` and `y` describing each slice of the potential.
        Provide either "sampling" (spacing between consecutive grid points) or "gpts"
        (total number of grid points).
    sampling : one or two float, optional
        Sampling of the potential in `x` and `y` [1 / Å].
        Provide either "sampling" or "gpts".
    slice_thickness : float or sequence of float, optional
        Thickness of the potential slices in the propagation direction in [Å]
        (default is 1.0 Å).
        If given as a float the number of slices is calculated by dividing the slice
        thickness into the `z`-height of supercell. The slice thickness may be given as
        a sequence of values for each slice, in which case an error will be thrown if
        the sum of slice thicknesses is not equal to the height of the atoms.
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
        it must be a concatenation of two of 'x', 'y' and 'z';
        the default value 'xy' indicates that potential slices are cuts along the
        `xy`-plane of the atoms. The atoms are rotated to the plane, never mirrored,
        so for 'xz', 'yx' and 'zy' the second axis is reversed (see
        `abtem.atoms.rotate_atoms_to_plane`). The plane may also
        be specified with two arbitrary 3D vectors, which are mapped to the `x` and
        `y` directions of the potential. The length of the vectors has no influence.
        If the vectors are not perpendicular, the second vector is rotated in the
        plane to become perpendicular to the first. Providing a value of
        ((1., 0., 0.), (0., 1., 0.)) is equivalent to providing 'xy'.
    origin : three float, optional
        The origin relative to the provided Atoms mapped to the origin of the Potential.
        Only the default (0., 0., 0.) is supported; any other origin raises a
        `NotImplementedError`, because the potential is interpolated from the
        calculator's grid of the atoms' own cell.
    box : three float, optional
        The extent of the potential in `x`, `y` and `z`. Only the default is
        supported, the atoms' cell repeated by `repetitions` (rotated to `plane`, and
        for a non-orthogonal cell its best orthogonal cell); any other box raises a
        `NotImplementedError`.
    periodic : bool
        If a transformation of the atomic structure is required, `periodic` determines
        how the atomic structure is transformed. If True (default), the periodicity of
        the Atoms is preserved, which may require applying a small affine
        transformation to the atoms. If False, the transformed potential is effectively
        cut out of a larger repeated potential, which may not preserve periodicity.
    frozen_phonons : abtem.AbstractFrozenPhonons, optional
        Approximates frozen phonons for a single GPAW calculator by displacing only the
        nuclear core potentials. Supercedes the atoms from the calculator. The atoms are
        displaced along their own axes before the slices transform them to `plane`
        (with the default box and origin; `box` and `origin` do not move the atoms),
        so every displacement gets the linear map of that transform: anisotropic ones
        as in :class:`~abtem.potentials.iam.Potential`, and isotropic
        ones too, which therefore get the small strain of a non-orthogonal cell's
        orthogonalization, while :class:`~abtem.potentials.iam.Potential` applies
        isotropic displacements without it. `directions` refers to the axes of the
        potential, as in :class:`~abtem.potentials.iam.Potential`. A trajectory
        (:class:`~abtem.inelastic.phonons.AtomsEnsemble`) is not accepted: pass one
        calculator per frame instead.
    repetitions : tuple of int
        Repeats the atoms by integer amounts in the `x`, `y` and `z` directions before
        applying frozen phonon displacements to calculate the potential contribution of
        the nuclear cores. Necessary when using frozen phonons.
    gridrefinement : int
        Interpolation of GPAW's valence potential onto a finer grid before the
        per-atom PAW corrections are added and projected, for numerical precision.
        It is relative to GPAW's *coarse* density grid, and never refines below the
        "fine" grid GPAW has already computed -- so 1 and 2 both reproduce that
        native fine grid and do nothing. Any positive integer is accepted: the
        refinement is performed by abTEM, not handed to GPAW, so GPAW's own
        restriction on `get_all_electron_density` does not apply here. The default
        of 4 is converged -- for hBN the low-order structure factors are identical
        from 3 through 8, while 1 and 2 are ~4.5% high. Distinct from `gpts`, which
        sets the output grid.
    device : str, optional
        The device used for calculating the potential, 'cpu' or 'gpu'. The default is
        determined by the user configuration file.
    non_orthogonal : bool, optional
        Build on the skewed in-plane (a, b) grid of a non-orthogonal cell (True)
        or on an orthogonal box (False). The default, None, uses the skewed grid
        when the cell is non-orthogonal with a and b in the xy-plane, `plane` is
        "xy" and no `box` is given, as `Potential` does.
    """

    _supports_box_and_origin = False

    def __init__(
        self,
        calculators: Union["GPAW", List["GPAW"], List[str], str],
        gpts: Union[int, Tuple[int, int]] = None,
        sampling: Union[float, Tuple[float, float]] = None,
        slice_thickness: float = 1.0,
        exit_planes: int = None,
        plane: str = "xy",
        origin: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        box: Tuple[float, float, float] = None,
        periodic: bool = True,
        frozen_phonons: BaseFrozenPhonons = None,
        repetitions: Tuple[int, int, int] = (1, 1, 1),
        gridrefinement: int = 4,
        device: str = None,
        non_orthogonal: Optional[bool] = None,
    ):
        if GPAW is None:
            raise RuntimeError(
                "This functionality of abTEM requires GPAW, see https://wiki.fysik.dtu.dk/gpaw/."
            ) from _gpaw_import_error

        if isinstance(calculators, (tuple, list)):
            atoms = _safe_read_atoms(calculators[0])

            num_configs = len(calculators)

            if frozen_phonons is not None:
                raise ValueError()

            calculators = [
                _DummyGPAW.from_generic(calculator) for calculator in calculators
            ]

            frozen_phonons = DummyFrozenPhonons(atoms, num_configs=num_configs)

        else:
            atoms = _safe_read_atoms(calculators)

            calculators = _DummyGPAW.from_generic(calculators)

            if frozen_phonons is None:
                frozen_phonons = DummyFrozenPhonons(atoms, num_configs=None)
            elif frozen_phonons.ensemble_shape and not isinstance(
                frozen_phonons, FrozenPhonons
            ):
                raise ValueError(
                    "One calculator takes `FrozenPhonons`; for a trajectory, pass "
                    "one calculator per frame."
                )
            elif not _same_elements_and_cell(frozen_phonons.atoms, atoms):
                raise ValueError(
                    "The frozen phonons must have the calculator's atoms: the same "
                    "elements in the same order and the same cell, with positions "
                    "that may differ. Repeat the cell with `repetitions`."
                )

        self._calculators = calculators
        self._frozen_phonons = frozen_phonons
        self._gridrefinement = gridrefinement
        self._repetitions = tuple(repetitions)

        # ``Cell * repetitions`` broadcasts over columns, which only scales lattice
        # vectors correctly for an orthogonal cell. For a skewed cell with
        # anisotropic repetitions, each row (lattice vector) must be scaled by its
        # own repetition factor instead.
        cell = np.array(frozen_phonons.atoms.cell, dtype=float)
        cell = cell * np.array(repetitions, dtype=float)[:, None]
        frozen_phonons.atoms.calc = None

        super().__init__(
            array_object=PotentialArray,
            gpts=gpts,
            sampling=sampling,
            cell=cell,
            slice_thickness=slice_thickness,
            exit_planes=exit_planes,
            device=device,
            plane=plane,
            origin=origin,
            box=box,
            periodic=periodic,
            non_orthogonal=non_orthogonal,
        )

    @property
    def frozen_phonons(self):
        return self._frozen_phonons

    @property
    def num_configurations(self) -> int:
        """Number of potential configurations; 1 when there is no ensemble axis."""
        return len(self.frozen_phonons)

    @property
    def repetitions(self):
        return self._repetitions

    @property
    def gridrefinement(self):
        return self._gridrefinement

    @property
    def calculators(self):
        return self._calculators

    def generate_slices(self, first_slice: int = 0, last_slice: int = None):
        """
        Generate the slices for the potential.

        Parameters
        ----------
        first_slice : int, optional
            Index of the first slice of the generated potential.
        last_slice : int, optional
            Index of the last slice of the generated potential.
        Returns
        -------
        slices : generator of numpy.ndarray
            Generator for the array of slices.
        """
        first_slice, last_slice = self._slice_range(first_slice, last_slice)

        calculator = (
            self.calculators[0]
            if isinstance(self.calculators, list)
            else self.calculators
        )

        if isinstance(calculator, Delayed):
            calculator = calculator.compute()

        # assert len(self.calculators) == 1

        calculator = _DummyGPAW.from_generic(calculator)

        atoms = self.frozen_phonons.atoms.copy()
        # Per-atom displacement standard deviations follow their atoms into
        # the repeated cell.
        atoms.set_array(SOURCE_INDEX, np.arange(len(atoms)))
        valence_potential = calculator.valence_potential

        if self.repetitions != (1, 1, 1):
            # cell_cv = calculator.gd.cell_cv * self.repetitions
            # N_c = tuple(
            #    n_c * rep for n_c, rep in zip(calculator.gd.N_c, self.repetitions)
            # )
            # gd = calculator.gd.new_descriptor(N_c=N_c, cell_cv=cell_cv)
            atoms = atoms * self.repetitions
            # nt_sG = np.tile(calculator.nt_sG, self.repetitions)
        # else:
        # gd = calculator.gd
        # nt_sG = calculator.nt_sG

        # The atoms are displaced along their own axes, before _generate_slices
        # transforms them, while `directions` refers to the axes of the
        # transformed atoms. Only frozen phonons that drop directions need that
        # frame.
        directions_frame = None
        if _drops_directions(self.frozen_phonons):
            directions_frame = _slice_axes_frame(atoms, self.plane, self.gpts)
        random_atoms = self.frozen_phonons._randomize_transformed(
            atoms, directions_frame=directions_frame
        )

        interpolators = get_core_correction_interpolators(
            calculator.setups, calculator.D_asp, calculator.Q_aL, 0.001
        )

        # calc = GPAW(txt=None, mode=calculator.setup_mode, xc=calculator.setup_xc)
        # calc.initialize(random_atoms)

        # ewald_potential = self._get_ewald_potential()

        # array = self._get_all_electron_density()
        # array = calculator.valence_potential

        # `gridrefinement` is documented (and was, in the old all-electron-density
        # reconstruction this replaced) as relative to the coarse density grid
        # `gd` -- not to valence_potential's own shape, which is already on GPAW's
        # once-refined "fine grid" (twice the density grid's resolution, per
        # GPAW's standard convention). Never refine *below* that native
        # resolution -- gridrefinement=1 should mean "GPAW's own fine grid, as
        # given", not "throw away detail GPAW already computed".
        target_shape = tuple(
            max(n * self.gridrefinement, m)
            for n, m in zip(calculator.gd.N_c, calculator.valence_potential.shape)
        )
        valence_potential = _refine_grid(calculator.valence_potential, target_shape)

        for slic in _generate_slices(
            interpolators,
            plane=self.plane,
            valence_potential=valence_potential,
            atoms=random_atoms,
            gpts=self.gpts,
            slice_thickness=self.slice_thickness,
            first_slice=first_slice,
            last_slice=last_slice,
            device=self.device,
            repetitions=self.repetitions,
            # The core corrections are laid out in this potential's box. Left to
            # detect it, a hexagonal cell would give them a skewed grid even when
            # this potential was asked for an orthogonal one (non_orthogonal=False),
            # as gpaw_magnetic_fields does; as in ChargeDensityPotential, the box
            # is forwarded only when this potential is not skewed itself.
            box=None if self._non_orthogonal else self.box,
            origin=self.origin,
        ):
            yield slic
        # for slic in _generate_slices(
        #     array, ewald_potential, first_slice=first_slice, last_slice=last_slice
        # ):
        #     yield slic

    @property
    def ensemble_axes_metadata(self) -> List[AxisMetadata]:
        return self._frozen_phonons.ensemble_axes_metadata

    @property
    def num_frozen_phonons(self):
        return self.num_configurations

    @property
    def ensemble_shape(self):
        return self._frozen_phonons.ensemble_shape

    # The box was reported when the user left it to abTEM.
    @staticmethod
    @_box_strain_warning_silenced()
    def _gpaw_potential(*args, frozen_phonons_partial, **kwargs):
        args = args[0]
        if hasattr(args, "item"):
            args = args.item()

        if args["frozen_phonons"] is not None:
            frozen_phonons = frozen_phonons_partial(args["frozen_phonons"])
            frozen_phonons = frozen_phonons.item()
        else:
            frozen_phonons = None

        calculators = _read_pending(args["calculators"])

        new_potential = GPAWPotential(
            calculators, frozen_phonons=frozen_phonons, **kwargs
        )

        return _wrap_with_array(new_potential)

    def _from_partitioned_args(self):
        kwargs = self._copy_kwargs(exclude=("calculators", "frozen_phonons"))
        # self.box has already been resolved from None to a concrete tuple (see
        # _FieldBuilder.__init__): non-orthogonal auto-detection only triggers when
        # box is None, so feeding the resolved box back into a fresh GPAWPotential
        # (as happens on every lazy/dask block reconstruction) would silently skip
        # skew detection and orthogonalise the cell. Reset it to None here so the
        # reconstructed instance re-detects the skew from the atoms.
        if self._non_orthogonal:
            kwargs["box"] = None

        frozen_phonons_partial = self.frozen_phonons._from_partitioned_args()

        return partial(
            self._gpaw_potential,
            frozen_phonons_partial=frozen_phonons_partial,
            **kwargs,
        )

    def _partition_args(self, chunks: int = 1, lazy: bool = True):
        chunks = self._validate_ensemble_chunks(chunks)

        def frozen_phonons(calculators, frozen_phonons):
            arr = np.zeros((1,), dtype=object)
            itemset(
                arr, 0, {"calculators": calculators, "frozen_phonons": frozen_phonons}
            )
            return arr

        calculators = self.calculators

        if not lazy:
            calculators = _defer_placeholders(calculators, _LastRead())

        if isinstance(self.frozen_phonons, FrozenPhonons):
            array = np.zeros(len(self.frozen_phonons), dtype=object)
            partitioned = self.frozen_phonons._partition_args(chunks, lazy=lazy)[0]

            # Iterating a dask array yields per-element dask array slices;
            # passing those into dask.delayed() and wrapping the result with
            # another from_delayed()/concatenate() confuses dask's shape
            # inference (IndexError deep in dask.array.core during compute).
            # Delayed objects from to_delayed() compose correctly instead.
            fp_chunks = partitioned.to_delayed().ravel() if lazy else partitioned

            # One graph node shared by every chunk's task. Passed as a literal
            # argument instead, the calculator (with its density and potential
            # grids) would be pickled into each task sent to a worker.
            shared_calculators = dask.delayed(calculators) if lazy else calculators

            for i, fp in enumerate(fp_chunks):
                if lazy:
                    block = dask.delayed(frozen_phonons)(shared_calculators, fp)

                    itemset(array, i, da.from_delayed(block, shape=(1,), dtype=object))
                else:
                    itemset(array, i, frozen_phonons(calculators, fp))

            if lazy:
                array = da.concatenate(list(array))

        else:
            if len(self.ensemble_shape) == 0 and lazy:
                block = dask.delayed(frozen_phonons)(calculators, None)
                array = da.from_delayed(block, shape=(), dtype=object)
            elif len(self.ensemble_shape) == 0 and not lazy:
                array = frozen_phonons(calculators, None)
                array = _wrap_with_array(array, ndims=0)
            else:
                array = np.zeros(self.ensemble_shape[0], dtype=object)
                for i, calculator in enumerate(calculators):
                    calculator = [calculator]

                    if lazy:
                        calculator = dask.delayed(calculator)
                        block = da.from_delayed(
                            dask.delayed(frozen_phonons)(calculator, None),
                            shape=(1,),
                            dtype=object,
                        )
                    else:
                        block = frozen_phonons(calculator, None)

                    itemset(array, i, block)

                if lazy:
                    array = da.concatenate(list(array))

        return (array,)


class GPAWParametrization:
    """
    Calculate an Independent Atomic Model (IAM) potential based on a GPAW DFT
    calculation.

    Parameters
    ----------
    nodes : int, optional
        Number of nodes used by the Hankel transform (`hankel.SymmetricFourierTransform`)
        that converts the all-electron radial charge density into an X-ray
        scattering factor. `None` (default) lets `hankel` choose automatically.
    integration_step : float, optional
        Step size used by the Hankel transform. The default is 1e-4. Coarser
        steps are inaccurate at small k, where the transform must resolve the
        whole radial extent of the density: against direct quadrature of the
        same density on GPAW's radial grid, a step of 0.001 puts f_x for Au
        2.9 electrons low at k = 0.06 1/A and 0.63 high at k = 0.12 1/A (Si:
        0.009 low at 0.06). The electron scattering factor divides Z - f_x by
        k^2, so that became a 45 % (Au) and 26 % (Re) error in the fitted
        f_e at k = 0.12 1/A -- the "several-percent mismatch" of heavy
        elements previously attributed to relativistic effects. At 1e-4 the
        error is < 5e-4 electrons for k >= 0.06 1/A, for ~0.1 s per call.
    """

    def __init__(self, nodes=None, integration_step=1e-4):
        self._nodes = nodes
        self._integration_step = integration_step
        self._potential_functions = {}

    def _get_added_electrons(self, symbol, charge):
        if not charge:
            return []

        charge = int(np.sign(charge) * np.ceil(np.abs(charge)))

        number = atomic_numbers[symbol]
        config = config_str_to_config_tuples(
            electron_configurations[chemical_symbols[number]]
        )
        ionic_config = config_str_to_config_tuples(
            electron_configurations[chemical_symbols[number - charge]]
        )

        config = defaultdict(lambda: 0, {shell[:2]: shell[2] for shell in config})

        ionic_config = defaultdict(
            lambda: 0, {shell[:2]: shell[2] for shell in ionic_config}
        )

        electrons = []
        for key in set(config.keys()).union(set(ionic_config.keys())):
            difference = config[key] - ionic_config[key]

            for i in range(np.abs(difference)):
                electrons.append(key + (-np.sign(difference),))

        return electrons

    def _get_all_electron_atom(self, symbol, charge=0.0):
        if isinstance(symbol, Number):
            symbol = chemical_symbols[symbol]

        added_electrons = self._get_added_electrons(symbol, charge)

        try:
            return self._run_all_electron_atom(symbol, added_electrons, spinpol=True)
        except AssertionError as error:
            # GPAW's radial solver fails to find a bound state for some open-shell
            # atoms (e.g. Pm, Sm, Eu, Pu) in the spin-polarized calculation,
            # independent of the SCF mixing. The spin-polarized and unpolarized
            # total densities differ by only ~0.1 electrons, which is negligible
            # for the independent-atom potential.
            failed = traceback.extract_tb(error.__traceback__)[-1]
            where = f"{failed.filename}:{failed.lineno}"
            detail = ": ".join(
                filter(None, (f"`{failed.line}`" if failed.line else "", str(error)))
            )
            warnings.warn(
                f"The spin-polarized all-electron calculation for {symbol} failed "
                f"with an AssertionError ({detail + ' at ' if detail else ''}{where}); "
                "falling back to a non-spin-polarized calculation."
            )
            return self._run_all_electron_atom(symbol, added_electrons, spinpol=False)

    @staticmethod
    def _run_all_electron_atom(symbol, added_electrons, spinpol):
        from gpaw.atom.aeatom import AllElectronAtom

        ae = AllElectronAtom(symbol, spinpol=spinpol, xc="PBE", log=io.StringIO())

        for n, l, df in added_electrons:
            ae.add(n, l, df)

        if added_electrons:
            # The occupations perturbed by add() need a more conservative
            # mixing schedule to reach self-consistency than the default,
            # which is tuned for the unperturbed (neutral) configuration.
            ae.run(mix=0.005, maxiter=5000, dnmax=1e-5)
        else:
            ae.run()

        ae.scalar_relativistic = True
        ae.refine()

        return ae

    def charge(self, symbol: str, charge: float = 0.0):
        """
        Calculate the radial charge density for an atom.

        Parameters
        ----------
        symbol : str
            Chemical symbol of the atomic element.
        charge : float, optional
            Charge the atom by the given fractional number of electrons.

        Returns
        -------
        charge : callable
            Function of the radial charge density with parameter 'r' corresponding to
            the radial distance from the core.
        """
        ae = self._get_all_electron_atom(symbol, charge)
        r = ae.rgd.r_g * units.Bohr
        n = ae.n_sg.sum(0) / units.Bohr**3
        return interp1d(r, n, fill_value="extrapolate", bounds_error=False)

    def _hankel_transform(self, n, k):
        """f_x(k) = 3D Fourier transform of the radial density n, for k > 0."""
        try:
            from hankel import SymmetricFourierTransform
        except ImportError as e:
            raise ImportError(
                "Calculating a GPAW-derived scattering factor requires hankel. "
                "Install it with `pip install abtem[gpaw]` or `pip install hankel`."
            ) from e

        ht = SymmetricFourierTransform(ndim=3, h=self._integration_step, N=self._nodes)
        return ht.transform(n, k * 2 * np.pi)[0]

    def x_ray_scattering_factor(self, symbol: str, charge: float = 0.0):
        if isinstance(symbol, (int, np.int32, np.int64)):
            symbol = chemical_symbols[symbol]

        k = np.linspace(0.001, 12, 2000)

        n = self.charge(symbol, charge)

        # we do not calculate the Fourier Transform at k=0 for numerical reason
        fx = self._hankel_transform(n, k[1:])

        # instead it is replaced by the exact value fx(0)=Z
        fx = np.concatenate([[atomic_numbers[symbol]], fx])

        fx = interp1d(
            k, fx, fill_value=(atomic_numbers[symbol], 0.0), bounds_error=False
        )
        return fx

    def _to_lobato(self, symbol, charge):
        if isinstance(symbol, (int, np.int32, np.int64)):
            symbol = chemical_symbols[symbol]

        key = (symbol, charge)
        if key in self._potential_functions:
            return self._potential_functions[key]

        n = self.charge(symbol, charge)

        r = np.linspace(0, 20, 10000)

        Z = np.trapezoid(4 * np.pi * r**2 * n(r), dx=np.diff(r))
        fe0 = np.trapezoid(4 * np.pi * r**4 * n(r), dx=np.diff(r)) / units.Bohr / 3

        k = np.linspace(0.0, 12, 100)
        # The transform directly at the fit points, from the same density: the
        # 2000-point table of x_ray_scattering_factor costs 20x the time and
        # memory, and a second all-electron calculation.
        fx = self._hankel_transform(n, k[k > 0])
        fe = np.zeros(len(k))
        fe[k != 0] = (Z - fx) / k[k > 0] ** 2 / (2 * np.pi**2 * units.Bohr)
        fe[k == 0] = fe0

        # The Lobato functional form has near-degenerate parameter
        # directions -- large, nearly-cancelling terms that barely affect
        # the fitted curve in k-space but can shift the real-space
        # reconstruction substantially near r = 0. An unregularized refit of
        # DFT-derived (as opposed to exact tabulated) data can wander along
        # those directions; a small regularization keeping the fit close to
        # the tabulated Lobato parameters (used as the initial guess)
        # measurably improves agreement without materially degrading the
        # fit to `fe` itself.
        parametrization_aeatom = LobatoParametrization({})
        parametrization_aeatom.fit(atomic_numbers[symbol], k, fe, regularization=0.05)

        self._potential_functions[key] = parametrization_aeatom
        return parametrization_aeatom

    def potential(self, symbol: str, charge: float = 0.0):
        # The DFT calculation for `charge` already produced the ionized
        # density the fit below is based on, so the returned
        # LobatoParametrization's own (separate, cation-unsupported) charge
        # correction must not be triggered by passing charge through again.
        return self._to_lobato(symbol, charge).potential(symbol)

    def scattering_factor(self, symbol, charge: float = 0.0):
        return self._to_lobato(symbol, charge).scattering_factor(symbol)
