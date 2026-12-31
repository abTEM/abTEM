"""Module for describing the nuclear and electronic charge density used as the
electrostatic potential in multislice simulations."""

from __future__ import annotations

import warnings
from contextlib import contextmanager
from functools import lru_cache, partial
from typing import Optional, Tuple, Union

import dask
import dask.array as da
import numpy as np
from ase import Atoms
from ase.cell import Cell
from ase.data import atomic_numbers
from scipy.interpolate import interp1d
from scipy.ndimage import map_coordinates

from abtem.atoms import (
    _box_strain_warning_silenced,
    _grid_to_plane,
    _stacklevel_outside_package,
)
from abtem.core.backend import copy_to_device
from abtem.core.constants import eps0
from abtem.core.ensemble import _wrap_with_array
from abtem.core.fft import fft_crop
from abtem.core.utils import get_dtype, itemset, safe_ceiling_int
from abtem.inelastic.phonons import SOURCE_INDEX, AtomsEnsemble, DummyFrozenPhonons
from abtem.parametrizations import EwaldParametrization
from abtem.potentials.core_densities import (
    conventional_core_electrons,
    slater_core_form_factor,
)
from abtem.potentials.iam import Potential, PotentialArray, _PotentialBuilder


def _spatial_frequencies_orthorhombic(shape, cell: Cell):
    if not cell.orthorhombic:
        raise RuntimeError()

    kx, ky, kz = (np.fft.fftfreq(n, d=1 / n) for n in shape)
    lengths = cell.reciprocal().lengths()
    kx = kx[:, None, None] * lengths[0]
    ky = ky[None, :, None] * lengths[1]
    kz = kz[None, None, :] * lengths[2]
    return kx, ky, kz


def _spatial_frequencies_meshgrid(shape, cell):
    kx, ky, kz = (np.fft.fftfreq(n, d=1 / n) for n in shape)
    kx, ky, kz = np.meshgrid(kx, ky, kz, indexing="ij")
    kp = np.array([kx.ravel(), ky.ravel(), kz.ravel()]).T
    kx, ky, kz = np.dot(kp, cell.reciprocal().array).T
    return kx.reshape(shape), ky.reshape(shape), kz.reshape(shape)


def _spatial_frequencies(shape, cell):
    if cell.orthorhombic:
        return _spatial_frequencies_orthorhombic(shape, cell)
    else:
        return _spatial_frequencies_meshgrid(shape, cell)


def _spatial_frequencies_squared(shape, cell: Cell):
    kx, ky, kz = _spatial_frequencies(shape, cell)
    return kx**2 + ky**2 + kz**2


def curl_fourier(vector_field: np.ndarray, cell: Cell) -> np.ndarray:
    """
    Calculate the curl of a vector field in 3D using Fourier-space differentiation.

    Parameters
    ----------
    vector_field : numpy.ndarray
        Array representing a vector field of dimension 3.
    cell : ase.cell.Cell
        ASE `Cell` object defining the region of space where the vector field is
        defined.

    Returns
    -------
    curl : numpy.ndarray
        Array representing the curl of the vector field.
    """

    F_hat = np.fft.fftn(vector_field, axes=(-3, -2, -1))

    shape = vector_field.shape[1:]
    kx, ky, kz = _spatial_frequencies(shape, cell)

    curl_x_hat = 2 * np.pi * 1.0j * (ky * F_hat[2] - kz * F_hat[1])
    curl_y_hat = 2 * np.pi * 1.0j * (kz * F_hat[0] - kx * F_hat[2])
    curl_z_hat = 2 * np.pi * 1.0j * (kx * F_hat[1] - ky * F_hat[0])

    curl_hat = np.stack((curl_x_hat, curl_y_hat, curl_z_hat))
    curl = np.fft.ifftn(curl_hat, axes=(-3, -2, -1)).real
    return curl


def integrate_gradient_fourier(
    array: np.ndarray, cell: Cell, in_space: str = "real", out_space: str = "real"
) -> np.ndarray:
    """
    Integrate an array representation of a gradient in 3D using Fourier-space
    integration.

    Parameters
    ----------
    array : numpy.ndarray
        Array representing a gradient of dimension 3.
    cell : ase.cell.Cell
        ASE `Cell` object defining the region of space where the gradient is integrated.
    in_space : str
        Space in which the gradient is defined (either "real" or "fourier").
    out_space : str
        Space in which the integrated gradient is defined ("real" or "fourier").

    Returns
    -------
    integrated : numpy.ndarray
        Integrated gradient.
    """

    if in_space == "real":
        array = np.fft.fftn(array, axes=(-3, -2, -1))

    k2 = _spatial_frequencies_squared(array.shape[-3:], cell)

    k2 = -(2**2) * np.pi**2 * k2
    k2[0, 0, 0] = 1.0
    array /= k2

    if out_space == "real":
        array = np.fft.ifftn(array, axes=(-3, -2, -1)).real

    return array


def _superpose_deltas(positions, array, scale=1):
    corners = np.floor(positions).astype(int)
    shape = array.shape

    xi = np.array([corners[:, 0] % shape[0], (corners[:, 0] + 1) % shape[0]]).T[
        :, :, None, None
    ]
    xi = np.tile(xi, (1, 1, 2, 2)).reshape((len(positions), -1))
    yi = np.array([corners[:, 1] % shape[1], (corners[:, 1] + 1) % shape[1]]).T[
        :, None, :, None
    ]
    yi = np.tile(yi, (1, 2, 1, 2)).reshape((len(positions), -1))
    zi = np.array([corners[:, 2] % shape[2], (corners[:, 2] + 1) % shape[2]]).T[
        :, None, None, :
    ]
    zi = np.tile(zi, (1, 2, 2, 1)).reshape((len(positions), -1))

    x, y, z = (positions - corners).T
    x = np.array([1 - x, x]).T[:, :, None, None]
    y = np.array([1 - y, y]).T[:, None, :, None]
    z = np.array([1 - z, z]).T[:, None, None, :]

    values = (x * y * z).reshape((len(positions), -1)) * scale
    array[xi, yi, zi] += values
    return array


def _add_point_charges_real_space(array, atoms):
    # |det(cell)| is the true parallelepiped volume; reduces to prod(diag(cell)) for an
    # orthogonal cell but is correct for non-orthogonal (skewed) cells too.
    pixel_volume = abs(np.linalg.det(np.array(atoms.cell))) / np.prod(array.shape)

    inverse_cell = np.linalg.inv(np.array(atoms.cell))
    positions = np.dot(atoms.positions, inverse_cell)
    positions *= array.shape

    for number in np.unique(atoms.numbers):
        array = _superpose_deltas(
            positions[atoms.numbers == number],
            array,
            scale=number / pixel_volume,
        )

    return array


def _fourier_space_delta(kx, ky, kz, x, y, z):
    return np.exp(-2 * np.pi * 1j * (kx * x + ky * y + kz * z))


def _fourier_space_gaussian(k2, width):
    a = np.sqrt(1 / (2 * width**2)) / (2 * np.pi)
    return np.exp(-1 / (4 * a**2) * k2)


def add_point_charges_fourier(
    array: np.ndarray, atoms: Atoms, broadening: float = 0.05, atoms_per_chunk: int = 256
) -> np.ndarray:
    """
    Add the nuclear point charges in Reciprocal space.

    Each atom's full atomic number is added as a Gaussian-broadened point charge.
    This assumes `array` represents a valence-only electron density (the charge
    "missing" for neutrality is exactly the atomic number); if `array` already
    represents an all-electron density, this double-counts the core electrons.

    The per-atom phase factor ``exp(-2pi i k.r)`` is evaluated exactly (as an
    analytic delta function in Fourier space, not a real-space interpolation of a
    singularity), but reorganised for speed: for a plane-wave FFT grid, k is always
    an integer combination ``h1 b1 + h2 b2 + h3 b3`` of the reciprocal lattice
    vectors (true for both orthogonal and skewed cells), so
    ``k.r = h1 s1 + h2 s2 + h3 s3`` for the atom's fractional coordinates
    ``(s1, s2, s3)``. This separates the phase factor into three small 1D
    exponentials (sizes nx, ny, nz) per atom instead of one exponential over the
    full nx*ny*nz grid per atom, and the atom sum is then evaluated as a matrix
    product (BLAS) rather than a Python loop. Atoms are processed in chunks to
    bound peak memory. Numerically identical to the direct per-atom evaluation to
    floating-point precision.

    Parameters
    ----------
    array : numpy.ndarray
        Array representing 3D charge density to which the point charges are added.
    atoms : ase.Atoms
        Atoms from which the nuclear charges with magnitudes and positions are
        determined.
    broadening : float
        Gaussian broadening of the point charges (default is 0.05).
    atoms_per_chunk : int
        Number of atoms processed per batch, bounding the peak memory of the
        intermediate (two smallest grid axes x chunk) tensor.

    Returns
    -------
    density : numpy.ndarray
        3D charge density with added nuclear charges in reciprocal space.
    """
    # |det(cell)| is the true parallelepiped volume; reduces to prod(diag(cell)) for an
    # orthogonal cell but is correct for non-orthogonal (skewed) cells too.
    pixel_volume = abs(np.linalg.det(np.array(atoms.cell))) / np.prod(array.shape)

    kx, ky, kz = _spatial_frequencies(array.shape, atoms.cell)

    if broadening:
        broadening = _fourier_space_gaussian(kx**2 + ky**2 + kz**2, broadening)
    else:
        broadening = 0.05

    if hasattr(atoms, "atoms"):
        atoms = atoms.atoms

    n_atoms = len(atoms)
    if n_atoms == 0:
        return array

    shape = array.shape
    h_axes = [np.fft.fftfreq(n, d=1 / n) for n in shape]

    scaled_positions = atoms.get_scaled_positions(wrap=False)
    scale = atoms.numbers / pixel_volume

    # Contract the two smallest grid axes first, to bound the size of the
    # (axis_a, axis_b, chunk) intermediate tensor.
    small_a, small_b, big = (int(i) for i in np.argsort(shape))

    accum = np.zeros((shape[small_a], shape[small_b], shape[big]), dtype=complex)

    for start in range(0, n_atoms, atoms_per_chunk):
        stop = min(start + atoms_per_chunk, n_atoms)
        s = scaled_positions[start:stop]
        c = scale[start:stop]

        phase_a = np.exp(-2j * np.pi * np.multiply.outer(h_axes[small_a], s[:, small_a]))
        phase_b = np.exp(-2j * np.pi * np.multiply.outer(h_axes[small_b], s[:, small_b]))
        phase_big = np.exp(-2j * np.pi * np.multiply.outer(h_axes[big], s[:, big]))
        phase_big = phase_big * c[None, :]

        pairwise = (phase_a[:, None, :] * phase_b[None, :, :]).reshape(-1, stop - start)
        accum += (pairwise @ phase_big.T).reshape(
            shape[small_a], shape[small_b], shape[big]
        )

    accum = np.moveaxis(accum, (0, 1, 2), (small_a, small_b, big))

    array += accum * broadening

    return array


def _interpolate_between_cells(
    array, new_shape, old_cell, new_cell, offset=(0.0, 0.0, 0.0), order=2
):
    x = np.linspace(0, 1, new_shape[0], endpoint=False)
    y = np.linspace(0, 1, new_shape[1], endpoint=False)
    z = np.linspace(0, 1, new_shape[2], endpoint=False)

    x, y, z = np.meshgrid(x, y, z, indexing="ij")
    coordinates = np.array([x.ravel(), y.ravel(), z.ravel()]).T
    coordinates = np.dot(coordinates, new_cell) + offset

    inverse_old_cell = np.linalg.inv(np.array(old_cell))
    mapped_coordinates = np.dot(coordinates, inverse_old_cell) % 1.0
    mapped_coordinates *= array.shape

    # "grid-wrap" makes the spline periodic with the array's own length.
    interpolated = map_coordinates(
        array, mapped_coordinates.T, mode="grid-wrap", order=order
    )
    interpolated = interpolated.reshape(new_shape)
    return interpolated


def _interpolate_slice(
    array, cell, gpts, sampling, a, b, slice_cell=None, origin=(0.0, 0.0, 0.0)
):
    # `slice_cell`, when given, is the cell whose in-plane vectors the slice spans
    # (the box of a potential laid out in a box other than the cell of `array`),
    # with `origin` the position of its corner in the frame of `cell`; by default
    # the slice spans the in-plane vectors of `cell` from its corner.
    dz_charge = cell[2, 2] / array.shape[2]
    nz = max(safe_ceiling_int((b - a) / dz_charge), 2)
    slice_shape = gpts + (nz,)

    # The slice spans the same in-plane (a, b) geometry as the source cell -- just
    # with z thickness (b - a). Build slice_box as a full 3x3 cell so the
    # interpolation between cells preserves the in-plane skew (the previous
    # diagonal slice_box silently rectified non-orthogonal cells onto a Cartesian
    # rectangle, losing the parallelogram shape).
    cell_arr = np.asarray(cell if slice_cell is None else slice_cell, dtype=float)
    slice_box = np.zeros((3, 3))
    slice_box[0, :2] = cell_arr[0, :2]
    slice_box[1, :2] = cell_arr[1, :2]
    slice_box[2, 2] = b - a

    dz = (b - a) / slice_shape[-1]

    # Midpoint rule: sample at a + (i + 1/2) dz. The samples used to start at
    # z = a (a left Riemann sum), which centres the slice integral dz/2 below
    # the slice centre -- a quarter of the slice thickness at the minimum of
    # two samples. Summed over a full period the bias cancels, but per slice it
    # shifts the long-range part of ChargeDensityPotential against the
    # short-range quadrature part, which is placed correctly: for a neutral
    # carbon atom on a slice boundary the slices above and below differed by
    # 2x and the potential 3 A from the atom was ~1 eV A instead of ~0.
    slice_array = _interpolate_between_cells(
        array, slice_shape, cell, slice_box, np.add(origin, (0, 0, a + dz / 2))
    )

    return np.sum(slice_array, axis=-1) * dz


# The relative difference between the electrons a charge density holds and the valence
# electrons its atoms should have, above which the count is reported as wrong. The
# smallest error worth catching is one species with the wrong frozen core, which moves
# the count by a few electrons per atom of that species (a semicore Sr or Ti: 8), far
# above this in any cell small enough to simulate; the tolerance must exceed the
# integration error of a density written on a coarse grid (about 1e-3) and the charge
# of a charged cell (a few per cent at most). 5 % does both, and a POTCAR, whose count
# is exact, needs no looser one.
_CORE_ELECTRON_RTOL = 0.05


@contextmanager
def _core_count_warning_silenced():
    """Silence the warning that a charge density does not hold the valence
    electrons of its atoms. A lazy block rebuilds the potential, which gave that
    warning when it was constructed."""
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", "charge_density integrates to", category=UserWarning
        )
        yield


@lru_cache(maxsize=128)
def _core_form_factor_interpolator(
    symbol: str, core_electrons: int, n_G: int, G_max: float
) -> interp1d:
    # The transform costs about 0.5 s per species, so every potential built for the
    # same species and core shares one interpolator. Nothing mutates it.
    G = np.linspace(0.0, G_max, n_G)
    f = slater_core_form_factor(symbol, core_electrons, G)
    return interp1d(G, f, bounds_error=False, fill_value=(f[0], 0.0))


def _add_core_density_correction_fourier(charge, atoms, core_density_correction):
    """
    Replace each atom's crude Gaussian-broadened point-charge contribution (added
    by :func:`add_point_charges_fourier`) with an accurate per-species radial core
    electron density, given in reciprocal space.

    Parameters
    ----------
    charge : numpy.ndarray
        Reciprocal-space charge array, already including the crude point charges
        added by :func:`add_point_charges_fourier`.
    atoms : ase.Atoms
        Atoms from which the atomic positions and chemical symbols are determined.
    core_density_correction : dict
        Maps chemical symbol to a callable that, given an array of angular
        wavenumbers `G` [1 / Å], returns the l=0 spherical Fourier transform of
        that species' core electron density (in electrons, such that the value at
        `G=0` equals the species' core electron count).

    Returns
    -------
    charge : numpy.ndarray
        The reciprocal-space charge array with the correction applied.
    """
    # |det(cell)| is the true parallelepiped volume; reduces to prod(diag(cell)) for
    # an orthogonal cell but is correct for non-orthogonal (skewed) cells too.
    pixel_volume = abs(np.linalg.det(np.array(atoms.cell))) / np.prod(charge.shape)

    kx, ky, kz = _spatial_frequencies(charge.shape, atoms.cell)
    G = 2 * np.pi * np.sqrt(kx**2 + ky**2 + kz**2)

    for atom in atoms:
        n_core_hat = core_density_correction[atom.symbol](G)
        phase = _fourier_space_delta(kx, ky, kz, *atom.position)
        charge = charge - (n_core_hat / pixel_volume) * phase

    return charge


def _fourier_slice_integrals(
    array: np.ndarray, slice_limits: list[tuple[float, float]], depth: float
) -> np.ndarray:
    """
    The integrals of `array` along its last axis between each pair of
    `slice_limits` [Å], stacked along a new first axis.

    The last axis holds evenly spaced samples of a field that is periodic over
    `depth`, the first at height 0. The field between the samples is their
    band-limited (trigonometric) interpolant, whose integral over a slice is exact
    in Fourier space for any slice limits. The Nyquist term of an even number of
    samples is taken as a cosine, as for a real field.
    """
    n = array.shape[-1]
    q = (2 * np.pi * np.arange(n // 2 + 1) / depth)[:, None]
    a, b = (np.array(limits, dtype=float) for limits in zip(*slice_limits))

    # The field is real, so the half spectrum of `rfft` holds it: the term of each
    # positive frequency stands for itself and its conjugate at the negative one,
    # twice its real part. The zero frequency and the Nyquist term of an even
    # number of samples stand for themselves.
    weights = np.empty((len(q), len(a)), dtype=complex)
    weights[0] = b - a
    weights[1:] = (np.exp(1j * q[1:] * b) - np.exp(1j * q[1:] * a)) / (1j * q[1:])
    weights[1:] *= 2
    if n % 2 == 0:
        q_nyquist = q[-1]
        weights[-1] = (np.sin(q_nyquist * b) - np.sin(q_nyquist * a)) / q_nyquist
    weights /= n

    # One component at a time, so that only one of their spectra is held at once.
    integrals = np.empty(array.shape[:-1] + (len(a),))
    for component in np.ndindex(array.shape[:-3]):
        spectrum = np.fft.rfft(array[component], axis=-1)
        # One slice at a time: its rounding does not depend on the other slices.
        for i in range(len(a)):
            integrals[component][..., i] = (spectrum @ weights[:, i]).real
    return np.moveaxis(integrals, -1, 0)


def _slice_integrals(array, cell, gpts, sampling, slice_limits) -> np.ndarray:
    """The integrals along z of a field sampled on `gpts` in the plane, between each
    pair of `slice_limits`: exact for a cell whose third vector is along z and the
    others in the plane, by interpolation for another."""
    cell = np.asarray(cell, dtype=float)
    if np.allclose(cell[2, :2], 0.0) and np.allclose(cell[:2, 2], 0.0):
        return _fourier_slice_integrals(array, slice_limits, cell[2, 2])

    return np.stack(
        [_interpolate_slice(array, cell, gpts, sampling, a, b) for a, b in slice_limits]
    )


_REFERENCES = ("mean", "vacuum", "slice_min")

# The largest planar-average electron density, relative to the cell average, that
# the slice chosen as vacuum may contain.
_VACUUM_DENSITY_TOLERANCE = 1e-3


def _validate_reference(reference: str) -> str:
    if reference not in _REFERENCES:
        raise ValueError(
            f"reference must be one of {', '.join(map(repr, _REFERENCES))}, "
            f"not {reference!r}"
        )
    return reference


def _vacuum_level(density, potential, atoms, ewald_potential) -> float:
    """
    The planar-average potential [V] in the vacuum slice: of the slices of
    `ewald_potential`, the one whose largest planar-average electron density is
    the smallest, which must be below `_VACUUM_DENSITY_TOLERANCE` times the cell
    average.

    `density` is the electron density on its own grid, its last axis along the
    slices, and `potential` the long-range part on the cropped grid.
    """
    profile = np.abs(np.asarray(density, dtype=float).mean(axis=(0, 1)))
    z = np.arange(len(profile)) * ewald_potential.thickness / len(profile)

    largest = []
    for a, b in ewald_potential.slice_limits:
        inside = (z >= a) & (z < b)
        if not inside.any():
            # A slice thinner than the density spacing: its nearest plane.
            inside = np.argmin(np.abs(z - (a + b) / 2))
        largest.append(profile[inside].max())

    j = int(np.argmin(largest))
    ratio = largest[j] / profile.mean() if profile.mean() > 0 else np.inf
    if not ratio <= _VACUUM_DENSITY_TOLERANCE:
        raise ValueError(
            'reference="vacuum" needs a vacuum slice, one whose planar-average '
            f"electron density is below {_VACUUM_DENSITY_TOLERANCE:g} of the cell "
            f"average; the emptiest slice, {j}, has {ratio:.2g} of it. Use "
            'reference="mean" for a structure without vacuum along the slices.'
        )

    a, b = ewald_potential.slice_limits[j]
    short_range = next(ewald_potential.generate_slices(j, j + 1))
    long_range = _slice_integrals(
        potential,
        atoms.cell,
        ewald_potential.gpts,
        ewald_potential.sampling,
        [(a, b)],
    )
    return (float(short_range.array.mean()) + float(long_range.mean())) / (b - a)


def _generate_slices(
    charge,
    ewald_potential,
    first_slice: int = 0,
    last_slice: int = None,
    core_density_correction: dict = None,
    reference: str = "mean",
):
    _validate_reference(reference)

    if last_slice is None:
        last_slice = len(ewald_potential)

    if ewald_potential.plane != "xy":
        # The charge density is rotated with the atoms, including the reversal of
        # the axis that `_plane_rotation` reverses for the planes that need it.
        charge = _grid_to_plane(charge, ewald_potential.plane)
        atoms, _, frame = ewald_potential._transform_atoms()
    else:
        atoms, frame = ewald_potential.frozen_phonons.atoms, np.eye(3)

    atoms = ewald_potential.frozen_phonons._randomize_transformed(atoms, frame)

    electron_density = charge

    charge = -np.fft.fftn(charge)

    # The planes along z are kept: one plane per slice would leave the slices only the
    # wavelengths longer than two of them.
    num_planes = max(charge.shape[2], ewald_potential.num_slices)
    charge = fft_crop(charge, ewald_potential.gpts + (num_planes,), normalize=True)

    charge = add_point_charges_fourier(
        charge, atoms, ewald_potential.integrator.parametrization.width
    )

    if core_density_correction is not None:
        charge = _add_core_density_correction_fourier(
            charge, atoms, core_density_correction
        )

    potential = -(
        integrate_gradient_fourier(
            charge, atoms.cell, in_space="fourier", out_space="real"
        )
        / eps0
    )

    # The constant [V] subtracted from the potential, times each slice's thickness.
    if reference == "mean":
        # The long-range part averages to the G=0 term the Poisson solve leaves
        # (nonzero for a charged cell, e.g. issue #421); the short-range part, the
        # potential of a point charge minus a Gaussian one of width w, integrates
        # to Z w**2 / (2 eps0) per atom. Analytic, so the result neither depends
        # on the width (chosen from the sampling) nor needs every slice.
        width = ewald_potential.integrator.parametrization.width
        volume = abs(np.linalg.det(np.array(atoms.cell)))
        short_range = float(np.sum(atoms.numbers)) * width**2 / (2 * eps0 * volume)
        offset = float(potential.mean()) + short_range
    elif reference == "vacuum":
        offset = _vacuum_level(electron_density, potential, atoms, ewald_potential)
    else:
        offset = None

    slice_limits = ewald_potential.slice_limits[first_slice:last_slice]
    slice_arrays = _slice_integrals(
        potential,
        atoms.cell,
        ewald_potential.gpts,
        ewald_potential.sampling,
        slice_limits,
    )

    for (a, b), slice_array, slic in zip(
        slice_limits,
        slice_arrays,
        ewald_potential.generate_slices(first_slice, last_slice),
    ):
        slic._array = slic._array + copy_to_device(slice_array[None], slic.array)

        if reference == "slice_min":
            # A different constant for each slice; see the docstring of
            # ChargeDensityPotential.
            slic._array -= slic._array.min()
        else:
            slic._array -= offset * (b - a)
        yield slic


def _warn_if_not_valence_only(
    charge_density: np.ndarray, atoms: Atoms, cls_name: str = "ChargeDensityPotential"
) -> None:
    """
    Warn if `charge_density` looks like an all-electron density covering core *and*
    valence (e.g. from summing VASP AECCAR0 and AECCAR2, as in
    ``chgsum.pl AECCAR0 AECCAR2 CHGCAR_sum``) rather than the valence-only density
    :class:`.ChargeDensityPotential` expects.

    Two independent signals must both hold before warning: the density integrates to
    close to the atoms' total atomic number (rather than to the smaller valence count),
    *and* its peak is large. Requiring both matters because either on its own fires on
    legitimate input -- see the comment at the check itself.

    :class:`.ChargeDensityPotential` adds its own approximate nuclear/core correction
    (a Gaussian-broadened point charge equal to each atom's full atomic number, see
    :func:`add_point_charges_fourier`) on top of the given density -- analogous to,
    but much cruder than, the per-species radial PAW core correction
    :class:`.GPAWPotential` reconstructs from a GPAW calculation. If the given
    density already includes an all-electron core contribution, this correction
    double-counts it, and the genuinely sharp near-nuclear feature of an
    all-electron density is far too fine to resolve on a typical multislice grid --
    both effects show up as large, spurious swings right at atomic positions, worst
    for heavy elements (whose core electron count, and hence the double-counted
    charge, is largest).
    """
    voxel_volume = atoms.cell.volume / np.prod(charge_density.shape[-3:])
    total_electrons = float(np.sum(charge_density)) * voxel_volume
    total_atomic_number = float(np.sum(atoms.numbers))
    max_density = float(np.max(charge_density))

    # Both signals are required. Either alone gives false positives on legitimate
    # input: a valence-only `AECCAR2` keeps the true orbitals' nodal structure near
    # each nucleus, so its peak is large for heavy elements on a fine grid (SrTiO3
    # reaches ~900 e/Å³), while a hydrogen-rich system has almost no core electrons
    # to omit, so its valence count sits close to the total atomic number. An
    # all-electron density shows both at once.
    reasons = []
    if total_electrons > 0.9 * total_atomic_number:
        reasons.append(
            f"it integrates to ~{total_electrons:.1f} electrons, close to the atoms' "
            f"total atomic number ({total_atomic_number:.0f}) rather than to the "
            "smaller valence-electron count a valence-only density would have"
        )
    if max_density > 1000.0:
        reasons.append(
            f"its peak value ({max_density:.3g} e/Å³) is large even for a valence "
            "density retaining the near-nucleus nodal structure"
        )

    if len(reasons) == 2:
        warnings.warn(
            "charge_density looks like it may be an all-electron density (e.g. "
            "from summing VASP AECCAR0 and AECCAR2, or a 'CHGCAR_sum' file) rather "
            f"than the valence-only density {cls_name} expects: "
            + "; and ".join(reasons)
            + f". {cls_name} adds its own approximate nuclear/core "
            "correction on top of the given density equal to each atom's full "
            "atomic number; if the density already includes the core electrons, "
            "this double-counts them and can severely distort the potential near "
            "atoms. Pass a valence-only density instead -- VASP's AECCAR2 (the "
            "self-consistent valence density, written when LAECHG = .TRUE.), a "
            "plain CHGCAR, or a GPAW pseudo-density -- not the AECCAR0+AECCAR2 "
            "sum, which covers the core electrons too.",
            stacklevel=_stacklevel_outside_package(),
        )


class ChargeDensityPotential(_PotentialBuilder):
    """
    The charge density potential is used to calculate the electrostatic potential from a
    set of core charges defined by an ASE `Atoms` object and corresponding electron
    charge density defined by a NumPy array.

    `charge_density` must be a **valence-only** electron density -- VASP's
    `AECCAR2` (the self-consistent valence density, written when the run sets
    `LAECHG = .TRUE.`), a plain VASP `CHGCAR` (the pseudo charge density), or a
    GPAW pseudo-density -- not an all-electron density covering core *and* valence,
    such as the `AECCAR0+AECCAR2` sum some VASP workflows produce for Bader charge
    analysis (`chgsum.pl AECCAR0 AECCAR2 CHGCAR_sum`).
    This class adds its own approximate nuclear/core correction on top of the given
    density -- a Gaussian-broadened point charge equal to each atom's full atomic
    number, see :func:`add_point_charges_fourier` -- which plays the same role as
    the per-species radial PAW core correction :class:`.GPAWPotential` reconstructs
    from a converged GPAW calculation, just with a single, cruder isotropic
    Gaussian instead of an accurate per-species radial reconstruction. If the given
    density already includes the (all-electron) core contribution, this correction
    double-counts it; and the genuinely sharp near-nuclear feature of an
    all-electron density is far too fine to resolve on a typical multislice grid.
    Both effects show up as large, spurious swings in the potential right at atomic
    positions, worst for heavy elements. A warning is raised if `charge_density`
    looks implausible for a valence-only density (see
    :func:`_warn_if_not_valence_only`).

    Parameters
    ----------
    atoms : Atoms or FrozenPhonons
        Atomic configuration(s) used in the independent atom model for calculating the
        electrostatic potential(s).
    charge_density : numpy.ndarray
        Valence-only electron density as a 3D NumPy array [electrons / Å^3],
        shared by every configuration. A 4D array stacks charge densities along its
        first axis: one for each configuration, or a single one (a first axis of
        length one) shared by all of them. Any other number of charge densities
        raises a `ValueError`. See above -- this must not be an all-electron density.
    gpts : one or two int, optional
        Number of grid points in `x` and `y` describing each slice of the potential
        calculated by specifying either `sampling` or `gpts`.
    sampling : one or two float, optional
        Sampling of the potential in `x` and `y` [1 / Å] calculated by specifying either
        `sampling` or `gpts`.
    slice_thickness : float or sequence of float, optional
        Thickness of the potential slices [Å] (default is 1.0 Å). If given as a float,
        the number of slices are calculated by dividing the slice thickness into the
        `z`-height of the cell. The slice thickness may be given as a sequence of values
        for each slice, in which case an error will be thrown if the sum of slice
        thicknesses is not equal to the height of the atoms.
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
        The plane relative to the provided atoms mapped to the `xy` plane of the
        potential, i.e. the propagation direction will be perpendicular to the provided
        plane. If str, must be a concatenation of two of 'x', 'y' and 'z'; the default
        value 'xy' indicates that potential slices are cuts parallel to the 'xy'-plane.
        The atoms are rotated to the plane, never mirrored, so for 'xz', 'yx' and
        'zy' the second axis is reversed (see
        `abtem.atoms.rotate_atoms_to_plane`). The plane may also be specified with two
        arbitrary 3D vectors, which are mapped to the `x` and `y` directions of the
        potential, respectively. The length of the vectors has no influence. If the
        vectors are not perpendicular, the second vector is rotated in the plane to
        become perpendicular to the first. A value of ((1., 0., 0.), (0., 1., 0.)) is
        equivalent to 'xy'.
    origin : three float, optional
        The origin relative to the provided atoms mapped to the origin of the potential.
        Only the default (0., 0., 0.) is supported; any other origin raises a
        `NotImplementedError`, because the valence part is interpolated from the
        charge density of the atoms' own cell.
    box : three float, optional
        The extent of the potential in `x`, `y` and `z`. Only the default is
        supported, the atoms' cell repeated by `repetitions` (rotated to `plane`, and
        for a non-orthogonal cell its best orthogonal cell); any other box raises a
        `NotImplementedError`.
    periodic : bool, True
        If a transformation of the atomic structure is required, `periodic` determines
        how the atomic structure is transformed. If True, the periodicity of the atoms
        is preserved, which may require applying a small affine transformation to the
        atoms. If False, the transformed potential is effectively cut out of a larger
        repeated potential, which may not preserve periodicity.
    repetitions : three int, optional
        Repeats the atoms and the charge density by integer amounts in the `x`, `y`
        and `z` directions. The default is (1, 1, 1).
    device : str, optional
        The device used for calculating the potential. The default is determined by the
        user configuration file.
    reference : {"mean", "vacuum", "slice_min"}, optional
        The constant the potential is referenced to; a periodic Poisson solve fixes
        it only up to one. A constant in a slice changes only the phase of the
        whole wave, so the intensities of the default (Fourier) multislice do not
        depend on it; the phase of the exit wave, comparisons with other
        potentials, the mean inner potential and the propagator of
        ``RealSpaceMultislice(expansion_scope="full")`` do.

        - ``"mean"`` (default): the potential averages to zero over the cell, as
          for a periodic :class:`.GPAWPotential` (plane-wave mode). One constant,
          the same in every slice, so the profile along z is kept: in a cell with
          vacuum, the vacuum sits at minus the cell average of the potential
          referenced to the vacuum.
        - ``"vacuum"``: the potential is zero in vacuum, as for :class:`.Potential`
          and a non-periodic :class:`.GPAWPotential`; for slabs and molecules.
          One constant, the planar-average potential of the vacuum slice: the
          slice whose largest planar-average electron density is the smallest,
          which must be below 1e-3 of the cell average, or a `ValueError` is
          raised (e.g. for a bulk crystal). For a slab with a dipole, the vacuum
          on either side differs, and this takes the emptiest slice.
        - ``"slice_min"``: each slice's own minimum is subtracted from it, as
          abTEM v1.0.10 and earlier always did. A different
          constant in every slice: the vacuum around a laterally isolated object
          is close to zero, but the potential between the atoms of a dense slice
          is removed, and the profile along z (and with it the mean inner
          potential) is lost. For reproducing earlier results.
    valence_electrons : dict, optional
        Valence electrons per chemical symbol, as the pseudopotential that produced
        `charge_density` defines them. The core electrons this class subtracts are
        `Z` minus this. If not given, each species' conventional frozen core is
        assumed (see :func:`.conventional_core_electrons`), which is wrong for
        pseudopotentials keeping semicore states in the valence -- VASP's `Sr_sv` and
        `Ti_sv` have 10 valence electrons each, not 2 and 4. The count is checked
        against `charge_density`'s own integrated electron count either way (not for
        a lazy density, which would have to be computed for it). If they disagree, a
        warning says so, and the core is subtracted anyway with the counts in use:
        a core with approximately right counts is still far better than none.

        Measured against a GPAW reference potential on SrTiO3 (Sr and Ti with
        semicore states), the whole-map RMS error is 0.06 % with the right counts,
        1.64 % with the conventional counts (Sr 36, Ti 18 core electrons instead of
        28 and 12), and 9.25 % with no core correction. With MoS2, VASP's
        `AECCAR2` and 36 core electrons for Mo gives 0.17 %, and a GPAW pseudo
        density with 28 gives 0.31 %. Passing `valence_electrons` that match the
        density is still the accurate choice.
    non_orthogonal : bool, optional
        Build on the skewed in-plane (a, b) grid of a non-orthogonal cell (True)
        or on an orthogonal box (False). The default, None, uses the skewed grid
        when the cell is non-orthogonal with a and b in the xy-plane, `plane` is
        "xy" and no `box` is given, as `Potential` does.
    """

    _supports_box_and_origin = False

    def __init__(
        self,
        atoms: Union[Atoms, AtomsEnsemble],
        charge_density: np.ndarray = None,
        gpts: Union[int, Tuple[int, int]] = None,
        sampling: Union[float, Tuple[float, float]] = None,
        slice_thickness: Union[float, Tuple[float]] = 1.0,
        plane: str = "xy",
        box: Tuple[float, float, float] = None,
        origin: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        periodic: bool = True,
        exit_planes: int = None,
        repetitions: Tuple[int, int, int] = (1, 1, 1),
        device: str = None,
        reference: str = "mean",
        valence_electrons: dict = None,
        non_orthogonal: Optional[bool] = None,
    ):
        if hasattr(atoms, "randomize"):
            self._frozen_phonons = atoms
        elif isinstance(atoms, Atoms):
            self._frozen_phonons = DummyFrozenPhonons(atoms)
        else:
            raise RuntimeError()

        self._charge_density = charge_density.astype(get_dtype(complex=False))
        self._repetitions = repetitions
        self._reference = _validate_reference(reference)
        self._valence_electrons = valence_electrons
        self._core_electrons = self._resolve_core_electrons()
        self._core_density_correction = self._build_core_density_correction()

        if isinstance(self._charge_density, np.ndarray):
            # Skipped for a lazy (dask) charge_density to avoid forcing an eager
            # computation of a potentially large array just for this check.
            _warn_if_not_valence_only(
                self._charge_density,
                self._frozen_phonons.atoms,
                cls_name=type(self).__name__,
            )

        # A 3D charge density, or a stack of them along a first axis: one for
        # every configuration, or one shared by all of them.
        if self._charge_density.ndim == 4:
            num_configurations = (
                self._frozen_phonons.ensemble_shape[0]
                if len(self._frozen_phonons.ensemble_shape)
                else 1
            )
            num_densities = self._charge_density.shape[0]
            if num_densities not in (1, num_configurations):
                raise ValueError(
                    f"{num_densities} charge densities were given for "
                    f"{num_configurations} atomic configurations; give one, or one "
                    "for each configuration."
                )

        # ``Cell * repetitions`` broadcasts over columns, which only scales lattice
        # vectors correctly for an orthogonal cell. For a skewed cell with
        # anisotropic repetitions, each row (lattice vector) must be scaled by its
        # own repetition factor instead.
        cell = np.array(self._frozen_phonons.atoms.cell, dtype=float)
        cell = cell * np.array(repetitions, dtype=float)[:, None]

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

    def _resolve_core_electrons(self) -> dict:
        """
        Core-electron count per species, checked against the density actually given.

        The conventional frozen core (:func:`conventional_core_electrons`) is only a
        default -- pseudopotentials that keep semicore states in the valence use a
        smaller one. The density settles it: a valence-only density integrates to the
        sum of `Z - Nc` over the atoms.

        If that check fails for any of the densities given, a warning says so and the
        core is subtracted anyway, with the counts in use. Approximately right
        counts still remove most of the net charge: on SrTiO3, whose Sr and Ti both
        use semicore potentials, the conventional counts give a whole-map RMS error
        of 1.64 % against 9.25 % for no correction (0.06 % with the right counts).
        A lazy density is not checked, and the counts are applied as they are.

        A stack of densities, one per configuration, is checked density by density:
        each holds the valence electrons of the atoms, not their sum.
        """
        atoms = self._frozen_phonons.atoms
        symbols = sorted(set(atoms.get_chemical_symbols()))

        core_electrons = {}
        for symbol in symbols:
            given = self._valence_electrons
            if given is not None and symbol in given:
                core_electrons[symbol] = atomic_numbers[symbol] - given[symbol]
            else:
                core_electrons[symbol] = conventional_core_electrons(symbol)

        if not isinstance(self._charge_density, np.ndarray):
            # a lazy (dask) density would have to be computed just for this check
            return core_electrons

        shape = self._charge_density.shape[-3:]
        voxel_volume = atoms.cell.volume / np.prod(shape)
        given_electrons = (
            self._charge_density.reshape(-1, *shape).sum(axis=(1, 2, 3), dtype=float)
            * voxel_volume
        )
        expected = float(
            sum(
                atomic_numbers[symbol] - core_electrons[symbol]
                for symbol in atoms.get_chemical_symbols()
            )
        )

        if expected > 0:
            deviation = np.abs(given_electrons - expected)
            if np.all(deviation <= _CORE_ELECTRON_RTOL * expected):
                return core_electrons
            worst = float(given_electrons[np.argmax(deviation)])
        else:
            worst = float(given_electrons[0])

        return self._core_electrons_after_mismatch(core_electrons, worst, expected)

    def _core_electrons_after_mismatch(
        self, core_electrons: dict, given_electrons: float, expected: float
    ) -> dict:
        """
        Warn that the density does not hold the expected valence electrons and
        return the core-electron counts that are then subtracted: those in use.
        """
        source = (
            "the valence_electrons you gave"
            if self._valence_electrons is not None
            else "each species' conventional frozen core (which is wrong for "
            "pseudopotentials keeping semicore states in the valence)"
        )
        warnings.warn(
            f"charge_density integrates to {given_electrons:.2f} electrons, but "
            f"{source} implies {expected:.2f} valence electrons for these atoms. The "
            "core-electron density was subtracted anyway with those counts, which "
            "leaves the potential approximately right but not exact. Pass "
            "valence_electrons= with the number of valence electrons per species "
            "that the density holds to set the right counts, e.g. "
            "valence_electrons={'Sr': 10, 'Ti': 10, 'O': 6}.",
            stacklevel=_stacklevel_outside_package(),
        )
        return core_electrons

    def _build_core_density_correction(self, n_G: int = 4000, G_max: float = 200.0):
        """Per-species core form factors, as :func:`_generate_slices` expects them."""
        return {
            symbol: _core_form_factor_interpolator(symbol, int(core), n_G, G_max)
            for symbol, core in self._core_electrons.items()
        }

    @property
    def core_electrons(self) -> dict:
        """Core electrons subtracted per species, as `Z - ZVAL`."""
        return self._core_electrons

    @property
    def valence_electrons(self) -> dict:
        return self._valence_electrons

    @property
    def frozen_phonons(self):
        return self._frozen_phonons

    @property
    def num_configurations(self):
        return len(self.frozen_phonons)

    @property
    def ensemble_axes_metadata(self):
        return self.frozen_phonons.ensemble_axes_metadata

    @property
    def ensemble_shape(self) -> Tuple[int, ...]:
        return self.frozen_phonons.ensemble_shape

    @property
    def repetitions(self):
        return self._repetitions

    @property
    def reference(self) -> str:
        """The constant the potential is referenced to: "mean", "vacuum" or
        "slice_min"."""
        return self._reference

    @property
    def num_frozen_phonons(self):
        return len(self.frozen_phonons)

    @property
    def is_lazy(self):
        return isinstance(self.charge_density, da.core.Array)

    @property
    def charge_density(self):
        return self._charge_density

    def _partition_args(self, chunks: int = 1, lazy: bool = True):
        chunks = self._validate_ensemble_chunks(chunks)

        charge_densities = self.charge_density

        if len(charge_densities.shape) == 3:
            charge_densities = charge_densities[None]
        elif len(charge_densities.shape) != 4:
            raise RuntimeError()

        def wrap_args(charge_density, frozen_phonon):
            return np.array(
                [{"charge_density": charge_density, "atoms": frozen_phonon}],
                dtype=object,
            )

        if len(self.ensemble_shape) == 0:
            # No ensemble dimension (DummyFrozenPhonons, single config)
            if lazy:
                if not isinstance(charge_densities, da.core.Array):
                    charge_densities = da.from_array(
                        charge_densities, chunks=(1, -1, -1, -1)
                    )
                block = dask.delayed(wrap_args)(charge_densities[0], None)
                array = da.from_delayed(block, shape=(), dtype=object)
            else:
                array = wrap_args(charge_densities[0], None)
                array = _wrap_with_array(array, ndims=0)
        else:
            # Ensemble case (FrozenPhonons or AtomsEnsemble)
            if lazy:
                if not isinstance(charge_densities, da.core.Array):
                    charge_densities = da.from_array(
                        charge_densities, chunks=(1, -1, -1, -1)
                    )
            elif hasattr(charge_densities, "compute"):
                raise RuntimeError

            # The frozen phonons themselves, which the Ewald potential holds
            # unchanged: building that potential only to read them fails on a
            # skewed cell with repetitions, whose Ewald potential takes the
            # one-cell atoms and no box, so the repeated slicing overruns it.
            frozen_phonon_blocks = self.frozen_phonons._partition_args(
                chunks, lazy=lazy
            )[0]
            if lazy:
                # Iterating a dask array yields dask array slices, whose shapes
                # dask cannot infer once wrapped by dask.delayed below; the
                # delayed blocks of to_delayed() compose correctly.
                frozen_phonon_blocks = frozen_phonon_blocks.to_delayed().ravel()

            # A chunk of configurations holds the charge densities of those
            # configurations (the block then pairs them again one by one when it is
            # built), or the one density that all of them share.
            per_configuration = charge_densities.shape[0] > 1
            bounds = np.concatenate([[0], np.cumsum(chunks[0])])
            array = np.zeros((len(chunks[0]),), dtype=object)
            for i, (fp, start, stop) in enumerate(
                zip(frozen_phonon_blocks, bounds, bounds[1:])
            ):
                if per_configuration:
                    cd = charge_densities[start:stop]
                else:
                    cd = charge_densities[:1]
                if lazy:
                    # one dask chunk, so that the block is a single graph node
                    cd = cd.rechunk(-1).to_delayed().item()
                    block = dask.delayed(wrap_args)(cd, fp)
                    itemset(
                        array, i, da.from_delayed(block, shape=(1,), dtype=object)
                    )
                else:
                    itemset(array, i, wrap_args(cd, fp))

            if lazy:
                array = da.concatenate(list(array))

        return (array,)

    # The box and the electron count were reported when the potential was built.
    @staticmethod
    @_box_strain_warning_silenced()
    @_core_count_warning_silenced()
    def _charge_density_potential(*args, frozen_phonons_partial, **kwargs):
        args = args[0]
        if hasattr(args, "item"):
            args = args.item()

        default_atoms = kwargs.pop("_default_atoms")
        if args["atoms"] is not None:
            atoms = frozen_phonons_partial(args["atoms"]).item()
        else:
            atoms = DummyFrozenPhonons(default_atoms)

        charge_density = args["charge_density"]
        potential = ChargeDensityPotential(
            atoms=atoms, charge_density=charge_density, **kwargs
        )
        return _wrap_with_array(potential)

    def _from_partitioned_args(self):
        kwargs = self._copy_kwargs(
            exclude=("atoms", "charge_density"), cls=ChargeDensityPotential
        )
        # self.box has already been resolved from None to a concrete tuple (see
        # _FieldBuilder.__init__): non-orthogonal auto-detection only triggers when
        # box is None, so feeding the resolved box back into a fresh
        # ChargeDensityPotential (as happens on every lazy/dask block reconstruction)
        # would silently skip skew detection and orthogonalise the cell. Reset it to
        # None here so the reconstructed instance re-detects the skew from the atoms,
        # matching _get_ewald_potential's box = None if self._non_orthogonal else ...
        if self._non_orthogonal:
            kwargs["box"] = None
        # See _partition_args: the Ewald potential holds these frozen phonons.
        frozen_phonons_partial = self.frozen_phonons._from_partitioned_args()
        return partial(
            self._charge_density_potential,
            frozen_phonons_partial=frozen_phonons_partial,
            _default_atoms=self.frozen_phonons.atoms,
            **kwargs,
        )

    def _ewald_width(self) -> float:
        """Width [Å] of the Gaussians splitting the nuclear point charges into a
        long-range part (added to the density and solved by FFT) and a short-range
        real-space correction, whose cutoff, and with it the atom padding and the
        pixels stamped per atom, grows with the width.

        The split is exact for any width only while both parts are resolved:

        - 30 x sampling: the short-range part is clamped inside the inner radial
          limit (sampling / 2) and its radial table is spaced by the sampling, so
          the nucleus pixel and the table carry an error growing as the width
          shrinks against the sampling (1.4e-4 of the maximum at 10 x sampling).
        - 4 x the density spacing: the long-range part lives on the density grid
          and is spline-interpolated from it (2e-4 at 2 x, 3e-5 at 4 x).
        - At most dev's fixed 3 Å, so a build is never wider (slower) than it.

        It does not depend on the slice thickness: the density keeps its planes
        along z, however thick the slices are.
        """
        cell = np.asarray(self.frozen_phonons.atoms.cell)
        density_spacing = max(
            np.linalg.norm(cell[i]) / n
            for i, n in enumerate(self.charge_density.shape[-3:])
        )
        return float(
            min(
                3.0,
                max(
                    30 * max(self.sampling),
                    4 * density_spacing,
                ),
            )
        )

    # The box it is given is this potential's own, not one the user gave.
    @_box_strain_warning_silenced()
    def _get_ewald_potential(self):
        ewald_parametrization = EwaldParametrization(width=self._ewald_width())

        # When the in-plane cell is non-orthogonal, do NOT forward ``box`` to the
        # internal ewald Potential: the box-given path forces an orthogonalising
        # build (``use_skew`` requires ``box is None``), which would silently
        # rectify the skew cell. With ``box=None`` the Potential auto-detects the
        # skew geometry and matches the parent's in-plane parallelogram.
        box = None if self._non_orthogonal else self.box

        return Potential(
            atoms=self.frozen_phonons,
            gpts=self.gpts,
            sampling=self.sampling,
            parametrization=ewald_parametrization,
            slice_thickness=self.slice_thickness,
            projection="finite",
            plane=self.plane,
            box=box,
            origin=self.origin,
            exit_planes=self.exit_planes,
            device=self.device,
        )

    def _prepare_array_and_ewald_potential(self):
        if len(self.charge_density.shape) == 4:
            if self.charge_density.shape[0] > 1:
                raise RuntimeError()

            array = self.charge_density[0]
        elif len(self.charge_density.shape) == 3:
            array = self.charge_density
        else:
            raise RuntimeError()

        if self.repetitions != (1, 1, 1):
            array = np.tile(array, self.repetitions)
            atoms = self.frozen_phonons.atoms.copy()
            # per-atom displacement standard deviations follow their atoms into the
            # repeated cell
            atoms.set_array(SOURCE_INDEX, np.arange(len(atoms)))
            atoms = atoms * self.repetitions
            # displaced here, as the potential made below holds these atoms alone
            atoms = self.frozen_phonons._randomize_transformed(atoms)
            ewald_parametrization = EwaldParametrization(width=self._ewald_width())
            # See _get_ewald_potential: when the in-plane cell is non-orthogonal,
            # leave box=None so the ewald Potential auto-detects the skew geometry
            # rather than rectifying it.
            box = None if self._non_orthogonal else self.box
            ewald_potential = Potential(
                atoms=atoms,
                gpts=self.gpts,
                sampling=self.sampling,
                parametrization=ewald_parametrization,
                slice_thickness=self.slice_thickness,
                projection="finite",
                plane=self.plane,
                box=box,
                origin=self.origin,
                exit_planes=self.exit_planes,
                device=self.device,
            )
        else:
            ewald_potential = self._get_ewald_potential()

        return array, ewald_potential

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

        array, ewald_potential = self._prepare_array_and_ewald_potential()

        for slic in _generate_slices(
            array,
            ewald_potential,
            first_slice=first_slice,
            last_slice=last_slice,
            reference=self.reference,
            core_density_correction=self._core_density_correction,
        ):
            yield slic
