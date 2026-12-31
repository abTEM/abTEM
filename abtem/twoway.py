"""Module for the exact two-way solver.

Multislice marches the wave in one direction and cannot represent reflection. At low
energies (a few hundred eV) the scattering by the atom cores is strong, the evanescent
near field couples the forward and backward waves, and several percent of the beam is
reflected. The two-way solver solves the relativistically corrected Helmholtz equation
for a plane wave incident on a periodic slab,

    [laplacian + k^2 + 2 k sigma V(r)] psi = 0,   k = 2 pi / wavelength,

in a basis of the beams g with |g| < cutoff, psi = sum_g phi_g(z) exp(2 pi i g.r). The
coupled equations for phi_g(z) are integrated with the Numerov method (fourth order) on
the potential's slices, with outgoing boundary conditions in the vacuum on both sides,
by a block-tridiagonal solve. Backscattering and evanescent beams are exact; the only
truncations are the beam set and the z step. For a plane wave of any direction the
beams are the plane waves k_t + g of the reciprocal lattice, reduced to the sublattice
that the structure's primitive translations leave coupled; for a normally incident wave
the basis is further reduced to one combination per orbit of the structure's point
symmetries (see :func:`structure_symmetry`).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Optional

import numpy as np
import scipy.linalg as sla

from abtem.core import config
from abtem.core.axes import EnergyAxis
from abtem.core.backend import asnumpy, cp, get_array_module
from abtem.core.energy import energy2sigma, energy2wavelength
from abtem.integrals import ScatteringFactorProjectionIntegrals
from abtem.potentials.iam import PotentialArray

if TYPE_CHECKING:
    from ase import Atoms

    from abtem.potentials.iam import BasePotential
    from abtem.waves import PlaneWave, Waves


def _linear_algebra(xp):
    """The LU factorisation and solve of the array module."""
    if xp is np:
        return sla.lu_factor, sla.lu_solve
    from cupyx.scipy import linalg as cupy_linalg  # type: ignore

    return cupy_linalg.lu_factor, cupy_linalg.lu_solve


def _memory_budget(xp, limit: float) -> float:
    """Bytes the solve may keep: ``limit``, and on a GPU at most 40 % of the free
    memory."""
    if xp is np:
        return limit
    free, _ = cp.cuda.Device().mem_info
    return min(limit, 0.4 * free)


_MAX_CENTRE_CANDIDATES = 24  # atoms of the smallest class tried for rotation centres
_CHECKPOINT_BYTES = 4e9  # store every elimination block below this size
_MINIMUM_CUTOFF = 4.5  # the default cutoff [1/Å] is at least this ...
_CUTOFF_WAVENUMBERS = 2.0  # ... and this many times 1 / wavelength
_COUPLING_CACHE_BYTES = 2e9  # precompute every slice's coupling matrix below this size


def _transformed_atoms(potential) -> Atoms | None:
    """The atoms of the potential in the frame of its grid, after its ``plane``,
    ``origin`` and ``box``; None for a potential that cannot give them (a built array,
    or one that is not made from atoms alone), which is solved in the full basis."""
    get_atoms = getattr(potential, "get_transformed_atoms", None)
    return None if get_atoms is None else get_atoms()


def _check_potential(potential) -> None:
    """Raise for a potential that the solver would silently get wrong."""
    unit = potential
    while unit is not None:
        atoms = getattr(getattr(unit, "frozen_phonons", None), "atoms", ())
        infinite = isinstance(
            getattr(unit, "integrator", None), ScatteringFactorProjectionIntegrals
        )
        if infinite and len(atoms) > 0:
            raise ValueError(
                "TwoWaySolver needs the potential per unit thickness, but the infinite "
                "projection (the default of Potential) puts the whole potential of an "
                "atom in one slice. Use projection='finite'."
            )
        unit = getattr(unit, "potential_unit", None)
    if tuple(potential.exit_planes) != (len(potential) - 1,):
        raise NotImplementedError(
            "TwoWaySolver gives the waves outside the slab only; use a potential "
            "without exit_planes."
        )


def _is_uniform_in_plane(potential) -> bool:
    """Whether the potential is a built array with one value in every slice, which has
    the symmetry of any structure."""
    if not isinstance(potential, PotentialArray):
        return False
    array = potential.array
    return bool((array == array[:, :1, :1]).all())


def _at_slice_centres(averages):
    """The values at the slice centres of a quantity given by its averages over the
    slices (the first axis), to fourth order in the thickness: the average exceeds the
    value at the centre by 1/24 of the second difference. The ends continue with their
    own value, which leaves a uniform slab unchanged."""
    correction = (averages[1:] - averages[:-1]) / 24
    values = averages.copy()
    values[:-1] -= correction
    values[1:] += correction
    return values


def _candidate_operations():
    """Rotations and mirrors of the point groups of 2, 3, 4 and 6-fold lattices."""
    operations = []
    for degrees in sorted({*range(0, 360, 30), *range(0, 360, 45)}):
        t = np.deg2rad(degrees)
        matrix = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        operations.append((f"rot{degrees:g}", matrix))
    for degrees in sorted({*np.arange(0, 180, 15.0), *np.arange(0, 180, 22.5)}):
        t = np.deg2rad(2 * degrees)
        matrix = np.array([[np.cos(t), np.sin(t)], [np.sin(t), -np.cos(t)]])
        operations.append((f"mir{degrees:g}", matrix))
    return operations


def _atom_classes(atoms: Atoms, tolerance: float):
    """Index arrays of the atoms of one species at one height."""
    z = atoms.positions[:, 2]
    order = np.argsort(z, kind="stable")
    new_height = np.concatenate([[True], np.diff(z[order]) > tolerance])
    height_class = np.empty(len(z), dtype=int)
    height_class[order] = np.cumsum(new_height) - 1
    keys = np.stack([atoms.numbers, height_class], axis=1)
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    return [np.flatnonzero(inverse == i) for i in range(inverse.max() + 1)]


def _maps_onto_itself(new_xy, xy, classes, cell, inverse_cell, tolerance):
    """Whether moving the atoms from xy to new_xy gives the same set (mod the cell)."""
    for members in classes:
        difference = new_xy[members][:, None, :] - xy[members][None, :, :]
        fractional = difference @ inverse_cell
        fractional -= np.round(fractional)
        distance = np.linalg.norm(fractional @ cell, axis=-1)
        if not (distance.min(axis=1) < tolerance).all():
            return False
    return True


def structure_symmetry(atoms: Atoms, tolerance: float = 1e-4):
    """The in-plane symmetry of a slab that a normally incident wave keeps.

    Parameters
    ----------
    atoms : ase.Atoms
        The structure, with an in-plane cell that is orthogonal.
    tolerance : float, optional
        Largest displacement [Å] by which an operation may miss an atom.

    Returns
    -------
    origin : tuple of float
        A point on the axis of the most symmetric point group found [Å].
    operations : list of (str, numpy.ndarray)
        The point operations about the origin (always including the identity).
    translations : list of tuple of float
        Nonzero in-plane translations, as fractions of the cell, that map the structure
        onto itself.
    """
    cell = np.asarray(atoms.cell[:2, :2], dtype=float)
    inverse_cell = np.linalg.inv(cell)
    xy = atoms.positions[:, :2].astype(float)
    classes = _atom_classes(atoms, tolerance)

    # translations: from the first atom of the smallest class to every atom of that
    # class
    smallest = min(classes, key=len)
    translations = []
    for j in smallest[1:]:
        shift = xy[j] - xy[smallest[0]]
        fraction = shift @ inverse_cell
        wrapped = fraction - np.round(fraction)
        if (
            np.linalg.norm(wrapped @ cell) < tolerance
        ):  # a lattice vector: not a new symmetry
            continue
        fraction = fraction - np.floor(fraction)
        if _maps_onto_itself(xy + shift, xy, classes, cell, inverse_cell, tolerance):
            if not any(np.allclose(fraction, t, atol=1e-6) for t in translations):
                translations.append(tuple(fraction))

    # point operations about the best of the candidate axes: the cell origin, one atom
    # of every class, and the centre of every rotation that maps the first atom of the
    # smallest class onto an atom of its class (hexagon and bond centres, for example)
    best_origin, best_operations = (0.0, 0.0), [("rot0", np.eye(2))]
    candidates = [np.zeros(2)] + [xy[members[0]] for members in classes]
    for name, matrix in _candidate_operations():
        if name.startswith("rot") and name != "rot0":
            for j in smallest[:_MAX_CENTRE_CANDIDATES]:
                moved = xy[j] - matrix @ xy[smallest[0]]
                candidates.append(np.linalg.solve(np.eye(2) - matrix, moved))
    unique = []
    for candidate in candidates:
        wrapped = candidate @ inverse_cell
        wrapped = (wrapped - np.floor(wrapped + 1e-9)) @ cell
        if not any(np.linalg.norm(wrapped - u) < 1e-6 for u in unique):
            unique.append(wrapped)
    for origin in unique:
        operations = []
        for name, matrix in _candidate_operations():
            new_xy = (xy - origin) @ matrix.T + origin
            if _maps_onto_itself(new_xy, xy, classes, cell, inverse_cell, tolerance):
                operations.append((name, matrix))
        if len(operations) > len(best_operations):
            best_origin, best_operations = tuple(origin), operations

    return best_origin, best_operations, translations


def structure_glides(
    atoms: Atoms,
    origin,
    operations,
    translations,
    tolerance: float = 1e-4,
):
    """The point operations of the in-plane symmetry that need a translation.

    A glide plane (a mirror with a translation along it, which is not a lattice vector
    or a translation of the structure) or any other operation that maps the structure
    onto itself only together with a translation, about the origin of
    :func:`structure_symmetry`, which finds the operations that need none.

    Returns
    -------
    glides : list of (str, numpy.ndarray, numpy.ndarray)
        The name, the matrix and the translation [Å] of every operation
        ``r -> matrix (r - origin) + origin + translation`` that maps the structure onto
        itself and is not in ``operations``; one for each matrix.
    """
    cell = np.asarray(atoms.cell[:2, :2], dtype=float)
    inverse_cell = np.linalg.inv(cell)
    xy = atoms.positions[:, :2].astype(float)
    classes = _atom_classes(atoms, tolerance)
    smallest = min(classes, key=len)
    origin = np.asarray(origin, dtype=float)
    known = [matrix for _, matrix in operations]
    glides = []
    for name, matrix in _candidate_operations():
        if any(np.allclose(matrix, other, atol=1e-9) for other in known):
            continue
        moved = matrix @ (xy[smallest[0]] - origin) + origin
        for j in smallest:
            translation = xy[j] - moved
            new_xy = (xy - origin) @ matrix.T + origin + translation
            if _maps_onto_itself(new_xy, xy, classes, cell, inverse_cell, tolerance):
                glides.append((name, matrix, translation))
                break
    return glides


class _BeamBasis:
    """The beams of the incident wave and their reduction by symmetry.

    ``shift`` is the in-plane wave vector of the incident wave [1/Å]: the beams are the
    plane waves g + shift of the reciprocal lattice with |g + shift| < cutoff.
    """

    def __init__(
        self,
        gpts,
        sampling,
        cutoff,
        origin,
        operations,
        translations,
        shift=(0.0, 0.0),
    ):
        nx, ny = gpts
        lx, ly = nx * sampling[0], ny * sampling[1]
        ix = np.fft.fftfreq(nx, 1 / nx).round().astype(int)[:, None] * np.ones(
            (1, ny), int
        )
        iy = np.fft.fftfreq(ny, 1 / ny).round().astype(int)[None, :] * np.ones(
            (nx, 1), int
        )
        gx, gy = ix / lx, iy / ly

        lattice = np.ones((nx, ny), bool)
        for tx, ty in translations:
            lattice &= np.abs(np.exp(2j * np.pi * (ix * tx + iy * ty)) - 1) < 1e-9
        keep = lattice & (np.hypot(gx + shift[0], gy + shift[1]) < cutoff)
        self.gpts, self.origin = gpts, origin
        self.indices = np.argwhere(keep)  # (n_beams, 2): the grid indices of the beams
        self.gx, self.gy = gx[keep], gy[keep]
        self.qx, self.qy = self.gx + shift[0], self.gy + shift[1]
        index = {
            (int(a), int(b)): i for i, (a, b) in enumerate(zip(ix[keep], iy[keep]))
        }

        # operations that map every coupling g - h (|g - h| < 2 cutoff) onto the grid
        coupling_range = (lattice & (np.hypot(gx, gy) < 2 * cutoff)).ravel()
        grid_g = np.stack([gx.ravel(), gy.ravel()], axis=1)
        usable = []
        for name, matrix, translation in operations:
            rotated = grid_g @ matrix.T
            ri = np.rint(rotated[:, 0] * lx).astype(int)
            rj = np.rint(rotated[:, 1] * ly).astype(int)
            on_grid = (np.abs(rotated[:, 0] * lx - ri) < 1e-6) & (
                np.abs(rotated[:, 1] * ly - rj) < 1e-6
            )
            inside = (np.abs(ri) <= nx // 2 - 1) & (np.abs(rj) <= ny // 2 - 1)
            if (on_grid & inside)[coupling_range].all():
                usable.append((matrix, np.asarray(translation, dtype=float)))

        # The wave of the symmetric incident wave obeys psi(R r + t) = psi(r) for every
        # operation (R, t), that is phi_h = exp(2 pi i (R h) . t) phi_{R h}: the beams
        # of an orbit carry fixed phases, from the representative (phase 1) over the
        # operations. An orbit that gives two phases to one beam (a systematic absence,
        # for a glide plane) has no symmetric wave in it and is left out.
        orbit = -np.ones(len(self.indices), dtype=int)
        phases = np.zeros(len(self.indices), dtype=complex)
        members = []
        for i in range(len(self.indices)):
            if orbit[i] != -1:
                continue
            found = {i: 1.0 + 0.0j}
            queue, consistent = [i], True
            while queue:
                source = queue.pop()
                g = np.array([self.gx[source], self.gy[source]])
                for matrix, translation in usable:
                    rotated = matrix @ g
                    target = index.get(
                        (int(np.rint(rotated[0] * lx)), int(np.rint(rotated[1] * ly)))
                    )
                    if target is None:
                        continue
                    phase = found[source] * np.exp(-2j * np.pi * rotated @ translation)
                    if target in found:
                        consistent &= abs(found[target] - phase) < 1e-6
                    else:
                        found[target] = phase
                        queue.append(target)
            if consistent:
                for j, phase in found.items():
                    orbit[j] = len(members)
                    phases[j] = phase
                members.append(sorted(found))
            else:
                for j in found:
                    orbit[j] = -2

        self.orbit = orbit
        self.phases = phases
        self.members = members
        self.number_of_orbits = len(members)
        self.representatives = np.array([m[0] for m in members], dtype=int)
        self.sizes = np.array([len(m) for m in members], dtype=float)
        self.reduced = len(usable) > 1 and self.number_of_orbits < len(self.indices)

    def incident_index(self) -> int:
        """The position in the basis of the incident beam, g = 0. It cannot be found by
        its wave number, which other beams share at a Bragg tilt."""
        zero = np.flatnonzero((self.indices == 0).all(axis=1))
        if len(zero) == 0:
            raise ValueError(
                "the incident beam is outside the cutoff: the in-plane wave vector of "
                "the tilt must be smaller than the cutoff."
            )
        return int(self.orbit[zero[0]] if self.reduced else zero[0])

    def coupling_function(self, fourier_coefficients, wave_number, sigma, xp=np):
        """The coupling matrix U_{g - h}(z_n) in the basis of orbits, for slice n,
        an array of the module ``xp``."""
        nx, ny = self.gpts
        u_k = 2 * wave_number * sigma * fourier_coefficients
        di = (self.indices[:, None, 0] - self.indices[None, :, 0]) % nx
        dj = (self.indices[:, None, 1] - self.indices[None, :, 1]) % ny

        if not self.reduced:
            di, dj = xp.asarray(di), xp.asarray(dj)
            return lambda n: u_k[n][di, dj]

        kept = np.flatnonzero(self.orbit >= 0)
        order = kept[np.argsort(self.orbit[kept], kind="stable")]
        starts = np.searchsorted(self.orbit[order], np.arange(self.number_of_orbits))
        column_di = xp.asarray(di[:, self.representatives])
        column_dj = xp.asarray(dj[:, self.representatives])
        real_dtype = np.empty(0, dtype=u_k.dtype).real.dtype
        weights = xp.asarray(
            np.sqrt(self.sizes[None, :] / self.sizes[:, None]).astype(real_dtype)
        )
        phases = np.conj(self.phases[order]).astype(u_k.dtype)

        if xp is np:
            order_indices = order
            conjugate_phases = phases[:, None]

            def orbit_sum(columns):
                return np.add.reduceat(
                    columns[order_indices] * conjugate_phases, starts, axis=0
                )

        else:
            # no reduceat on the GPU: the sum over the members of every orbit is a
            # product with the matrix of the (conjugate) phases of the orbits
            indicator = np.zeros((self.number_of_orbits, len(self.indices)), u_k.dtype)
            indicator[self.orbit[order], order] = phases
            indicator = xp.asarray(indicator)

            def orbit_sum(columns):
                return indicator @ columns

        def coupling(n):
            columns = u_k[n][
                column_di, column_dj
            ]  # U_{g - h0} for every g, h0 = member of O'
            return orbit_sum(columns) * weights

        return coupling


def _numerov_wave_numbers(kz2, h):
    """The longitudinal wave numbers of the Numerov recurrence in vacuum.

    A plane wave of the beam solves the discrete equations only with the wave number
    kappa_n given by cos(kappa_n h) = (1 - 5 c kz2) / (1 + c kz2), c = h^2 / 12, not
    with the exact sqrt(kz2). Using it in the boundary conditions removes the spurious
    reflection of a plane wave at the ends of the slab. Positive imaginary part when
    evanescent.
    """
    c = h**2 / 12
    cosine = (1 - 5 * c * kz2) / (1 + c * kz2)
    propagating = np.abs(cosine) <= 1.0
    with np.errstate(invalid="ignore"):
        phase = np.where(
            propagating,
            np.arccos(np.clip(cosine, -1.0, 1.0)),
            1j * np.arccosh(np.where(cosine > 1.0, cosine, 1.0)),
        )
    return phase / h


def _solve_blocks(coupling, kz2, kappa, h, nz, incident, xp=np, dtype=np.complex128):
    """Solve the Numerov equations for waves incident from below (z < 0) on the slab.

    ``coupling(n)`` is the coupling matrix of slice n (an array of ``xp``), ``kz2`` the
    squared longitudinal wave numbers of the beams in vacuum, ``kappa`` the wave numbers
    of the Numerov recurrence in vacuum (:func:`_numerov_wave_numbers`), ``incident``
    the amplitudes (n_beams,) of the incident beams at z = 0, all of them on the host.
    Returns the amplitudes phi (nz, n_beams), of the complex type ``dtype`` and the
    array module ``xp``, at the slice centres z_n = (n + 1/2) h, in the block-Thomas
    solve with checkpointing.
    """
    lu_factor, lu_solve = _linear_algebra(xp)
    nb = len(kz2)
    identity = xp.eye(nb, dtype=dtype)
    c = h**2 / 12
    outgoing = xp.asarray((np.exp(1j * kappa * h)).astype(dtype))
    base = xp.diag(xp.asarray(kz2.astype(dtype)))

    def operator(n):
        return base if n < 0 or n >= nz else base + coupling(n)

    vacuum_boundary = identity + c * operator(-1)
    rhs = xp.zeros((nz, nb), dtype)
    z0 = h / 2
    incident_at_first = xp.asarray((incident * np.exp(1j * kappa * z0)).astype(dtype))
    entrance = xp.asarray(
        (np.exp(-1j * kappa * h) - np.exp(1j * kappa * h)).astype(dtype)
    )
    rhs[0] = -vacuum_boundary @ (incident_at_first * entrance)

    def blocks(n):
        diagonal = -2 * (identity - 5 * c * operator(n))
        if n == 0 or n == nz - 1:
            diagonal = diagonal + vacuum_boundary * outgoing[None, :]
        upper = identity + c * operator(n + 1) if n < nz - 1 else None
        lower = identity + c * operator(n - 1) if n > 0 else None
        return diagonal, upper, lower

    def eliminate(n, previous):
        diagonal, upper, lower = blocks(n)
        if n > 0:
            diagonal = diagonal - lower @ previous
        factor = lu_factor(diagonal)
        return (
            factor,
            lower,
            (lu_solve(factor, upper) if upper is not None else None),
        )

    itemsize = np.dtype(dtype).itemsize
    full_bytes = nz * nb * nb * itemsize
    stride = (
        nz
        if full_bytes < _memory_budget(xp, _CHECKPOINT_BYTES)
        else int(np.ceil(np.sqrt(nz)))
    )

    forward = xp.empty((nz, nb), dtype)
    stored, checkpoints = {}, {}
    previous = None
    for n in range(nz):
        factor, lower, eliminated = eliminate(n, previous)
        right = rhs[n] - lower @ forward[n - 1] if n > 0 else rhs[n]
        forward[n] = lu_solve(factor, right)
        if stride == nz:
            stored[n] = eliminated
        elif n % stride == 0:
            checkpoints[n] = eliminated
        previous = eliminated

    phi = xp.empty((nz, nb), dtype)
    phi[-1] = forward[-1]
    if stride == nz:
        for n in range(nz - 2, -1, -1):
            phi[n] = forward[n] - stored[n] @ phi[n + 1]
    else:
        for start in sorted(checkpoints, reverse=True):
            end = min(start + stride, nz - 1)
            segment = {start: checkpoints[start]}
            for n in range(start + 1, end):
                segment[n] = eliminate(n, segment[n - 1])[2]
            for n in range(end - 1, start - 1, -1):
                phi[n] = forward[n] - segment[n] @ phi[n + 1]
    return phi


def _check_member(h, sampling, cutoff, tilt, energy, default_cutoff=False):
    """Raise for a member of the ensemble (tilt [mrad], energy [eV]) that the slices or
    the sampling of the potential cannot resolve; it is cheap, so the solver runs it
    for every member before it builds the potential."""
    wavelength = energy2wavelength(energy)
    _check_step(h, 2 * np.pi / wavelength, cutoff)
    tangent = np.tan(np.asarray(tilt, dtype=float) / 1e3)
    in_plane = tangent / (wavelength * np.sqrt(1.0 + np.sum(tangent**2)))
    if 1 / (2 * max(sampling)) < 2 * cutoff + np.hypot(*in_plane):
        default = " (the default for this energy)" if default_cutoff else ""
        raise ValueError(
            f"The potential is sampled too coarsely for cutoff={cutoff:.2f}{default}: "
            f"use a sampling of at most "
            f"{1 / (4 * cutoff + 2 * np.hypot(*in_plane)):.4f} Å or a "
            "lower cutoff."
        )


def _check_step(h, wave_number, cutoff):
    """The Numerov step must resolve the oscillation of the fastest beam and the
    decay of the most evanescent one: the phase error per step grows like
    (kappa h)^6."""
    evanescent = (
        2 * np.pi * np.sqrt(max(cutoff**2 - (wave_number / (2 * np.pi)) ** 2, 0.0))
    )
    largest = max(wave_number, evanescent)
    if largest * h > 0.6:
        raise ValueError(
            f"The slices of {h:.4f} Å are too thick for the Numerov step: the largest "
            f"longitudinal wave number {largest:.1f} rad/Å times the thickness must "
            f"stay below 0.6 (below 0.3 for converged results); use slices of at most "
            f"{0.3 / largest:.4f} Å."
        )
    if largest * h > 0.3:
        warnings.warn(
            f"The slices of {h:.4f} Å are thick for the Numerov step (wave number "
            f"times thickness {largest * h:.2f}); check the convergence by halving the "
            "thickness.",
            stacklevel=3,
        )


@dataclass(frozen=True)
class MeanFreePathAbsorber:
    """An absorbing layer given by an inelastic mean free path: a constant imaginary
    potential ``V_i = 1 / (2 sigma mean_free_path)`` [V] in a range of z, so that the
    intensity of the elastic wave decays as ``exp(-z / mean_free_path)`` there. Pass it
    to :class:`TwoWaySolver` as ``absorber``.

    The imaginary potential depends on the energy through the interaction constant
    sigma, and a mean free path that depends on the energy is a function: in an ensemble
    of energies each member has its own. In the wave equation the absorber adds ``i k /
    mean_free_path`` to the squared longitudinal wave number of every beam in the range,
    to which the interaction constant does not contribute.

    Attributes
    ----------
    mean_free_path : float or callable
        The inelastic mean free path [Å], or a function of the energy [eV] that returns
        it.
    z_range : tuple of float, optional
        The range (z_min, z_max) [Å], measured from the entrance plane of the slab, of
        the slices that absorb: those with their centre in it. By default the whole
        slab.
    """

    mean_free_path: float | Callable[[float], float]
    z_range: tuple[float, float] | None = None

    def __post_init__(self):
        if not callable(self.mean_free_path) and not self.mean_free_path > 0.0:
            raise ValueError("mean_free_path must be positive")
        if self.z_range is not None and not self.z_range[0] < self.z_range[1]:
            raise ValueError("z_range must be (z_min, z_max) with z_min < z_max")

    def _mean_free_path(self, energy: float) -> float:
        value = (
            self.mean_free_path(energy)
            if callable(self.mean_free_path)
            else self.mean_free_path
        )
        if not value > 0.0:
            raise ValueError(f"mean free path {value} Å at {energy} eV is not positive")
        return float(value)

    def slices(self, nz: int, thickness: float) -> np.ndarray:
        """Whether each of the ``nz`` slices of this thickness [Å] absorbs, (nz,)."""
        if self.z_range is None:
            return np.ones(nz, dtype=bool)
        centres = (np.arange(nz) + 0.5) * thickness
        return (centres >= self.z_range[0]) & (centres <= self.z_range[1])

    def imaginary_potential(self, energy: float) -> float:
        """The imaginary potential ``V_i = 1 / (2 sigma mean_free_path)`` [V] at this
        energy [eV]."""
        return 1.0 / (2.0 * energy2sigma(energy) * self._mean_free_path(energy))

    def absorptive_potential(self, potential: BasePotential, energy: float):
        """The absorber of one energy as the ``absorptive_potential`` of
        :meth:`TwoWaySolver.scatter`: a :class:`.PotentialArray` of ``V_i`` times the
        slice thickness in the slices that absorb, on the grid of the potential."""
        thicknesses = np.asarray(potential.slice_thickness, dtype=float)
        gpts = tuple(int(n) for n in potential.gpts)
        mask = self.slices(len(thicknesses), float(thicknesses.mean()))
        array = (
            np.zeros((len(thicknesses),) + gpts)
            + (self.imaginary_potential(energy) * thicknesses * mask)[:, None, None]
        )
        return PotentialArray(
            array, slice_thickness=thicknesses, extent=tuple(potential.extent)
        )


def _with_absorber(coupling, absorber, energy, h, nz, size, xp, dtype):
    """The coupling of the slices with the absorber's ``i k / mean_free_path`` on the
    diagonal in the slices that absorb."""
    if absorber is None:
        return coupling
    wave_number = 2 * np.pi / energy2wavelength(energy)
    damping = np.where(
        absorber.slices(nz, h), 1j * wave_number / absorber._mean_free_path(energy), 0.0
    ).astype(dtype)
    damping = _at_slice_centres(xp.asarray(damping))
    identity = xp.eye(size, dtype=dtype)
    return lambda n: coupling(n) + damping[n] * identity


@dataclass(frozen=True)
class TwoWaySolver:
    """
    Exact two-way solution of the elastic scattering of a plane wave by a periodic slab.

    The solution includes backscattering and the evanescent beams up to the cutoff,
    which at low energies carry most of the reflection (graphene at 200 eV reflects 7 %,
    almost all of it through evanescent beams) and change the transmitted beams by tens
    of percent. The cost grows with the cube of the number of beams: use it for the
    small cells of crystals and 2D materials. A plane wave of any direction is
    supported, with ensembles of tilts and energies (the members are solved one after
    the other), on the CPU and on CUDA devices, in single or double precision, with or
    without absorption.

    The potential must be given on slices of equal thickness, which ``num_slices`` gives
    (``slice_thickness`` fits the slices to the atoms, and they may differ), and consist
    of finite projections (the infinite projection is refused), the slices thin enough
    to resolve the cores (about 0.01 to 0.02 Å; check by halving) and sampled finely
    enough for the cutoff: 1 / (2 sampling) at least 2 cutoff (a sampling of at most
    wavelength / 8 for the default cutoff). The slab must start and end in vacuum. The
    phases of the beams carry the dispersion error of the Numerov step inside the
    material (the part in vacuum is corrected), which falls with the fourth power of the
    step; intensities converge faster.

    Parameters
    ----------
    cutoff : float, optional
        Beams with in-plane frequency below this value [1/Å] are included. Beams above
        1 / wavelength are evanescent. By default the cutoff follows the energy,
        ``max(4.5, 2 / wavelength)``: the propagating beams then converge to about a
        percent of their intensity, because the outermost ones couple to the evanescent
        beams beyond them (graphene at 1 keV, beams up to 0.93 / wavelength: 2.6 %
        from a cutoff of 1.74 / wavelength, 7.6 % from 1.4 / wavelength and 16 % from
        0.95 / wavelength, against a cutoff of 2.1 / wavelength). That is exact but
        expensive: the number of beams grows with the square of the cutoff and the cost
        with its sixth power, and the potential must be sampled at ``wavelength / 8``.
        Pass a smaller value for a cheaper, less converged solution, for example
        ``0.95 / wavelength`` for the propagating beams only.
    symmetry : bool, optional
        Reduce the basis by the translation, point and glide symmetry of the structure,
        found from the atoms of the potential (default True). A tilted wave keeps the
        translations and the point operations that leave its in-plane wave vector
        unchanged. The results agree with the full
        basis to the asymmetry of the sampled potential; a distorted structure is not
        symmetrised. A built :class:`.PotentialArray` carries no atoms and is solved in
        the full basis, like the potentials from a charge density.
    symmetry_tolerance : float, optional
        Largest displacement [Å] by which a symmetry operation may miss an atom (default
        1e-4).
    absorber : MeanFreePathAbsorber, optional
        An absorbing layer from an inelastic mean free path, which adds to the
        absorption of the other two options (default none). Its imaginary potential
        follows the energy of each member of an ensemble of energies.
    absorption : float, optional
        The imaginary part of the potential as a fraction of the real part (default 0,
        no absorption): the solver uses ``V (1 + i absorption)``, so that the
        transmitted and the reflected flux add up to less than 1 by what is absorbed.
        For a different shape of the absorption give ``absorptive_potential`` to
        :meth:`scatter`, which adds to it.
    precision : {"float32", "float64"}, optional
        Precision of the solve (complex64 or complex128). By default it is the
        ``precision`` of the configuration, as for the rest of abTEM. The evanescent
        beams make the blocks ill-conditioned, but in single precision the strong beams
        are still accurate to about 1e-4 (up to 1e-3 for thick specimens of strong
        scatterers at 30 keV, which take thousands of steps) and the reflected wave to
        1e-5; use double precision for a reference.
    """

    cutoff: Optional[float] = None
    symmetry: bool = True
    symmetry_tolerance: float = 1e-4
    precision: str | None = None
    absorption: float = 0.0
    absorber: MeanFreePathAbsorber | None = None

    def __post_init__(self):
        if self.cutoff is not None and self.cutoff <= 0.0:
            raise ValueError("cutoff must be positive")
        if self.absorption < 0.0:
            raise ValueError("absorption must not be negative")
        if self.absorber is not None and not isinstance(
            self.absorber, MeanFreePathAbsorber
        ):
            raise TypeError("absorber must be a MeanFreePathAbsorber")
        if self.precision not in (None, "float32", "float64"):
            raise ValueError(
                "precision must be 'float32', 'float64' or None, "
                f"got {self.precision!r}"
            )

    def _cutoff_for(self, energy: float) -> float:
        """The cutoff [1/Å] at an energy [eV]: the given one, or the converged one."""
        if self.cutoff is not None:
            return self.cutoff
        return max(_MINIMUM_CUTOFF, _CUTOFF_WAVENUMBERS / energy2wavelength(energy))

    def scatter(
        self,
        plane_wave: PlaneWave,
        potential: BasePotential,
        absorptive_potential: BasePotential | None = None,
    ) -> tuple[Waves, Waves]:
        """
        Scatter a plane wave from the slab.

        Parameters
        ----------
        plane_wave : PlaneWave
            The incident wave. Its energy and its tilt, or its ensembles of energies and
            of tilts, are used, and its grid is matched to the potential. A tilted wave
            travels along (tan x, tan y, 1) and, as in multislice, is stored without the
            carrier of its direction: the beam g of the result is the plane wave g +
            k_t, the incident one is g = 0, and the result carries the tilt in its
            metadata.
        potential : BasePotential
            The slab. A :class:`.Potential` or a built :class:`.PotentialArray`, without
            an ensemble axis.
        absorptive_potential : BasePotential, optional
            The imaginary part of the potential, of the same atoms, grid and slices as
            ``potential`` and nowhere negative: the potential of the solver is
            ``V (1 + i absorption) + i V_absorptive``. See also ``absorption``. Its
            symmetry is known from its atoms: with an array that varies in the plane,
            which carries none, the wave is solved in the full basis.

        Returns
        -------
        transmitted, reflected : Waves
            The wave leaving the slab on the far side (after the last slice) and the
            wave leaving on the near side (at the entrance plane), both with the beams
            of the solution and the phase convention of multislice: the vacuum phase
            over the slab's thickness is removed, so an empty slab gives a transmitted
            wave of 1 and no reflected wave.
        """
        from abtem.waves import Waves

        _check_potential(potential)
        if absorptive_potential is not None:
            _check_potential(absorptive_potential)
        if plane_wave.normalize:
            raise NotImplementedError(
                "TwoWaySolver solves for an incident wave of unit amplitude; use a "
                "plane wave with normalize=False."
            )
        waves = plane_wave.match_grid(potential).build(lazy=False)
        if any(
            not (hasattr(axis, "tilt") or isinstance(axis, EnergyAxis))
            for axis in waves.ensemble_axes_metadata
        ):
            raise NotImplementedError(
                "TwoWaySolver supports ensembles of tilts and energies only, not of "
                "other parameters."
            )
        if potential.ensemble_shape:
            raise NotImplementedError(
                "TwoWaySolver does not support ensemble potentials."
            )

        # the total tilt of every member of the ensemble: the base tilt plus the value
        # of each tilt axis, and its energy: that of the energy axis (or the energy of
        # the wave), broadcast over the ensemble axes in their order
        axes = waves.ensemble_axes_metadata
        ensemble_shape = waves.shape[:-2]
        tilts = np.broadcast_to(
            np.asarray(waves.base_tilt, dtype=float), ensemble_shape + (2,)
        ).copy()
        energies = np.full(ensemble_shape, np.nan)
        if waves.energy is not None:
            energies[...] = waves.energy
        for i, axis in enumerate(axes):
            if isinstance(axis, EnergyAxis):
                shape = [1] * len(axes)
                shape[i] = len(axis.values)
                energies = np.broadcast_to(
                    np.asarray(axis.values, dtype=float).reshape(shape), ensemble_shape
                ).copy()
            else:
                values = np.asarray(axis.tilt, dtype=float).reshape(-1, 2)
                shape = [1] * len(axes) + [2]
                shape[i] = len(values)
                tilts += values.reshape(shape)

        thicknesses = np.asarray(potential.slice_thickness, dtype=float)
        h = float(thicknesses.mean())
        if not np.allclose(thicknesses, h, rtol=1e-6):
            raise ValueError(
                "TwoWaySolver needs slices of equal thickness: give the potential "
                "num_slices, because slice_thickness fits the slices to the atoms."
            )
        sampling = tuple(waves._valid_sampling)
        for tilt, energy in zip(tilts.reshape(-1, 2), energies.ravel()):
            _check_member(
                h,
                sampling,
                self._cutoff_for(energy),
                tilt,
                energy,
                self.cutoff is None,
            )

        built = (
            potential
            if isinstance(potential, PotentialArray)
            else potential.build(lazy=False)
        )
        device = built.device
        if device == "mps":
            raise NotImplementedError(
                "TwoWaySolver does not run on Metal (no complex linear algebra); use "
                "the CPU or a CUDA device."
            )
        xp = get_array_module(device)
        precision = self.precision or config.get("precision")
        real_dtype = np.float32 if precision == "float32" else np.float64
        complex_dtype = np.complex64 if precision == "float32" else np.complex128
        projected = xp.asarray(built.array, dtype=real_dtype)
        nz, nx, ny = projected.shape
        imaginary = self.absorption * projected
        if absorptive_potential is not None:
            absorbing = (
                absorptive_potential
                if isinstance(absorptive_potential, PotentialArray)
                else absorptive_potential.build(lazy=False)
            )
            if absorbing.array.shape != projected.shape or not np.allclose(
                absorbing.slice_thickness, thicknesses
            ):
                raise ValueError(
                    "the absorptive potential must have the grid and the slices of the "
                    "potential"
                )
            absorbing_array = xp.asarray(absorbing.array, dtype=real_dtype)
            if absorbing_array.min() < -1e-6 * max(float(absorbing_array.max()), 1e-30):
                raise ValueError("the absorptive potential must not be negative")
            imaginary = imaginary + absorbing_array
        if self.absorption or absorptive_potential is not None:
            projected = projected + 1j * imaginary

        origin, all_operations, translations = (
            (0.0, 0.0),
            [("rot0", np.eye(2), np.zeros(2))],
            [],
        )
        if self.symmetry:
            atoms = _transformed_atoms(potential)
            other = _transformed_atoms(absorptive_potential)
            if (
                atoms is not None
                and other is not None
                and (
                    len(atoms) != len(other)
                    or not np.array_equal(atoms.numbers, other.numbers)
                    or not np.allclose(atoms.positions, other.positions, atol=1e-6)
                )
            ):
                raise ValueError(
                    "the absorptive potential must be of the same atoms as the "
                    "potential"
                )
            if (
                absorptive_potential is not None
                and other is None
                and not _is_uniform_in_plane(absorptive_potential)
            ):
                atoms = None  # its symmetry is unknown: solve in the full basis
            if atoms is not None and len(atoms) > 0:
                origin, point_operations, translations = structure_symmetry(
                    atoms, self.symmetry_tolerance
                )
                all_operations = [
                    (name, matrix, np.zeros(2)) for name, matrix in point_operations
                ] + structure_glides(
                    atoms,
                    origin,
                    point_operations,
                    translations,
                    self.symmetry_tolerance,
                )

        # the potential's Fourier coefficients, with the origin moved onto the symmetry
        # axis
        fx = np.fft.fftfreq(nx, sampling[0])[:, None]
        fy = np.fft.fftfreq(ny, sampling[1])[None, :]
        shift = np.exp(2j * np.pi * (fx * origin[0] + fy * origin[1]))
        fourier = xp.fft.fft2(_at_slice_centres(projected / h), axes=(1, 2)) / (nx * ny)
        fourier = (fourier * xp.asarray(shift.astype(complex_dtype))[None]).astype(
            complex_dtype
        )

        def solve(tilt, energy):
            """The transmitted and the reflected wave [arrays of the grid, on the host]
            of the wave of this tilt [mrad] and energy [eV]."""
            wavelength = energy2wavelength(energy)
            wave_number = 2 * np.pi / wavelength
            sigma = energy2sigma(energy)
            cutoff = self._cutoff_for(energy)

            # The incident wave travels along (tan x, tan y, 1), and is stored without
            # its carrier exp(2 pi i (k_t . r + k_zt z)), as multislice does: the stored
            # beam g is the plane wave g + k_t, and the incident one is g = 0.
            tangent = np.tan(np.asarray(tilt, dtype=float) / 1e3)
            norm = np.sqrt(1.0 + np.sum(tangent**2))
            in_plane = tuple(tangent / (wavelength * norm))  # k_t [1/Å]
            incident_kz = 2 * np.pi / (wavelength * norm)

            # a tilted wave is invariant under the translations and under the point
            # operations that leave its in-plane wave vector unchanged, the mirror along
            # its direction, for example
            operations = [
                (name, matrix, translation)
                for name, matrix, translation in all_operations
                if np.allclose(matrix @ np.array(in_plane), in_plane, atol=1e-6)
            ]
            basis = _BeamBasis(
                (nx, ny),
                sampling,
                cutoff,
                origin,
                operations,
                translations,
                shift=in_plane,
            )
            coupling = basis.coupling_function(fourier, wave_number, sigma, xp)
            itemsize = np.dtype(complex_dtype).itemsize
            if nz * basis.number_of_orbits**2 * itemsize < _memory_budget(
                xp, _COUPLING_CACHE_BYTES
            ):
                cache = xp.stack([coupling(n) for n in range(nz)])
                coupling = lambda n: cache[n]  # noqa: E731

            qx, qy = basis.qx, basis.qy
            if basis.reduced:
                qx, qy = qx[basis.representatives], qy[basis.representatives]
            kz2 = wave_number**2 - 4 * np.pi**2 * (qx**2 + qy**2)
            exact = np.sqrt(kz2.astype(np.complex128))
            kappa = _numerov_wave_numbers(kz2, h)
            coupling = _with_absorber(
                coupling, self.absorber, energy, h, nz, len(kz2), xp, complex_dtype
            )
            incident = np.zeros(len(kz2), np.complex128)
            incident[basis.incident_index()] = 1.0

            phi = asnumpy(
                _solve_blocks(coupling, kz2, kappa, h, nz, incident, xp, complex_dtype)
            ).astype(np.complex128)
            half = np.exp(1j * kappa * h / 2)
            reflected = (phi[0] - incident * half) * half  # at the entrance plane z = 0
            # The vacuum phase is removed with the exact wave number of the incident
            # beam, and each beam's Numerov dispersion over the slab's thickness with it
            # (exact in the vacuum parts of the slab, very nearly so in the rest).
            thickness = nz * h
            dispersion = np.where(
                np.abs(exact.imag) < 1e-12,
                np.exp(-1j * (kappa - exact) * thickness),
                1.0,
            )
            vacuum_phase = np.exp(-1j * incident_kz * thickness)
            transmitted = phi[-1] * half * dispersion * vacuum_phase

            def to_array(amplitudes):
                """Real-space wave from per-orbit (or per-beam) amplitudes."""
                if basis.reduced:
                    beam_amplitudes = np.zeros(len(basis.indices), np.complex128)
                    for o, members in enumerate(basis.members):
                        beam_amplitudes[members] = (
                            amplitudes[o]
                            * basis.phases[members]
                            / np.sqrt(len(members))
                        )
                else:
                    beam_amplitudes = amplitudes
                beam_amplitudes = beam_amplitudes * np.exp(
                    -2j * np.pi * (basis.gx * origin[0] + basis.gy * origin[1])
                )
                spectrum = np.zeros((nx, ny), np.complex128)
                spectrum[basis.indices[:, 0], basis.indices[:, 1]] = beam_amplitudes
                return np.fft.ifft2(spectrum) * (nx * ny)

            return to_array(transmitted), to_array(reflected)

        results = [
            solve(tilt, energy)
            for tilt, energy in zip(tilts.reshape(-1, 2), energies.ravel())
        ]
        module = get_array_module(waves.device)

        def to_waves(index):
            array = np.stack([result[index] for result in results]).reshape(
                ensemble_shape + (nx, ny)
            )
            array = module.asarray(array.astype(waves.array.dtype))
            return Waves(array, **waves._copy_kwargs(exclude=("array",)))

        return to_waves(0), to_waves(1)
