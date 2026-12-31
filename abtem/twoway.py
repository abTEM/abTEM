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
truncations are the beam set and the z step. For a normally incident wave the basis is
reduced to the beams that couple to it: the reciprocal lattice of the structure's
primitive translations, and one combination per orbit of its point symmetries (see
:func:`structure_symmetry`).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import numpy as np
import scipy.linalg as sla

from abtem.core.backend import asnumpy
from abtem.core.energy import energy2sigma, energy2wavelength
from abtem.integrals import ScatteringFactorProjectionIntegrals
from abtem.potentials.iam import PotentialArray
from abtem.tilt import _get_tilt_axes

if TYPE_CHECKING:
    from ase import Atoms

    from abtem.potentials.iam import BasePotential
    from abtem.waves import PlaneWave, Waves

# The block solve needs double precision whatever abtem.config["precision"] is: the
# evanescent beams make the blocks ill-conditioned in single precision.
_COMPLEX = np.complex128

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


class _BeamBasis:
    """The beams of a normally incident wave and their reduction by symmetry."""

    def __init__(self, gpts, sampling, cutoff, origin, operations, translations):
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
        keep = lattice & (np.hypot(gx, gy) < cutoff)
        self.gpts, self.origin = gpts, origin
        self.indices = np.argwhere(keep)  # (n_beams, 2): the grid indices of the beams
        self.gx, self.gy = gx[keep], gy[keep]
        index = {
            (int(a), int(b)): i for i, (a, b) in enumerate(zip(ix[keep], iy[keep]))
        }

        # operations that map every coupling g - h (|g - h| < 2 cutoff) onto the grid
        coupling_range = (lattice & (np.hypot(gx, gy) < 2 * cutoff)).ravel()
        grid_g = np.stack([gx.ravel(), gy.ravel()], axis=1)
        usable = []
        for name, matrix in operations:
            rotated = grid_g @ matrix.T
            ri = np.rint(rotated[:, 0] * lx).astype(int)
            rj = np.rint(rotated[:, 1] * ly).astype(int)
            on_grid = (np.abs(rotated[:, 0] * lx - ri) < 1e-6) & (
                np.abs(rotated[:, 1] * ly - rj) < 1e-6
            )
            inside = (np.abs(ri) <= nx // 2 - 1) & (np.abs(rj) <= ny // 2 - 1)
            if (on_grid & inside)[coupling_range].all():
                usable.append(matrix)

        orbit = -np.ones(len(self.indices), dtype=int)
        members = []
        for i in range(len(self.indices)):
            if orbit[i] >= 0:
                continue
            orbit_members = {i}
            for matrix in usable:
                rotated = matrix @ np.array([self.gx[i], self.gy[i]])
                j = index.get(
                    (int(np.rint(rotated[0] * lx)), int(np.rint(rotated[1] * ly)))
                )
                if j is not None:
                    orbit_members.add(j)
            for j in orbit_members:
                orbit[j] = len(members)
            members.append(sorted(orbit_members))

        self.orbit = orbit
        self.members = members
        self.number_of_orbits = len(members)
        self.representatives = np.array([m[0] for m in members])
        self.sizes = np.array([len(m) for m in members], dtype=float)
        self.reduced = len(usable) > 1 and self.number_of_orbits < len(self.indices)

    def coupling_function(self, fourier_coefficients, wave_number, sigma):
        """The coupling matrix U_{g - h}(z_n) in the basis of orbits, for slice n."""
        nx, ny = self.gpts
        u_k = 2 * wave_number * sigma * fourier_coefficients
        di = (self.indices[:, None, 0] - self.indices[None, :, 0]) % nx
        dj = (self.indices[:, None, 1] - self.indices[None, :, 1]) % ny

        if not self.reduced:
            return lambda n: u_k[n][di, dj]

        order = np.argsort(self.orbit, kind="stable")
        starts = np.searchsorted(self.orbit[order], np.arange(self.number_of_orbits))
        column_di, column_dj = di[:, self.representatives], dj[:, self.representatives]
        weights = np.sqrt(self.sizes[None, :] / self.sizes[:, None])

        def coupling(n):
            columns = u_k[n][
                column_di, column_dj
            ]  # U_{g - h0} for every g, h0 = member of O'
            return np.add.reduceat(columns[order], starts, axis=0) * weights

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


def _solve_blocks(coupling, kz2, kappa, h, nz, incident):
    """Solve the Numerov equations for waves incident from below (z < 0) on the slab.

    ``coupling(n)`` is the coupling matrix of slice n, ``kz2`` the squared longitudinal
    wave numbers of the beams in vacuum, ``kappa`` the wave numbers of the Numerov
    recurrence in vacuum (:func:`_numerov_wave_numbers`), ``incident`` the amplitudes
    (n_beams,) of the incident beams at z = 0. Returns the amplitudes phi (nz, n_beams)
    at the slice centres z_n = (n + 1/2) h, in the block-Thomas solve with
    checkpointing.
    """
    nb = len(kz2)
    identity = np.eye(nb, dtype=_COMPLEX)
    c = h**2 / 12
    outgoing = np.exp(1j * kappa * h)

    def operator(n):
        base = np.diag(kz2).astype(_COMPLEX)
        return base if n < 0 or n >= nz else base + coupling(n)

    vacuum_boundary = identity + c * operator(-1)
    rhs = np.zeros((nz, nb), _COMPLEX)
    z0 = h / 2
    incident_at_first = incident * np.exp(1j * kappa * z0)
    rhs[0] = -vacuum_boundary @ (
        incident_at_first * (np.exp(-1j * kappa * h) - outgoing)
    )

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
        factor = sla.lu_factor(diagonal)
        return (
            factor,
            lower,
            (sla.lu_solve(factor, upper) if upper is not None else None),
        )

    full_bytes = nz * nb * nb * 16
    stride = nz if full_bytes < _CHECKPOINT_BYTES else int(np.ceil(np.sqrt(nz)))

    forward = np.empty((nz, nb), _COMPLEX)
    stored, checkpoints = {}, {}
    previous = None
    for n in range(nz):
        factor, lower, eliminated = eliminate(n, previous)
        right = rhs[n] - lower @ forward[n - 1] if n > 0 else rhs[n]
        forward[n] = sla.lu_solve(factor, right)
        if stride == nz:
            stored[n] = eliminated
        elif n % stride == 0:
            checkpoints[n] = eliminated
        previous = eliminated

    phi = np.empty((nz, nb), _COMPLEX)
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
class TwoWaySolver:
    """
    Exact two-way solution of the elastic scattering of a plane wave by a periodic slab.

    The solution includes backscattering and the evanescent beams up to the cutoff,
    which at low energies carry most of the reflection (graphene at 200 eV reflects 7 %,
    almost all of it through evanescent beams) and change the transmitted beams by tens
    of percent. The cost grows with the cube of the number of beams: use it for the
    small cells of crystals and 2D materials. A normally incident plane wave is
    supported, on the CPU, without absorption.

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
        Reduce the basis by the translation and point symmetry of the structure, found
        from the atoms of the potential (default True). The results agree with the full
        basis to the asymmetry of the sampled potential; a distorted structure is not
        symmetrised. A built :class:`.PotentialArray` carries no atoms and is solved in
        the full basis, like the potentials from a charge density.
    symmetry_tolerance : float, optional
        Largest displacement [Å] by which a symmetry operation may miss an atom (default
        1e-4).
    """

    cutoff: Optional[float] = None
    symmetry: bool = True
    symmetry_tolerance: float = 1e-4

    def __post_init__(self):
        if self.cutoff is not None and self.cutoff <= 0.0:
            raise ValueError("cutoff must be positive")

    def _cutoff_for(self, energy: float) -> float:
        """The cutoff [1/Å] at an energy [eV]: the given one, or the converged one."""
        if self.cutoff is not None:
            return self.cutoff
        return max(_MINIMUM_CUTOFF, _CUTOFF_WAVENUMBERS / energy2wavelength(energy))

    def scatter(
        self, plane_wave: PlaneWave, potential: BasePotential
    ) -> tuple[Waves, Waves]:
        """
        Scatter a normally incident plane wave from the slab.

        Parameters
        ----------
        plane_wave : PlaneWave
            The incident wave. Its energy is used, and its grid is matched to the
            potential.
        potential : BasePotential
            The slab. A :class:`.Potential` or a built :class:`.PotentialArray`, without
            an ensemble axis.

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
        if plane_wave.normalize:
            raise NotImplementedError(
                "TwoWaySolver solves for an incident wave of unit amplitude; use a "
                "plane wave with normalize=False."
            )
        waves = plane_wave.match_grid(potential).build(lazy=False)
        if waves.base_tilt != (0.0, 0.0) or _get_tilt_axes(waves):
            raise NotImplementedError("TwoWaySolver supports normal incidence only.")
        if potential.ensemble_shape:
            raise NotImplementedError(
                "TwoWaySolver does not support ensemble potentials."
            )

        energy = waves._valid_energy
        wavelength = energy2wavelength(energy)
        cutoff = self._cutoff_for(energy)
        built = (
            potential
            if isinstance(potential, PotentialArray)
            else potential.build(lazy=False)
        )
        thicknesses = np.asarray(built.slice_thickness, dtype=float)
        h = float(thicknesses.mean())
        if not np.allclose(thicknesses, h, rtol=1e-6):
            raise ValueError(
                "TwoWaySolver needs slices of equal thickness: give the potential "
                "num_slices, because slice_thickness fits the slices to the atoms."
            )
        projected = np.asarray(asnumpy(built.array), dtype=np.float64)
        nz, nx, ny = projected.shape
        sampling = tuple(waves._valid_sampling)
        if 1 / (2 * max(sampling)) < 2 * cutoff:
            default = "" if self.cutoff else " (the default for this energy)"
            raise ValueError(
                f"The potential is sampled too coarsely for cutoff={cutoff:.2f}"
                f"{default}: use a sampling of at most {1 / (4 * cutoff):.4f} Å or a "
                "lower cutoff."
            )

        origin, operations, translations = (0.0, 0.0), [("rot0", np.eye(2))], []
        if self.symmetry:
            atoms = _transformed_atoms(potential)
            if atoms is not None and len(atoms) > 0:
                origin, operations, translations = structure_symmetry(
                    atoms, self.symmetry_tolerance
                )

        wave_number = 2 * np.pi / wavelength
        sigma = energy2sigma(energy)
        _check_step(h, wave_number, cutoff)
        basis = _BeamBasis((nx, ny), sampling, cutoff, origin, operations, translations)

        # the potential's Fourier coefficients, with the origin moved onto the symmetry
        # axis
        fx = np.fft.fftfreq(nx, sampling[0])[:, None]
        fy = np.fft.fftfreq(ny, sampling[1])[None, :]
        shift = np.exp(2j * np.pi * (fx * origin[0] + fy * origin[1]))
        point_values = _at_slice_centres(projected / h)
        fourier = np.fft.fft2(point_values, axes=(1, 2)) / (nx * ny) * shift[None]
        coupling = basis.coupling_function(fourier, wave_number, sigma)
        if nz * basis.number_of_orbits**2 * 16 < _COUPLING_CACHE_BYTES:
            cache = np.stack([coupling(n) for n in range(nz)])
            coupling = lambda n: cache[n]  # noqa: E731

        gx, gy = basis.gx[basis.representatives], basis.gy[basis.representatives]
        if basis.reduced:
            kz2 = wave_number**2 - 4 * np.pi**2 * (gx**2 + gy**2)
        else:
            kz2 = wave_number**2 - 4 * np.pi**2 * (basis.gx**2 + basis.gy**2)
        exact = np.sqrt(kz2.astype(_COMPLEX))
        kappa = _numerov_wave_numbers(kz2, h)
        incident = np.zeros(len(kz2), _COMPLEX)
        incident[int(np.argmin(np.abs(exact - wave_number)))] = 1.0

        phi = _solve_blocks(coupling, kz2, kappa, h, nz, incident)
        half = np.exp(1j * kappa * h / 2)
        reflected = (phi[0] - incident * half) * half  # at the entrance plane z = 0
        # The vacuum phase is removed with the exact wave number of the incident beam,
        # and each beam's Numerov dispersion over the slab's thickness with it (exact in
        # the vacuum parts of the slab, very nearly so in the rest).
        thickness = nz * h
        dispersion = np.where(
            np.abs(exact.imag) < 1e-12, np.exp(-1j * (kappa - exact) * thickness), 1.0
        )
        vacuum_phase = np.exp(-1j * wave_number * thickness)
        transmitted = phi[-1] * half * dispersion * vacuum_phase

        def to_waves(amplitudes):
            """Real-space wave from per-orbit (or per-beam) amplitudes."""
            if basis.reduced:
                beam_amplitudes = np.zeros(len(basis.indices), _COMPLEX)
                for o, members in enumerate(basis.members):
                    beam_amplitudes[members] = amplitudes[o] / np.sqrt(len(members))
            else:
                beam_amplitudes = amplitudes
            beam_amplitudes = beam_amplitudes * np.exp(
                -2j * np.pi * (basis.gx * origin[0] + basis.gy * origin[1])
            )
            spectrum = np.zeros((nx, ny), _COMPLEX)
            spectrum[basis.indices[:, 0], basis.indices[:, 1]] = beam_amplitudes
            array = np.fft.ifft2(spectrum) * (nx * ny)
            array = array.astype(waves.array.dtype)
            return Waves(array, **waves._copy_kwargs(exclude=("array",)))

        return to_waves(transmitted), to_waves(reflected)
