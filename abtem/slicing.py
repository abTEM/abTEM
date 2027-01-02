"""Module for slicing atoms for the multislice algorithm."""

from __future__ import annotations

import itertools
from abc import abstractmethod
from typing import Any, Iterable, Optional, Sequence, TypeGuard, cast

import numpy as np
from ase import Atoms

from abtem.atoms import (
    is_cell_orthogonal,
    wrap_and_snap_atoms,
)
from abtem.core.utils import (
    EqualityMixin,
    label_to_index,
    safe_ceiling_int,
)

# How far outside the cell along z [Å] an atom given to a non-periodic potential
# with the infinite projection is kept in its face slice; further out it is
# folded onto its image in the cell, with a warning when the potential is made.
# A thermal displacement is a few times its standard deviation, which rarely
# exceeds 0.25 Å, so this is about 8 sigma: no frozen phonon reaches it, but a
# misplaced atom or a wrong cell height does.
FACE_SLICE_WARNING_DISTANCE = 2.0

# How far [Å] the atomic planes of a periodic crystal are kept from the cell faces
# when the slicing translates the atoms along z (see `commensurate_slicing`), as far as
# the planes allow: about five standard deviations of a thermal displacement of 0.1 Å,
# so that frozen phonons do not displace an atom out of the cell and wrap it to the
# other end.
FACE_CLEARANCE = 0.5


def crystal_slice_thicknesses(atoms: Atoms, tolerance: float = 0.2) -> np.ndarray:
    """
    Calculates slice thicknesses to match the spacing between the crystal planes of a
    given collection of atoms.

    Parameters
    ----------
    atoms: Atoms
        The atoms to be sliced. Must have an orthogonal cell.
    tolerance : float, optional
        The tolerance between atomic positions in the z-direction

    Returns
    -------

    """
    z = atoms.positions[:, 2]
    z = np.insert(z, [0, -1], [0.0, atoms.cell[2, 2]])

    unique = (np.unique(np.floor(z / tolerance).astype(int)) + 0.5) * tolerance
    slice_positions = np.sort(unique)
    slice_thickness = np.diff(slice_positions)

    assert np.isclose(np.sum(slice_thickness), atoms.cell[2, 2])
    return slice_thickness


def commensurate_slice_thickness(
    atoms: Atoms,
    target_thickness: float = 1.0,
    tolerance: float = 0.2,
) -> tuple[float, ...]:
    """
    Find slice thicknesses commensurate with the crystal planes, no thicker than a
    target thickness.

    Atoms whose z-positions agree within `tolerance` form a plane. A plane lies
    inside its slice, not on a slice limit (the cell faces are the exception: a plane
    on a face is cut by it). A slice limit on an atom splits the atom between two
    slices, which smears its potential along z when the projection is finite and, under
    frozen phonons, hands a random part of each plane to either neighbour. Adjacent
    slices are then merged as long as the merged slice stays within
    `target_thickness`, and no slice is thicker than the target. Planes on a lattice
    along z (as in a crystal) get equal slices, which also makes the free-space
    propagator, cached on the thickness, be computed about three times and not once
    per slice: the lattice step, divided into the fewest equal parts that fit the
    target when it is wider, is the base step, a slice is as many whole base steps as
    fit the target, and the limits lie half a base step off the lattice. Only the
    two slices at the cell faces differ. Other planes get the part of the cell closest
    to them, with limits midway between planes; where they are further apart than the
    target, each plane gets a slice centered on it and the empty gaps are split into
    the fewest equal slices that fit.

    Translation-equivalent atoms sit identically in their slices, which is what
    makes the slicing commensurate, except at the cell faces, which cut a plane that
    sits on them. `commensurate_slicing` moves such a plane off the face.

    Parameters
    ----------
    atoms : Atoms
        The atoms to be sliced. Must have an orthogonal cell.
    target_thickness : float
        Largest slice thickness [Å].
    tolerance : float
        Tolerance for identifying distinct crystal planes [Å].

    Returns
    -------
    tuple of float
        Commensurate slice thicknesses.
    """
    cell_z = float(atoms.cell[2, 2])
    planes = _planes(atoms.positions[:, 2], cell_z, tolerance)
    return _thicknesses(planes, cell_z, target_thickness)


def commensurate_slicing(
    atoms: Atoms,
    target_thickness: float = 1.0,
    tolerance: float = 0.2,
) -> tuple[tuple[float, ...], float]:
    """
    Find slice thicknesses commensurate with the crystal planes, and the translation
    along z of the atoms that gives every plane a full slice.

    A cell face that cuts a slice short puts an atomic plane in a short slice: the
    multislice step transmits a slice at its entrance, so that plane acts closer to
    the next than their spacing (every ASE ``bulk`` crystal has a plane on the
    entrance face), and under frozen phonons the atoms displaced out of the cell are
    wrapped to the other end, a whole cell too deep. The atoms are translated along z,
    and wrapped, so that no plane is in such a slice. This is the one description of
    the rule; the other docstrings refer to it.

    - Planes on a lattice (step ``d``, base step ``s``, see
      `commensurate_slice_thickness`) go to the middle of a base step, which makes the
      slices at the faces whole. Of the ``d / s`` centres in the first lattice step
      (the plane stays the first plane, and the specimen is the one given), the
      allowed ones are at least ``FACE_CLEARANCE`` (0.5 Å, or ``s / 2`` if that is
      more) from the faces, or the farthest from them where none is, which is
      ``d / 4`` when ``d / s = 2`` (Si at 1 Å slices is 0.34 Å from a face, and a
      displacement of that size wraps an atom). Of those the centre is taken that
      puts the crystal nearest to the depth it was built at: it then acts
      ``s / 2 - z_shift`` early (the transmission is at the entrance of a slice). That
      is at most a base step where the nearest centre is allowed, and nothing for a
      plane on the face when the first centre is. Where the clearance excludes the
      nearest centres it is up to ``FACE_CLEARANCE`` plus two base steps: a plane on
      the face acts 0.45 Å late at 0.5 Å and 0.25 Å slices of Si.
    - Other planes (a slab with vacuum) are moved the least that puts the first
      plane at least half a slice and ``FACE_CLEARANCE`` from the entrance face, and
      the last plane as far from the exit face, so a slab that is not near a face
      stays where it is. The distance is at most half the gap across the face, which
      is all there is when the planes are closer than that.
    - Planes within the tolerance of a lattice that is only partly occupied count as
      on it, and follow the lattice rule: the planes of wurtzite GaN (0, 0.644, 2.595
      and 3.239 Å) are on a lattice of step 0.649 Å, so at 0.5 Å slices they are
      0.162 Å from the entrance face (``d / 4``), although the gap across the face
      (1.95 Å) would allow 0.5 Å, and a displacement of 0.1 Å wraps 4.5 % of the
      atoms of the face plane.

    A single plane (a monolayer) is a lattice of step ``d`` the height of the cell,
    and is moved to the middle of a slice: by at most ``s / 2`` when the clearance
    allows the first centre, and by more where it needs a centre further in (graphene
    on the face moves 0.75 Å at 0.5 Å slices).

    Parameters
    ----------
    atoms : Atoms
        The atoms to be sliced, which must be periodic along z. Must have an
        orthogonal cell.
    target_thickness : float
        Largest slice thickness [Å].
    tolerance : float
        Tolerance for identifying distinct crystal planes [Å].

    Returns
    -------
    slice_thickness : tuple of float
        Slice thicknesses [Å] of the atoms translated by `z_shift`. They sum to the
        height of the cell.
    z_shift : float
        The translation of the atoms along z [Å], to be applied before slicing and
        followed by a wrap into the cell. Zero when no plane is cut by a cell face.
    """
    cell_z = float(atoms.cell[2, 2])
    z = atoms.positions[:, 2]
    planes = _planes(z, cell_z, tolerance)
    z_shift = _frame_shift(planes, cell_z, target_thickness)
    if z_shift != 0.0:
        planes = _planes(z + z_shift, cell_z, tolerance)
    return _thicknesses(planes, cell_z, target_thickness), z_shift


def _planes(z: np.ndarray, cell_z: float, tolerance: float) -> np.ndarray:
    """The sorted heights of the atomic planes in a cell of height `cell_z` that is
    periodic along z."""
    z = z % cell_z

    # Wrap values within tolerance below cell_z to just below 0 before
    # deduplicating, so planes near the periodic boundary merge with planes near 0
    # instead of being treated as distinct (and never land exactly on a limit).
    # Identify planes by sorted-neighbor distance (as in
    # commensurate_gpts) rather than rounding to a fixed tolerance-wide grid
    # anchored at 0: fixed-grid rounding can split two atoms much closer
    # together than `tolerance` into different bins when they straddle a bin
    # edge, or merge genuinely distinct planes that land in the same bin.
    z[z > cell_z - tolerance] -= cell_z
    z = np.sort(z)
    new_plane = np.concatenate([[True], np.diff(z) > tolerance])[: len(z)]
    labels = np.cumsum(new_plane) - 1
    planes = np.bincount(labels, weights=z) / np.bincount(labels)
    return planes


def _thicknesses(
    planes: np.ndarray, cell_z: float, target_thickness: float
) -> tuple[float, ...]:
    """The slice thicknesses for atomic planes in a cell that is periodic along z."""
    pieces = _lattice_pieces(planes, cell_z, target_thickness)
    if pieces is None:
        pieces = _plane_pieces(planes, cell_z, target_thickness)

    # Merge neighbouring pieces while the merged slice fits the target. Greedy
    # merging in order gives the fewest slices of any partition into contiguous
    # slices no thicker than the target. The relative tolerance keeps pieces that
    # tile the target exactly (up to rounding) in one slice.
    limit = target_thickness * (1.0 + 1e-9)
    merged = []
    acc = 0.0
    for t in pieces:
        if acc > 0 and acc + t > limit:
            merged.append(acc)
            acc = t
        else:
            acc += t
    if acc > 0:
        merged.append(acc)

    # Equal slices must be bit-identical: the free-space propagator is cached on the
    # slice thickness, and thicknesses that differ in the last bit recompute it.
    result = tuple(round(float(t), 12) for t in merged)
    assert np.isclose(sum(result), cell_z)
    return result


def _lattice_steps(
    planes: np.ndarray, cell_z: float, target_thickness: float
) -> tuple[float, float, float] | None:
    """
    The lattice step d, the base step s and the slice width of planes that lie on a
    lattice along z, or None when they do not.

    With a lattice step d between planes, the base step is s = d if d fits the target
    and else d divided into the fewest equal parts that fit. The slice width is as
    many whole base steps as fit the target.
    """
    if len(planes) == 0:
        return None
    n_periods = _plane_lattice_periods(planes, cell_z)
    if n_periods is None:
        return None
    d = cell_z / n_periods

    # The planes must sit on the lattice, not just have lattice-like spacings.
    offsets = (planes - planes[0]) / d
    if np.any(np.abs(offsets - np.round(offsets)) > 0.1):
        return None

    limit = target_thickness * (1.0 + 1e-9)
    q = 1 if d <= limit else safe_ceiling_int(d / target_thickness)
    s = d / q
    m = max(1, int(limit // s))
    return d, s, m * s


def _frame_shift(planes: np.ndarray, cell_z: float, target_thickness: float) -> float:
    """The translation along z [Å] of the planes of a crystal that is periodic along z
    that leaves no plane in a slice that a cell face cuts short; the rule is described
    in `commensurate_slicing`."""
    if len(planes) == 0:
        return 0.0

    steps = _lattice_steps(planes, cell_z, target_thickness)
    if steps is not None:
        return _lattice_frame_shift(float(planes[0]), *steps[:2])

    # The planes as they are in the cell (`_planes` puts those just below the exit face
    # just below the entrance face), the gap from the last across the cell face to the
    # image of the first, and how far the first is from the entrance face.
    z = np.sort(planes % cell_z)
    first = float(z[0])
    gap = cell_z - float(z[-1]) + first
    clearance = min(max(min(target_thickness, gap) / 2, FACE_CLEARANCE), gap / 2)
    return _snap(min(max(first, clearance), gap - clearance) - first)


def _lattice_frame_shift(first: float, d: float, s: float) -> float:
    """The translation of planes at `first` + j d, a lattice of step d and base step s,
    into the middle of a base step; see `commensurate_slicing`."""
    q = int(round(d / s))
    offset = first % d
    if d - offset < 1e-9:
        # A plane within rounding of the exit face is on the entrance face.
        offset = 0.0
    # The centres in the first lattice step, with no wrap across a face: the lowest
    # plane stays the lowest, so the crystal keeps its termination.
    centres = (np.arange(q) + 0.5) * s
    clearances = np.minimum(centres, d - centres)
    required = min(max(s / 2, FACE_CLEARANCE), d / 2)
    allowed = clearances >= min(required, clearances.max()) - 1e-9
    # How early the crystal then acts: s / 2 for the transmission at the entrance of
    # a slice, less the depth the plane is moved by. Ties are by the lowest centre
    # (rounded, as the tied values differ in the last bit).
    early = np.round(np.abs(offset + s / 2 - centres), 9)
    early = np.where(allowed, early, np.inf)
    return _snap(float(centres[int(np.argmin(early))]) - offset)


def _snap(shift: float) -> float:
    """`shift`, or exactly zero when it is below rounding."""
    return shift if abs(shift) > 1e-9 else 0.0


def _lattice_pieces(
    planes: np.ndarray, cell_z: float, target_thickness: float
) -> list[float] | None:
    """
    Thicknesses of the pieces the cell is cut into when the planes lie on a lattice
    along z, or None when they do not.

    With a lattice step d between planes, the base step is s = d if d fits the target
    and else d divided into the fewest equal parts that fit. Every slice is as many
    whole base steps as fit the target, and the slice limits lie half a base step off
    the lattice, so every limit is at least s / 2 from every plane and all slices but
    the two at the cell faces have the same thickness, bit for bit.
    """
    steps = _lattice_steps(planes, cell_z, target_thickness)
    if steps is None:
        return None
    _, s, width = steps

    # First limit: half a base step off the lattice, within the first base step.
    first = (planes[0] + s / 2) % s
    if first < 1e-9 or s - first < 1e-9:
        first = 0.0
    count = int((cell_z - first) / width + 1e-9)
    rest = cell_z - first - count * width
    if rest < 1e-9:
        rest = 0.0

    pieces = [first] if first > 0 else []
    pieces += [width] * count
    if rest > 0:
        pieces.append(rest)
    return pieces


def _plane_pieces(
    planes: np.ndarray, cell_z: float, target_thickness: float
) -> list[float]:
    """
    Thicknesses of the pieces the cell [0, cell_z] is cut into around atomic planes.

    The ends of the pieces are never on a plane (except at the cell faces), and no
    piece is thicker than `target_thickness`.
    """
    if len(planes) == 0:
        n = max(1, safe_ceiling_int(cell_z / target_thickness))
        return [cell_z / n] * n

    # Gaps to the previous and next plane, with the cell periodic along z.
    before = planes - np.roll(planes, 1)
    before[0] += cell_z
    after = np.roll(before, -1)

    spans = []
    for p, g_before, g_after in zip(planes, before, after):
        lo, hi = p - g_before / 2, p + g_after / 2
        if hi - lo <= target_thickness * (1.0 + 1e-9):
            spans.append((lo, hi))
            continue
        # Planes further apart than the target: a slice centered on the plane, with
        # the empty rest of the segment on either side.
        w = min(target_thickness, g_before, g_after)
        spans += [(lo, p - w / 2), (p - w / 2, p + w / 2), (p + w / 2, hi)]

    # Cut spans that cross a cell face (the cell is periodic along z).
    cut = []
    for lo, hi in spans:
        if hi <= 0:
            cut.append((lo + cell_z, hi + cell_z))
        elif lo < 0:
            cut += [(lo + cell_z, cell_z), (0.0, hi)]
        elif lo >= cell_z:
            cut.append((lo - cell_z, hi - cell_z))
        elif hi > cell_z:
            cut += [(lo, cell_z), (0.0, hi - cell_z)]
        else:
            cut.append((lo, hi))

    pieces = []
    for lo, hi in sorted(cut):
        if hi - lo <= 1e-12:
            continue
        n = max(1, safe_ceiling_int((hi - lo) / target_thickness))
        pieces += [(hi - lo) / n] * n
    return pieces


# How far above the target grid size the incommensurate fallback may look for a
# better-aligned fast size. Alignment is a tie-break among nearby candidates,
# not something to optimise: how closely the grid samples an atom column is set
# by the requested sampling, which is the user's to choose, whereas what this
# fallback exists to guarantee is that symmetry-equivalent atoms are sampled
# ALIKE -- and that follows from gpts being a multiple of the translational
# period, which every candidate here satisfies. So the window stays tight;
# chasing the best-aligned candidate without one costs up to 38 % extra pixels.
_FALLBACK_MAX_OVERSHOOT = 1.12

# How many more grid points than the plain grid (the fewest that meet the target
# sampling) a commensurate grid may have along an axis. A commensurate grid is a
# whole multiple of the number of atom-plane periods along the axis, rounded up so
# that it is never coarser than the target; when the periods are about as fine as
# the target (dense projections of large, high-index cells) the next multiple can
# be up to twice the plain grid. Commensurability buys little when the planes are
# a pixel or two apart, so beyond this bound the plain grid is used instead.
_COMMENSURATE_MAX_OVERSHOOT = 1.15


def _plane_set_invariant_under(
    unique_x: np.ndarray, L: float, s: float, tolerance: float = 1e-3
) -> bool:
    """Whether shifting every atom plane by ``s`` maps the plane set onto itself."""
    # Every plane, shifted by s, must land within tolerance of a plane.
    # The plane set is periodic, so the nearest plane to a shifted point may
    # lie across the wrap at 0 ≡ L: a point landing just below L is nearest
    # to unique_x[0], and one landing below unique_x[0] is nearest to
    # unique_x[-1]. Indexing modulo n picks up both; clipping the
    # searchsorted index instead collapses the two neighbours onto the same
    # end plane and silently misses the true nearest one. (The caller's
    # `x > L - tolerance -> 0` snap bounds the input planes away from L, but
    # not the shifted ones: floating-point cell transforms routinely put a
    # shifted plane an ulp below L.)
    n = len(unique_x)
    shifted = (unique_x + s) % L
    idx = np.searchsorted(unique_x, shifted)
    neighbors = np.stack([unique_x[(idx - 1) % n], unique_x[idx % n]])
    distances = np.abs(neighbors - shifted)
    distances = np.minimum(distances, L - distances)
    return bool(np.all(distances.min(axis=0) < tolerance))


def _translational_period_count(
    unique_x: np.ndarray, L: float, tolerance: float = 1e-3
) -> int:
    """The largest m for which the plane set is invariant under a shift of L / m."""
    # Largest m such that the set of atom planes is invariant under a shift
    # of L / m. Even when the intra-cell plane positions are irrational
    # (no commensurate grid exists), a repeated unit cell still imposes
    # this translational period, and symmetry-equivalent atoms only see
    # identical discretised potentials if gpts is a multiple of m.
    #
    # A shift s mapping the plane set onto itself must map the first plane
    # onto some plane, so the differences to the first plane are the only
    # candidates -- and s must moreover be L / m for near-integer m. This
    # prunes the search from every m in [2, n_planes] to the few
    # difference-derived candidates, typically O(n log n) overall instead of
    # O(n^2 log n). Candidates are tried in increasing s, so the first valid
    # shift is the minimal period, i.e. the largest m.
    #
    # Each candidate is tested at the EXACT shift L / m rather than at the
    # difference that suggested it: a period-m set is invariant under L / m by
    # definition, while the difference carries the plane's own float noise and
    # may sit up to 2.5 % away (the near-integer filter's width). Testing the
    # exact shift also makes m the whole identity of a candidate, so distinct
    # differences rounding to the same m can be collapsed -- without that, an
    # off-period difference rounding to m could be tested and rejected first,
    # suppressing the genuine L / m shift entirely.
    deltas = np.sort((unique_x - unique_x[0]) % L)
    tested: set[int] = set()
    for delta in deltas:
        if delta < tolerance:
            continue
        if delta > L / 2 + tolerance:
            # m = L / delta must be >= 2, and deltas are sorted ascending.
            break
        m = L / delta
        m_int = int(round(m))
        if m_int < 2 or abs(m - m_int) > 0.05 or m_int in tested:
            continue
        tested.add(m_int)
        if _plane_set_invariant_under(unique_x, L, L / m_int, tolerance):
            return m_int
    return 1


def _plane_lattice_periods(
    planes: np.ndarray, L: float, tolerance: float = 1e-3
) -> int | None:
    """
    The number of primitive periods along the periodic extent `L` if the sorted atom
    planes lie on a lattice, else None.

    The primitive spacing is the smallest spacing between neighbouring planes
    (including the wrap-around one), and every spacing must be a whole multiple of
    it. The period count is refined as the total number of primitive steps, which
    averages out floating-point scatter in the individual spacings.
    """
    spacings = np.concatenate([np.diff(planes), [L + planes[0] - planes[-1]]])
    min_spacing = float(np.min(spacings))
    if min_spacing < tolerance:
        return None
    ratios = spacings / min_spacing
    k = np.round(ratios).astype(int)
    if np.any(np.abs(ratios - k) > 0.05) or np.any(k < 1):
        return None
    return int(np.sum(k))


def commensurate_gpts(
    extent: tuple[float, float],
    positions: np.ndarray,
    target_sampling: float | tuple[float, float] = 0.05,
    tolerance: float = 1e-3,
    round_to_fast_fft: bool = True,
) -> tuple[int, int]:
    """
    Find grid points such that the sampling grid is commensurate with the atom
    positions in x and y, no coarser than a target sampling.

    For each axis the function identifies the unique atom planes and computes the
    GCD of the spacings between them.  This gives the primitive lattice spacing
    and therefore the required grid period p (= number of primitive periods along
    the extent).  The result is invariant under rigid translations of the
    structure: a crystal that has been centered or otherwise shifted within the
    cell always yields the same p as the unshifted version.

    The grid is the smallest multiple of p whose sampling is no coarser than
    `target_sampling`, just as a plain grid has the fewest points that meet it.
    When the grid has more than 15 % more points than the plain grid (the fewest that
    meet the target, before any fast-FFT rounding) -- which happens only when the
    primitive spacing is about as fine as the target -- the plain grid is used for
    that axis instead. When only rounding the multiple of the period to a fast size
    overshoots that bound, the commensurate grid at its slow size is used.

    When `round_to_fast_fft` is enabled the number of grid points additionally
    factorizes completely into the primes 2, 3, 5 and 7 whenever that is
    compatible with commensurability, so FFTs run on fast radix kernels instead
    of the slow, memory-hungry Bluestein fallback.  The multiplier of p is then
    rounded up to the next fast length, so this never coarsens the grid.  If p
    itself contains a prime factor larger than 7 no multiple of it can be fast,
    and commensurability takes precedence.

    Structures whose internal parameters are irrational (rutile, brookite) have
    no commensurate grid at all.  For those, `round_to_fast_fft` additionally
    selects among fast sizes within a few percent above the plain grid the one
    whose grid the atom planes come closest to sitting on, subject to keeping the
    grid a multiple of the plane set's translational period -- without which
    symmetry-equivalent atoms in different unit cells would discretise
    differently.

    Parameters
    ----------
    extent : tuple of float
        Grid extent in x and y [Å].
    positions : numpy.ndarray
        Atom positions with shape (N, 3) or (N, 2).
    target_sampling : float or tuple of float
        Largest grid sampling in x and y [Å].
    tolerance : float
        Tolerance for identifying distinct atom planes [Å].
    round_to_fast_fft : bool
        If True (default), prefer grids that are also fast FFT sizes (all prime
        factors in {2, 3, 5, 7}). The realized sampling is then never coarser
        than commensurability alone would give, and at most a few percent
        finer. Setting this to False gives the plain commensurate grid,
        including for the incommensurate structures above, which then simply
        take the plain grid.

    Returns
    -------
    tuple of int
        Number of grid points in x and y.
    """
    from abtem.core.fft import is_fast_fft_size, next_fast_fft_size

    target_sampling = tuple(np.broadcast_to(np.asarray(target_sampling, float), 2))

    def plain_gpts(n_target: int) -> int:
        # The grid with no commensurability: the fewest points meeting the target.
        return next_fast_fft_size(n_target) if round_to_fast_fft else n_target

    def period_multiple(n_target: int, period: int) -> int | None:
        # The smallest multiple of the period meeting the target, or None when it
        # has too many points more than the plain grid to be worth it.
        n = -(-n_target // period) * period
        if n > n_target * _COMMENSURATE_MAX_OVERSHOOT:
            return None
        return n

    def fallback_gpts(n_target: int, unique_x=None, L=None) -> int:
        # The GCD search found no commensurate period. With fast-FFT rounding
        # off this is simply the plain grid. With it on, pick the fast size that
        # (a) keeps gpts a multiple of the translational period count m of the
        # plane set and (b) best aligns the planes with grid points: structures
        # with an irrational internal parameter (e.g. rutile u = 0.306,
        # brookite) have no exactly commensurate grid, but some fast sizes come
        # much closer than others.
        if not round_to_fast_fft:
            return n_target
        if unique_x is None or L is None or len(unique_x) <= 1:
            return next_fast_fft_size(n_target)

        m = _translational_period_count(unique_x, L, tolerance)
        if not is_fast_fft_size(m):
            # No multiple of m can be a fast FFT size; translational
            # commensurability takes precedence, as in the main path.
            n = period_multiple(n_target, m)
            return plain_gpts(n_target) if n is None else n

        best = None
        multiplier = -(-n_target // m)
        while True:
            multiplier = next_fast_fft_size(multiplier)
            n = multiplier * m
            if best is not None and n > n_target * _FALLBACK_MAX_OVERSHOOT:
                # Candidates outside the window are not scored at all. Scoring
                # the terminating candidate and only then stopping let the
                # largest one -- often the best aligned, since a finer grid
                # resolves more phases -- win from outside any window at all.
                break
            # Score by ALIGNABILITY, not realized alignment: the smallest
            # achievable max plane-to-gridpoint distance over all grid-origin
            # phases. The plane residues x_i*n/L mod 1 must cluster near a
            # common phase for the planes to sit near grid points; the tightest
            # arc containing all residues is 1 - (largest circular gap), and
            # centering the phase in that arc gives max distance (1 - gap)/2.
            # Unlike distance-to-nearest-gridpoint at a fixed origin, this
            # depends only on RELATIVE positions, so a rigidly translated
            # structure gets the same grid (a tested invariant of the
            # commensurate search that the fallback must preserve).
            residues = np.sort(np.mod(unique_x * (n / L), 1.0))
            gaps = np.diff(np.concatenate([residues, [residues[0] + 1.0]]))
            alignability = (1.0 - float(np.max(gaps))) / 2.0
            # Compare candidates by misalignment in ANGSTROM, not in fractions
            # of a grid spacing: a finer grid has a smaller spacing, so the same
            # fractional alignability is physically better there and the two are
            # not comparable as they stand. Rounding to 0.001 A -- far below
            # what a projected potential resolves -- makes indistinguishable
            # candidates tie, and the tie-break then takes the smaller grid.
            misalignment = alignability * (L / n)
            score = (round(misalignment, 3), n)
            if best is None or score < best[0]:
                best = (score, n)
            multiplier += 1

        assert best is not None
        if best[1] > n_target * _FALLBACK_MAX_OVERSHOOT:
            # Candidates ascend, so the first one already overshoots and there
            # is no in-window candidate to find: every fast multiple of m is
            # this far above the target or further. Being a fast size is not
            # worth that many extra pixels, so keep the period constraint on
            # its own -- exactly what the branch above does when m itself is
            # not a fast size. Without this the window is not a bound at all
            # (m = 64 against a target of 72 lands on 128, +78 %).
            n = period_multiple(n_target, m)
            return plain_gpts(n_target) if n is None else n
        return best[1]

    gpts = []
    for i in range(2):
        L = extent[i]
        n_target = max(safe_ceiling_int(L / target_sampling[i]), 1)

        x = positions[:, i] % L
        # Snap values at x ≈ L back to 0: floating-point modulo can leave atoms
        # from cell-transform at L−ε rather than 0, creating a spurious near-zero
        # spacing that breaks the GCD calculation.
        x[x > L - tolerance] = 0.0
        x = np.sort(x)

        # De-duplicate: keep one representative per distinct atom plane (there are
        # none for an empty structure, which has no commensurability to find)
        unique_mask = np.concatenate([[True], np.diff(x) > tolerance])[: len(x)]
        unique_x = x[unique_mask]

        if len(unique_x) <= 1:
            gpts.append(fallback_gpts(n_target, unique_x, L))
            continue

        n_periods = _plane_lattice_periods(unique_x, L, tolerance)
        if n_periods is None:
            # No clear commensurability: take the incommensurate fallback
            gpts.append(fallback_gpts(n_target, unique_x, L))
            continue

        # The coarsest commensurate grid meeting the target, i.e. the grid chosen
        # when fast-FFT rounding is off.
        commensurate = period_multiple(n_target, n_periods)
        if commensurate is None:
            gpts.append(plain_gpts(n_target))
            continue

        multiplier = commensurate // n_periods
        if round_to_fast_fft and is_fast_fft_size(n_periods):
            # A multiple q * n_periods is a fast FFT size exactly when both
            # factors are, so only the multiplier has to be moved -- and only
            # when it is not already fast. Enlarging an already-fast grid buys
            # nothing: both are exactly commensurate, so the extra pixels
            # improve no measurable quantity. When n_periods itself has a prime
            # factor larger than 7 no multiple can be fast and commensurability
            # takes precedence. The multiplier is rounded up, so the grid never
            # comes out coarser than it would with rounding off.
            multiplier = next_fast_fft_size(multiplier)
        # The bound is on the grid that results, after any rounding to a fast size.
        # When only the rounding overshoots it, the commensurate grid at a slow FFT
        # size is kept: commensurability takes precedence, as when the period itself
        # has a prime factor larger than 7.
        if multiplier * n_periods > n_target * _COMMENSURATE_MAX_OVERSHOOT:
            multiplier = commensurate // n_periods
        gpts.append(multiplier * n_periods)

    return tuple(gpts)


def is_number(value: Any) -> TypeGuard[int | float | np.ndarray]:
    """
    Check if the value is a number, including a NumPy array with a single element,
    an integer, or a float.

    Parameters
    ----------
    value : Any
        The value to check.

    Returns
    -------
    bool
        True if the value is a number, False otherwise.
    """
    if isinstance(value, (int, float)):
        return True
    elif isinstance(value, np.ndarray) and value.size == 1:
        return isinstance(value.item(), (int, float))
    else:
        return False


def _validate_slice_thickness(
    slice_thickness: float | np.ndarray | Sequence[float],
    thickness: Optional[float] = None,
    num_slices: Optional[int] = None,
) -> tuple[float, ...]:
    if is_number(slice_thickness):
        st_value = slice_thickness.item() if isinstance(slice_thickness, np.ndarray) else float(slice_thickness)
        if st_value <= 0.0:
            raise ValueError(
                f"slice_thickness must be positive, got {slice_thickness}"
            )
        if thickness is not None:
            thickness = float(thickness)
            n = max(safe_ceiling_int(thickness / slice_thickness), 1)
            validated_slice_thickness = (thickness / n,) * n
        elif num_slices is not None:
            if isinstance(slice_thickness, np.ndarray):
                slice_thickness = cast(float, slice_thickness.item())
            validated_slice_thickness = (float(slice_thickness),) * num_slices
        else:
            raise RuntimeError("Either thickness or num_slices must be given.")
    elif isinstance(slice_thickness, Iterable):
        validated_slice_thickness = tuple(float(d) for d in slice_thickness)

    if thickness is not None:
        if not np.isclose(np.sum(validated_slice_thickness), thickness):
            raise RuntimeError(
                f"Sum of slice thicknesses must be equal to the depth of the cell. "
                f"Slice thicknesses: {np.sum(slice_thickness)}, thickness: {thickness}"
            )

    if num_slices is not None:
        if len(validated_slice_thickness) != num_slices:
            raise RuntimeError(
                "Number of slice thicknesses must match the number of slices."
            )

    return validated_slice_thickness


def slice_limits(slice_thickness) -> list[tuple[float, float]]:
    """The entrance and exit thicknesses of each slice [Å]."""

    cum_thickness = list(itertools.accumulate((0,) + slice_thickness))
    limits = [
        (cum_thickness[i], cum_thickness[i + 1]) for i in range(len(cum_thickness) - 1)
    ]
    return limits


def _unpack_item(item: int | slice, num_items: int) -> tuple[int, int]:
    """
    Unpacks an item to a first and last index.

    Parameters
    ----------
    item : int or slice
        The item to unpack.
    num_items : int
        The number of items.

    Returns
    -------
    first_index : int
        The first index.
    last_index : int
        The last index.
    """

    if isinstance(item, int):
        first_index = item
        last_index = first_index + 1
    elif isinstance(item, slice):
        first_index = 0 if item.start is None else item.start
        last_index = num_items if item.stop is None else item.stop
    else:
        raise RuntimeError("item must be an int or a slice")

    last_index = min(last_index, num_items)

    if first_index >= last_index:
        raise IndexError

    return first_index, last_index


def _check_finite_positions(atoms: Atoms):
    """Raise a `ValueError` if a position of the atoms is NaN or infinite."""
    broken = np.flatnonzero(~np.isfinite(atoms.positions).all(axis=1))
    if len(broken):
        index = broken[0]
        raise ValueError(
            f"the position of atom {index} ({atoms.symbols[index]}) is not finite: "
            f"{tuple(atoms.positions[index].tolist())}"
        )


class BaseSlicedAtoms(EqualityMixin):
    """
    Base class for sliced atoms used for grouping each atom in an ASE atoms object into
    a collection of slices along the z-direction.

    Parameters
    ----------
    atoms: Atoms
        The atoms to be sliced. Must have an orthgonal cell.
    slice_thickness : float or sequence of float
        Thickness of the potential slices in the propagation direction in [Å].
        If given as a float, the number of slices is calculated by dividing the slice
        thickness into the `z`-height of
        supercell. The slice thickness may be given as a sequence of values for each
        slice, in which case an error will be thrown if the sum of slice thicknesses
        is not equal to the height of the atoms.
    """

    def __init__(self, atoms: Atoms, slice_thickness: float | Sequence[float] | str):
        if not is_cell_orthogonal(atoms):
            raise RuntimeError("atoms must have an orthogonal cell")

        _check_finite_positions(atoms)

        self._atoms = atoms

        if isinstance(slice_thickness, str):
            raise NotImplementedError

        self._slice_thickness = _validate_slice_thickness(
            slice_thickness, thickness=atoms.cell[2, 2]
        )

    def __len__(self) -> int:
        return self.num_slices

    @property
    def atoms(self) -> Atoms:
        """The Atoms before slicing."""
        return self._atoms

    @property
    def box(self) -> tuple[float, float, float]:
        """The simulation box [Å]."""
        diag = np.diag(self._atoms.cell)
        return float(diag[0]), float(diag[1]), float(diag[2])

    @property
    def num_slices(self) -> int:
        """Number of projected potential slices."""
        return len(self._slice_thickness)

    @property
    def slice_thickness(self) -> tuple[float, ...]:
        """Slice thicknesses for each slice."""
        return self._slice_thickness

    @property
    def slice_limits(self) -> list[tuple[float, float]]:
        """The entrance and exit thicknesses of each slice [Å]."""
        return slice_limits(self.slice_thickness)

    def check_slice_idx(self, index: int):
        """Raises an error if index is greater than the number of slices."""
        if index >= self.num_slices:
            raise RuntimeError(
                f"Slice index {index} too large for sliced atoms with {self.num_slices}"
                f"slices"
            )

    @abstractmethod
    def get_atoms_in_slices(
        self,
        first_slice: int,
        last_slice: Optional[int] = None,
        atomic_number: Optional[int] = None,
    ) -> Atoms:
        """
        Get the atoms between two slice indices.

        Parameters
        ----------
        first_slice : int, optional
            Index of the first slice of the atoms to return.
        last_slice : int, optional
            Index of the last slice of the atoms to return.
        atomic_number : int, optional
            If given, only atoms with the given atomic number is returned.

        Returns
        -------
        atoms : Atoms
        """

    def generate_atoms_in_slices(
        self,
        first_slice: int = 0,
        last_slice: Optional[int] = None,
        atomic_number: Optional[int] = None,
    ):
        """
        Generate atoms in slices.

        Parameters
        ----------
        first_slice : int, optional
            Index of the first slice of the atoms to return.
        last_slice : int, optional
            Index of the last slice of the atoms to return.
        atomic_number : int, optional
            If given, only atoms with the given atomic number is returned.

        Yields
        ------
        atoms : Atoms
            The atoms in each slice.
        """
        if last_slice is None:
            last_slice = len(self)

        for i in range(first_slice, last_slice):
            yield self.get_atoms_in_slices(i, atomic_number=atomic_number)

    def __getitem__(self, item: int | slice) -> Atoms:
        return self.get_atoms_in_slices(*_unpack_item(item, len(self)))


# def find_closest_indices(list1, list2):
#     # Convert lists to NumPy arrays
#     arr1 = np.array(list1)[:, np.newaxis]  # Convert to column vector
#     arr2 = np.array(list2)

#     # Calculate the absolute differences using broadcasting
#     differences = np.abs(arr1 - arr2)

#     # Find the indices of the minimum differences
#     closest_indices = np.argmin(differences, axis=1)

#     return closest_indices


def _far_outside_faces(z: np.ndarray, height: float) -> np.ndarray:
    """Whether each height lies more than `FACE_SLICE_WARNING_DISTANCE` outside
    [0, height]."""
    return np.maximum(-z, z - height) > FACE_SLICE_WARNING_DISTANCE


class SliceIndexedAtoms(BaseSlicedAtoms):
    """
    Sliced atoms assigning each atom to a specific slice index.

    Parameters
    ----------
    atoms: Atoms
        The atoms to be sliced. Must have an orthgonal cell.
    slice_thickness : float or sequence of float
        Thickness of the potential slices in the propagation direction in [Å].
        If given as a float, the number of slices is calculated by dividing the slice
        thickness into the `z`-height of
        supercell. The slice thickness may be given as a sequence of values for each
        slice, in which case an error will be thrown if the sum of slice thicknesses is
        not equal to the height of the atoms.
    """

    def __init__(
        self,
        atoms: Atoms,
        slice_thickness: float | Sequence[float],
        wrap: bool = True,
    ):
        # Atoms outside the cell must be wrapped before they are binned, and
        # not every caller has done so: Potential._prepare_atoms wraps, but
        # explicit core-loss ``sites`` and CrystalPotential's tiled atoms are
        # handed here raw. np.digitize returns 0 for any z below the first bin
        # edge -- including arbitrarily negative z -- so an unwrapped atom was
        # assigned to slice 0 whatever its true wrapped depth, and one above
        # the last edge was discarded by label_to_index. Both are silent, and
        # the mis-sliced one is the damaging case: it ionises at the wrong
        # depth, which is exactly what a depth-resolved measurement is trying
        # to resolve.
        #
        # ``wrap`` exists because that is only right for a periodic potential.
        # Potential(periodic=False) deliberately does not wrap -- its atoms are
        # cut from a larger repeated potential and randomised *after* padding,
        # so an edge atom displaced just outside the cell belongs at the face
        # it left, not at the opposite one. Wrapping unconditionally moved such
        # an atom the full height of the box, which is the same depth
        # corruption this wrap exists to prevent, just for the other path.
        # Callers that know the potential's convention pass it through; the
        # default wraps, since that is right for everything else that reaches
        # here.
        # Validate first: wrapping reads np.diag(atoms.cell) and would
        # silently ignore the shear terms of a non-orthogonal cell before
        # BaseSlicedAtoms raises for it.
        super().__init__(atoms, slice_thickness)

        if wrap:
            self._atoms = wrap_and_snap_atoms(self.atoms)

        bin_edges = np.array(self.slice_thickness).cumsum()

        # Guard against floating-point accumulation error in cumsum:
        # atoms exactly on a slice boundary can be assigned to the wrong
        # slice when the cumulative sum drifts by ~1e-14.  Nudge each
        # edge down by a small tolerance so that an atom sitting
        # precisely at z = sum(thicknesses[:k]) falls into slice k
        # (the next slice), not slice k-1.
        bin_edges -= 1e-12

        labels = np.digitize(self.atoms.positions[:, 2], bin_edges)

        # label_to_index silently discards labels outside [0, num_slices - 1],
        # which is how an out-of-cell atom used to disappear. np.digitize
        # against increasing bins returns [0, len(bins)], never negative, so
        # only the upper end can escape: an atom below the entrance face
        # already lands in slice 0.
        #
        # With wrap=False (a non-periodic potential) an atom displaced just
        # outside the cell is expected, e.g. by frozen phonons randomised
        # after padding. It belongs to the face it left, so clamp it into the
        # last slice, mirroring what digitize already does at the entrance
        # face. Its true position is kept: the infinite projection does not
        # depend on z within a slice, so the projected potential is conserved
        # exactly, where dropping the atom lost its whole contribution.
        if not wrap:
            labels = np.minimum(labels, len(self) - 1)

        # After a wrap there is no atom outside the cell, so say so rather
        # than dropping one.
        if wrap and len(labels) and labels.max() > len(self) - 1:
            raise RuntimeError(
                f"{int((labels > len(self) - 1).sum())} atom(s) fall outside "
                f"every one of the {len(self)} slices after wrapping; the "
                "first is at z = "
                f"{self.atoms.positions[labels > len(self) - 1][0, 2]!r}"
            )

        self._slice_index = [
            indices for indices in label_to_index(labels, max_label=len(self) - 1)
        ]

    def get_atoms_in_slices(
        self,
        first_slice: int,
        last_slice: Optional[int] = None,
        atomic_number: Optional[int] = None,
    ) -> Atoms:
        if last_slice is None:
            last_slice = first_slice

        if last_slice - first_slice < 2:
            in_slice = self._slice_index[first_slice]
        else:
            in_slice = np.concatenate(self._slice_index[first_slice:last_slice])

        atoms = self.atoms[in_slice]

        if atomic_number is not None:
            atoms = atoms[(atoms.numbers == atomic_number)]

        slice_thickness = self.slice_thickness[first_slice:last_slice]
        atoms.cell[2, 2] = np.sum(slice_thickness)
        atoms.positions[:, 2] -= np.sum(self.slice_thickness[:first_slice])
        return atoms


class SlicedAtoms(BaseSlicedAtoms):
    """
    Sliced atoms assigning each atom to multiple slices.

    Parameters
    ----------
    atoms: Atoms
        The atoms to be sliced. Must have an orthgonal cell.
    slice_thickness : float or sequence of float
        Thickness of the potential slices in the propagation direction in [Å].
        If given as a float, the number of slices is calculated by dividing the slice
        thickness into the `z`-height of
        supercell. The slice thickness may be given as a sequence of values for each
        slice, in which case an error will be thrown if the sum of slice thicknesses is
        not equal to the height of the atoms.
    xy_padding : float, optional
        Padding of the atoms in x and y included in each of the slices [Å].
    z_padding : float, optional
        Padding of the atoms along z in each slice included in the slices [Å].
    """

    def __init__(
        self,
        atoms: Atoms,
        slice_thickness: float | Sequence[float],
        xy_padding: float = 0.0,
        z_padding: float = 0.0,
    ):
        super().__init__(atoms, slice_thickness)
        self._xy_padding = xy_padding
        self._z_padding = z_padding

    def get_atoms_in_slices(
        self,
        first_slice: int,
        last_slice: Optional[int] = None,
        atomic_number: Optional[int] = None,
    ) -> Atoms:
        if last_slice is None:
            last_slice = first_slice

        a = self.slice_limits[first_slice][0]
        b = self.slice_limits[last_slice][1]

        in_slice = (self.atoms.positions[:, 2] >= (a - self._z_padding)) * (
            self.atoms.positions[:, 2] < (b + self._z_padding)
        )

        if atomic_number is not None:
            in_slice = (self.atoms.numbers == atomic_number) * in_slice

        atoms = self.atoms[in_slice]
        atoms.cell = tuple(np.diag(atoms.cell)[:2]) + (b - a,)
        return atoms


def _sum_planes(array, start: int, stop: int):
    """
    The sum of the planes `start` up to, not including, `stop` of the grid that
    repeats `array` along its last axis, taken from the one period.
    """
    # The planes start:stop of the repeated grid are the end of one period, whole
    # periods and the start of one period. The partial periods are summed as views
    # and the whole periods as `periods` times the sum of the grid, so no plane is
    # copied.
    n = array.shape[-1]
    head_end = min(stop, (start // n + 1) * n)
    summed = np.sum(array[..., start % n : start % n + head_end - start], axis=-1)
    periods, tail = divmod(stop - head_end, n)
    if periods:
        summed = summed + periods * np.sum(array, axis=-1)
    if tail:
        summed = summed + np.sum(array[..., :tail], axis=-1)
    return summed


def _integrate_planes(array, start: float, stop: float):
    """
    The integral of the planes of `array`, repeated periodically along its last
    axis, from `start` to `stop` (`start` < `stop`), in units of the plane spacing:
    multiply by the spacing for an integral over heights.

    Plane k is the sample at the height k and stands for the heights from k - 1/2
    to k + 1/2, so each plane is weighted by the length of its heights that lie
    between the limits. Consecutive slices share their limit, so the weights of
    every plane add up to one. A limit on a plane splits it between the slices on
    either side (the trapezoidal rule), so the integral of a slice is centred on
    the slice; summing the planes from the lower limit up to the upper one whole (a
    left Riemann sum) would put it half a plane below the slice.
    """
    n = array.shape[-1]
    # The limits half a plane up, so that plane k stands for the interval from k
    # to k + 1. Python floats, so that the weights keep the dtype of `array`: a
    # NumPy float64 scalar would promote float32 planes to float64.
    u, v = float(start) + 0.5, float(stop) + 0.5
    first, last = int(np.floor(u)), int(np.floor(v))
    if first == last:
        return (v - u) * array[..., first % n]

    summed = (first + 1 - u) * array[..., first % n] + (v - last) * array[
        ..., last % n
    ]
    if last > first + 1:
        summed = summed + _sum_planes(array, first + 1, last)
    return summed
