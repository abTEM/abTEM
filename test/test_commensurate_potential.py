"""Tests for the commensurate grid and slicing of Potential (the default).

The core physical claim these tests check: atoms related by a lattice
translation must receive an identical discretised potential value, i.e. the
grid chosen by `commensurate_gpts`/`commensurate_slice_thickness` must not
introduce spurious sub-pixel misalignment between symmetry-equivalent atoms.

This migrates the assertions of the standalone verification scripts
test_commensurate.py, test_commensurate_extended.py and
test_commensurate_lattices.py (previously committed at the repo root, where
they were never run by pytest and in fact broke `pytest` collection there)
into real, parametrized pytest coverage. Combined they span:

- many crystal systems/Bravais lattices (cubic, tetragonal, orthorhombic,
  hexagonal; FCC/BCC/rock-salt/fluorite/zinc-blende/diamond/wurtzite/
  perovskite/rutile/brookite), including non-orthogonal input cells that
  exercise the orthogonalize_cell transform path
- translation invariance of the grid (centering, arbitrary shifts)
- slab geometry with vacuum (non-periodic z)
- varying input supercell size
- infinite and finite projection
- parametrization (kirkland/peng/lobato) consistency
"""

import numpy as np
import pytest
from ase import Atoms
from ase.build import bcc100, bcc110, bulk, fcc100, fcc110, fcc111, mx2
from ase.spacegroup import crystal
from utils import gpu, jittered_snapshots

import abtem
from abtem.atoms import rotate_atoms_to_plane
from abtem.slicing import (
    FACE_CLEARANCE,
    commensurate_gpts,
    commensurate_slice_thickness,
    commensurate_slicing,
)

THRESHOLD = 1e-3


# ── structure builders ──────────────────────────────────────────────────────
def _si():
    return bulk("Si", cubic=True)


def _al():
    return bulk("Al", cubic=True)


def _au():
    return bulk("Au", cubic=True)


def _fe():
    return bulk("Fe", cubic=True)


def _srtio3():
    return crystal(
        ["Sr", "Ti", "O"],
        basis=[(0, 0, 0), (0.5, 0.5, 0.5), (0.5, 0.5, 0)],
        spacegroup=221,
        cellpar=[3.905, 3.905, 3.905, 90, 90, 90],
    )


def _tio2_rutile():
    return crystal(
        ["Ti", "O"],
        basis=[(0, 0, 0), (0.306, 0.306, 0)],
        spacegroup=136,
        cellpar=[4.594, 4.594, 2.959, 90, 90, 90],
    )


def _gan_wurtzite():
    return crystal(
        ["Ga", "N"],
        basis=[(1 / 3, 2 / 3, 0), (1 / 3, 2 / 3, 0.376)],
        spacegroup=186,
        cellpar=[3.189, 3.189, 5.185, 90, 90, 120],
    )


def _zno_wurtzite():
    return crystal(
        ["Zn", "O"],
        basis=[(1 / 3, 2 / 3, 0), (1 / 3, 2 / 3, 0.382)],
        spacegroup=186,
        cellpar=[3.249, 3.249, 5.206, 90, 90, 120],
    )


def _mos2():
    return mx2(formula="MoS2", kind="2H", a=3.184, thickness=3.127, vacuum=0)


def _mgo():
    return crystal(
        ["Mg", "O"],
        [(0, 0, 0), (0.5, 0, 0)],
        spacegroup=225,
        cellpar=[4.211] * 3 + [90] * 3,
    )


def _nacl():
    return crystal(
        ["Na", "Cl"],
        [(0, 0, 0), (0.5, 0, 0)],
        spacegroup=225,
        cellpar=[5.640] * 3 + [90] * 3,
    )


def _caf2():
    return crystal(
        ["Ca", "F"],
        [(0, 0, 0), (0.25, 0.25, 0.25)],
        spacegroup=225,
        cellpar=[5.463] * 3 + [90] * 3,
    )


def _gaas():
    return crystal(
        ["Ga", "As"],
        [(0, 0, 0), (0.25, 0.25, 0.25)],
        spacegroup=216,
        cellpar=[5.653] * 3 + [90] * 3,
    )


def _inp():
    return crystal(
        ["In", "P"],
        [(0, 0, 0), (0.25, 0.25, 0.25)],
        spacegroup=216,
        cellpar=[5.869] * 3 + [90] * 3,
    )


def _diamond():
    return crystal(["C"], [(0, 0, 0)], spacegroup=227, cellpar=[3.567] * 3 + [90] * 3)


def _batio3_tetragonal():
    # off-centre Ti/O positions (P4mm): not exactly commensurate at machine precision
    return crystal(
        ["Ba", "Ti", "O", "O"],
        [(0, 0, 0), (0.5, 0.5, 0.512), (0.5, 0.5, 0.0), (0.5, 0.0, 0.490)],
        spacegroup=99,
        cellpar=[3.992, 3.992, 4.032, 90, 90, 90],
    )


def _vo2_rutile():
    return crystal(
        ["V", "O"],
        [(0, 0, 0), (0.3, 0.3, 0.0)],
        spacegroup=136,
        cellpar=[4.554, 4.554, 2.851, 90, 90, 90],
    )


def _srvo3():
    return crystal(
        ["Sr", "V", "O"],
        [(0, 0, 0), (0.5, 0.5, 0.5), (0.5, 0.5, 0)],
        spacegroup=221,
        cellpar=[3.841] * 3 + [90] * 3,
    )


def _brookite():
    # TiO2 brookite (Pbca): genuinely orthorhombic a != b != c
    return crystal(
        ["Ti", "O", "O"],
        [
            (0.1288, 0.0993, 0.8625),
            (0.0102, 0.1491, 0.1834),
            (0.2309, 0.1121, 0.5352),
        ],
        spacegroup=61,
        cellpar=[9.184, 5.447, 5.145, 90, 90, 90],
    )


LATTICE_STRUCTURES = {
    "Si cubic": _si,
    "Al FCC": _al,
    "Au FCC": _au,
    "Fe BCC": _fe,
    "SrTiO3 perovskite": _srtio3,
    "TiO2 rutile": _tio2_rutile,
    "GaN wurtzite": _gan_wurtzite,
    "ZnO wurtzite": _zno_wurtzite,
    "MoS2": _mos2,
    "MgO rock-salt": _mgo,
    "NaCl rock-salt": _nacl,
    "CaF2 fluorite": _caf2,
    "GaAs zinc-blende": _gaas,
    "InP zinc-blende": _inp,
    "C diamond": _diamond,
    "BaTiO3 tetragonal": _batio3_tetragonal,
    "VO2 rutile": _vo2_rutile,
    "SrVO3 perovskite": _srvo3,
    "TiO2 brookite": _brookite,
}

SLAB_STRUCTURES = {
    "Al FCC(100)": lambda: fcc100("Al", size=(1, 1, 4), vacuum=10.0),
    "Al FCC(111)": lambda: fcc111("Al", size=(1, 1, 4), vacuum=10.0),
    "Al FCC(110)": lambda: fcc110("Al", size=(1, 1, 4), vacuum=10.0),
    "Fe BCC(100)": lambda: bcc100("Fe", size=(1, 1, 4), vacuum=10.0),
    "Fe BCC(110)": lambda: bcc110("Fe", size=(1, 1, 4), vacuum=10.0),
}

# Finite-projection (QuadratureProjectionIntegrals) is much more expensive
# than infinite; only spot-check a representative subset of lattice types.
FINITE_PROJECTION_SUBSET = [
    "Si cubic",
    "SrTiO3 perovskite",
    "TiO2 rutile",
    "Fe BCC",
    "TiO2 brookite",
]


def _centered(atoms):
    a = atoms.copy()
    a.center()
    return a


def _shifted(atoms, d=(0.13, 0.09, 0.07)):
    a = atoms.copy()
    a.translate(list(d))
    a.wrap()
    return a


def _max_relative_spread(
    primitive_atoms,
    projection="infinite",
    parametrization="lobato",
    repeat=(3, 3, 1),
    device="cpu",
    reference=None,
):
    """Repeat `primitive_atoms`, build a Potential with the default commensurate
    grid and slicing, and return the largest relative spread of the
    projected-potential value across atoms related by a `reference`-cell
    translation -- near-zero for a correctly commensurate grid.

    Atoms are grouped by (atomic number, fractional position mod the
    reference cell) rather than by index in the repeated supercell, since
    orthogonalizing a non-orthogonal (e.g. hexagonal) input cell can
    reorder/replicate atoms internally; grouping by absolute physical
    position is robust to that and works uniformly for orthogonal and
    non-orthogonal input cells.
    """
    reference = primitive_atoms if reference is None else reference
    sc = primitive_atoms.repeat(repeat)

    pot = abtem.Potential(
        sc,
        projection=projection,
        parametrization=parametrization,
        device=device,
    )
    array = pot.build(lazy=False).array.real.sum(axis=0)
    nx, ny = array.shape
    lx, ly = pot.extent
    sx, sy = lx / nx, ly / ny

    pos = sc.get_positions()
    xi = np.round(pos[:, 0] / sx).astype(int) % nx
    yi = np.round(pos[:, 1] / sy).astype(int) % ny
    values = array[xi, yi]

    ref_lx = float(np.linalg.norm(reference.cell[0]))
    ref_ly = float(np.linalg.norm(reference.cell[1]))
    tol_frac = 1e-3
    frac_id_x = np.round(((pos[:, 0] % ref_lx) / ref_lx) / tol_frac).astype(int)
    frac_id_y = np.round(((pos[:, 1] % ref_ly) / ref_ly) / tol_frac).astype(int)

    groups: dict[tuple[int, int, int], list[float]] = {}
    for z, fx, fy, value in zip(sc.numbers, frac_id_x, frac_id_y, values):
        groups.setdefault((int(z), int(fx), int(fy)), []).append(float(value))

    max_spread = 0.0
    for group_values in groups.values():
        if len(group_values) < 2:
            continue
        arr = np.array(group_values)
        if abs(arr.mean()) <= 1.0:
            # Skip near-zero-potential groups (e.g. deep vacuum): relative
            # spread is meaningless there.
            continue
        spread = (arr.max() - arr.min()) / abs(arr.mean())
        max_spread = max(max_spread, float(spread))

    return max_spread, pot


# ── lattice-type sweep ───────────────────────────────────────────────────────
# One structure per branch of commensurate_gpts/commensurate_slice_thickness:
# rational planes at quarters (diamond Si) and halves (perovskite), irrational
# internal parameters that take the fast-FFT fallback (rutile, brookite), a
# hexagonal input cell that is orthogonalized first (wurtzite, MoS2), and
# off-centre z planes (tetragonal BaTiO3). The other cubic lattices of
# LATTICE_STRUCTURES differ from these only in lattice constant and basis,
# which change the numbers but not the branch; all 19 still go through the
# gpts invariance test below. The device only matters for the build, so the
# accelerator runs one structure per kind of grid search.
_SPREAD_SWEEP = {
    "Si cubic": True,
    "SrTiO3 perovskite": False,
    "TiO2 rutile": True,
    "GaN wurtzite": True,
    "MoS2": False,
    "BaTiO3 tetragonal": False,
    "TiO2 brookite": False,
}


@pytest.mark.parametrize(
    "name, device",
    [pytest.param(name, "cpu", id=f"{name}-cpu") for name in _SPREAD_SWEEP]
    + [
        pytest.param(
            name,
            gpu.values[0],
            marks=gpu.marks,
            id=f"{name}-{gpu.id or gpu.values[0]}",
        )
        for name, on_accelerator in _SPREAD_SWEEP.items()
        if on_accelerator
    ],
)
def test_symmetry_equivalent_atoms_get_identical_potential(name, device):
    atoms = LATTICE_STRUCTURES[name]()
    spread, _ = _max_relative_spread(atoms, device=device)
    assert spread < THRESHOLD


@pytest.mark.parametrize("name", FINITE_PROJECTION_SUBSET)
def test_symmetry_equivalent_atoms_get_identical_potential_finite_projection(name):
    atoms = LATTICE_STRUCTURES[name]()
    spread, _ = _max_relative_spread(atoms, projection="finite")
    assert spread < THRESHOLD


# ── translation invariance (centering / arbitrary shift) ────────────────────
def test_gpts_is_translation_invariant():
    """commensurate_gpts must give the same grid regardless of how the
    structure is centered or shifted within the cell -- this is the property
    the GCD-based (as opposed to absolute-position-based) algorithm exists
    to guarantee, and is cheap to check for every lattice type since it
    doesn't require building the potential. The slabs are included: a
    centred slab is their shifted case.

    It is also what makes the symmetry spread translation invariant, so the
    spread is not measured again on centred or shifted structures: the spread
    compares atoms related by a lattice translation, and on a grid commensurate
    with the lattice those sit at the same sub-pixel offset however the whole
    structure is shifted."""

    def gpts_for(a):
        return abtem.Potential(a).gpts

    for name, build in {**LATTICE_STRUCTURES, **SLAB_STRUCTURES}.items():
        atoms = build()
        g_standard = gpts_for(atoms)
        g_centered = gpts_for(_centered(atoms))
        g_shifted = gpts_for(_shifted(atoms))
        assert g_standard == g_centered == g_shifted, (
            name,
            g_standard,
            g_centered,
            g_shifted,
        )


# ── slab geometry with vacuum (non-periodic z) ───────────────────────────────
@pytest.mark.parametrize("name", list(SLAB_STRUCTURES))
def test_slab_with_vacuum(name):
    # Not repeated for a centred slab: centring is a rigid shift, which leaves
    # the spread unchanged (see test_gpts_is_translation_invariant).
    atoms = SLAB_STRUCTURES[name]()
    spread, _ = _max_relative_spread(atoms)
    assert spread < THRESHOLD


@pytest.mark.parametrize("name", ["Al FCC(100)", "Fe BCC(100)"])
def test_slab_with_vacuum_finite_projection(name):
    atoms = SLAB_STRUCTURES[name]()
    spread, _ = _max_relative_spread(atoms, projection="finite")
    assert spread < THRESHOLD


# ── varying input supercell size ─────────────────────────────────────────────
# A centred supercell is a rigid shift (see test_gpts_is_translation_invariant),
# and a (4, 4, 1) Si supercell takes the same GCD search as (2, 2, 2) on a
# grid four times larger, so neither is repeated here.
@pytest.mark.parametrize(
    "name, tile",
    [
        ("Si cubic", (2, 2, 2)),
        ("Al FCC", (2, 2, 2)),
        ("SrTiO3 perovskite", (2, 2, 1)),
        ("TiO2 rutile", (2, 2, 1)),
    ],
)
def test_input_supercell_size_invariance(name, tile):
    atoms = LATTICE_STRUCTURES[name]().repeat(tile)
    spread, _ = _max_relative_spread(atoms)
    assert spread < THRESHOLD


# ── parametrization consistency ──────────────────────────────────────────────
def test_parametrization_consistency():
    """gpts is purely geometric and must not depend on which scattering-
    factor parametrization is used. One structure proves it; two elements make
    each parametrization's values differ between the atoms."""
    atoms = LATTICE_STRUCTURES["MgO rock-salt"]()
    gpts_by_parametrization = {}
    for parametrization in ("kirkland", "peng", "lobato"):
        spread, pot = _max_relative_spread(atoms, parametrization=parametrization)
        assert spread < THRESHOLD
        gpts_by_parametrization[parametrization] = pot.gpts
    assert len(set(gpts_by_parametrization.values())) == 1


# ── non-standard axis orientation ────────────────────────────────────────────
@pytest.mark.parametrize(
    "name, tile, plane",
    [
        ("Si cubic", (2, 1, 1), "xz"),
        ("Si cubic", (1, 2, 1), "yz"),
        ("SrTiO3 perovskite", (2, 1, 1), "xz"),
    ],
)
def test_rotated_plane_orientation(name, tile, plane):
    tiled = LATTICE_STRUCTURES[name]().repeat(tile)
    sc = rotate_atoms_to_plane(tiled.repeat((3, 3, 1)), plane)
    reference = rotate_atoms_to_plane(tiled, plane)
    spread, _ = _max_relative_spread(sc, repeat=(1, 1, 1), reference=reference)
    assert spread < THRESHOLD


# ── commensurate_slice_thickness edge cases ──────────────────────────────────
def _atoms_at_z(z, cell_z, cell_xy=5.0):
    return Atoms(
        "C" * len(z),
        positions=[[0, 0, zz] for zz in z],
        cell=[cell_xy, cell_xy, cell_z],
        pbc=True,
    )


def test_slice_thickness_never_exceeds_the_target_at_the_periodic_boundary():
    """The plane at 3.0 lies within the tolerance of the top face, so it is the plane
    at 0 of the next cell. Each plane gets the part of the cell closest to it, so the
    slice limits are the midpoints (0.5, 1.5, 2.5) and the last slice is the 0.65 Å
    from the last midpoint to the top face; no slice exceeds the target."""
    atoms = _atoms_at_z([0.0, 1.0, 2.0, 3.0], cell_z=3.15)

    result = commensurate_slice_thickness(atoms, target_thickness=1.0)

    assert result == pytest.approx((0.5, 1.0, 1.0, 0.65))


def test_slice_thickness_splits_gaps_thicker_than_target():
    """Planes further apart than the target (cubic fcc has them 0.5 a apart)
    must be split into the fewest equal slices no thicker than the target, not
    left as one thick slice."""
    atoms = bulk("Au", cubic=True)

    result = commensurate_slice_thickness(atoms, target_thickness=1.0)

    # The planes lie on a lattice with step a / 2, which is divided into three equal
    # base steps s to fit the target. Each plane sits in the middle of a slice of one
    # base step, with an empty slice on either side; only the two slices at the cell
    # faces differ (the plane at the face is cut in two by it).
    s = atoms.cell[2, 2] / 6
    assert result == pytest.approx((s / 2, s, s, s, s, s, s / 2))
    assert len(set(result)) == 2
    assert max(result) <= 1.0 + 1e-9
    # A potential translates the atoms off the face, so every slice is a whole one.
    potential = abtem.Potential(atoms)
    assert potential.slice_thickness == pytest.approx((s,) * 6)


def test_slice_thickness_merges_planes_closer_than_tolerance():
    """Two atoms much closer together than `tolerance` must be recognized as
    a single plane even when they straddle what would be a fixed-grid
    rounding boundary."""
    atoms = _atoms_at_z([0.099, 0.101, 1.1, 2.1], cell_z=3.0)

    result = commensurate_slice_thickness(atoms, target_thickness=1.2, tolerance=0.2)

    # A spurious boundary at 0.2 (from rounding 0.099 and 0.101 into
    # different tolerance-wide bins) would split the first slice into two.
    assert len(result) == 4
    assert result == pytest.approx((0.6, 1.0, 1.0, 0.4))


@pytest.mark.parametrize("target", [0.5, 1.0, 1.7, 3.0])
@pytest.mark.parametrize(
    "atoms",
    [
        bulk("Si", cubic=True) * (1, 1, 3),
        bulk("Au", cubic=True) * (1, 1, 2),
        bulk("Cu", cubic=True) * (2, 2, 3),
        bulk("Mg", "hcp", orthorhombic=True) * (1, 1, 2),
    ],
    ids=["Si", "Au", "Cu", "Mg"],
)
def test_slice_limits_never_cut_an_atom(atoms, target):
    """A limit on an atom splits it between two slices, which smears its potential
    along the beam when the projection is finite and, under frozen phonons, hands
    a random part of the plane to either side."""
    result = commensurate_slice_thickness(atoms, target_thickness=target)

    cell_z = atoms.cell[2, 2]
    # The cell faces are limits too and cut a plane that sits on them; that is the one
    # exception, and the neighbouring slices see the two halves.
    limits = np.cumsum(result)[:-1]
    z = atoms.positions[:, 2] % cell_z
    distance = np.abs(z[None] - limits[:, None])
    distance = np.minimum(distance, cell_z - distance)
    assert distance.min() > 0.05
    assert max(result) <= target * (1 + 1e-9)
    assert sum(result) == pytest.approx(cell_z)


@pytest.mark.parametrize("target", [0.5, 1.0, 1.7, 3.0])
@pytest.mark.parametrize(
    "atoms",
    [bulk("Si", cubic=True) * (2, 2, 6), bulk("Au", cubic=True) * (2, 2, 3)],
    ids=["Si", "Au"],
)
def test_lattice_slicing_has_one_thickness_but_the_faces(atoms, target):
    """Planes on a lattice give equal slices, bit for bit, except the two at the cell
    faces, so the free-space propagator (cached on the thickness) is computed at most
    three times, not once per slice."""
    result = commensurate_slice_thickness(atoms, target_thickness=target)

    assert len(set(result)) <= 3
    assert len(set(result[1:-1])) == 1


def test_free_space_propagator_is_computed_at_most_three_times(monkeypatch):
    """A plane wave through a Si potential with planes further apart than the
    target hits the propagator cache on every slice but the faces: the first
    slice, the equal ones, and the last."""
    from abtem.multislice import FreeSpacePropagator

    calls = []
    original = FreeSpacePropagator._calculate_array

    def counting(waves, thickness, *args, **kwargs):
        calls.append(thickness)
        return original(waves, thickness, *args, **kwargs)

    monkeypatch.setattr(FreeSpacePropagator, "_calculate_array", staticmethod(counting))

    atoms = bulk("Si", cubic=True) * (1, 1, 6)
    potential = abtem.Potential(atoms, sampling=0.25, projection="infinite")
    abtem.PlaneWave(energy=100e3).multislice(potential).compute()

    assert len(potential.slice_thickness) > 10
    assert len(calls) <= 3


# ── AtomsEnsemble: commensurability search must be skipped ──────────────────
def test_atoms_ensemble_skips_the_commensurate_search():
    """A multi-configuration `AtomsEnsemble` has no single reference lattice to
    detect commensurability against: each configuration is an independent MD
    snapshot, and `frozen_phonons.atoms` is only the first frame. The grid and
    the slicing must fall back to the plain non-commensurate
    behaviour (as already used for non-periodic structures) rather than
    search for commensurate planes in one arbitrary frame."""
    single = _si().repeat((2, 2, 2))
    # Perturb one axis so the target sampling doesn't already divide the
    # extent evenly, which would make the commensurate and plain fallback
    # gpts coincide by chance and defeat the point of this test.
    single.cell[0, 0] += 0.13

    trajectory = [single, single.copy()]
    # Pin the option: the expected gpts below are the default mode's.
    with abtem.config.set({"grid.round-to-fast-fft": "auto"}):
        ensemble_pot = abtem.Potential(trajectory)

    extent_x, extent_y = float(single.cell[0, 0]), float(single.cell[1, 1])
    # The ensemble path uses the plain target sampling (no commensurate
    # search), rounded up to a fast FFT size like every grid abTEM derives.
    from abtem.core.fft import next_fast_fft_size

    expected_gpts = (
        next_fast_fft_size(int(np.ceil(extent_x / 0.05))),
        next_fast_fft_size(int(np.ceil(extent_y / 0.05))),
    )
    assert ensemble_pot.gpts == expected_gpts

    # commensurate_gpts on the same cell/positions should NOT match the plain
    # target-derived fallback -- confirm they actually differ here, so this
    # test would catch a regression to commensurability search.
    commensurate = commensurate_gpts(
        (extent_x, extent_y), single.positions, target_sampling=0.05
    )
    assert commensurate != expected_gpts

    cell_z = float(single.cell[2, 2])
    n_slices = int(np.ceil(cell_z / 1.0))
    assert ensemble_pot.num_slices == n_slices
    assert np.allclose(ensemble_pot.slice_thickness, cell_z / n_slices)

    # Same behaviour when explicitly wrapped in AtomsEnsemble rather than a
    # plain list.
    with abtem.config.set({"grid.round-to-fast-fft": "auto"}):
        explicit_pot = abtem.Potential(abtem.AtomsEnsemble(trajectory))
    assert explicit_pot.gpts == expected_gpts
    assert explicit_pot.num_slices == n_slices


def test_atoms_ensemble_single_config_still_uses_commensurate_search():
    """A single-configuration `AtomsEnsemble` is unambiguous -- that one frame
    *is* the configuration, e.g. when a static structure is wrapped in an
    `AtomsEnsemble` purely for API uniformity (as `strategies/potentials.py`'s
    `md_frozen_phonons` does for `min_configs=1`). It must get the same
    commensurate grid/slicing as passing the bare `Atoms` directly, not the
    non-commensurate ensemble fallback."""
    single = _si().repeat((2, 2, 2))
    single.cell[0, 0] += 0.13

    plain_pot = abtem.Potential(single)
    ensemble_pot = abtem.Potential(abtem.AtomsEnsemble([single]))

    assert ensemble_pot.gpts == plain_pot.gpts
    assert ensemble_pot.slice_thickness == plain_pot.slice_thickness


def _perturbed_si():
    base = bulk("Si", cubic=True) * (1, 1, 2)
    # Off the target sampling, so the commensurate and plain grids differ.
    base.cell[0, 0] += 0.13
    return base


@pytest.mark.parametrize("device", ["cpu", gpu])
@pytest.mark.parametrize("extra_kwargs", [{"gpts": 64}, {"sampling": 0.05}])
@pytest.mark.parametrize("shape", [(2, 3), (2, 1)])
def test_energy_resolved_ensemble_slices_like_atoms_ensemble(
    device, extra_kwargs, shape
):
    """`EnergyResolvedAtomsEnsemble` and per-energy `AtomsEnsemble` runs hold the
    same independent snapshots, so they are sliced (and gridded) the same way:
    neither searches for commensurate planes in the first frame. This holds for
    several energies with one displaced snapshot each, too."""
    base = _perturbed_si()
    snapshots = jittered_snapshots(shape, base=base)

    kwargs = dict(slice_thickness=2, device=device, **extra_kwargs)
    resolved = abtem.Potential(
        abtem.EnergyResolvedAtomsEnsemble(
            snapshots, energies=[10.0, 20.0], ensemble_mean=True
        ),
        **kwargs,
    )

    cell_z = float(base.cell[2, 2])
    n_slices = int(np.ceil(cell_z / 2))
    assert resolved.num_slices == n_slices
    assert np.allclose(resolved.slice_thickness, cell_z / n_slices)
    for row in snapshots:
        # A lone snapshot is a structure of its own and would be searched, so the
        # per-energy reference has to hold several.
        per_energy = abtem.Potential(
            abtem.AtomsEnsemble([*row, row[0].copy()], ensemble_mean=True), **kwargs
        )
        assert per_energy.num_slices == resolved.num_slices
        assert np.allclose(per_energy.slice_thickness, resolved.slice_thickness)
        assert per_energy.gpts == resolved.gpts


@pytest.mark.parametrize("device", ["cpu", gpu])
def test_energy_resolved_ensemble_single_snapshot_still_uses_commensurate_search(
    device,
):
    """One energy and one configuration is a single structure, as for a
    single-configuration `AtomsEnsemble`: the commensurate search stays on."""
    base = _perturbed_si()

    plain = abtem.Potential(base, slice_thickness=2, device=device)
    resolved = abtem.Potential(
        abtem.EnergyResolvedAtomsEnsemble([[base]], energies=[10.0]),
        slice_thickness=2,
        device=device,
    )

    assert resolved.gpts == plain.gpts
    assert np.allclose(resolved.slice_thickness, plain.slice_thickness)


# ── the defaults are commensurate targets that yield to the waves ────────────
def _gold():
    return bulk("Au", cubic=True).repeat((2, 2, 2))


def test_default_slice_thickness_and_sampling_are_the_configured_targets():
    default = abtem.Potential(_gold())
    explicit = abtem.Potential(_gold(), sampling=0.05, slice_thickness=1.0)

    assert default.slice_thickness == pytest.approx(explicit.slice_thickness)
    assert default.slice_thickness == pytest.approx(
        commensurate_slicing(_gold(), 1.0)[0]
    )
    assert default.gpts == explicit.gpts == (168, 168)
    assert default.grid.gpts_is_default
    assert not explicit.grid.gpts_is_default


def test_configured_targets_are_used_when_none_are_given():
    with abtem.config.set(
        {"potential.sampling": 0.1, "potential.slice-thickness": 2.1}
    ):
        configured = abtem.Potential(_gold())
    explicit = abtem.Potential(_gold(), sampling=0.1, slice_thickness=2.1)

    assert configured.gpts == explicit.gpts
    assert configured.slice_thickness == pytest.approx(explicit.slice_thickness)
    assert max(configured.slice_thickness) <= 2.1
    assert configured.grid.gpts_is_default


@pytest.mark.parametrize("device", ["cpu", gpu])
def test_waves_without_a_grid_adopt_the_default_potential_grid(device):
    potential = abtem.Potential(_gold(), device=device)
    waves = abtem.PlaneWave(energy=200e3, device=device).multislice(potential)

    assert waves.gpts == potential.gpts == (168, 168)


@pytest.mark.parametrize("device", ["cpu", gpu])
@pytest.mark.parametrize(
    "grid_kwargs, expected_gpts",
    [({"gpts": 100}, (100, 100)), ({"sampling": 0.1}, (82, 82))],
)
def test_explicit_waves_grid_overrides_the_default_potential_grid(
    device, grid_kwargs, expected_gpts
):
    potential = abtem.Potential(_gold(), device=device)
    waves = abtem.PlaneWave(energy=200e3, device=device, **grid_kwargs).multislice(
        potential
    )

    assert waves.gpts == potential.gpts == expected_gpts


@pytest.mark.parametrize("device", ["cpu", gpu])
@pytest.mark.parametrize("grid_kwargs", [{"gpts": 100}, {"sampling": 0.1}])
def test_explicit_potential_sampling_is_not_overridden_by_the_waves(
    device, grid_kwargs, recwarn
):
    potential = abtem.Potential(_gold(), sampling=0.05, device=device)
    waves = abtem.PlaneWave(energy=200e3, device=device, **grid_kwargs)

    exit_waves = waves.multislice(potential)

    assert exit_waves.gpts == (168, 168)
    assert not [w for w in recwarn if issubclass(w.category, UserWarning)]


@pytest.mark.parametrize("device", ["cpu", gpu])
def test_waves_that_adopted_a_grid_do_not_count_as_explicit(device, recwarn):
    """A probe reused with a second potential has a grid only because it took one
    from the first; that is not an explicit request to override the grid of a
    default potential."""
    first = abtem.Potential(_gold(), device=device)
    second = abtem.Potential(bulk("Au", cubic=True).repeat((3, 3, 1)), device=device)
    probe = abtem.Probe(energy=200e3, semiangle_cutoff=20, device=device)

    probe.grid.match(first)
    probe.grid.match(second)

    assert probe.gpts == second.gpts
    assert second.grid.gpts_is_default
    assert not [w for w in recwarn if issubclass(w.category, UserWarning)]


@pytest.mark.parametrize("device", ["cpu", gpu])
def test_probe_matched_to_a_default_potential_adopts_its_grid(device):
    potential = abtem.Potential(_gold(), device=device)
    probe = abtem.Probe(energy=200e3, semiangle_cutoff=20, device=device)

    probe.grid.match(potential)
    measurement = probe.scan(
        potential,
        scan=abtem.GridScan((0, 0), (4, 4), sampling=2.0),
        detectors=abtem.AnnularDetector(50, 200),
    )

    assert probe.gpts == potential.gpts == (168, 168)
    assert measurement.shape == (2, 2)


def test_default_slicing_and_grid_of_a_structure_without_atoms():
    empty = _gold()[:0]

    potential = abtem.Potential(empty)

    assert sum(potential.slice_thickness) == pytest.approx(empty.cell[2, 2])
    assert potential.gpts is not None


# ── targets are upper bounds ─────────────────────────────────────────────────
@pytest.mark.parametrize(
    "make_atoms",
    [
        lambda: _si() * (3, 3, 2),
        lambda: _au() * (2, 2, 2),
        lambda: _tio2_rutile() * (3, 3, 2),
        lambda: _gan_wurtzite(),
        lambda: _mos2(),
        lambda: _srtio3() * (2, 2, 2),
    ],
    ids=["Si", "Au", "rutile", "GaN", "MoS2", "SrTiO3"],
)
@pytest.mark.parametrize(
    "sampling, slice_thickness", [(0.02, 0.4), (0.05, 1.0), (0.2, 2.5)]
)
def test_grid_and_slices_are_never_coarser_than_requested(
    make_atoms, sampling, slice_thickness
):
    potential = abtem.Potential(
        make_atoms(), sampling=sampling, slice_thickness=slice_thickness
    )

    assert max(potential.sampling) <= sampling * (1 + 1e-9)
    assert max(potential.slice_thickness) <= slice_thickness * (1 + 1e-9)


@pytest.mark.parametrize("n_periods", [150, 180, 199, 250, 450])
def test_commensurate_gpts_never_coarser_and_bounded_in_cost(n_periods):
    # Planes about as fine as the target: the commensurate grid nearest the
    # target was up to 1.5 times coarser than it. The coarsest commensurate grid
    # that meets the target can have twice the points, so beyond 15 % more the
    # plain grid is used.
    extent = 10.0
    planes = np.arange(n_periods) * extent / n_periods
    positions = np.stack([planes, planes, np.zeros_like(planes)], axis=1)

    gpts = commensurate_gpts(
        (extent, extent), positions, target_sampling=0.05, round_to_fast_fft=False
    )

    for n in gpts:
        assert extent / n <= 0.05 * (1 + 1e-9)
        assert n <= 200 * 1.15
        assert n % n_periods == 0 or n == 200


# ── explicit control: gpts and num_slices ────────────────────────────────────
def test_num_slices_divides_the_height_into_equal_slices():
    atoms = _si() * (2, 2, 3)

    potential = abtem.Potential(atoms, num_slices=7)

    assert potential.slice_thickness == pytest.approx((atoms.cell[2, 2] / 7,) * 7)


def test_num_slices_follows_the_plane_and_the_box():
    atoms = _srtio3() * (2, 3, 4)
    a = _srtio3().cell[0, 0]

    in_plane = abtem.Potential(atoms, plane="xz", num_slices=5)
    in_box = abtem.Potential(_srtio3(), box=(2 * a, 3 * a, 4 * a), num_slices=5)

    assert sum(in_plane.slice_thickness) == pytest.approx(atoms.cell[1, 1])
    assert in_box.slice_thickness == pytest.approx((4 * a / 5,) * 5)


@pytest.mark.parametrize("num_slices", [0, -1, 2.5, True, "4"])
def test_invalid_num_slices_raises(num_slices):
    with pytest.raises(ValueError, match="num_slices"):
        abtem.Potential(_si(), num_slices=num_slices)


def test_slice_thickness_and_num_slices_are_exclusive():
    with pytest.raises(ValueError, match="either slice_thickness or num_slices"):
        abtem.Potential(_si(), slice_thickness=1.0, num_slices=4)


def test_gpts_and_slice_thickness_sequences_are_used_exactly():
    atoms = _si() * (2, 2, 1)
    thicknesses = (1.0, 2.0, atoms.cell[2, 2] - 3.0)

    potential = abtem.Potential(atoms, gpts=(101, 103), slice_thickness=thicknesses)

    assert potential.gpts == (101, 103)
    assert potential.slice_thickness == pytest.approx(thicknesses)


# ── commensurate=False ───────────────────────────────────────────────────────
def test_without_commensurability_the_grid_and_slices_are_plain():
    atoms = _si() * (3, 3, 2)
    extent = atoms.cell[0, 0]

    explicit = abtem.Potential(
        atoms, sampling=0.05, slice_thickness=1.0, commensurate=False
    )
    default = abtem.Potential(atoms, commensurate=False)

    # As `Grid` derives it from the sampling, and `slice_thickness` divides the
    # height, before commensurability was introduced.
    plain = abtem.core.grid.Grid(extent=(extent, extent), sampling=0.05).gpts
    n = int(np.ceil(atoms.cell[2, 2] / 1.0))
    for potential in (explicit, default):
        assert potential.gpts == plain
        assert potential.slice_thickness == pytest.approx((atoms.cell[2, 2] / n,) * n)
    assert default.grid.gpts_is_default
    assert not explicit.grid.gpts_is_default


# ── input forms ──────────────────────────────────────────────────────────────
def test_array_sampling_and_slice_thickness_are_accepted():
    atoms = _si() * (2, 2, 2)
    reference = abtem.Potential(atoms, sampling=(0.05, 0.04), slice_thickness=0.9)
    thicknesses = np.full(4, atoms.cell[2, 2] / 4)

    from_arrays = abtem.Potential(
        atoms, sampling=np.array([0.05, 0.04]), slice_thickness=np.float64(0.9)
    )
    sequence = abtem.Potential(atoms, slice_thickness=thicknesses)

    assert from_arrays.gpts == reference.gpts
    assert from_arrays.slice_thickness == reference.slice_thickness
    assert sequence.slice_thickness == pytest.approx(tuple(thicknesses))


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"sampling": "auto"}, "sampling must be one or two positive"),
        ({"slice_thickness": "auto"}, "slice_thickness must be a positive number"),
        ({"sampling": True}, "sampling must be one or two positive"),
        ({"slice_thickness": True}, "slice_thickness must be a positive number"),
        ({"sampling": -0.05}, "positive"),
        ({"sampling": (0.05, 0.05, 0.05)}, "one or two"),
        ({"slice_thickness": 0.0}, "positive"),
    ],
)
def test_invalid_targets_raise(kwargs, match):
    with pytest.raises(ValueError, match=match):
        abtem.Potential(_si(), **kwargs)


@pytest.mark.parametrize(
    "key, value, match",
    [
        ("potential.slice-thickness", [0.05, 0.05], "potential.slice-thickness"),
        ("potential.slice-thickness", True, "potential.slice-thickness"),
        ("potential.slice-thickness", "auto", "potential.slice-thickness"),
        ("potential.sampling", True, "potential.sampling"),
        ("potential.sampling", -1.0, "potential.sampling"),
    ],
)
def test_invalid_configured_targets_name_the_configuration_key(key, value, match):
    with abtem.config.set({key: value}):
        with pytest.raises(ValueError, match=match):
            abtem.Potential(_si())


# ── periodicity is that of the potential's axes ──────────────────────────────
def _si_wire():
    # Periodic along x only, with vacuum around it.
    wire = _si() * (3, 1, 1)
    wire.center(vacuum=6.0, axis=(1, 2))
    wire.pbc = (True, False, False)
    return wire


def test_slices_are_commensurate_along_a_periodic_beam_direction_of_a_plane():
    # Viewed along the wire ("yz"), the beam runs along the periodic x of the
    # atoms: the slices are commensurate with its planes (a / 4 apart), which they
    # enclose rather than end on, and no thicker than the default target.
    wire = _si_wire()

    potential = abtem.Potential(wire, plane="yz")

    a = _si().cell[0, 0]
    assert sum(potential.slice_thickness) == pytest.approx(3 * a)
    assert max(potential.slice_thickness) <= 1.0 + 1e-9
    limits = np.cumsum((0.0,) + potential.slice_thickness)
    # The potential translates its atoms along z, so the planes are the translated
    # ones.
    planes = (a / 4 * np.arange(12) + potential.z_shift) % (3 * a)
    assert np.min(np.abs(limits[1:-1, None] - planes[None])) > 0.1


def test_grid_is_commensurate_only_along_periodic_axes():
    wire = _si_wire()
    from abtem.core.fft import next_fast_fft_size

    potential = abtem.Potential(wire)

    x, y = potential.extent
    commensurate = commensurate_gpts((x, y), wire.positions, target_sampling=0.05)
    assert potential.gpts[0] == commensurate[0]
    assert potential.gpts[1] == next_fast_fft_size(int(np.ceil(y / 0.05)))
    # Along z the wire is not periodic, so its slices are uniform.
    n = int(np.ceil(wire.cell[2, 2]))
    assert potential.slice_thickness == pytest.approx((wire.cell[2, 2] / n,) * n)


# ── other builders ───────────────────────────────────────────────────────────
def test_lazily_read_trajectory_gets_the_plain_default_grid():
    import dask

    atoms = _si() * (2, 2, 1)
    trajectory = abtem.AtomsEnsemble(
        [dask.delayed(atoms.copy)() for _ in range(2)], cell=atoms.cell
    )

    potential = abtem.Potential(trajectory)

    assert potential.grid.gpts_is_default
    assert potential.slice_thickness == pytest.approx((atoms.cell[2, 2] / 6,) * 6)


@pytest.mark.parametrize("kwargs", [{}, {"sampling": 0.1, "slice_thickness": 0.5}])
def test_magnetic_fields_are_sliced_and_sampled_as_the_potential(kwargs):
    from abtem.magnetism.iam import MagneticField, VectorPotential

    atoms = _fe() * (2, 2, 2)
    potential = abtem.Potential(atoms, **kwargs)

    for field in (MagneticField(atoms, **kwargs), VectorPotential(atoms, **kwargs)):
        assert field.gpts == potential.gpts
        assert field.slice_thickness == potential.slice_thickness
        assert field.grid.gpts_is_default == potential.grid.gpts_is_default


def test_a_rebuilt_potential_keeps_the_resolved_grid_and_slices():
    atoms = _si() * (2, 2, 2)
    potential = abtem.Potential(
        abtem.FrozenPhonons(atoms, 2, sigmas=0.05, seed=1), num_slices=5
    )

    array = potential.build(lazy=True).compute()

    assert array.shape[:2] == (2, 5)
    assert array.gpts == potential.gpts


def _mean_haadf(potential, scan_extent, device):
    probe = abtem.Probe(energy=200e3, semiangle_cutoff=20, device=device)
    probe.grid.match(potential)
    scan = abtem.GridScan(start=(0, 0), end=scan_extent, gpts=(3, 3), endpoint=False)
    detector = abtem.AnnularDetector(inner=50, outer=120)
    measurement = probe.scan(potential, scan=scan, detectors=detector).compute()
    return float(np.mean(measurement.to_cpu().array))


@pytest.mark.parametrize("device", ["cpu", gpu])
def test_crystal_potential_tile_boundaries_do_not_bias_finite_haadf(device):
    """The unit moves its atoms off the cell face, so no plane is cut by it and
    the planes act at their spacing from the next one also across the boundary
    between two tiles: the finite-projection HAADF of six tiles stays within a few
    percent of the same crystal sliced at 0.1 Å."""
    unit_atoms = bulk("Si", cubic=True) * (2, 2, 1)
    # The grid must cover the detector: the antialiasing cutoff of a 200 keV probe is
    # 148 mrad at this grid, beyond the 120 mrad outer angle.
    gpts = (192, 192)
    scan_extent = (unit_atoms.cell[0, 0] / 2, unit_atoms.cell[1, 1] / 2)

    unit = abtem.Potential(
        unit_atoms,
        gpts=gpts,
        slice_thickness=1.0,
        projection="finite",
        device=device,
    )
    # The unit translates its atoms off the cell face, and the reference stacks them
    # as they are, so that both hold the same crystal.
    reference = abtem.Potential(
        unit.get_transformed_atoms(translate=True) * (1, 1, 6),
        gpts=gpts,
        slice_thickness=0.1,
        projection="finite",
        commensurate=False,
        device=device,
    )
    # The periodic stack, which is what the reference is; correct_surfaces would
    # (by design) remove the periodic images beyond the outer surfaces.
    crystal = abtem.CrystalPotential(
        unit, repetitions=(1, 1, 6), correct_surfaces=False
    )

    expected = _mean_haadf(reference, scan_extent, device)
    result = _mean_haadf(crystal, scan_extent, device)

    assert result == pytest.approx(expected, rel=0.03)


def test_planes_with_lattice_like_spacings_off_the_lattice_use_the_midpoint_rule():
    """Every spacing is within 5 % of the smallest, but the planes drift off the
    lattice of the mean step by 0.2 Å, so a half-step limit could fall on a plane."""
    from abtem.slicing import _lattice_pieces, _plane_lattice_periods

    planes = np.cumsum([0.0] + [1.0] * 10 + [1.04] * 9)
    cell_z = 20.4

    assert _plane_lattice_periods(planes, cell_z) == 20
    assert _lattice_pieces(planes, cell_z, 1.0) is None

    atoms = _atoms_at_z(planes, cell_z=cell_z)
    result = commensurate_slice_thickness(atoms, target_thickness=1.0)
    assert sum(result) == pytest.approx(cell_z)
    assert max(result) <= 1.0 + 1e-9


def test_planes_closer_than_the_tolerance_are_not_a_lattice():
    from abtem.slicing import _plane_lattice_periods

    assert _plane_lattice_periods(np.array([0.0, 0.0005, 2.0]), 4.0) is None


# ── a plane on the entrance face (issue #741) ───────────────────────────────
def _planes_at_slice_centres(atoms, slice_thickness, base_step):
    """Whether each atom lies in the middle of one of the base steps that make up a
    slice: its distance to the nearest slice limit is a whole number of base steps
    plus half of one."""
    limits = np.concatenate([[0.0], np.cumsum(slice_thickness)])
    z = atoms.positions[:, 2] % atoms.cell[2, 2]
    offset = (z[:, None] - limits[None]) / base_step
    return bool(np.all(np.abs(offset - np.floor(offset) - 0.5).min(axis=1) < 1e-6))


def _lattice(atoms, target):
    """The lattice step d and the base step s of the planes of a Si crystal."""
    d = atoms.cell[2, 2] / 16
    return d, d if d <= target else d / np.ceil(d / target)


def _face_clearance(atoms):
    """How far the nearest plane is from a cell face, taking the cell as periodic."""
    z = atoms.positions[:, 2] % atoms.cell[2, 2]
    return float(np.minimum(z, atoms.cell[2, 2] - z).min())


@pytest.mark.parametrize("target", [0.25, 0.5, 1.0, 2.0])
def test_a_plane_on_the_face_is_moved_off_it_to_have_a_whole_slice(target):
    """The plane at z = 0 of an ASE crystal gets the half slice [0, s / 2), and acts
    s / 2 from the next plane instead of s. Translating the atoms puts every plane in
    the middle of a base step, a whole slice, and at least `FACE_CLEARANCE` from the
    faces where the planes are that far apart: with fine slices that takes more
    than half a base step."""
    atoms = bulk("Si", cubic=True) * (1, 1, 4)
    d, s = _lattice(atoms, target)

    thickness, shift = commensurate_slicing(atoms, target_thickness=target)

    assert len(set(thickness)) == 1
    assert sum(thickness) == pytest.approx(atoms.cell[2, 2])
    shifted = atoms.copy()
    shifted.positions[:, 2] += shift
    assert _planes_at_slice_centres(shifted, thickness, s)
    # the farthest a plane can be from the faces in the middle of a base step
    centres = (np.arange(round(d / s)) + 0.5) * s
    best = np.max(np.minimum(centres, d - centres))
    required = min(max(s / 2, FACE_CLEARANCE), d / 2)
    assert _face_clearance(shifted) >= min(required, best) - 1e-9
    # The slicing of the atoms as they are is unchanged: half slices at the faces.
    unshifted = commensurate_slice_thickness(atoms, target_thickness=target)
    assert len(set(unshifted)) > 1


def test_a_crystal_with_its_planes_in_a_base_step_is_not_translated():
    atoms = bulk("Si", cubic=True) * (1, 1, 4)
    d = atoms.cell[2, 2] / 16
    atoms.positions[:, 2] += d / 2

    thickness, shift = commensurate_slicing(atoms, target_thickness=2.0)

    assert shift == 0.0
    assert thickness == commensurate_slice_thickness(atoms, target_thickness=2.0)


@pytest.mark.parametrize("offset", [0.1, 0.3, 0.45, 0.55, 0.7, 0.9])
def test_every_offset_of_the_planes_ends_in_the_same_frame_up_to_the_lattice(offset):
    """The translation is the least that puts the planes in the middle of a base
    step, so the result of a crystal and of the same crystal translated by a lattice
    step is the same, and no offset makes the crystal jump by more than a base step."""
    atoms = bulk("Si", cubic=True) * (1, 1, 4)
    d = atoms.cell[2, 2] / 16
    atoms.positions[:, 2] += offset * d
    again = atoms.copy()
    again.positions[:, 2] += d

    thickness, shift = commensurate_slicing(atoms, target_thickness=2.0)
    thickness_again, shift_again = commensurate_slicing(again, target_thickness=2.0)

    assert thickness == thickness_again
    assert shift == pytest.approx(shift_again, abs=1e-9)
    assert abs(shift) <= d / 2 + 1e-9
    placed = (atoms.positions[:, 2] + shift) % atoms.cell[2, 2]
    assert np.all(np.isclose((placed / d) % 1.0, 0.5))


def test_a_plane_just_below_the_exit_face_is_moved_like_one_just_above_the_entrance():
    """`_planes` folds a plane within the tolerance below the cell to just below the
    entrance face, where the face cuts it too: the crystals a rounding error either
    side of the face are the same crystal, translated by a lattice step."""
    d = bulk("Si", cubic=True).cell[2, 2] / 4
    results = {}
    for name, dz in (("above", 1e-3), ("below", -1e-3)):
        atoms = bulk("Si", cubic=True) * (2, 2, 6)
        atoms.translate((0, 0, dz))
        atoms.wrap()
        results[name] = commensurate_slicing(atoms, target_thickness=2.0)

    assert results["above"][0] == results["below"][0]
    assert len(set(results["below"][0])) == 1
    # translated to the same place: half a lattice step above the face
    for translation in (1e-3, -1e-3):
        atoms = bulk("Si", cubic=True) * (2, 2, 6)
        atoms.translate((0, 0, translation))
        atoms.wrap()
        shift = commensurate_slicing(atoms, target_thickness=2.0)[1]
        placed = (atoms.positions[:, 2] + shift) % atoms.cell[2, 2]
        assert np.allclose((placed / d) % 1.0, 0.5)


@pytest.mark.parametrize("vacuum", [10.0, 20.0])
def test_a_slab_with_vacuum_is_moved_only_to_clear_the_faces(vacuum):
    """Planes that are not on a lattice (a slab with vacuum) are moved the least that
    keeps the first one half a slice or `FACE_CLEARANCE` from the face, not into the
    middle of the cell."""
    slab = bulk("Si", cubic=True) * (2, 2, 3)
    slab.cell[2, 2] += vacuum
    # a plane on the face needs the least that clears it
    thickness, shift = commensurate_slicing(slab, target_thickness=1.0)
    assert shift == pytest.approx(FACE_CLEARANCE)
    assert sum(thickness) == pytest.approx(slab.cell[2, 2])
    # a slab that is far from the faces is not moved
    deeper = slab.copy()
    deeper.positions[:, 2] += vacuum / 2
    assert commensurate_slicing(deeper, target_thickness=1.0)[1] == 0.0
    # and one that is near the exit face is moved away from it
    near_exit = slab.copy()
    near_exit.positions[:, 2] += slab.cell[2, 2] - near_exit.positions[:, 2].max() - 0.1
    shift = commensurate_slicing(near_exit, target_thickness=1.0)[1]
    assert shift < 0
    placed = near_exit.positions[:, 2] + shift
    assert slab.cell[2, 2] - placed.max() >= FACE_CLEARANCE - 1e-9


@pytest.mark.parametrize("target", [0.25, 0.5, 1.0, 2.0])
def test_frozen_phonons_do_not_wrap_atoms_of_the_face_plane_at_any_slicing(target):
    """The translation keeps the planes at least `FACE_CLEARANCE` from the faces, so a
    displacement of 0.1 Å (a few standard deviations) leaves every atom of the plane
    that was on the face in its cell, also with the fine slicing of a convergence
    study (it was 12.8 % of them with half a base step at 0.25 Å)."""
    atoms = bulk("Si", cubic=True) * (2, 2, 2)
    face = np.isclose(atoms.positions[:, 2], 0.0)
    wrapped = 0
    for seed in range(60):
        configuration = abtem.Potential(
            abtem.FrozenPhonons(atoms, 1, sigmas=0.1, seed=seed),
            gpts=32,
            slice_thickness=target,
        )
        placed = configuration._configuration()[0].positions[:, 2]
        wrapped += int(np.sum(np.abs(placed[face] - configuration.z_shift) > 0.5))
    assert wrapped == 0


def test_translated_atoms_are_sliced_with_no_further_translation():
    atoms = bulk("Si", cubic=True) * (1, 1, 4)
    thickness, shift = commensurate_slicing(atoms, target_thickness=2.0)
    atoms.positions[:, 2] = (atoms.positions[:, 2] + shift) % atoms.cell[2, 2]

    assert commensurate_slicing(atoms, target_thickness=2.0) == (thickness, 0.0)


def test_planes_that_are_not_on_a_lattice_are_translated_to_be_symmetric_in_the_cell():
    """The face cuts the slice of the first (or last) plane short. The midpoint of
    the gap between the last plane and the image of the first one is put on the face."""
    atoms = _atoms_at_z([0.0, 1.0, 2.3], cell_z=3.5)

    thickness, shift = commensurate_slicing(atoms, target_thickness=1.5)

    assert shift == pytest.approx((3.5 - 2.3 - 0.0) / 2)
    shifted = atoms.copy()
    shifted.positions[:, 2] += shift
    limits = np.cumsum(thickness)[:-1]
    z = shifted.positions[:, 2]
    assert np.abs(z[None] - limits[:, None]).min() > 0.1
    assert sum(thickness) == pytest.approx(3.5)


def test_a_potential_places_its_atoms_translated_and_leaves_the_given_ones():
    atoms = bulk("Si", cubic=True) * (2, 2, 2)
    given = atoms.copy()

    potential = abtem.Potential(atoms, slice_thickness=2.0, gpts=32)

    shift = commensurate_slicing(given, 2.0)[1]
    assert shift > 0
    assert potential.z_shift == pytest.approx(shift)
    assert atoms == given
    assert potential.frozen_phonons.atoms == given
    expected = (given.positions[:, 2] + shift) % given.cell[2, 2]
    placed = potential.get_transformed_atoms(translate=True)
    assert placed.positions[:, 2] == pytest.approx(expected)
    assert len(set(potential.slice_thickness)) == 1
    # A copy keeps the slices and the translation, and does not translate again.
    copied = potential.copy()
    assert copied.slice_thickness == potential.slice_thickness
    assert copied.z_shift == potential.z_shift
    assert copied.get_transformed_atoms(translate=True).positions == pytest.approx(
        placed.positions
    )


def test_a_given_z_shift_is_used_as_it_is():
    atoms = bulk("Si", cubic=True) * (2, 2, 2)

    none = abtem.Potential(atoms, slice_thickness=2.0, gpts=32, z_shift=0.0)
    some = abtem.Potential(atoms, slice_thickness=2.0, gpts=32, z_shift=0.3)

    assert none.z_shift == 0.0
    assert len(set(none.slice_thickness)) > 1
    assert some.z_shift == 0.3
    assert some.get_transformed_atoms(translate=True).positions[:, 2] == pytest.approx(
        (atoms.positions[:, 2] + 0.3) % atoms.cell[2, 2]
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"slice_thickness": (10.86 / 11,) * 11},
        {"num_slices": 11},
        {"commensurate": False, "slice_thickness": 1.0},
        {"periodic": False, "slice_thickness": 2.0},
    ],
    ids=["tuple", "num_slices", "not-commensurate", "non-periodic"],
)
def test_atoms_are_translated_only_by_the_commensurate_slicing_of_a_periodic_cell(
    kwargs,
):
    atoms = bulk("Si", cubic=True) * (2, 2, 2)

    potential = abtem.Potential(atoms, gpts=32, **kwargs)

    assert potential.z_shift == 0.0


@pytest.mark.parametrize("projection", ["infinite", "finite"])
@pytest.mark.parametrize("height", [8.22, 12.29, 13.77])
def test_a_box_cut_from_a_crystal_keeps_its_first_plane(height, projection):
    """The last plane is just below the exit face, closer than the tolerance to the
    image of the plane at z = 0. Atoms cut out of the crystal are not wrapped, so a
    translation chosen for that merged plane moved the first one out of the box."""
    kwargs = dict(
        gpts=32, box=(5.43, 5.43, height), periodic=False, projection=projection
    )
    potential = abtem.Potential(bulk("Si", cubic=True), **kwargs)
    plain = abtem.Potential(bulk("Si", cubic=True), commensurate=False, **kwargs)

    assert potential.z_shift == 0.0
    z = potential.get_transformed_atoms(translate=True).positions[:, 2]
    # a finite projection also holds the atoms around the box
    assert np.abs(z).min() == pytest.approx(0.0, abs=1e-9)
    total = potential.build(lazy=False).array.sum()
    assert total == pytest.approx(plain.build(lazy=False).array.sum(), rel=1e-4)


@pytest.mark.parametrize("case", ["finite", "frozen-phonons", "vacancy", "vacuum"])
def test_slices_of_another_potential_without_its_z_shift_warn(case):
    """`slice_thickness` of a translated potential puts slice limits on the planes of
    the atoms as given; with its `z_shift` the slices are the same."""
    atoms = bulk("Si", cubic=True) * (1, 1, 3)
    if case == "vacuum":
        atoms.cell[2, 2] += 7.3
    kwargs = dict(gpts=32, projection="finite")
    if case == "frozen-phonons":
        kwargs["projection"] = "infinite"
    potential = abtem.Potential(atoms, slice_thickness=1.0, **kwargs)
    other = atoms.copy()
    if case == "vacancy":
        del other[5]
    if case == "frozen-phonons":
        other = abtem.FrozenPhonons(atoms, 2, sigmas=0.05, seed=1)
    kwargs["slice_thickness"] = potential.slice_thickness

    with pytest.warns(UserWarning, match="z_shift"):
        abtem.Potential(other, **kwargs)

    # the tests turn warnings into errors: none of these warns
    abtem.Potential(other, z_shift=0.0, **kwargs)
    same = abtem.Potential(other, z_shift=potential.z_shift, **kwargs)
    same.copy()
    if case in ("finite", "vacuum"):
        np.testing.assert_array_equal(
            same.build(lazy=True).compute().array, potential.build(lazy=False).array
        )


def test_given_slices_that_do_not_split_a_plane_do_not_warn():
    atoms = bulk("Si", cubic=True) * (1, 1, 3)
    potential = abtem.Potential(atoms, gpts=32, slice_thickness=2.0)
    # a static infinite projection puts each plane in one slice either way
    abtem.Potential(atoms, gpts=32, slice_thickness=potential.slice_thickness)
    # the slices of the atoms as they are
    plain = abtem.Potential(atoms, gpts=32, slice_thickness=2.0, z_shift=0.0)
    kwargs = dict(gpts=32, projection="finite")
    abtem.Potential(atoms, slice_thickness=plain.slice_thickness, **kwargs)
    # and of atoms that need no translation
    placed = potential.get_transformed_atoms(translate=True)
    abtem.Potential(placed, slice_thickness=potential.slice_thickness, **kwargs)


def test_a_plane_and_a_hand_rotated_crystal_are_translated_alike():
    atoms = bulk("Si", cubic=True) * (2, 2, 2)
    rotated = atoms.copy()
    rotated.set_cell(atoms.cell[[2, 0, 1]], scale_atoms=False)
    rotated.positions = atoms.positions[:, [2, 0, 1]]

    in_plane = abtem.Potential(atoms, plane="yz", gpts=32, slice_thickness=2.0)
    by_hand = abtem.Potential(rotated, gpts=32, slice_thickness=2.0)

    assert in_plane.slice_thickness == pytest.approx(by_hand.slice_thickness)
    assert in_plane.z_shift == pytest.approx(by_hand.z_shift)


@pytest.mark.parametrize(
    "make",
    [
        lambda a: abtem.FrozenPhonons(a, num_configs=2, sigmas=0.05, seed=1),
        lambda a: abtem.AtomsEnsemble([a]),
    ],
    ids=["FrozenPhonons", "AtomsEnsemble"],
)
def test_frozen_phonons_of_a_plane_on_the_face_stay_in_the_slice_of_the_plane(make):
    """Half of the atoms of a plane on the face are displaced below it, and were
    wrapped into the empty slice at the exit, where they acted a whole cell too deep.
    With the plane in the middle of its slice every configuration has all of its
    atoms in their slice."""
    atoms = bulk("Si", cubic=True) * (2, 2, 2)
    potential = abtem.Potential(make(atoms), gpts=32, slice_thickness=2.0)

    configurations = potential.build(lazy=False).array.reshape(
        -1, potential.num_slices, 32 * 32
    )
    per_slice = configurations.sum(axis=2)

    assert np.all(per_slice > 0)
    # Every slice holds the same number of atoms (the displaced plane atoms move less
    # than a base step), so the potential is the same in every slice.
    assert per_slice.max(axis=1) / per_slice.min(axis=1) == pytest.approx(1.0, abs=0.2)


def test_the_default_slicing_has_every_plane_at_its_exact_depth():
    """Static Si [001] annular dark field at 47-84 mrad, against the same crystal
    sliced at 0.1 Å: +7 % with a half slice on the face, -1.4 % with the plane in a
    whole slice."""
    gpts = (128, 128)
    scan = abtem.CustomScan([(0.0, 0.0), (2.715, 2.715)])

    def adf(**kwargs):
        with abtem.config.set({"precision": "float64", "device": "cpu"}):
            potential = abtem.Potential(
                bulk("Si", cubic=True) * (2, 2, 8), gpts=gpts, **kwargs
            )
            probe = abtem.Probe(
                energy=200e3, semiangle_cutoff=20, extent=potential.extent, gpts=gpts
            )
            detector = abtem.AnnularDetector(inner=47, outer=84)
            measurement = probe.scan(
                potential, scan=scan, detectors=detector, lazy=False
            )
            return float(np.sum(measurement.array))

    reference = adf(slice_thickness=0.1, commensurate=False)

    assert adf(slice_thickness=2.0) == pytest.approx(reference, rel=0.03)


def _slice_of_each_atom(sites):
    """The slice that holds each atom of `sites`, by the tags the atoms carry."""
    slices = {}
    for index in range(len(sites)):
        for tag in sites[index].get_tags():
            slices[int(tag)] = index
    return [slices[tag] for tag in sorted(slices)]


@pytest.mark.parametrize("plane", ["xy", "xz"])
def test_explicit_scattering_sites_are_given_before_the_translation(plane):
    """Explicit sites are in the frame of `get_transformed_atoms()`, the given atoms
    placed in the box without the translation, as in abTEM 1.1, and go to the slices
    of the same atoms in the potential's own sites. The atoms as sliced,
    `get_transformed_atoms(translate=True)`, are the other frame."""
    from abtem.inelastic.core_loss import _extract_scattering_sites

    atoms = bulk("Si", cubic=True) * (1, 1, 2)
    atoms.set_tags(range(len(atoms)))
    potential = abtem.Potential(atoms, gpts=32, slice_thickness=2.0, plane=plane)
    assert potential.z_shift > 0.5

    own = _slice_of_each_atom(_extract_scattering_sites(potential, None))
    placed = potential.get_transformed_atoms()
    given = _slice_of_each_atom(_extract_scattering_sites(potential, placed))
    translated = potential.get_transformed_atoms(translate=True)

    assert len(own) == len(atoms)
    assert given == own
    # the sites of the translated atoms are translated again: that is the other
    # frame, and the slices differ
    again = _slice_of_each_atom(_extract_scattering_sites(potential, translated))
    assert again != own
    if plane == "xy":
        by_hand = _slice_of_each_atom(_extract_scattering_sites(potential, atoms))
        assert by_hand == own
        assert placed.positions == pytest.approx(atoms.positions)
    z_translation = translated.positions[:, 2] - placed.positions[:, 2]
    expected = potential.z_shift % atoms.cell[2, 2]
    assert np.allclose(z_translation % placed.cell[2, 2], expected)


def test_tiled_explicit_sites_of_a_crystal_potential_follow_its_unit():
    """The tiled equilibrium atoms `unit.get_transformed_atoms() * repetitions`, as
    abTEM 1.1 took them, are the sites of the crystal; they go to the slices of the
    crystal's own sites."""
    from abtem.inelastic.core_loss import _extract_scattering_sites

    unit = abtem.Potential(bulk("Si", cubic=True), gpts=32, slice_thickness=2.0)
    crystal = abtem.CrystalPotential(unit, (1, 1, 3))
    tiled = unit.get_transformed_atoms() * (1, 1, 3)
    assert unit.z_shift > 0.5

    def slices_and_positions(sites):
        # the tiled atoms carry no tags of their own: identify them by position
        return sorted(
            (index, *np.round(position % tiled.cell.lengths(), 5))
            for index in range(len(sites))
            for position in sites[index].positions
        )

    own = slices_and_positions(_extract_scattering_sites(crystal, None))
    given = slices_and_positions(_extract_scattering_sites(crystal, tiled))

    assert len(own) == len(tiled)
    assert given == own


def test_a_crystal_potential_has_the_translation_of_its_unit():
    unit = abtem.Potential(bulk("Si", cubic=True), gpts=32, slice_thickness=2.0)

    crystal = abtem.CrystalPotential(unit, (1, 1, 3))

    assert unit.z_shift > 0
    assert crystal.z_shift == unit.z_shift


@pytest.mark.parametrize("lazy", [False, True])
def test_a_built_potential_keeps_the_translation_of_its_atoms(lazy, tmp_path):
    """A built potential translates explicit sites as the potential it was built
    from, also after slicing, tiling, copying and writing to a file."""
    from abtem.inelastic.core_loss import _extract_scattering_sites

    potential = abtem.Potential(
        bulk("Si", cubic=True), gpts=32, slice_thickness=2.0, exit_planes=1
    )
    assert potential.z_shift > 0.5
    built = potential.build(lazy=lazy)
    built.to_zarr(str(tmp_path / "potential.zarr"))
    from_file = abtem.from_zarr(str(tmp_path / "potential.zarr"))

    for array in (
        built,
        built.copy(),
        built.compute(),
        built[1:],
        built.tile((2, 1, 2)),
        next(built.compute().generate_slices()),
        next(built.compute().generate_chunked_slices(chunk_size=2)),
        from_file,
        abtem.CrystalPotential(built, (1, 1, 2)),
    ):
        assert array.z_shift == potential.z_shift

    sites = potential.get_transformed_atoms()
    expected = _extract_scattering_sites(potential, sites)
    given = _extract_scattering_sites(from_file, sites)
    assert np.allclose(given.atoms.positions, expected.atoms.positions)
    assert _slice_of_each_atom(given) == _slice_of_each_atom(expected)


def test_a_built_ensemble_member_keeps_the_translation_of_its_atoms():
    phonons = abtem.FrozenPhonons(bulk("Si", cubic=True), 2, 0.05, seed=1)
    potential = abtem.Potential(phonons, gpts=32, slice_thickness=2.0)

    assert potential.z_shift > 0.5
    assert potential.build(lazy=False)[1].z_shift == potential.z_shift


def _crystals_with_the_plane_on_the_face():
    """Cubic crystals whose face plane, with the rounding of the lattice step, used to
    be sent to the exit face by a tie in the choice of the translation."""
    from ase import Atoms

    def srtio3(a):
        positions = [(0, 0, 0), (0.5, 0.5, 0.5), (0.5, 0.5, 0), (0.5, 0, 0.5)]
        positions += [(0, 0.5, 0.5)]
        return Atoms("SrTiO3", scaled_positions=positions, cell=[a] * 3, pbc=True)

    gold = bulk("Au", cubic=True)
    crystals = [(srtio3(3.905), 1.0), (srtio3(3.9051), 1.0), (gold, 1.02), (gold, 0.41)]
    crystals += [(bulk("BN", "zincblende", a=3.62, cubic=True), 1.11)]
    crystals += [
        (bulk(element, cubic=True), target)
        for element in ("Cu", "V", "Cr", "Ni", "Fe", "Si")
        for target in (2.0, 1.0, 0.5, 0.25)
    ]
    return [(atoms * (1, 1, 4), t) for atoms, t in crystals]


def test_the_plane_on_the_face_is_never_sent_to_the_exit_face():
    """The translation puts the plane that was at z = 0 into the first lattice step,
    where it was, whatever the rounding of the lattice step and the base step: a
    negative translation swaps the terminations of the slab (TiO2 for SrO)."""
    for atoms, target in _crystals_with_the_plane_on_the_face():
        thickness, shift = commensurate_slicing(atoms, target_thickness=target)
        label = f"{atoms.get_chemical_formula()} a={atoms.cell[2, 2]} t={target}"

        assert shift > 0, label
        # the atoms of the z = 0 plane are the lowest of the placed atoms
        placed = (atoms.positions[:, 2] + shift) % atoms.cell[2, 2]
        face = np.isclose(atoms.positions[:, 2], 0.0)
        assert placed[face].max() == pytest.approx(placed.min(), abs=1e-6), label


def _srtio3_with(a):
    from ase import Atoms

    positions = [(0, 0, 0), (0.5, 0.5, 0.5), (0.5, 0.5, 0), (0.5, 0, 0.5)]
    positions += [(0, 0.5, 0.5)]
    return Atoms("SrTiO3", scaled_positions=positions, cell=[a] * 3, pbc=True)


@pytest.mark.parametrize("below", [1e-12, 1e-10, 1e-8, 1e-3])
@pytest.mark.parametrize(
    "crystal, target",
    [
        (lambda: bulk("Si", cubic=True), 2.0),
        # the lattice rounding of these tied for a plane on the face: the last bit
        # decided between a move of +c and -c, and the plane went to the exit face
        (lambda: _srtio3_with(3.905), 1.0),
        (lambda: bulk("Cu", cubic=True), 1.0),
        (lambda: bulk("Au", cubic=True), 0.41),
    ],
    ids=["Si-2", "SrTiO3-1", "Cu-1", "Au-0.41"],
)
def test_a_plane_a_rounding_error_below_the_exit_face(crystal, target, below):
    """A plane within 1e-9 Å below the exit face is on the entrance face (the
    rounding of a wrap, and the same snap as a plane at z = 0), and a plane further
    below it is just below the exit face. In both the lowest plane of the crystal as
    it is built stays the lowest, so the termination is the one given."""
    atoms = crystal() * (2, 2, 6)
    atoms.translate((0, 0, -below))
    atoms.wrap()
    height = atoms.cell[2, 2]

    _, shift = commensurate_slicing(atoms, target_thickness=target)

    z = atoms.positions[:, 2] % height
    placed = (atoms.positions[:, 2] + shift) % height
    if below < 1e-9:
        # the plane that is on the face is the lowest one, at z = 0 as built
        on_face = z > height - 1e-6
        assert on_face.any()
        assert shift > 0
        assert placed[on_face].max() == pytest.approx(placed.min(), abs=1e-6)
    else:
        lowest = z < z.min() + 1e-6
        assert placed[lowest].max() == pytest.approx(placed.min(), abs=1e-6)


@pytest.mark.parametrize(
    "first_plane, target, early",
    [
        (0.0, 2.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.6, 1.0, -0.079),
        (0.6, 2.0, 0.6),
        (1.3, 1.0, 0.62),
        # where the clearance needs a centre further in, up to several base steps
        (0.0, 0.5, -0.452),
        (0.0, 0.25, -0.452),
        (0.9, 0.5, 0.448),
        (1.3, 0.5, 0.847),
        (1.3, 0.25, 0.621),
    ],
)
def test_the_translation_acts_early_by_the_documented_amount(
    first_plane, target, early
):
    """`commensurate_slicing` says the crystal then acts s / 2 - z_shift early."""
    d = bulk("Si", cubic=True).cell[2, 2] / 4
    atoms = bulk("Si", cubic=True) * (2, 2, 6)
    atoms.translate((0, 0, first_plane))
    atoms.wrap()
    s = d if d <= target else d / np.ceil(d / target)

    _, shift = commensurate_slicing(atoms, target_thickness=target)

    assert s / 2 - shift == pytest.approx(early, abs=2e-3)


def test_the_offset_is_bounded_as_documented():
    """At most a base step where the nearest centre is allowed, and `FACE_CLEARANCE`
    plus two base steps where the clearance excludes it (which is not a base step:
    a plane on the face of Si acts two base steps late at 0.25 Å)."""
    from abtem.slicing import _lattice_frame_shift

    rng = np.random.default_rng(1)
    worst_allowed = worst_excluded = 0.0
    for _ in range(4000):
        q = int(rng.integers(1, 13))
        d = rng.uniform(0.5, 6.0)
        s = d / q
        offset = rng.uniform(0.0, d)
        early = abs(s / 2 - _lattice_frame_shift(offset, d, s))
        centres = (np.arange(q) + 0.5) * s
        nearest = centres[np.argmin(np.abs(offset + s / 2 - centres))]
        required = min(max(s / 2, FACE_CLEARANCE), d / 2)
        best = np.minimum(centres, d - centres).max()
        if min(nearest, d - nearest) >= min(required, best) - 1e-9:
            worst_allowed = max(worst_allowed, early / s)
        else:
            worst_excluded = max(worst_excluded, (early - FACE_CLEARANCE) / s)

    assert worst_allowed <= 1.0 + 1e-9
    assert worst_excluded <= 2.0
    assert worst_excluded > 1.0  # so that the documented bound is not just one step


def test_the_clearance_is_the_most_there_is_when_no_centre_has_half_an_angstrom():
    """For two base steps per lattice step with d < 2 Å (Si at the default 1 Å) the
    middle of a base step is d / 4 from a face, which is all there is: that is what
    is taken, so the documented limit holds."""
    atoms = bulk("Si", cubic=True) * (1, 1, 4)
    d = atoms.cell[2, 2] / 16

    _, shift = commensurate_slicing(atoms, target_thickness=1.0)

    assert shift == pytest.approx(d / 4)
    placed = (atoms.positions[:, 2] + shift) % atoms.cell[2, 2]
    assert np.minimum(placed, atoms.cell[2, 2] - placed).min() == pytest.approx(d / 4)


def test_a_monolayer_is_moved_to_the_middle_of_a_slice():
    """By at most half a step where the clearance allows the first centre, and by more
    where it needs a centre further in (0.75 Å at 0.5 Å slices on the face)."""
    from ase.build import graphene

    centred = graphene(vacuum=10.0)
    centred.pbc = True
    centred.center(axis=2)
    on_the_face = centred.copy()
    on_the_face.positions[:, 2] = 0.0
    on_the_face.cell[2, 2] = 20.0

    thickness, shift = commensurate_slicing(centred, target_thickness=1.0)
    assert shift == pytest.approx(0.5)
    assert sum(thickness) == pytest.approx(centred.cell[2, 2])
    assert commensurate_slicing(on_the_face, 1.0)[1] == pytest.approx(0.5)
    assert commensurate_slicing(on_the_face, 0.5)[1] == pytest.approx(0.75)
    assert commensurate_slicing(on_the_face, 0.25)[1] == pytest.approx(0.625)


def test_the_planes_are_at_most_as_far_from_the_faces_as_the_gap_across_them_allows():
    """Planes closer than twice the clearance across a face (not on a lattice) are put
    midway in the gap, which is all there is: here a gap of 0.4 Å across the face."""
    from abtem.slicing import _lattice_steps, _planes

    atoms = Atoms("Si3", positions=[(0, 0, 0.2), (0, 0, 2.7), (0, 0, 5.8)])
    atoms.set_cell([4.0, 4.0, 6.0])
    atoms.pbc = True
    assert _lattice_steps(_planes(atoms.positions[:, 2], 6.0, 0.2), 6.0, 1.0) is None

    for target in (1.0, 0.5):
        _, shift = commensurate_slicing(atoms, target_thickness=target)

        placed = (atoms.positions[:, 2] + shift) % 6.0
        assert placed.min() == pytest.approx(0.2)
        assert 6.0 - placed.max() == pytest.approx(0.2)


def test_wurtzite_at_fine_slicing_takes_the_lattice_rule_not_the_gap_rule():
    """The planes of wurtzite GaN (0, 0.644, 2.595, 3.239 Å) lie within the tolerance
    of a lattice of step 0.649 Å that is half empty, so the lattice rule applies, and
    at 0.5 Å slices its clearance is d / 4 = 0.162 Å, although the gap across the face
    (1.95 Å) would allow 0.5 Å. Documented as the fallback case of the rule."""
    atoms = bulk("GaN", "wurtzite", a=3.19, c=5.19, orthorhombic=True) * (1, 1, 4)

    _, shift = commensurate_slicing(atoms, target_thickness=0.5)

    placed = (atoms.positions[:, 2] + shift) % atoms.cell[2, 2]
    assert placed.min() == pytest.approx(0.162, abs=2e-3)
    assert atoms.cell[2, 2] - placed.max() > 1.5
