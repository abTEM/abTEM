import warnings

import numpy as np
import pytest
import scipy.linalg
import strategies as abtem_st
from ase import Atoms
from ase.build import bulk, graphene
from ase.spacegroup import crystal
from hypothesis import assume, given, settings
from hypothesis import strategies as st
from utils import assert_array_objects_equal, devices, gpu, requires_gpu

import abtem
from abtem.atoms import orthogonalize_cell
from abtem.bloch import BlochWavePrecisionWarning, BlochWaves, StructureFactor
from abtem.bloch import dynamical
from abtem.bloch.band_chebyshev import (
    band_is_faster,
    gershgorin_bounds,
    propagate_incident_beam,
)
from abtem.bloch.dynamical import (
    _COMPLEX_EIGH_NEEDS_EVR,
    BlochwaveEnsemble,
    _eigh,
    _warn_if_rocm_eigh_is_slow,
    calculate_dynamical_scattering,
    calculate_structure_factors,
    calculate_structure_matrix,
    plane_wave_expansion,
)
from abtem.bloch.utils import (
    auto_detect_centering,
    calculate_g_vec,
    find_inversion_center,
    get_reflection_condition,
    relative_positions_for_centering,
    structure_factor_coupling_matrix,
    wrapped_is_close,
)
from abtem.core.backend import asnumpy, get_array_module
from abtem.core.fft import fft_interpolate
from abtem.parametrizations import LobatoParametrization
from abtem.tilt import precession_tilts


@st.composite
def basis_and_positions(draw):
    length = draw(st.integers(min_value=1, max_value=5))
    basis_numbers = draw(
        st.lists(
            st.integers(min_value=1, max_value=5), min_size=length, max_size=length
        )
    )
    basis = draw(
        st.lists(
            st.tuples(st.floats(0.1, 1), st.floats(0.1, 1), st.floats(0.1, 1)),
            min_size=length,
            max_size=length,
        )
    )
    return np.array(basis_numbers), np.array(basis)


def basis_match_template(basis, template):
    n = len(basis) / len(template)
    if not np.isclose(n, np.round(n), atol=1e-6):
        return False

    shifted_basis = (basis - basis[0]) % 1.0
    is_close = wrapped_is_close(shifted_basis, template)
    return is_close.all(-1).any(axis=1).all()


def basis_match_templates(basis):
    template_bases = relative_positions_for_centering()
    bases_to_check = set(template_bases.keys())
    for centering, template_basis in template_bases.items():
        if not basis_match_template(basis, template_basis):
            bases_to_check.remove(centering)
    return bases_to_check


@settings(max_examples=5)
@pytest.mark.parametrize("centering", ["P", "F", "I", "A", "B", "C"])
@given(
    data=basis_and_positions(),
    cell=st.tuples(st.floats(1, 2), st.floats(1, 2), st.floats(1, 2)),
)
def test_auto_detect_centering(data, cell, centering):
    basis_numbers, basis = data

    lattice = np.array(relative_positions_for_centering()[centering])

    positions = (lattice[:, None] + basis[None]).reshape((-1, 3))
    numbers = np.tile(basis_numbers, len(lattice))

    assume(np.isclose(basis[:, None], basis[None]).sum(-1).sum() == len(basis) * 3)

    atoms = Atoms(numbers, positions=positions, cell=(1, 1, 1), pbc=True)
    atoms.set_cell(cell, scale_atoms=True)

    assume(centering != "P" or basis_match_templates(basis) == {"P"})
    assert auto_detect_centering(atoms) == centering


REFLECTION_CONDITIONS = {
    "P": lambda h, k, l: np.ones_like(h, dtype=bool),
    "A": lambda h, k, l: (k + l) % 2 == 0,
    "B": lambda h, k, l: (h + l) % 2 == 0,
    "C": lambda h, k, l: (h + k) % 2 == 0,
    "I": lambda h, k, l: (h + k + l) % 2 == 0,
    "F": lambda h, k, l: (h % 2 == k % 2) & (k % 2 == l % 2),
}


def _hkl_cube(n=3):
    hkl = np.stack(
        np.meshgrid(*(np.arange(-n, n + 1),) * 3, indexing="ij"), axis=-1
    ).reshape((-1, 3))
    return hkl[(hkl != 0).any(axis=1)]


@pytest.mark.parametrize("centering", ["P", "A", "B", "C", "I", "F"])
def test_reflection_condition_matches_crystallographic_rules(centering):
    # Regression: the A, B and C branches applied .all(axis=1) to a 1-D mask
    # and raised numpy.exceptions.AxisError.
    hkl = _hkl_cube()
    mask = get_reflection_condition(hkl, centering)
    assert mask.shape == (len(hkl),)
    np.testing.assert_array_equal(mask, REFLECTION_CONDITIONS[centering](*hkl.T))


OBLIQUE_CELLS = {
    "orthorhombic": [3.1, 3.7, 4.3],
    "monoclinic": [[3.1, 0.0, 0.0], [0.0, 3.7, 0.0], [1.1, 0.0, 4.3]],
    "triclinic": [[3.1, 0.0, 0.0], [0.8, 3.7, 0.0], [1.1, -0.6, 4.3]],
}


@pytest.mark.parametrize("cell", OBLIQUE_CELLS.values(), ids=OBLIQUE_CELLS.keys())
@pytest.mark.parametrize("centering", ["A", "B", "C", "I", "F"])
def test_centering_templates_are_consistent_with_reflection_conditions(centering, cell):
    # A crystal built from the centering translations returned by
    # relative_positions_for_centering must be auto-detected as that centering, and
    # exactly the reflections removed by get_reflection_condition must be
    # systematically absent. The A, B and C templates previously encoded
    # half-translations along a single lattice vector, so the reflection
    # conditions would have removed allowed reflections. The absences depend only on
    # the fractional translations, so they hold in oblique cells too.
    basis = np.array([[0.1, 0.2, 0.3], [0.27, 0.13, 0.41]])
    lattice = relative_positions_for_centering()[centering]
    scaled_positions = (lattice[:, None] + basis[None]).reshape((-1, 3)) % 1.0
    atoms = Atoms(
        np.tile([6, 8], len(lattice)),
        scaled_positions=scaled_positions,
        cell=cell,
        pbc=True,
    )
    assert auto_detect_centering(atoms) == centering

    hkl = _hkl_cube()
    F = calculate_structure_factors(
        hkl,
        atoms,
        parametrization="lobato",
        g_max=10.0,
        thermal_sigma=0.0,
        occupancy=1.0,
        device="cpu",
    )
    allowed = get_reflection_condition(hkl, centering)
    assert np.abs(F[~allowed]).max() < 1e-6 * np.abs(F).max()
    assert (np.abs(F[allowed]) > 1e-4 * np.abs(F).max()).all()

    structure_factor = StructureFactor(atoms, g_max=2.0)
    assert structure_factor.centering == centering
    structure_factor_p = StructureFactor(atoms, g_max=2.0, centering="P")
    expected = structure_factor_p.hkl[
        get_reflection_condition(structure_factor_p.hkl, centering)
    ]
    np.testing.assert_array_equal(structure_factor.hkl, expected)


def test_structure_factor_auto_centering_keeps_allowed_reflections():
    # Regression: graphene repeated along c used to be auto-detected as "C" (from a
    # (0, 0, 1/2) translation) and then crashed in get_reflection_condition; with
    # only the crash fixed, h + k odd reflections such as (1, 0, 0) would have been
    # silently dropped.
    atoms = graphene(vacuum=2.0)
    atoms.pbc = True
    # Two cells are enough for the (0, 0, 1/2) translation; 20 took 4 s.
    atoms = atoms.repeat((1, 1, 2))

    structure_factor = StructureFactor(atoms, g_max=2.0)
    structure_factor_p = StructureFactor(atoms, g_max=2.0, centering="P")

    F = np.asarray(structure_factor_p.build(lazy=False).array)
    kept = (structure_factor_p.hkl[:, None] == structure_factor.hkl[None]).all(-1)
    kept = kept.any(axis=1)
    assert np.abs(F[~kept]).max(initial=0.0) < 1e-6 * np.abs(F).max()
    assert [1, 0, 0] in structure_factor.hkl.tolist()


def test_auto_detect_centering_counts_coincident_atoms_as_one_site():
    # Regression: two H atoms on the same site were detected as "IABC", because
    # the centering check counted matches and the two coincident atoms matched
    # each other in place of the missing translates; StructureFactor then kept
    # 31 of the 293 reflections. Coincident atoms are one site with a doubled
    # occupancy, which a centering translation must map onto an equal site.
    hkl = _hkl_cube()
    for scaled_positions, cell, expected in (
        ([(0, 0, 0)] * 2, (3, 3, 1), "P"),
        ([(0, 0, 0)] * 2 + [(0.5, 0.5, 0.5)], (3, 3, 3), "P"),
        ([(0, 0, 0)] * 2 + [(0.5, 0.5, 0.5)] * 2, (3, 3, 3), "I"),
    ):
        atoms = Atoms(
            ["H"] * len(scaled_positions),
            scaled_positions=scaled_positions,
            cell=cell,
            pbc=True,
        )
        assert auto_detect_centering(atoms) == expected, scaled_positions

        # The structure factors of the atoms as given: exactly the reflections
        # that vanish are removed by the detected centering.
        F = calculate_structure_factors(
            hkl,
            atoms,
            parametrization="lobato",
            g_max=10.0,
            thermal_sigma=0.0,
            occupancy=1.0,
            device="cpu",
        )
        allowed = get_reflection_condition(hkl, expected)
        assert np.abs(F[~allowed]).max(initial=0.0) < 1e-6 * np.abs(F).max()
        assert (np.abs(F[allowed]) > 1e-4 * np.abs(F).max()).all()

    structure_factor = StructureFactor(atoms, g_max=2.0)
    structure_factor_p = StructureFactor(atoms, g_max=2.0, centering="P")
    np.testing.assert_array_equal(
        structure_factor.hkl,
        structure_factor_p.hkl[get_reflection_condition(structure_factor_p.hkl, "I")],
    )


@pytest.mark.parametrize(
    "atoms, expected_centering",
    [
        (bulk("Si", cubic=True).repeat(2), "FI"),
        (bulk("Si", cubic=True).repeat((1, 1, 2)), "IC"),
        (bulk("Cu", cubic=True).repeat((2, 1, 1)), "IA"),
    ],
    ids=["Si-2x2x2", "Si-1x1x2", "Cu-2x1x1"],
)
def test_supercell_with_several_centerings_combines_reflection_conditions(
    atoms, expected_centering
):
    # Regression: a cell with the translations of several centerings (common for
    # supercells) fell back to "P" with a "Something went wrong" warning. Each
    # translation forces its own absences, so all their conditions apply at once.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        centering = auto_detect_centering(atoms)
    assert centering == expected_centering

    hkl = _hkl_cube()
    allowed = get_reflection_condition(hkl, centering)
    expected = np.ones(len(hkl), dtype=bool)
    for letter in centering:
        expected &= REFLECTION_CONDITIONS[letter](*hkl.T)
    np.testing.assert_array_equal(allowed, expected)

    F = calculate_structure_factors(
        hkl,
        atoms,
        parametrization="lobato",
        g_max=10.0,
        thermal_sigma=0.0,
        occupancy=1.0,
        device="cpu",
    )
    assert np.abs(F[~allowed]).max() < 1e-6 * np.abs(F).max()

    structure_factor = StructureFactor(atoms, g_max=2.0)
    assert structure_factor.centering == centering
    structure_factor_p = StructureFactor(atoms, g_max=2.0, centering="P")
    expected_hkl = structure_factor_p.hkl[
        get_reflection_condition(structure_factor_p.hkl, centering)
    ]
    np.testing.assert_array_equal(structure_factor.hkl, expected_hkl)


def test_auto_detect_centering_in_hexagonal_supercell():
    # Regression: the C-centering gate required a perpendicular to b, so the C
    # translation of an in-plane 2x2 supercell of a hexagonal cell was missed.
    assert auto_detect_centering(graphene(vacuum=2.0).repeat((2, 2, 1))) == "C"


def test_auto_detect_centering_with_a_subset_of_centerings():
    # Regression: the orthogonality gates called set.remove on the caller's set,
    # which raised KeyError when a centering was missing and mutated the set.
    atoms = bulk("Si", cubic=True).repeat(2)
    centerings = {"P", "I", "c"}
    assert auto_detect_centering(atoms, centerings) == "IC"
    assert centerings == {"P", "I", "c"}
    assert auto_detect_centering(atoms, {"A"}) == "A"
    assert auto_detect_centering(atoms, set()) == "P"
    with pytest.raises(ValueError, match="X"):
        auto_detect_centering(atoms, {"X"})


@pytest.mark.parametrize("centering", ["", "Q", "FX"])
def test_reflection_condition_rejects_invalid_centering(centering):
    with pytest.raises(ValueError, match="Invalid crystal centering"):
        get_reflection_condition(_hkl_cube(1), centering)


def test_rotate_forwards_multiple_energies():
    # Regression: rotate passed energy=self.energy (the first energy) to the
    # BlochWaves it built, silently dropping the others.
    atoms = bulk("Si", cubic=True)
    energies = [100e3, 200e3]
    bloch_waves = BlochWaves(atoms, energy=energies, sg_max=0.05, g_max=3.0)

    rotated = bloch_waves.rotate("x", 0.01)

    np.testing.assert_array_equal(rotated._energies, energies)
    for energy in energies:
        expected = bloch_waves.select_energy(energy).rotate("x", 0.01)
        selected = rotated.select_energy(energy)
        np.testing.assert_array_equal(selected.hkl, expected.hkl)
        np.testing.assert_allclose(
            selected.calculate_structure_matrix(lazy=False),
            expected.calculate_structure_matrix(lazy=False),
        )


def _assert_energy_slice_matches(ensemble_result, single_result, atol):
    # one energy of an energy ensemble against the single-energy result: the
    # ensemble's union beam set includes the single energy's beams, and every
    # other beam is zero
    ensemble = _intensities_by_hkl(ensemble_result)
    single = _intensities_by_hkl(single_result)
    assert set(single) <= set(ensemble)
    for hkl, value in ensemble.items():
        np.testing.assert_allclose(
            value, single.get(hkl, np.zeros_like(value)), rtol=0, atol=atol
        )


@pytest.mark.parametrize("device", ["cpu", gpu])
@pytest.mark.parametrize("lazy", [True, False])
def test_rotation_ensemble_with_multiple_energies(device, lazy):
    # A multi-energy BlochWaves rotated over a distribution of angles gives
    # results with an EnergyAxis after the rotation axes, as for a multislice
    # rotation series; each energy equals the single-energy rotation ensemble
    # (rotate used to drop all but the first energy, and then to raise).
    from abtem.core.axes import EnergyAxis, NonLinearAxis

    structure_factor = StructureFactor(bulk("Si", cubic=True), g_max=4.0, device=device)
    energies = [100e3, 200e3]
    rotations = ("x", np.array([0.0, 0.02, 0.05]))
    thicknesses = [50.0, 100.0]
    multi = BlochWaves(structure_factor, energy=energies, sg_max=0.1, device=device)
    # off zone axis the energies select different beams (103 and 97 of a
    # 107-beam union at 0.02 rad), so each is embedded into the union with zeros
    tilted = multi.rotate("x", 0.02)
    assert len({len(tilted.select_energy(e).hkl) for e in energies}) == 2

    ensemble = multi.rotate(*rotations)
    assert isinstance(ensemble, BlochwaveEnsemble)
    assert ensemble.ensemble_shape == (3,)
    np.testing.assert_array_equal(ensemble._copy_kwargs()["energy"], energies)

    patterns = ensemble.calculate_diffraction_patterns(thicknesses, lazy=lazy)
    assert patterns.shape[:3] == (3, 2, 2)
    assert isinstance(patterns.ensemble_axes_metadata[0], NonLinearAxis)
    assert isinstance(patterns.ensemble_axes_metadata[1], EnergyAxis)
    assert patterns.ensemble_axes_metadata[1].values == tuple(energies)
    # the EnergyAxis is the one record of the energies
    assert patterns.metadata["energy"] is None
    waves = ensemble.calculate_exit_waves(thicknesses, gpts=(16, 16), lazy=lazy)
    assert waves.shape == (3, 2, 2, 16, 16)
    assert isinstance(waves.ensemble_axes_metadata[1], EnergyAxis)
    waves = asnumpy(waves.compute().array if lazy else waves.array)

    for k, energy in enumerate(energies):
        single = BlochWaves(
            structure_factor, energy=energy, sg_max=0.1, device=device
        ).rotate(*rotations)
        expected = single.calculate_diffraction_patterns(thicknesses, lazy=False)
        _assert_energy_slice_matches(patterns[:, k], expected, atol=1e-6)

        expected_waves = asnumpy(
            single.calculate_exit_waves(thicknesses, gpts=(16, 16), lazy=False).array
        )
        np.testing.assert_allclose(
            waves[:, k],
            expected_waves,
            rtol=0,
            atol=1e-5 * np.abs(expected_waves).max(),
        )

    # indexing an orientation and an energy carries the energy into the metadata
    member = patterns[0, 1]
    assert member.metadata["energy"] == 200e3
    assert member.shape == patterns.shape[2:]


def test_rotation_ensemble_with_energies_and_fixed_multi_axis_rotations():
    # energies, a fixed rotation and a distributed two-axis rotation together,
    # with a scalar thickness. Two energies against three rotations: with as
    # many energies as rotations, swapped axes would keep the shape.
    structure_factor = StructureFactor(bulk("Si", cubic=True), g_max=3.0)
    energies = [80e3, 200e3]
    angles = np.array([[0.0, 0.0], [0.01, 0.02], [0.03, 0.0]])
    rotations = ("z", 0.1, "xy", angles)

    ensemble = BlochWaves(structure_factor, energy=energies, sg_max=0.1).rotate(
        *rotations
    )
    patterns = ensemble.calculate_diffraction_patterns(50.0, lazy=True)
    assert patterns.shape[:2] == (3, 2)
    assert np.shape(patterns.reciprocal_lattice_vectors) == (3, 1, 3, 3)
    assert patterns[1].shape == patterns.shape[1:]
    assert patterns.crop(k_max=1.0).shape[:2] == (3, 2)

    for k, energy in enumerate(energies):
        expected = (
            BlochWaves(structure_factor, energy=energy, sg_max=0.1)
            .rotate(*rotations)
            .calculate_diffraction_patterns(50.0, lazy=False)
        )
        _assert_energy_slice_matches(patterns[:, k], expected, atol=1e-6)


def test_energy_ensemble_blocks_keep_every_energy():
    # The ensemble is split into blocks of rotations for dask; each block is
    # rebuilt from _copy_kwargs and must keep every energy (getattr(self,
    # "energy") alone gives the first).
    structure_factor = StructureFactor(bulk("Si", cubic=True), g_max=4.0)
    ensemble = BlochWaves(structure_factor, energy=[100e3, 200e3], sg_max=0.1).rotate(
        "x", np.array([0.0, 0.02])
    )
    # a distribution of the energies, as PlaneWave(energy=[...]).energy
    np.testing.assert_array_equal(ensemble.energy.values, [100e3, 200e3])
    blocks = ensemble.ensemble_blocks(1).compute()
    assert blocks.shape == (2,)
    np.testing.assert_array_equal(blocks[1]._energies, [100e3, 200e3])

    # one energy given as a list behaves like a scalar energy, as in BlochWaves
    single = BlochwaveEnsemble(
        "x",
        np.array([0.0, 0.02]),
        structure_factor=structure_factor,
        energy=[200e3],
        sg_max=0.1,
        g_max=2.0,
    )
    patterns = single.calculate_diffraction_patterns([50.0], lazy=False)
    assert patterns.shape[:2] == (2, 1)
    assert patterns.metadata["energy"] == 200e3


@pytest.mark.parametrize("lazy", [False, True], ids=["eager", "lazy"])
def test_structure_factor_build_passes_its_device_to_the_kernel(monkeypatch, lazy):
    # Regression: map_kernel consumed `device=` itself, so the kernel always ran with
    # its default device="cpu" and GPU Bloch-wave calculations silently used NumPy.
    from abtem.bloch import dynamical

    received = []
    kernel = dynamical.calculate_structure_factors

    def spy(*args, **kwargs):
        received.append(kwargs.get("device", "not passed"))
        return kernel(*args, **kwargs)

    monkeypatch.setattr(dynamical, "calculate_structure_factors", spy)

    structure_factor = StructureFactor(bulk("Si", cubic=True), g_max=2.0)
    structure_factor.build(lazy=lazy).compute()

    assert received == [structure_factor._device]


@pytest.mark.parametrize("lazy", [False, True], ids=["eager", "lazy"])
@pytest.mark.parametrize("device", ["cpu", gpu])
def test_structure_factor_build_runs_on_the_requested_device(device, lazy):
    xp = get_array_module(device)
    built = StructureFactor(bulk("Si", cubic=True), g_max=2.0, device=device).build(
        lazy=lazy
    )

    assert get_array_module(built.array.compute() if lazy else built.array) is xp
    if lazy:
        assert get_array_module(built.array._meta) is xp


@pytest.mark.parametrize("lazy", [False, True], ids=["eager", "lazy"])
@pytest.mark.parametrize("device", ["cpu", gpu])
def test_bloch_wave_results_are_on_the_requested_device(device, lazy):
    # Comparing values after asnumpy cannot see a silent fall-back to the host (a
    # kernel that never got its device), and a lazy array can declare one device
    # in its meta while computing on another.
    xp = get_array_module(device)
    bloch_waves = _silicon_bloch_waves(device, g_max=2.0)

    results = {
        "structure matrix": bloch_waves.calculate_structure_matrix(lazy=lazy),
        "scattering matrix": bloch_waves.calculate_scattering_matrix(50.0, lazy=lazy),
        "diffraction patterns": bloch_waves.calculate_diffraction_patterns(
            [50.0, 200.0], lazy=lazy
        ).array,
    }

    for name, array in results.items():
        computed = array.compute() if lazy else array
        assert get_array_module(computed) is xp, name
        if lazy:
            assert get_array_module(array._meta) is xp, name


@pytest.mark.parametrize("built_lazy", [True, False], ids=["lazy", "eager"])
def test_structure_factor_array_projected_potential_honors_lazy(built_lazy):
    # Regression: StructureFactorArray.get_projected_potential ignored its lazy
    # argument and followed self.is_lazy.
    structure_factor = StructureFactor(bulk("Si", cubic=True), g_max=4.0).build(
        lazy=built_lazy
    )

    potentials = {
        lazy: structure_factor.get_projected_potential(slice_thickness=1.0, lazy=lazy)
        for lazy in (True, False, None)
    }

    assert potentials[True].is_lazy
    assert not potentials[False].is_lazy
    assert potentials[None].is_lazy == built_lazy
    assert structure_factor.is_lazy == built_lazy

    expected = potentials[False].array
    for potential in potentials.values():
        assert potential.slice_thickness == potentials[False].slice_thickness
        np.testing.assert_allclose(potential.compute().array, expected, atol=1e-6)


def test_a_structure_factor_array_built_from_lists_gives_the_same_patterns():
    """The Miller indices and the cell are converted in the constructor, so a
    `StructureFactorArray` built from nested lists holds an integer `ndarray`
    and a `Cell` and gives the diffraction patterns of the original.

    CPU only: `hkl` and `cell` are host data on every device.
    """
    from ase.cell import Cell

    from abtem.bloch.dynamical import StructureFactorArray

    structure_factor = StructureFactor(bulk("Si", cubic=True), g_max=2.0).build(
        lazy=False
    )
    kwargs = structure_factor._copy_kwargs(exclude=("array",))
    kwargs.update(
        hkl=structure_factor.hkl.tolist(),
        cell=np.asarray(structure_factor.cell).tolist(),
    )
    from_lists = StructureFactorArray(structure_factor.array.copy(), **kwargs)

    assert isinstance(from_lists.hkl, np.ndarray)
    assert from_lists.hkl.dtype == structure_factor.hkl.dtype
    assert isinstance(from_lists.cell, Cell)

    def patterns(structure_factor):
        bloch_waves = BlochWaves(structure_factor, energy=100e3, sg_max=0.05)
        return bloch_waves.calculate_diffraction_patterns(10.0, lazy=False)

    assert_array_objects_equal(patterns(from_lists), patterns(structure_factor))


@settings(max_examples=5)
@given(
    atoms=abtem_st.atoms(min_thickness=1.0, max_atomic_number=20),
    sampling=abtem_st.sampling(min_value=0.02, max_value=0.1),
    thermal_sigma=st.floats(min_value=0.03, max_value=0.1),
    # The structure factor is truncated at g_max, which leaves a systematic error
    # versus the real-space potential that grows as thermal_sigma shrinks (less
    # Debye-Waller damping at high g). At thermal_sigma=0.03 the error is ~3% for
    # g_max=8, ~1.4% for g_max=10 and below 1% from g_max=11, so g_max < 10 would
    # not test the implementation against the 2.5% tolerance below.
    g_max=st.floats(min_value=10, max_value=16),
    slice_thickness=st.floats(min_value=1, max_value=2.0),
)
def test_potential_from_structure_factor(
    atoms, sampling, thermal_sigma, g_max, slice_thickness
):
    # Eager only: StructureFactor.get_projected_potential builds with its lazy
    # argument and hands over to the built array, whose lazy and eager results
    # test_structure_factor_array_projected_potential_honors_lazy compares.
    structure_factor = abtem.StructureFactor(
        atoms, g_max=g_max, thermal_sigma=thermal_sigma
    )

    structure_factor_potential = structure_factor.get_projected_potential(
        slice_thickness=slice_thickness, sampling=sampling, lazy=False
    )

    parametrization = abtem.parametrizations.LobatoParametrization(sigmas=thermal_sigma)

    # Compare the two on the requested grid, band-limited the same way:
    #
    # - The structure-factor potential there is the exact potential, Fourier
    #   cropped to the grid. Potential's infinite projection is not: it
    #   deposits each atom bilinearly onto the four nearest grid points and
    #   only divides out the average (sinc) response of that, an inexact
    #   sub-pixel shift whose error grows with the sampling relative to the
    #   width of the thermally smeared atomic potential (up to ~5% at 0.1 Å
    #   with the sharpest potentials here, ~0.05% with the atoms on grid
    #   points). So the reference is built on a grid fine enough for that to
    #   be negligible and Fourier cropped to the requested grid.
    # - The structure factors stop at g_max (a steep taper at 0.95 g_max), but
    #   a fine grid holds frequencies far beyond it (Nyquist 25 1/Å at
    #   0.02 Å), which the reference keeps: up to ~2.5% with the sharpest
    #   potentials and the smallest g_max. So both are low-passed to within
    #   g_max, below the taper.
    #
    # They then agree to ~0.1% at worst (over 1500 examples), against up to
    # ~5% without either step.
    potential = abtem.Potential(
        atoms,
        sampling=0.01,
        slice_thickness=structure_factor_potential.slice_thickness,
        parametrization=parametrization,
        projection="infinite",
    )

    structure_factor_potential = structure_factor_potential.project().compute()
    potential = potential.build(lazy=False).project().compute()

    # sampling is honoured (to within fitting the grid to the cell)
    assert np.allclose(structure_factor_potential.sampling, sampling, rtol=0.05)

    array1 = structure_factor_potential.array
    array2 = fft_interpolate(potential.array, array1.shape).real

    grid_sampling = structure_factor_potential.sampling
    kx, ky = (np.fft.fftfreq(n, d) for n, d in zip(array1.shape, grid_sampling))
    within = kx[:, None] ** 2 + ky[None] ** 2 <= (0.9 * g_max) ** 2
    array1 = np.fft.ifft2(np.fft.fft2(array1) * within).real
    array2 = np.fft.ifft2(np.fft.fft2(array2) * within).real
    array1 -= array1.min()
    array2 -= array2.min()

    error = np.abs(array2 - array1).sum() / array1.sum() * 100
    assert error < 0.5


def test_structure_factor_potential_requests_the_slow_fft_diagnostic():
    # This 3D transform cannot go through abtem.core.fft.ifftn (the FFTW
    # backend there transforms only the trailing two axes, silently making it
    # 2D on CPU), so it must ask for the diagnostic explicitly or escape it.
    from unittest import mock

    import abtem.bloch.dynamical as dynamical

    with mock.patch.object(dynamical, "warn_if_slow_gpu_fft") as warner:
        potential = dynamical.structure_factor_to_potential(
            np.zeros(4, dtype=np.complex64),
            np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]),
            gpts=(4, 4, 4),
        )

    assert warner.call_count == 1
    assert potential.shape == (4, 4, 4)


def test_structure_factor_matches_standard_crystallographic_sign_convention():
    # calculate_structure_factors must compute F(g) = sum_j f_j(g) * exp(+2pi i
    # g . r_j) / V, the standard International-Tables convention. abTEM previously
    # computed the complex conjugate (exp(-2pi i ...)), which structure_factor_to_
    # potential's ifftn happened to cancel when reconstructing a real-space potential
    # (see test_potential_from_structure_factor), but calculate_structure_matrix
    # consumes F(g) directly with no such cancellation -- so the wrong sign there
    # gave Bloch-wave results inconsistent with multislice for non-centrosymmetric
    # structures (reported from the 3DED project's independent cross-check against
    # multislice). Verified here against a fully independent hand computation on an
    # asymmetric, low-symmetry two-atom cell, where the two sign conventions give
    # very different (not just complex-conjugate-equal) answers at general hkl.
    atoms = Atoms(
        "CO",
        positions=[[0.3, 0.1, 0.0], [1.1, 0.4, 0.2]],
        cell=[3.0, 3.5, 4.0],
        pbc=True,
    )
    hkl = np.array([[1, 0, 0], [0, 1, 0], [1, 1, 0], [2, -1, 1]])

    F_code = calculate_structure_factors(
        hkl,
        atoms,
        parametrization="lobato",
        g_max=3.0,
        thermal_sigma=0.0,
        occupancy=1.0,
        device="cpu",
    )

    parametrization = LobatoParametrization()
    reciprocal_cell = np.linalg.inv(np.asarray(atoms.cell)).T
    g_vec = hkl @ reciprocal_cell
    g_length_sq = (g_vec**2).sum(-1)

    F_hand = np.zeros(len(hkl), dtype=complex)
    for number, position in zip(atoms.numbers, atoms.positions):
        f = parametrization.scattering_factor(int(number))(g_length_sq)
        F_hand += f * np.exp(2.0j * np.pi * (g_vec @ position))
    F_hand /= atoms.cell.volume

    np.testing.assert_allclose(F_code, F_hand, atol=1e-7)

    # the wrong (conjugate) sign would disagree by far more than float noise
    F_hand_wrong_sign = np.zeros(len(hkl), dtype=complex)
    for number, position in zip(atoms.numbers, atoms.positions):
        f = parametrization.scattering_factor(int(number))(g_length_sq)
        F_hand_wrong_sign += f * np.exp(-2.0j * np.pi * (g_vec @ position))
    F_hand_wrong_sign /= atoms.cell.volume
    assert np.max(np.abs(F_code - F_hand_wrong_sign)) > 1e-3


def test_bloch_waves_on_skewed_cell_at_tilt_matches_orthogonalized_supercell():
    # Regression test for a crash (ValueError: invalid entry in coordinates array,
    # from np.ravel_multi_index in abtem.bloch.utils.ravel_hkl) that occurred
    # reliably for non-orthogonal cells (hexagonal/rhombohedral angles near 120
    # degrees are the worst case) once the tilt/beam selection was wide enough
    # that calculate_structure_matrix needed structure-factor values at reflection
    # differences outside the array bounds reciprocal_space_gpts sized for.
    # Reported from the 3DED project's Bloch-wave cross-checks against multislice.
    #
    # Beyond "does it crash", this checks the fix is quantitatively correct: the
    # hexagonal primitive cell's diffraction pattern, at a general (non-zone-axis)
    # tilt, must match an orthogonalized supercell of the exact same crystal.
    hex_atoms = bulk("Mg", "hcp", a=3.21, c=5.21)
    hex_atoms.set_cell(
        [hex_atoms.cell[0], hex_atoms.cell[1], [0.0, 0.0, 7.5]], scale_atoms=True
    )
    ortho_atoms = orthogonalize_cell(hex_atoms, max_repetitions=6)

    orientation_matrix, _ = np.linalg.qr(
        np.array([[0.95, 0.05, 0.1], [-0.05, 0.98, 0.15], [-0.1, -0.15, 0.97]])
    )

    def diffraction_pattern(atoms):
        structure_factor = StructureFactor(
            atoms, g_max=6.0, parametrization="lobato", thermal_sigma=0.0
        )
        bloch_waves = BlochWaves(
            structure_factor=structure_factor,
            energy=200e3,
            sg_max=0.15,
            orientation_matrix=orientation_matrix,
            use_wave_eq=True,
        )
        return (
            bloch_waves.calculate_diffraction_patterns(thicknesses=[50.0])
            .to_cpu()
            .compute()
        )

    dp_hex = diffraction_pattern(hex_atoms)
    dp_ortho = diffraction_pattern(ortho_atoms)

    g_hex = np.asarray(dp_hex.positions)[0]
    g_ortho = np.asarray(dp_ortho.positions)[0]
    intensity_hex = np.asarray(dp_hex.array)[0]
    intensity_ortho = np.asarray(dp_ortho.array)[0]

    # match each primitive-cell reflection to its supercell counterpart by
    # physical reciprocal-space position (the two cells don't share hkl labels)
    distances = np.linalg.norm(g_hex[:, None, :] - g_ortho[None, :, :], axis=-1)
    nearest = distances.argmin(axis=1)
    matched = distances[np.arange(len(g_hex)), nearest] < 1e-4
    assert matched.mean() > 0.95  # nearly every primitive-cell reflection matches

    a = intensity_hex[matched]
    b = intensity_ortho[nearest[matched]]
    keep = (a > 1e-9) | (b > 1e-9)
    r1 = np.abs(a[keep] - b[keep]).sum() / b[keep].sum()
    assert r1 < 1e-4


def test_exact_excitation_errors_match_the_nonparaxial_dispersion():
    # use_wave_eq="exact": -g_z + k (sqrt(1 - (lambda g_perp)^2) - 1), the
    # counterpart of the exact multislice propagator; to first order in
    # (lambda g_perp)^2 it is the paraxial use_wave_eq=True form
    from abtem.bloch.utils import excitation_errors
    from abtem.core.energy import energy2wavelength

    energy = 100e3
    k = 1 / energy2wavelength(energy)
    g = np.array([[0.0, 0.0, 0.0], [1.0, 0.5, 0.2], [6.0, 0.0, -0.3], [1e-3, 0, 0]])

    exact = excitation_errors(g, energy, use_wave_eq="exact")
    g_perp_sq = g[:, 0] ** 2 + g[:, 1] ** 2
    np.testing.assert_allclose(
        exact, -g[:, 2] + np.sqrt(k**2 - g_perp_sq) - k, rtol=1e-12, atol=1e-12
    )

    paraxial = excitation_errors(g, energy, use_wave_eq=True)
    np.testing.assert_allclose(exact[-1], paraxial[-1], rtol=1e-9)
    assert np.all(exact[1:3] < paraxial[1:3])  # the sphere lies below the paraboloid

    with pytest.raises(ValueError, match="evanescent|g_perp"):
        excitation_errors(np.array([[1.1 * k, 0.0, 0.0]]), energy, use_wave_eq="exact")
    with pytest.raises(ValueError, match="use_wave_eq"):
        excitation_errors(g, energy, use_wave_eq="paraxial")


def test_invalid_use_wave_eq_is_rejected_at_construction():
    # not only later, at compute time inside dask
    from abtem.bloch.dynamical import BlochwaveEnsemble

    structure_factor = StructureFactor(bulk("Si", cubic=True), g_max=2.0)
    for use_wave_eq in ("paraxial", "True", None):
        with pytest.raises(ValueError, match="use_wave_eq"):
            BlochWaves(
                structure_factor, energy=100e3, sg_max=0.1, use_wave_eq=use_wave_eq
            )
        with pytest.raises(ValueError, match="use_wave_eq"):
            BlochwaveEnsemble(
                "x",
                np.array([0.0, 0.01]),
                structure_factor=structure_factor,
                energy=100e3,
                sg_max=0.1,
                g_max=1.0,
                use_wave_eq=use_wave_eq,
            )
    for valid in (False, True, "exact", np.bool_(True)):
        bloch_waves = BlochWaves(
            structure_factor, energy=100e3, sg_max=0.1, use_wave_eq=valid
        )
        assert bloch_waves.use_wave_eq == valid


def test_use_wave_eq_defaults_to_exact_and_is_forwarded():
    from abtem.bloch.dynamical import BlochwaveEnsemble

    structure_factor = StructureFactor(bulk("Si", cubic=True), g_max=2.0)
    bloch_waves = BlochWaves(structure_factor, energy=100e3, sg_max=0.1)
    assert bloch_waves.use_wave_eq == "exact"
    for use_wave_eq in (False, True, "exact"):
        bloch_waves = BlochWaves(
            structure_factor,
            energy=[80e3, 100e3],
            sg_max=0.1,
            use_wave_eq=use_wave_eq,
        )
        assert bloch_waves._with_energy(0, 80e3).use_wave_eq == use_wave_eq
        assert bloch_waves.rotate("x", 0.01).use_wave_eq == use_wave_eq
        ensemble = bloch_waves.rotate("x", np.array([0.0, 0.01]))
        assert isinstance(ensemble, BlochwaveEnsemble)
        assert ensemble.use_wave_eq == use_wave_eq
        assert ensemble._copy_kwargs()["use_wave_eq"] == use_wave_eq
        np.testing.assert_array_equal(ensemble._copy_kwargs()["energy"], [80e3, 100e3])


def test_exact_form_excludes_evanescent_beams_with_a_warning():
    # Beams are selected by their Ewald-sphere excitation error, which at low
    # energy with a large g_max admits beams with lambda |g_perp| >= 1. The
    # 'exact' form has no real excitation error for them (they are evanescent,
    # as in exact multislice): they are dropped with a warning, not an error.
    from abtem.core.energy import energy2wavelength

    energy = 1e3
    atoms = Atoms("C", positions=[(0, 0, 0)], cell=[2.0, 2.0, 2.0], pbc=True)
    structure_factor = StructureFactor(
        atoms, g_max=8.0, parametrization="lobato", centering="P"
    )
    kwargs = dict(energy=energy, sg_max=0.2, g_max=4.0)

    standard = BlochWaves(structure_factor, use_wave_eq=False, **kwargs)
    g = standard.g_vec
    evanescent = energy2wavelength(energy) * np.hypot(g[:, 0], g[:, 1]) >= 1
    assert evanescent.any()

    with pytest.warns(UserWarning, match="evanescent"):
        exact = BlochWaves(structure_factor, use_wave_eq="exact", **kwargs)
    np.testing.assert_array_equal(exact.hkl, standard.hkl[~evanescent])

    psi = np.asarray(
        exact.calculate_diffraction_patterns(
            [20.0], return_complex=True, lazy=False
        ).array
    )
    np.testing.assert_allclose((np.abs(psi) ** 2).sum(), 1.0, atol=1e-5)

    with pytest.warns(UserWarning, match="evanescent"):
        BlochWaves(
            structure_factor, use_wave_eq="exact", **{**kwargs, "energy": [1e3, 1.5e3]}
        )


@pytest.mark.parametrize("device", ["cpu", gpu])
def test_kinematical_pattern_weights_follow_use_wave_eq(device):
    # get_kinematical_diffraction_pattern weights |F_g|^2 with a Gaussian in the
    # excitation error of the form use_wave_eq selects; beam selection (sg_max)
    # keeps the Ewald-sphere form for all three.
    from abtem.bloch.utils import excitation_errors

    basis = np.array([[1, 0, 0], [0, 8, -1], [0, 1, 8]])
    orientation_matrix = basis / np.linalg.norm(basis, axis=1)[:, None]
    structure_factor = StructureFactor(
        bulk("Si", cubic=True),
        g_max=4.0,
        parametrization="lobato",
        centering="F",
        device=device,
    )
    sg_max = 0.5
    patterns = {}
    for use_wave_eq in (False, True, "exact"):
        bloch_waves = BlochWaves(
            structure_factor=structure_factor,
            energy=100e3,
            sg_max=sg_max,
            orientation_matrix=orientation_matrix,
            use_wave_eq=use_wave_eq,
            device=device,
        )
        sg = excitation_errors(
            bloch_waves.g_vec, bloch_waves.energy, use_wave_eq=use_wave_eq
        )
        np.testing.assert_array_equal(bloch_waves.excitation_errors(), sg)

        f_squared = (
            np.abs(
                asnumpy(bloch_waves._get_structure_factor_array().array)[
                    bloch_waves.hkl_mask
                ]
            )
            ** 2
        )
        expected = f_squared * np.exp(-(sg**2) / (2 * (sg_max / 3) ** 2))
        pattern = asnumpy(bloch_waves.get_kinematical_diffraction_pattern().array)
        np.testing.assert_allclose(pattern, expected, rtol=1e-5, atol=0)
        patterns[use_wave_eq] = pattern

    # the same beams, but different weights off zone axis
    difference = np.abs(patterns["exact"] - patterns[False]).sum()
    assert difference > 1e-3 * patterns[False].sum()


@pytest.mark.parametrize("device", ["cpu", gpu])
def test_lazy_scattering_matrix_matches_eager(device):
    import dask.array as da

    bloch_waves = _silicon_bloch_waves(device)
    lazy = bloch_waves.calculate_scattering_matrix(50.0, lazy=True)
    assert isinstance(lazy, da.Array)
    eager = bloch_waves.calculate_scattering_matrix(50.0)
    assert not isinstance(eager, da.Array)
    np.testing.assert_allclose(
        asnumpy(lazy.compute()), asnumpy(eager), rtol=0, atol=1e-6
    )


@pytest.mark.slow
# order=1 at 10 keV is used deliberately, as the paraxial reference
@pytest.mark.filterwarnings("ignore:Maximum propagator phase error")
def test_exact_bloch_waves_pair_with_exact_multislice():
    # Bloch waves with use_wave_eq=True solve the paraxial equation that
    # multislice solves with the first-order propagator; use_wave_eq="exact"
    # the non-paraxial one of FourierMultislice(order="exact"). The two place
    # the Ewald sphere differently, by ~lambda^3 g^4 / 8, which matters most at
    # low energy and for the first-order Laue zone (FOLZ). A weakly scattering
    # crystal (one C atom per 4 x 4 x 5 Å cell) keeps the scattering nearly
    # kinematic, so a small beam set converges, while the long c puts its FOLZ
    # ring (~1.8 1/Å at 10 keV) inside the compared beams; there each Bloch-wave
    # variant must agree with its own multislice counterpart, and clearly not
    # with the other.
    from abtem.multislice import FourierMultislice

    energy = 10e3
    atoms = Atoms("C", positions=[(0, 0, 0)], cell=[4.0, 4.0, 5.0], pbc=True)
    potential = abtem.Potential(
        atoms.repeat((1, 1, 40)),
        sampling=0.05,
        slice_thickness=0.25,
        parametrization="lobato",
        projection="finite",  # the 3D potential, as the structure factor has it
    )
    structure_factor = StructureFactor(
        atoms, g_max=4.0, parametrization="lobato", centering="P"
    )

    # The beams sharing a g_perp = (h, k) / a, one per Laue zone l, all fall on
    # the same multislice pixel; at a thickness of whole unit cells their phases
    # exp(2 pi i l z / c) are 1, so the pixel is their coherent sum. Comparing
    # |sum over l|^2 with the pixel intensity avoids assigning it to a single l.
    def multislice(order):
        waves = abtem.PlaneWave(energy=energy).multislice(
            potential, algorithm=FourierMultislice(order=order), lazy=False
        )
        array = np.asarray(waves.array)
        return np.fft.fft2(array) / array.size

    def bloch_waves(use_wave_eq):
        bloch_waves = BlochWaves(
            structure_factor=structure_factor,
            energy=energy,
            sg_max=0.3,
            use_wave_eq=use_wave_eq,
        )
        psi = bloch_waves.calculate_diffraction_patterns(
            potential.thickness, return_complex=True, lazy=False
        )
        summed = {}
        for (h, k, _), value in zip(bloch_waves.hkl, np.asarray(psi.array)):
            summed[(h, k)] = summed.get((h, k), 0.0) + value
        return summed

    ms = {order: multislice(order) for order in (1, "exact")}
    bw = {w: bloch_waves(w) for w in (True, "exact")}

    hk = [(h, k) for h, k in bw[True] if (h, k) != (0, 0) and np.hypot(h, k) / 4.0 <= 2]

    def r_factor(ms, bw):
        a = np.array([abs(bw[h, k]) ** 2 for h, k in hk])
        b = np.array([abs(ms[h % ms.shape[0], k % ms.shape[1]]) ** 2 for h, k in hk])
        return np.abs(a - b).sum() / b.sum()

    # R ~ 1 % for the matched pairs, ~ 10 % for the mixed ones
    for order, use_wave_eq, other in ((1, True, "exact"), ("exact", "exact", True)):
        matched = r_factor(ms[order], bw[use_wave_eq])
        assert matched < 0.03
        assert r_factor(ms[order], bw[other]) > 3 * matched


@pytest.fixture
def float64():
    with abtem.config.set({"precision": "float64"}):
        yield


def _tilted_si_bloch_waves(use_wave_eq):
    # beam || [018] of cubic Si, 7.1 degrees from [001]: g_z != 0 for most beams,
    # so the (1 + g_z / K) metric of the standard form matters. g_max = 3 gives
    # 266 beams (496 at g_max = 4, ~6x slower to solve) with the metric spread
    # over 0.037 (the test needs > 0.02) and the standard form's sum |psi_g|^2
    # off 1 by 7e-6 (the test needs > 1e-6).
    atoms = bulk("Si", cubic=True)
    basis = np.array([[1, 0, 0], [0, 8, -1], [0, 1, 8]])
    orientation_matrix = basis / np.linalg.norm(basis, axis=1)[:, None]
    structure_factor = StructureFactor(
        atoms, g_max=3.0, parametrization="lobato", centering="F"
    )
    return BlochWaves(
        structure_factor=structure_factor,
        energy=100e3,
        sg_max=0.5,
        use_wave_eq=use_wave_eq,
        orientation_matrix=orientation_matrix,
    )


@pytest.mark.parametrize("use_wave_eq", [False, True, "exact"])
@pytest.mark.usefixtures("float64")
def test_bloch_waves_solve_their_eigenproblem_when_tilted(use_wave_eq):
    # The standard form (use_wave_eq=False; Helmholtz with only gamma**2 dropped)
    # is the generalized eigenproblem A C = 2 K gamma B C, with
    # A = 2 K diag(s_g) + U, U_ij = U_{g_i - g_j} and B = diag(1 + g_z / K). The
    # wave-equation forms have B = 1. Compare the eigenvalues and the propagated
    # beams with scipy's generalized Hermitian solver. (Conservation of
    # sum B |psi_g|^2 alone cannot tell the right metric from a wrong one.)
    # The same solution also checks that the scattering-matrix path maps the
    # symmetrized eigenproblem back to beam amplitudes with the same metric
    # (they used not to, off zone axis), and the conserved flux: the
    # wave-equation forms, like multislice, are unitary, sum |psi_g|^2 = 1,
    # while the standard form conserves the current along z instead,
    # sum (1 + g_z / K) |psi_g|^2 = 1.
    import scipy.linalg

    from abtem.bloch.utils import excitation_errors
    from abtem.core.energy import energy2wavelength

    bloch_waves = _tilted_si_bloch_waves(use_wave_eq)
    energy = bloch_waves.energy
    k = 1 / energy2wavelength(energy)
    g = bloch_waves.g_vec
    metric = 1 + g[:, 2] / k if use_wave_eq is False else np.ones(len(g))
    assert use_wave_eq or np.ptp(metric) > 0.02  # the metric matters

    z = np.array([100.0, 300.0, 600.0])
    psi = np.asarray(
        bloch_waves.calculate_diffraction_patterns(
            z, return_complex=True, lazy=False
        ).array
    )

    # the scattering-matrix path
    direct_beam = np.flatnonzero(np.all(bloch_waves.hkl == 0, axis=1))[0]
    S = np.asarray(bloch_waves.calculate_scattering_matrix(z[1]))
    np.testing.assert_allclose(psi[1], S[:, direct_beam], atol=1e-10)

    # the conserved flux
    np.testing.assert_allclose((metric * np.abs(psi) ** 2).sum(-1), 1.0, atol=1e-10)
    if use_wave_eq is False:
        assert abs((np.abs(psi) ** 2).sum(-1) - 1).max() > 1e-6  # the metric matters

    # U from the paraxial form, which carries no metric
    paraxial = bloch_waves if use_wave_eq is True else _tilted_si_bloch_waves(True)
    assert np.array_equal(paraxial.hkl, bloch_waves.hkl)
    A = np.asarray(paraxial.calculate_structure_matrix(lazy=False))
    np.testing.assert_allclose(
        np.diag(A).real, 2 * k * excitation_errors(g, energy, use_wave_eq=True)
    )
    np.fill_diagonal(A, 2 * k * excitation_errors(g, energy, use_wave_eq=use_wave_eq))

    eigenvalues, C = scipy.linalg.eigh(A, np.diag(metric))  # 2 K gamma; C^H B C = 1
    structure_matrix = np.asarray(bloch_waves.calculate_structure_matrix(lazy=False))
    np.testing.assert_allclose(
        np.linalg.eigvalsh(structure_matrix), eigenvalues, rtol=0, atol=1e-9
    )

    # psi(0) = C alpha = e_0, so alpha = C^H B e_0
    initial = np.all(bloch_waves.hkl == 0, axis=1) * metric
    alpha = C.conj().T @ initial
    phases = np.exp(2j * np.pi * z[:, None] * eigenvalues[None] / (2 * k))
    expected = (phases * alpha) @ C.T
    np.testing.assert_allclose(psi, expected, rtol=0, atol=1e-9)


# --- abTEM/abTEM#455 --------------------------------------------------------


def _si_structure_factor():
    return StructureFactor(bulk("Si", cubic=True), g_max=4.0)


# With sg_max=0.02 these energies select 21 and 37 beams of Si (at sg_max=0.1
# both select the same 97, so each energy's beams embedded into the union beam
# set would go untested); _multi_energy_bloch_waves checks that they differ.
ENERGIES = (100e3, 200e3)
SG_MAX = 0.02


def _multi_energy_bloch_waves(sf):
    multi = BlochWaves(sf, energy=list(ENERGIES), sg_max=SG_MAX)
    beam_sets = {frozenset(map(tuple, multi.select_energy(e).hkl)) for e in ENERGIES}
    assert len(beam_sets) == len(ENERGIES), "the energies select the same beams"
    return multi


@pytest.mark.parametrize(
    "method, args",
    [("calculate_structure_matrix", ()), ("calculate_scattering_matrix", (50.0,))],
)
def test_matrix_methods_need_a_single_energy(method, args):
    # the energies' beam sets differ in size, so there is no common matrix to
    # stack; they used to answer silently for the first energy
    sf = _si_structure_factor()
    multi = _multi_energy_bloch_waves(sf)
    with pytest.raises(ValueError, match="select_energy"):
        getattr(multi, method)(*args)
    getattr(multi.select_energy(200e3), method)(*args)


def test_select_energy_equals_single_energy_bloch_waves():
    sf = _si_structure_factor()
    multi = _multi_energy_bloch_waves(sf)
    for energy in ENERGIES:
        selected = multi.select_energy(energy)
        single = BlochWaves(sf, energy=energy, sg_max=SG_MAX)
        assert selected.energy == energy
        np.testing.assert_array_equal(selected.hkl, single.hkl)
        np.testing.assert_allclose(
            selected.calculate_structure_matrix(lazy=False),
            single.calculate_structure_matrix(lazy=False),
        )
    with pytest.raises(ValueError, match="not one of"):
        multi.select_energy(300e3)
    single = BlochWaves(sf, energy=100e3, sg_max=SG_MAX)
    assert single.select_energy(100e3) is single


def _per_energy_rows(multi_hkl, single_hkl):
    index = {tuple(h): i for i, h in enumerate(multi_hkl)}
    return np.array([index[tuple(h)] for h in single_hkl])


def test_excitation_errors_with_several_energies():
    sf = _si_structure_factor()
    multi = _multi_energy_bloch_waves(sf)
    sg = multi.excitation_errors()
    assert sg.shape == (len(ENERGIES), len(multi.hkl))
    for row, energy in zip(sg, ENERGIES):
        single = BlochWaves(sf, energy=energy, sg_max=SG_MAX)
        rows = _per_energy_rows(multi.hkl, single.hkl)
        np.testing.assert_allclose(row[rows], single.excitation_errors())
    assert not np.allclose(sg[0], sg[1])  # really per energy


def test_kinematical_pattern_with_several_energies():
    from abtem.core.axes import EnergyAxis

    sf = _si_structure_factor()
    multi = _multi_energy_bloch_waves(sf)
    pattern = multi.get_kinematical_diffraction_pattern()
    assert isinstance(pattern.ensemble_axes_metadata[0], EnergyAxis)
    assert pattern.array.shape == (len(ENERGIES), len(multi.hkl))
    for member, energy in zip(np.asarray(pattern.array), ENERGIES):
        single = BlochWaves(sf, energy=energy, sg_max=SG_MAX)
        rows = _per_energy_rows(multi.hkl, single.hkl)
        np.testing.assert_allclose(
            member[rows], single.get_kinematical_diffraction_pattern().array
        )
        others = np.setdiff1d(np.arange(len(multi.hkl)), rows)
        assert np.all(member[others] == 0)


@pytest.mark.parametrize("lazy", [False, True], ids=["eager", "lazy"])
def test_diffraction_patterns_with_several_energies(lazy):
    # each energy on its own beams, embedded into the union beam set
    sf = _si_structure_factor()
    multi = _multi_energy_bloch_waves(sf)
    thicknesses = [10.0, 20.0]
    patterns = multi.calculate_diffraction_patterns(thicknesses, lazy=lazy)
    assert patterns.array.shape == (len(ENERGIES), len(thicknesses), len(multi.hkl))
    for member, energy in zip(np.asarray(patterns.compute().array), ENERGIES):
        single = BlochWaves(sf, energy=energy, sg_max=SG_MAX)
        rows = _per_energy_rows(multi.hkl, single.hkl)
        expected = single.calculate_diffraction_patterns(thicknesses, lazy=False)
        np.testing.assert_allclose(member[:, rows], expected.array, atol=1e-12)
        others = np.setdiff1d(np.arange(len(multi.hkl)), rows)
        assert np.all(member[:, others] == 0)


def test_several_energies_honor_lazy_false():
    bloch_waves = _multi_energy_bloch_waves(_si_structure_factor())
    thicknesses = [10.0, 20.0]

    eager = bloch_waves.calculate_diffraction_patterns(thicknesses, lazy=False)
    lazy = bloch_waves.calculate_diffraction_patterns(thicknesses, lazy=True).compute()
    assert not eager.is_lazy
    np.testing.assert_allclose(eager.array, lazy.array)

    eager = bloch_waves.calculate_exit_waves(thicknesses, gpts=(16, 16), lazy=False)
    lazy = bloch_waves.calculate_exit_waves(thicknesses, gpts=(16, 16)).compute()
    assert not eager.is_lazy
    np.testing.assert_allclose(eager.array, lazy.array)


@pytest.mark.parametrize("criterion", ["intensity", "distance"])
def test_sort_indexed_diffraction_patterns(criterion):
    bloch_waves = BlochWaves(_si_structure_factor(), energy=100e3, sg_max=0.1)
    spots = bloch_waves.calculate_diffraction_patterns([10.0, 20.0], lazy=False)

    sorted_spots = spots.sort(criterion)

    if criterion == "intensity":
        key = np.asarray(sorted_spots.array).max(axis=0)
    else:
        key = np.linalg.norm(sorted_spots.positions, axis=-1).max(axis=0)
    assert np.all(np.diff(key) <= 1e-12)  # descending
    np.testing.assert_array_equal(
        sorted_spots.reciprocal_lattice_vectors, spots.reciprocal_lattice_vectors
    )
    # the same spots, reordered
    before = dict(zip(map(tuple, spots.miller_indices), np.asarray(spots.array).T))
    for hkl, values in zip(
        map(tuple, sorted_spots.miller_indices), np.asarray(sorted_spots.array).T
    ):
        np.testing.assert_array_equal(values, before[hkl])

    with pytest.raises(RuntimeError, match="lazy"):
        bloch_waves.calculate_diffraction_patterns(10.0, lazy=True).sort(criterion)


@pytest.mark.parametrize("thicknesses", [10.0, [10.0, 20.0]])
def test_positions_dict_maps_every_spot_to_its_position(thicknesses):
    bloch_waves = BlochWaves(_si_structure_factor(), energy=100e3, sg_max=0.1)
    spots = bloch_waves.calculate_diffraction_patterns(thicknesses, lazy=False)
    positions = spots.positions_dict
    assert len(positions) == len(spots.miller_indices)
    for hkl, position in zip(
        map(tuple, spots.miller_indices), np.moveaxis(spots.positions, -2, 0)
    ):
        np.testing.assert_array_equal(positions[hkl], position)
    np.testing.assert_array_equal(positions[(0, 0, 0)], 0.0)


@pytest.mark.parametrize("lazy", [False, True])
def test_projected_potential_sequence_slice_thickness(lazy):
    sf = _si_structure_factor()
    depth = sf.cell[2, 2]
    potential = sf.get_projected_potential(
        slice_thickness=[2.0, 2.0, depth - 4.0], lazy=lazy
    )
    assert len(potential.slice_thickness) == 3
    assert np.isclose(sum(potential.slice_thickness), depth)
    # slicing only redistributes the potential along z
    reference = sf.get_projected_potential(slice_thickness=2.0, lazy=lazy)
    np.testing.assert_allclose(
        np.asarray(potential.compute().array).sum(0),
        np.asarray(reference.compute().array).sum(0),
        rtol=1e-5,
        atol=1e-6,
    )

    with pytest.raises(ValueError, match="add up"):
        sf.get_projected_potential(slice_thickness=[2.0, 2.0], lazy=lazy)
    with pytest.raises(ValueError, match="at least one z grid point"):
        sf.get_projected_potential(slice_thickness=[depth - 1e-3, 1e-3], lazy=lazy)


@pytest.mark.parametrize("lazy", [False, True])
def test_projected_potential_slices_are_centred_on_their_slices(lazy):
    # One atom at the middle of the middle of three slices, which put m, k and m
    # planes of the potential in the slices: the potential is mirror-symmetric
    # about the atom, and so are the outer slices. Plane j stands for the heights
    # within dz / 2 of it, so a slice limit on a plane splits it between the
    # slices. Summing whole planes from each lower limit (a left Riemann sum) put
    # each slice integral dz / 2 below its slice, so the outer slices differed.
    cell = (3.0, 3.2, 4.0)

    def structure_factor(z):
        atoms = Atoms("C", positions=[(1.1, 1.3, z)], cell=cell, pbc=True)
        return StructureFactor(atoms, g_max=4.0, thermal_sigma=0.1)

    num_planes = structure_factor(0.0).get_potential_3d(lazy=False).shape[-1]
    dz = cell[2] / num_planes
    outer = num_planes // 3
    planes = (outer, num_planes - 2 * outer, outer)
    potential = structure_factor((outer + planes[1] / 2) * dz).get_projected_potential(
        slice_thickness=[n * dz for n in planes], lazy=lazy
    )
    array = np.asarray(potential.compute().array)

    assert len(array) == 3
    scale = np.abs(array[0]).max()
    assert scale > 0
    np.testing.assert_allclose(array[0], array[2], rtol=0, atol=1e-5 * scale)


@pytest.mark.parametrize("lazy", [False, True])
def test_projected_potential_sampling_and_integer_gpts(lazy):
    sf = _si_structure_factor()
    default = sf.get_projected_potential(slice_thickness=2.0, lazy=lazy)
    sampled = sf.get_projected_potential(slice_thickness=2.0, sampling=0.05, lazy=lazy)
    assert sampled.gpts != default.gpts
    np.testing.assert_allclose(sampled.sampling, 0.05, rtol=0.01)
    assert sf.get_projected_potential(slice_thickness=2.0, gpts=64, lazy=lazy).gpts == (
        64,
        64,
    )


@pytest.mark.parametrize("device", ["cpu", gpu])
def test_kinematical_pattern_and_eager_exit_waves_on_device(device):
    # NumPy excitation errors / reciprocal vectors used to meet CuPy data
    from abtem.core.backend import asnumpy, get_array_module

    sf = StructureFactor(bulk("Si", cubic=True), g_max=4.0, device=device)
    reference_sf = StructureFactor(bulk("Si", cubic=True), g_max=4.0, device="cpu")
    for method, kwargs in (
        ("get_kinematical_diffraction_pattern", {}),
        ("calculate_exit_waves", dict(thicknesses=[10.0], gpts=(16, 16), lazy=False)),
    ):
        result = getattr(
            BlochWaves(sf, energy=100e3, sg_max=0.1, device=device), method
        )(**kwargs)
        expected = getattr(BlochWaves(reference_sf, energy=100e3, sg_max=0.1), method)(
            **kwargs
        )
        np.testing.assert_allclose(
            asnumpy(result.array), asnumpy(expected.array), rtol=1e-5, atol=1e-7
        )


def _intensities_by_hkl(diffraction_patterns):
    # map each Miller index to its intensities; ensembles and single orientations
    # generally include different sets of beams
    diffraction_patterns = diffraction_patterns.to_cpu().compute()
    array = np.asarray(diffraction_patterns.array)
    return {
        tuple(int(i) for i in hkl): array[..., j]
        for j, hkl in enumerate(diffraction_patterns.miller_indices)
    }


def _assert_matches_single_orientation(ensemble_pattern, single_pattern):
    ensemble = _intensities_by_hkl(ensemble_pattern)
    single = _intensities_by_hkl(single_pattern)
    assert set(single) <= set(ensemble)
    for hkl, value in ensemble.items():
        np.testing.assert_allclose(
            value, single.get(hkl, np.zeros_like(value)), atol=1e-6
        )


@pytest.mark.parametrize("lazy", [True, False])
def test_zero_width_rotation_ensemble_diffraction_matches_unrotated(lazy):
    silicon_bloch_waves = _silicon_bloch_waves("cpu")
    thicknesses = [50.0, 100.0]
    ensemble = silicon_bloch_waves.rotate("x", abtem.distributions.uniform(0.0, 0.0, 2))
    assert isinstance(ensemble, BlochwaveEnsemble)

    patterns = ensemble.calculate_diffraction_patterns(thicknesses, lazy=lazy)
    assert patterns.is_lazy == lazy
    assert [axis.label for axis in patterns.ensemble_axes_metadata] == [
        "x_rotation",
        "z",
    ]
    patterns = patterns.compute()

    reference = silicon_bloch_waves.calculate_diffraction_patterns(
        thicknesses, lazy=False
    )
    assert patterns.shape == (2,) + reference.shape
    np.testing.assert_array_equal(patterns.miller_indices, reference.miller_indices)
    for i in range(2):
        np.testing.assert_allclose(patterns.array[i], reference.array, atol=1e-6)


@pytest.mark.parametrize("lazy", [True, False])
def test_zero_width_rotation_ensemble_exit_waves_match_unrotated(lazy):
    silicon_bloch_waves = _silicon_bloch_waves("cpu")
    ensemble = silicon_bloch_waves.rotate("x", abtem.distributions.uniform(0.0, 0.0, 2))

    exit_waves = ensemble.calculate_exit_waves([50.0], gpts=(32, 32), lazy=lazy)
    assert exit_waves.is_lazy == lazy
    exit_waves = exit_waves.compute()

    reference = silicon_bloch_waves.calculate_exit_waves(
        [50.0], gpts=(32, 32), lazy=False
    )
    assert exit_waves.shape == (2,) + reference.shape
    for i in range(2):
        np.testing.assert_allclose(exit_waves.array[i], reference.array, atol=1e-6)


@pytest.mark.parametrize("lazy", [True, False])
def test_rotation_ensemble_matches_individually_rotated_bloch_waves(lazy):
    silicon_bloch_waves = _silicon_bloch_waves("cpu")
    # Regression test for SciPy >= 1.18, which rejects 1-D angle arrays for a
    # single-axis Euler sequence. Two distributions also check that the ensemble
    # composes the rotations in the same order as a non-ensemble rotate call.
    x_angles = np.array([0.0, 0.01])
    y_angles = np.array([-0.005, 0.0, 0.008])
    ensemble = silicon_bloch_waves.rotate(
        "x",
        abtem.distributions.from_values(x_angles),
        "y",
        abtem.distributions.from_values(y_angles),
    )

    patterns = ensemble.calculate_diffraction_patterns([50.0], lazy=lazy).compute()
    assert patterns.shape[:3] == (2, 3, 1)
    # with extent=None the ensemble uses the largest rotated-cell bounds of all its
    # members, so fix the extent to compare with single orientations
    exit_wave_kwargs = {"gpts": (32, 32), "extent": (5.43, 5.43)}
    exit_waves = ensemble.calculate_exit_waves(
        [50.0], lazy=lazy, **exit_wave_kwargs
    ).compute()
    assert exit_waves.shape == (2, 3, 1, 32, 32)

    for i, x in enumerate(x_angles):
        for j, y in enumerate(y_angles):
            single = silicon_bloch_waves.rotate("x", x, "y", y)
            _assert_matches_single_orientation(
                patterns[i, j], single.calculate_diffraction_patterns([50.0])
            )
            np.testing.assert_allclose(
                exit_waves.array[i, j],
                single.calculate_exit_waves([50.0], **exit_wave_kwargs).compute().array,
                atol=1e-5,
            )


def test_rotation_ensemble_with_multi_axis_sequence():
    silicon_bloch_waves = _silicon_bloch_waves("cpu")
    angles = np.array([[0.0, 0.01], [0.01, -0.005]])
    ensemble = silicon_bloch_waves.rotate("xy", angles)
    assert isinstance(ensemble, BlochwaveEnsemble)

    patterns = ensemble.calculate_diffraction_patterns([50.0]).compute()
    assert patterns.shape[:2] == (2, 1)

    for i, (x, y) in enumerate(angles):
        single = silicon_bloch_waves.rotate("xy", np.array([x, y]))
        _assert_matches_single_orientation(
            patterns[i], single.calculate_diffraction_patterns([50.0])
        )


def test_rotation_ensemble_with_fixed_and_distributed_rotations():
    silicon_bloch_waves = _silicon_bloch_waves("cpu")
    y_angles = np.array([0.0, 0.3, 0.5])
    ensemble = silicon_bloch_waves.rotate(
        "x", 0.4, "y", abtem.distributions.from_values(y_angles), degrees=True
    )
    assert ensemble.ensemble_shape == (3,)

    patterns = ensemble.calculate_diffraction_patterns([50.0]).compute()
    assert patterns.shape[:2] == (3, 1)

    for i, y in enumerate(y_angles):
        single = silicon_bloch_waves.rotate("x", 0.4, "y", y, degrees=True)
        _assert_matches_single_orientation(
            patterns[i], single.calculate_diffraction_patterns([50.0])
        )


def _silicon_bloch_waves(device, g_max=4.0, sg_max=0.1):
    structure_factor = StructureFactor(
        bulk("Si", "diamond", a=5.43, cubic=True),
        g_max=g_max,
        parametrization="lobato",
        thermal_sigma=0.0,
        device=device,
    )
    return BlochWaves(
        structure_factor=structure_factor, energy=200e3, sg_max=sg_max, device=device
    )


# Bloch waves honor the 'precision' setting, so the host reference is pinned to
# double precision here: the tests then measure the accelerator's error against
# an accurate result, not against a second single-precision one. An accelerator
# may well be single precision -- Metal always is -- so the tolerances allow for
# float32 against float64, not merely for a different order of operations.
@pytest.mark.parametrize("device", [gpu])
def test_bloch_wave_diffraction_patterns_match_cpu(device):
    thicknesses = [50.0, 200.0, 1000.0]
    with abtem.config.set({"precision": "float64"}):
        reference = asnumpy(
            _silicon_bloch_waves("cpu")
            .calculate_diffraction_patterns(thicknesses=thicknesses)
            .compute()
            .array
        )
    result = asnumpy(
        _silicon_bloch_waves(device)
        .calculate_diffraction_patterns(thicknesses=thicknesses)
        .compute()
        .array
    )

    assert result.shape == reference.shape
    np.testing.assert_allclose(result, reference, atol=1e-5 * np.abs(reference).max())


@pytest.mark.parametrize("device", [gpu])
def test_bloch_wave_scattering_matrix_matches_cpu(device):
    with abtem.config.set({"precision": "float64"}):
        reference = asnumpy(
            _silicon_bloch_waves("cpu").calculate_scattering_matrix(50.0)
        )
    result = asnumpy(_silicon_bloch_waves(device).calculate_scattering_matrix(50.0))

    np.testing.assert_allclose(result, reference, atol=3e-5 * np.abs(reference).max())


# 721 beams at 5000 Å put the norm of the exponent in the thousands, where
# scaling and squaring breaks down at single precision. Exponentiated in
# complex64, Metal's scattering matrix was off by 9e-3; the matrix exponential
# is now done in double, leaving the 8e-4 that the single-precision structure
# matrix alone accounts for.
@pytest.mark.parametrize("device", [gpu])
def test_many_beam_scattering_matrix_matches_cpu(device):
    with abtem.config.set({"precision": "float64"}):
        reference = asnumpy(
            _silicon_bloch_waves(
                "cpu", g_max=6.0, sg_max=0.3
            ).calculate_scattering_matrix(5000.0)
        )
    result = asnumpy(
        _silicon_bloch_waves(device, g_max=6.0, sg_max=0.3).calculate_scattering_matrix(
            5000.0
        )
    )

    assert reference.shape == (721, 721)
    assert np.isfinite(result).all()
    np.testing.assert_allclose(result, reference, atol=2e-3)


# The same 721 beams on the CPU, at 1000 Å. Exponentiated in complex64, the
# scattering matrix came out NaN; with the exponent formed and exponentiated in
# double, float32 agrees with float64 to 6.5e-5, the share of the
# single-precision structure matrix (2.1e-4 if the exponent is formed in single
# precision before the exponential).
def test_single_precision_scattering_matrix_matches_double():
    scattering_matrices = {}
    for precision in ("float32", "float64"):
        with abtem.config.set({"precision": precision}):
            scattering_matrices[precision] = _silicon_bloch_waves(
                "cpu", g_max=6.0, sg_max=0.3
            ).calculate_scattering_matrix(1000.0)

    result = scattering_matrices["float32"]
    reference = scattering_matrices["float64"]
    assert reference.shape == (721, 721)
    assert result.dtype == np.complex64
    assert np.isfinite(result).all()
    np.testing.assert_allclose(result, reference, atol=1.5e-4)


# Every lazy Bloch-wave array must declare the dtype its blocks actually
# compute, and both must follow the 'precision' setting. NumPy float64 scalars
# and host arrays (the cell volume, the M matrix, the excitation errors, the
# thicknesses) used to widen a float32 calculation to complex128 on the host,
# leaving a float32 meta over float64 data.
@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize("device", ["cpu", gpu])
def test_bloch_wave_dtypes_follow_precision(device, precision):
    real = np.dtype(precision)
    complex_ = np.result_type(real, np.complex64)
    with abtem.config.set({"precision": precision}):
        bloch_waves = _silicon_bloch_waves(device)
        structure_factor = bloch_waves.structure_factor
        calculations = {
            "structure factors": (
                lambda lazy: structure_factor.build(lazy=lazy).array,
                complex_,
            ),
            "structure matrix": (
                lambda lazy: bloch_waves.calculate_structure_matrix(lazy=lazy),
                complex_,
            ),
            "intensities": (
                lambda lazy: (
                    bloch_waves.calculate_diffraction_patterns(
                        [50.0, 1000.0], lazy=lazy
                    ).array
                ),
                real,
            ),
            "intensities, scalar thickness": (
                lambda lazy: (
                    bloch_waves.calculate_diffraction_patterns(50.0, lazy=lazy).array
                ),
                real,
            ),
            "amplitudes": (
                lambda lazy: (
                    bloch_waves.calculate_diffraction_patterns(
                        [50.0], return_complex=True, lazy=lazy
                    ).array
                ),
                complex_,
            ),
            "exit waves": (
                lambda lazy: (
                    bloch_waves.calculate_exit_waves(
                        [50.0, 1000.0], gpts=(16, 16), lazy=lazy
                    ).array
                ),
                complex_,
            ),
            "exit waves, scalar thickness": (
                lambda lazy: (
                    bloch_waves.calculate_exit_waves(
                        50.0, gpts=(16, 16), lazy=lazy
                    ).array
                ),
                complex_,
            ),
        }

        for name, (calculate, expected) in calculations.items():
            lazy_array = calculate(True)
            assert lazy_array.dtype == expected, f"{name}: declared meta"
            assert lazy_array.compute().dtype == expected, f"{name}: computed"
            assert calculate(False).dtype == expected, f"{name}: eager"

        assert bloch_waves.calculate_scattering_matrix(50.0).dtype == complex_


# The cell depth came in as a NumPy float64 scalar, widening a float32
# potential to float64 under a float32 meta.
@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize("lazy", [True, False], ids=["lazy", "eager"])
def test_potential_from_structure_factor_follows_precision(precision, lazy):
    with abtem.config.set({"precision": precision}):
        structure_factor = _silicon_bloch_waves("cpu").structure_factor
        potential = structure_factor.get_projected_potential(
            slice_thickness=5.43 / 4, lazy=lazy
        )
        assert potential.array.dtype == precision
        assert potential.compute().array.dtype == precision


@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize("device", ["cpu", gpu])
def test_bloch_waves_warn_in_single_precision(device, precision, monkeypatch):
    with abtem.config.set({"precision": precision}):
        bloch_waves = _silicon_bloch_waves(device)
        calculations = [
            lambda: bloch_waves.calculate_diffraction_patterns([50.0]).compute(),
            lambda: bloch_waves.calculate_exit_waves(50.0, gpts=(16, 16)).compute(),
            lambda: bloch_waves.calculate_scattering_matrix(50.0),
        ]

        for calculate in calculations:
            # The warning is shown once per process; forget earlier ones.
            monkeypatch.setattr(
                abtem.bloch.dynamical, "_issued_precision_warnings", set()
            )
            if precision == "float32":
                with pytest.warns(BlochWavePrecisionWarning, match="precision"):
                    calculate()
            else:
                with warnings.catch_warnings():
                    warnings.simplefilter("error", BlochWavePrecisionWarning)
                    calculate()


def test_bloch_wave_precision_warning_is_shown_once():
    with abtem.config.set({"precision": "float32"}):
        bloch_waves = _silicon_bloch_waves("cpu")
        abtem.bloch.dynamical._issued_precision_warnings.clear()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for thickness in (50.0, [50.0, 100.0]):
                bloch_waves.calculate_diffraction_patterns(thickness).compute()
            bloch_waves.calculate_scattering_matrix(50.0)

    assert [w.category for w in caught].count(BlochWavePrecisionWarning) == 1


def _hermitian_propagator_argument(dtype):
    # i*H for a Hermitian H, the form expm takes in calculate_scattering_matrix,
    # with a norm large enough that scaling and squaring is exercised.
    rng = np.random.default_rng(0)
    H = rng.normal(size=(64, 64)) + 1j * rng.normal(size=(64, 64))
    return (1j * (H + H.conj().T)).astype(dtype)


@requires_gpu
@pytest.mark.parametrize(
    "dtype, tolerance", [(np.complex128, 1e-10), (np.complex64, 1e-4)]
)
def test_cupy_expm_matches_scipy(dtype, tolerance):
    import cupy as cp
    from scipy.linalg import expm as expm_scipy

    from abtem.bloch.matrix_exponential import expm as expm_cupy

    a = _hermitian_propagator_argument(dtype)
    reference = expm_scipy(a.astype(np.complex128))
    result = expm_cupy(cp.asarray(a))

    # The input precision is kept, not widened by float64 constants.
    assert result.dtype == dtype
    result = cp.asnumpy(result)
    np.testing.assert_allclose(
        result, reference, atol=tolerance * np.abs(reference).max()
    )


def _cbed_silicon(device="cpu", semiangle_cutoff=9.0, cells=4, **probe_kwargs):
    # Si [001] in a 2 x 2 cell window at 200 kV, with 2.3 mrad pixels: 9 mrad
    # discs overlap the (220) discs, 13 mrad away. The multislice reference uses
    # the potential of the same structure factor, built on the host.
    atoms = bulk("Si", "diamond", a=5.43, cubic=True)

    def structure_factor(device):
        return StructureFactor(
            atoms, g_max=3.0, parametrization="lobato", thermal_sigma=0.0, device=device
        )

    bloch_waves = BlochWaves(
        structure_factor=structure_factor(device),
        energy=200e3,
        sg_max=0.3,
        g_max=1.5,
        device=device,
    )
    potential = abtem.CrystalPotential(
        structure_factor("cpu").get_projected_potential(
            slice_thickness=atoms.cell[2, 2] / 4, lazy=False
        ),
        repetitions=(2, 2, cells),
    )
    probe = abtem.Probe(
        semiangle_cutoff=semiangle_cutoff, energy=200e3, device=device, **probe_kwargs
    ).match_grid(potential)
    return bloch_waves, probe, potential


@pytest.fixture(scope="module")
def silicon_cbed():
    with abtem.config.set({"precision": "float64"}):
        bloch_waves, probe, potential = _cbed_silicon(defocus=50.0)
        position = (1.6, 3.0)
        thicknesses = [0.0, potential.thickness]
        pacbed = bloch_waves.calculate_cbed_patterns(probe, thicknesses).compute()
        coherent = bloch_waves.calculate_cbed_patterns(
            probe, thicknesses, scan=[position]
        ).compute()
    return probe, potential, position, pacbed.array, coherent.array


@pytest.mark.usefixtures("float64")
def test_cbed_at_zero_thickness_is_the_probe(silicon_cbed):
    # Only the direct beam leaves a crystal of zero thickness, so every plane
    # wave stays in its pixel: both patterns are the probe's own diffraction
    # pattern, zero outside the aperture, with its soft edge.
    probe, _, _, pacbed, coherent = silicon_cbed
    expected = probe.build(lazy=False).diffraction_patterns(max_angle=None).array
    np.testing.assert_allclose(pacbed[0], expected, atol=1e-12)
    np.testing.assert_allclose(coherent[0], expected, atol=1e-12)


def _r_factor(result, reference):
    return np.abs(result - reference).sum() / reference.sum()


@pytest.mark.usefixtures("float64")
def test_cbed_matches_multislice(silicon_cbed):
    # Oracle: multislice of the same potential. Without a scan the plane waves
    # add incoherently, which is the pattern averaged over probe positions (a
    # 4 x 4 grid in one cell averages out the interference of the overlapping
    # discs); at one position they add coherently, with the probe's defocus.
    probe, potential, position, pacbed, coherent = silicon_cbed
    scan = abtem.GridScan(start=(0, 0), end=(5.43, 5.43), gpts=4, endpoint=False)
    averaged = probe.multislice(potential, scan=scan, lazy=False)
    averaged = averaged.diffraction_patterns(max_angle=None).array.mean((0, 1))
    at_position = probe.multislice(potential, scan=[position], lazy=False)
    at_position = at_position.diffraction_patterns(max_angle=None).array

    assert _r_factor(pacbed[1], averaged) < 0.01
    assert _r_factor(coherent[1], at_position) < 0.01
    # the discs overlap: the averaged pattern is not that at one position
    assert _r_factor(pacbed[1], at_position) > 10 * _r_factor(coherent[1], at_position)


@pytest.mark.usefixtures("float64")
def test_cbed_of_a_tilted_beam_matches_multislice():
    # A probe tilted by -tau in x meets the crystal as in multislice, with the
    # pattern centred on the beam. Rotating the crystal by +tau about y instead
    # sends the beam along -tau in x of the crystal: the same pattern, unlike
    # that of a tilt of +tau.
    bloch_waves, probe, potential = _cbed_silicon(semiangle_cutoff=4.0, cells=12)
    references = {}
    for tilt in (-10.0, 10.0):
        tilted = probe.copy()
        tilted.tilt = (tilt, 0.0)
        reference = tilted.multislice(potential, lazy=False)
        references[tilt] = reference.diffraction_patterns(max_angle=None).array

    tilted.tilt = (-10.0, 0.0)
    result = bloch_waves.calculate_cbed_patterns(tilted, potential.thickness)
    assert _r_factor(result.compute().array, references[-10.0]) < 0.03

    rotated = bloch_waves.rotate("y", 0.01).calculate_cbed_patterns(
        probe, potential.thickness
    )
    rotated = rotated.compute().array
    assert _r_factor(rotated, references[-10.0]) < 0.03
    assert _r_factor(rotated, references[10.0]) > 0.1

    # Looking along x, Si shows the same projected lattice. The orientations
    # are passed as matrices, so a 90 degree rotation meets no gimbal lock.
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="Gimbal lock")
        along_x = bloch_waves.rotate("y", np.pi / 2).calculate_cbed_patterns(
            probe, potential.thickness
        )
    along_z = bloch_waves.calculate_cbed_patterns(probe, potential.thickness)
    assert _r_factor(along_x.compute().array, along_z.compute().array) < 0.01


def test_cbed_axes_and_laziness():
    bloch_waves, probe, _ = _cbed_silicon(semiangle_cutoff=3.0)
    scan = abtem.GridScan(start=(0, 0), end=(5.43, 5.43), gpts=(2, 3))
    for kwargs, ensemble_shape in (
        (dict(thicknesses=20.0), ()),
        (dict(thicknesses=[10.0, 20.0]), (2,)),
        (dict(thicknesses=20.0, scan=[(1.0, 2.0)]), ()),
        (dict(thicknesses=[10.0, 20.0], scan=scan), (2, 3, 2)),
    ):
        lazy = bloch_waves.calculate_cbed_patterns(probe, **kwargs)
        assert isinstance(lazy, abtem.DiffractionPatterns)
        assert lazy.ensemble_shape == ensemble_shape
        assert lazy.base_shape == probe.gpts
        assert lazy.sampling == pytest.approx(probe.reciprocal_space_sampling)
        assert lazy.metadata["energy"] == 200e3

        eager = bloch_waves.calculate_cbed_patterns(probe, lazy=False, **kwargs)
        np.testing.assert_allclose(lazy.compute().array, eager.array, atol=1e-6)

    # a probe's own scan positions are the scan
    own_positions = probe.copy()
    own_positions.scan_positions = scan
    result = bloch_waves.calculate_cbed_patterns(own_positions, [10.0, 20.0])
    assert result.ensemble_axes_metadata == lazy.ensemble_axes_metadata
    np.testing.assert_allclose(result.compute().array, eager.array, atol=1e-6)

    for precision in ("float32", "float64"):
        with abtem.config.set({"precision": precision}):
            result = bloch_waves.calculate_cbed_patterns(probe, 20.0)
            assert result.compute().array.dtype == np.dtype(precision)


def test_cbed_probe_ensembles_match_their_members():
    # Aberration and aperture series share the Bloch-wave solutions, a tilt
    # series and several energies do not; every member is the pattern of the
    # probe with that member's values.
    bloch_waves, probe, _ = _cbed_silicon(semiangle_cutoff=3.0)
    bloch_waves = BlochWaves(
        structure_factor=bloch_waves.structure_factor,
        energy=[150e3, 200e3],
        sg_max=0.3,
        g_max=1.5,
    )
    tilts = abtem.distributions.from_values([0.0, 2.0])
    semiangles = abtem.distributions.from_values([2.5, 3.5])
    ensemble = abtem.Probe(
        semiangle_cutoff=semiangles,
        defocus=[0.0, 40.0],
        tilt=(tilts, 1.0),
        extent=probe.extent,
        gpts=probe.gpts,
    )
    scan = abtem.GridScan(start=(0, 0), end=(5.43, 5.43), gpts=(1, 2))
    patterns = bloch_waves.calculate_cbed_patterns(ensemble, [10.0, 20.0], scan=scan)

    assert patterns.ensemble_shape == (2, 2, 2, 1, 2, 2, 2)
    assert [type(axis).__name__ for axis in patterns.ensemble_axes_metadata] == [
        "AxisAlignedTiltAxis",
        "ParameterAxis",
        "ParameterAxis",
        "ScanAxis",
        "ScanAxis",
        "EnergyAxis",
        "ThicknessAxis",
    ]
    assert patterns.metadata["energy"] is None

    patterns = patterns.compute().array
    for tilt, defocus, semiangle, energy in ((0, 1, 0, 1), (1, 0, 1, 0)):
        member = abtem.Probe(
            semiangle_cutoff=semiangles.values[semiangle],
            defocus=[0.0, 40.0][defocus],
            tilt=(tilts.values[tilt], 1.0),
            energy=bloch_waves._energies[energy],
            extent=probe.extent,
            gpts=probe.gpts,
        )
        expected = bloch_waves.calculate_cbed_patterns(member, [10.0, 20.0], scan=scan)
        np.testing.assert_allclose(
            patterns[tilt, defocus, semiangle, :, :, energy],
            expected.compute().array,
            atol=1e-6,
        )

    # paired tilts, as in precession, are members as well
    tilts = precession_tilts(2.0, 3)
    precession = probe.copy()
    precession.tilt = tilts
    patterns = bloch_waves.calculate_cbed_patterns(precession, 20.0)
    assert [type(axis).__name__ for axis in patterns.ensemble_axes_metadata] == [
        "TiltAxis"
    ]
    patterns = patterns.compute().array
    for i, tilt in enumerate(tilts):
        member = probe.copy()
        member.tilt = tuple(tilt)
        expected = bloch_waves.calculate_cbed_patterns(member, 20.0)
        np.testing.assert_allclose(patterns[i], expected.compute().array, atol=1e-6)


def test_cbed_rejects_invalid_inputs():
    bloch_waves, probe, _ = _cbed_silicon(semiangle_cutoff=3.0)
    other_energy = abtem.Probe(
        semiangle_cutoff=3.0, energy=100e3, extent=probe.extent, gpts=probe.gpts
    )
    with pytest.raises(ValueError, match="not among"):
        bloch_waves.calculate_cbed_patterns(other_energy, 20.0)

    off_grid = abtem.Probe(semiangle_cutoff=3.0, energy=200e3, extent=15.0, gpts=48)
    with pytest.warns(UserWarning, match="projected lattice"):
        bloch_waves.calculate_cbed_patterns(off_grid, 20.0)

    own_positions = probe.copy()
    own_positions.scan_positions = [(1.0, 2.0)]
    with pytest.raises(ValueError, match="not both"):
        bloch_waves.calculate_cbed_patterns(own_positions, 20.0, scan=[(1.0, 2.0)])


@pytest.mark.parametrize("device", [gpu])
def test_cbed_matches_cpu(device):
    kwargs = dict(thicknesses=[10.0, 20.0], scan=[(1.0, 2.0)])
    with abtem.config.set({"precision": "float64"}):
        bloch_waves, probe, _ = _cbed_silicon("cpu", semiangle_cutoff=3.0)
        reference = bloch_waves.calculate_cbed_patterns(probe, **kwargs)
        reference = reference.compute().array
    bloch_waves, probe, _ = _cbed_silicon(device, semiangle_cutoff=3.0)
    result = asnumpy(
        bloch_waves.calculate_cbed_patterns(probe, **kwargs).compute().array
    )
    np.testing.assert_allclose(result, reference, atol=1e-5 * reference.max())


def _direct_plane_wave_sum(amplitudes, g, x, y, z):
    # the sum over the full (thickness, beam, x, y) array of plane waves
    phase = (
        g[:, 0, None, None] * x[None, :, None]
        + g[:, 1, None, None] * y[None, None, :]
        + g[:, 2, None, None] * np.asarray(z)[..., None, None, None]
    )
    return (amplitudes[..., None, None] * np.exp(2j * np.pi * phase)).sum(-3)


@pytest.mark.parametrize("precision, tol", [("float64", 1e-12), ("float32", 1e-5)])
@pytest.mark.parametrize("shape", [(), (3,), (2, 3)], ids=["scalar", "z", "batch-z"])
@pytest.mark.parametrize("device", ["cpu", gpu])
def test_plane_wave_expansion_matches_direct_summation(precision, tol, shape, device):
    if device == "mps" and precision == "float64":
        pytest.skip("Metal has no double precision")
    xp = get_array_module(device)
    rng = np.random.default_rng(0)
    n_beams, gpts = 40, (24, 20)
    g = rng.uniform(-1, 1, (n_beams, 3))
    x = np.linspace(0, 5.4, gpts[0], endpoint=False)
    y = np.linspace(0, 3.1, gpts[1], endpoint=False)
    z = rng.uniform(0, 10, shape[-1:])  # a scalar z has no thickness axis
    amplitudes = rng.normal(size=shape + (n_beams,)) + 1j * rng.normal(
        size=shape + (n_beams,)
    )
    amplitudes /= np.sqrt(n_beams)

    dtype = np.dtype(precision)
    cdtype = np.result_type(dtype, np.complex64)
    amplitudes = amplitudes.astype(cdtype)
    with abtem.config.set({"precision": precision}):
        # the arrays are on the device, as they are in a calculation on it
        result = plane_wave_expansion(
            xp.asarray(amplitudes),
            xp.asarray(g.astype(dtype)),
            xp.asarray(x.astype(dtype)),
            xp.asarray(y.astype(dtype)),
            xp.asarray(z.astype(dtype)),
        )
    assert get_array_module(result) is xp
    assert result.dtype == cdtype
    result = asnumpy(result)

    # the reference sees the inputs rounded to the working precision
    cast = lambda a: a.astype(dtype).astype(np.float64)
    reference = _direct_plane_wave_sum(
        amplitudes.astype(complex), cast(g), cast(x), cast(y), cast(z)
    )
    assert result.shape == shape + gpts
    np.testing.assert_allclose(result, reference, atol=tol * np.abs(reference).max())


def test_plane_wave_expansion_does_not_form_the_plane_wave_basis():
    import tracemalloc

    rng = np.random.default_rng(1)
    n_beams, n_z, gpts = 200, 4, (128, 128)
    g = rng.uniform(-3, 3, (n_beams, 3))
    x = np.linspace(0, 5, gpts[0], endpoint=False)
    y = np.linspace(0, 5, gpts[1], endpoint=False)
    z = np.linspace(10, 40, n_z)
    amplitudes = rng.normal(size=(n_z, n_beams)) + 0j

    tracemalloc.start()
    plane_wave_expansion(amplitudes, g, x, y, z)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()

    basis_bytes = n_z * n_beams * gpts[0] * gpts[1] * 16
    assert peak < basis_bytes / 10


@pytest.mark.parametrize("lazy", [True, False], ids=["lazy", "eager"])
@pytest.mark.parametrize("thicknesses", [50.0, [20.0, 50.0, 80.0]])
@pytest.mark.parametrize("device", ["cpu", gpu])
def test_exit_waves_match_direct_summation(device, thicknesses, lazy):
    bloch_waves = _silicon_bloch_waves(device)
    gpts = (32, 28)
    with abtem.config.set({"precision": "float64" if device == "cpu" else "float32"}):
        waves = bloch_waves.calculate_exit_waves(thicknesses, gpts=gpts, lazy=lazy)
        result = asnumpy(waves.compute().array if lazy else waves.array)
        z = np.array(thicknesses)
        amplitudes = asnumpy(
            bloch_waves._calculate_array(z.astype(abtem.core.utils.get_dtype()), lazy=False)
        )

    extent = waves.extent
    x = np.linspace(0, extent[0], gpts[0], endpoint=False)
    y = np.linspace(0, extent[1], gpts[1], endpoint=False)
    reference = _direct_plane_wave_sum(
        amplitudes.astype(complex), np.asarray(bloch_waves.g_vec), x, y, z
    )

    assert result.shape == z.shape + gpts
    tol = 1e-12 if device == "cpu" else 1e-5
    np.testing.assert_allclose(result, reference, atol=tol * np.abs(reference).max())


def _baddeleyite():
    # monoclinic ZrO2 (P2_1/c): centrosymmetric, with a non-orthogonal cell
    return crystal(
        ["Zr", "O", "O"],
        basis=[
            (0.2754, 0.0395, 0.2083),
            (0.0700, 0.3317, 0.3447),
            (0.4496, 0.7569, 0.4792),
        ],
        spacegroup=14,
        cellpar=[5.1505, 5.2116, 5.3173, 90, 99.23, 90],
    )


def test_coupling_matrix_matches_lookup_of_miller_index_differences():
    structure_factor = StructureFactor(_baddeleyite(), g_max=3.0).build(lazy=False)
    hkl = BlochWaves(structure_factor, energy=200e3, sg_max=0.1).hkl
    values = dict(zip(map(tuple, structure_factor.hkl), structure_factor.array))
    expected = np.array([[values[tuple(gj - gi)] for gj in hkl] for gi in hkl])

    # a small block size gathers the matrix in several blocks
    A = structure_factor_coupling_matrix(
        structure_factor.array,
        structure_factor.hkl,
        hkl,
        structure_factor.gpts,
        max_block_size=10 * len(hkl),
    )

    assert len(hkl) > 50
    assert A.flags.f_contiguous
    np.testing.assert_array_equal(A, expected)


def test_couplings_beyond_the_structure_factor_g_max_are_zero():
    # With g_max above half the structure factor's, beams couple through reflection
    # differences beyond its g_max and off its grid; they used to raise a ValueError
    # in ravel_multi_index although the warning says they are left out.
    atoms = bulk("Si", cubic=True)
    small = StructureFactor(atoms, g_max=3.0, cutoff="hard").build(lazy=False)
    large = StructureFactor(atoms, g_max=6.0, cutoff="hard").build(lazy=False)
    with pytest.warns(UserWarning, match="not included"):
        bloch_waves = BlochWaves(small, energy=200e3, sg_max=0.2, g_max=2.5)
    hkl = bloch_waves.hkl

    A = structure_factor_coupling_matrix(small.array, small.hkl, hkl, small.gpts)
    full = structure_factor_coupling_matrix(large.array, large.hkl, hkl, large.gpts)

    differences = calculate_g_vec(hkl[None] - hkl[:, None], atoms.cell)
    beyond = np.linalg.norm(differences, axis=-1) > 3.0
    assert beyond.any()
    np.testing.assert_array_equal(A[beyond], 0.0)
    np.testing.assert_allclose(A[~beyond], full[~beyond], rtol=1e-5)
    bloch_waves.calculate_diffraction_patterns(50.0, lazy=False)


@pytest.mark.parametrize("shift", [(0.0, 0.0, 0.0), (0.37, 0.11, 0.52)])
def test_find_inversion_center(shift):
    atoms = _baddeleyite()
    atoms.set_scaled_positions(atoms.get_scaled_positions() + shift)

    center = find_inversion_center(atoms)

    positions = atoms.get_scaled_positions()
    assert center is not None
    assert wrapped_is_close(2 * center - positions, positions).all(-1).any(0).all()


def test_find_inversion_center_needs_matching_atoms():
    assert find_inversion_center(bulk("GaN", "wurtzite", a=3.19, c=5.19)) is None

    # diamond's centers are at bond midpoints, between two atoms of the same kind
    silicon = bulk("Si", cubic=True)
    assert np.allclose(find_inversion_center(silicon) % 0.5, 0.125)
    sigmas = np.full(len(silicon), 0.1)
    sigmas[0] = 0.2
    assert find_inversion_center(silicon, thermal_sigma=sigmas) is None
    occupancies = np.ones(len(silicon))
    occupancies[0] = 0.5
    assert find_inversion_center(silicon, occupancy=occupancies) is None
    # a second atom on one site doubles its occupancy, which its partner lacks
    assert find_inversion_center(silicon + silicon[:1]) is None


def test_structure_factor_carries_its_inversion_center():
    atoms = _baddeleyite()
    structure_factor = StructureFactor(atoms, g_max=2.0)
    built = structure_factor.build(lazy=False)

    np.testing.assert_allclose(
        structure_factor.inversion_center, find_inversion_center(atoms)
    )
    np.testing.assert_array_equal(
        built.inversion_center, structure_factor.inversion_center
    )
    assert built.centering == structure_factor.centering
    without = StructureFactor(atoms, g_max=2.0, inversion_center=None)
    assert without.inversion_center is None
    with pytest.raises(ValueError, match="inversion_center"):
        StructureFactor(atoms, g_max=2.0, inversion_center="yes")


def test_centrosymmetric_structure_matrix_is_real():
    atoms = _baddeleyite()
    atoms.set_scaled_positions(atoms.get_scaled_positions() + (0.37, 0.11, 0.52))
    structure_factor = StructureFactor(atoms, g_max=3.0).build(lazy=False)
    bloch_waves = BlochWaves(structure_factor, energy=200e3, sg_max=0.1)
    center = structure_factor.inversion_center
    kwargs = dict(
        structure_factor=structure_factor.array,
        hkl=structure_factor.hkl,
        hkl_selected=bloch_waves.hkl,
        cell=bloch_waves.cell,
        energy=bloch_waves.energy,
        gpts=structure_factor.gpts,
    )

    real = calculate_structure_matrix(**kwargs, inversion_center=center)
    A = calculate_structure_matrix(**kwargs)

    assert real.dtype == A.real.dtype
    d = np.exp(2j * np.pi * bloch_waves.hkl @ center)
    np.testing.assert_allclose(
        real, d[:, None] * A * d.conj()[None], atol=1e-5 * np.abs(A).max()
    )


@pytest.mark.parametrize("use_wave_eq", ["exact", True, False])
@pytest.mark.parametrize("device", ["cpu", gpu])
def test_centrosymmetric_solve_matches_complex_solve(device, use_wave_eq):
    atoms = _baddeleyite()
    atoms.set_scaled_positions(atoms.get_scaled_positions() + (0.37, 0.11, 0.52))
    thicknesses = [50.0, 300.0]

    # Metal is single precision only
    precision, tol = ("float32", 1e-4) if device == "mps" else ("float64", 1e-10)
    results = {}
    with abtem.config.set({"precision": precision}):
        for inversion_center in ("auto", None):
            structure_factor = StructureFactor(
                atoms, g_max=3.0, inversion_center=inversion_center, device=device
            )
            bloch_waves = BlochWaves(
                structure_factor,
                energy=200e3,
                sg_max=0.1,
                use_wave_eq=use_wave_eq,
                device=device,
            )
            patterns = bloch_waves.calculate_diffraction_patterns(
                thicknesses, return_complex=True, lazy=False
            )
            results[inversion_center] = asnumpy(patterns.array)

    assert structure_factor.inversion_center is None
    reference = results[None]
    np.testing.assert_allclose(
        results["auto"], reference, atol=tol * np.abs(reference).max()
    )


@pytest.mark.parametrize(
    "dtype", [np.float32, np.float64, np.complex64, np.complex128]
)
@pytest.mark.parametrize("device", ["cpu", gpu])
def test_eigh_factorizes_a_fortran_matrix_in_place(device, dtype):
    if device == "mps":
        pytest.skip("torch has no in-place eigh")
    xp = get_array_module(device)
    rng = np.random.default_rng(0)
    matrix = rng.normal(size=(40, 40))
    if np.issubdtype(dtype, np.complexfloating):
        matrix = matrix + 1j * rng.normal(size=(40, 40))
    matrix = (matrix + matrix.conj().T).astype(dtype)
    a = xp.asarray(np.asfortranarray(matrix))

    w, v = _eigh(a, overwrite_a=True)

    # on the CPU single precision is copied, to keep numpy's double-precision solve;
    # checked before asnumpy, which with CuPy installed copies a host array to C order
    single = dtype in (np.float32, np.complex64)
    in_place = device != "cpu" or not single
    # ZHEEVR, used for complex matrices where ZHEEVD's workspace query fails (see
    # _COMPLEX_EIGH_NEEDS_EVR), writes the eigenvectors to an array of their own
    if device == "cpu" and _COMPLEX_EIGH_NEEDS_EVR and np.iscomplexobj(matrix):
        in_place = False
    if device == "cpu":
        assert np.shares_memory(v, a) == in_place
    elif xp.cuda.runtime.is_hip:  # ROCm has no in-place syevd, see _eigh
        assert v.data.ptr != a.data.ptr
    else:
        assert v.data.ptr == a.data.ptr
    w, v = asnumpy(w), asnumpy(v)
    tol = 40 * (1e-4 if single else 1e-12)
    np.testing.assert_allclose(w, np.linalg.eigvalsh(matrix.astype(complex)), atol=tol)
    np.testing.assert_allclose(matrix @ v, v * w, atol=tol)


def test_rocm_eigh_warns_once_from_a_thousand_beams(monkeypatch):
    monkeypatch.setattr("abtem.bloch.dynamical._rocm_eigh_warned", False)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _warn_if_rocm_eigh_is_slow(999)
    with pytest.warns(UserWarning, match="1000 beams on a ROCm GPU is slower"):
        _warn_if_rocm_eigh_is_slow(1000)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _warn_if_rocm_eigh_is_slow(3000)


@pytest.mark.parametrize("blas", [True, False])
@pytest.mark.parametrize("complex_", [True, False])
@pytest.mark.parametrize("bandwidth", [None, 5, 24])
def test_band_solver_on_the_cpu_matches_the_eigendecomposition(
    bandwidth, complex_, blas, monkeypatch
):
    """The band solver of a double-precision matrix on the host: the Hermitian BLAS3
    reduction (reading the lower triangle only, through SciPy's BLAS) or the general
    products, and the compiled recurrence."""
    from abtem.bloch import band_chebyshev

    if not blas:
        monkeypatch.setattr(band_chebyshev, "_host_blas", lambda dtype_char: None)
    n, direct = 120, 5
    rng = np.random.default_rng(3)
    coupling = rng.normal(size=(n, n)) + (
        1j * rng.normal(size=(n, n)) if complex_ else 0.0
    )
    A = np.asfortranarray(
        0.1 * (coupling + coupling.conj().T) / np.sqrt(n)
        + np.diag(rng.uniform(-9.0, 9.0, size=n))
    )
    scales = np.array([0.5, 6.0, 30.0])
    w, v = np.linalg.eigh(A)
    reference = v @ (np.exp(1j * scales[None] * w[:, None]) * v[direct].conj()[:, None])

    original = A.copy()
    amplitudes = band_chebyshev.propagate_incident_beam(
        A, scales, direct=direct, bandwidth=bandwidth
    )

    np.testing.assert_array_equal(A, original)
    assert amplitudes.dtype == np.complex128
    np.testing.assert_allclose(amplitudes, reference, rtol=0, atol=1e-11)


def _hermitian(n, dtype, seed=0):
    rng = np.random.default_rng(seed)
    matrix = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    return (matrix + matrix.conj().T).astype(dtype)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("overwrite_a", [False, True])
def test_eigh_by_evr_agrees_with_the_default_solver(monkeypatch, dtype, overwrite_a):
    """The complex solver that stands in for ZHEEVD on macOS (see
    `_COMPLEX_EIGH_NEEDS_EVR`) gives the decomposition of NumPy's, in the precision
    of the matrix, and leaves the matrix alone unless it may be overwritten."""
    matrix = _hermitian(60, dtype)
    reference_w, _ = np.linalg.eigh(matrix)

    monkeypatch.setattr(dynamical, "_COMPLEX_EIGH_NEEDS_EVR", True)
    a = np.asfortranarray(matrix.copy())
    w, v = _eigh(a, overwrite_a=overwrite_a)

    assert w.dtype == matrix.real.dtype and v.dtype == dtype
    tol = 60 * (1e-4 if dtype == np.complex64 else 1e-12)
    np.testing.assert_allclose(w, reference_w, atol=tol)
    np.testing.assert_allclose(matrix @ v, v * w, atol=tol)
    np.testing.assert_allclose(v.conj().T @ v, np.eye(60), atol=tol)
    if not overwrite_a or dtype == np.complex64:
        np.testing.assert_array_equal(a, matrix)


def test_bloch_diffraction_patterns_do_not_depend_on_the_eigh_solver(monkeypatch):
    """Eigenvectors differ in phase and, for the degenerate eigenvalues of a zone
    axis, within their subspace between solvers; the patterns do not."""
    thicknesses = [50.0, 400.0, 1500.0]
    results = []
    for evr in (False, True):
        monkeypatch.setattr(dynamical, "_COMPLEX_EIGH_NEEDS_EVR", evr)
        with abtem.config.set({"precision": "float64"}):
            patterns = _silicon_bloch_waves("cpu").calculate_diffraction_patterns(
                thicknesses, lazy=False
            )
        results.append(asnumpy(patterns.array))
    np.testing.assert_allclose(
        results[1], results[0], atol=1e-10 * np.abs(results[0]).max()
    )


@pytest.mark.slow
def test_eigh_of_a_complex_matrix_of_an_even_size_above_3000():
    """Accelerate's ZHEEVD refused these (see `_COMPLEX_EIGH_NEEDS_EVR`): the
    workspace it asks for, 1 + 5n + 2n^2, is odd for an even n and rounded down in
    single precision above 2**24."""
    n = 3000
    matrix = np.asfortranarray(_hermitian(n, np.complex128))
    w, v = _eigh(matrix, overwrite_a=False)
    probe = np.random.default_rng(1).normal(size=n)
    np.testing.assert_allclose(
        matrix @ (v @ probe), v @ (w * probe), atol=1e-9 * np.abs(w).max()
    )


def test_dynamical_scattering_keeps_the_structure_matrix_by_default():
    with abtem.config.set({"precision": "float64"}):
        bloch_waves = _silicon_bloch_waves("cpu")
        A = bloch_waves.calculate_structure_matrix(lazy=False)
        copy = A.copy()
        kwargs = dict(
            hkl=bloch_waves.hkl,
            cell=bloch_waves.cell,
            energy=bloch_waves.energy,
            thicknesses=[50.0, 100.0],
        )

        kept = calculate_dynamical_scattering(A, **kwargs)
        np.testing.assert_array_equal(A, copy)
        overwritten = calculate_dynamical_scattering(
            A, **kwargs, overwrite_structure_matrix=True
        )

    np.testing.assert_allclose(overwritten, kept, atol=1e-12)


@pytest.mark.parametrize("lazy", [True, False])
@pytest.mark.parametrize(
    "method, kwargs",
    [
        ("calculate_diffraction_patterns", {}),
        ("calculate_exit_waves", {"gpts": (16, 16)}),
    ],
)
def test_rotation_series_builds_the_structure_factors_once(
    monkeypatch, method, kwargs, lazy
):
    builds = []
    build = StructureFactor.build

    def counting_build(self, lazy=True):
        builds.append(lazy)
        return build(self, lazy=lazy)

    monkeypatch.setattr(StructureFactor, "build", counting_build)
    ensemble = _silicon_bloch_waves("cpu").rotate(
        "x", abtem.distributions.uniform(0.0, 0.02, 3)
    )

    result = getattr(ensemble, method)([50.0], lazy=lazy, **kwargs)
    if lazy:
        result.compute(scheduler="synchronous")

    assert builds == [False]


def _hermitian(n, dtype, seed=0, spread=20.0):
    # a Bloch-like matrix: a spread diagonal and weaker couplings
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n, n))
    if np.issubdtype(dtype, np.complexfloating):
        a = a + 1j * rng.normal(size=(n, n))
    a = (a + a.conj().T) / 4 + np.diag(rng.uniform(-spread, spread, n))
    return a.astype(dtype)


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize(
    "n, bandwidth, direct",
    [(1, 8, 0), (5, 8, 3), (60, 8, 0), (60, 8, 17), (97, 16, 96)],
)
def test_band_propagation_matches_the_matrix_exponential(n, bandwidth, direct, dtype):
    A = _hermitian(n, dtype)
    scales = np.array([0.0, 0.1, 0.7])

    result = propagate_incident_beam(A, scales, direct=direct, bandwidth=bandwidth)

    expected = np.stack(
        [scipy.linalg.expm(1j * s * A.astype(complex))[:, direct] for s in scales], 1
    )
    np.testing.assert_allclose(result, expected, atol=1e-11)


def test_band_propagation_with_identity_reflectors():
    # decoupled blocks leave panels that are already zero below the band: the QR
    # gives tau = 0, reflectors that are the identity
    blocks = (_hermitian(20, np.float64), _hermitian(20, np.float64, seed=1))
    A = scipy.linalg.block_diag(*blocks)
    scales = np.array([0.3, 1.0])

    result = propagate_incident_beam(A, scales, direct=25, bandwidth=8)

    expected = np.stack([scipy.linalg.expm(1j * s * A)[:, 25] for s in scales], 1)
    np.testing.assert_allclose(result, expected, atol=1e-11)


def test_band_propagation_keeps_the_matrix_unless_overwritten():
    A = _hermitian(40, np.float64)
    copy = A.copy()
    kept = propagate_incident_beam(A, [0.5], bandwidth=8)
    np.testing.assert_array_equal(A, copy)
    overwritten = propagate_incident_beam(
        np.asfortranarray(A), [0.5], bandwidth=8, overwrite_a=True
    )
    np.testing.assert_allclose(overwritten, kept, atol=1e-13)


def test_gershgorin_bounds_contain_the_spectrum():
    A = _hermitian(70, np.complex128)
    low, high = gershgorin_bounds(A, block=16)
    eigenvalues = np.linalg.eigvalsh(A)
    assert low <= eigenvalues[0] and eigenvalues[-1] <= high


def test_band_solver_is_chosen_for_large_problems_on_a_gpu_only():
    # the eigendecomposition grows as N**3, the expansion as the thickness
    assert band_is_faster(20000, 8000)
    assert not band_is_faster(2000, 8000)
    assert not band_is_faster(14000, 10**6)


@pytest.mark.parametrize("use_wave_eq", ["exact", True, False])
@pytest.mark.parametrize("centrosymmetric", [True, False], ids=["real", "complex"])
@pytest.mark.parametrize("device", ["cpu", gpu])
def test_band_solver_matches_eigh(device, centrosymmetric, use_wave_eq):
    # Metal is single precision only, and has no eigh
    if device == "mps":
        pytest.skip("Metal has no eigh to compare with")
    atoms = _baddeleyite()
    atoms.set_scaled_positions(atoms.get_scaled_positions() + (0.37, 0.11, 0.52))
    thicknesses = [50.0, 500.0]

    results = {}
    with abtem.config.set({"precision": "float64"}):
        structure_factor = StructureFactor(
            atoms,
            g_max=3.0,
            inversion_center="auto" if centrosymmetric else None,
            device=device,
        )
        bloch_waves = BlochWaves(
            structure_factor,
            energy=200e3,
            sg_max=0.2,
            use_wave_eq=use_wave_eq,
            device=device,
        )
        for solver in ("eigh", "band"):
            with abtem.config.set({"bloch.solver": solver}):
                patterns = bloch_waves.calculate_diffraction_patterns(
                    thicknesses, return_complex=True, lazy=False
                )
            results[solver] = asnumpy(patterns.array)

    assert len(bloch_waves) > 128  # several panels
    reference = results["eigh"]
    np.testing.assert_allclose(
        results["band"], reference, atol=1e-10 * np.abs(reference).max()
    )


def test_band_solver_in_single_precision_is_as_accurate_as_eigh():
    atoms = _baddeleyite()
    kwargs = dict(energy=200e3, sg_max=0.5, use_wave_eq=True)
    thicknesses = [100.0, 1000.0]

    def amplitudes(precision, solver):
        with abtem.config.set({"precision": precision, "bloch.solver": solver}):
            bloch_waves = BlochWaves(StructureFactor(atoms, g_max=3.0), **kwargs)
            return bloch_waves.calculate_diffraction_patterns(
                thicknesses, return_complex=True, lazy=False
            ).array

    reference = amplitudes("float64", "eigh")
    single = amplitudes("float32", "band")
    # numpy solves a single-precision eigh in double precision, so the error of the
    # GPU's single-precision eigh (~3e-5 at these sizes) is the yardstick
    assert np.abs(single - reference).max() < 3e-5 * np.abs(reference).max()


@pytest.mark.parametrize("dtype", [np.float32, np.complex64])
@pytest.mark.parametrize("threads", [1, 4])
def test_band_solver_of_a_single_precision_host_matrix_is_solved_in_double(
    dtype, threads
):
    # reduced in single precision, the band form of a 960-beam matrix was off by
    # 1e-5 to 3e-5 of the largest amplitude, by an amount that depended on how the
    # BLAS split its products between threads; the rounding of the matrix itself
    # (the floor, taken out here by solving the rounded matrix exactly) is 1e-6
    from threadpoolctl import threadpool_limits

    rng = np.random.default_rng(3)
    n = 400
    couplings = rng.normal(size=(n, n)) * 0.002
    if dtype == np.complex64:
        couplings = couplings + 1j * rng.normal(size=(n, n)) * 0.002
    diagonal = np.diag(np.sort(rng.uniform(-2.0, 2.0, n)))
    A = (diagonal + (couplings + couplings.conj().T) / 2).astype(dtype)
    scales = np.array([8.0, 80.0])

    values, vectors = np.linalg.eigh(A.astype(np.complex128))
    phases = np.exp(1j * np.outer(values, scales))
    exact = vectors @ (phases * vectors[0].conj()[:, None])

    with threadpool_limits(threads):
        result = propagate_incident_beam(A, scales)

    assert result.dtype == np.complex64
    # beyond the rounding of the result to single precision: the solve was in double
    assert np.abs(result - exact).max() < 2e-7 * np.abs(exact).max()


def test_band_solver_through_lazy_rotation_series():
    ensemble = _silicon_bloch_waves("cpu", g_max=6.0, sg_max=0.3).rotate(
        "x", np.array([0.0, 0.02])
    )
    with abtem.config.set({"precision": "float64", "bloch.solver": "eigh"}):
        expected = ensemble.calculate_diffraction_patterns([50.0]).compute().array
    with abtem.config.set({"precision": "float64", "bloch.solver": "band"}):
        result = ensemble.calculate_diffraction_patterns([50.0]).compute().array
    np.testing.assert_allclose(result, expected, atol=1e-10 * expected.max())


def test_invalid_bloch_solver_is_rejected():
    bloch_waves = _silicon_bloch_waves("cpu")
    with abtem.config.set({"bloch.solver": "lanczos"}):
        with pytest.raises(ValueError, match="solver must be one of"):
            bloch_waves.calculate_diffraction_patterns(50.0, lazy=False)


@requires_gpu
def test_fused_band_propagation_matches_plain():
    import cupy as cp

    for dtype in (np.float32, np.complex64, np.float64, np.complex128):
        A = cp.asarray(_hermitian(300, dtype))
        scales = np.array([0.2, 0.9])
        fused = propagate_incident_beam(A, scales, direct=7, bandwidth=32, fused=True)
        plain = propagate_incident_beam(A, scales, direct=7, bandwidth=32, fused=False)
        tolerance = 1e-4 if dtype in (np.float32, np.complex64) else 1e-11
        np.testing.assert_allclose(asnumpy(fused), asnumpy(plain), atol=tolerance)


@requires_gpu
def test_auto_solver_chooses_eigh_for_small_problems_on_a_gpu():
    import cupy as cp

    from abtem.bloch.dynamical import _select_solver

    A = cp.asarray(_hermitian(100, np.float32))
    assert _select_solver("auto", A, np.array([50.0]))[0] == "eigh"
    assert _select_solver("auto", np.asarray(A.get()), np.array([50.0]))[0] == "eigh"


def test_structure_factor_scattering_factors_follow_the_occupancy():
    # calculate_scattering_factors left the occupancy out, whatever it was set to
    atoms = bulk("Si", cubic=True)

    def factors(occupancy):
        return StructureFactor(
            atoms,
            g_max=2.0,
            parametrization="lobato",
            thermal_sigma=0.0,
            occupancy=occupancy,
        ).calculate_scattering_factors()

    np.testing.assert_allclose(factors(0.5), 0.5 * factors(1.0))


def test_beam_selection_for_one_orientation_matches_the_plain_selection():
    # An orientation selects with the same `<= sg_max` as no orientation: with an
    # sg_max equal to a beam's excitation error the two disagreed, and the eager
    # ensemble then wrote more beams than the mask it had made.
    from ase.cell import Cell

    from abtem.bloch.utils import (
        excitation_errors,
        filter_reciprocal_space_vectors,
        reciprocal_cell,
    )

    cell = Cell(np.diag([5.43, 5.43, 5.43]))
    hkl = np.array(
        [[h, k, l] for h in range(-3, 4) for k in range(-3, 4) for l in range(-3, 4)]
    )
    errors = np.abs(
        excitation_errors(hkl @ reciprocal_cell(cell), 200e3, use_wave_eq=False)
    )
    sg_max = np.sort(errors)[40]  # the excitation error of a beam, exactly
    assert (errors == sg_max).any()

    plain = filter_reciprocal_space_vectors(hkl, cell, 200e3, sg_max, 100.0)
    oriented = filter_reciprocal_space_vectors(
        hkl, cell, 200e3, sg_max, 100.0, orientation_matrices=np.eye(3)
    )

    np.testing.assert_array_equal(oriented, plain)
    assert plain[errors == sg_max].all()


def test_rotating_a_rotation_continues_it():
    # rotate() rebuilt the Bloch waves from the structure factor, so the rotation
    # of an already rotated object replaced the first rotation
    bloch_waves = _silicon_bloch_waves("cpu")
    assert np.allclose(bloch_waves.orientation_matrix, np.eye(3))

    once = bloch_waves.rotate("x", 0.02, "y", 0.015)
    chained = bloch_waves.rotate("x", 0.02).rotate("y", 0.015)
    only_the_last = bloch_waves.rotate("y", 0.015)

    np.testing.assert_allclose(chained.orientation_matrix, once.orientation_matrix)
    assert not np.allclose(chained.orientation_matrix, only_the_last.orientation_matrix)
    np.testing.assert_allclose(
        chained.calculate_diffraction_patterns([50.0], lazy=False).array,
        once.calculate_diffraction_patterns([50.0], lazy=False).array,
    )


def test_rotations_are_about_fixed_axes_in_the_order_given():
    # the rotations of one call or of a chain compose as R_n ... R_1
    from scipy.spatial.transform import Rotation

    bloch_waves = _silicon_bloch_waves("cpu")
    first = Rotation.from_euler("x", 0.3).as_matrix()
    second = Rotation.from_euler("y", 0.2).as_matrix()

    rotated = bloch_waves.rotate("x", 0.3).rotate("y", 0.2)

    np.testing.assert_allclose(rotated.orientation_matrix, second @ first)


def test_rotating_a_rotation_with_a_distribution_continues_it():
    bloch_waves = _silicon_bloch_waves("cpu")
    y_angles = np.array([0.0, 0.3, 0.5])
    ensemble = bloch_waves.rotate("x", 0.4, degrees=True).rotate(
        "y", abtem.distributions.from_values(y_angles), degrees=True
    )

    patterns = ensemble.calculate_diffraction_patterns([50.0]).compute()

    for i, y in enumerate(y_angles):
        single = bloch_waves.rotate("x", 0.4, "y", y, degrees=True)
        _assert_matches_single_orientation(
            patterns[i], single.calculate_diffraction_patterns([50.0])
        )


def test_orientation_matrix_must_be_three_by_three():
    structure_factor = _silicon_bloch_waves("cpu").structure_factor
    with pytest.raises(ValueError, match="shape"):
        BlochWaves(
            structure_factor=structure_factor,
            energy=200e3,
            sg_max=0.1,
            orientation_matrix=np.eye(2),
        )


def _exit_wave_calculators(device="cpu"):
    bloch_waves = _silicon_bloch_waves(device)
    ensemble = bloch_waves.rotate(
        "x", abtem.distributions.from_values(np.array([0.0, 0.2])), degrees=True
    )
    return {"BlochWaves": bloch_waves, "BlochwaveEnsemble": ensemble}


@devices
@pytest.mark.parametrize("calculator", ["BlochWaves", "BlochwaveEnsemble"])
@pytest.mark.parametrize("lazy", [False, True], ids=["eager", "lazy"])
def test_exit_waves_are_normalized_as_the_builders_of_waves_are(
    calculator, lazy, device
):
    # the argument only wrote a label to the metadata, and the exit waves did not
    # change: normalize=False is the incident wave of PlaneWave() (one in every pixel),
    # normalize=True that of PlaneWave(normalize=True)
    source = _exit_wave_calculators(device)[calculator]
    gpts = (16, 20)

    def exit_waves(normalize, thickness=(50.0, 200.0)):
        waves = source.calculate_exit_waves(
            thickness, gpts=gpts, extent=(5.43, 5.43), normalize=normalize, lazy=lazy
        )
        return waves.compute() if lazy else waves

    plain, normalized = exit_waves(False), exit_waves(True)

    assert plain.metadata["normalization"] == "values"
    assert normalized.metadata["normalization"] == "reciprocal_space"
    np.testing.assert_allclose(
        asnumpy(normalized.array), asnumpy(plain.array) / np.prod(gpts)
    )
    # a thin crystal leaves the incident wave: one in every pixel, or one over N
    np.testing.assert_allclose(
        np.abs(asnumpy(exit_waves(False, thickness=0.001).array)), 1.0, atol=1e-3
    )
    np.testing.assert_allclose(
        np.abs(asnumpy(exit_waves(True, thickness=0.001).array)),
        1.0 / np.prod(gpts),
        atol=1e-3 / np.prod(gpts),
    )
    # either way the diffraction patterns are those of the same wave
    np.testing.assert_allclose(
        asnumpy(plain.diffraction_patterns(max_angle=None).array),
        asnumpy(normalized.diffraction_patterns(max_angle=None).array),
        atol=1e-6,
    )


@pytest.mark.parametrize("calculator", ["BlochWaves", "BlochwaveEnsemble"])
@pytest.mark.parametrize("label", ["values", "amplitude", "intensity"])
@pytest.mark.parametrize("positional", [False, True], ids=["keyword", "positional"])
def test_exit_waves_normalization_label_is_deprecated(calculator, label, positional):
    # the label only wrote metadata and left the exit waves as they are: it warns,
    # still works as a keyword and in the old fourth position, and changes nothing
    source = _exit_wave_calculators()[calculator]
    kwargs = dict(gpts=(16, 16), extent=(5.43, 5.43), lazy=False)
    reference = source.calculate_exit_waves([50.0], **kwargs)

    with pytest.warns(FutureWarning, match="normalization.*deprecated") as record:
        if positional:
            waves = source.calculate_exit_waves(
                [50.0], (16, 16), (5.43, 5.43), label, lazy=False
            )
        else:
            waves = source.calculate_exit_waves([50.0], normalization=label, **kwargs)

    # the warning points at the call above, not into abtem
    assert [w.filename for w in record] == [__file__]

    np.testing.assert_array_equal(np.asarray(waves.array), np.asarray(reference.array))
    assert waves.metadata["normalization"] == "values"


def test_exit_waves_unknown_normalization_label_raises():
    with pytest.warns(FutureWarning), pytest.raises(ValueError, match="not recognized"):
        _silicon_bloch_waves("cpu").calculate_exit_waves(
            [50.0], gpts=(16, 16), normalization="nonsense"
        )


def test_exit_waves_without_the_label_do_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        _silicon_bloch_waves("cpu").calculate_exit_waves(
            [50.0], gpts=(16, 16), normalize=True, lazy=False
        )


def test_ensemble_beams_contain_those_of_every_rotated_member_on_the_boundary():
    # The ensemble took the excitation errors from the unrotated cell and each member
    # from its rotated cell; they differ in the last bits, so with an sg_max equal to
    # an excitation error of a member that member had a beam the ensemble did not,
    # and writing the member's beams into the ensemble's raised a ValueError.
    from ase.cell import Cell

    from abtem.bloch.utils import excitation_errors, reciprocal_cell

    structure_factor = StructureFactor(
        bulk("Si", "diamond", a=5.43, cubic=True),
        g_max=4.0,
        parametrization="lobato",
        thermal_sigma=0.0,
    )
    rotations = abtem.distributions.from_values(np.array([0.37, 0.1]))
    cell = structure_factor.cell

    def ensemble(sg_max):
        return BlochWaves(
            structure_factor=structure_factor, energy=200e3, sg_max=sg_max
        ).rotate("x", rotations, degrees=True)

    reference = ensemble(0.1)
    errors = []
    for R in reference.get_orientation_matrices().reshape(-1, 3, 3):
        g = structure_factor.hkl @ reciprocal_cell(Cell(np.dot(cell, R.T)))
        errors.append(np.abs(excitation_errors(g, 200e3, use_wave_eq=False)))
    # excitation errors of beams of either member, in the range of the beams selected
    boundary = np.unique(np.concatenate(errors))
    boundary = boundary[(boundary > 0.02) & (boundary < 0.2)]
    boundary = boundary[:: max(1, len(boundary) // 60)]
    assert len(boundary) > 30

    for sg_max in boundary:
        ensemble_mask = ensemble(sg_max).get_ensemble_hkl_mask()
        for R in reference.get_orientation_matrices().reshape(-1, 3, 3):
            member = BlochWaves(
                structure_factor=structure_factor,
                energy=200e3,
                sg_max=sg_max,
                orientation_matrix=R,
            )
            assert not (member.hkl_mask & ~ensemble_mask).any(), sg_max

    # and the ensemble then writes the beams of every member
    for sg_max in boundary[:3]:
        patterns = ensemble(sg_max).calculate_diffraction_patterns([50.0], lazy=False)
        assert np.isfinite(patterns.array).all()


def test_structure_factor_array_takes_the_positional_arguments_of_the_last_release():
    # `inversion_center` was inserted before `ensemble_axes_metadata` and
    # `metadata`, so a positional call of 1.0.12 passed the metadata into it.
    from abtem.bloch.dynamical import StructureFactorArray

    hkl = np.array([[0, 0, 0], [1, 0, 0]])
    array = np.ones((2, 2), dtype=np.complex64)
    axes = [abtem.core.axes.OrdinalAxis(label="x", values=(0, 1))]
    metadata = {"energy": 100e3}

    s = StructureFactorArray(array, hkl, np.eye(3) * 4.0, 1.0, "P", axes, metadata)

    assert s.ensemble_axes_metadata == axes
    assert s.metadata["energy"] == 100e3
    assert s.inversion_center is None
