"""The transmission functions that a potential evaluates on a finer grid than its own
(`abtem.potentials.finer_grid`)."""

import ase
import ase.build
import numpy as np
import pytest
from utils import devices, to_host_array

import abtem
from abtem.antialias import antialias_aperture
from abtem.core.backend import get_array_module
from abtem.core.energy import energy2sigma
from abtem.integrals import (
    FinerGridIntegrator,
    QuadratureProjectionIntegrals,
    ScatteringFactorProjectionIntegrals,
)
from abtem.potentials import finer_grid

ENERGY = 200e3


def _atoms():
    # a heavy atom inside a slice, one on a slice boundary, and a light one
    return ase.Atoms(
        "AuSrO",
        positions=[(0.53, 1.21, 0.7), (2.17, 3.02, 1.5), (3.4, 0.4, 2.6)],
        cell=(4.0, 4.8, 3.0),
        pbc=True,
    )


def _potential(atoms=None, device="cpu", gpts=(40, 45), **kwargs):
    atoms = _atoms() if atoms is None else atoms
    return abtem.Potential(
        atoms, gpts=gpts, slice_thickness=1.5, device=device, **kwargs
    )


def _transmissions(potential):
    return np.concatenate(
        [
            to_host_array(t.array)
            for t in potential.generate_transmission_functions(ENERGY)
        ]
    )


def _band_limited(field, gpts, sampling):
    """exp(i sigma V) of a field on a finer grid, its frequencies inside the aperture
    of the grid `gpts`: written out with whole complex transforms."""
    transform = np.fft.fft2(np.exp(1j * energy2sigma(ENERGY) * field))
    index = [np.rint(np.fft.fftfreq(n, 1 / n)).astype(int) for n in gpts]
    kept = transform[np.ix_(index[0], index[1])]
    return np.fft.ifft2(
        kept * antialias_aperture(gpts, sampling, np) * np.prod(gpts) / field.size
    )


@devices
@pytest.mark.float64
@pytest.mark.parametrize("parts", ["spectrum", "field", "both"])
@pytest.mark.parametrize(
    "precision, tolerance", [("float32", 2e-6), ("float64", 1e-12)]
)
def test_the_transmission_function_is_band_limited_on_the_finer_grid(
    precision, tolerance, parts, device
):
    # odd and even axes with different sampling; the phase reaches about 20 rad
    gpts, finer, sampling = (30, 35), (54, 64), (0.1, 0.13)
    rng = np.random.default_rng(0)
    fields = rng.normal(size=(2,) + finer) * 5 / energy2sigma(ENERGY)
    spectrum = None if parts == "field" else np.fft.rfft2(fields[0])
    field = None if parts == "spectrum" else fields[1]
    total = sum(f for f, used in zip(fields, (spectrum, field)) if used is not None)

    with abtem.config.set({"precision": precision}):
        xp = get_array_module(device)
        complex_dtype = np.result_type(precision, np.complex64)
        result = finer_grid.finer_grid_transmission(gpts, sampling, finer, device)(
            None if spectrum is None else xp.asarray(spectrum.astype(complex_dtype)),
            None if field is None else xp.asarray(field.astype(precision)),
            energy2sigma(ENERGY),
        )
        expected = _band_limited(total, gpts, sampling)

    assert result.dtype == complex_dtype
    np.testing.assert_allclose(to_host_array(result), expected, atol=tolerance, rtol=0)


@devices
@pytest.mark.parametrize("projection", ["infinite", "finite"])
def test_the_finer_grid_adds_to_the_frequencies_of_the_normal_one(projection, device):
    """Up to the aperture the finer slices have the frequencies of the normal ones."""
    potential = _potential(device=device, projection=projection)
    gpts = potential.gpts
    finer = potential._on_finer_grid()
    assert finer.gpts == potential._finer_gpts() == (70, 80)
    assert isinstance(finer.integrator, FinerGridIntegrator)

    index = [np.rint(np.fft.fftfreq(n, 1 / n)).astype(int) for n in gpts]
    inside = antialias_aperture(gpts, potential.sampling, np) == 1.0
    for normal, fine in zip(potential.generate_slices(), finer.generate_slices()):
        normal = np.fft.fft2(to_host_array(normal.array[0])) / np.prod(gpts)
        fine = np.fft.fft2(to_host_array(fine.array[0])) / np.prod(finer.gpts)
        difference = (fine[np.ix_(*index)] - normal)[inside]
        assert np.abs(difference).max() < 5e-4 * np.abs(normal).max()
        # and it holds more than they do
        assert np.abs(fine).sum() > 1.2 * np.abs(normal).sum()


@devices
def test_the_finite_projection_corrects_every_atom_near_a_slice(device):
    """The integrals interpolated from the normal grid with a small disk for each atom
    give the transmission functions of those calculated on the whole finer grid."""
    potential = _potential(device=device, projection="finite", gpts=(80, 96))
    finer, sampling = potential._finer_gpts(), potential.sampling
    fine_sampling = tuple(e / n for e, n in zip(potential.extent, finer))

    integrator = QuadratureProjectionIntegrals()
    direct = finer_grid.TAPER_START
    with abtem.config.set({"antialias.cutoff": direct}):
        # the taper of the finer grid starts where that of the finer slices does
        slices = [
            to_host_array(
                integrator.integrate_on_grid(
                    potential.get_sliced_atoms().get_atoms_in_slices(i),
                    *potential.slice_limits[i],
                    gpts=finer,
                    sampling=fine_sampling,
                    device=device,
                )
            )
            for i in range(len(potential))
        ]
    expected = [_band_limited(s, potential.gpts, sampling) for s in slices]

    error = np.abs(_transmissions(potential) - expected).max()
    assert error < 1e-3
    with abtem.config.set({"potential.transmission-oversampling": 1.0}):
        assert np.abs(_transmissions(potential) - expected).max() > 0.05


@devices
@pytest.mark.parametrize("configurations", [1, 3])
def test_a_crystal_has_the_transmission_functions_of_its_atoms(configurations, device):
    """Also as a mosaic, here of equal configurations."""
    atoms, repetitions = _atoms(), (2, 1, 2)
    unit = _potential(
        abtem.FrozenPhonons(atoms, configurations, sigmas=0.0, seed=1), device
    )
    crystal = abtem.CrystalPotential(unit, repetitions)
    slab = _potential(atoms * repetitions, device, gpts=crystal.gpts)
    assert slab._finer_gpts() == crystal._finer_gpts()

    transmissions = list(crystal.generate_transmission_functions(ENERGY))
    np.testing.assert_allclose(
        np.concatenate([to_host_array(t.array) for t in transmissions]),
        _transmissions(slab),
        atol=5e-6,
        rtol=0,
    )
    if configurations == 1:
        # the same object, so a multislice that keeps them keeps each only once
        assert transmissions[0] is transmissions[len(unit)]


@devices
def test_a_crystal_places_its_configurations_as_on_its_own_grid(device):
    phonons = abtem.FrozenPhonons(_atoms(), 3, sigmas=0.1, seed=1)
    unit = _potential(phonons, device)
    crystal = abtem.CrystalPotential(unit, (3, 1, 2))
    configurations = [
        _transmissions(_potential(atoms, device))
        for atoms in phonons.to_atoms_ensemble().trajectory
    ]
    drawn = crystal._draw_mosaic(3)
    assert len(np.unique(drawn)) > 1
    joins = crystal._joins_of_pool(crystal._built_pool().array)
    assert joins[0] > 0

    transmissions = crystal.generate_transmission_functions(ENERGY)
    for i, transmission in enumerate(transmissions):
        # a tile reaches from its join to that of the next
        whole = np.roll(to_host_array(transmission.array[0]), -joins[0], axis=0)
        drawn_of_slice = crystal._tiles_of_slice(drawn, i, joins)[:, 0]
        for tile, expected in zip(np.split(whole, 3), drawn_of_slice):
            # away from the seams between the tiles
            slices = [
                np.roll(c[i % len(unit)], -joins[0], axis=0) for c in configurations
            ]
            errors = [np.abs(tile - c)[10:-10].max() for c in slices]
            assert np.argmin(errors) == expected


@devices
@pytest.mark.parametrize("energies", [(80e3, 200e3), (60e3, 80e3, 100e3, 200e3, 300e3)])
def test_the_blocks_of_a_lazy_scan_share_the_transmission_functions(
    energies, device, monkeypatch
):
    evaluated = []
    integrate = ScatteringFactorProjectionIntegrals._integrate_on_finer_grid

    def counted(self, *args, **kwargs):
        evaluated.append(args)
        return integrate(self, *args, **kwargs)

    monkeypatch.setattr(
        ScatteringFactorProjectionIntegrals, "_integrate_on_finer_grid", counted
    )
    phonons = abtem.FrozenPhonons(_atoms(), 2, sigmas=0.1, seed=1, ensemble_mean=False)
    potential = _potential(phonons, device)
    probe = abtem.Probe(energy=list(energies), semiangle_cutoff=20, device=device)
    kwargs = dict(
        scan=abtem.GridScan((0, 0), (2, 2), gpts=(2, 3)),
        detectors=abtem.AnnularDetector(40, 60),
    )
    lazy = probe.scan(potential, lazy=True, max_batch=2, **kwargs)
    assert not evaluated
    lazy = lazy.compute()
    # each slice of the two configurations once, whatever the blocks and energies
    assert len(evaluated) == 2 * len(potential)

    eager = probe.scan(potential, lazy=False, **kwargs)
    np.testing.assert_allclose(
        to_host_array(lazy.array), to_host_array(eager.array), rtol=1e-5
    )


def test_which_potentials_use_the_finer_grid():
    potential = _potential()
    assert potential._evaluates_finer_grid()
    assert abtem.CrystalPotential(potential, (1, 1, 2))._evaluates_finer_grid()
    built = potential.build(lazy=False)
    assert built._evaluates_finer_grid()
    assert abtem.CrystalPotential(built, (1, 1, 2))._evaluates_finer_grid()
    # an array given by the user has its own grid only
    given = abtem.PotentialArray(
        built.array, slice_thickness=built.slice_thickness, extent=built.extent
    )
    assert not given._evaluates_finer_grid()
    with abtem.config.set({"potential.transmission-oversampling": 1}):
        assert not potential._evaluates_finer_grid()
        assert not built._evaluates_finer_grid()
        assert potential.build(lazy=False)._finer_array is None
    # without an aperture there is nothing to keep a transmission function inside of
    with abtem.config.set({"antialias.cutoff": 2.0}):
        assert not potential._evaluates_finer_grid()


@pytest.mark.parametrize("value", [0.5, float("nan"), float("inf"), None, "fine"])
def test_an_invalid_oversampling_raises(value):
    with abtem.config.set({"potential.transmission-oversampling": value}):
        with pytest.raises(ValueError, match="potential.transmission-oversampling"):
            _potential()._evaluates_finer_grid()


# A potential that is already built scatters as the one it was built from.


def _phonons():
    return abtem.FrozenPhonons(_atoms(), 2, sigmas=0.1, seed=1, ensemble_mean=False)


def _assert_scatters_as(potential, expected, rtol=1e-5):
    """The transmission functions of every configuration of the potentials agree."""
    members = [
        [block.item() for _, _, block in p.generate_blocks(1)]
        if p.ensemble_shape
        else [p]
        for p in (potential, expected)
    ]
    assert len(members[0]) == len(members[1])
    for member, reference in zip(*members):
        np.testing.assert_allclose(
            _transmissions(member), _transmissions(reference), atol=rtol
        )


def _coarse_error(potential):
    """What a potential that lost its slices on the finer grid would be off by."""
    with abtem.config.set({"potential.transmission-oversampling": 1}):
        coarse = _transmissions(potential)
    return np.abs(coarse - _transmissions(potential)).max()


@devices
@pytest.mark.parametrize("lazy", [True, False])
@pytest.mark.parametrize("projection", ["infinite", "finite"])
def test_a_built_potential_scatters_as_the_unbuilt_one(projection, lazy, device):
    potential = _potential(device=device, projection=projection)
    assert _coarse_error(potential) > 1e-2
    _assert_scatters_as(potential.build(lazy=lazy), potential)
    _assert_scatters_as(potential.build(lazy=lazy).compute(), potential)


@devices
@pytest.mark.parametrize("lazy", [True, False])
@pytest.mark.parametrize("algorithm", ["multislice", "prism"])
def test_scans_of_built_and_unbuilt_potentials_agree(algorithm, lazy, device):
    potential = _potential(_phonons(), device)
    kwargs = dict(energy=ENERGY, semiangle_cutoff=20, device=device)
    scan = abtem.GridScan((0, 0), (2, 2), gpts=(2, 3))
    detector = abtem.AnnularDetector(40, 75)

    def signal(potential):
        if algorithm == "prism":
            waves = abtem.SMatrix(potential=potential, **kwargs)
            result = waves.scan(scan=scan, detectors=detector, lazy=lazy)
        else:
            result = abtem.Probe(**kwargs).scan(
                potential, scan=scan, detectors=detector, lazy=lazy
            )
        return to_host_array(result.compute().array)

    expected = signal(potential)
    for built in (potential.build(lazy=True), potential.build(lazy=False)):
        np.testing.assert_allclose(signal(built), expected, rtol=1e-4)
    coarse = signal(_potential(_phonons(), device, coarse_grid=True))
    assert np.abs(coarse / expected - 1).max() > 1e-2


@devices
@pytest.mark.parametrize("lazy", [True, False])
@pytest.mark.parametrize("frozen", [True, False], ids=["pool", "single"])
def test_crystals_built_and_of_built_units_scatter_as_the_unbuilt_one(
    frozen, lazy, device
):
    unit = _potential(_phonons() if frozen else None, device)
    crystal = abtem.CrystalPotential(unit, (2, 1, 2), correct_surfaces=False)
    _assert_scatters_as(crystal.build(lazy=lazy), crystal)
    if not frozen:
        of_built = abtem.CrystalPotential(unit.build(lazy=lazy), (2, 1, 2))
        _assert_scatters_as(of_built, crystal)
        _assert_scatters_as(unit.build(lazy=lazy).tile((2, 1, 2)), crystal)


def test_a_built_crystal_with_corrected_surfaces_scatters_as_the_unbuilt_one():
    crystal = abtem.CrystalPotential(_potential(projection="finite"), (1, 1, 4))
    assert crystal.correct_surfaces
    _assert_scatters_as(crystal.build(lazy=False), crystal)


def _face_crystal(lazy=None, device="cpu", **kwargs):
    # fcc gold with atoms on every face of the cell, which are cut into pieces of
    # different configurations unless these are joined between the atoms
    atoms = ase.build.bulk("Au", cubic=True)
    phonons = abtem.FrozenPhonons(atoms, 12, sigmas=0.1, seed=2, ensemble_mean=False)
    unit = _potential(phonons, device, gpts=(40, 45), **kwargs)
    if lazy is not None:
        unit = unit.build(lazy=lazy)
    return abtem.CrystalPotential(unit, (2, 2, 2), correct_surfaces=False)


@devices
def test_a_crystal_joins_its_configurations_between_the_atoms_on_the_finer_grid(
    device, monkeypatch
):
    crystal = _face_crystal(device=device)
    atoms = crystal.get_sliced_atoms().atoms
    whole = abtem.Potential(
        atoms,
        gpts=crystal.gpts,
        slice_thickness=crystal.slice_thickness,
        z_shift=0.0,
        device=device,
    )
    expected = _transmissions(whole)

    def error():
        return np.abs(_transmissions(crystal) - expected).max()

    joined = error()
    monkeypatch.setattr(abtem.CrystalPotential, "_joins", lambda _: ([0] * 3, [0] * 3))
    assert joined < 0.1 * error()


@devices
@pytest.mark.parametrize("unit_built", [None, True, False])
def test_the_joins_are_the_same_for_built_and_unbuilt_crystals(unit_built, device):
    crystal = _face_crystal(unit_built, device)
    _assert_scatters_as(crystal.build(lazy=False), crystal)
    _assert_scatters_as(crystal.build(lazy=True), crystal)


@pytest.mark.parametrize("max_batch", [1, 2, "auto"])
def test_a_lazy_build_in_chunks_of_slices_has_them_on_both_grids(max_batch):
    potential = _potential(_phonons())
    built = potential.build(lazy=True, max_batch=max_batch)
    assert built.array.chunks[:-2] == built._finer_array.chunks[:-2]
    _assert_scatters_as(built, potential)
    _assert_scatters_as(built.rechunk((1, -1, -1, -1)), potential)


def _round_trip(built, tmp_path):
    url = str(tmp_path / "potential.zarr")
    built.to_zarr(url)
    return abtem.from_zarr(url)


OPERATIONS = {
    "copy": lambda p, _: p.copy(),
    "lazy": lambda p, _: p.ensure_lazy(),
    "computed": lambda p, _: p.ensure_computed(),
    "rechunk": lambda p, _: p.ensure_lazy().rechunk((1,) + (-1,) * 3),
    "expand_dims": lambda p, _: p.expand_dims((0,)).squeeze((0,)),
    "zarr": _round_trip,
    "device": lambda p, _: p.copy_to_device("cpu").copy_to_device(p.device),
    "multiple": lambda p, _: 2 * p / 2,
    "sum": lambda p, _: p + p - p,
    "stack": lambda p, _: abtem.stack([p, p])[1],
    "slices": lambda p, _: p[:, 0:],
}


@devices
@pytest.mark.parametrize("lazy", [True, False])
@pytest.mark.parametrize("operation", OPERATIONS)
def test_operations_on_a_built_potential_keep_the_finer_grid(
    operation, lazy, device, tmp_path
):
    potential = _potential(_phonons(), device)
    built = potential.build(lazy=lazy)
    result = OPERATIONS[operation](built, tmp_path)
    assert result._evaluates_finer_grid()
    assert result.shape == built.shape
    _assert_scatters_as(result, potential)
    _assert_scatters_as(built, potential)


@pytest.mark.parametrize("lazy", [True, False])
def test_indexing_a_built_potential_selects_the_slices_on_both_grids(lazy):
    potential = _potential(_phonons())
    built = potential.build(lazy=lazy)
    members = [block.item() for _, _, block in potential.generate_blocks(1)]
    expected = _transmissions(members[1])
    np.testing.assert_allclose(_transmissions(built[1]), expected, atol=1e-5)
    np.testing.assert_allclose(_transmissions(built[1, 1:]), expected[1:], atol=1e-5)
    np.testing.assert_allclose(_transmissions(built[1][0]), expected[:1], atol=1e-5)
    part = members[1].build(1, 2, lazy=lazy)
    np.testing.assert_allclose(_transmissions(part), expected[1:2], atol=1e-5)


def test_the_mean_of_a_built_potential_is_taken_on_both_grids():
    built = _potential(_phonons()).build(lazy=False)
    mean = built.mean(0)
    np.testing.assert_allclose(mean._finer_array, built._finer_array.mean(0), rtol=1e-6)
    assert built.max(0)._finer_array is None


@devices
def test_an_array_changed_after_the_build_is_used_as_it_is(device):
    built = _potential(device=device).build(lazy=False)
    original = built.copy()
    built.array[0, 3, 4] += 5.0
    expected = abtem.PotentialArray(
        built.array, slice_thickness=built.slice_thickness, extent=built.extent
    )
    with pytest.warns(UserWarning, match="changed after it was built"):
        result = _transmissions(built)
    np.testing.assert_array_equal(result, _transmissions(expected))
    assert original._valid_finer_array() is not None

    replaced = original.copy()
    replaced.array = expected.array
    assert replaced._finer_array is None
    # nor does the result of an operation that depends on the grid
    assert (original + original.array)._finer_array is None
    assert (original**2)._finer_array is None


def test_the_checksum_sees_every_change():
    rng = np.random.default_rng(0)
    for dtype in (np.float32, np.float64):
        array = rng.normal(size=(2, 5, 6)).astype(dtype)
        checksums = {finer_grid.array_checksum(array)}
        for _ in range(50):
            index = tuple(rng.integers(n) for n in array.shape)
            array[index] = np.nextafter(array[index], dtype(10))
            checksums.add(finer_grid.array_checksum(array))
        checksums.add(finer_grid.array_checksum(array[::-1]))
        checksums.add(finer_grid.array_checksum(array[:, ::-1]))
        assert len(checksums) == 53


@devices
@pytest.mark.parametrize("lazy", [True, False])
def test_a_coarse_grid_is_used_by_both_pathways(lazy, device):
    coarse = _potential(_phonons(), device, coarse_grid=True)
    assert coarse.coarse_grid and not _potential().coarse_grid
    assert not coarse._evaluates_finer_grid()
    assert coarse.copy().coarse_grid
    built = coarse.build(lazy=lazy)
    assert built._finer_array is None
    with abtem.config.set({"potential.transmission-oversampling": 1}):
        expected = _potential(_phonons(), device)
        _assert_scatters_as(coarse, expected, 0)
    _assert_scatters_as(built, coarse, 1e-6)
    crystal = abtem.CrystalPotential(coarse, (1, 1, 2))
    assert not crystal._evaluates_finer_grid()
    assert crystal.build(lazy=False)._finer_array is None


def test_the_array_of_a_built_potential_does_not_depend_on_the_finer_grid():
    potential = _potential(_phonons())
    coarse = _potential(_phonons(), coarse_grid=True)
    built = potential.build(lazy=False)
    np.testing.assert_array_equal(built.array, coarse.build(lazy=False).array)
    assert built == potential.build(lazy=True).compute()
    assert built != coarse.build(lazy=False)
    assert coarse.build(lazy=False) != built
    np.testing.assert_array_equal(
        potential.project().compute().array, coarse.project().compute().array
    )


def test_dask_counts_both_grids_of_a_built_potential():
    from dask.sizeof import sizeof

    built = _potential().build(lazy=False)
    assert sizeof(built) >= built.array.nbytes + built._finer_array.nbytes
