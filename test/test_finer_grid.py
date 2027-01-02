"""The transmission functions that a potential evaluates on a finer grid than its own
(`abtem.potentials.finer_grid`)."""

import ase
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

    transmissions = crystal.generate_transmission_functions(ENERGY)
    for i, transmission in enumerate(transmissions):
        tiles = np.split(to_host_array(transmission.array[0]), 3)
        for tile, expected in zip(tiles, drawn[i // len(unit)][:, 0]):
            # away from the seams between the tiles
            errors = [
                np.abs(tile - c[i % len(unit)])[10:-10].max() for c in configurations
            ]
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
        detectors=abtem.AnnularDetector(40, 90),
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
    # it has its own grid only
    assert not potential.build(lazy=False)._evaluates_finer_grid()
    with abtem.config.set({"potential.transmission-oversampling": 1}):
        assert not potential._evaluates_finer_grid()
    # without an aperture there is nothing to keep a transmission function inside of
    with abtem.config.set({"antialias.cutoff": 2.0}):
        assert not potential._evaluates_finer_grid()


@pytest.mark.parametrize("value", [0.5, float("nan"), float("inf"), None, "fine"])
def test_an_invalid_oversampling_raises(value):
    with abtem.config.set({"potential.transmission-oversampling": value}):
        with pytest.raises(ValueError, match="potential.transmission-oversampling"):
            _potential()._evaluates_finer_grid()
