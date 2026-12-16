"""The phase-scramble mixing of a `CrystalPotential` (``mixing="phase_scramble"``)."""

import warnings

import numpy as np
import pytest
from ase.build import bulk
from utils import devices, requires_mps

from abtem import (
    AnnularDetector,
    AtomsEnsemble,
    CrystalPotential,
    FrozenPhonons,
    GridScan,
    PixelatedDetector,
    PlaneWave,
    Potential,
    Probe,
    SMatrix,
    TransmissionFunction,
)
from abtem.core import config
from abtem.core.backend import asnumpy
from abtem.core.utils import get_dtype
from abtem.multislice import (
    MultisliceTransform,
    RealSpaceMultislice,
    _rescale_total_intensity,
    transition_potential_multislice_and_detect,
)

ENERGY = 200e3

# The atoms of the cubic cell lie on its entrance plane, which a crystal that
# corrects its surfaces warns about.
pytestmark = pytest.mark.filterwarnings(
    "ignore:.*atom.* of the potential unit are within:UserWarning"
)


def _on_metal(function):
    """Run `function` only on the real Metal device, as emulated float64 needs."""
    marks = (
        *requires_mps,
        pytest.mark.skipif(
            str(config.get("torch.device")).lower() != "mps",
            reason="Metal shaders need the real MPS device",
        ),
    )
    for mark in marks:
        function = mark(function)
    return function


def _unit(device="cpu", sigmas=0.078, directions="xy", num_configs=4):
    si = bulk("Si", crystalstructure="diamond", a=5.43, cubic=True)
    frozen_phonons = FrozenPhonons(
        si, num_configs=num_configs, sigmas=sigmas, directions=directions, seed=1
    )
    return Potential(
        frozen_phonons, gpts=(48, 48), slice_thickness=5.43 / 4, device=device
    )


def _crystal(unit, repetitions, mixing="phase_scramble", **kwargs):
    kwargs = {"num_frozen_phonons": 1, "seeds": (0,), **kwargs}
    return CrystalPotential(unit, repetitions=repetitions, mixing=mixing, **kwargs)


def _pattern(crystal, device="cpu", lazy=False):
    wave = PlaneWave(energy=ENERGY, device=device)
    pattern = wave.multislice(crystal, PixelatedDetector(max_angle="valid"), lazy=lazy)
    pattern = asnumpy(pattern.compute().array if lazy else pattern.array)
    return pattern / pattern.sum()


@devices
def test_mixed_slices_are_transmission_functions_of_the_units_pool(device):
    unit = _unit(device, num_configs=2).build(lazy=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        crystal = _crystal(unit, (1, 1, 4))
        slices = list(crystal.generate_slices(energy=ENERGY))

    assert crystal._built_pool().shape[0] == 2
    # the crystal repeats the unit four times along z
    assert len(slices) == 4 * unit.num_slices
    for slic in slices:
        assert isinstance(slic, TransmissionFunction)
        assert slic.extent == crystal.extent
        array = asnumpy(slic.array)
        assert np.all(np.isfinite(array))
        assert array.dtype == get_dtype(complex=True)


@pytest.mark.parametrize("repetitions", [(2, 1, 2), (1, 2, 2), (2, 2, 2)])
def test_lateral_tiles_of_a_mixed_unit_are_refused(repetitions):
    """One set of phases mixes the whole slice, so lateral tiles of a mixed unit
    would be identical; a unit without frozen phonons is not mixed and tiles.
    Only the construction is checked, which does not depend on the device."""
    with pytest.raises(ValueError, match=r"repetitions\[:2\] == \(1, 1\), got"):
        _crystal(_unit(), repetitions)
    static = _unit(num_configs=1, sigmas=0.0)
    _crystal(static, repetitions, num_frozen_phonons=None, seeds=None)


@devices
@pytest.mark.parametrize("correct_surfaces", [False, True])
def test_mixing_identical_configurations_is_elastic(device, correct_surfaces):
    """Mixing identical configurations multiplies every slice by a random
    constant, which the rescaling removes: the pattern is the elastic one."""
    unit = _unit(device, sigmas=0.0)
    kwargs = {"correct_surfaces": correct_surfaces}
    mixed = _pattern(_crystal(unit, (1, 1, 10), **kwargs), device)
    static = _pattern(_crystal(unit, (1, 1, 10), mixing="random", **kwargs), device)
    assert np.allclose(mixed, static, atol=1e-5 * static.max())


@devices
def test_mixing_keeps_the_incident_intensity(device):
    crystal = _crystal(_unit(device).build(lazy=False), (1, 1, 60))
    wave = PlaneWave(energy=ENERGY, extent=crystal.extent, gpts=crystal.gpts)
    incident = asnumpy(wave.build(lazy=False).array)
    exit_wave = asnumpy(wave.multislice(crystal, lazy=False).array)
    assert np.all(np.isfinite(exit_wave))
    assert np.isclose(
        np.sum(np.abs(exit_wave) ** 2), np.sum(np.abs(incident) ** 2), rtol=1e-4
    )


@devices
def test_the_rescale_after_a_mixed_slice_keeps_the_wave_array(device):
    """The waves are rescaled in place: a new array is not laid out for the FFTW
    plans, and the next propagation would copy the whole batch, at every slice."""
    waves = PlaneWave(energy=ENERGY, gpts=(48, 64), extent=(5.0, 6.0), device=device)
    waves = waves.build(lazy=False)
    array = waves._array
    _rescale_total_intensity(waves, 4.0)
    assert waves._array is array
    assert np.isclose(np.sum(np.abs(asnumpy(waves.array)) ** 2), 4.0, rtol=1e-5)


@_on_metal
def test_mixing_keeps_the_incident_intensity_in_emulated_float64():
    """The emulated double precision of Metal steps the waves on the GPU, where
    the rescaling cannot reach them, so a mixed crystal runs on the host."""
    with config.set({"precision": "float64", "torch.emulate-float64": True}):
        crystal = _crystal(_unit().build(lazy=False), (1, 1, 60))
        wave = PlaneWave(energy=ENERGY, extent=crystal.extent, gpts=crystal.gpts)
        incident = np.sum(np.abs(np.asarray(wave.build(lazy=False).array)) ** 2)
        exit_wave = np.asarray(wave.multislice(crystal, lazy=False).array)
    assert exit_wave.dtype == np.complex128
    assert np.isclose(np.sum(np.abs(exit_wave) ** 2), incident, rtol=1e-12)


def test_mixing_of_a_lazy_ensemble_matches_the_eager_one():
    """Each member of a partitioned crystal draws its own phases from its seed,
    so the lazy and eager ensembles agree and their members differ."""
    crystal = _crystal(
        _unit(), (1, 1, 4), num_frozen_phonons=2, seeds=(0, 1), ensemble_mean=False
    )
    lazy = _pattern(crystal, lazy=True)
    eager = _pattern(crystal, lazy=False)
    assert np.allclose(lazy, eager, atol=1e-6 * eager.max())
    assert not np.allclose(eager[0], eager[1])


def _ensemble_unit(device="cpu", num_configs=3):
    """A unit that is not a `FrozenPhonons`, so a crystal without seeds draws its
    root seed from fresh entropy."""
    si = bulk("Si", crystalstructure="diamond", a=5.43, cubic=True)
    rng = np.random.default_rng(0)
    snapshots = []
    for _ in range(num_configs):
        atoms = si.copy()
        atoms.positions[:, :2] += rng.normal(0.0, 0.078, (len(atoms), 2))
        snapshots.append(atoms)
    return Potential(
        AtomsEnsemble(snapshots), gpts=(48, 48), slice_thickness=5.43 / 4, device=device
    )


# a crystal with a seed, one without seeds on a FrozenPhonons unit, and one
# without seeds on a unit whose root seed is fresh entropy
_CRYSTALS = {
    "seeded": lambda device: _crystal(_unit(device), (1, 1, 3)),
    "unseeded": lambda device: _crystal(
        _unit(device), (1, 1, 3), num_frozen_phonons=None, seeds=None
    ),
    "unseeded_fresh_root_seed": lambda device: _crystal(
        _ensemble_unit(device), (1, 1, 3), num_frozen_phonons=None, seeds=None
    ),
}


def _scan_inputs(device):
    # 3 x 4 positions with a batch of 5: 2 x 2 blocks of different sizes
    scan = GridScan((0, 0), (2, 2), gpts=(3, 4))
    probe = Probe(energy=ENERGY, semiangle_cutoff=20, device=device)
    return probe, scan, AnnularDetector(30, 100)


def _assert_lazy_matches_eager(lazy, eager):
    """The tolerance leaves room for float32 rounding that depends on the batch
    size (FFT plans, cuFFT) and builds up over the slices, each followed by a
    rescale; blocks that drew other phases differ by 0.2 to 1 of the maximum."""
    assert eager.max() - eager.min() > 1e-2 * eager.max()
    assert np.abs(lazy - eager).max() <= 1e-4 * eager.max()


@devices
@pytest.mark.parametrize("crystal", _CRYSTALS.values(), ids=_CRYSTALS.keys())
def test_a_lazy_scan_in_several_blocks_matches_the_eager_one(device, crystal):
    """Every block builds its own mixed slices, so they all have to draw the
    crystal's phases (from its seed or root seed, whichever way it travels into
    the block) for the lazy scan to give the eager result."""
    crystal = crystal(device)
    probe, scan, detector = _scan_inputs(device)
    eager = probe.scan(crystal, scan=scan, detectors=detector, lazy=False)
    lazy = probe.scan(crystal, scan=scan, detectors=detector, lazy=True, max_batch=5)
    assert lazy.is_lazy and lazy.array.numblocks[:2] == (2, 2)
    _assert_lazy_matches_eager(asnumpy(lazy.compute().array), asnumpy(eager.array))


@devices
def test_the_scan_of_a_mixed_crystal_depends_on_its_phases(device):
    """Guards the comparison above: other phases give another scan."""
    probe, scan, detector = _scan_inputs(device)
    results = [
        asnumpy(
            probe.scan(
                _crystal(_unit(device), (1, 1, 3), seeds=(seed,)),
                scan=scan,
                detectors=detector,
                lazy=False,
            ).array
        )
        for seed in (0, 1)
    ]
    assert np.abs(results[0] - results[1]).max() > 1e-3 * results[0].max()


@devices
def test_lazy_waves_in_several_blocks_multislice_through_a_mixed_crystal(device):
    crystal = _crystal(_unit(device), (1, 1, 3))
    probe, scan, detector = _scan_inputs(device)
    probe.grid.match(crystal)
    kwargs = dict(scan=scan, max_batch=5)
    lazy_waves = probe.build(lazy=True, **kwargs)
    assert lazy_waves.array.numblocks[:2] == (2, 2)
    eager_waves = probe.build(lazy=False, **kwargs)
    lazy = lazy_waves.multislice(crystal, detector).compute()
    eager = eager_waves.multislice(crystal, detector)
    _assert_lazy_matches_eager(asnumpy(lazy.array), asnumpy(eager.array))


def test_a_unit_without_frozen_phonons_is_not_mixed():
    """The slices of a static unit are not mixed, so nothing is rescaled and
    nothing that needs unmixed slices is refused."""
    unit = _unit(num_configs=1, sigmas=0.0)
    mixed = _crystal(unit, (1, 1, 10), num_frozen_phonons=None, seeds=None)
    static = _crystal(
        unit, (1, 1, 10), mixing="random", num_frozen_phonons=None, seeds=None
    )
    assert not mixed._phase_scrambles
    assert np.array_equal(_pattern(mixed), _pattern(static))
    mixed.build(lazy=False)
    SMatrix(potential=mixed, energy=ENERGY, semiangle_cutoff=10)


@pytest.mark.parametrize("directions, warns", [("xy", False), ("xyz", True)])
def test_mixing_warns_once_of_displacements_along_the_beam(directions, warns):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        crystal = _crystal(_unit(directions=directions), (1, 1, 2))
        list(crystal.generate_slices(energy=ENERGY))
    caught = [w for w in caught if "displaced along" in str(w.message)]
    assert len(caught) == int(warns)
    if warns:
        assert caught[0].filename == __file__


@pytest.mark.parametrize("axis, warns", [(0, False), (2, True)])
def test_mixing_warns_of_snapshots_that_differ_along_the_beam(axis, warns):
    """An ensemble of atoms warns only when its snapshots differ in z."""
    si = bulk("Si", crystalstructure="diamond", a=5.43, cubic=True)
    rng = np.random.default_rng(0)
    snapshots = []
    for _ in range(3):
        atoms = si.copy()
        atoms.positions[:, axis] += rng.normal(0.0, 0.078, len(atoms))
        snapshots.append(atoms)
    unit = Potential(
        AtomsEnsemble(snapshots), gpts=(48, 48), slice_thickness=5.43 / 4
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _crystal(unit, (1, 1, 2))
    caught = [w for w in caught if "displaced along" in str(w.message)]
    assert len(caught) == int(warns)


def test_an_unknown_mixing_raises():
    with pytest.raises(ValueError, match="mixing must be"):
        _crystal(_unit(), (1, 1, 2), mixing="scrambled")


def test_mixed_slices_need_the_energy():
    """Every path that makes slices without the energy raises at the call, and
    names itself."""
    crystal = _crystal(_unit(), (1, 1, 2))
    for method, name in (
        (crystal.generate_slices, r"generate_slices\(\) without energy"),
        (crystal.build, r"build\(\)"),
        (crystal.generate_chunked_slices, r"generate_chunked_slices\(\)"),
        (lambda: iter(crystal), "Iterating"),
    ):
        with pytest.raises(NotImplementedError, match=rf"^{name} .*phase_scramble"):
            method()


def test_mixing_is_refused_where_it_is_not_supported():
    crystal = _crystal(_unit(), (1, 1, 2))
    with pytest.raises(NotImplementedError, match="scattering matrix"):
        SMatrix(potential=crystal, energy=ENERGY, semiangle_cutoff=10)
    s_matrix = SMatrix(energy=ENERGY, semiangle_cutoff=10, extent=10, gpts=48)
    with pytest.raises(NotImplementedError, match="scattering matrix"):
        s_matrix.potential = crystal
    for lazy in (True, False):
        with pytest.raises(NotImplementedError, match="RealSpaceMultislice"):
            PlaneWave(energy=ENERGY).multislice(
                crystal, algorithm=RealSpaceMultislice(), lazy=lazy
            )
    with pytest.raises(NotImplementedError, match="core-loss"):
        MultisliceTransform(
            crystal, multislice_func=transition_potential_multislice_and_detect
        )
    waves = PlaneWave(energy=ENERGY, extent=crystal.extent, gpts=crystal.gpts)
    with pytest.raises(NotImplementedError, match="core-loss"):
        transition_potential_multislice_and_detect(
            waves.build(lazy=False), crystal, None
        )
