"""CrystalPotential's gpts and sampling setters keep the unit and the crystal grid
consistent: the crystal's gpts are the unit's gpts times the x and y repetitions."""

import numpy as np
import pytest
from ase import Atoms

import abtem


def _unit(cell=(4, 3, 5), gpts=(40, 30)):
    atoms = Atoms("C", positions=[(1, 1, 1)], cell=cell, pbc=True)
    return abtem.Potential(atoms, gpts=gpts)


def test_gpts_setter_checks_each_axis_against_its_own_repetitions():
    crystal = abtem.CrystalPotential(_unit(), repetitions=(2, 3, 1))

    # 100 is divisible by the 2 repetitions along x but not by the 3 along y.
    with pytest.raises(ValueError, match="divisible"):
        crystal.gpts = (100, 100)

    assert crystal.gpts == (80, 90)
    assert crystal.potential_unit.gpts == (40, 30)


@pytest.mark.parametrize("gpts", [(101, 99), (100, 98), (101, 100)])
def test_gpts_setter_rejects_a_count_that_is_not_a_multiple(gpts):
    crystal = abtem.CrystalPotential(_unit(), repetitions=(2, 3, 1))

    with pytest.raises(ValueError, match="divisible"):
        crystal.gpts = gpts

    assert crystal.gpts == (80, 90)
    assert crystal.potential_unit.gpts == (40, 30)


def test_gpts_setter_accepts_a_count_divisible_along_each_axis():
    crystal = abtem.CrystalPotential(_unit(), repetitions=(2, 3, 1))

    crystal.gpts = (100, 99)

    assert crystal.gpts == (100, 99)
    assert crystal.potential_unit.gpts == (50, 33)
    assert crystal.build(lazy=False).array.shape[-2:] == (100, 99)


def test_gpts_setter_accepts_what_only_the_y_repetitions_divide():
    # 99 / 3 along x and 100 / 2 along y: 100 is not divisible by the 3 repetitions
    # along x, which the setter must not test the y count against.
    crystal = abtem.CrystalPotential(_unit(), repetitions=(3, 2, 1))

    crystal.gpts = (99, 100)

    assert crystal.gpts == (99, 100)
    assert crystal.potential_unit.gpts == (33, 50)
    assert crystal.build(lazy=False).array.shape[-2:] == (99, 100)


def test_sampling_setter_sets_the_crystal_and_the_unit():
    crystal = abtem.CrystalPotential(_unit(), repetitions=(2, 3, 1))

    crystal.sampling = 0.05

    assert crystal.sampling == pytest.approx((0.05, 0.05))
    assert crystal.potential_unit.sampling == pytest.approx((0.05, 0.05))
    assert crystal.gpts == (160, 180)
    assert crystal.potential_unit.gpts == (80, 60)
    assert crystal.build(lazy=False).array.shape[-2:] == (160, 180)


def test_sampling_setter_takes_a_sampling_for_each_axis():
    crystal = abtem.CrystalPotential(_unit(), repetitions=(2, 3, 1))

    crystal.sampling = (0.05, 0.1)

    assert crystal.sampling == pytest.approx((0.05, 0.1))
    assert crystal.potential_unit.sampling == pytest.approx((0.05, 0.1))
    assert crystal.gpts == (160, 90)
    assert crystal.build(lazy=False).array.shape[-2:] == (160, 90)


def test_sampling_setter_keeps_the_crystal_gpts_a_multiple_of_the_unit_gpts():
    # 4.1 / 0.15 = 27.3 and 8.2 / 0.15 = 54.7: the sampling does not divide the
    # crystal into whole unit cells, so the crystal's gpts follow the unit's.
    crystal = abtem.CrystalPotential(
        _unit(cell=(4.1, 3.3, 5), gpts=(41, 33)), repetitions=(2, 3, 1)
    )

    crystal.sampling = 0.15

    unit_gpts = crystal.potential_unit.gpts
    assert unit_gpts == (28, 22)
    assert crystal.gpts == (2 * unit_gpts[0], 3 * unit_gpts[1])
    assert crystal.build(lazy=False).array.shape[-2:] == crystal.gpts
    assert crystal.sampling == pytest.approx(
        (4.1 * 2 / crystal.gpts[0], 3.3 * 3 / crystal.gpts[1])
    )


def test_sampling_setter_with_an_invalid_value_leaves_the_crystal_unchanged():
    crystal = abtem.CrystalPotential(_unit(), repetitions=(2, 3, 1))

    with pytest.raises(RuntimeError, match="Invalid grid property"):
        crystal.sampling = "fine"

    assert crystal.gpts == (80, 90)
    assert crystal.potential_unit.gpts == (40, 30)


def test_construction_and_getters_are_unchanged():
    crystal = abtem.CrystalPotential(_unit(), repetitions=(2, 3, 1))

    assert crystal.gpts == (80, 90)
    assert crystal.sampling == pytest.approx((0.1, 0.1))
    assert crystal.potential_unit.gpts == (40, 30)
    assert crystal.build(lazy=False).array.shape[-2:] == (80, 90)


def _built_unit_crystal(repetitions=(2, 1, 1)):
    unit = _unit().build(lazy=False)
    return abtem.CrystalPotential(unit, repetitions=repetitions), unit


def test_sampling_setter_rejects_a_built_unit_and_leaves_it_unchanged():
    # The grid of a PotentialArray is that of its data.
    crystal, unit = _built_unit_crystal()

    with pytest.raises(RuntimeError, match="PotentialArray"):
        crystal.sampling = 0.05

    assert unit.gpts == (40, 30)
    assert unit.sampling == pytest.approx((0.1, 0.1))
    assert crystal.gpts == (80, 30)
    assert crystal.build(lazy=False).array.shape[-2:] == (80, 30)


def test_gpts_setter_rejects_a_built_unit_and_leaves_it_unchanged():
    crystal, unit = _built_unit_crystal()

    with pytest.raises(RuntimeError, match="PotentialArray"):
        crystal.gpts = (100, 30)

    assert unit.gpts == (40, 30)
    assert crystal.gpts == (80, 30)
    assert crystal.build(lazy=False).array.shape[-2:] == (80, 30)


def test_setting_the_grid_a_built_unit_already_has_is_accepted():
    crystal, unit = _built_unit_crystal()

    crystal.gpts = (80, 30)
    crystal.sampling = (0.1, 0.1)

    assert crystal.gpts == (80, 30)
    assert unit.gpts == (40, 30)


def test_gpts_setter_checks_the_divisibility_of_a_built_unit_first():
    crystal, _ = _built_unit_crystal()

    with pytest.raises(ValueError, match="divisible"):
        crystal.gpts = (81, 30)


# One per condition of the check: no sampling, a zero (not just a negative)
# component, and one that is positive but not finite.
@pytest.mark.parametrize("sampling", [None, (0, 0.05), np.inf])
def test_sampling_setter_rejects_a_sampling_that_is_not_positive(sampling):
    crystal = abtem.CrystalPotential(_unit(), repetitions=(2, 3, 1))

    with pytest.raises(ValueError, match="positive"):
        crystal.sampling = sampling

    assert crystal.gpts == (80, 90)
    assert crystal.potential_unit.gpts == (40, 30)
    assert crystal.sampling == pytest.approx((0.1, 0.1))


def test_a_sampling_that_equals_the_grid_of_a_built_unit_leaves_it_untouched():
    # 0.0999999 rounds the unit's gpts up to (41, 31): the unit is not asked.
    crystal, unit = _built_unit_crystal()

    crystal.sampling = 0.0999999

    assert unit.gpts == (40, 30)
    assert crystal.gpts == (80, 30)
    assert crystal.build(lazy=False).array.shape[-2:] == (80, 30)


def test_the_exact_sampling_of_a_built_unit_is_not_rounded_to_a_fast_size():
    unit = _unit(cell=(4.1, 3.3, 5), gpts=(41, 33)).build(lazy=False)
    crystal = abtem.CrystalPotential(unit, repetitions=(2, 1, 1))

    with abtem.config.set({"grid.round-to-fast-fft": True}):
        crystal.sampling = unit.sampling

    assert unit.gpts == (41, 33)
    assert crystal.gpts == (82, 33)


@pytest.mark.parametrize("gpts", [(243, 180), (240, 182)])
def test_a_unit_crystal_that_rejects_its_gpts_leaves_the_crystal_unchanged(gpts):
    # The outer repetitions divide both counts; the inner ones (2, 3) do not
    # divide 243 / 3 = 81 along x or 182 / 2 = 91 along y.
    inner = abtem.CrystalPotential(_unit(), repetitions=(2, 3, 1))
    crystal = abtem.CrystalPotential(inner, repetitions=(3, 2, 1))

    with pytest.raises(ValueError, match="divisible"):
        crystal.gpts = gpts

    assert crystal.gpts == (240, 180)
    assert inner.gpts == (80, 90)
    assert crystal.build(lazy=False).array.shape[-2:] == (240, 180)


def test_a_unit_crystal_of_a_built_unit_leaves_the_crystal_unchanged():
    inner, unit = _built_unit_crystal()
    crystal = abtem.CrystalPotential(inner, repetitions=(1, 3, 1))

    with pytest.raises(RuntimeError, match="PotentialArray"):
        crystal.gpts = (160, 90)

    assert crystal.gpts == (80, 90)
    assert inner.gpts == (80, 30)
    assert crystal.build(lazy=False).array.shape[-2:] == (80, 90)


def test_gpts_setter_takes_one_count_for_both_axes():
    crystal = abtem.CrystalPotential(_unit(), repetitions=(2, 3, 1))

    crystal.gpts = 120

    assert crystal.gpts == (120, 120)
    assert crystal.potential_unit.gpts == (60, 40)
    assert crystal.build(lazy=False).array.shape[-2:] == (120, 120)


def _probe(**grid):
    return abtem.Probe(energy=100e3, semiangle_cutoff=20, **grid)


def _plane_wave(**grid):
    return abtem.PlaneWave(energy=100e3, **grid).build(lazy=False)


def _tiled_unit(crystal):
    reps = crystal.repetitions
    unit = crystal.potential_unit.build(lazy=False).array
    return np.tile(unit, (1, reps[0], reps[1]))


@pytest.mark.parametrize(
    "grid, with_extent, gpts, unit_gpts",
    [
        ({"gpts": (100, 99)}, True, (100, 99), (50, 33)),
        ({"sampling": 0.05}, True, (160, 180), (80, 60)),
        ({"sampling": 0.05}, False, (160, 180), (80, 60)),
    ],
)
def test_match_grid_changes_the_gpts_of_the_crystal_and_of_its_unit(
    grid, with_extent, gpts, unit_gpts
):
    crystal = abtem.CrystalPotential(_unit(), repetitions=(2, 3, 1))
    extent = crystal.extent if with_extent else None

    crystal.match_grid(_probe(extent=extent, **grid))

    assert crystal.gpts == gpts
    assert crystal.potential_unit.gpts == unit_gpts
    built = crystal.build(lazy=False).array
    assert built.shape[-2:] == gpts
    np.testing.assert_array_equal(built, _tiled_unit(crystal))


def test_match_grid_to_an_indivisible_count_leaves_the_crystal_unchanged():
    crystal = abtem.CrystalPotential(_unit(), repetitions=(2, 3, 1))

    with pytest.raises(ValueError, match="divisible"):
        crystal.match_grid(_probe(extent=crystal.extent, gpts=(100, 100)))

    assert crystal.gpts == (80, 90)
    assert crystal.potential_unit.gpts == (40, 30)
    assert crystal.build(lazy=False).array.shape[-2:] == (80, 90)


def test_match_grid_with_check_match_raises_on_other_gpts():
    crystal = abtem.CrystalPotential(_unit(), repetitions=(2, 3, 1))

    with pytest.raises(RuntimeError, match="Inconsistent grid gpts"):
        crystal.match_grid(
            _probe(extent=crystal.extent, gpts=(100, 99)), check_match=True
        )

    assert crystal.gpts == (80, 90)
    assert crystal.potential_unit.gpts == (40, 30)


def test_match_grid_to_another_extent_leaves_the_crystal_unchanged():
    crystal = abtem.CrystalPotential(_unit(), repetitions=(2, 3, 1))

    with pytest.raises(RuntimeError, match="(?i)extent"):
        crystal.match_grid(_probe(extent=(10.0, 10.0), gpts=(100, 99)))

    assert crystal.gpts == (80, 90)
    assert crystal.potential_unit.gpts == (40, 30)


def test_match_grid_to_a_built_unit_on_another_grid_leaves_the_crystal_unchanged():
    crystal, unit = _built_unit_crystal()

    with pytest.raises(RuntimeError, match="PotentialArray"):
        crystal.match_grid(_probe(extent=crystal.extent, gpts=(160, 30)))

    assert crystal.gpts == (80, 30)
    assert unit.gpts == (40, 30)


def test_waves_on_another_grid_change_the_gpts_of_the_crystal_and_of_its_unit():
    crystal = abtem.CrystalPotential(_unit(), repetitions=(2, 3, 1))
    waves = _plane_wave(extent=crystal.extent, gpts=(100, 99))

    exit_waves = waves.multislice(crystal).compute()

    assert exit_waves.array.shape == (100, 99)
    assert crystal.gpts == (100, 99)
    assert crystal.potential_unit.gpts == (50, 33)


def test_waves_the_repetitions_do_not_divide_leave_the_crystal_unchanged():
    crystal = abtem.CrystalPotential(_unit(), repetitions=(2, 3, 1))
    waves = _plane_wave(extent=crystal.extent, gpts=(100, 100))

    with pytest.raises(ValueError, match="divisible"):
        waves.multislice(crystal)

    assert crystal.gpts == (80, 90)
    assert crystal.potential_unit.gpts == (40, 30)


def test_waves_on_another_grid_leave_the_crystal_of_a_built_unit_working():
    crystal, unit = _built_unit_crystal()
    waves = _plane_wave(extent=crystal.extent, gpts=(160, 30))

    with pytest.raises(RuntimeError, match="PotentialArray"):
        waves.multislice(crystal)

    fresh, _ = _built_unit_crystal()
    probe = _probe()
    after = probe.multislice(crystal, scan=(1.0, 1.0)).compute()
    reference = probe.multislice(fresh, scan=(1.0, 1.0)).compute()
    np.testing.assert_array_equal(after.array, reference.array)


def _default_grid_crystal():
    from ase.build import bulk

    unit = abtem.Potential(bulk("Si", cubic=True), slice_thickness=1.0)
    return abtem.CrystalPotential(unit, (2, 2, 2))


def test_the_grid_of_a_crystal_of_a_default_grid_yields_to_the_waves_gpts():
    # `Potential` documents that waves with a `gpts` or `sampling` of their own take
    # precedence over the default grid; the crystal of such a unit overrode them.
    assert _default_grid_crystal().grid.gpts_is_default

    waves = abtem.PlaneWave(energy=100e3, gpts=(100, 100)).multislice(
        _default_grid_crystal(), lazy=False
    )

    assert waves.gpts == (100, 100)


def test_the_grid_of_a_crystal_of_a_unit_with_a_grid_of_its_own_is_not_a_default():
    from ase.build import bulk

    unit = abtem.Potential(bulk("Si", cubic=True), gpts=(48, 48), slice_thickness=1.0)

    assert not abtem.CrystalPotential(unit, (2, 2, 2)).grid.gpts_is_default


def _default_grid_crystal_of(repetitions):
    from ase.build import bulk

    unit = abtem.Potential(bulk("Si", cubic=True), slice_thickness=1.0)
    return abtem.CrystalPotential(unit, repetitions)


@pytest.mark.parametrize("lazy", [False, True])
def test_a_crystal_of_a_default_grid_takes_the_waves_sampling_in_whole_units(lazy):
    # The waves' sampling gives 326 points over the 3 x 3 crystal, which three
    # units cannot share: the unit rounds up to 109, as the `sampling` setter does,
    # and the waves follow the crystal.
    crystal = _default_grid_crystal_of((3, 3, 1))

    waves = abtem.PlaneWave(energy=100e3, sampling=0.05).multislice(
        crystal, lazy=lazy
    )

    assert crystal.gpts == (327, 327)
    assert crystal.potential_unit.gpts == (109, 109)
    assert waves.gpts == (327, 327)
    np.testing.assert_allclose(waves.sampling, crystal.sampling)


def test_a_probe_scan_over_a_crystal_of_a_default_grid_takes_the_probe_sampling():
    crystal = _default_grid_crystal_of((3, 3, 1))
    probe = abtem.Probe(energy=100e3, semiangle_cutoff=20, sampling=0.05)

    probe.scan(
        crystal,
        scan=abtem.GridScan((0, 0), (1, 1), gpts=(2, 2)),
        detectors=abtem.AnnularDetector(50, 150),
        lazy=False,
    )

    assert crystal.gpts == (327, 327)


@pytest.mark.parametrize("lazy", [False, True])
def test_waves_gpts_the_repetitions_do_not_divide_raise_on_a_default_grid(lazy):
    crystal = _default_grid_crystal_of((3, 3, 1))
    gpts = crystal.gpts

    with pytest.raises(ValueError, match=r"\(100, 100\).*\(3, 3\).*do not divide"):
        abtem.PlaneWave(energy=100e3, gpts=(100, 100)).multislice(crystal, lazy=lazy)

    assert crystal.gpts == gpts
    assert crystal.grid.gpts_is_default


def test_built_waves_and_match_grid_name_the_gpts_the_repetitions_do_not_divide():
    crystal = _default_grid_crystal_of((3, 3, 1))
    waves = abtem.PlaneWave(energy=100e3, extent=crystal.extent, gpts=(100, 100))

    with pytest.raises(ValueError, match=r"\(100, 100\).*\(3, 3\)"):
        waves.build(lazy=False).multislice(crystal)

    with pytest.raises(ValueError, match=r"\(100, 100\).*\(3, 3\)"):
        crystal.match_grid(waves)
