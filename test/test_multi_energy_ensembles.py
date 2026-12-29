"""Multi-energy ensembles: S-matrix scans and reductions (#502) and diffraction
patterns (#503).

Detectors are matched against the whole energy ensemble before it is split into
energies, and the wavelength-dependent methods of a multi-energy
`DiffractionPatterns` are evaluated one energy at a time. Reductions of
frozen-phonon scattering matrices follow the frozen phonons' `ensemble_mean`,
eager and lazy.
"""

import ase.build
import numpy as np
import pytest
from utils import devices

import abtem
from abtem.core.backend import asnumpy
from abtem.core.energy import energy2wavelength

# not sorted, and a different count from the scan axes (3 and 5)
ENERGIES = (70e3, 50e3, 80e3, 60e3)

pytestmark = [
    pytest.mark.float64,
    pytest.mark.filterwarnings(
        "ignore:The interpolation factor does not exactly divide:UserWarning"
    ),
    pytest.mark.filterwarnings(
        "ignore:The scan step is not a whole number of pixels:UserWarning"
    ),
]


@pytest.fixture(autouse=True)
def _float64():
    with abtem.config.set({"precision": "float64"}):
        yield


def _potential(device="cpu", non_orthogonal=None):
    # The hexagonal cell is simulated on its skewed grid by default; C-PRISM
    # (upsample=True) needs the orthogonal supercell, non_orthogonal=False.
    atoms = ase.build.mx2("WSe2", vacuum=2) * (2, 1, 1)
    return abtem.Potential(
        atoms,
        sampling=0.15,
        slice_thickness=2,
        device=device,
        non_orthogonal=non_orthogonal,
    )


def _scan(potential, gpts=(3, 5)):
    return abtem.GridScan(
        (0, 0), (1, 1), gpts=gpts, fractional=True, potential=potential
    )


def _exit_waves(potential, energy, lazy=False):
    probe = abtem.Probe(energy=energy, semiangle_cutoff=20, device=potential.device)
    return probe.multislice(potential, scan=_scan(potential), lazy=lazy)


_exit_waves_cache = {}


def _cached_exit_waves(energy, device):
    """The eager exit waves of `_potential(device)` at `energy` (one or several).
    The diffraction-pattern tests below all start from these, so each is computed
    once per worker; every call returns a copy."""
    key = (tuple(np.atleast_1d(energy)), np.ndim(energy), device)
    if key not in _exit_waves_cache:
        _exit_waves_cache[key] = _exit_waves(_potential(device), energy)
    return _exit_waves_cache[key].copy()


def _cached_patterns(energy, device):
    return _cached_exit_waves(energy, device).diffraction_patterns(max_angle="full")


def _close(a, b, atol=1e-12):
    # the arrays of a GPU run are CuPy arrays, which NumPy does not convert
    a, b = asnumpy(a), asnumpy(b)
    np.testing.assert_allclose(a, b, rtol=0, atol=atol * np.abs(b).max())


# --- multi-energy S-matrix scans (#502) -----------------------------------------

_PRISM_CONFIGURATIONS = {
    "interpolation_1": dict(),
    "interpolation_2": dict(interpolation=2),
    "interpolation_2_upsampled": dict(interpolation=2, upsample=True),
}


def _prism(potential, energy, detector, lazy=False, **kwargs):
    s_matrix = abtem.SMatrix(
        potential=potential, energy=energy, semiangle_cutoff=20, **kwargs
    )
    out = s_matrix.scan(scan=_scan(potential), detectors=detector, lazy=lazy)
    return out.compute(progress_bar=False) if lazy else out


def _same_pixels(a, b):
    """The patterns `a` and `b` cropped to the pixels they share."""
    shape = tuple(min(m, n) for m, n in zip(a.shape[-2:], b.shape[-2:]))
    return a.crop(gpts=shape).array, b.crop(gpts=shape).array


# A string max_angle ("valid", "cutoff", "full") is a pixel count that does not
# depend on the energy, so the detector leaves every energy alike
# (PixelatedDetector._match_ensemble) and one string stands for all three; a number
# of mrad is cropped to the highest energy's pixel count. Every PRISM configuration
# is run eagerly, lazily only with interpolation.
@pytest.mark.parametrize(
    "max_angle, kwargs, lazy",
    [
        (max_angle, kwargs, False)
        for max_angle in ("full", 60)
        for kwargs in _PRISM_CONFIGURATIONS.values()
    ]
    + [(max_angle, dict(interpolation=2), True) for max_angle in ("full", 60)],
    ids=[
        f"{max_angle}-{name}-eager"
        for max_angle in ("full", 60)
        for name in _PRISM_CONFIGURATIONS
    ]
    + [f"{max_angle}-interpolation_2-lazy" for max_angle in ("full", 60)],
)
def test_multi_energy_prism_pixelated_equals_single_energy_runs(
    max_angle, kwargs, lazy
):
    potential = _potential(non_orthogonal=False if kwargs.get("upsample") else None)
    multi = _prism(
        potential,
        list(ENERGIES),
        abtem.PixelatedDetector(max_angle=max_angle),
        lazy,
        **kwargs,
    )
    axis = [type(a).__name__ for a in multi.axes_metadata].index("EnergyAxis")
    assert multi.shape[axis] == len(ENERGIES)

    shapes = []
    for i, energy in enumerate(ENERGIES):
        single = _prism(
            potential,
            energy,
            abtem.PixelatedDetector(max_angle=max_angle),
            lazy,
            **kwargs,
        )
        member = multi[(slice(None),) * axis + (i,)]
        shapes.append(single.shape[-2:])
        # a string max_angle crops every energy alike; a number of mrad crops the
        # ensemble to the pixel count of its highest energy, and what is there
        # equals the energy's own run
        a, b = _same_pixels(member, single)
        # lazy blocks are computed in the default single precision
        _close(a, b, atol=1e-5 if lazy else 1e-10)
        if isinstance(max_angle, str):
            assert member.shape[-2:] == single.shape[-2:]

    if isinstance(max_angle, str):
        assert len(set(shapes)) == 1
    else:
        highest = ENERGIES.index(max(ENERGIES))
        assert multi.shape[-2:] == shapes[highest]


# Si (1, 1, 2) on a grid sampled differently along x and y, a downsampled grid of
# (40, 40) at interpolation 2 and a window of (24, 32); the scan takes whole
# pixels of the downsampled grid, and three energies match neither the two scan
# rows, the four scan columns nor the two frozen-phonon configurations
@devices
@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize("frozen_phonons", [False, True])
@pytest.mark.parametrize("max_angle", ["cutoff", 60])
def test_multi_energy_upsample_with_a_cropped_window(
    max_angle, frozen_phonons, lazy, device
):
    energies = [80e3, 100e3, 150e3]
    atoms = ase.build.bulk("Si", cubic=True) * (1, 1, 2)
    if frozen_phonons:
        atoms = abtem.FrozenPhonons(atoms, num_configs=2, sigmas=0.05, seed=1)
    potential = abtem.Potential(atoms, gpts=(56, 64), slice_thickness=2, device=device)
    scan = abtem.GridScan(
        (0, 0),
        (1, 1),
        gpts=(2, 4),
        fractional=True,
        endpoint=False,
        potential=potential,
    )

    def prism(energy, lazy):
        s_matrix = abtem.SMatrix(
            potential=potential,
            energy=energy,
            semiangle_cutoff=20,
            interpolation=2,
            upsample=True,
            window_gpts=(24, 32),
            device=device,
        )
        assert s_matrix.downsampled_gpts == (40, 40)
        return s_matrix.scan(
            scan=scan, detectors=abtem.PixelatedDetector(max_angle=max_angle), lazy=lazy
        )

    multi = prism(energies, lazy)
    declared = multi.shape
    multi = multi.compute(progress_bar=False) if lazy else multi
    assert declared == multi.shape

    probe = abtem.Probe(energy=energies, semiangle_cutoff=20, device=device)
    multislice = probe.scan(
        potential,
        scan=scan,
        detectors=abtem.PixelatedDetector(max_angle=max_angle),
        lazy=False,
    )
    assert multi.shape[-2:] == multislice.shape[-2:]
    assert multi.shape[0] == len(energies)

    single = prism(energies[1], False)
    a, b = _same_pixels(multi[1], single)
    _close(a, b, atol=1e-5 if lazy else 1e-10)


@pytest.mark.parametrize(
    "make",
    [
        lambda: abtem.FlexibleAnnularDetector(),
        lambda: abtem.SegmentedDetector(
            nbins_radial=2, nbins_azimuthal=4, inner=30, outer=None
        ),
    ],
    ids=["flexible_annular", "segmented"],
)
def test_multi_energy_prism_refuses_an_auto_sized_radial_detector(make):
    potential = _potential()
    s_matrix = abtem.SMatrix(
        potential=potential, energy=list(ENERGIES), semiangle_cutoff=20
    )
    with pytest.raises(RuntimeError, match="cannot auto-size its outer angle"):
        s_matrix.scan(scan=_scan(potential), detectors=make(), lazy=False)


def _build_and_reduce(potential, energy, detectors, lazy=False, **kwargs):
    s_matrix = abtem.SMatrix(
        potential=potential, energy=energy, semiangle_cutoff=20, **kwargs
    )
    out = s_matrix.build(lazy=lazy).reduce(scan=_scan(potential), detectors=detectors)
    return out.compute(progress_bar=False) if lazy else out


@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize(
    "kwargs",
    [dict(), dict(interpolation=2)],
    ids=["interpolation_1", "interpolation_2"],
)
def test_multi_energy_build_reduce_equals_single_energy_runs(kwargs, lazy):
    """A multi-energy `SMatrix.build()` could not be reduced at all: the
    `SMatrixArray` has no energy of its own and raised `EnergyUndefinedError`.
    Each energy is now reduced from its own rows of the zero-padded expansion,
    at its own wavelength, and the measurements are stacked."""

    def detectors():
        return [
            abtem.AnnularDetector(30, 60),
            abtem.AnnularDetector(30),
            abtem.PixelatedDetector(max_angle=60),
            abtem.WavesDetector(),
        ]

    potential = _potential()
    multi = _build_and_reduce(potential, list(ENERGIES), detectors(), lazy, **kwargs)
    singles = [
        _build_and_reduce(potential, energy, detectors(), lazy, **kwargs)
        for energy in ENERGIES
    ]

    assert len(multi) == len(detectors())
    for j, measurement in enumerate(multi):
        names = [type(a).__name__ for a in measurement.axes_metadata]
        axis = names.index("EnergyAxis")
        assert measurement.axes_metadata[axis].values == ENERGIES

        for i, single in enumerate(singles):
            member = measurement[(slice(None),) * axis + (i,)]
            if member.shape == single[j].shape:
                a, b = member.array, single[j].array
            else:
                # a max_angle in mrad crops to the highest energy's pixel count
                a, b = _same_pixels(member, single[j])
            _close(a, b, atol=1e-5 if lazy else 1e-10)


@pytest.mark.parametrize("lazy", [False, True])
def test_multi_energy_scan_with_a_ctf_uses_each_energys_wavelength(lazy):
    """Every energy of a multi-energy scan matched the same CTF object to its own
    energy in place, so a lazy scan computed every energy with the last energy's
    wavelength (the lowest energy was 15 % off its own run)."""

    def scan(energy):
        s_matrix = abtem.SMatrix(
            potential=potential, energy=energy, semiangle_cutoff=20
        )
        ctf = abtem.CTF(defocus=50.0, semiangle_cutoff=20)
        out = s_matrix.scan(
            scan=_scan(potential),
            detectors=abtem.AnnularDetector(30, 60),
            ctf=ctf,
            lazy=lazy,
        )
        return out.compute(progress_bar=False) if lazy else out

    potential = _potential()
    multi = scan(list(ENERGIES))
    for i, energy in enumerate(ENERGIES):
        _close(multi[i].array, scan(energy).array, atol=1e-5 if lazy else 1e-10)


def _frozen_phonon_potential(ensemble_mean=True):
    atoms = ase.build.mx2("WSe2", vacuum=2) * (2, 1, 1)
    frozen_phonons = abtem.FrozenPhonons(
        atoms, num_configs=2, sigmas=0.1, seed=1, ensemble_mean=ensemble_mean
    )
    return abtem.Potential(frozen_phonons, sampling=0.15, slice_thickness=2)


@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize(
    "kwargs",
    [dict(), dict(interpolation=2)],
    ids=["interpolation_1", "interpolation_2"],
)
def test_multi_energy_frozen_phonon_build_reduce_equals_single_energy_runs(
    kwargs, lazy
):
    """A multi-energy `SMatrix.build()` over a frozen-phonon potential crashed:
    it took the wave-vector axis to be the first, where the frozen-phonon axis
    is. Eagerly the zero-padding to the union of the wave vectors failed with a
    shape mismatch, lazily the union was taken from the wrong energy and the
    wave-vector lookup raised a KeyError."""

    def detectors():
        return [abtem.AnnularDetector(30, 60), abtem.PixelatedDetector(max_angle=60)]

    potential = _frozen_phonon_potential()
    multi = _build_and_reduce(potential, list(ENERGIES), detectors(), lazy, **kwargs)

    for j, measurement in enumerate(multi):
        names = [type(a).__name__ for a in measurement.axes_metadata]
        assert names[0] == "EnergyAxis"
        # each energy averages the configurations, as a single-energy reduction
        # and SMatrix.scan do (test_frozen_phonon_build_reduce_follows_ensemble_mean)
        assert "FrozenPhononsAxis" not in names
        assert measurement.axes_metadata[0].values == ENERGIES

    for i, energy in enumerate(ENERGIES):
        # the same seed gives the same configurations
        single = _build_and_reduce(
            _frozen_phonon_potential(), energy, detectors(), lazy, **kwargs
        )
        for j, measurement in enumerate(multi):
            member = measurement[i]
            if member.shape == single[j].shape:
                a, b = member.array, single[j].array
            else:
                # a max_angle in mrad crops to the highest energy's pixel count
                a, b = _same_pixels(member, single[j])
            _close(a, b, atol=1e-5 if lazy else 1e-10)


def test_frozen_phonon_build_reduce_follows_ensemble_mean():
    """An eager `SMatrixArray.reduce` returned the frozen-phonon axis unreduced,
    while a lazy one averaged it, as `SMatrix.scan` and multislice do. Both
    now average the configurations when the frozen phonons ask for the
    ensemble mean (the default), and keep them otherwise."""
    energy = ENERGIES[0]

    def axis_names(measurement):
        return [type(a).__name__ for a in measurement.axes_metadata]

    for ensemble_mean in (True, False):
        potential = _frozen_phonon_potential(ensemble_mean)
        detector = abtem.AnnularDetector(30, 60)
        eager = _build_and_reduce(potential, energy, detector)
        lazy = _build_and_reduce(potential, energy, detector, lazy=True)
        prism = _prism(potential, energy, detector)
        probe = abtem.Probe(energy=energy, semiangle_cutoff=20)
        multislice = probe.scan(
            potential, scan=_scan(potential), detectors=detector, lazy=False
        )

        expected = ["RealSpaceAxis", "RealSpaceAxis"]
        if not ensemble_mean:
            expected = ["FrozenPhononsAxis"] + expected
        for measurement in (eager, lazy, prism, multislice):
            assert axis_names(measurement) == expected

        # lazy blocks are computed in the default single precision
        _close(lazy.array, eager.array, atol=1e-5)
        _close(eager.array, prism.array, atol=1e-10)
        # at interpolation 1 the PRISM reduction equals multislice
        _close(eager.array, multislice.array, atol=1e-5)


# --- per-energy diffraction patterns (#503) -----------------------------------


_OPERATIONS = {
    "polar_binning": lambda p: p.polar_binning(4, 4, 30, 100),
    "radial_binning": lambda p: p.radial_binning(step_size=5, inner=30, outer=100),
    "integrate_radial": lambda p: p.integrate_radial(30, 100),
    "center_of_mass_mrad": lambda p: p.center_of_mass(units="mrad"),
    "block_direct": lambda p: p.block_direct(),
    "bandlimit": lambda p: p.bandlimit(30, 100),
}


# Every method is split into energies by the same `_per_energy` decorator, which
# indexes and restacks lazy patterns as it does eager ones. Lazily, it is run on a
# method with a shared outer angle (polar_binning) and on one that moves the scan
# axes into its base (center_of_mass).
@devices
@pytest.mark.parametrize(
    "name, lazy",
    [(name, False) for name in _OPERATIONS]
    + [("polar_binning", True), ("center_of_mass_mrad", True)],
    ids=list(_OPERATIONS) + ["polar_binning-lazy", "center_of_mass_mrad-lazy"],
)
def test_diffraction_pattern_methods_equal_single_energy_runs(name, lazy, device):
    operation = _OPERATIONS[name]
    multi = _cached_patterns(list(ENERGIES), device)
    if lazy:
        multi = multi.lazy()
    result = operation(multi)
    result = result.compute(progress_bar=False) if lazy else result

    axis = [type(a).__name__ for a in result.axes_metadata].index("EnergyAxis")
    for i, energy in enumerate(ENERGIES):
        single = operation(_cached_patterns(energy, device))
        _close(np.take(asnumpy(result.array), i, axis=axis), single.array, atol=1e-10)


@devices
def test_pixelated_integration_equals_the_annular_detector_for_each_energy(device):
    waves = _cached_exit_waves(list(ENERGIES), device)
    pixelated = (
        abtem.PixelatedDetector(max_angle="full")
        .detect(waves)
        .integrate_radial(30, 100)
    )
    annular = abtem.AnnularDetector(30, 100).detect(waves)

    # the annular detector moves the energy axis behind the scan axes
    axis = [type(a).__name__ for a in pixelated.axes_metadata].index("EnergyAxis")
    annular_axis = [type(a).__name__ for a in annular.axes_metadata].index("EnergyAxis")
    for i in range(len(ENERGIES)):
        _close(
            np.take(asnumpy(pixelated.array), i, axis=axis),
            np.take(asnumpy(annular.array), i, axis=annular_axis),
            atol=1e-6,
        )


@devices
def test_reciprocal_axes_of_several_energies_are_those_of_each_energy(device):
    # Guards the alternative the refusal points to: `crop(max_frequency=...)` is
    # well defined for several energies because the axes are in 1/Å, which does not
    # depend on the wavelength (only the angles do).
    multi = _cached_patterns(list(ENERGIES), device)
    for energy in ENERGIES:
        single = _cached_patterns(energy, device)
        for axis, expected in zip(multi.base_axes_metadata, single.base_axes_metadata):
            assert axis.units == expected.units == "1/Å"
            assert axis.sampling == pytest.approx(expected.sampling)
            assert axis.offset == pytest.approx(expected.offset)


@devices
@pytest.mark.parametrize("lazy", [False, True])
def test_cropping_to_an_angle_is_refused_for_several_energies(lazy, device):
    # the pixels within an angle differ between the energies, so the crops would
    # not stack; cropping every energy to the highest energy's pixel count instead
    # cut the lower energies at a smaller angle than asked for
    multi = _cached_patterns(list(ENERGIES), device)
    if lazy:
        multi = multi.lazy()
        assert multi.is_lazy

    # refused when called, not when computed
    with pytest.raises(ValueError, match="several energies"):
        multi.crop(max_angle=100)

    # a single energy is cropped to the angle
    single = _cached_patterns(ENERGIES[1], device)
    cropped = single.crop(max_angle=100)
    assert cropped.angular_limits[0][1] == pytest.approx(
        100, abs=single.angular_sampling[0]
    )


def _spots_within(patterns, k_max):
    """The spots kept by a crop to `k_max` [1/Å], by NumPy from the Miller indices
    and the reciprocal lattice vectors: a spot is kept if it is within `k_max` for
    any ensemble member."""
    vectors = np.einsum(
        "sh,...hk->...sk",
        np.asarray(patterns.miller_indices, dtype=float),
        asnumpy(patterns.reciprocal_lattice_vectors),
    )
    within = (vectors**2).sum(-1) < k_max**2
    return within.reshape(-1, within.shape[-1]).any(axis=0)


def _indexed_patterns(energy, device):
    cell = (ase.build.mx2("WSe2", vacuum=2) * (2, 1, 1)).cell
    return _cached_patterns(energy, device).index_diffraction_spots(cell=cell)


@devices
def test_indexed_cropping_to_an_angle_is_refused_for_several_energies(device):
    # the spots within an angle differ between the energies: the highest energy's
    # wavelength used to be applied to all of them. Eager and lazy patterns in one
    # test: the first crop compiles a Numba kernel (seconds), once per signature.
    eager = _indexed_patterns(list(ENERGIES), device)
    k_max = 0.8
    keep = _spots_within(eager, k_max)
    assert 0 < keep.sum() < len(keep)
    index = [type(a).__name__ for a in eager.ensemble_axes_metadata].index("EnergyAxis")

    for multi in (eager, eager.lazy()):
        assert multi.is_lazy == (multi is not eager)
        with pytest.raises(ValueError, match="several energies"):
            multi.crop(max_angle=100)

        # k_max does not depend on the wavelength: the spots kept are those of the
        # NumPy oracle
        cropped = multi.crop(k_max=k_max)
        np.testing.assert_array_equal(
            cropped.miller_indices, multi.miller_indices[keep]
        )
        _close(
            asnumpy(cropped.compute().array), asnumpy(multi.compute().array)[..., keep]
        )

    # a single energy takes an angle, converted with its own wavelength (the
    # alternative the refusal points to: index one energy first)
    single = _indexed_patterns(ENERGIES[1], device)
    single_k_max = 100 / energy2wavelength(ENERGIES[1]) / 1e3
    keep_single = _spots_within(single, single_k_max)
    assert 0 < keep_single.sum() < len(keep_single)
    by_angle = single.crop(max_angle=100)
    np.testing.assert_array_equal(
        by_angle.miller_indices, single.miller_indices[keep_single]
    )
    _close(by_angle.array, asnumpy(single.array)[..., keep_single])

    # the several-energy crop holds, for each energy, the crop of the single one
    _close(
        np.take(asnumpy(cropped.compute().array), 1, axis=index),
        single.crop(k_max=k_max).array,
    )


@devices
@pytest.mark.parametrize(
    "arguments", [{"max_frequency": 0.8}, {"gpts": (21, 31)}], ids=["frequency", "gpts"]
)
def test_cropping_to_a_frequency_or_pixel_count_serves_several_energies(
    arguments, device
):
    # Guards the alternatives the max_angle refusal points to (max_frequency, gpts).
    result = _cached_patterns(list(ENERGIES), device).crop(**arguments)

    axis = [type(a).__name__ for a in result.axes_metadata].index("EnergyAxis")
    for i, energy in enumerate(ENERGIES):
        single = _cached_patterns(energy, device).crop(**arguments)
        _close(np.take(asnumpy(result.array), i, axis=axis), single.array, atol=1e-10)


# The default outer angle is resolved by the `_per_energy` decorator before the
# patterns are split, alike for both methods and for lazy and eager patterns.
@devices
@pytest.mark.parametrize(
    "name, args, lazy",
    [("polar_binning", (4, 4), True), ("radial_binning", (), False)],
    ids=["polar_binning-lazy", "radial_binning"],
)
def test_default_outer_is_the_same_for_every_energy(name, args, lazy, device):
    # each energy's own maximum angle would give radial axes that cannot stack, or
    # that are labelled with the first energy's; the ensemble's, the highest
    # energy's, is reached by every energy
    multi = _cached_patterns(list(ENERGIES), device)
    shared = min(multi.max_angles)
    if lazy:
        multi = multi.lazy()
    result = getattr(multi, name)(*args)
    result = result.compute(progress_bar=False) if lazy else result

    axis = [type(a).__name__ for a in result.axes_metadata].index("EnergyAxis")
    for i, energy in enumerate(ENERGIES):
        single = getattr(_cached_patterns(energy, device), name)(*args, outer=shared)
        _close(np.take(asnumpy(result.array), i, axis=axis), single.array, atol=1e-10)
        assert result.radial_sampling == pytest.approx(single.radial_sampling)
