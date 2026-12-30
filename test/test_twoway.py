import warnings

import ase
import ase.build
import numpy as np
import pytest
from scipy.special import erf
from utils import _ACCELERATOR, to_host_array

import abtem
from abtem.core.energy import energy2wavelength
from abtem.multislice import FourierMultislice
from abtem.potentials.iam import PotentialArray
from abtem.twoway import TwoWaySolver, structure_glides, structure_symmetry

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")

# The solver runs on the CPU and on CUDA devices (not on Metal, which has no double
# precision and no complex linear algebra).
cuda = pytest.param(
    "gpu",
    marks=(
        pytest.mark.gpu,
        pytest.mark.skipif(_ACCELERATOR != "gpu", reason="no CUDA device"),
    ),
)


def graphene_atoms(vacuum=6.0):
    atoms = abtem.orthogonalize_cell(ase.build.graphene(a=2.46, vacuum=1.0))
    atoms.center(vacuum=vacuum, axis=2)
    return atoms


def bernal_graphite(layers, spacing=3.35, a=2.46):
    """AB-stacked graphene layers in the orthogonal cell, with 6 Å of vacuum."""
    cell = np.array(
        [
            [a, 0, 0],
            [-a / 2, a * np.sqrt(3) / 2, 0],
            [0, 0, 12.0 + (layers - 1) * spacing],
        ]
    )
    sites = {0: [(1 / 3, 2 / 3), (2 / 3, 1 / 3)], 1: [(2 / 3, 1 / 3), (0.0, 0.0)]}
    positions = [
        np.array([fx, fy, 0.0]) @ cell + [0.0, 0.0, i * spacing]
        for i in range(layers)
        for fx, fy in sites[i % 2]
    ]
    atoms = ase.Atoms(
        f"C{2 * layers}", positions=positions, cell=cell, pbc=[True, True, False]
    )
    atoms = abtem.orthogonalize_cell(atoms)
    atoms.center(vacuum=6.0, axis=2)
    atoms.pbc = [True, True, False]
    return atoms


def strontium_titanate(cells=2, displaced_titanium=(0.0, 0.0, 0.0)):
    a = 3.905
    atoms = ase.Atoms(
        "SrTiO3",
        scaled_positions=[
            [0, 0, 0],
            [0.5, 0.5, 0.5],
            [0.5, 0.5, 0],
            [0.5, 0, 0.5],
            [0, 0.5, 0.5],
        ],
        cell=[a, a, a],
        pbc=True,
    ) * (1, 1, cells)
    atoms.positions[atoms.numbers == 22] += np.array(displaced_titanium)
    atoms.center(vacuum=4.0, axis=2)
    atoms.pbc = [True, True, False]
    return atoms


def flux_weights(shape, extent, energy):
    """kz / k of every beam of an array with this shape and extent, 0 if evanescent."""
    k = 2 * np.pi / energy2wavelength(energy)
    nx, ny = shape
    g2 = (np.fft.fftfreq(nx, extent[0] / nx)[:, None]) ** 2 + (
        np.fft.fftfreq(ny, extent[1] / ny)[None, :]
    ) ** 2
    return np.sqrt(np.maximum(k**2 - 4 * np.pi**2 * g2, 0.0)) / k


def beam_amplitudes(waves):
    return np.fft.fft2(waves.array) / waves.array.size


def test_structure_symmetry_of_graphene():
    # The orthogonal cell holds two primitive cells: one translation, and the twelve
    # operations of the 6mm point group about a hexagon centre.
    origin, operations, translations = structure_symmetry(graphene_atoms())
    assert {name for name, _ in operations} == {
        "rot0",
        "rot60",
        "rot120",
        "rot180",
        "rot240",
        "rot300",
        "mir0",
        "mir30",
        "mir60",
        "mir90",
        "mir120",
        "mir150",
    }
    assert len(translations) == 1
    np.testing.assert_allclose(translations[0], (0.5, 0.5), atol=1e-6)


@pytest.mark.parametrize(
    "displacement, expected",
    [
        ((0.0, 0.0, 0.02), 8),  # along z: the four-fold axis and mirrors stay
        ((0.005, 0.0, 0.0), 2),  # along x: only the mirror normal to x
        ((0.01, 0.007, 0.0), 1),  # in a general direction: only the identity
    ],
)
def test_structure_symmetry_follows_small_displacements(displacement, expected):
    # Oracle: displacing every Ti by a vector lowers the point group to the operations
    # that
    # leave that vector invariant; the point group of a square lattice has 8.
    _, operations, translations = structure_symmetry(
        strontium_titanate(1, displacement), tolerance=1e-4
    )
    assert len(operations) == expected
    assert len(translations) == 0


@pytest.mark.float64
def test_empty_slab_transmits_the_wave_unchanged():
    # Oracle: no potential, no scattering: the transmitted wave has unit amplitude,
    # nothing
    # is reflected, and the phase is the vacuum phase, which the solver removes. The
    # Numerov dispersion over the slab is corrected with the exact discrete relation, so
    # nothing but rounding remains, at any step.
    def phase_error(slice_thickness):
        potential = abtem.Potential(
            ase.Atoms(cell=[2.46, 4.2608, 8.0]),
            gpts=(48, 84),
            slice_thickness=slice_thickness,
        )
        with abtem.config.set({"precision": "float64"}):
            transmitted, reflected = TwoWaySolver(cutoff=1.5).scatter(
                abtem.PlaneWave(energy=1000.0), potential
            )
        np.testing.assert_allclose(np.abs(transmitted.array), 1.0, atol=1e-8)
        np.testing.assert_allclose(reflected.array, 0.0, atol=1e-8)
        return np.abs(np.angle(transmitted.array)).max()

    assert phase_error(0.016) < 1e-9
    assert phase_error(0.008) < 1e-9


@pytest.mark.parametrize("energy", [200.0, 1000.0])
def test_flux_is_conserved(energy):
    # Oracle: without absorption the transmitted and reflected fluxes add up to the
    # incident
    # one; the cutoff is below the aliasing limit of the potential's sampling.
    potential = abtem.Potential(
        graphene_atoms(),
        gpts=(48, 84),
        slice_thickness=0.01,
        projection="finite",
        periodic=True,
    )
    with abtem.config.set({"precision": "float64"}):
        transmitted, reflected = TwoWaySolver(cutoff=3.0).scatter(
            abtem.PlaneWave(energy=energy), potential
        )
    extent = potential.extent
    weights = flux_weights(transmitted.array.shape, extent, energy)
    flux = (np.abs(beam_amplitudes(transmitted)) ** 2 * weights).sum() + (
        np.abs(beam_amplitudes(reflected)) ** 2 * weights
    ).sum()
    assert abs(flux - 1.0) < 1e-4
    # and the reflection is real: evanescent coupling gives several percent at 200 eV
    if energy == 200.0:
        assert (np.abs(beam_amplitudes(reflected)) ** 2 * weights).sum() > 0.02


@pytest.mark.float64
def test_agrees_with_multislice_where_multislice_is_accurate():
    # Oracle: at 20 keV, with slices much thinner than the 0.086 Å wavelength, split-
    # step
    # multislice is accurate and independent of the solver, so the two must agree in
    # amplitude and phase on every strong beam (the phase checks the convention that the
    # vacuum phase is removed).
    energy, cutoff, gpts = 20e3, 1.5, (16, 28)
    with abtem.config.set({"precision": "float64"}):
        potential = abtem.Potential(
            graphene_atoms(vacuum=3.0),
            gpts=gpts,
            slice_thickness=0.0035,
            projection="finite",
            periodic=True,
        ).build(lazy=False)
        transmitted, reflected = TwoWaySolver(cutoff=cutoff).scatter(
            abtem.PlaneWave(energy=energy), potential
        )
        reference = abtem.PlaneWave(energy=energy).multislice(
            potential, algorithm=FourierMultislice(), lazy=False
        )
    a, b = beam_amplitudes(transmitted), beam_amplitudes(reference)
    g = np.hypot(
        np.fft.fftfreq(gpts[0], 2.46 / gpts[0])[:, None],
        np.fft.fftfreq(gpts[1], 4.2608 / gpts[1])[None],
    )
    strong = (np.abs(b) > 1e-3) & (g < cutoff)
    assert strong.sum() > 20
    assert np.abs(a - b)[strong].max() < 5e-4
    assert np.abs(reflected.array).max() < 1e-4


def tilted_beam_geometry(shape, extent, energy, tilt):
    """kz of every beam of a wave stored without the carrier of a beam of this tilt
    [mrad], and the kz of that beam: the stored beam g is the plane wave g + k_t."""
    tangent = np.tan(np.asarray(tilt) / 1e3)
    norm = np.sqrt(1 + np.sum(tangent**2))
    k = 2 * np.pi / energy2wavelength(energy)
    nx, ny = shape
    qx = np.fft.fftfreq(nx, extent[0] / nx)[:, None] + k * tangent[0] / norm / (
        2 * np.pi
    )
    qy = np.fft.fftfreq(ny, extent[1] / ny)[None, :] + k * tangent[1] / norm / (
        2 * np.pi
    )
    kz = np.sqrt(np.maximum(k**2 - 4 * np.pi**2 * (qx**2 + qy**2), 0.0))
    return kz, k / norm


@pytest.mark.float64
def test_a_tilted_empty_slab_transmits_the_wave_unchanged():
    # Oracle: no potential, no scattering, at any direction: the wave, stored without
    # the carrier of its direction, has unit amplitude and zero phase after the slab,
    # and nothing is reflected.
    potential = abtem.Potential(
        ase.Atoms(cell=[2.46, 4.2608, 8.0]), gpts=(48, 84), slice_thickness=0.016
    )
    with abtem.config.set({"precision": "float64"}):
        transmitted, reflected = TwoWaySolver(cutoff=1.5).scatter(
            abtem.PlaneWave(energy=1000.0, tilt=(150.0, -60.0)), potential
        )
    np.testing.assert_allclose(transmitted.array, 1.0, atol=1e-8)
    np.testing.assert_allclose(reflected.array, 0.0, atol=1e-8)
    assert transmitted.base_tilt == (150.0, -60.0)


@pytest.mark.parametrize("tilt", [(80.0, 0.0), (40.0, -60.0)])
def test_flux_is_conserved_for_a_tilted_wave(tilt):
    # Oracle: without absorption the transmitted and reflected fluxes add up to the
    # incident one, at any direction of the incident wave: the flux of a beam is its
    # kz, over that of the incident beam.
    energy = 1000.0
    potential = abtem.Potential(
        graphene_atoms(),
        gpts=(48, 84),
        slice_thickness=0.01,
        projection="finite",
        periodic=True,
    )
    with abtem.config.set({"precision": "float64"}):
        transmitted, reflected = TwoWaySolver(cutoff=2.5).scatter(
            abtem.PlaneWave(energy=energy, tilt=tilt), potential
        )
    kz, incident_kz = tilted_beam_geometry(
        transmitted.array.shape, potential.extent, energy, tilt
    )
    flux = (
        (
            np.abs(beam_amplitudes(transmitted)) ** 2
            + np.abs(beam_amplitudes(reflected)) ** 2
        )
        * kz
    ).sum() / incident_kz
    assert abs(flux - 1.0) < 1e-4


@pytest.mark.float64
def test_agrees_with_multislice_for_a_tilted_wave():
    # Oracle: as without tilt, at 20 keV with slices much thinner than the wavelength
    # the exact-order multislice is accurate: in the frame of the tilted beam (the
    # wave is stored without the carrier of its direction) both give the same
    # amplitudes and phases on the strong beams, which checks the frame and the
    # vacuum phase of the oblique wave.
    energy, cutoff, gpts, tilt = 20e3, 1.4, (16, 28), (30.0, 10.0)
    with abtem.config.set({"precision": "float64"}):
        potential = abtem.Potential(
            graphene_atoms(vacuum=3.0),
            gpts=gpts,
            slice_thickness=0.0035,
            projection="finite",
            periodic=True,
        ).build(lazy=False)
        transmitted, reflected = TwoWaySolver(cutoff=cutoff).scatter(
            abtem.PlaneWave(energy=energy, tilt=tilt), potential
        )
        reference = abtem.PlaneWave(energy=energy, tilt=tilt).multislice(
            potential, algorithm=FourierMultislice(), lazy=False
        )
    a, b = beam_amplitudes(transmitted), beam_amplitudes(reference)
    wavelength = energy2wavelength(energy)
    tangent = np.tan(np.asarray(tilt) / 1e3)
    k_t = tangent / (wavelength * np.sqrt(1 + np.sum(tangent**2)))
    q = np.hypot(
        np.fft.fftfreq(gpts[0], 2.46 / gpts[0])[:, None] + k_t[0],
        np.fft.fftfreq(gpts[1], 4.2608 / gpts[1])[None] + k_t[1],
    )
    strong = (np.abs(b) > 1e-3) & (q < cutoff)
    assert strong.sum() > 15
    assert np.abs(a - b)[strong].max() < 1e-3
    assert np.abs(reflected.array).max() < 1e-4


def single_precision_pair(energy, solver_kwargs=None):
    potential = abtem.Potential(
        graphene_atoms(),
        gpts=(48, 84),
        slice_thickness=0.01,
        projection="finite",
        periodic=True,
    )
    results = {}
    for precision in ("float64", "float32"):
        with abtem.config.set({"precision": "float64"}):
            transmitted, reflected = TwoWaySolver(
                cutoff=3.0, precision=precision, **(solver_kwargs or {})
            ).scatter(abtem.PlaneWave(energy=energy), potential)
        results[precision] = (beam_amplitudes(transmitted), beam_amplitudes(reflected))
    return results


@pytest.mark.parametrize("energy", [200.0, 1000.0])
def test_single_precision_is_accurate_to_1e_3_on_the_strong_beams(energy):
    # Oracle: the double precision solution. The evanescent beams make the blocks
    # ill-conditioned, but the error stays about 1e-4 relative on the strong beams
    # and 1e-5 absolute on the reflected wave, and it is not zero (a single precision
    # solve was done).
    results = single_precision_pair(energy)
    t64, r64 = results["float64"]
    t32, r32 = results["float32"]
    strong = np.abs(t64) > 1e-3
    relative = np.abs((t32 - t64)[strong] / t64[strong]).max()
    assert 1e-9 < relative < 1e-3
    assert np.abs(r32 - r64).max() < 1e-4


def test_the_precision_follows_the_configuration_by_default():
    # Oracle: the explicit precisions. The default follows abtem.config["precision"]
    # (single precision gives the single precision result, not the double one), and
    # the dtype of the waves follows it too.
    potential = abtem.Potential(
        graphene_atoms(),
        gpts=(48, 84),
        slice_thickness=0.01,
        projection="finite",
        periodic=True,
    )
    arrays = {}
    for configured in ("float32", "float64"):
        with abtem.config.set({"precision": configured}):
            transmitted, _ = TwoWaySolver(cutoff=3.0).scatter(
                abtem.PlaneWave(energy=1000.0), potential
            )
        assert transmitted.array.dtype == (
            np.complex64 if configured == "float32" else np.complex128
        )
        arrays[configured] = beam_amplitudes(transmitted)
    explicit = single_precision_pair(1000.0)
    np.testing.assert_allclose(arrays["float64"], explicit["float64"][0], atol=1e-12)
    # (the potential of the single precision configuration is itself single precision)
    np.testing.assert_allclose(arrays["float32"], explicit["float32"][0], atol=5e-5)
    assert np.abs(arrays["float32"] - arrays["float64"]).max() > 1e-9


@pytest.mark.parametrize("device", [cuda, "cpu"])
@pytest.mark.parametrize("tilt", [(0.0, 0.0), (60.0, -20.0)])
def test_the_device_gives_the_waves_of_the_cpu(device, tilt):
    # Oracle: the CPU result in double precision, to rounding (the CUDA case is skipped
    # without a CUDA device).
    kwargs = dict(
        gpts=(48, 84), slice_thickness=0.01, projection="finite", periodic=True
    )
    with abtem.config.set({"precision": "float64"}):
        reference = TwoWaySolver(cutoff=2.0).scatter(
            abtem.PlaneWave(energy=1000.0, tilt=tilt),
            abtem.Potential(graphene_atoms(), **kwargs),
        )
        result = TwoWaySolver(cutoff=2.0).scatter(
            abtem.PlaneWave(energy=1000.0, tilt=tilt, device=device),
            abtem.Potential(graphene_atoms(), device=device, **kwargs),
        )
    for a, b in zip(result, reference):
        host = np.asarray(to_host_array(a))
        np.testing.assert_allclose(
            np.fft.fft2(host) / host.size, beam_amplitudes(b), atol=1e-9
        )


@pytest.mark.parametrize("tilt", [(60.0, 0.0), (0.0, -45.0), (50.0, 30.0)])
def test_the_symmetry_of_a_tilted_wave_gives_the_waves_of_the_full_basis(tilt):
    # Oracle: the full beam basis. A wave tilted along a mirror axis of the lattice
    # keeps the mirror, a wave in a general direction only the translations; either
    # way the reduced basis must reproduce the amplitudes and phases of the full one.
    potential = abtem.Potential(
        graphene_atoms(),
        gpts=(48, 84),
        slice_thickness=0.01,
        projection="finite",
        periodic=True,
    )
    amplitudes = {}
    for symmetry in (True, False):
        with abtem.config.set({"precision": "float64"}):
            transmitted, reflected = TwoWaySolver(
                cutoff=2.5, symmetry=symmetry
            ).scatter(abtem.PlaneWave(energy=1000.0, tilt=tilt), potential)
        amplitudes[symmetry] = (
            beam_amplitudes(transmitted),
            beam_amplitudes(reflected),
        )
    for reduced, full in zip(amplitudes[True], amplitudes[False]):
        np.testing.assert_allclose(reduced, full, atol=2e-6)


@pytest.mark.float64
@pytest.mark.parametrize("energy", [200.0, 1000.0])
def test_the_incident_beam_at_a_bragg_tilt(energy):
    # Oracle: an empty slab transmits the incident beam, which is g = 0 of the stored
    # wave. At the Bragg tilt k_t = -g / 2 the beam g has the same longitudinal wave
    # number, and at some of these tilts, by rounding, it was taken for the incident
    # one.
    extent = np.diag(graphene_atoms().cell)[:2]
    potential = PotentialArray(
        np.zeros((4, 24, 42)), slice_thickness=[0.005] * 4, extent=tuple(extent)
    )
    with abtem.config.set({"precision": "float64"}):
        for g in np.ndindex(9, 9):
            direction = -0.5 * (np.array(g) - 4) / extent * energy2wavelength(energy)
            if np.linalg.norm(direction) > 0.6:
                continue
            tangent = direction / np.sqrt(1.0 - direction @ direction)
            transmitted, reflected = TwoWaySolver(cutoff=1.6).scatter(
                abtem.PlaneWave(energy=energy, tilt=tuple(np.arctan(tangent) * 1e3)),
                potential,
            )
            np.testing.assert_allclose(transmitted.array, 1.0, atol=1e-8)
            np.testing.assert_allclose(reflected.array, 0.0, atol=1e-8)


def test_the_solver_refuses_a_tilt_beyond_the_cutoff():
    potential = PotentialArray(
        np.zeros((4, 24, 42)), slice_thickness=[0.005] * 4, extent=(2.46, 4.26)
    )
    with pytest.raises(ValueError, match="outside the cutoff"):
        TwoWaySolver(cutoff=1.0).scatter(
            abtem.PlaneWave(energy=1000.0, tilt=(500.0, 0.0)), potential
        )


@pytest.mark.float64
def test_an_ensemble_of_tilts_is_the_tilts_one_by_one():
    # Oracle: each member of the ensemble is the solution of that tilt alone; the
    # axes of the ensemble keep their order and their metadata.
    tilts_x, tilts_y = [0.0, 40.0, 80.0], [0.0, 25.0]
    potential = abtem.Potential(
        graphene_atoms(),
        gpts=(48, 84),
        slice_thickness=0.01,
        projection="finite",
        periodic=True,
    )
    solver = TwoWaySolver(cutoff=1.5)
    with abtem.config.set({"precision": "float64"}):
        transmitted, reflected = solver.scatter(
            abtem.PlaneWave(energy=1000.0, tilt=(tilts_x, tilts_y)), potential
        )
        assert transmitted.shape == (3, 2, 48, 84)
        assert reflected.shape == (3, 2, 48, 84)
        assert len(transmitted.ensemble_axes_metadata) == 2
        for i, tx in enumerate(tilts_x):
            for j, ty in enumerate(tilts_y):
                single_t, single_r = solver.scatter(
                    abtem.PlaneWave(energy=1000.0, tilt=(tx, ty)), potential
                )
                np.testing.assert_allclose(
                    transmitted.array[i, j], single_t.array, atol=1e-9
                )
                np.testing.assert_allclose(
                    reflected.array[i, j], single_r.array, atol=1e-9
                )


def glide_slab():
    """A slab of the plane group pmg: two atoms, related by a mirror along y with a
    translation of half the cell along y (a glide), placed on the grid of the potential
    so that the sampled potential has the symmetry exactly."""
    a, b, nx, ny = 5.0, 6.0, 48, 64
    x0, y0 = 9 * a / nx, 13 * b / ny
    atoms = ase.Atoms(
        "Si2",
        positions=[[x0, y0, 4.0], [(-x0) % a, y0 + b / 2, 4.0]],
        cell=[a, b, 8.0],
        pbc=[True, True, False],
    )
    return atoms, (nx, ny)


def test_structure_glides_finds_the_glide_that_the_point_operations_miss():
    atoms, _ = glide_slab()
    origin, operations, translations = structure_symmetry(atoms)
    glides = structure_glides(atoms, origin, operations, translations)
    assert {name for name, _, _ in glides} == {"mir90", "rot180"}
    for _, matrix, translation in glides:
        # a half period along y, whatever the origin: the translation, taken in the
        # frame of the glide, moves the atoms by (0, b / 2) modulo the lattice
        moved = (atoms.positions[:, :2] - origin) @ matrix.T + origin + translation
        difference = moved[:, None, :] - atoms.positions[None, :, :2]
        difference -= np.round(difference / [5.0, 6.0]) * [5.0, 6.0]
        assert (np.linalg.norm(difference, axis=-1).min(axis=1) < 1e-6).all()


def test_symmorphic_structures_have_no_glides():
    # Oracle: graphene and SrTiO3 (symmorphic): every operation of the point group is
    # found about the origin.
    for atoms in (graphene_atoms(), strontium_titanate(2)):
        origin, operations, translations = structure_symmetry(atoms)
        assert structure_glides(atoms, origin, operations, translations) == []


@pytest.mark.parametrize("tilt", [(0.0, 0.0), (0.0, 60.0), (45.0, 0.0)])
def test_the_glide_gives_the_waves_of_the_full_basis_and_the_systematic_absences(tilt):
    # Oracle: the full beam basis. The reduced basis (a glide gives orbits with fixed
    # phases, and none at all where the beams are absent) reproduces the amplitudes
    # and phases of the full one, with and without a tilt along the mirror, and the
    # beams (0, odd) that the glide extinguishes are zero in the full solution.
    atoms, gpts = glide_slab()
    potential = abtem.Potential(
        atoms, gpts=gpts, slice_thickness=0.02, projection="finite", periodic=True
    )
    amplitudes = {}
    for symmetry in (True, False):
        with abtem.config.set({"precision": "float64"}):
            transmitted, reflected = TwoWaySolver(
                cutoff=2.0, symmetry=symmetry
            ).scatter(abtem.PlaneWave(energy=1000.0, tilt=tilt), potential)
        amplitudes[symmetry] = (
            beam_amplitudes(transmitted),
            beam_amplitudes(reflected),
        )
    for reduced, full in zip(amplitudes[True], amplitudes[False]):
        np.testing.assert_allclose(reduced, full, atol=1e-10)
    if tilt[0] == 0.0:
        absent = amplitudes[False][0][0, 1::2]
        assert np.abs(absent[: gpts[1] // 2 // 2]).max() < 1e-10


@pytest.mark.float64
def test_an_ensemble_of_energies_and_tilts_is_the_members_one_by_one():
    # Oracle: each member is the solution of its energy and tilt alone, in the order of
    # the axes of the ensemble (here the tilts first, then the energies).
    tilts, energies = [0.0, 40.0], [500.0, 1000.0]
    potential = abtem.Potential(
        graphene_atoms(),
        gpts=(48, 84),
        slice_thickness=0.01,
        projection="finite",
        periodic=True,
    )
    solver = TwoWaySolver(cutoff=1.5)
    with abtem.config.set({"precision": "float64"}):
        transmitted, reflected = solver.scatter(
            abtem.PlaneWave(energy=energies, tilt=(tilts, 0.0)), potential
        )
        assert transmitted.shape == (2, 2, 48, 84)
        for i, tilt in enumerate(tilts):
            for j, energy in enumerate(energies):
                single_t, single_r = solver.scatter(
                    abtem.PlaneWave(energy=energy, tilt=(tilt, 0.0)), potential
                )
                np.testing.assert_allclose(
                    transmitted.array[i, j], single_t.array, atol=1e-9
                )
                np.testing.assert_allclose(
                    reflected.array[i, j], single_r.array, atol=1e-9
                )
        # the energy matters: the members differ
        assert np.abs(transmitted.array[0, 0] - transmitted.array[0, 1]).max() > 1e-3


def test_an_ensemble_of_energies_follows_the_wavelength():
    # Oracle: the reflection of graphene falls with the energy, 7 % at 200 eV and less
    # than 1 % at 1 keV, and the flux of every member is conserved.
    potential = abtem.Potential(
        graphene_atoms(),
        gpts=(48, 84),
        slice_thickness=0.01,
        projection="finite",
        periodic=True,
    )
    energies = [200.0, 1000.0]
    with abtem.config.set({"precision": "float64"}):
        transmitted, reflected = TwoWaySolver(cutoff=3.0).scatter(
            abtem.PlaneWave(energy=energies), potential
        )
    reflections = []
    for index, energy in enumerate(energies):
        weights = flux_weights(transmitted.array.shape[-2:], potential.extent, energy)
        r = (np.abs(beam_amplitudes(reflected[index])) ** 2 * weights).sum()
        t = (np.abs(beam_amplitudes(transmitted[index])) ** 2 * weights).sum()
        assert abs(r + t - 1.0) < 1e-4
        reflections.append(r)
    assert reflections[0] > 0.02 and reflections[1] < 0.01


def test_symmetry_reduction_gives_the_same_waves_as_the_full_basis():
    # Oracle: the full beam basis. The reduced basis must reproduce its amplitudes,
    # including phase, on every beam.
    potential = abtem.Potential(
        strontium_titanate(2),
        gpts=(30, 30),
        slice_thickness=0.015,
        projection="finite",
        periodic=True,
    )
    with abtem.config.set({"precision": "float64"}):
        reduced = TwoWaySolver(cutoff=1.5, symmetry=True).scatter(
            abtem.PlaneWave(energy=1000.0), potential
        )
        full = TwoWaySolver(cutoff=1.5, symmetry=False).scatter(
            abtem.PlaneWave(energy=1000.0), potential
        )
    for waves_reduced, waves_full in zip(reduced, full):
        np.testing.assert_allclose(waves_reduced.array, waves_full.array, atol=1e-8)
    assert np.abs(full[0].array - 1).max() > 0.05  # a nontrivial wave


def test_a_built_potential_gives_the_same_waves_as_the_potential():
    # A built PotentialArray carries no atoms, so it is solved in the full beam basis;
    # the
    # symmetry-reduced solution of the potential differs by the asymmetry of the sampled
    # potential, about 1e-4 for graphene on a rectangular grid.
    potential = abtem.Potential(
        graphene_atoms(),
        gpts=(48, 84),
        slice_thickness=0.015,
        projection="finite",
        periodic=True,
    )
    solver = TwoWaySolver(cutoff=1.5)
    from_potential = solver.scatter(abtem.PlaneWave(energy=1000.0), potential)
    from_built = solver.scatter(
        abtem.PlaneWave(energy=1000.0), potential.build(lazy=False)
    )
    for a, b in zip(from_potential, from_built):
        np.testing.assert_allclose(a.array, b.array, atol=1e-4)


def assert_reduced_basis_gives_the_full_solution(potential, cutoff, tolerance):
    wave = abtem.PlaneWave(energy=1000.0)
    reduced = TwoWaySolver(cutoff=cutoff).scatter(wave, potential)
    full = TwoWaySolver(cutoff=cutoff, symmetry=False).scatter(wave, potential)
    for a, b in zip(reduced, full):
        np.testing.assert_allclose(a.array, b.array, atol=tolerance)
    assert np.abs(full[0].array - full[0].array.mean()).max() > 0.05


@pytest.mark.float64
@pytest.mark.parametrize(
    "transform",
    [{"plane": "xz"}, {"plane": "yz"}, {"origin": (0.3, 0.5, 0.0)}],
    ids=["xz", "yz", "origin"],
)
def test_the_symmetry_is_that_of_the_transformed_atoms(transform):
    # Oracle: the full basis. The potential rotates and shifts the atoms, so their
    # symmetry has to be found after that: the one of the atoms as they were given
    # gave waves that were wrong by 0.5 to 1.
    atoms = ase.Atoms(
        "CCO",
        positions=[(0.6, 1.5, 1.0), (2.4, 1.5, 1.0), (1.5, 1.5, 2.2)],
        cell=(3.0, 3.0, 3.0),
        pbc=True,
    )
    with abtem.config.set({"precision": "float64"}):
        potential = abtem.Potential(
            atoms, gpts=30, slice_thickness=0.02, projection="finite", **transform
        )
        assert_reduced_basis_gives_the_full_solution(potential, 1.5, 1e-9)


@pytest.mark.float64
@pytest.mark.parametrize(
    "repetitions, gpts, tolerance",
    [((1, 2, 1), (48, 84), 1e-4), ((3, 1, 1), (72, 120), 1e-2)],
)
def test_the_symmetry_of_a_hexagonal_supercell(repetitions, gpts, tolerance):
    # Oracle: the full basis. The potential makes the hexagonal cell orthogonal, and the
    # translations are fractions of that cell, not of the hexagonal one (which gave an
    # error of 0.5). The tolerance is the asymmetry of the sampled potential.
    atoms = ase.build.graphene(a=2.46, vacuum=1.5) * repetitions
    atoms.pbc = True
    with abtem.config.set({"precision": "float64"}):
        potential = abtem.Potential(
            atoms, gpts=gpts, slice_thickness=0.02, projection="finite"
        )
        assert_reduced_basis_gives_the_full_solution(potential, 1.2, tolerance)


@pytest.mark.float64
def test_the_reflection_converges_with_the_fourth_power_of_the_step():
    # The slices hold the averages of a smooth potential, as those of abTEM do. The
    # error of the reflected wave falls 16-fold when the step is halved; it fell 4-fold
    # when the averages were taken for the values at the slice centres.
    length, width, gpts = 4.0, 0.25, 16
    x = np.arange(gpts) * 3.0 / gpts
    profile = np.exp(-((x[:, None] - 1.5) ** 2 + (x[None] - 1.5) ** 2) / 2 / width**2)

    def reflected(count):
        edges = np.linspace(0.0, length, count + 1) - length / 2
        cumulative = [erf(edge / width / np.sqrt(2)) for edge in edges]
        integrals = 900.0 * width * np.sqrt(np.pi / 2) * np.diff(cumulative)
        potential = PotentialArray(
            integrals[:, None, None] * profile,
            slice_thickness=[length / count] * count,
            extent=3.0,
        )
        return TwoWaySolver(cutoff=1.0).scatter(
            abtem.PlaneWave(energy=200.0), potential
        )[1]

    with abtem.config.set({"precision": "float64"}):
        coarse, fine, reference = (reflected(n).array for n in (100, 200, 800))
    ratio = np.abs(coarse - reference).max() / np.abs(fine - reference).max()
    assert 12 < ratio < 20


@pytest.mark.parametrize(
    "arguments, error, match",
    [
        ({"projection": "infinite"}, ValueError, "projection='finite'"),
        ({"exit_planes": 10}, NotImplementedError, "exit_planes"),
    ],
)
def test_the_solver_refuses_potentials_it_would_get_wrong(arguments, error, match):
    arguments = {"projection": "finite", **arguments}
    potential = abtem.Potential(
        graphene_atoms(vacuum=1.5), gpts=(24, 42), slice_thickness=0.02, **arguments
    )
    with pytest.raises(error, match=match):
        TwoWaySolver(cutoff=1.5).scatter(abtem.PlaneWave(energy=1000.0), potential)


def test_the_solver_refuses_a_normalized_wave():
    potential = abtem.Potential(
        graphene_atoms(vacuum=1.5),
        gpts=(24, 42),
        slice_thickness=0.02,
        projection="finite",
    )
    with pytest.raises(NotImplementedError, match="normalize"):
        TwoWaySolver(cutoff=1.5).scatter(
            abtem.PlaneWave(energy=1000.0, normalize=True), potential
        )


def test_the_default_cutoff_follows_the_energy():
    # Oracle: the converged cutoff is twice 1 / wavelength, not below 4.5 1/Å (the beams
    # of low energies are evanescent far beyond 1 / wavelength); a given cutoff stays.
    solver = TwoWaySolver()
    assert solver._cutoff_for(100.0) == 4.5
    assert solver._cutoff_for(1000.0) == pytest.approx(2 / energy2wavelength(1000.0))
    assert solver._cutoff_for(30e3) == pytest.approx(2 / energy2wavelength(30e3))
    assert TwoWaySolver(cutoff=3.0)._cutoff_for(30e3) == 3.0


def test_the_default_cutoff_gives_the_solution_of_that_cutoff():
    # Oracle: at 100 eV the default is the floor of 4.5 1/Å, so the solution equals the
    # one with that cutoff given.
    potential = abtem.Potential(
        graphene_atoms(), gpts=(48, 84), slice_thickness=0.01, projection="finite"
    )
    wave = abtem.PlaneWave(energy=100.0)
    default = TwoWaySolver().scatter(wave, potential)
    given = TwoWaySolver(cutoff=4.5).scatter(wave, potential)
    for a, b in zip(default, given):
        np.testing.assert_array_equal(a.array, b.array)


def test_a_potential_too_coarse_for_the_default_cutoff_says_so():
    # At 1 keV the default cutoff is 5.15 1/Å, which needs a sampling of 0.0485 Å.
    coarse = abtem.Potential(
        graphene_atoms(), gpts=(48, 84), slice_thickness=0.01, projection="finite"
    )
    with pytest.raises(ValueError, match="the default for this energy"):
        TwoWaySolver().scatter(abtem.PlaneWave(energy=1000.0), coarse)


def test_the_solver_refuses_unsupported_input():
    coarse = abtem.Potential(
        graphene_atoms(), gpts=(24, 42), slice_thickness=0.01, projection="finite"
    )
    with pytest.raises(ValueError, match="sampled too coarsely"):
        TwoWaySolver(cutoff=4.5).scatter(abtem.PlaneWave(energy=1000.0), coarse)

    with pytest.raises(ValueError, match="too thick for the Numerov step"):
        TwoWaySolver(cutoff=2.0).scatter(
            abtem.PlaneWave(energy=200e3),
            abtem.Potential(
                graphene_atoms(),
                gpts=(24, 42),
                slice_thickness=0.02,
                projection="finite",
            ),
        )

    uneven = abtem.Potential(
        graphene_atoms(),
        gpts=(48, 84),
        slice_thickness=[4.0, 8.0],
        projection="finite",
    )
    with pytest.raises(ValueError, match="equal thickness"):
        TwoWaySolver(cutoff=1.0).scatter(abtem.PlaneWave(energy=1000.0), uneven)

    with pytest.raises(ValueError, match="cutoff"):
        TwoWaySolver(cutoff=0.0)

    with pytest.raises(ValueError, match="precision"):
        TwoWaySolver(precision="float16")


def spglib_inplane_symmetry(atoms, symprec=1e-4):
    """(in-plane point operations, translations) that spglib finds for the slab.

    spglib sees the lattice it is given: for a supercell it only finds the operations
    that map that lattice onto itself, and a space group lists operations about any
    origin only through their translations. So it is the reference for lattices aligned
    with the cell, and a lower bound on the point operations otherwise.
    """
    spglib = pytest.importorskip("spglib")
    cell = (atoms.cell.array, atoms.get_scaled_positions(wrap=True), atoms.numbers)
    with warnings.catch_warnings():
        # spglib warns about its own internal error handling
        warnings.simplefilter("ignore", DeprecationWarning)
        symmetry = spglib.get_symmetry(cell, symprec=symprec)
    lattice = atoms.cell.array
    in_plane = []
    for rotation, translation in zip(symmetry["rotations"], symmetry["translations"]):
        cartesian = lattice.T @ rotation @ np.linalg.inv(lattice.T)
        keeps_z = (
            abs(cartesian[2, 2] - 1) < 1e-8
            and np.abs(cartesian[2, :2]).max() < 1e-8
            and np.abs(cartesian[:2, 2]).max() < 1e-8
            and abs(translation[2] - np.round(translation[2])) < 1e-6
        )
        if keeps_z:
            in_plane.append((cartesian[:2, :2], translation[:2]))
    pure = [
        t
        for matrix, t in in_plane
        if np.allclose(matrix, np.eye(2)) and np.abs(t - np.round(t)).max() > 1e-6
    ]
    return len(in_plane) // (1 + len(pure)), len(pure)


@pytest.mark.parametrize(
    "displacement",
    [(0.0, 0.0, 0.0), (0.0, 0.0, 0.02), (0.005, 0.0, 0.0), (0.01, 0.007, 0.0)],
)
def test_structure_symmetry_agrees_with_spglib_on_a_square_lattice(displacement):
    # Oracle: spglib, an independent implementation, on a lattice the cell aligns with.
    atoms = strontium_titanate(2, displacement)
    _, operations, translations = structure_symmetry(atoms)
    order, number_of_translations = spglib_inplane_symmetry(atoms)
    assert len(operations) == order
    assert len(translations) == number_of_translations


@pytest.mark.parametrize("layers", [1, 4])
def test_structure_symmetry_finds_what_spglib_finds_in_a_hexagonal_supercell(layers):
    # spglib is bound to the rectangular supercell lattice, so it finds a subgroup of
    # the hexagonal point group; the translation of the centred cell is the same.
    atoms = graphene_atoms() if layers == 1 else bernal_graphite(layers)
    _, operations, translations = structure_symmetry(atoms)
    order, number_of_translations = spglib_inplane_symmetry(atoms)
    assert len(operations) % order == 0 and len(operations) > order
    assert len(translations) == number_of_translations
