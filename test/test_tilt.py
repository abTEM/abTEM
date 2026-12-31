import numpy as np
import pytest
from ase import Atoms

import abtem
from abtem import Potential
from abtem.multislice import FourierMultislice, RealSpaceMultislice
from abtem.waves import PlaneWave
from utils import si_cubic_atoms


def test_tilt():
    planewave1 = PlaneWave(energy=80e3, tilt=([100], 0), extent=10, gpts=64)
    planewave2 = PlaneWave(energy=80e3, tilt=([100, 0], [0, 0]), extent=10, gpts=64)
    planewave3 = PlaneWave(energy=80e3, tilt=(100, 0), extent=10, gpts=64)
    tilt = np.array([[100.0, 0.0], [0.0, 0.0]])
    planewave4 = PlaneWave(energy=80e3, tilt=tilt, extent=10, gpts=64)

    atoms = si_cubic_atoms()

    potential = Potential(
        atoms,
        sampling=0.1,
        slice_thickness=atoms.cell[2, 2] / 2,
    )

    wave1 = planewave1.multislice(potential).compute()
    wave2 = planewave2.multislice(potential).compute()
    wave3 = planewave3.multislice(potential).compute()
    wave4 = planewave4.multislice(potential).compute()

    assert wave1.shape[0] == 1
    assert wave2.shape[:2] == (2, 2)
    assert wave3.shape[:-2] == ()
    assert wave4.shape[:-2] == (2,)
    assert wave1.metadata["base_tilt_x"] == 0.0
    assert wave2.metadata["base_tilt_x"] == 0.0
    assert wave3.metadata["base_tilt_x"] == 100.0
    assert wave4.metadata["base_tilt_x"] == 0.0
    assert wave1[0].metadata["base_tilt_x"] == 100.0
    assert wave2[0, 0].metadata["base_tilt_x"] == 100.0
    assert wave2[0, 0].metadata["base_tilt_y"] == 0.0
    assert wave4[0].metadata["base_tilt_x"] == 100.0
    assert wave4[0].metadata["base_tilt_y"] == 0.0
    assert wave1[0] == wave3
    assert wave1[0] == wave2[0, 0] == wave2[0, 1]
    assert wave4[0] == wave3


@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize("energy", [100e3, [80e3, 100e3]])
def test_probe_with_tilts_and_defoci_equals_the_single_probes(energy, lazy):
    """The tilt and the aberration axis were swapped, so member (i, j) had tilt j and
    defocus i, and unequal numbers of them raised."""
    tilts, defoci = np.array([[8.0, 0.0], [0.0, -6.0]]), [-60.0, 0.0, 150.0]
    kwargs = dict(energy=energy, semiangle_cutoff=20, extent=(6, 5), gpts=(32, 30))
    waves = abtem.Probe(tilt=tilts, defocus=defoci, **kwargs)
    waves = waves.build((1.0, 2.0), lazy=lazy).compute()

    for i, j in np.ndindex(2, 3):
        single = abtem.Probe(tilt=tuple(tilts[i]), defocus=defoci[j], **kwargs)
        single = single.build((1.0, 2.0), lazy=False)
        np.testing.assert_allclose(
            waves.array[i, j], np.squeeze(single.array), atol=1e-5
        )


@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize(
    "algorithm",
    [FourierMultislice(order=1), FourierMultislice(order=2), RealSpaceMultislice()],
    ids=["order1", "order2", "realspace"],
)
def test_tilt_axis_behind_another_axis(algorithm, lazy):
    """The paraxial orders and the real-space algorithm put the tilts on the wrong
    axis when the waves had another one before it."""
    atoms = Atoms("Au", positions=[(2, 3, 2)], cell=(5, 6, 4), pbc=True)
    potential = abtem.Potential(atoms, gpts=(32, 40), slice_thickness=2.0)
    tilts = np.array([[8.0, -6.0], [-12.0, 1.0]])
    defoci = [0.0, 50.0, 100.0]

    def exit_waves(tilt, defocus, lazy):
        probe = abtem.Probe(energy=1e5, semiangle_cutoff=20, tilt=tilt)
        probe.grid.match(potential)
        waves = probe.build((1.0, 2.0), lazy=lazy)
        waves = waves.apply_ctf(abtem.CTF(defocus=defocus))
        return waves.multislice(potential, algorithm=algorithm).compute()

    waves = exit_waves(tilts, defoci, lazy)
    assert waves.array.shape[:2] == (3, 2)
    for i, j in np.ndindex(3, 2):
        single = exit_waves(tuple(tilts[j]), defoci[i], False)
        np.testing.assert_allclose(waves.array[i, j], single.array, atol=2e-5)
