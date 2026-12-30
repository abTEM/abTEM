"""End-to-end integration test for parity_projection: real (tiny) graphene
multislice through EnergyResolvedAtomsEnsemble -> Potential -> multislice ->
phonon_loss_diffraction_patterns (issue #373).

Deliberately small/fast (a handful of atoms and configs) -- this checks the
plumbing end-to-end and the exact identities the channels must satisfy, not
statistics; see the issue for the physics validation on a realistic cell.
"""

import dask.array as da
import numpy as np
import pytest
from ase.build import bulk, graphene, mx2
from utils import _METAL_KERNELS, _NO_KERNELS_REASON, gpu

import abtem
from abtem.core.axes import PhononParityAxis
from abtem.core.backend import asnumpy
from abtem.inelastic.phonons import EnergyResolvedAtomsEnsemble
from abtem.measurements import phonon_loss_diffraction_patterns


@pytest.fixture
def equilibrium():
    return graphene(a=2.46, size=(2, 2, 1), vacuum=1.0)


def _make_snapshots(equilibrium, n_energies, n_configs, seed=0, scale=0.05):
    rng = np.random.default_rng(seed)
    snapshots = []
    for _ in range(n_energies):
        group = []
        for _ in range(n_configs):
            atoms = equilibrium.copy()
            atoms.positions[:, 0] += rng.normal(scale=scale, size=len(atoms))
            group.append(atoms)
        snapshots.append(group)
    return snapshots


def _twin(atoms, equilibrium):
    twin = atoms.copy()
    twin.positions = 2 * equilibrium.positions - atoms.positions
    return twin


def _run(equilibrium, snapshots, energies, lazy=False, **ensemble_kwargs):
    ensemble = EnergyResolvedAtomsEnsemble(snapshots, energies, **ensemble_kwargs)
    potential = abtem.Potential(
        ensemble, sampling=0.1, slice_thickness=equilibrium.cell[2, 2]
    )
    return abtem.PlaneWave(energy=100e3).multislice(potential, lazy=lazy)


def test_branches_match_independent_direct_multislice(equilibrium):
    snapshots = _make_snapshots(equilibrium, n_energies=1, n_configs=1)
    exit_waves = _run(
        equilibrium, snapshots, [0.02],
        equilibrium_atoms=equilibrium, parity_projection=True,
    )

    # On the grid of the ensemble: a single configuration would get a commensurate one.
    potential_kwargs = dict(
        gpts=exit_waves.gpts, slice_thickness=equilibrium.cell[2, 2]
    )

    # real branch must equal an independent multislice run on the same
    # displaced atoms
    real_atoms = snapshots[0][0]
    real_ref = abtem.PlaneWave(energy=100e3).multislice(
        abtem.Potential(real_atoms, **potential_kwargs), lazy=False
    )
    np.testing.assert_allclose(
        exit_waves.array[(0, 0, 0)], real_ref.array, atol=1e-10
    )

    # twin branch must equal an independent multislice run on the
    # displacement-reversed atoms
    twin_ref = abtem.PlaneWave(energy=100e3).multislice(
        abtem.Potential(_twin(real_atoms, equilibrium), **potential_kwargs),
        lazy=False,
    )
    np.testing.assert_allclose(
        exit_waves.array[(1, 0, 0)], twin_ref.array, atol=1e-10
    )


def test_all_equals_ordinary_tds_over_full_parity_set(equilibrium):
    """Exact identity (not a statistical one): for the symmetric set of
    2N configurations {+u_j, -u_j}, the ordinary total-minus-elastic (diffuse)
    estimator equals one + multi, because the odd part of the mean wave and
    the odd-even cross term in the intensity cancel pairwise. So the "all"
    slot must match a plain (non-parity) run on the real *and* twin
    snapshots to round-off. Run in float64 so the plain estimator's own
    Bragg-position cancellation does not limit the comparison."""
    snapshots = _make_snapshots(equilibrium, n_energies=2, n_configs=4, scale=0.08)
    energies = [0.02, 0.05]
    with abtem.config.set({"precision": "float64"}):
        exit_waves = _run(
            equilibrium, snapshots, energies,
            equilibrium_atoms=equilibrium, parity_projection=True,
        )
        dp = phonon_loss_diffraction_patterns(exit_waves)

        full_set = [
            group + [_twin(atoms, equilibrium) for atoms in group]
            for group in snapshots
        ]
        exit_waves_full = _run(equilibrium, full_set, energies, ensemble_mean=False)
        dp_full = phonon_loss_diffraction_patterns(exit_waves_full, components="diffuse")

    assert dp.array.shape[0] == 3  # all, one, multi
    assert dp_full.array.shape == dp.array.shape[1:]
    assert np.all(np.isfinite(dp.array)) and np.all(np.isfinite(dp_full.array))
    scale = np.abs(dp.array[1]).max()
    np.testing.assert_allclose(dp.array[0], dp_full.array, atol=1e-9 * scale, rtol=0)
    np.testing.assert_allclose(
        dp.array[0], dp.array[1] + dp.array[2], atol=1e-12 * scale, rtol=0
    )


def test_multi_channel_float32_matches_float64(equilibrium):
    """The multi-phonon channel is a variance whose Bragg-position
    cancellation single precision cannot resolve; it is therefore evaluated
    in complex128 internally regardless of the configured precision. A
    float32 session must reproduce the float64 result closely, and its "one"
    (a plain mean of |.|**2) and "multi" (a variance) channels can never go
    negative beyond rounding."""
    snapshots = _make_snapshots(equilibrium, n_energies=1, n_configs=4, scale=0.08)
    results = {}
    for precision in ("float64", "float32"):
        with abtem.config.set({"precision": precision}):
            exit_waves = _run(
                equilibrium, snapshots, [0.02],
                equilibrium_atoms=equilibrium, parity_projection=True,
            )
            results[precision] = np.asarray(
                phonon_loss_diffraction_patterns(exit_waves).array, dtype=np.float64
            )

    assert np.all(np.isfinite(results["float32"]))
    tiny = 1e-6 * np.abs(results["float32"][1:]).max()
    assert np.all(results["float32"][1:] >= -tiny)

    scale = results["float64"][1].max()
    for slot in range(3):
        np.testing.assert_allclose(
            results["float32"][slot], results["float64"][slot],
            atol=1e-4 * scale, rtol=0,
        )


@pytest.mark.parametrize("device", ["cpu", gpu])
def test_lazy_pipeline_matches_eager(equilibrium, device):
    """Lazy and eager runs agree, and the eager exit waves carry a parity axis
    of exactly ("real", "twin") -- no static/equilibrium wave is attached.

    Parametrized over the device because the lazy path reaches the channels
    through dask's own dtype bookkeeping rather than the eager arrays, and the
    complex128 upcast of the multi channel has to survive that on the
    accelerator too, not only on the host."""
    overrides = {"device": device}
    if _metal_needs_emulated_float64(device):
        overrides["precision"] = "float64"
    snapshots = _make_snapshots(equilibrium, n_energies=2, n_configs=3)
    kwargs = dict(equilibrium_atoms=equilibrium, parity_projection=True)

    with abtem.config.set(overrides):
        exit_waves_lazy = _run(
            equilibrium, snapshots, [0.02, 0.05], lazy=True, **kwargs
        )
        exit_waves = _run(equilibrium, snapshots, [0.02, 0.05], lazy=False, **kwargs)

        parity_axis = next(
            ax
            for ax in exit_waves.ensemble_axes_metadata
            if isinstance(ax, PhononParityAxis)
        )
        assert parity_axis.values == ("real", "twin")
        assert exit_waves.array.shape[0] == 2
        assert not hasattr(exit_waves, "static_exit_wave")

        assert isinstance(exit_waves_lazy.array, da.core.Array)
        dp_lazy = phonon_loss_diffraction_patterns(exit_waves_lazy)
        assert isinstance(dp_lazy.array, da.core.Array)

        dp = phonon_loss_diffraction_patterns(exit_waves)
        lazy_result = asnumpy(dp_lazy.array.compute())
        eager_result = asnumpy(dp.array)

    np.testing.assert_allclose(
        lazy_result,
        eager_result,
        atol=1e-6 * np.abs(eager_result).max(),
        rtol=0,
    )


def test_single_configuration_raises(equilibrium):
    """The multi-phonon channel is the variance of the even part across
    configurations, identically zero for a single configuration, so parity
    projection needs at least two per energy."""
    snapshots = _make_snapshots(equilibrium, n_energies=1, n_configs=1)
    with pytest.raises(ValueError, match="at least 2 frozen-phonon"):
        phonon_loss_diffraction_patterns(
            _run(equilibrium, snapshots, [0.02],
                 equilibrium_atoms=equilibrium, parity_projection=True),
            max_angle=60,
        )

# --- the identities on systems and devices the tests above do not reach -----
#
# Everything above runs one system: monolayer graphene, one slice, one
# species, in-plane displacements only. The channels are built from complex
# arithmetic, a complex128 upcast and an array-module `stack`, and the
# potential is built by a slicing path that a single slice never exercises,
# so the identities are worth re-checking where those differ: several slices,
# a second species of very different mass, a genuinely 3D cell, and the
# accelerator.


def _metal_needs_emulated_float64(device):
    """The multi-phonon channel is evaluated in complex128. Metal holds that
    only through the emulated double precision of `precision: float64`, which
    keeps a complex128 array as pairs of float32 -- and those are abTEM's own
    Metal kernels, which CI's torch CPU stand-in cannot run. So on Metal
    these tests need float64, and need the real device to provide it."""
    if not str(device).startswith("mps"):
        return False
    if not _METAL_KERNELS:
        pytest.skip(_NO_KERNELS_REASON)
    return True


def _system(name):
    """(equilibrium atoms, slice thickness) for a small system of each kind."""
    if name == "graphene_1slice":
        atoms = graphene(a=2.46, size=(2, 2, 1), vacuum=2.0)
        return atoms, float(atoms.cell[2, 2])
    if name == "MoS2_multislice":
        # two species and 3.2 A of z extent: the slicing matters here in a way
        # it cannot for a cell whose atoms share a single plane
        atoms = mx2(formula="MoS2", kind="2H", a=3.18, thickness=3.19, vacuum=2.0)
        return atoms, 1.0
    if name == "Si_3D_multislice":
        return bulk("Si", "diamond", a=5.43, cubic=True), 1.4
    raise AssertionError(name)


def _parity_and_independent_tds(atoms, slice_thickness, device, n_configs=4,
                                scale=0.05, seed=5):
    """The ("all", "one", "multi") channels, and "all" computed independently
    as an ordinary TDS over the same 2N real+twin configurations."""
    rng = np.random.default_rng(seed)

    def displaced():
        a = atoms.copy()
        a.positions = a.positions + rng.normal(scale=scale, size=(len(a), 3))
        return a

    snapshots = [[displaced() for _ in range(n_configs)]]
    energies = [0.02]
    potential_kwargs = dict(sampling=0.12, slice_thickness=slice_thickness)
    plane_wave = abtem.PlaneWave(energy=100e3)

    with abtem.config.set({"device": device, "precision": "float64"}):
        ensemble = EnergyResolvedAtomsEnsemble(
            snapshots, energies, equilibrium_atoms=atoms, parity_projection=True
        )
        potential = abtem.Potential(ensemble, **potential_kwargs)
        n_slices = len(potential)
        dp = phonon_loss_diffraction_patterns(
            plane_wave.multislice(potential, lazy=False), max_angle="full"
        )

        # the same 2N structures again, as plain frozen phonons
        full = [[*snapshots[0], *(_twin(a, atoms) for a in snapshots[0])]]
        plain = EnergyResolvedAtomsEnsemble(full, energies, ensemble_mean=False)
        dp_plain = phonon_loss_diffraction_patterns(
            plane_wave.multislice(
                abtem.Potential(plain, **potential_kwargs), lazy=False
            ),
            max_angle="full",
        )

        order = list(dp.ensemble_axes_metadata[0].values)
        channels = {k: asnumpy(dp.array[order.index(k)]) for k in order}
        independent = asnumpy(dp_plain.array)

    return channels, independent, n_slices


@pytest.mark.parametrize("device", ["cpu", gpu])
@pytest.mark.parametrize(
    "system", ["graphene_1slice", "MoS2_multislice", "Si_3D_multislice"]
)
def test_channel_identities_across_systems_and_devices(system, device):
    """`all == one + multi` holds by construction, and `all` is the ordinary
    TDS estimator over the full 2N parity set -- that one is a real claim
    about the method, and it has to hold whatever the cell, the number of
    slices or the backend."""
    _metal_needs_emulated_float64(device)
    atoms, slice_thickness = _system(system)
    channels, independent_tds, n_slices = _parity_and_independent_tds(
        atoms, slice_thickness, device
    )

    if system != "graphene_1slice":
        assert n_slices > 1, "this system is meant to exercise several slices"

    scale = np.abs(channels["all"]).max()
    assert scale > 0

    np.testing.assert_allclose(
        channels["all"],
        channels["one"] + channels["multi"],
        rtol=0,
        atol=1e-10 * scale,
    )
    np.testing.assert_allclose(
        channels["all"], independent_tds, rtol=0, atol=1e-8 * scale
    )
    # the one-phonon channel is a mean of intensities, never negative
    assert channels["one"].min() >= -1e-12 * scale
