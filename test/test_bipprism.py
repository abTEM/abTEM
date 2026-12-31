"""Tests for the BiP-PRISM (bi-partitioned PRISM core-loss EELS) port.

BiP-PRISM (paper Alg. 5) partitions BOTH the probe-forming matrix S1 and the
detector/exit matrix S2 onto sparse hex-ring *parent* beams and reconstructs the
full beam set locally at each ionized atom by windowed natural-neighbor
interpolation (+ magnitude preservation). This module first tests the geometry /
reconstruction helpers in ``abtem.prism._bipartite`` (M0), then the partitioned
beam-basis driver (M1+).
"""

import numpy as np
import pytest

from abtem.core.backend import asnumpy, get_array_module
from abtem.prism.utils import plane_waves
from utils import gpu


def _hex_beam_grid(radius=3, scale=0.1):
    """A small circular-aperture-like set of 2D wave vectors (1/Å)."""
    ks = np.arange(-radius, radius + 1)
    KX, KY = np.meshgrid(ks, ks, indexing="ij")
    mask = KX**2 + KY**2 <= radius**2
    return np.stack([KX[mask], KY[mask]], axis=1).astype(np.float64) * scale


# --------------------------------------------------------------------------- M0
# parent selection


def test_select_parent_beams_returns_unique_subset():
    from abtem.prism._bipartite import select_parent_beams

    wv = _hex_beam_grid()
    idx = select_parent_beams(wv, n_radial=2, n_angular=6)

    assert idx.ndim == 1
    assert np.array_equal(idx, np.unique(idx))          # sorted + de-duplicated
    assert idx.min() >= 0 and idx.max() < len(wv)       # valid indices into wv
    assert len(idx) < len(wv)                            # genuinely a subsample
    dc = int(np.argmin(np.linalg.norm(wv, axis=1)))      # DC beam is a parent
    assert dc in idx


# natural-neighbor weights


def test_natural_neighbor_weights_full_parents_is_identity():
    from abtem.prism._bipartite import natural_neighbor_weights

    wv = _hex_beam_grid()
    w = natural_neighbor_weights(wv, wv, method="linear")  # parents == queries
    assert w.shape == (len(wv), len(wv))
    np.testing.assert_allclose(w, np.eye(len(wv)), atol=1e-9)


def test_natural_neighbor_weights_partition_of_unity():
    from abtem.prism._bipartite import (
        natural_neighbor_weights,
        select_parent_beams,
    )

    wv = _hex_beam_grid()
    idx = select_parent_beams(wv, n_radial=2, n_angular=6)
    w = natural_neighbor_weights(wv[idx], wv, method="linear")
    assert w.shape == (len(wv), len(idx))
    np.testing.assert_allclose(w.sum(axis=1), np.ones(len(wv)), atol=1e-9)
    assert (w >= 0).all()


def test_collinear_parents_give_nearest_parent_weights():
    """Collinear parents have no triangulation; every query takes its nearest parent.

    The weights are computed with NumPy on the host, so no device is pinned.
    """
    from abtem.prism._bipartite import _linear_barycentric_weights

    parents = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
    queries = np.array([[0.1, 0.0], [1.9, 2.2], [0.9, 1.2]])
    indices, values = _linear_barycentric_weights(parents, queries)
    np.testing.assert_array_equal(indices[:, 0], [0, 2, 1])
    np.testing.assert_array_equal(values, [[1.0, 0.0, 0.0]] * 3)


def test_an_error_other_than_qhull_propagates_from_the_triangulation(monkeypatch):
    """Only a degenerate triangulation falls back to nearest-parent weights.

    The weights are computed with NumPy on the host, so no device is pinned.
    """
    import abtem.prism._bipartite as bipartite

    def failing_delaunay(points):
        raise MemoryError("not degenerate geometry")

    monkeypatch.setattr(bipartite, "Delaunay", failing_delaunay)
    parents = np.random.default_rng(0).uniform(0, 1, (12, 2))
    with pytest.raises(MemoryError, match="not degenerate"):
        bipartite._linear_barycentric_weights(parents, np.array([[0.5, 0.5]]))


# windowed reconstruction


def test_windowed_reconstruct_full_parents_recovers_exact_columns():
    from abtem.prism._bipartite import windowed_reconstruct

    extent = (10.0, 10.0)
    gpts = (16, 16)
    wv = _hex_beam_grid()

    cols = np.asarray(plane_waves(wv, extent, gpts))     # (B, gy, gx) exact columns
    iy = np.arange(3, 11)
    ix = np.arange(5, 13)
    cols_win = cols[:, iy][:, :, ix]                     # (B, wy, wx)

    recon = windowed_reconstruct(
        parent_cols=cols_win,
        weights=np.eye(len(wv)),
        k_parents=wv,
        k_targets=wv,
        iy=iy,
        ix=ix,
        extent=extent,
        gpts=gpts,
        mag_preserve=True,
    )
    np.testing.assert_allclose(recon, cols_win, atol=1e-5)


def test_windowed_reconstruct_detilt_removes_carrier():
    """De-tilting a plane-wave column by its own wave vector yields a constant
    (DC) field on the window, proving the phase convention matches plane_waves."""
    from abtem.prism._bipartite import windowed_reconstruct

    extent = (10.0, 10.0)
    gpts = (16, 16)
    wv = _hex_beam_grid()
    b = int(np.argmax(np.linalg.norm(wv, axis=1)))       # a high-angle beam
    k = wv[b : b + 1]                                     # single "parent" == "target"

    cols = np.asarray(plane_waves(k, extent, gpts))       # (1, gy, gx)
    iy = np.arange(2, 12)
    ix = np.arange(4, 14)
    cols_win = cols[:, iy][:, :, ix]

    # Reconstruct with a single parent/target: de-tilt(k) then re-tilt(k) == identity.
    recon = windowed_reconstruct(
        parent_cols=cols_win,
        weights=np.ones((1, 1)),
        k_parents=k,
        k_targets=k,
        iy=iy,
        ix=ix,
        extent=extent,
        gpts=gpts,
        mag_preserve=False,
    )
    np.testing.assert_allclose(recon, cols_win, atol=1e-5)


# --------------------------------------------------------------------------- M1
# Partitioned beam-basis driver (BiP-PRISM). Its no-partition limit is the
# existing bit-exact beam-basis path (guarded by test_ionization.py); here we
# check that the partitioned path stays highly correlated with the
# unpartitioned reference (the paper's Pearson metric).

import ase  # noqa: E402
import abtem  # noqa: E402
from abtem.core.axes import OrdinalAxis  # noqa: E402
from abtem.inelastic.core_loss import TransitionPotentialArray  # noqa: E402


def _synthetic_tp(Z, gpts, extent, energy=100e3, n_transitions=1, seed=0):
    rng = np.random.default_rng(seed)
    array = (
        rng.standard_normal((n_transitions, *gpts))
        + 1j * rng.standard_normal((n_transitions, *gpts))
    ).astype(np.complex64)
    return TransitionPotentialArray(
        Z=Z, array=array, energy=energy, extent=extent,
        ensemble_axes_metadata=[OrdinalAxis(values=tuple(range(n_transitions)))],
        metadata={"Z": Z, "n": 1, "l": 0},
    )


def _prism_eels_setup(gpts=(24, 24), reps=(1, 1, 2), device="cpu"):
    unit = ase.build.bulk("Si", cubic=True)
    atoms = unit * reps
    pot = abtem.Potential(atoms, gpts=gpts, num_slices=reps[2], device=device)
    tp = _synthetic_tp(14, gpts, pot.extent, energy=100e3)
    scan = abtem.GridScan(
        start=(0, 0), end=(unit.cell[0, 0], unit.cell[1, 1]),
        sampling=0.5, endpoint=False,
    )
    sm = abtem.SMatrix(
        potential=pot, energy=100e3, semiangle_cutoff=20.0,
        interpolation=1, downsample=False, device=device,
    )
    det = abtem.FlexibleAnnularDetector(to_cpu=True)
    return sm, tp, scan, det, atoms


def _pearson(a, b):
    a = np.asarray(a).ravel().astype(np.float64)
    b = np.asarray(b).ravel().astype(np.float64)
    return float(np.corrcoef(a, b)[0, 1])


def _run(driver, sm, tp, scan, det, atoms, **kw):
    return asnumpy(driver(sm, tp, scan, det, sites=atoms, **kw).array)


def test_bipprism_s1_partition_high_correlation():
    # Single channel only: S1 partitioning with double_channel=True runs in the
    # focal back-prop tests.
    from abtem.inelastic.core_loss import (
        prism_transition_potential_scan_beam_basis as drv,
    )

    sm, tp, scan, det, atoms = _prism_eels_setup()
    ref = _run(drv, sm, tp, scan, det, atoms, double_channel=False)
    par = _run(drv, sm, tp, scan, det, atoms, double_channel=False,
               partitions_s1=4)
    assert par.shape == ref.shape
    assert np.all(np.isfinite(par))
    assert _pearson(par, ref) > 0.99


def test_bipprism_s2_partition_converges_to_exact():
    """S2 partitioned over the *full* reciprocal grid converges monotonically to
    the exact (unpartitioned) map as the parent count grows — the paper's
    eq-part-exact full-parent limit. (BiP-PRISM proper partitions S2 over the
    smaller detector-collection disk, which is far more accurate at low parent
    counts; that is the detector-disk milestone.)"""
    from abtem.inelastic.core_loss import (
        prism_transition_potential_scan_beam_basis as drv,
    )

    sm, tp, scan, det, atoms = _prism_eels_setup()
    ref = _run(drv, sm, tp, scan, det, atoms, double_channel=True)

    # The Pearson correlation is not monotonic in the parent count at this
    # size (measured 0.989, 0.996, 0.992 at 3, 5, 10 radial parents), so check
    # the relative error at two well-separated counts instead. Measured: 0.149
    # at 3 and 0.025 at 20. The full-parent limit is checked exactly in
    # test_bipprism_focal_backprop_full_parents_are_exact.
    err = []
    for n_radial in (3, 20):
        par = _run(drv, sm, tp, scan, det, atoms, double_channel=True,
                   partitions_s2=n_radial)
        assert par.shape == ref.shape
        assert np.all(np.isfinite(par))
        err.append(_relL2(par, ref))

    assert err[1] < 0.5 * err[0]                   # more parents -> closer to exact
    assert err[1] < 0.05


def test_bipprism_both_partitions_converges_to_exact():
    from abtem.inelastic.core_loss import (
        prism_transition_potential_scan_beam_basis as drv,
    )

    sm, tp, scan, det, atoms = _prism_eels_setup()
    ref = _run(drv, sm, tp, scan, det, atoms, double_channel=True)

    par_coarse = _run(drv, sm, tp, scan, det, atoms, double_channel=True,
                      partitions_s1=3, partitions_s2=3)
    par_fine = _run(drv, sm, tp, scan, det, atoms, double_channel=True,
                    partitions_s1=6, partitions_s2=10)
    assert par_coarse.shape == ref.shape
    assert np.all(np.isfinite(par_coarse)) and np.all(np.isfinite(par_fine))
    # both S1 and S2 partitioned; finer parents -> closer to exact
    assert _pearson(par_fine, ref) > _pearson(par_coarse, ref)
    assert _pearson(par_fine, ref) > 0.98


# --------------------------------------------------------------------------- M2
# Detector-collection-disk S2 (the paper's BiP-PRISM map regime).


def test_bipprism_collection_angle_matches_full_grid():
    """Restricting S2 to a collection disk that covers the detector's outer angle
    leaves the detector-integrated map unchanged (the beam-basis reduction already
    sums |a_q|^2 over the detector); it only skips building S2 for beams the
    detector discards."""
    from abtem.inelastic.core_loss import (
        prism_transition_potential_scan_beam_basis as drv,
    )

    sm, tp, scan, _, atoms = _prism_eels_setup()
    ann = abtem.AnnularDetector(inner=0, outer=30)
    ref = _run(drv, sm, tp, scan, ann, atoms, double_channel=True)
    disk = _run(drv, sm, tp, scan, ann, atoms, double_channel=True,
                collection_angle=35)
    assert disk.shape == ref.shape
    np.testing.assert_allclose(disk, ref, rtol=1e-4, atol=1e-8)


def test_bipprism_collection_disk_partitions_accurate():
    """Over the small detector-collection disk, partitioning S2 alone and both S1
    and S2 at a modest parent count stays highly correlated with the exact
    dual-matrix map -- the paper's BiP-PRISM operating regime."""
    from abtem.inelastic.core_loss import (
        prism_transition_potential_scan_beam_basis as drv,
    )

    sm, tp, scan, _, atoms = _prism_eels_setup()
    ann = abtem.AnnularDetector(inner=0, outer=30)
    ref = _run(drv, sm, tp, scan, ann, atoms, double_channel=True,
               collection_angle=35)
    for partitions in (dict(partitions_s2=4),
                       dict(partitions_s1=4, partitions_s2=4)):
        par = _run(drv, sm, tp, scan, ann, atoms, double_channel=True,
                   collection_angle=35, **partitions)
        assert par.shape == ref.shape, partitions
        assert np.all(np.isfinite(par)), partitions
        assert _pearson(par, ref) > 0.99, partitions


# --------------------------------------------------------------- public API (M2b)


def test_bipprism_public_api_matches_driver():
    """SMatrix.transition_potential_scan reproduces the direct driver call,
    eagerly and lazily. The eager call gives only partition kwargs and checks
    that they auto-select the beam-basis backend; ``focal_backprop`` checks that
    this option flows through the public API."""
    from abtem.inelastic.core_loss import (
        prism_transition_potential_scan_beam_basis as drv,
    )

    sm, tp, scan, _, atoms = _prism_eels_setup()
    ann = abtem.AnnularDetector(inner=0, outer=30)
    options = dict(double_channel=True, collection_angle=35, partitions_s1=4,
                   partitions_s2=4, focal_backprop="centroid")
    direct = _run(drv, sm, tp, scan, ann, atoms, **options)
    eager = np.asarray(
        sm.transition_potential_scan(
            tp, scan=scan, detectors=ann, sites=atoms, lazy=False, **options
        ).array
    )
    lazy = np.asarray(
        sm.transition_potential_scan(
            tp, scan=scan, detectors=ann, sites=atoms, reduction="bipartite",
            lazy=True, **options
        ).compute().array
    )
    assert eager.shape == direct.shape
    np.testing.assert_allclose(eager, direct, rtol=1e-5, atol=1e-8)
    np.testing.assert_allclose(lazy, eager, rtol=1e-5, atol=1e-8)


# ------------------------------------------------------------- validation (M3)


def test_bipprism_mag_preserve_recovers_scale():
    """Quantitative check of the magnitude-preserving reconstruction (paper
    eq-magpreserve / Sec. 3.3.6): the plain complex NNW average decoheres and
    *loses* absolute map intensity, growing with thickness; mag_preserve pairs the
    interpolated magnitude with the complex-sum phase and recovers the scale."""
    from abtem.inelastic.core_loss import (
        prism_transition_potential_scan_beam_basis as drv,
    )

    # a thicker slab makes the decoherence (which grows with propagation) visible
    sm, tp, scan, _, atoms = _prism_eels_setup(reps=(1, 1, 4))
    ann = abtem.AnnularDetector(inner=0, outer=30)

    ref = _run(drv, sm, tp, scan, ann, atoms, double_channel=True,
               collection_angle=35)
    mp = _run(drv, sm, tp, scan, ann, atoms, double_channel=True,
              collection_angle=35, partitions_s1=3, partitions_s2=3,
              mag_preserve=True)
    no = _run(drv, sm, tp, scan, ann, atoms, double_channel=True,
              collection_angle=35, partitions_s1=3, partitions_s2=3,
              mag_preserve=False)

    tot = lambda a: float(np.asarray(a).sum())
    r_mp = tot(mp) / tot(ref)
    r_no = tot(no) / tot(ref)

    assert r_no < r_mp                      # decoherence lowers intensity
    assert abs(r_mp - 1.0) < abs(r_no - 1.0)  # mag_preserve is closer to exact scale
    assert abs(r_mp - 1.0) < 0.02             # ... and recovers scale to ~1%


# ------------------------------------------------------ focal back-prop helpers


def test_focal_backprop_distance_modes():
    from abtem.prism._bipartite import focal_backprop_distance

    assert focal_backprop_distance(10.0, None) == 0.0
    assert focal_backprop_distance(10.0, 0) == 0.0
    assert focal_backprop_distance(10.0, "centroid") == 5.0
    assert focal_backprop_distance(10.0, 0.3) == 3.0
    with pytest.raises(ValueError):
        focal_backprop_distance(10.0, "middle")


def test_pad_window_recovers_inner():
    from abtem.prism._bipartite import pad_window

    padded, inner = pad_window(corner=5, length=8, margin=3, n=100)
    assert len(padded) == 8 + 2 * 3
    np.testing.assert_array_equal(padded[inner], 5 + np.arange(8))


def test_pad_window_caps_to_full_axis():
    from abtem.prism._bipartite import pad_window

    padded, inner = pad_window(corner=0, length=24, margin=10, n=24)
    assert len(padded) == 24                       # capped, not 44
    np.testing.assert_array_equal(padded[inner], np.arange(24))


def test_fresnel_margin_bounds():
    from abtem.prism._bipartite import fresnel_margin

    assert fresnel_margin(0.0, 0.037, 0.5, (0.2, 0.2), (24, 24)) == 0
    m = fresnel_margin(20.0, 0.037, 0.5, (0.2, 0.2), (64, 64))
    assert 4 <= m <= 32                             # positive, capped at min(gpts)//2


# --------------------------------------------------- focal back-prop (driver)


def _relL2(a, b):
    a = np.asarray(a).ravel().astype(np.float64)
    b = np.asarray(b).ravel().astype(np.float64)
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def test_bipprism_focal_backprop_reduces_s1_error():
    """S1 focal back-propagation lowers the on-atom probe reconstruction error
    (paper Sec. 3.3.6, 2-3x for thick specimens). Isolate S1 by keeping S2 exact
    over the collection disk (partitions_s2=None) and partitioning only S1."""
    from abtem.inelastic.core_loss import (
        prism_transition_potential_scan_beam_basis as drv,
    )

    # thicker slab -> more channelling -> larger S1 reconstruction error to reduce
    sm, tp, scan, _, atoms = _prism_eels_setup(reps=(1, 1, 4))
    ann = abtem.AnnularDetector(inner=0, outer=25)

    ref = _run(drv, sm, tp, scan, ann, atoms, double_channel=True,
               collection_angle=30)  # exact S1 & S2 over the disk
    no_fb = _run(drv, sm, tp, scan, ann, atoms, double_channel=True,
                 collection_angle=30, partitions_s1=2)
    fb = _run(drv, sm, tp, scan, ann, atoms, double_channel=True,
              collection_angle=30, partitions_s1=2, focal_backprop="centroid")

    err_no = _relL2(no_fb, ref)
    err_fb = _relL2(fb, ref)
    assert np.all(np.isfinite(fb))
    assert err_fb < err_no          # focal back-prop improves S1 reconstruction
    assert err_fb < 0.5 * err_no + 1e-6  # ... substantially (paper: 2-3x)


def test_bipprism_focal_backprop_requires_s1_partition():
    """focal_backprop only touches the S1 partition (S2's parallel detector beams
    have no crossover plane), so without partitions_s1 it would do nothing. It
    raises instead, so that a user cannot believe it was applied."""
    from abtem.inelastic.core_loss import (
        prism_transition_potential_scan_beam_basis as drv,
    )

    sm, tp, scan, _, atoms = _prism_eels_setup()
    ann = abtem.AnnularDetector(inner=0, outer=30)
    with pytest.raises(ValueError, match="focal_backprop applies only"):
        _run(drv, sm, tp, scan, ann, atoms, double_channel=True,
             collection_angle=35, partitions_s2=4, focal_backprop="centroid")


@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize("partitions_s1", [None, 2])
@pytest.mark.parametrize("device", ["cpu", gpu])
def test_prism_eels_s1_preserves_configured_precision(
    monkeypatch, precision, partitions_s1, device
):
    from abtem.inelastic.core_loss import prism_transition_potential_scan_beam_basis
    import abtem.multislice
    import abtem.prism.utils

    step = abtem.multislice.conventional_multislice_step
    plane_waves = abtem.prism.utils.plane_waves
    incoming_dtypes = []
    carrier_dtypes = []

    # float64 on 'mps' is the emulation: host arrays, with the loops on the GPU
    expected_device = (
        "cpu" if precision == "float64" and device == gpu.values[0] == "mps" else device
    )

    def record_step(waves, *args, **kwargs):
        assert waves.device == expected_device
        incoming_dtypes.append(waves.array.dtype)
        return step(waves, *args, **kwargs)

    def record_carriers(wave_vectors, *args, **kwargs):
        assert get_array_module(wave_vectors) is get_array_module(device)
        carrier_dtypes.append(wave_vectors.dtype)
        return plane_waves(wave_vectors, *args, **kwargs)

    monkeypatch.setattr(abtem.multislice, "conventional_multislice_step", record_step)
    monkeypatch.setattr(abtem.prism.utils, "plane_waves", record_carriers)
    with abtem.config.set({"precision": precision}):
        sm, tp, scan, det, atoms = _prism_eels_setup(gpts=(16, 16), reps=(1, 1, 1), device=device)
        _run(prism_transition_potential_scan_beam_basis, sm, tp, scan, det, atoms,
             double_channel=False, partitions_s1=partitions_s1)
    expected = np.dtype("complex64" if precision == "float32" else "complex128")
    assert incoming_dtypes and all(dtype == expected for dtype in incoming_dtypes)
    assert carrier_dtypes and all(dtype == np.dtype(precision) for dtype in carrier_dtypes)


def _vacuum_eels_setup(
    thicknesses=(1.0,), gpts=(16, 16), interpolation=1, device="cpu"
):
    extent = (16.0, 16.0)
    energy = 100e3
    xp = get_array_module(device)
    pot = abtem.PotentialArray(xp.zeros((len(thicknesses), *gpts)),
                              slice_thickness=thicknesses, extent=extent)
    atoms = ase.Atoms("Si", positions=[(8, 8, thicknesses[0] / 2)],
                      cell=(16, 16, sum(thicknesses)), pbc=True)
    fy, fx = (np.fft.fftfreq(n, e / n) for n, e in zip(gpts, extent))
    transition = np.exp(-2 * (fy[:, None]**2 + fx[None, :]**2))
    tp = TransitionPotentialArray(
        Z=14, array=transition[None].astype(np.complex128), energy=energy,
        extent=extent, ensemble_axes_metadata=[OrdinalAxis(values=(0,))],
    )
    sm = abtem.SMatrix(potential=pot, energy=energy, semiangle_cutoff=20,
                      interpolation=interpolation, downsample=False, device=device)
    return sm, tp, abtem.CustomScan([(8, 8)]), abtem.PixelatedDetector(max_angle="full"), atoms


@pytest.mark.float64
@pytest.mark.parametrize("thicknesses", [(1.0,), (1.0, 100.0), (17.0, 3.0, 27.0, 70.0)])
@pytest.mark.parametrize("device", ["cpu", gpu])
def test_bipprism_s2_vacuum_columns(monkeypatch, thicknesses, device):
    # In vacuum all de-tilted parents share one phase, so the magnitude-
    # preserving step is an identity; mag_preserve and partitions_s2 are
    # looped here instead of parametrized.
    import abtem.prism._bipartite as bipartite
    from abtem.multislice import _free_space_propagator_array
    from abtem.inelastic.core_loss import prism_transition_potential_scan_beam_basis

    reconstruct = bipartite.windowed_reconstruct
    reconstructed = []

    def record_reconstruction(parent_cols, weights, parents, targets, iy, ix, extent, gpts, **kwargs):
        result = reconstruct(parent_cols, weights, parents, targets, iy, ix, extent, gpts, **kwargs)
        rows = np.rint(targets[:, 0] * extent[0]).astype(int) % gpts[0]
        cols = np.rint(targets[:, 1] * extent[1]).astype(int) % gpts[1]
        phase = np.ones(len(targets), dtype=complex)
        for dz in thicknesses[1:]:
            phase *= _free_space_propagator_array(-dz, gpts, (1., 1.), 100e3, "cpu")[
                rows, cols
            ]
        carrier = np.exp(2j * np.pi * (
            targets[:, 0, None, None] * iy[None, :, None]
            + targets[:, 1, None, None] * ix[None, None, :])) / np.prod(gpts)
        reconstructed.append((result, carrier * phase[:, None, None]))
        return result

    monkeypatch.setattr(bipartite, "windowed_reconstruct", record_reconstruction)
    for mag_preserve in (False, True):
        for partitions_s2 in (1, 100):
            case = f"mag_preserve={mag_preserve}, partitions_s2={partitions_s2}"
            reconstructed.clear()
            with abtem.config.set({"precision": "float64"}):
                sm, tp, scan, _, atoms = _vacuum_eels_setup(
                    thicknesses=thicknesses, device=device
                )
                # A detector within the 6 mrad collection disk: a wider one
                # would read zero outside the disk, which the driver refuses.
                detector = abtem.AnnularDetector(inner=0, outer=6)
                _run(prism_transition_potential_scan_beam_basis,
                     sm, tp, scan, detector, atoms,
                     double_channel=True, collection_angle=6,
                     partitions_s2=partitions_s2, mag_preserve=mag_preserve)
            assert reconstructed, case
            for actual, expected in reconstructed:
                # Keep the backend array alive until the driver's in-place
                # rechirp finishes.
                np.testing.assert_allclose(asnumpy(actual), expected, rtol=1e-10,
                                           atol=1e-12, err_msg=case)


@pytest.mark.float64
@pytest.mark.parametrize("thicknesses", [(1.0,), (1.0, 10.0), (1.0, 0.0)])
@pytest.mark.parametrize("device", ["cpu", gpu])
def test_bipprism_s2_preserves_antialias_zero_support(monkeypatch, thicknesses, device):
    import abtem.prism._bipartite as bipartite
    from abtem.antialias import antialias_aperture
    from abtem.inelastic.core_loss import prism_transition_potential_scan_beam_basis

    reconstruct = bipartite.windowed_reconstruct
    outputs = []

    def record(*args, **kwargs):
        result = reconstruct(*args, **kwargs)
        targets = args[3]
        rows, cols = (np.rint(targets[:, axis] * 16).astype(int) % 16 for axis in (0, 1))
        unsupported = antialias_aperture((16, 16), (1., 1.), np)[rows, cols] == 0
        outputs.append((result, unsupported))
        return result

    monkeypatch.setattr(bipartite, "windowed_reconstruct", record)
    with abtem.config.set({"precision": "float64"}):
        _run(prism_transition_potential_scan_beam_basis, *_vacuum_eels_setup(thicknesses, device=device),
             double_channel=True, partitions_s2=4)
    for actual, unsupported in outputs:
        # Convert after the driver has restored phase and applied support in place.
        actual = asnumpy(actual)
        assert unsupported.any()
        if len(thicknesses) > 1:
            np.testing.assert_allclose(actual[unsupported], 0, atol=1e-15)
        else:
            np.testing.assert_allclose(np.abs(actual[unsupported]), 1 / 256, atol=1e-15)


@pytest.mark.float64
@pytest.mark.parametrize("double_channel", [False, True])
@pytest.mark.parametrize("device", ["cpu", gpu])
def test_bipprism_focal_backprop_full_parents_are_exact(double_channel, device):
    from abtem.inelastic.core_loss import prism_transition_potential_scan_beam_basis as driver
    from abtem.prism._bipartite import select_parent_beams

    with abtem.config.set({"precision": "float64"}):
        original, tp, _, _, atoms = _prism_eels_setup(gpts=(32, 32), reps=(1, 1, 3), device=device)
        sm = abtem.SMatrix(potential=original.potential, energy=100e3,
                          semiangle_cutoff=20, interpolation=2, downsample=False, device=device)
        assert len(select_parent_beams(sm.wave_vectors, 20)) == len(sm.wave_vectors)
        scan = abtem.CustomScan(np.unique(atoms.positions[:, :2], axis=0))
        detector = abtem.AnnularDetector(inner=0, outer=25)
        # collection_angle applies only to the double-channel S2 matrix.
        options = dict(double_channel=double_channel)
        if double_channel:
            options["collection_angle"] = 30
        exact = _run(driver, sm, tp, scan, detector, atoms, **options)
        focal = _run(driver, sm, tp, scan, detector, atoms,
                     partitions_s1=20, focal_backprop="centroid", **options)
        np.testing.assert_allclose(focal, exact, rtol=1e-10, atol=1e-18)


@pytest.mark.float64
@pytest.mark.parametrize(
    "interpolation,inelastic_crop",
    [
        # Every value of each axis at least once; (2, 4) with (2., 3.) is the
        # anisotropic case with a crop smaller than the window.
        (1, None),
        (2, (2., 4.)),
        (4, (3., 3.)),
        ((2, 4), (2., 3.)),
        (4, None),
    ],
)
@pytest.mark.parametrize("device", ["cpu", gpu])
def test_prism_eels_vacuum_detector_normalization(interpolation, inelastic_crop, device):
    with abtem.config.set({"precision": "float64"}):
        sm, tp, scan, detector, atoms = _vacuum_eels_setup(interpolation=interpolation, device=device)
        results = {}
        for reduction in ("real_space", "beam_basis"):
            for double_channel in (False, True):
                result = sm.transition_potential_scan(
                    tp, scan=scan, detectors=detector, sites=atoms,
                    reduction=reduction, double_channel=double_channel,
                    inelastic_crop=inelastic_crop,
                )
                results[reduction, double_channel] = asnumpy(result.array)
        expected = results["real_space", False]
        assert expected.sum() > 0
        for key, actual in results.items():
            np.testing.assert_allclose(actual.sum(), expected.sum(), rtol=1e-6,
                                       err_msg=str(key))
        # Single channel shares the real-space driver's cell detection grid,
        # including when the transition-potential crop is smaller than the cell.
        np.testing.assert_allclose(results["beam_basis", False], expected, rtol=1e-5, atol=1e-16)


@pytest.mark.parametrize("reduction", ["beam_basis", "bipartite"])
@pytest.mark.parametrize(
    "detector",
    [
        abtem.WavesDetector(),
        abtem.PixelatedDetector(reciprocal_space=False),
        abtem.PixelatedDetector(max_angle="full", margin=3.0),
        abtem.PixelatedDetector(max_angle="full", window_func="hann"),
    ],
    ids=["waves", "real-space-pixelated", "margin", "window-func"],
)
def test_single_channel_beam_basis_refuses_detectors_of_the_phase_or_real_space(
    detector, reduction
):
    # The field of each site is Fourier transformed in the window around the site,
    # not in the cell frame the real-space reduction detects in: only intensities in
    # reciprocal space agree. The other detectors returned shifted fields.
    sm, tp, scan, _, atoms = _vacuum_eels_setup()
    for lazy in (False, True):
        with pytest.raises(NotImplementedError, match="single-channel beam-basis"):
            sm.transition_potential_scan(
                tp,
                scan=scan,
                detectors=detector,
                sites=atoms,
                reduction=reduction,
                partitions_s1=2 if reduction == "bipartite" else None,
                double_channel=False,
                lazy=lazy,
            )


def _off_centre_vacuum_eels_setup():
    # A site away from the cell centre and a transition with a p-like part, so that
    # the window around the site and the cell frame differ, and so do the fields
    # of a frame-dependent detection.
    gpts, extent, energy = (32, 32), (16.0, 16.0), 100e3
    pot = abtem.PotentialArray(
        np.zeros((1, *gpts)), slice_thickness=(1.0,), extent=extent
    )
    atoms = ase.Atoms(
        "Si", positions=[(5.0, 11.0, 0.5)], cell=(*extent, 1.0), pbc=True
    )
    fy, fx = (np.fft.fftfreq(n, e / n) for n, e in zip(gpts, extent))
    transition = np.exp(-2 * (fy[:, None] ** 2 + fx[None, :] ** 2)) * (
        1 + 2j * fx[None, :]
    )
    tp = TransitionPotentialArray(
        Z=14,
        array=transition[None].astype(np.complex128),
        energy=energy,
        extent=extent,
        ensemble_axes_metadata=[OrdinalAxis(values=(0,))],
    )
    sm = abtem.SMatrix(
        potential=pot, energy=energy, semiangle_cutoff=20, downsample=False
    )
    scan = abtem.CustomScan([(8.0, 8.0), (4.0, 6.0), (12.0, 3.0)])
    return sm, tp, scan, atoms


@pytest.mark.float64
@pytest.mark.parametrize(
    "detector",
    [
        abtem.PixelatedDetector(max_angle="full"),
        abtem.PixelatedDetector(max_angle="full", resample=(0.1, 0.1)),
        abtem.AnnularDetector(0, 20),
        abtem.FlexibleAnnularDetector(step_size=5.0),
        abtem.SegmentedDetector(2, 2, inner=0, outer=20),
        abtem.SpectralSlitDetector(width=2.0, q_max=20),
    ],
    ids=["pixelated", "resampled", "annular", "flexible", "segmented", "slit"],
)
def test_single_channel_beam_basis_agrees_with_real_space_for_an_off_centre_site(
    detector,
):
    # The detectors the single-channel beam basis serves read reciprocal-space
    # intensities, which do not depend on the frame of the field: away from the
    # cell centre they agree with the real-space reduction as at the centre.
    sm, tp, scan, atoms = _off_centre_vacuum_eels_setup()

    def run(reduction):
        result = sm.transition_potential_scan(
            tp,
            scan=scan,
            detectors=detector,
            sites=atoms,
            reduction=reduction,
            double_channel=False,
            lazy=False,
        )
        return asnumpy(result.array)

    with abtem.config.set({"precision": "float64"}):
        expected = run("real_space")
        actual = run("beam_basis")
    assert expected.dtype == np.float64
    assert np.abs(expected).max() > 0
    np.testing.assert_allclose(
        actual, expected, rtol=0, atol=1e-12 * np.abs(expected).max()
    )


def test_beam_basis_still_serves_every_detector_where_the_frame_is_irrelevant():
    sm, tp, scan, pixelated, atoms = _vacuum_eels_setup()
    for detector, double_channel in [
        (pixelated, False),
        (abtem.AnnularDetector(0, 20), False),
        (abtem.SegmentedDetector(2, 2, inner=0, outer=20), False),
        (abtem.SpectralSlitDetector(width=2.0, q_max=20), False),
        (abtem.WavesDetector(), True),
        (abtem.PixelatedDetector(reciprocal_space=False), True),
    ]:
        sm.transition_potential_scan(
            tp,
            scan=scan,
            detectors=detector,
            sites=atoms,
            reduction="beam_basis",
            double_channel=double_channel,
        )


def test_new_smatrix_parameters_follow_the_positional_ones_of_the_last_release():
    # `upsample` and the C-PRISM parameters were inserted between `interpolation`
    # and `downsample`, so a positional `downsample` switched on C-PRISM.
    atoms = ase.Atoms("Si", positions=[(1, 1, 1)], cell=(4, 4, 4), pbc=True)
    pot = abtem.Potential(atoms, gpts=32, slice_thickness=2.0)

    s_matrix = abtem.SMatrix(
        20, 100e3, pot, None, None, None, 2, "cutoff", "cpu", False
    )

    assert s_matrix.interpolation == (2, 2)
    assert s_matrix.downsample == "cutoff"
    assert not s_matrix.upsample
