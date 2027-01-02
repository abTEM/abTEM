"""Tests verifying that potential chunking does not affect numerical results."""

import gc
import re
import sys
import types
import warnings
import weakref

import ase
import numpy as np
import pytest
from dask.utils import parse_bytes

from utils import (
    INSUFFICIENT_DRIVER_ERROR,
    NO_DEVICE_ERROR,
    CUDARuntimeErrorStandIn,
    cupy_cuda_stand_in,
    devices,
    from_joins,
    requires_gpu,
    si_cubic_atoms,
)
from ase.build import bulk

import abtem
from abtem import FrozenPhonons, PlaneWave, Potential
from abtem.core import config as abtem_config
from abtem.core.backend import asnumpy
from abtem.core.chunks import (
    _nearest_power_of_two,
    estimate_potential_chunk_size,
    estimate_scan_batch_size,
)
from abtem.core.complex import complex_exponential
from abtem.core.grid import Grid
from abtem.magnetism.iam import (
    MagneticField,
    MagneticFieldArray,
    VectorPotential,
    VectorPotentialArray,
)
from abtem.multislice import FourierMultislice, RealSpaceMultislice
from abtem.potentials.iam import BasePotential, CrystalPotential, PotentialArray
from abtem.prism.s_matrix import SMatrixArray


@pytest.fixture
def si_potential():
    """A silicon potential with enough slices to exercise chunking."""
    atoms = bulk("Si", cubic=True) * (2, 2, 6)
    return Potential(atoms, gpts=(64, 64), slice_thickness=1.0)


@pytest.fixture
def si_potential_with_exit_planes():
    """A silicon potential with multiple exit planes."""
    atoms = bulk("Si", cubic=True) * (2, 2, 6)
    return Potential(atoms, gpts=(64, 64), slice_thickness=1.0, exit_planes=5)


class TestNearestPowerOfTwo:
    """Unit tests for the _nearest_power_of_two helper."""

    def test_rounding(self):
        for n, expected in [
            (1, 1),    # already a power of two
            (2, 2),    # already a power of two
            (4, 4),    # already a power of two
            (8, 8),    # already a power of two
            (3, 2),    # int(3 * 1.25)=3; ceil=4 > 3 → lower
            (14, 16),  # int(14 * 1.25)=17; ceil=16 <= 17 → upper
            (59, 64),  # int(59 * 1.25)=73; ceil=64 <= 73 → upper
            (20, 16),  # int(20 * 1.25)=25; ceil=32 > 25 → lower
            (100, 64),  # int(100 * 1.25)=125; ceil=128 > 125 → lower
            (65, 64),  # int(65 * 1.25)=81; ceil=128 > 81 → lower
        ]:
            assert _nearest_power_of_two(n) == expected, n


def _install_fake_cupy(monkeypatch, free, total, pool_used=0, pool_free=0):
    """Install a minimal cupy stand-in exposing the memory-probing API."""
    fake = types.ModuleType("cupy")
    fake.get_default_memory_pool = lambda: types.SimpleNamespace(
        used_bytes=lambda: pool_used,
        free_bytes=lambda: pool_free,
    )
    fake.cuda = types.SimpleNamespace(
        Device=lambda: types.SimpleNamespace(mem_info=(free, total)),
        runtime=cupy_cuda_stand_in(lambda: 1).runtime,
    )
    monkeypatch.setitem(sys.modules, "cupy", fake)


class TestEstimatePotentialChunkSize:
    """Unit tests for estimate_potential_chunk_size."""

    def test_config_override(self):
        """The potential.slice-chunk-size config key must short-circuit estimation."""
        from abtem.core import config

        with config.set({"potential.slice-chunk-size": 7}):
            assert estimate_potential_chunk_size((64, 64)) == 7

    @pytest.mark.parametrize(
        "value, expected", [("4", 4), (" 4 ", 4), (2.5, 2)], ids=repr
    )
    def test_config_takes_numbers_and_numeric_strings(self, value, expected):
        """Config values from the environment are strings; ``int`` truncates floats."""
        from abtem.core import config

        with config.set({"potential.slice-chunk-size": value}):
            assert estimate_potential_chunk_size((64, 64), device="cpu") == expected

    @pytest.mark.parametrize("value", ["auto", "AUTO", "Auto"])
    def test_auto_in_any_case_estimates_without_a_warning(self, value):
        """Device-independent: the setting is parsed before the device is used."""
        from abtem.core import config

        with config.set({"potential.slice-chunk-size": "auto"}):
            expected = estimate_potential_chunk_size((64, 64), device="cpu")
        with config.set({"potential.slice-chunk-size": value}):
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                assert estimate_potential_chunk_size((64, 64), device="cpu") == expected

    @pytest.mark.parametrize(
        "value", [None, 0, -1, False, 0.5, float("inf"), "abc", "", [2]], ids=repr
    )
    def test_invalid_config_values_estimate_like_auto_with_a_warning(self, value):
        """Device-independent: the setting is parsed before the device is used."""
        from abtem.core import config

        with config.set({"potential.slice-chunk-size": "auto"}):
            expected = estimate_potential_chunk_size((64, 64), device="cpu")
        with config.set({"potential.slice-chunk-size": value}):
            with pytest.warns(
                UserWarning, match="potential.slice-chunk-size"
            ) as record:
                assert estimate_potential_chunk_size((64, 64), device="cpu") == expected
        assert repr(value) in str(record[0].message)

    def test_cpu_returns_positive_int(self):
        assert estimate_potential_chunk_size((64, 64), device="cpu") >= 1

    def test_larger_gpts_gives_smaller_chunk(self):
        small = estimate_potential_chunk_size((64, 64), device="cpu")
        large = estimate_potential_chunk_size((512, 512), device="cpu")
        assert large <= small

    def test_gpu_chunk_size_depends_only_on_slice_bytes(self, monkeypatch):
        """An FFT-unfriendly grid must not shrink the potential chunk.

        Unlike the probe batch, potential slices are built and bandlimited one
        at a time, so the Bluestein workspace is constant in the chunk size --
        see the comment in ``estimate_potential_chunk_size``.  2623 = 43*61 and
        2271 = 3*757 force the Bluestein fallback; 2625 = 3*5^3*7 and
        2268 = 2^2*3^4*7 do not, and the two grids differ in area by 0.06 %.
        Both must give the same chunk, fixed by bytes alone:
        int(0.35 * 40 GB / (2623*2271*4 * 2)) = 293.  A doubled overhead like
        the one in ``estimate_scan_batch_size`` would give 146.
        """
        _install_fake_cupy(monkeypatch, free=40_000_000_000, total=40_000_000_000)
        dtype = np.dtype(np.float32)
        bluestein = estimate_potential_chunk_size((2623, 2271), "gpu", dtype)
        fast = estimate_potential_chunk_size((2625, 2268), "gpu", dtype)
        assert bluestein == fast == 293

    def test_idle_pool_cache_counts_as_available(self, monkeypatch):
        """A pool that has grown but is mostly idle must not be treated as scarce.

        Reproduces the scan-workload regression: after the pool grows once
        (e.g. during an earlier batch) and stops requesting more from CUDA,
        cp.cuda.Device().mem_info()'s free figure never recovers even when
        most of that reservation later sits idle in the pool's own cache.
        Counting pool.free_bytes() as available fixes this without calling
        free_all_blocks().
        """
        # 20.86 GB reserved total, of which 9.47 GB is live and 11.39 GB is
        # idle pool cache; only 3.93 GB is unclaimed CUDA-level free memory --
        # the exact figures observed on real hardware (RTX 4090, 25.25 GB) at
        # the start of the second probe batch of a scan run.
        total = 25_251_000_000
        pool_used = 9_472_000_000
        pool_free = 11_392_000_000
        cuda_free = total - pool_used - pool_free
        _install_fake_cupy(
            monkeypatch, free=cuda_free, total=total,
            pool_used=pool_used, pool_free=pool_free,
        )
        dtype = np.dtype(np.float32)
        # slice_bytes = 8000*8000*4 = 256,000,000; effective_per_slice x2.
        # Without pool_free: effective_free=4.39 GB -> budget 1.54 GB -> chunk_size=3.
        # With pool_free:    effective_free=15.78 GB -> budget 5.52 GB -> chunk_size=10.
        chunk_size = estimate_potential_chunk_size((8000, 8000), "gpu", dtype)
        assert chunk_size == 10

    def test_pool_used_still_caps_effective_free(self, monkeypatch):
        """Live (non-idle) pool usage must still shrink the estimate.

        Guards against a fix that naively adds the pool's *total* reservation
        back in regardless of how much of it is actually live right now.
        """
        _install_fake_cupy(
            monkeypatch, free=1_000_000_000, total=40_000_000_000,
            pool_used=39_000_000_000, pool_free=0,
        )
        dtype = np.dtype(np.float32)
        # effective_free = min(free+pool_free, total-pool_used) = min(1, 1) = 1 GB
        # -> budget 0.35 GB / (2048*2048*4*2 bytes/slice) = 10.
        # The point isn't the exact number -- it's that heavy live pool usage
        # (39/40 GB) still caps this near the CPU-reported free memory, unlike
        # a fix that added pool_used back in too and ignored it entirely.
        assert estimate_potential_chunk_size((2048, 2048), "gpu", dtype) == 10

    def test_device_chunk_size_counts_every_element_of_a_slice(self, monkeypatch):
        """The shape of a slice may carry a component axis: a magnetic slice of
        (3, 2623, 2271) takes three times the bytes of a (2623, 2271) one.
        int(0.35 * 40 GB / (3*2623*2271*4 * 2)) = 97."""
        _install_fake_cupy(monkeypatch, free=40_000_000_000, total=40_000_000_000)
        dtype = np.dtype(np.float32)
        assert estimate_potential_chunk_size((3, 2623, 2271), "gpu", dtype) == 97


class TestEstimateScanBatchSize:
    """Unit tests for the VRAM-aware scan-batch estimator (GPU path mocked)."""

    def test_fast_radix_grid(self, monkeypatch):
        _install_fake_cupy(monkeypatch, free=40_000_000_000, total=40_000_000_000)
        # budget = 20 GB; per probe = 2048² x 16 B x 6 -> 49 probes -> pow2 32
        assert estimate_scan_batch_size((2048, 2048), np.complex128, "gpu") == 32

    def test_bluestein_grid_uses_doubled_overhead(self, monkeypatch):
        _install_fake_cupy(monkeypatch, free=40_000_000_000, total=40_000_000_000)
        # 2623 = 43*61 and 2271 = 3*757 force the Bluestein FFT fallback;
        # per probe = 2623*2271 x 16 B x 12 -> 17 probes -> pow2 16.
        # (The 6x factor would have given 34 -> 32.)
        assert estimate_scan_batch_size((2623, 2271), np.complex128, "gpu") == 16

    def test_pool_usage_reduces_batch(self, monkeypatch):
        _install_fake_cupy(
            monkeypatch,
            free=40_000_000_000,
            total=40_000_000_000,
            pool_used=30_000_000_000,
        )
        # effective free = min(free, total - pool_used) = 10 GB -> budget 5 GB
        assert estimate_scan_batch_size((2048, 2048), np.complex128, "gpu") <= 16

    def test_idle_pool_cache_counts_as_available(self, monkeypatch):
        """Same pool-aware fix as estimate_potential_chunk_size: an idle,
        already-reserved pool cache must not be treated as scarce."""
        _install_fake_cupy(
            monkeypatch,
            free=1_000_000_000,
            total=40_000_000_000,
            pool_used=1_000_000_000,
            pool_free=28_000_000_000,
        )
        # Without pool_free: effective_free=1 GB -> a batch of 1.
        # With pool_free:    effective_free=29 GB -> budget 14.5 GB -> big batch.
        batch_size = estimate_scan_batch_size((2048, 2048), np.complex128, "gpu")
        assert batch_size >= 32

    def test_cpu_falls_back_to_chunk_size(self):
        assert estimate_scan_batch_size((2048, 2048), np.complex128, "cpu") >= 1


def _install_cupy_with_device_count(monkeypatch, get_device_count, mem_info=None):
    """Install a cupy stand-in whose device count comes from ``get_device_count``
    and whose ``Device().mem_info`` is ``mem_info`` (a callable) or raises."""

    class Device:
        @property
        def mem_info(self):
            if mem_info is None:
                raise AssertionError("memory probed on a machine without a device")
            return mem_info()

    fake = types.ModuleType("cupy")
    fake.get_default_memory_pool = lambda: types.SimpleNamespace(
        used_bytes=lambda: 0, free_bytes=lambda: 0
    )
    fake.cuda = cupy_cuda_stand_in(get_device_count)
    fake.cuda.Device = Device
    monkeypatch.setitem(sys.modules, "cupy", fake)


_ESTIMATORS = [
    lambda: estimate_scan_batch_size((480, 512), np.complex64, "gpu"),
    lambda: estimate_potential_chunk_size((480, 512), "gpu", np.dtype(np.float32)),
]


class TestMemoryProbeErrors:
    """The device estimators raise what CuPy raises, except when there is no device
    to ask."""

    @pytest.mark.parametrize("estimate", _ESTIMATORS, ids=["scan batch", "potential"])
    def test_a_failing_device_count_raises_every_time(self, monkeypatch, estimate):
        """CuPy's ``is_available()`` would answer False from the second call on."""

        def failing_count():
            raise CUDARuntimeErrorStandIn(*INSUFFICIENT_DRIVER_ERROR)

        _install_cupy_with_device_count(monkeypatch, failing_count)
        for _ in range(2):
            with pytest.raises(CUDARuntimeErrorStandIn, match="InsufficientDriver"):
                estimate()

    @pytest.mark.parametrize("estimate", _ESTIMATORS, ids=["scan batch", "potential"])
    def test_a_failing_memory_probe_raises(self, monkeypatch, estimate):
        def failing_mem_info():
            raise CUDARuntimeErrorStandIn(
                700, "cudaErrorIllegalAddress: an illegal memory access"
            )

        _install_cupy_with_device_count(monkeypatch, lambda: 1, failing_mem_info)
        with pytest.raises(CUDARuntimeErrorStandIn, match="IllegalAddress"):
            estimate()

    @pytest.mark.parametrize("no_device", ["missing", "no device"])
    def test_without_a_device_the_configured_chunk_size_is_used(
        self, monkeypatch, no_device
    ):
        if no_device == "missing":
            monkeypatch.setitem(sys.modules, "cupy", None)
        else:

            def no_device_count():
                raise CUDARuntimeErrorStandIn(*NO_DEVICE_ERROR)

            _install_cupy_with_device_count(monkeypatch, no_device_count)
        configured = parse_bytes(abtem.config.get("dask.chunk-size-gpu"))

        scan_batch, potential_chunk = (estimate() for estimate in _ESTIMATORS)

        assert scan_batch == configured // (480 * 512 * 8)
        assert potential_chunk == min(4096, configured // (480 * 512 * 4 * 2))


class TestChunkedSlicesCorrectness:
    """Verify that generate_chunked_slices reproduces generate_slices exactly."""

    def test_single_chunk_matches_build(self, si_potential):
        """Chunk size larger than total slices should match build()."""
        built = si_potential.build(lazy=False)
        chunks = list(
            si_potential.generate_chunked_slices(chunk_size=len(si_potential) + 1)
        )
        assert len(chunks) == 1
        assert np.allclose(chunks[0].array, built.array)

    def test_chunk_size_1_matches_generate_slices(self, si_potential):
        """Chunk size 1 should yield identical slices to generate_slices."""
        ref_slices = list(si_potential.generate_slices())
        chunked_slices = list(si_potential.generate_chunked_slices(chunk_size=1))

        assert len(ref_slices) == len(chunked_slices)
        for ref, chunked in zip(ref_slices, chunked_slices):
            assert np.allclose(ref.array, chunked.array)
            assert ref.slice_thickness == chunked.slice_thickness

    def test_various_chunk_sizes_match_build(self, si_potential):
        """All chunk sizes should reconstruct the same full potential."""
        built = si_potential.build(lazy=False)
        for chunk_size in (2, 3, 5, 7):
            chunks = list(si_potential.generate_chunked_slices(chunk_size=chunk_size))

            reconstructed = np.concatenate([c.array for c in chunks], axis=0)
            assert reconstructed.shape == built.array.shape, chunk_size
            assert np.allclose(reconstructed, built.array), chunk_size

    def test_exit_planes_preserved_across_chunks(self, si_potential_with_exit_planes):
        """Exit planes must be correctly assigned regardless of chunk boundaries."""
        potential = si_potential_with_exit_planes
        ref_exit_plane_after = potential._exit_plane_after

        for chunk_size in [2, 3, 5]:
            offset = 0
            for chunk in potential.generate_chunked_slices(chunk_size=chunk_size):
                n = len(chunk)
                expected = np.where(ref_exit_plane_after[offset : offset + n])[0]
                assert tuple(expected) == chunk.exit_planes, (
                    f"Exit planes mismatch at offset {offset} with "
                    f"chunk_size={chunk_size}"
                )
                offset += n
            assert offset == len(potential)

    def test_slice_thicknesses_preserved(self, si_potential):
        """Slice thicknesses must match the original across all chunks."""
        ref_thickness = si_potential.slice_thickness
        for chunk_size in [2, 4]:
            thicknesses = []
            for chunk in si_potential.generate_chunked_slices(chunk_size=chunk_size):
                thicknesses.extend(chunk.slice_thickness)
            assert tuple(thicknesses) == ref_thickness


class TestPotentialArrayChunkedSlices:
    """Verify chunked slices on pre-built PotentialArray."""

    def test_views_match_original(self, si_potential):
        """Chunks from PotentialArray should be views into the original array."""
        built = si_potential.build(lazy=False)

        for chunk_size in [3, 5]:
            reconstructed = np.concatenate(
                [c.array for c in built.generate_chunked_slices(chunk_size=chunk_size)],
                axis=0,
            )
            assert np.allclose(reconstructed, built.array)

    def test_dask_backed_potential_array(self, si_potential):
        """Chunked slices should also work on dask-backed PotentialArray."""
        built_lazy = si_potential.build(lazy=True)
        built_eager = si_potential.build(lazy=False)

        chunks_lazy = list(built_lazy.generate_chunked_slices(chunk_size=3))
        reconstructed = np.concatenate(
            [c.compute().array if hasattr(c, "compute") else c.array for c in chunks_lazy],
            axis=0,
        )
        assert np.allclose(reconstructed, built_eager.array)


class TestMultisliceWithChunking:
    """Verify that multislice results are identical with different chunk sizes."""

    def test_plane_wave_chunked_vs_unchunked(self, si_potential):
        """PlaneWave multislice must give identical results for all chunk sizes."""
        waves = PlaneWave(energy=200e3, gpts=si_potential.gpts)
        waves.grid.match(si_potential)

        # Reference: large chunk (all slices at once)
        ref = waves.multislice(
            si_potential, potential_chunk_size=len(si_potential) + 1, lazy=False
        )

        for chunk_size in (1, 2, 5, 100):
            result = waves.multislice(
                si_potential, potential_chunk_size=chunk_size, lazy=False
            )

            assert np.allclose(ref.array, result.array), (
                f"Mismatch with chunk_size={chunk_size}, "
                f"max diff={np.abs(ref.array - result.array).max()}"
            )

    @pytest.mark.usefixtures("normal_transmission_grid")
    def test_chunked_matches_prebuilt_potential_array(self, si_potential):
        """Chunked unbuilt potential must match passing a pre-built PotentialArray.

        This is stronger than comparing two chunked runs: the pre-built path
        exercises ``FieldArray.generate_chunked_slices`` (array-view slicing)
        while the unbuilt path exercises ``_FieldBuilder.generate_chunked_slices``
        (on-the-fly build). Agreement between the two confirms that neither
        chunker introduces numerical error relative to the underlying atom
        integration.
        """
        waves = PlaneWave(energy=200e3, gpts=si_potential.gpts)
        waves.grid.match(si_potential)

        prebuilt = si_potential.build(lazy=False)
        ref = waves.multislice(prebuilt, lazy=False)

        result = waves.multislice(si_potential, potential_chunk_size=3, lazy=False)

        assert np.allclose(ref.array, result.array, atol=1e-6), (
            f"Chunked unbuilt potential differs from pre-built reference; "
            f"max diff={np.abs(ref.array - result.array).max()}"
        )

    def test_exit_planes_with_chunking(self, si_potential_with_exit_planes):
        """Thickness series measurements must be identical with chunking."""
        potential = si_potential_with_exit_planes
        waves = PlaneWave(energy=200e3, gpts=potential.gpts)
        waves.grid.match(potential)

        ref = waves.multislice(
            potential, potential_chunk_size=len(potential) + 1, lazy=False
        )
        chunked = waves.multislice(potential, potential_chunk_size=3, lazy=False)

        assert ref.array.shape == chunked.array.shape
        assert np.allclose(ref.array, chunked.array), (
            f"Exit plane mismatch, max diff={np.abs(ref.array - chunked.array).max()}"
        )

    @pytest.mark.parametrize("lazy", [True, False])
    def test_lazy_vs_eager_with_chunking(self, si_potential, lazy):
        """Lazy and eager paths should give identical results with chunking."""
        waves = PlaneWave(energy=200e3, gpts=si_potential.gpts)
        waves.grid.match(si_potential)

        result = waves.multislice(
            si_potential, potential_chunk_size=3, lazy=lazy
        )
        if hasattr(result, "compute"):
            result = result.compute()

        ref = waves.multislice(
            si_potential, potential_chunk_size=len(si_potential) + 1, lazy=False
        )

        assert np.allclose(ref.array, result.array)

    @devices
    @pytest.mark.usefixtures("normal_transmission_grid")
    @pytest.mark.parametrize("lazy", [False, True], ids=["eager", "lazy"])
    @pytest.mark.parametrize("value", [None, -1], ids=repr)
    def test_multislice_with_an_invalid_slice_chunk_size_matches_auto(
        self, value, lazy, device
    ):
        """An invalid ``potential.slice-chunk-size`` chooses the size as "auto" does."""
        atoms = bulk("Si", cubic=True) * (1, 1, 2)
        potential = Potential(atoms, sampling=0.2, commensurate=False, device=device)

        def exit_wave():
            return (
                PlaneWave(energy=100e3, device=device)
                .multislice(potential, lazy=lazy)
                .compute()
                .array
            )

        expected = asnumpy(exit_wave())
        with abtem.config.set({"potential.slice-chunk-size": value}):
            with pytest.warns(UserWarning, match="potential.slice-chunk-size"):
                result = asnumpy(exit_wave())

        np.testing.assert_allclose(
            result, expected, rtol=0, atol=1e-6 * np.abs(expected).max()
        )


class TestDiskMeshgridIter:
    """Verify that disk_meshgrid_iter produces the same indices as disk_meshgrid."""

    def test_matches_disk_meshgrid(self):
        from abtem.core.grid import disk_meshgrid, disk_meshgrid_iter

        for r in (0, 1, 5, 20, 100):
            reference = disk_meshgrid(r)
            # Concatenate all chunks from the iterator.
            chunks = list(disk_meshgrid_iter(r, chunk_size=500))
            if len(chunks) == 0:
                result = np.empty((0, 2), dtype=np.int32)
            else:
                result = np.concatenate(chunks)

            assert result.dtype == np.int32, r
            assert result.shape[1] == 2, r

            # Sort both by (row, col) for comparison.
            ref_sorted = reference[np.lexsort((reference[:, 1], reference[:, 0]))]
            res_sorted = result[np.lexsort((result[:, 1], result[:, 0]))]
            np.testing.assert_array_equal(ref_sorted, res_sorted, err_msg=f"r={r}")

    def test_chunk_size_respected(self):
        from abtem.core.grid import disk_meshgrid_iter

        # r=50 → π*50² ≈ 7854 indices.
        # With chunk_size=1000 we expect ~8 chunks, each ≤ ~1100 entries
        # (one row can add up to 101 entries which may slightly exceed chunk_size).
        chunks = list(disk_meshgrid_iter(50, chunk_size=1000))
        assert len(chunks) >= 7
        # No chunk should be much larger than chunk_size + max row width.
        for c in chunks:
            assert c.shape[0] <= 1000 + 2 * 50 + 1


class TestFiniteProjectionChunked:
    """Verify finite projection builds correctly and is deterministic."""

    def test_finite_build_obeys_the_sum_rule(self):
        """The finite projection of 64 Si atoms must integrate to 64 F_Si(0).

        Oracle: the k = 0 sum rule int V d^3r = F(0), with F(0) the Lobato
        ``projected_scattering_factor`` at k = 0 (see test_potential_physics).
        Budget: default-cutoff truncation (<= 0.2 % for Si) plus the core-pixel
        discretisation, which test_potential_physics measures as <= 1.8 % of
        the atom's slice at dx = 0.1 A and shows to scale as dx^2 -- so
        <= 1.3 % of the total at dx = 0.085 A. Truncation only removes
        potential, so the result must be a deficit.
        """
        from abtem.parametrizations import LobatoParametrization

        atoms = si_cubic_atoms() * (2, 2, 2)
        pot = Potential(atoms, gpts=(128, 128), slice_thickness=2.0,
                        projection="finite")
        result = pot.build(lazy=False)
        total = float(result.array.sum()) * np.prod(pot.sampling)
        f0 = float(
            LobatoParametrization().projected_scattering_factor("Si")(
                np.array([0.0])
            )[0]
        )
        deficit = 1 - total / (len(atoms) * f0)
        assert -1e-3 < deficit < 1.5e-2, deficit

    def test_finite_chunked_slices_equal_the_unchunked_build(self):
        """Chunked slice generation must reproduce the one-shot build and the
        per-slice generator exactly, and a second build must be identical."""
        atoms = si_cubic_atoms() * (2, 2, 2)
        pot = Potential(atoms, gpts=(64, 64), slice_thickness=1.0,
                        projection="finite")
        reference = pot.build(lazy=False).array
        per_slice = np.concatenate([s.array for s in pot.generate_slices()])
        np.testing.assert_array_equal(per_slice, reference)
        for chunk_size in (1, 3, 5):
            chunked = np.concatenate(
                [c.array for c in pot.generate_chunked_slices(chunk_size=chunk_size)]
            )
            np.testing.assert_array_equal(chunked, reference)
        np.testing.assert_array_equal(pot.build(lazy=False).array, reference)
        lazy = pot.build(lazy=True).compute().array
        np.testing.assert_allclose(lazy, reference, rtol=0, atol=0)

    def test_finite_multislice_chunked(self):
        """Finite-projection multislice must be identical across chunk sizes."""
        atoms = si_cubic_atoms() * (2, 2, 4)
        pot = Potential(atoms, gpts=(64, 64), slice_thickness=2.0,
                        projection="finite")
        waves = PlaneWave(energy=200e3, gpts=pot.gpts)
        waves.grid.match(pot)

        ref = waves.multislice(pot, potential_chunk_size=len(pot) + 1, lazy=False)
        chunked = waves.multislice(pot, potential_chunk_size=2, lazy=False)
        np.testing.assert_allclose(ref.array, chunked.array, atol=1e-10)


def _frozen_phonon_crystal(
    num_configs,
    repetitions,
    unit_seed=1,
    device="cpu",
    projection="infinite",
    **kwargs,
):
    atoms = bulk("Si", cubic=True)
    if projection == "finite":
        # off the entrance and exit planes, which the surface correction warns of
        atoms.center(axis=2)
    unit = Potential(
        abtem.FrozenPhonons(atoms, num_configs, sigmas=0.1, seed=unit_seed),
        gpts=(16, 16),
        slice_thickness=2.0,  # 4 slices per unit, the atomic planes in their middle
        projection=projection,
        device=device,
    )
    return CrystalPotential(unit, repetitions, **kwargs)


class TestEnsembleChunksShareTheirMembers:
    """Each build of an ensemble made its members again, and sliced their atoms
    again, for every chunk: 193 times for one orientation of a 3DED series."""

    @staticmethod
    def _potential(device, num_configs=2):
        atoms = bulk("Si", cubic=True) * (2, 2, 3)
        return Potential(
            FrozenPhonons(atoms, num_configs, sigmas=0.05, seed=3),
            gpts=(32, 32),
            slice_thickness=1.0,
            device=device,
        )

    @devices
    def test_the_atoms_are_sliced_once_per_member_not_once_per_chunk(
        self, device, monkeypatch
    ):
        from abtem.potentials.iam import _FieldBuilderFromAtoms

        sliced = []
        prepare = _FieldBuilderFromAtoms._prepare_atoms

        def counting(self):
            sliced.append(self)
            return prepare(self)

        monkeypatch.setattr(_FieldBuilderFromAtoms, "_prepare_atoms", counting)
        potential = self._potential(device)

        chunks = list(potential.generate_chunked_slices(chunk_size=2))
        assert len(chunks) > 2
        assert len(sliced) == 2  # one per member of the ensemble

        # a direct build keeps making its own, as it always did
        potential.build(lazy=False)
        assert len(sliced) == 4

    @devices
    def test_the_chunks_equal_the_built_potential(self, device):
        potential = self._potential(device)
        built = asnumpy(potential.build(lazy=False).array)
        for chunk_size in (1, 2, 5, 100):
            chunked = np.concatenate(
                [
                    asnumpy(chunk.array)
                    for chunk in potential.generate_chunked_slices(
                        chunk_size=chunk_size
                    )
                ],
                axis=-3,
            )
            assert np.array_equal(chunked, built)

    def test_an_ensemble_of_one_still_chunks(self):
        potential = self._potential("cpu", num_configs=1)
        chunks = list(potential.generate_chunked_slices(chunk_size=3))
        assert np.array_equal(
            np.concatenate([asnumpy(c.array) for c in chunks], axis=-3),
            asnumpy(potential.build(lazy=False).array),
        )


_BUILD_ENTRIES = ("lazy_build", "eager_build")
_CHUNKER_ENTRIES = ("Potential", "CrystalPotential", "PotentialArray")


class TestLazyBuildChunksAlongSlices:
    """A lazy build puts ``max_batch`` slices in a dask chunk, along the slice axis,
    and the chunks compute to the eager build."""

    @staticmethod
    def _potential(device, phonons=None):
        atoms = bulk("Si", cubic=True) * (1, 1, 5)
        if phonons is not None:
            atoms = FrozenPhonons(atoms, phonons, sigmas=0.05, seed=3)
        # 20 slices, which neither 3 nor 8, the batch sizes below, divides
        return Potential(atoms, gpts=(32, 32), slice_thickness=2.0, device=device)

    @devices
    @pytest.mark.parametrize(
        "max_batch, expected",
        [
            (1, (1,) * 20),
            (3, (2, 3, 3, 3, 3, 3, 3)),
            (8, (6, 7, 7)),
            pytest.param(20, (20,), id="20-guard"),
            pytest.param(100, (20,), id="100-guard"),
        ],
    )
    def test_max_batch_slices_per_chunk(self, device, max_batch, expected):
        """The cases that put the whole range in one chunk (20 and 100) are guards:
        they pass on dev, which ignores ``max_batch``."""
        potential = self._potential(device)
        assert len(potential) == 20

        built = potential.build(lazy=True, max_batch=max_batch)

        assert built.array.chunks == (expected, (32,), (32,))

    @devices
    def test_auto_follows_the_slice_chunk_size_configuration(self, device):
        potential = self._potential(device)

        with abtem.config.set({"potential.slice-chunk-size": 3}):
            auto = potential.build(lazy=True, max_batch="auto")

        assert auto.array.chunks[0] == (2, 3, 3, 3, 3, 3, 3)

    @devices
    def test_the_default_is_one_chunk_and_asks_for_no_estimate(
        self, device, monkeypatch
    ):
        """Guard: the default keeps the whole slice range in one chunk, whatever
        ``potential.slice-chunk-size`` says, without estimating a chunk size."""

        def estimate(*args, **kwargs):
            raise AssertionError("the default build estimated a chunk size")

        monkeypatch.setattr("abtem.core.chunks.estimate_potential_chunk_size", estimate)
        potential = self._potential(device)

        with abtem.config.set({"potential.slice-chunk-size": 4}):
            default = potential.build(lazy=True)
            crystal = CrystalPotential(potential, repetitions=(1, 1, 2)).build(
                lazy=True
            )

        assert default.array.chunks[0] == (20,)
        assert crystal.array.chunks[0] == (40,)

    @devices
    @pytest.mark.parametrize("phonons", [None, 3], ids=["plain", "frozen_phonons"])
    @pytest.mark.parametrize(
        "max_batch, num_chunks",
        [(1, 20), (3, 7), pytest.param(100, 1, id="100-1-guard")],
    )
    def test_the_chunks_compute_to_the_eager_build(
        self, device, phonons, max_batch, num_chunks
    ):
        """The case of one chunk (``max_batch=100``) is a guard: it passes on dev."""
        potential = self._potential(device, phonons)
        eager = potential.build(lazy=False)

        built = potential.build(lazy=True, max_batch=max_batch)

        # the ensemble axis keeps its chunks, the slice axis is chunked
        whole = potential.build(lazy=True, max_batch=100)
        assert built.array.chunks[:-3] == whole.array.chunks[:-3]
        assert len(built.array.chunks[-3]) == num_chunks
        assert built.exit_planes == eager.exit_planes
        assert built.slice_thickness == eager.slice_thickness
        assert built.ensemble_axes_metadata == eager.ensemble_axes_metadata
        np.testing.assert_array_equal(
            asnumpy(built.compute().array), asnumpy(eager.array)
        )

    def test_an_empty_range_is_one_empty_chunk(self):
        """Guard: an empty slice range stays one empty chunk, as on dev."""
        built = self._potential("cpu").build(2, 2, lazy=True)

        assert built.array.chunks == ((0,), (32,), (32,))
        assert built.compute().shape == (0, 32, 32)

    @devices
    @pytest.mark.parametrize(
        "algorithm",
        [FourierMultislice(), RealSpaceMultislice(expansion_scope="full")],
        ids=["fourier", "realspace_full"],
    )
    def test_multislice_of_the_chunks_equals_multislice_of_the_eager_build(
        self, device, algorithm
    ):
        """A lazily built potential in several slice chunks gives the exit waves of
        the eager build, with an exit plane inside a chunk (2) and one at the end of
        another (13). The chunks assertion fails on dev; the equality of the exit
        waves is a guard, which passes there."""
        atoms = bulk("Si", cubic=True) * (1, 1, 5)
        potential = Potential(
            atoms,
            gpts=(32, 32),
            slice_thickness=2.0,
            exit_planes=(2, 13, 19),
            device=device,
        )
        waves = PlaneWave(
            energy=100e3, gpts=(32, 32), extent=potential.extent, device=device
        )
        expected = asnumpy(
            waves.multislice(
                potential.build(lazy=False), algorithm=algorithm, lazy=False
            ).array
        )

        built = potential.build(lazy=True, max_batch=3)
        assert built.array.chunks[0] == (2, 3, 3, 3, 3, 3, 3)
        result = asnumpy(
            waves.multislice(built, algorithm=algorithm, lazy=True).compute().array
        )

        assert result.shape[0] == 3
        np.testing.assert_allclose(
            result, expected, rtol=0, atol=1e-6 * np.abs(expected).max()
        )

    @devices
    @pytest.mark.parametrize("cls", [MagneticField, VectorPotential])
    def test_a_field_with_components_is_chunked_along_its_slices(self, cls, device):
        field = cls(
            _fe_atoms_with_moments(), gpts=(16, 20), num_slices=4, device=device
        )
        eager = field.build(lazy=False)

        built = field.build(lazy=True, max_batch=3)

        assert built.array.chunks == ((2, 2), (3,), (16,), (20,))
        np.testing.assert_array_equal(
            asnumpy(built.compute().array), asnumpy(eager.array)
        )

    @devices
    def test_a_crystal_is_chunked_along_its_slices(self, device):
        unit = Potential(
            si_cubic_atoms(), gpts=(32, 32), slice_thickness=2.0, device=device
        )
        crystal = CrystalPotential(unit, repetitions=(2, 2, 10))
        assert len(crystal) == 40
        eager = crystal.build(lazy=False)

        built = crystal.build(lazy=True, max_batch=15)

        assert built.array.chunks == ((13, 13, 14), (64,), (64,))
        np.testing.assert_array_equal(
            asnumpy(built.compute().array), asnumpy(eager.array)
        )

        with abtem.config.set({"potential.slice-chunk-size": 7}):
            auto = crystal.build(lazy=True, max_batch="auto")
        assert auto.array.chunks[0] == (6, 6, 7, 7, 7, 7)

    def test_auto_prices_the_members_of_one_chunk(self, monkeypatch):
        """A lazy chunk holds one member of an ensemble, which the size of "auto"
        prices; ``generate_chunked_slices`` prices every member."""
        shapes = []

        def estimate(slice_shape, device="cpu", dtype=None):
            shapes.append(tuple(slice_shape))
            return max(1, 1300 // int(np.prod(slice_shape)))

        monkeypatch.setattr("abtem.core.chunks.estimate_potential_chunk_size", estimate)
        potential = Potential(
            FrozenPhonons(bulk("Si", cubic=True) * (1, 1, 2), 3, sigmas=0.05, seed=3),
            gpts=(16, 20),
            slice_thickness=2.0,
        )
        assert len(potential) == 8

        potential.build(lazy=True, max_batch="auto")
        # the built potential holds the slices on the finer grid too
        assert shapes == [(1,) + potential._finer_gpts()]

        shapes.clear()
        built = potential._on_own_grid().build(lazy=True, max_batch="auto")

        assert shapes == [(1, 16, 20)]
        assert built.array.chunks == ((1, 1, 1), (4, 4), (16,), (20,))

        shapes.clear()
        chunks = list(potential.generate_chunked_slices())

        assert shapes == [(3, 16, 20)]
        assert [len(chunk) for chunk in chunks] == [1] * 8

    @pytest.mark.parametrize(
        "entry, bad",
        [
            (entry, bad)
            for bad in (0, -1, 2.5, "fast", "AUTO", True, False)
            for entry in _BUILD_ENTRIES + _CHUNKER_ENTRIES
        ]
        + [(entry, None) for entry in _CHUNKER_ENTRIES],
        ids=lambda value: repr(value) if not isinstance(value, str) else value,
    )
    def test_a_wrong_chunk_size_names_the_value(self, entry, bad):
        """Only a positive integer and the lowercase ``"auto"`` are sizes, by every
        build and every ``generate_chunked_slices``, which raise at the call: the
        generators are not iterated. ``None`` is a size of a build only."""
        potential = self._potential("cpu")
        crystal = CrystalPotential(
            Potential(si_cubic_atoms(), gpts=(16, 16), slice_thickness=2.0),
            repetitions=(1, 1, 2),
        )
        chunkers = {
            "lazy_build": lambda: potential.build(lazy=True, max_batch=bad),
            "eager_build": lambda: potential.build(lazy=False, max_batch=bad),
            "Potential": lambda: potential.generate_chunked_slices(chunk_size=bad),
            "CrystalPotential": lambda: crystal.generate_chunked_slices(chunk_size=bad),
            "PotentialArray": lambda: potential.build(
                lazy=False
            ).generate_chunked_slices(chunk_size=bad),
        }

        with pytest.raises(ValueError, match=re.escape(repr(bad))):
            chunkers[entry]()

    @pytest.mark.filterwarnings("ignore:mixing='phase_scramble'")
    @pytest.mark.parametrize("lazy", [False, True], ids=["eager", "lazy"])
    @pytest.mark.parametrize(
        "kind",
        ["Potential", "CrystalPotential", "PotentialArray", "PhaseScrambledCrystal"],
    )
    def test_multislice_refuses_a_wrong_potential_chunk_size_at_the_call(
        self, kind, lazy
    ):
        """A lazy multislice raises when it is called, not at ``compute()``; a
        phase-scrambled crystal does not read the size and is refused too."""
        unit = Potential(si_cubic_atoms(), gpts=(16, 16), slice_thickness=2.0)
        phonon_unit = Potential(
            FrozenPhonons(si_cubic_atoms(), 2, sigmas=0.05, seed=1),
            gpts=(16, 16),
            slice_thickness=2.0,
        )
        potential = {
            "Potential": unit,
            "CrystalPotential": CrystalPotential(unit, repetitions=(1, 1, 2)),
            "PotentialArray": unit.build(lazy=False),
            "PhaseScrambledCrystal": CrystalPotential(
                phonon_unit, repetitions=(1, 1, 2), mixing="phase_scramble"
            ),
        }[kind]
        waves = PlaneWave(energy=100e3, gpts=(16, 16), extent=potential.extent)

        with pytest.raises(ValueError, match="got 0"):
            waves.multislice(potential, potential_chunk_size=0, lazy=lazy)

    @devices
    @pytest.mark.parametrize("seeds", [(5,), (5, 6, 7)], ids=["1_member", "3_members"])
    def test_a_frozen_phonon_crystal_is_chunked_like_it_is_built(self, device, seeds):
        """A crystal of 1 or 3 members, each drawing a mosaic from a pool of 4
        configurations over the 4 lateral tiles; the chunks equal the eager build
        exactly. The chunks assertion fails on dev; the equality is a guard of the
        chunked build."""
        crystal = _frozen_phonon_crystal(
            4, (2, 2, 2), device=device, seeds=seeds, mixing="random"
        )
        assert len(crystal) == 8
        assert crystal.ensemble_shape == (len(seeds),)
        eager = crystal.build(lazy=False)

        built = crystal.build(lazy=True, max_batch=3)

        assert built.array.chunks[-3] == (2, 3, 3)
        assert built.shape == eager.shape == (len(seeds), 8, 32, 32)
        np.testing.assert_array_equal(
            asnumpy(built.compute().array), asnumpy(eager.array)
        )

    @devices
    def test_frozen_phonons_with_exit_planes_are_chunked_like_they_are_built(
        self, device
    ):
        """The chunks assertion fails on dev; the values, exit planes and ensemble
        shape are guards of the chunked build."""
        potential = Potential(
            FrozenPhonons(bulk("Si", cubic=True) * (1, 1, 3), 3, sigmas=0.05, seed=3),
            gpts=(16, 16),
            slice_thickness=2.0,
            exit_planes=(2, 7, 11),
            device=device,
        )
        assert len(potential) == 12
        eager = potential.build(lazy=False)

        built = potential.build(lazy=True, max_batch=4)

        assert built.array.chunks[-3] == (4, 4, 4)
        assert built.exit_planes == eager.exit_planes == (2, 7, 11)
        assert built.ensemble_shape == eager.ensemble_shape == (3,)
        np.testing.assert_array_equal(
            asnumpy(built.compute().array), asnumpy(eager.array)
        )

    @staticmethod
    def _chunked_and_eager_array(device):
        atoms = ase.Atoms("Si", positions=[(2.0, 2.0, 1.0)], cell=(4, 4, 3), pbc=True)
        potential = Potential(atoms, gpts=32, slice_thickness=1.0, device=device)
        chunked = potential.build(lazy=True, max_batch=2)
        assert len(chunked.array.chunks[0]) == 2
        return chunked, potential.build(lazy=False)

    @devices
    def test_a_chunked_potential_array_gives_the_prism_s_matrix_of_the_eager_one(
        self, device
    ):
        """Chunks assertion in the helper fails on dev; the equality is a guard."""
        chunked, eager = self._chunked_and_eager_array(device)

        def run(potential):
            s_matrix = abtem.SMatrix(
                energy=100e3, semiangle_cutoff=20, potential=potential, interpolation=2
            )
            return asnumpy(s_matrix.build(lazy=True).compute().array)

        np.testing.assert_array_equal(run(chunked), run(eager))

    @devices
    def test_a_chunked_potential_array_gives_the_real_space_exit_wave_of_the_eager_one(
        self, device
    ):
        """Chunks assertion in the helper fails on dev; the equality is a guard."""
        chunked, eager = self._chunked_and_eager_array(device)
        waves = PlaneWave(energy=100e3, gpts=32, extent=4.0, device=device)

        def run(potential):
            return asnumpy(
                waves.multislice(potential, algorithm=RealSpaceMultislice(), lazy=True)
                .compute()
                .array
            )

        np.testing.assert_array_equal(run(chunked), run(eager))


class TestCrystalPotentialChunking:
    """Verify that CrystalPotential generates the correct slices when chunked."""

    @pytest.fixture
    def crystal_potential(self):
        """Si CrystalPotential: 4×4 xy tiles, 10 z-reps → 30 slices."""
        atoms = si_cubic_atoms()
        unit = Potential(atoms, gpts=(32, 32), slice_thickness=2.0)
        return CrystalPotential(unit, repetitions=(4, 4, 10))

    def test_total_slice_count(self, crystal_potential):
        """CrystalPotential must report the correct total slice count."""
        unit_slices = len(crystal_potential.potential_unit)
        assert len(crystal_potential) == unit_slices * crystal_potential.repetitions[2]

    def test_chunked_slices_correct_total(self, crystal_potential):
        """Sum of chunk lengths must equal len(potential), not a multiple."""
        for chunk_size in [1, 3, 5, len(crystal_potential)]:
            chunks = list(crystal_potential.generate_chunked_slices(chunk_size=chunk_size))
            total = sum(len(c) for c in chunks)
            assert total == len(crystal_potential), (
                f"chunk_size={chunk_size}: got {total} slices, "
                f"expected {len(crystal_potential)}"
            )

    def test_chunked_multislice_matches_full(self, crystal_potential):
        """Multislice through CrystalPotential must be identical for all chunk sizes."""
        waves = PlaneWave(energy=200e3, gpts=crystal_potential.gpts)
        waves.grid.match(crystal_potential)

        ref = waves.multislice(
            crystal_potential,
            potential_chunk_size=len(crystal_potential) + 1,
            lazy=False,
        )
        for chunk_size in (1, 3, 5):
            chunked = waves.multislice(
                crystal_potential,
                potential_chunk_size=chunk_size,
                lazy=False,
            )
            assert np.allclose(ref.array, chunked.array), (
                f"chunk_size={chunk_size}: "
                f"max diff={np.abs(ref.array - chunked.array).max()}"
            )

    def test_crystal_matches_explicit_supercell(self):
        """CrystalPotential multislice result must match an explicit supercell Potential."""
        atoms_unit = si_cubic_atoms()
        unit = Potential(atoms_unit, gpts=(32, 32), num_slices=3)
        crys = CrystalPotential(unit, repetitions=(2, 2, 3))

        atoms_full = si_cubic_atoms() * (2, 2, 3)
        full = Potential(atoms_full, gpts=(64, 64), num_slices=9)

        waves = PlaneWave(energy=200e3, gpts=crys.gpts)
        waves.grid.match(crys)

        ref = waves.multislice(full, lazy=False)
        result = waves.multislice(crys, lazy=False)

        # Numerical agreement: same physics, different code path.
        assert np.allclose(ref.array, result.array, atol=1e-5), (
            f"max diff={np.abs(ref.array - result.array).max()}"
        )

    def test_slice_range_within_z_rep(self, crystal_potential):
        """generate_slices with first/last slice within one z-rep must work."""
        unit_slices = len(crystal_potential.potential_unit)
        first, last = 1, unit_slices  # second slice onward in first z-rep
        slices = list(crystal_potential.generate_slices(first, last))
        assert len(slices) == last - first

    def test_slice_range_spanning_z_reps(self, crystal_potential):
        """generate_slices spanning multiple z-reps must return the right count."""
        unit_slices = len(crystal_potential.potential_unit)
        first = unit_slices - 1
        last = unit_slices + 2
        slices = list(crystal_potential.generate_slices(first, last))
        assert len(slices) == last - first

    def test_generate_chunked_slices_no_list_accumulation(self, crystal_potential):
        """Each chunk must be a single contiguous array, not a concatenation artefact.

        The override pre-allocates and fills in-place, so each chunk array
        must have exactly chunk_size slices — never more.
        """
        chunk_size = 3
        for chunk in crystal_potential.generate_chunked_slices(chunk_size=chunk_size):
            assert chunk.array.shape[0] <= chunk_size

    def test_single_configuration_chunks_hold_no_tiled_unit(self):
        """A unit with one configuration is tiled into each chunk: no tiled copy
        of the unit's slices is kept across z-repetitions."""
        import tracemalloc

        unit = Potential(
            si_cubic_atoms(), gpts=(24, 32), slice_thickness=0.5
        ).build(lazy=False)
        crystal = CrystalPotential(unit, repetitions=(4, 3, 3))
        slice_bytes = np.prod(crystal.gpts) * unit.array.dtype.itemsize

        tracemalloc.start()
        for chunk in crystal.generate_chunked_slices(chunk_size=1):
            del chunk
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()

        # two chunks and the temporaries of one tile; the 11 tiled unit slices
        # would add 11
        assert peak < 6 * slice_bytes, peak / slice_bytes

    def test_dtype_follows_precision_config(self, crystal_potential):
        """Chunk dtype must reflect the abtem precision config (float32 / float64)."""
        for precision, expected in [("float32", np.float32), ("float64", np.float64)]:
            with abtem_config.set({"precision": precision}):
                # Re-build inside the config context so the unit is built at
                # the configured precision.
                atoms = si_cubic_atoms()
                unit = Potential(atoms, gpts=(32, 32), slice_thickness=2.0)
                crys = CrystalPotential(unit, repetitions=(4, 4, 10))
                chunks = list(crys.generate_chunked_slices(chunk_size=4))
                for chunk in chunks:
                    assert chunk.array.dtype == expected, (
                        f"precision={precision}: got {chunk.array.dtype}"
                    )

    def test_multislice_float64_matches_float32(self, crystal_potential):
        """Multislice at float64 must agree with float32 to within tolerances."""
        waves32 = PlaneWave(energy=200e3, gpts=crystal_potential.gpts)
        waves32.grid.match(crystal_potential)

        with abtem_config.set({"precision": "float32"}):
            atoms = si_cubic_atoms()
            unit32 = Potential(atoms, gpts=(32, 32), slice_thickness=2.0)
            crys32 = CrystalPotential(unit32, repetitions=(4, 4, 10))
            result32 = waves32.multislice(crys32, lazy=False)

        with abtem_config.set({"precision": "float64"}):
            atoms = si_cubic_atoms()
            unit64 = Potential(atoms, gpts=(32, 32), slice_thickness=2.0)
            crys64 = CrystalPotential(unit64, repetitions=(4, 4, 10))
            result64 = waves32.multislice(crys64, lazy=False)

        assert np.allclose(
            np.abs(result32.array), np.abs(result64.array), atol=1e-4
        ), f"max diff: {np.abs(np.abs(result32.array) - np.abs(result64.array)).max()}"

    # A pool of 3 is smaller than the 6 lateral tiles of (2, 3, .), which
    # enlarges it.
    @pytest.mark.filterwarnings("ignore:frozen-phonon pool .* is smaller:UserWarning")
    @pytest.mark.parametrize("num_configs", [1, 3, 12])
    @pytest.mark.parametrize("repetitions", [(2, 3, 2), (3, 1, 3)])
    @devices
    def test_frozen_phonon_chunks_equal_generate_slices(
        self, num_configs, repetitions, device
    ):
        """The chunks hold the slices of generate_slices: the member's reseeded
        pool, the balanced draws and the lateral mosaic."""
        # One seeded crystal serves every case: each generator call on it draws
        # the same member, as when each case built its own crystal.
        crystal = _frozen_phonon_crystal(
            num_configs, repetitions, device=device, seeds=(5,)
        )
        for slice_range in [(0, None), (3, 7)]:
            expected = np.stack(
                [asnumpy(s.array[0]) for s in crystal.generate_slices(*slice_range)]
            )
            for chunk_size in [1, 3, 5, 100]:
                case = f"slice_range={slice_range}, chunk_size={chunk_size}"
                chunks = list(
                    crystal.generate_chunked_slices(*slice_range, chunk_size=chunk_size)
                )

                assert all(len(chunk) <= chunk_size for chunk in chunks), case
                np.testing.assert_array_equal(
                    np.concatenate([asnumpy(chunk.array) for chunk in chunks]),
                    expected,
                    err_msg=case,
                )

    @pytest.mark.filterwarnings("ignore:frozen-phonon pool .* is smaller:UserWarning")
    def test_frozen_phonon_chunks_come_from_one_generate_slices_call(
        self, monkeypatch
    ):
        """One generator serves all chunks: the pool is built once, and an
        unseeded crystal is not drawn anew for every chunk."""
        crystal = _frozen_phonon_crystal(3, (2, 3, 2))
        calls = []
        generate_slices = CrystalPotential.generate_slices

        def counting(self, *args, **kwargs):
            calls.append(args)
            return generate_slices(self, *args, **kwargs)

        monkeypatch.setattr(CrystalPotential, "generate_slices", counting)

        chunks = list(crystal.generate_chunked_slices(chunk_size=1))

        assert len(chunks) == len(crystal) == 8
        assert len(calls) == 1

    @pytest.mark.usefixtures("normal_transmission_grid")
    @pytest.mark.parametrize("lazy", [False, True])
    def test_frozen_phonon_multislice_matches_the_built_crystal(self, lazy):
        """Simulating the crystal directly and simulating crystal.build() use
        the same crystal, for every member and exit plane, with chunk
        boundaries that do not align with the unit cell."""

        def crystal():
            return _frozen_phonon_crystal(
                6,
                (2, 3, 2),
                num_frozen_phonons=2,
                seeds=(5, 6),
                exit_planes=3,
                ensemble_mean=False,
            )

        def run(potential, lazy):
            waves = PlaneWave(energy=100e3).multislice(
                potential, lazy=lazy, potential_chunk_size=3
            )
            return waves.compute(scheduler="synchronous").array if lazy else waves.array

        expected = run(crystal().build(lazy=False), lazy=False)
        result = run(crystal(), lazy=lazy)

        # 2 members, the entrance plane and 3 exit planes, 2 x 16 by 3 x 16 points
        assert result.shape == expected.shape == (2, 4, 32, 48)
        np.testing.assert_allclose(
            result, expected, rtol=0, atol=1e-5 * np.abs(expected).max()
        )

    @pytest.mark.usefixtures("normal_transmission_grid")
    def test_frozen_phonon_prism_matches_the_built_crystal(self):
        """PRISM builds its S-matrix through the same chunked slices."""

        def scan(potential):
            return (
                abtem.SMatrix(
                    potential=potential,
                    energy=100e3,
                    semiangle_cutoff=15,
                    interpolation=1,
                )
                .scan(
                    scan=abtem.GridScan((0, 0), (2, 2), gpts=(2, 3)),
                    detectors=abtem.AnnularDetector(10, 30),
                    lazy=False,
                )
                .array
            )

        def crystal():
            return _frozen_phonon_crystal(
                6, (2, 3, 2), num_frozen_phonons=2, seeds=(5, 6)
            )

        expected = scan(crystal().build(lazy=False))
        np.testing.assert_allclose(
            scan(crystal()), expected, rtol=0, atol=1e-5 * np.abs(expected).max()
        )

    @pytest.mark.parametrize(
        "root", ["seeds", "frozen phonons", "built ensemble", "lazy built ensemble"]
    )
    def test_a_crystal_is_one_crystal_in_every_scan_block(self, root):
        """Identical probe positions in different lazy blocks see one crystal,
        whichever of the crystal's seeds, the unit's frozen phonons, or a seed
        drawn at construction sets its mosaic."""
        crystal = _frozen_phonon_crystal(
            8, (2, 3, 3), seeds=(5,) if root == "seeds" else None
        )
        if root == "built ensemble":
            crystal = CrystalPotential(
                crystal.potential_unit.build(lazy=False), crystal.repetitions
            )
        elif root == "lazy built ensemble":
            crystal = CrystalPotential(
                crystal.potential_unit.build(lazy=True), crystal.repetitions
            )
        scan = abtem.CustomScan(np.array([[1.0, 1.0]] * 4))

        # a slice budget below the crystal's 12 slices: one multislice per block
        with abtem.config.set({"potential.slice-chunk-size": 2}):
            measurement = abtem.Probe(energy=100e3, semiangle_cutoff=20).scan(
                crystal,
                scan=scan,
                detectors=abtem.AnnularDetector(10, 30),
                lazy=True,
                max_batch=1,
            )
            assert measurement.array.numblocks[-1] == 4
            values = np.asarray(measurement.compute(scheduler="synchronous").array)

        assert values.shape == (4,)
        np.testing.assert_allclose(
            values, values[0], rtol=0, atol=1e-6 * np.abs(values).max()
        )

    def test_an_unseeded_crystal_backscatters_as_it_builds(self):
        """The backward pass of full-expansion backscattering, which calls
        generate_slices again, sees the crystal of the forward pass."""
        from abtem.multislice import RealSpaceMultislice

        def crystal():
            return _frozen_phonon_crystal(6, (2, 3, 2), exit_planes=1)

        def run(potential, lazy):
            result = PlaneWave(energy=100e3).multislice(
                potential,
                lazy=lazy,
                algorithm=RealSpaceMultislice(order=3, expansion_scope="full"),
                return_backscattered=True,
            )
            if lazy:
                result = [r.compute(scheduler="synchronous") for r in result]
            return [np.asarray(r.array) for r in result]

        # Lazy only: each block runs the eager multislice_and_detect on the
        # unbuilt crystal; the eager run of the built crystal is the reference.
        expected = run(crystal().build(lazy=False), lazy=False)
        result = run(crystal(), lazy=True)

        assert len(result) == len(expected) == 2
        for r, e in zip(result, expected):
            assert r.shape == e.shape
            np.testing.assert_allclose(r, e, rtol=0, atol=1e-6 * np.abs(e).max())

    @pytest.mark.parametrize(
        "kwargs", [{}, {"num_frozen_phonons": 2}], ids=["single", "ensemble"]
    )
    def test_a_seeded_unit_makes_the_crystal_reproducible(self, kwargs):
        """Separately constructed crystals of a seeded unit give one result,
        eager or lazy, for any number of scan blocks."""

        def scan(lazy, max_batch):
            crystal = _frozen_phonon_crystal(
                6, (2, 3, 2), ensemble_mean=False, **kwargs
            )
            with abtem.config.set({"potential.slice-chunk-size": 2}):
                measurement = abtem.Probe(energy=100e3, semiangle_cutoff=20).scan(
                    crystal,
                    scan=abtem.GridScan((0, 0), (3, 3), gpts=(3, 2)),
                    detectors=abtem.AnnularDetector(10, 30),
                    lazy=lazy,
                    max_batch=max_batch,
                )
                if lazy:
                    measurement = measurement.compute(scheduler="threads")
            return np.asarray(measurement.array)

        expected = scan(False, 6)
        for lazy, max_batch in [(False, 6), (True, 1), (True, 4)]:
            result = scan(lazy, max_batch)
            assert result.shape == expected.shape
            np.testing.assert_allclose(
                result, expected, rtol=0, atol=1e-6 * np.abs(expected).max()
            )

    @pytest.mark.parametrize(
        "num_configs, repetitions, kwargs, expected",
        [
            (
                6,
                (2, 3, 2),
                dict(seeds=(5, 6)),
                [
                    [[[1, 4, 2], [3, 5, 0]], [[4, 0, 1], [3, 2, 5]]],
                    [[[2, 3, 0], [5, 4, 1]], [[4, 0, 2], [1, 5, 3]]],
                ],
            ),
            (
                12,
                (2, 3, 2),
                dict(num_frozen_phonons=2, seeds=11),
                [
                    [[[7, 11, 5], [8, 2, 3]], [[4, 10, 1], [9, 6, 0]]],
                    [[[0, 10, 2], [6, 3, 9]], [[7, 11, 5], [8, 4, 1]]],
                ],
            ),
            (
                4,
                (3, 1, 3),
                dict(seeds=(7,)),
                [[[[0], [3], [1]], [[0], [2], [3]], [[1], [2], [0]]]],
            ),
        ],
        ids=["seeds", "master seed", "one seed"],
    )
    def test_explicit_seeds_draw_the_same_mosaic(
        self, num_configs, repetitions, kwargs, expected
    ):
        """The pool configuration of every tile, pinned for explicit seeds."""
        crystal = _frozen_phonon_crystal(num_configs, repetitions, **kwargs)
        np.testing.assert_array_equal(_drawn_tiles(crystal), expected)

    @pytest.mark.parametrize(
        "num_configs, repetitions, kwargs, expected",
        [
            (
                6,
                (2, 3, 2),
                {},
                [[[[5, 4, 2], [0, 1, 3]], [[5, 2, 0], [3, 1, 4]]]],
            ),
            (
                12,
                (2, 3, 2),
                dict(num_frozen_phonons=2),
                [
                    [[[8, 3, 7], [5, 2, 1]], [[11, 9, 4], [0, 10, 6]]],
                    [[[1, 0, 6], [8, 7, 9]], [[2, 11, 10], [3, 5, 4]]],
                ],
            ),
        ],
        ids=["single", "ensemble"],
    )
    def test_a_seeded_unit_draws_a_pinned_mosaic(
        self, num_configs, repetitions, kwargs, expected
    ):
        """Without seeds on the crystal, the seed of the unit's frozen phonons
        fixes the pool configuration of every tile, in every session."""
        crystal = _frozen_phonon_crystal(num_configs, repetitions, **kwargs)
        np.testing.assert_array_equal(_drawn_tiles(crystal), expected)

    def test_explicit_seeds_take_precedence_over_the_unit_seed(self):
        a = _frozen_phonon_crystal(6, (2, 3, 2), unit_seed=1, seeds=(5, 6))
        b = _frozen_phonon_crystal(6, (2, 3, 2), unit_seed=2, seeds=(5, 6))
        np.testing.assert_array_equal(
            a.build(lazy=False).array, b.build(lazy=False).array
        )

        unit = _frozen_phonon_crystal(6, (1, 1, 1)).potential_unit.build(lazy=False)
        a = CrystalPotential(unit, (2, 3, 2), seeds=(5, 6))
        b = CrystalPotential(unit, (2, 3, 2), seeds=(5, 6))
        np.testing.assert_array_equal(
            a.build(lazy=False).array, b.build(lazy=False).array
        )

    @pytest.mark.parametrize(
        "seeds, expected", [(5, (5,)), ([5, 6], (5, 6))], ids=["int", "list"]
    )
    def test_seeds_take_an_int_or_a_list(self, seeds, expected):
        crystal = _frozen_phonon_crystal(6, (2, 3, 2), seeds=seeds)

        assert crystal.seeds == expected
        np.testing.assert_array_equal(
            crystal.build(lazy=False).array,
            _frozen_phonon_crystal(6, (2, 3, 2), seeds=expected)
            .build(lazy=False)
            .array,
        )

    def test_two_crystals_of_one_built_ensemble_are_different_crystals(self):
        """A crystal of a unit without frozen phonons draws its seed when it is
        created: a copy is the same crystal, another construction is not."""
        from dask.base import tokenize

        unit = _frozen_phonon_crystal(6, (1, 1, 1)).potential_unit.build(lazy=False)
        a = CrystalPotential(unit, (2, 3, 2))
        b = CrystalPotential(unit, (2, 3, 2))

        assert a == a.copy()
        assert tokenize(a) == tokenize(a.copy())
        assert a != b
        assert tokenize(a) != tokenize(b)
        assert not np.array_equal(a.build(lazy=False).array, b.build(lazy=False).array)

    def test_two_crystals_of_one_frozen_phonon_unit_are_one_crystal(self):
        unit = _frozen_phonon_crystal(6, (1, 1, 1)).potential_unit
        a = CrystalPotential(unit, (2, 3, 2))
        b = CrystalPotential(unit, (2, 3, 2))

        assert a == b
        np.testing.assert_array_equal(
            a.build(lazy=False).array, b.build(lazy=False).array
        )

    def test_roots_that_differ_by_a_small_relative_amount_are_different_crystals(self):
        """The root seed is compared exactly, not to a relative tolerance."""
        unit = _frozen_phonon_crystal(6, (1, 1, 1)).potential_unit.build(lazy=False)
        a = CrystalPotential(unit, (2, 3, 2))
        b = a.copy()
        b._root_seed = a._root_seed + a._root_seed // 10**9

        assert a != b
        assert a == a.copy()

    def test_a_rebuilt_crystal_takes_its_root_seed_without_drawing_one(
        self, monkeypatch
    ):
        """A lazy block rebuilds the crystal with the root seed of the original,
        and draws no fresh one."""
        unit = _frozen_phonon_crystal(6, (1, 1, 1)).potential_unit.build(lazy=False)
        crystal = CrystalPotential(unit, (2, 3, 2))
        args = crystal._partition_args(lazy=False)

        drawn = []
        seed_sequence = np.random.SeedSequence

        def counting_seed_sequence(entropy=None, **kwargs):
            if entropy is None:
                drawn.append(None)
            return seed_sequence(entropy, **kwargs)

        monkeypatch.setattr(np.random, "SeedSequence", counting_seed_sequence)
        rebuilt = crystal._from_partitioned_args()(*args).item()

        assert rebuilt == crystal
        assert drawn == []

    @pytest.mark.parametrize("seeds", [None, (5, 6)], ids=["unseeded", "seeded"])
    def test_a_crystal_whose_pickle_lacks_the_root_seed_equals_a_fresh_one(self, seeds):
        """A crystal whose pickle lacks the root seed and the shared pool."""
        import copy
        import pickle

        fresh = _frozen_phonon_crystal(4, (2, 2, 1), seeds=seeds)
        stripped = copy.copy(fresh)
        del stripped.__dict__["_root_seed"], stripped.__dict__["_shared_pool"]
        loaded = pickle.loads(pickle.dumps(stripped))

        eager = loaded.build(lazy=False).array

        assert loaded == fresh
        assert fresh == loaded
        np.testing.assert_array_equal(loaded.build(lazy=False).array, eager)
        np.testing.assert_array_equal(loaded.build(lazy=True).compute().array, eager)
        np.testing.assert_array_equal(fresh.build(lazy=False).array, eager)

    def test_the_member_seeds_of_a_crystal_are_distinct(self, monkeypatch):
        """A member seed that repeats an earlier one is replaced."""
        values = iter([7, 7, 8, 9])

        class Child:
            def generate_state(self, n):
                return np.array([next(values)], dtype=np.uint32)

        class SeedSequence:
            def __init__(self, entropy=None):
                pass

            def spawn(self, n):
                return [Child() for _ in range(n)]

        monkeypatch.setattr(np.random, "SeedSequence", SeedSequence)
        crystal = _frozen_phonon_crystal(6, (2, 3, 2), num_frozen_phonons=3)

        assert crystal.seeds == (7, 8, 9)

    @pytest.mark.filterwarnings("ignore:frozen-phonon pool .* is smaller:UserWarning")
    @pytest.mark.parametrize(
        "frozen_phonons, repetitions, kwargs",
        [
            (False, (1, 1, 2), dict(num_frozen_phonons=3)),
            # a pool of 2 for 4 lateral tiles, enlarged in the pool's task
            (True, (2, 2, 2), dict()),
            # one pool per member, each reseeded in its own task
            (True, (1, 1, 2), dict(seeds=(1, 2, 3))),
        ],
        ids=["unit", "enlarged pool", "reseeded pools"],
    )
    def test_the_lazy_graph_carries_the_unit_once(
        self, frozen_phonons, repetitions, kwargs
    ):
        """The task that builds the shared pool derives it from the graph's own
        copy of the unit, so the tasks of the graph, serialized one by one as a
        distributed scheduler receives them, hold the unit once."""
        import cloudpickle

        atoms = bulk("Si", cubic=True) * (6, 6, 2)
        if frozen_phonons:
            atoms = abtem.FrozenPhonons(atoms, 2, sigmas=0.1, seed=1)
        unit = Potential(atoms, gpts=(64, 64), slice_thickness=2.0)
        crystal = CrystalPotential(unit, repetitions, **kwargs)

        graph = dict(crystal._partition_args(lazy=True)[0].__dask_graph__())
        size = sum(len(cloudpickle.dumps(task)) for task in graph.values())

        assert size < 1.5 * len(cloudpickle.dumps(unit))

    @pytest.mark.parametrize("lazy", [False, True])
    @pytest.mark.parametrize(
        "case, expected",
        [
            ("plain unit, seeds", 1),
            ("unseeded frozen phonons, scan blocks", 1),
            ("reseeded frozen phonons", 3),
        ],
    )
    def test_an_unbuilt_unit_is_built_once(self, monkeypatch, lazy, case, expected):
        """Members and scan blocks share one build of the unit, except members
        that reseed their own frozen-phonon pool."""
        from abtem.potentials.iam import _FieldBuilder

        builds = []
        build = _FieldBuilder.build

        def counting(self, *args, **kwargs):
            builds.append(type(self).__name__)
            return build(self, *args, **kwargs)

        atoms = bulk("Si", cubic=True)
        if case == "plain unit, seeds":
            unit = Potential(
                atoms, gpts=(16, 16), slice_thickness=atoms.cell[2, 2] / 4
            )
            crystal = CrystalPotential(unit, (2, 3, 2), seeds=(1, 2, 3))
        elif case == "reseeded frozen phonons":
            crystal = _frozen_phonon_crystal(6, (2, 3, 2), seeds=(1, 2, 3))
        else:
            crystal = _frozen_phonon_crystal(6, (2, 3, 2))

        monkeypatch.setattr(_FieldBuilder, "build", counting)
        with abtem.config.set({"potential.slice-chunk-size": 2}):
            if crystal.seeds is None:
                # four scan blocks of one crystal
                result = abtem.Probe(energy=100e3, semiangle_cutoff=20).scan(
                    crystal,
                    scan=abtem.GridScan((0, 0), (3, 3), gpts=(3, 2)),
                    detectors=abtem.AnnularDetector(10, 30),
                    lazy=lazy,
                    max_batch=2,
                )
            else:
                result = PlaneWave(energy=100e3).multislice(crystal, lazy=lazy)
            if lazy:
                result.compute(scheduler="synchronous")

        assert len(builds) == expected

    # The threaded scheduler is the one that can race; the synchronous one runs
    # the same blocks in order.
    @pytest.mark.parametrize("scheduler", ["threads"])
    @pytest.mark.parametrize(
        "kwargs",
        [
            dict(seeds=(1, 2, 3)),
            dict(num_frozen_phonons=3),
            dict(seeds=(1, 2, 3), ensemble_mean=False),
        ],
        ids=["seeds", "num_frozen_phonons", "no ensemble mean"],
    )
    def test_a_reseeded_pool_is_built_once_in_a_lazy_scan(
        self, monkeypatch, kwargs, scheduler
    ):
        """Every block of a lazy scan rebuilds its members, and each member that
        reseeds its pool built it again, so 3 members over 4 scan blocks built 12
        pools. Each member's pool is built once, however many blocks it runs in,
        and the result is that of the eager scan."""
        probe = abtem.Probe(energy=100e3, semiangle_cutoff=20)
        scan_kwargs = dict(
            scan=abtem.GridScan((0, 0), (3, 3), gpts=(3, 2)),
            detectors=abtem.AnnularDetector(10, 30),
        )
        # Slices in chunks of 2, fewer than the crystal has, so that the crystal is
        # not built for all blocks first (_prebuild_reused_potential) and each
        # block runs its own multislice through it.
        with abtem.config.set({"potential.slice-chunk-size": 2}):
            crystal = _frozen_phonon_crystal(6, (2, 3, 3), **kwargs)
            expected = probe.scan(crystal, lazy=False, max_batch=2, **scan_kwargs)

            builds = self._count_pool_array_builds(monkeypatch)
            num_blocks = {}
            pools = {}
            results = {}
            for max_batch in (6, 2):
                builds.clear()
                lazy = probe.scan(
                    crystal, lazy=True, max_batch=max_batch, **scan_kwargs
                )
                num_blocks[max_batch] = lazy.array.npartitions
                results[max_batch] = lazy.compute(
                    scheduler=scheduler, progress_bar=False
                )
                pools[max_batch] = list(builds)

        # 1 and 4 scan blocks, each for every member without the ensemble mean
        assert num_blocks[2] == 4 * num_blocks[6]
        # one pool per member, each built once
        assert len(pools[2]) == len(set(pools[2])) == 3
        assert sorted(pools[2]) == sorted(pools[6])
        # Threaded blocks are not bitwise reproducible against the eager run
        # (4.6e-7 relative was seen in CI); a pool built from another seed
        # moves the atoms, which changes the result by far more.
        for result in results.values():
            np.testing.assert_allclose(result.array, expected.array, rtol=1e-5)

    @staticmethod
    def _count_pool_array_builds(monkeypatch):
        """The frozen-phonon seeds of every pool built, one entry per build. The
        pool of a finite projection is built from plain atoms, not by
        `Potential.build`, so `_build_pool_array` is the counted call."""
        builds = []
        build = CrystalPotential._build_pool_array.__func__

        def counting(cls, pool_unit, *args):
            builds.append(tuple(int(seed) for seed in pool_unit.frozen_phonons.seed))
            return build(cls, pool_unit, *args)

        monkeypatch.setattr(
            CrystalPotential, "_build_pool_array", classmethod(counting)
        )
        return builds

    @devices
    @pytest.mark.parametrize("projection", ["infinite", "finite"])
    @pytest.mark.parametrize(
        "kwargs",
        [dict(seeds=(1, 2, 3)), dict(num_frozen_phonons=3), dict(seeds=(7,))],
        ids=["seeds", "num_frozen_phonons", "one member"],
    )
    def test_a_reseeded_pool_is_built_once_in_an_eager_s_matrix(
        self, monkeypatch, kwargs, projection, device
    ):
        """The eager S-matrix runs every plane-wave block of a member through its
        own multislice. Each member's pool, with the surface slices of a finite
        projection, is built once, not once per block (3 members over 14 blocks
        build 3 pools), and the result is that of the lazy build, which builds
        each pool once."""
        crystal = _frozen_phonon_crystal(
            6, (2, 3, 3), device=device, projection=projection, **kwargs
        )
        s_matrix = abtem.SMatrix(
            potential=crystal,
            energy=100e3,
            semiangle_cutoff=10,
            interpolation=1,
            device=device,
        )
        expected = s_matrix.build(lazy=True, max_batch=4).compute(
            scheduler="synchronous", progress_bar=False
        )

        builds = self._count_pool_array_builds(monkeypatch)
        result = s_matrix.build(lazy=False, max_batch=4)

        # 55 plane waves in blocks of 4
        assert result.array.shape[-3:] == (55, 22, 32)
        assert len(builds) == len(set(builds)) == len(crystal.seeds)
        expected = asnumpy(expected.array)
        np.testing.assert_allclose(
            asnumpy(result.array), expected, rtol=0, atol=1e-5 * np.abs(expected).max()
        )

    @devices
    def test_the_pool_of_an_eager_build_is_released_when_the_build_returns(
        self, monkeypatch, device
    ):
        """A guard against keeping a pool beyond the build: an eager reduce builds
        its members one at a time, and a member holds its pool only while its
        S-matrix is built, not through the reduction. The crystal the caller holds
        never holds one."""
        pools = []
        build = CrystalPotential._build_member_pool.__func__

        def recording(cls, *args):
            pool = build(cls, *args)
            pools.append(weakref.ref(pool))
            return pool

        monkeypatch.setattr(
            CrystalPotential, "_build_member_pool", classmethod(recording)
        )
        reduced = []
        reduce = SMatrixArray._reduce

        def checking(self, *args, **kwargs):
            gc.collect()
            reduced.append(len(pools))
            assert all(pool() is None for pool in pools)
            return reduce(self, *args, **kwargs)

        monkeypatch.setattr(SMatrixArray, "_reduce", checking)

        crystal = _frozen_phonon_crystal(6, (2, 3, 3), device=device, seeds=(1, 2, 3))
        abtem.SMatrix(
            potential=crystal,
            energy=100e3,
            semiangle_cutoff=10,
            interpolation=1,
            device=device,
        ).reduce(
            scan=abtem.GridScan(gpts=(2, 2)),
            detectors=abtem.AnnularDetector(0, 20),
            lazy=False,
        )

        assert reduced == [1, 2, 3]
        assert crystal._member_pools is None

    def test_a_crystal_holds_the_pools_built_inside_its_build_state_context(
        self, monkeypatch
    ):
        """The pools it holds on exit are those it held on entry, also when the
        body raises."""
        crystal = _frozen_phonon_crystal(6, (2, 3, 3), seeds=(7,))
        builds = self._count_pool_array_builds(monkeypatch)

        with pytest.raises(RuntimeError):
            with crystal._holding_build_state():
                crystal.build(lazy=False)
                crystal.build(lazy=False)
                assert crystal._member_pools is not None
                raise RuntimeError
        assert len(builds) == 1
        assert crystal._member_pools is None

        crystal.build(lazy=False)
        assert len(builds) == 2

        held = crystal._member_pools = (
            crystal._build_member_pool(
                crystal.potential_unit,
                crystal._min_pool_size,
                7,
                crystal._surface_repetitions,
            ),
        )
        builds.clear()
        with crystal._holding_build_state():
            crystal.build(lazy=False)
        assert crystal._member_pools is held and builds == []

    def test_a_nested_build_state_context_keeps_the_hold_of_the_outer_one(
        self, monkeypatch
    ):
        """The inner context drops the pools built inside it and leaves the hold
        on: the outer context builds the pool once, and on its exit the crystal is
        as before the first entry."""
        crystal = _frozen_phonon_crystal(6, (2, 3, 3), seeds=(7,))
        builds = self._count_pool_array_builds(monkeypatch)

        with crystal._holding_build_state():
            with crystal._holding_build_state():
                crystal.build(lazy=False)
            assert crystal._hold_member_pools and crystal._member_pools is None
            crystal.build(lazy=False)
            crystal.build(lazy=False)
        assert len(builds) == 2
        assert not crystal._hold_member_pools and crystal._member_pools is None

    def test_a_reseeded_crystal_regridded_after_an_eager_build_takes_the_new_grid(
        self,
    ):
        """A guard: the crystal the caller holds keeps no pool of the grid it was
        built on. The crystal is on the CPU, as the grid is device-independent."""
        crystal = _frozen_phonon_crystal(6, (2, 3, 3), seeds=(7,))
        abtem.SMatrix(
            potential=crystal, energy=100e3, semiangle_cutoff=10, interpolation=1
        ).build(lazy=False)
        crystal.gpts = (64, 96)
        regridded = crystal.build(lazy=False).array

        fresh = _frozen_phonon_crystal(6, (2, 3, 3), seeds=(7,))
        fresh.gpts = (64, 96)
        np.testing.assert_array_equal(regridded, fresh.build(lazy=False).array)

    @pytest.mark.parametrize("scheduler", ["threads"])
    def test_a_reseeded_pool_is_built_once_in_a_lazy_transition_potential_scan(
        self, monkeypatch, scheduler
    ):
        """The core-loss multislice takes its slices from `generate_slices`."""
        from abtem.core.axes import OrdinalAxis
        from abtem.inelastic.core_loss import TransitionPotentialArray

        crystal = _frozen_phonon_crystal(6, (2, 2, 2), seeds=(1, 2, 3))
        rng = np.random.default_rng(0)
        array = (
            rng.standard_normal((2, 32, 32)) + 1j * rng.standard_normal((2, 32, 32))
        ).astype(np.complex64)
        transition_potentials = TransitionPotentialArray(
            Z=14,
            array=array,
            energy=100e3,
            extent=crystal.extent,
            ensemble_axes_metadata=[OrdinalAxis(values=(0, 1))],
            metadata={"Z": 14, "n": 1, "l": 0},
        )

        def scan(lazy):
            return abtem.Probe(
                energy=100e3, semiangle_cutoff=20
            ).transition_potential_scan(
                potential=crystal,
                transition_potentials=transition_potentials,
                scan=abtem.GridScan((0, 0), (3, 3), gpts=(2, 2)),
                detectors=abtem.PixelatedDetector(max_angle=40),
                lazy=lazy,
                max_batch=1,
            )

        # Slices in chunks of 2, as in the test above.
        with abtem.config.set({"potential.slice-chunk-size": 2}):
            expected = scan(lazy=False)

            builds = self._count_pool_array_builds(monkeypatch)
            lazy = scan(lazy=True)
            assert lazy.array.npartitions == 4
            result = lazy.compute(scheduler=scheduler, progress_bar=False)

        assert len(builds) == len(set(builds)) == 3
        # float32 rounding only, as in the test above
        np.testing.assert_allclose(result.array, expected.array, rtol=1e-5)

    @pytest.mark.parametrize("lazy", [False, True])
    @pytest.mark.parametrize("seeds", [None, (1, 2)])
    def test_prism_eels_extracts_the_sites_of_a_crystal(self, lazy, seeds):
        """Members keep their unit, so PRISM-EELS can take the sites from it."""
        from abtem.core.axes import OrdinalAxis
        from abtem.inelastic.core_loss import TransitionPotentialArray

        atoms = bulk("Si", cubic=True)
        unit = Potential(atoms, gpts=(32, 32), slice_thickness=atoms.cell[2, 2])
        # Tiled along x and z, so the sites must be repeated in-plane and span
        # more than one member slice.
        crystal = CrystalPotential(unit, (2, 1, 2), seeds=seeds)
        rng = np.random.default_rng(0)
        shape = (2, *crystal.gpts)
        array = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)

        def run(sites):
            transition_potentials = TransitionPotentialArray(
                Z=14,
                array=array.astype(np.complex64),
                energy=100e3,
                extent=crystal.extent,
                ensemble_axes_metadata=[OrdinalAxis(values=(0, 1))],
                metadata={"Z": 14, "n": 1, "l": 0},
            )
            result = abtem.SMatrix(
                potential=crystal, energy=100e3, semiangle_cutoff=20, interpolation=1
            ).transition_potential_scan(
                transition_potentials,
                scan=abtem.GridScan((0, 0), (2, 2), gpts=(2, 3)),
                detectors=abtem.AnnularDetector(0, 40),
                sites=sites,
                lazy=lazy,
            )
            if lazy:
                result = result.compute(scheduler="synchronous")
            return np.asarray(result.array)

        expected = run(crystal.get_sliced_atoms())
        result = run(None)
        assert result.shape == expected.shape
        np.testing.assert_allclose(
            result, expected, rtol=0, atol=1e-6 * np.abs(expected).max()
        )


def _drawn_tiles(crystal):
    """The pool configuration of every lateral tile of every z-repetition of
    the built crystal, found by exact match against the member's pool; axes:
    member, z-repetition, repetitions[0], repetitions[1]. A tile extends from its
    joins to those of the next tile."""
    repetitions = crystal.repetitions
    built = asnumpy(crystal.build(lazy=False).array)
    if crystal.seeds is None:
        built, members = built[None], [None]
    else:
        members = [int(seed) for seed in crystal.seeds]

    drawn = np.empty((len(members), repetitions[2]) + repetitions[:2], dtype=int)
    for m, seed in enumerate(members):
        pool = asnumpy(crystal._pool_unit_for_member(seed).build(lazy=False).array)
        if pool.ndim == 3:
            # a pool of one configuration, built without a configuration axis
            pool = pool[None]
        elif len(pool) > 1:
            joins = crystal._joins_of_pool(pool)
            pool = from_joins(pool, joins)
            built[m] = from_joins(built[m], joins)
        n_sub, uy, ux = pool.shape[1:]
        for i in range(repetitions[2]):
            layer = built[m, n_sub * i : n_sub * (i + 1)].reshape(
                n_sub, repetitions[0], uy, repetitions[1], ux
            )
            for a in range(repetitions[0]):
                for b in range(repetitions[1]):
                    d = np.abs(pool - layer[None, :, a, :, b, :]).max(axis=(1, 2, 3))
                    assert d.min() == 0
                    drawn[m, i, a, b] = np.argmin(d)
    return drawn


def _displaced_crystal_atoms(crystal):
    """The displaced atoms of every member of a frozen-phonon crystal, read
    out independently of `CrystalPotential.get_sliced_atoms`: the pool
    configuration of every tile is found in the built slices (`_drawn_tiles`),
    and its atoms are those of the pool's frozen phonons, iterated directly,
    wrapped into the period that starts at the joins and translated to the tile."""
    repetitions = crystal.repetitions
    members = [None] if crystal.seeds is None else [int(s) for s in crystal.seeds]
    box = np.array(crystal.potential_unit.box)
    joins = np.array(
        [edges[i] for edges, i in zip(crystal._join_edges(), crystal._joins()[0])]
    )
    shift = np.array([0.0, 0.0, crystal.z_shift])
    crystals = []
    for seed, drawn in zip(members, _drawn_tiles(crystal)):
        configurations = list(crystal._pool_unit_for_member(seed).frozen_phonons)
        positions, numbers = [], []
        for k in range(repetitions[2]):
            for a in range(repetitions[0]):
                for b in range(repetitions[1]):
                    configuration = configurations[drawn[k, a, b]]
                    from_join = np.mod(configuration.positions + shift - joins, box)
                    positions.append(from_join + joins + box * (a, b, k))
                    numbers.append(configuration.numbers)
        crystals.append(
            ase.Atoms(
                numbers=np.concatenate(numbers),
                positions=np.concatenate(positions),
                cell=np.diag(box * repetitions),
                pbc=True,
            )
        )
    return crystals


def _members(crystal, lazy):
    """The crystal of every member, from the partition the drivers receive."""
    if lazy:
        blocks = np.asarray(
            crystal.ensemble_blocks(1).compute(scheduler="synchronous")
        ).ravel()
        return list(blocks)
    return [block.item() for _, _, block in crystal.generate_blocks(1)]


def _match_sites(sites, atoms):
    """Pair every site with an atom: the distance to it, in the periodic cell,
    and its index."""
    from scipy.spatial import cKDTree

    box = np.diag(atoms.cell)

    def wrapped(positions):
        return np.mod(np.mod(positions, box), box)

    tree = cKDTree(wrapped(atoms.positions), boxsize=box)
    return tree.query(wrapped(sites.positions))


_DISPLACED_SITES_CASES = pytest.mark.parametrize(
    "num_configs, repetitions, kwargs",
    [
        (6, (2, 3, 2), {}),
        (6, (2, 3, 2), dict(seeds=(5, 6))),
        (12, (2, 3, 2), dict(num_frozen_phonons=2)),
        (4, (3, 1, 3), dict(seeds=(7,))),
        (2, (2, 2, 3), {}),
        (1, (2, 1, 2), {}),
    ],
    ids=["shared pool", "seeds", "num_frozen_phonons", "z", "enlarged", "one"],
)


@pytest.mark.filterwarnings("ignore:frozen-phonon pool .* is smaller:UserWarning")
class TestCrystalPotentialDisplacedSites:
    """The sites of a frozen-phonon crystal are its displaced atoms: every tile
    of every z-repetition takes those of the pool configuration its slices are
    built from (abTEM issue #582)."""

    @devices
    @pytest.mark.parametrize("lazy", [False, True])
    @_DISPLACED_SITES_CASES
    def test_every_site_lies_on_a_displaced_atom_of_its_tile(
        self, num_configs, repetitions, kwargs, lazy, device
    ):
        crystal = _frozen_phonon_crystal(
            num_configs, repetitions, device=device, **kwargs
        )
        expected = _displaced_crystal_atoms(crystal)
        members = _members(crystal, lazy)
        assert len(members) == len(expected)

        for member, atoms in zip(members, expected):
            sites = member.get_sliced_atoms()
            distances, indices = _match_sites(sites.atoms, atoms)
            assert len(sites.atoms) == len(atoms)
            # one site on every atom, of its element
            assert np.max(distances) < 1e-6
            assert len(np.unique(indices)) == len(atoms)
            np.testing.assert_array_equal(sites.atoms.numbers, atoms.numbers[indices])

            # Precondition: the displaced atoms are not the equilibrium ones.
            equilibrium = crystal.potential_unit.get_transformed_atoms() * repetitions
            assert np.max(_match_sites(sites.atoms, equilibrium)[0]) > 0.05

    @_DISPLACED_SITES_CASES
    def test_the_slices_of_every_site_hold_its_atom(
        self, num_configs, repetitions, kwargs
    ):
        """Each slice holds the sites of the displaced atoms whose z is in it."""
        crystal = _frozen_phonon_crystal(num_configs, repetitions, **kwargs)
        edges = np.cumsum(crystal.slice_thickness)
        for member, atoms in zip(
            _members(crystal, lazy=False), _displaced_crystal_atoms(crystal)
        ):
            sites = member.get_sliced_atoms()
            assert sites.num_slices == len(edges)
            expected = np.bincount(
                np.searchsorted(edges, atoms.positions[:, 2], side="right"),
                minlength=len(edges),
            )
            counts = [len(sites.get_atoms_in_slices(i)) for i in range(len(edges))]
            np.testing.assert_array_equal(counts, expected)

    @_DISPLACED_SITES_CASES
    def test_the_elastic_slices_are_those_of_the_tiles_the_sites_take(
        self, num_configs, repetitions, kwargs
    ):
        """The sites take the mosaic generate_slices assembles; both draw it
        from `_draw_mosaic`, and the mosaic of the built slices is it."""
        crystal = _frozen_phonon_crystal(num_configs, repetitions, **kwargs)
        drawn = _drawn_tiles(crystal)
        for member, tiles in zip(_members(crystal, lazy=False), drawn):
            n_configs = member._built_pool().shape[0]
            mosaic = member._draw_mosaic(n_configs)
            if mosaic is None:
                assert n_configs == 1
                mosaic = np.zeros_like(tiles)
            np.testing.assert_array_equal(mosaic, tiles)

    def test_a_crystal_without_frozen_phonons_tiles_the_unit(self):
        """A unit without frozen phonons keeps the tiled equilibrium atoms."""
        atoms = bulk("Si", cubic=True)
        unit = Potential(atoms, gpts=(16, 16), slice_thickness=atoms.cell[2, 2] / 4)
        crystal = CrystalPotential(unit, (2, 3, 2), num_frozen_phonons=2)
        sites = crystal.get_sliced_atoms().atoms
        # the sliced atoms are translated by the unit's z_shift
        expected = unit.get_transformed_atoms(translate=True) * (2, 3, 2)
        np.testing.assert_array_equal(sites.numbers, expected.numbers)
        distances, _ = _match_sites(sites, expected)
        assert np.max(distances) < 1e-9

    @staticmethod
    def _transition_potentials(crystal, device):
        from abtem.core.axes import OrdinalAxis
        from abtem.core.backend import get_array_module
        from abtem.inelastic.core_loss import TransitionPotentialArray

        rng = np.random.default_rng(0)
        shape = (2,) + tuple(crystal.gpts)
        array = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
        return TransitionPotentialArray(
            Z=14,
            array=get_array_module(device).asarray(array.astype(np.complex64)),
            energy=100e3,
            extent=crystal.extent,
            ensemble_axes_metadata=[OrdinalAxis(values=(0, 1))],
            metadata={"Z": 14, "n": 1, "l": 0},
        )

    @staticmethod
    def _core_loss(potential, transition_potentials, sites, lazy, method, device):
        scan = abtem.GridScan((0, 0), (3, 3), gpts=(2, 2))
        detectors = abtem.AnnularDetector(0, 30)
        if method == "multislice":
            result = abtem.Probe(
                energy=100e3, semiangle_cutoff=20, device=device
            ).transition_potential_scan(
                potential,
                transition_potentials,
                scan=scan,
                detectors=detectors,
                sites=sites,
                lazy=lazy,
                max_batch=1,
            )
        else:
            result = abtem.SMatrix(
                potential=potential,
                energy=100e3,
                semiangle_cutoff=20,
                interpolation=1,
                device=device,
            ).transition_potential_scan(
                transition_potentials,
                scan=scan,
                detectors=detectors,
                sites=sites,
                lazy=lazy,
            )
        if lazy:
            result = result.compute(scheduler="synchronous", progress_bar=False)
        return asnumpy(result.array)

    @devices
    @pytest.mark.parametrize("method", ["multislice", "prism"])
    @pytest.mark.parametrize("lazy", [False, True])
    @pytest.mark.parametrize(
        "kwargs",
        [dict(seeds=(5, 6)), dict(num_frozen_phonons=2)],
        ids=["seeds", "num_frozen_phonons"],
    )
    def test_core_loss_scatters_at_the_displaced_atoms_of_each_member(
        self, kwargs, lazy, method, device
    ):
        """Without sites, every member of an ensemble scatters at its own
        displaced atoms: as a crystal of that member alone does, given them."""
        # 2x1x2: four tiles drawn from the pool of six configurations.
        crystal = _frozen_phonon_crystal(
            6, (2, 1, 2), ensemble_mean=False, device=device, **kwargs
        )
        transition_potentials = self._transition_potentials(crystal, device)
        result = self._core_loss(
            crystal, transition_potentials, None, lazy, method, device
        )
        assert result.shape[0] == len(crystal.seeds)

        for m, (seed, atoms) in enumerate(
            zip(crystal.seeds, _displaced_crystal_atoms(crystal))
        ):
            member = _frozen_phonon_crystal(
                6, (2, 1, 2), seeds=(int(seed),), device=device
            )
            # given sites are in the frame before the translation along z
            atoms.positions[:, 2] -= crystal.z_shift
            expected = self._core_loss(
                member, transition_potentials, atoms, lazy, method, device
            )
            expected = expected.reshape(result.shape[1:])
            np.testing.assert_allclose(
                result[m], expected, rtol=1e-5, atol=1e-6 * np.abs(expected).max()
            )

            if m > 0:
                continue
            # Precondition: the equilibrium sites give another result.
            equilibrium = self._core_loss(
                member,
                transition_potentials,
                crystal.potential_unit.get_transformed_atoms() * crystal.repetitions,
                lazy,
                method,
                device,
            ).reshape(result.shape[1:])
            assert np.abs(equilibrium - expected).max() > 1e-3 * np.abs(
                expected
            ).max()


class TestComplexExponential:
    """Verify the fused GPU complex_exponential kernel against the CPU reference."""

    @pytest.mark.parametrize("dtype,expected_cdtype", [
        (np.float32, np.complex64),
        (np.float64, np.complex128),
    ])
    def test_cpu_matches_reference(self, dtype, expected_cdtype):
        x = np.linspace(-np.pi, np.pi, 64, dtype=dtype)
        result = complex_exponential(x)
        expected = np.exp(1j * x).astype(expected_cdtype)
        assert result.dtype == expected_cdtype
        assert np.allclose(result, expected, atol=1e-6)

    @pytest.mark.parametrize("dtype,expected_cdtype", [
        (np.float32, np.complex64),
        (np.float64, np.complex128),
    ])
    @requires_gpu
    def test_gpu_matches_cpu(self, dtype, expected_cdtype):
        cp = pytest.importorskip("cupy")
        x_cpu = np.linspace(-np.pi, np.pi, 64, dtype=dtype)
        x_gpu = cp.asarray(x_cpu)

        result_cpu = complex_exponential(x_cpu)
        result_gpu = complex_exponential(x_gpu)

        assert isinstance(result_gpu, cp.ndarray)
        assert result_gpu.dtype == expected_cdtype
        assert np.allclose(cp.asnumpy(result_gpu), result_cpu, atol=1e-6)


def _fe_atoms_with_moments():
    atoms = bulk("Fe", cubic=True) * (1, 1, 2)
    moments = np.tile([[0.0, 0.0, 2.0], [0.5, 0.0, 1.0]], (len(atoms) // 2, 1))
    atoms.set_array("magnetic_moments", moments)
    return atoms


def _transmission_function():
    atoms = bulk("Si", cubic=True) * (1, 1, 2)
    potential = Potential(atoms, gpts=(32, 32), slice_thickness=2.0)
    return potential.build(lazy=False).transmission_function(100e3)


def _local_exit_planes(global_exit_planes, offset, length):
    return tuple(
        int(i) - offset for i in global_exit_planes if offset <= i < offset + length
    )


class TestPotentialSubclassWithoutAChunker:
    """A potential class written against v1.0.10 implements only that version's
    abstract members, and has no generate_chunked_slices."""

    @staticmethod
    def _minimal_potential(array, extent):
        class Minimal(BasePotential):
            def __init__(self):
                self._grid = Grid(extent=extent, gpts=array.shape[-2:])

            num_configurations = 1
            base_axes_metadata = []
            ensemble_axes_metadata = []
            ensemble_shape = ()
            device = "cpu"
            slice_thickness = (1.0,) * len(array)
            exit_planes = (len(array) - 1,)

            def generate_slices(self, first_slice=0, last_slice=None):
                for i in range(first_slice, last_slice or len(array)):
                    yield PotentialArray(array[i : i + 1], (1.0,), extent=extent)

            def build(self, first_slice=0, last_slice=None, chunks=1, lazy=None):
                return PotentialArray(array, self.slice_thickness, extent=extent)

            def _partition_args(self, chunks=1, lazy=True):
                return ()

            def _from_partitioned_args(self):
                def from_partitioned_args(*args, **kwargs):
                    members = np.empty((), dtype=object)
                    members[()] = self
                    return members

                return from_partitioned_args

        return Minimal()

    def test_multislice_runs_slice_by_slice(self):
        # lazy: each block runs the eager multislice through the subclass
        array = np.random.default_rng(0).random((3, 32, 32)).astype(np.float32)
        potential = self._minimal_potential(array, extent=8.0)
        waves = PlaneWave(energy=100e3, gpts=32, extent=8.0)

        result = waves.multislice(potential, lazy=True).compute()
        expected = waves.multislice(
            PotentialArray(array, (1.0,) * 3, extent=8.0), lazy=False
        )

        np.testing.assert_allclose(result.array, expected.array, rtol=0, atol=1e-6)

    def test_the_inherited_chunker_yields_each_slice_as_a_chunk(self):
        array = np.random.default_rng(0).random((4, 32, 32)).astype(np.float32)
        potential = self._minimal_potential(array, extent=8.0)

        for chunk_size in (1, 2, "auto"):
            for first_slice, last_slice in ((0, None), (1, 3)):
                case = f"chunk_size={chunk_size}, range=({first_slice}, {last_slice})"
                chunks = list(
                    potential.generate_chunked_slices(
                        first_slice, last_slice, chunk_size
                    )
                )
                slices = list(potential.generate_slices(first_slice, last_slice))

                assert len(chunks) == len(slices) == (last_slice or 4) - first_slice
                for chunk, slic in zip(chunks, slices):
                    assert type(chunk) is PotentialArray, case
                    np.testing.assert_array_equal(chunk.array, slic.array, case)
                    assert chunk.slice_thickness == slic.slice_thickness, case
                    assert chunk.exit_planes == slic.exit_planes, case


class TestTransmissionFunctionSlices:
    """Slices and chunks of a transmission function carry its energy."""

    def test_slices_keep_the_energy(self):
        t = _transmission_function()
        slices = list(t.generate_slices())

        assert len(slices) == len(t) > 1
        assert [s.energy for s in slices] == [t.energy] * len(t)
        assert slices[0].transmission_function(100e3) is slices[0]

    def test_chunks_keep_the_energy(self):
        t = _transmission_function()
        chunks = list(t.generate_chunked_slices(chunk_size=1))

        assert len(chunks) == len(t) > 1
        assert [c.energy for c in chunks] == [t.energy] * len(t)
        assert chunks[0].transmission_function(100e3) is chunks[0]


class TestSlicesKeepTheMetadata:
    """Slices and chunks carry the metadata of their array, as indexing it does."""

    @pytest.mark.parametrize(
        "cls, shape",
        [
            (PotentialArray, (3, 8, 10)),
            (MagneticFieldArray, (3, 3, 8, 10)),
            (VectorPotentialArray, (3, 3, 8, 10)),
        ],
    )
    def test_arrays(self, cls, shape):
        array = cls(
            np.ones(shape, dtype=np.float32),
            slice_thickness=(1.0, 2.0, 1.5),
            extent=(4.0, 5.0),
            metadata={"note": "kept"},
        )

        slices = list(array.generate_slices())
        chunks = list(array.generate_chunked_slices(chunk_size=2))

        assert [len(c) for c in chunks] == [1, 2]
        assert array.metadata["note"] == "kept"
        for i, s in enumerate(slices):
            assert s.metadata == array[i : i + 1].metadata
        for chunk, (start, stop) in zip(chunks, [(0, 1), (1, 3)]):
            assert chunk.metadata == array[start:stop].metadata

    def test_transmission_functions(self):
        t = _transmission_function()

        for i, s in enumerate(t.generate_slices()):
            assert s.metadata == t.get_chunk(i, i + 1).metadata
        for chunk, (start, stop) in zip(
            t.generate_chunked_slices(chunk_size=2), [(0, 2), (2, 4), (4, 6)]
        ):
            assert chunk.metadata == t.get_chunk(start, stop).metadata


class TestAutoChunkSizeCountsTheComponentAxis:
    """chunk_size="auto" prices a slice at its own shape."""

    @staticmethod
    def _record_estimates(monkeypatch):
        shapes = []

        def estimate(gpts, device="cpu", dtype=None):
            shapes.append(tuple(gpts))
            return 2

        monkeypatch.setattr("abtem.core.chunks.estimate_potential_chunk_size", estimate)
        return shapes

    @pytest.mark.parametrize("builder", [MagneticField, VectorPotential])
    def test_field_builder_and_array(self, builder, monkeypatch):
        shapes = self._record_estimates(monkeypatch)
        field = builder(_fe_atoms_with_moments(), gpts=(16, 20), num_slices=4)
        built = field.build()

        assert field.base_shape[1:] == built.base_shape[1:] == (3, 16, 20)
        for chunked in (field, built):
            assert [len(c) for c in chunked.generate_chunked_slices()] == [2, 2]
        assert shapes == [(3, 16, 20)] * 2

    def test_potentials_keep_their_shape(self, monkeypatch):
        shapes = self._record_estimates(monkeypatch)
        potential = Potential(
            bulk("Si", cubic=True), gpts=(16, 20), slice_thickness=1.5
        )
        built = potential.build()

        for chunked in (potential, built):
            list(chunked.generate_chunked_slices())
        assert shapes == [(16, 20)] * 2


class TestAutoChunkSizeCountsTheEnsembleAxis:
    """A builder's chunk holds every member of its ensemble, so chunk_size="auto"
    prices a slice at ensemble_shape + base_shape[1:]."""

    @staticmethod
    def _record_estimates(monkeypatch):
        shapes = []

        def estimate(slice_shape, device="cpu", dtype=None):
            shapes.append(tuple(slice_shape))
            return 2

        monkeypatch.setattr("abtem.core.chunks.estimate_potential_chunk_size", estimate)
        return shapes

    @pytest.mark.parametrize("cls", [Potential, MagneticField, VectorPotential])
    @pytest.mark.parametrize("num_configurations", [1, 4])
    def test_the_slice_shape_includes_the_ensemble_axis(
        self, cls, num_configurations, monkeypatch
    ):
        shapes = self._record_estimates(monkeypatch)
        phonons = FrozenPhonons(
            _fe_atoms_with_moments(), num_configurations, sigmas=0.05, seed=3
        )
        field = cls(phonons, gpts=(16, 20), slice_thickness=1.5)

        list(field.generate_chunked_slices())

        assert shapes == [(num_configurations,) + field.base_shape[1:]]

    def test_a_chunk_shrinks_with_the_number_of_configurations(self, monkeypatch):
        """The estimate of a 4-configuration builder is a quarter of the
        estimate of a single member, on a device with a fixed amount of free
        memory. int(0.35 * 60 kB / (16*20*4 * 2)) = 8 slices of the 16, and
        int(0.35 * 60 kB / (4*16*20*4 * 2)) = 2."""
        _install_fake_cupy(monkeypatch, free=60_000, total=1_000_000)
        monkeypatch.setattr(
            "abtem.core.chunks.estimate_potential_chunk_size",
            lambda slice_shape, device="cpu", dtype=None: estimate_potential_chunk_size(
                slice_shape, "gpu", dtype
            ),
        )

        def chunk_lengths(num_configurations):
            phonons = FrozenPhonons(
                bulk("Si", cubic=True), num_configurations, sigmas=0.05, seed=3
            )
            builder = Potential(phonons, gpts=(16, 20), num_slices=16)
            return [len(c) for c in builder.generate_chunked_slices()]

        assert max(chunk_lengths(1)) == 8
        assert max(chunk_lengths(4)) == 2

    @pytest.mark.usefixtures("normal_transmission_grid")
    def test_multislice_prices_a_slice_of_one_configuration(self, monkeypatch):
        """Multislice hands each configuration over with an ensemble axis of
        length 1, so its chunk size does not change."""
        shapes = self._record_estimates(monkeypatch)
        phonons = FrozenPhonons(bulk("Si", cubic=True), 3, sigmas=0.05, seed=3)
        potential = Potential(phonons, gpts=(16, 20), slice_thickness=2.0)

        PlaneWave(energy=100e3, gpts=(16, 20), extent=potential.extent).multislice(
            potential, lazy=False
        )

        assert len(shapes) == 3
        assert {int(np.prod(shape)) for shape in shapes} == {16 * 20}


class TestBuiltFieldWithAnEnsembleAxis:
    """Iterating or chunking a built array visits its first ensemble member only,
    and says so."""

    @staticmethod
    def _built(cls, num_configurations=2):
        phonons = FrozenPhonons(
            _fe_atoms_with_moments(), num_configurations, sigmas=0.05, seed=3
        )
        return cls(phonons, gpts=(16, 20), slice_thickness=1.5).build()

    def test_warns_for_a_potential_too(self):
        phonons = FrozenPhonons(bulk("Si", cubic=True), 2, sigmas=0.05, seed=3)
        built = Potential(phonons, gpts=(16, 20), slice_thickness=2.0).build()

        with pytest.warns(UserWarning, match="ensemble"):
            slices = list(built.generate_slices())

        np.testing.assert_array_equal(
            np.concatenate([s.array for s in slices]), built.array[0]
        )

    def test_the_warning_points_at_the_caller(self):
        # each way of iterating adds its own frames between the caller and the
        # warning; the stack level skips all of them
        for cls in (MagneticField, VectorPotential):
            built = self._built(cls)
            for how in ("generate_slices", "generate_chunked_slices", "list", "for"):
                with pytest.warns(UserWarning, match="ensemble") as record:
                    if how == "list":
                        list(built)
                    elif how == "for":
                        for _ in built:
                            break
                    else:
                        list(getattr(built, how)())

                assert [w.filename for w in record] == [__file__], (cls, how)

    # No ensemble axis, and an ensemble axis of one member, are separate cases
    # of the member count.
    @pytest.mark.parametrize("num_configurations", [None, 1])
    def test_a_single_member_does_not_warn(self, num_configurations, recwarn):
        atoms = _fe_atoms_with_moments()
        if num_configurations is not None:
            atoms = FrozenPhonons(atoms, num_configurations, sigmas=0.05, seed=3)
        for cls in (MagneticField, VectorPotential):
            built = cls(atoms, gpts=(16, 20), slice_thickness=1.5).build()
            assert built.ensemble_shape == (
                () if num_configurations is None else (1,)
            )

            for method in ("generate_slices", "generate_chunked_slices"):
                list(getattr(built, method)())
                assert not [w for w in recwarn if "ensemble" in str(w.message)], (
                    cls,
                    method,
                )


@pytest.mark.parametrize("cls", [MagneticField, VectorPotential])
class TestAtomBasedFieldsWithFrozenPhonons:
    """The slices of a field with an ensemble axis, against slicing the full
    build's array."""

    @staticmethod
    def _field(cls):
        phonons = FrozenPhonons(
            _fe_atoms_with_moments(), 2, sigmas=0.05, seed=3
        )
        return cls(phonons, gpts=(16, 20), num_slices=4, exit_planes=2)

    def test_built_array_iterates_and_chunks_its_first_member(self, cls):
        full = self._field(cls).build()
        assert full.shape == (2, 4, 3, 16, 20)

        with pytest.warns(UserWarning, match="ensemble"):
            slices = list(full.generate_slices())
        assert len(slices) == 4
        for i, s in enumerate(slices):
            assert type(s) is type(full)
            np.testing.assert_array_equal(s.array, full.array[0, i : i + 1])
            assert s.slice_thickness == full.slice_thickness[i : i + 1]

        with pytest.warns(UserWarning, match="ensemble"):
            chunks = list(full.generate_chunked_slices(1, 4, chunk_size=2))
        assert [len(c) for c in chunks] == [1, 2]
        np.testing.assert_array_equal(
            np.concatenate([c.array for c in chunks]), full.array[0, 1:4]
        )
        assert full.exit_planes == (-1, 1, 3)
        assert [c.exit_planes for c in chunks] == [
            _local_exit_planes(full.exit_planes, 1, 1),
            _local_exit_planes(full.exit_planes, 2, 2),
        ]

    def test_builder_chunks_hold_every_member(self, cls):
        field = self._field(cls)
        full = field.build()

        chunks = list(field.generate_chunked_slices(chunk_size=3))

        assert [len(c) for c in chunks] == [2, 2]
        for chunk, (start, stop) in zip(chunks, [(0, 2), (2, 4)]):
            assert type(chunk) is type(full)
            assert chunk.shape == (2, stop - start, 3, 16, 20)
            np.testing.assert_array_equal(chunk.array, full.array[:, start:stop])
            assert chunk.ensemble_axes_metadata == full.ensemble_axes_metadata
            assert chunk.sampling == full.sampling
            assert chunk.slice_thickness == full.slice_thickness[start:stop]
        assert full.exit_planes == (-1, 1, 3)
        assert [c.exit_planes for c in chunks] == [
            _local_exit_planes(full.exit_planes, 0, 2),
            _local_exit_planes(full.exit_planes, 2, 2),
        ]
