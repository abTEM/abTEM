"""Emulated float64 matrix products through cuBLAS (abtem.core._cublas_emulation)."""

import ctypes

import numpy as np
import pytest
import scipy.linalg  # type: ignore
from ase.build import bulk
from utils import requires_gpu

import abtem
from abtem.bloch import band_chebyshev
from abtem.core import _cublas_emulation as emulation
from abtem.core import config
from abtem.core.backend import cp


@pytest.mark.parametrize(
    "value, expected",
    [("auto", "auto"), ("AUTO", "auto"), (None, "auto"), (True, True),
     ("true", True), (False, False), ("false", False)],
)  # fmt: skip
def test_setting(value, expected):
    with config.set({"cupy.emulate-float64": value}):
        assert emulation.emulation_setting() == expected


def test_invalid_setting_raises():
    with config.set({"cupy.emulate-float64": "sometimes"}):
        with pytest.raises(ValueError, match="cupy.emulate-float64"):
            emulation.emulation_setting()


def test_host_products_are_never_emulated(monkeypatch):
    # the host never asks cuBLAS, so it cannot fail for want of emulation
    monkeypatch.setattr(emulation, "_library", lambda: pytest.fail("cuBLAS asked"))
    with config.set({"cupy.emulate-float64": True}):
        assert not emulation.float64_products_are_emulated(np)
        with emulation.emulated_float64_products(np):
            pass


def _handle_state():
    from cupy_backends.cuda.libs import cublas  # type: ignore

    handle = cp.cuda.device.get_cublas_handle()
    strategy = ctypes.c_int()
    assert emulation._library()[1](handle, ctypes.byref(strategy)) == 0
    return cublas.getMathMode(handle), strategy.value


def _skip_without_emulating_cublas():
    if emulation._library() is None:
        pytest.skip("this cuBLAS cannot emulate float64 matrix products")


@requires_gpu
@pytest.mark.parametrize("setting, strategy", [(True, 2), ("auto", 0)])
def test_handle_is_set_inside_and_restored(setting, strategy):
    _skip_without_emulating_cublas()
    before = _handle_state()
    with config.set({"cupy.emulate-float64": setting}):
        with emulation.emulated_float64_products(cp):
            mode, inside = _handle_state()
            assert mode & emulation._FP64_EMULATED_FIXEDPOINT_MATH
            assert inside == strategy
            with emulation.emulated_float64_products(cp):
                pass
            assert _handle_state() == (mode, inside)
    assert _handle_state() == before


@requires_gpu
def test_handle_is_left_alone_when_off():
    _skip_without_emulating_cublas()
    before = _handle_state()
    with config.set({"cupy.emulate-float64": False}):
        with emulation.emulated_float64_products(cp):
            assert _handle_state() == before


@requires_gpu
def test_true_raises_where_cublas_cannot_emulate(monkeypatch):
    monkeypatch.setattr(emulation, "_library", lambda: None)
    with config.set({"cupy.emulate-float64": "auto"}):
        assert not emulation.float64_products_are_emulated(cp)
        with emulation.emulated_float64_products(cp):
            pass
    with config.set({"cupy.emulate-float64": True}):
        with pytest.raises(RuntimeError, match="CUDA 13.0 Update 2"):
            with emulation.emulated_float64_products(cp):
                pass


@requires_gpu
@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_emulated_products_are_as_accurate_as_native(dtype):
    _skip_without_emulating_cublas()
    rng = np.random.default_rng(0)

    def random(*shape):
        x = rng.normal(size=shape)
        if dtype == np.complex128:
            x = x + 1j * rng.normal(size=shape)
        return x

    a, b = random(512, 384), random(384, 256)
    expected = a @ b
    with config.set({"cupy.emulate-float64": True}):
        with emulation.emulated_float64_products(cp):
            result = cp.asnumpy(cp.asarray(a) @ cp.asarray(b))
    # native float64 is ~1e-15 off the host here; the emulation is as good
    error = np.abs(result - expected).max() / np.abs(expected).max()
    assert error < 1e-14


@requires_gpu
@pytest.mark.parametrize(
    "setting, threshold, mode, strategy",
    [("auto", 100, True, 2), ("auto", 1000, True, 0), (False, 100, False, None)],
)
def test_band_solver_emulates_large_reductions_eagerly(
    setting, threshold, mode, strategy, monkeypatch
):
    # cuBLAS's own choice ("performant", 0) would leave the rank-128 updates native
    _skip_without_emulating_cublas()
    states = []
    reduce = band_chebyshev.band_reduce

    def record(A, bandwidth):
        states.append(_handle_state())
        return reduce(A, bandwidth)

    monkeypatch.setattr(band_chebyshev, "band_reduce", record)
    monkeypatch.setattr(band_chebyshev, "_EAGER_EMULATION_MIN_BEAMS", threshold)
    A = cp.asarray(np.diag(np.arange(200.0)) + 0.01)
    with config.set({"cupy.emulate-float64": setting}):
        band_chebyshev.propagate_incident_beam(A, [1.0])

    ((handle_mode, handle_strategy),) = states
    assert bool(handle_mode & emulation._FP64_EMULATED_FIXEDPOINT_MATH) == mode
    if mode:
        assert handle_strategy == strategy


@requires_gpu
def test_emulated_band_solver_matches_the_matrix_exponential():
    _skip_without_emulating_cublas()
    rng = np.random.default_rng(1)
    n = 300
    A = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    A = (A + A.conj().T) / (4 * np.sqrt(n)) + np.diag(rng.uniform(-3, 3, n))
    scales = np.array([0.5, 4.0])

    with config.set({"cupy.emulate-float64": True}):
        result = cp.asnumpy(
            band_chebyshev.propagate_incident_beam(cp.asarray(A), scales, direct=7)
        )

    expected = np.stack([scipy.linalg.expm(1j * s * A)[:, 7] for s in scales], 1)
    np.testing.assert_allclose(result, expected, atol=1e-11)


@requires_gpu
def test_prism_scan_is_unchanged_by_emulation():
    _skip_without_emulating_cublas()
    atoms = bulk("Si", cubic=True) * (2, 2, 3)
    results = {}
    for setting in (False, True):
        with config.set(
            {"device": "gpu", "precision": "float64", "cupy.emulate-float64": setting}
        ):
            potential = abtem.Potential(atoms, gpts=96, slice_thickness=2)
            s_matrix = abtem.SMatrix(
                potential=potential, energy=100e3, semiangle_cutoff=20
            )
            scan = abtem.GridScan(
                start=(0, 0), end=(1, 1), gpts=(4, 4), fractional=True,
                potential=potential,
            )  # fmt: skip
            measurement = s_matrix.scan(
                scan=scan, detectors=abtem.PixelatedDetector(max_angle=None)
            ).compute(progress_bar=False)
            results[setting] = measurement.to_cpu().array
    scale = np.abs(results[False]).max()
    np.testing.assert_allclose(results[True], results[False], atol=1e-13 * scale)
