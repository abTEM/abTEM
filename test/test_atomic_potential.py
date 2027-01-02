import ase
import hypothesis.strategies as st
import numpy as np
import pytest
from hypothesis import given

import abtem
from abtem.core.backend import asnumpy, get_array_module
from abtem.core.fft import real_fft2_available
from abtem.core.utils import get_dtype
from abtem.integrals import (
    _MAX_CACHE_ENTRIES,
    _MAX_SCATTERING_FACTOR_ENTRIES,
    GaussianProjectionIntegrals,
    QuadratureProjectionIntegrals,
    ScatteringFactorProjectionIntegrals,
    _DeviceArrayCache,
)
from utils import assert_array_matches_device, devices, gpu, si_cubic_atoms

# from abtem.integrals import GaussianProjectionIntegrals
from abtem.parametrizations import (
    KirklandParametrization,
    LobatoParametrization,
    PengParametrization,
)


@given(atomic_number=st.integers(min_value=1, max_value=98))
@pytest.mark.parametrize(
    "parametrization_a, parametrization_b",
    [
        (LobatoParametrization(), KirklandParametrization()),
        (LobatoParametrization(), PengParametrization()),
        (KirklandParametrization(), PengParametrization()),
    ],
    ids=["lobato-kirkland", "lobato-peng", "kirkland-peng"],
)
def test_parametrizations(atomic_number, parametrization_a, parametrization_b):
    k = np.linspace(0, 5, 100)
    assert np.allclose(
        parametrization_a.projected_scattering_factor(atomic_number)(k),
        parametrization_b.projected_scattering_factor(atomic_number)(k),
        atol=10,
        rtol=0.1,
    )
    r = np.linspace(0.2, 5, 100)
    assert np.allclose(
        parametrization_a.projected_potential(atomic_number)(r),
        parametrization_b.projected_potential(atomic_number)(r),
        atol=20,
        rtol=0.1,
    )


# @pytest.mark.parametrize('parameters',
#                          [{'gaussian_projection_integrals':
#                                GaussianProjectionIntegrals(correction_parametrization=None),
#                            'parametrization':
#                                PengParametrization()
#                            },
#                           {'gaussian_projection_integrals':
#                                GaussianProjectionIntegrals(correction_parametrization='lobato'),
#                            'parametrization': LobatoParametrization()
#                            }
#                           ], ids=['uncorrected', 'corrected'])
# def test_gaussian_projection_integrals(parameters):
#     parametrization = parameters['parametrization']
#     gaussian_projection_integrals = parameters['gaussian_projection_integrals']
#
#     symbol = 'C'
#     gpts = (256, 256)
#     sampling = (0.1, 0.1)
#     positions = np.array([[0, 0, 0]], dtype=np.float32)
#     a = -np.inf
#     b = np.inf
#
#     gaussian_scattering_factors = gaussian_projection_integrals.build('C', gpts, sampling)
#
#     projections = gaussian_scattering_factors.integrate_on_grid(
#         positions,
#         a,
#         b,
#         gpts,
#         sampling,
#         fourier_space=True)
#
#     k = np.abs(np.fft.fftfreq(gpts[0], sampling[0])).astype(np.float32)
#     analytical = parametrization.projected_scattering_factor(symbol)(k ** 2)
#     assert np.allclose(analytical, projections[0].real, rtol=1e-6)
#
#
# @pytest.mark.parametrize('fourier_space', [True, False])
# def test_finite_gaussian_projection_integrals(fourier_space):
#     gaussian_projection_integrals = GaussianProjectionIntegrals(correction_parametrization=None)
#
#     symbol = 'C'
#     gpts = (256, 256)
#     sampling = (0.02, 0.02)
#     positions = np.array([[0, 0, 0]], dtype=np.float32)
#     a = -.2
#     b = .2
#
#     gaussian_scattering_factors = gaussian_projection_integrals.build('C', gpts, sampling)
#
#     projections = gaussian_scattering_factors.integrate_on_grid(
#         positions,
#         a,
#         b,
#         gpts,
#         sampling,
#         fourier_space=fourier_space)
#
#     if fourier_space:
#         k = np.abs(np.fft.fftfreq(gpts[0], sampling[0])).astype(np.float32)
#         analytical = PengParametrization().finite_projected_scattering_factor(symbol)(k, a, b)
#         assert np.allclose(analytical, projections[0].real, rtol=1e-6)
#
#     else:
#         r = np.linspace(0, gpts[0] * sampling[0], gpts[0], endpoint=False)
#         analytical = PengParametrization().finite_projected_potential(symbol)(r, a, b)
#         assert np.allclose(analytical[:len(r) // 2], projections[0][:len(r) // 2], rtol=1e-6, atol=5)


# @pytest.mark.parametrize('parametrization',
#                          [LobatoParametrization(),
#                           KirklandParametrization()])
# def test_quadrature(parametrization):
#     quadrature = QuadratureProjectionIntegrals(parametrization, quad_order=20, cutoff_tolerance=1e-9)
#
#     symbol = 'Au'
#     gpts = (256, 256)
#     sampling = (0.05, 0.05)
#     xp = np
#     a = -20
#     b = 20
#
#     positions = xp.array([[0, 0, 0]], dtype=xp.float32)
#
#     table = quadrature.build_integral_table(symbol, min(sampling) / 2)
#
#     integrated = table.integrate_on_grid(positions, a, b, gpts, sampling)
#
#     r = np.linspace(0, gpts[0] * sampling[0], gpts[0], endpoint=False).astype(np.float32)
#     analytical = parametrization.projected_potential(symbol)(r[1:])
#
#     assert np.allclose(analytical, integrated[0, 1:], atol=2)
#

# def test_finite_projections():
#     quadrature = ProjectionQuadratureRule('lobato', quad_order=8, cutoff_tolerance=1e-4)
#     gaussian_projection_integrals = GaussianProjectionIntegrals()
#
#     symbol = 'C'
#     gpts = (256, 256)
#     sampling = (0.05, 0.05)
#     a = .1
#     b = 1
#
#     positions = np.array([[0, 0, 0]], dtype=np.float32)
#
#     table = quadrature.build_integral_table(symbol, min(sampling) / 2)
#
#     quadrature_potential = table.integrate_on_grid(positions, a, b, gpts, sampling)
#
#     gaussian_scattering_factors = gaussian_projection_integrals.build(symbol, gpts, sampling)
#
#     gaussian_potential = gaussian_scattering_factors.integrate_on_grid(positions, a, b, gpts, sampling)
#
#     assert np.allclose(quadrature_potential[0, :gpts[1] // 2], gaussian_potential[0, :gpts[1] // 2], atol=2)


class TestScatteringFactorCacheKey:
    """``get_scattering_factor`` cached on the chemical symbol alone.

    The cached array depends on the grid and on the device it was allocated
    on as well, so reusing one integrator across two potentials served the
    first potential's array to the second: a broadcast error for a new grid,
    and a numpy array handed to a cupy kernel for a new device. ``integrator``
    is a documented ``Potential`` parameter, so sharing one is ordinary use.
    """

    def test_second_grid_is_not_served_the_first_grids_array(self):
        integrator = ScatteringFactorProjectionIntegrals()
        for gpts, sampling in (((64, 64), (0.125, 0.125)), ((128, 128), (0.0625,) * 2)):
            array = integrator.get_scattering_factor("Si", gpts, sampling, "cpu")
            assert array.shape == gpts

    def test_potentials_on_two_grids_may_share_an_integrator(self):
        atoms = si_cubic_atoms()
        shared = ScatteringFactorProjectionIntegrals()
        for gpts in ((64, 64), (128, 128)):
            got = abtem.Potential(
                atoms, gpts=gpts, slice_thickness=1.0, integrator=shared
            ).build(lazy=False)
            reference = abtem.Potential(
                atoms,
                gpts=gpts,
                slice_thickness=1.0,
                integrator=ScatteringFactorProjectionIntegrals(),
            ).build(lazy=False)
            assert np.array_equal(got.array, reference.array)

    @devices
    def test_array_lands_on_the_requested_device(self, device):
        integrator = ScatteringFactorProjectionIntegrals()
        # Warm the cache on the cpu first: the array served for ``device``
        # must still be the one belonging to ``device``.
        integrator.get_scattering_factor("Si", (64, 64), (0.125, 0.125), "cpu")
        array = integrator.get_scattering_factor("Si", (64, 64), (0.125, 0.125), device)
        assert_array_matches_device(array, device)

    @devices
    def test_potential_may_share_an_integrator_across_devices(self, device):
        atoms = si_cubic_atoms()
        shared = ScatteringFactorProjectionIntegrals()
        abtem.Potential(
            atoms, gpts=(64, 64), slice_thickness=1.0, integrator=shared, device="cpu"
        ).build(lazy=False)
        got = abtem.Potential(
            atoms, gpts=(64, 64), slice_thickness=1.0, integrator=shared, device=device
        ).build(lazy=False)
        reference = abtem.Potential(
            atoms,
            gpts=(64, 64),
            slice_thickness=1.0,
            integrator=ScatteringFactorProjectionIntegrals(),
            device=device,
        ).build(lazy=False)
        assert np.allclose(
            np.asarray(got.to_cpu().array), np.asarray(reference.to_cpu().array)
        )

    def test_cache_is_bounded(self):
        """A full key admits an entry per grid, so it needs a bound."""
        integrator = ScatteringFactorProjectionIntegrals()
        for n in range(_MAX_SCATTERING_FACTOR_ENTRIES + 8):
            integrator.get_scattering_factor("Si", (8 + n,) * 2, (0.1, 0.1), "cpu")
        assert len(integrator.scattering_factors) <= _MAX_SCATTERING_FACTOR_ENTRIES

    def test_cache_is_least_recently_used_not_first_in_first_out(self):
        """A hit must refresh recency, or a sweep gets no benefit from it.

        This needs *more* distinct keys than the bound: with exactly maxsize
        keys nothing is ever evicted and FIFO and LRU are indistinguishable.
        """
        import collections

        integrator = ScatteringFactorProjectionIntegrals()
        recomputations: dict = collections.Counter()
        original = integrator._calculate_scattering_factor_on_device

        def counting(symbol, gpts, sampling, device_key):
            recomputations[tuple(gpts)] += 1
            return original(symbol, gpts, sampling, device_key)

        integrator._calculate_scattering_factor_on_device = counting

        kept = (8, 8)
        integrator.get_scattering_factor("Si", kept, (0.1, 0.1), "cpu")
        # Insert well past the bound, touching `kept` between each insertion so
        # it stays the most recently used entry. Under FIFO it would be evicted
        # first regardless; under LRU it survives.
        for n in range(_MAX_SCATTERING_FACTOR_ENTRIES + 8):
            integrator.get_scattering_factor("Si", (16 + n,) * 2, (0.1, 0.1), "cpu")
            integrator.get_scattering_factor("Si", kept, (0.1, 0.1), "cpu")
        assert len(integrator.scattering_factors) <= _MAX_SCATTERING_FACTOR_ENTRIES
        # Presence at the end proves nothing: under FIFO `kept` is evicted
        # repeatedly, but the very next lookup misses and re-inserts it at the
        # tail, so it is present either way. What separates LRU from FIFO is
        # how often it had to be *recomputed*.
        assert recomputations[kept] == 1, (
            f"`kept` was recomputed {recomputations[kept]} times; under LRU a "
            "touched entry is never evicted, so once is the only right answer"
        )

    def test_concurrent_access_does_not_race(self):
        """Hand-rolled dict eviction raced: two threads evicting the same key
        gave KeyError, and iteration could see the dict resized underneath.

        The race is in the cache's dict operations, not in the arrays, so the
        grids are small and the cache holds 4 entries for 12 grids: almost
        every call evicts. Restoring the racy eviction fails this in every one
        of 20 runs, within a fraction of a second; 4000 calls per thread on
        grids up to 207^2 took ~30 s."""
        import sys
        import threading

        errors = []

        def hammer(integrator, seed):
            try:
                for n in range(300):
                    g = 8 + ((seed * 7919 + n * 13) % 12)
                    integrator.get_scattering_factor(
                        "Si", (g, g), (0.1, 0.1), "cpu"
                    )
            except Exception as exc:  # noqa: BLE001 -- report, don't mask
                errors.append(exc)

        integrator = ScatteringFactorProjectionIntegrals()
        integrator._scattering_factors._maxsize = 4
        # A short switch interval makes the window reachable in seconds
        # instead of relying on luck.
        previous = sys.getswitchinterval()
        sys.setswitchinterval(1e-6)
        try:
            threads = [
                threading.Thread(target=hammer, args=(integrator, i))
                for i in range(8)
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
        finally:
            sys.setswitchinterval(previous)

        assert not errors, f"{len(errors)} failures, first: {errors[0]!r}"


class TestScatteringFactorIntegratorIsAPlainObject:
    """The cache must not make the integrator unpicklable, unequal or uncopyable.

    A per-instance ``functools.lru_cache`` around a bound method was tried and
    broke all three: the wrapper resolves by ``__qualname__`` so neither pickle
    nor cloudpickle can serialise it (which disables dask's processes scheduler
    and distributed, and therefore the multi-GPU path the cache exists to
    serve); ``EqualityMixin`` compares ``__dict__`` and a wrapper has identity
    equality; and ``_lru_cache_wrapper.__deepcopy__`` returns ``self``, so a
    "copy" shared the original's cache and stayed bound to the original.
    """

    @staticmethod
    def _warmed():
        integrator = ScatteringFactorProjectionIntegrals()
        integrator.get_scattering_factor("Si", (64, 64), (0.1, 0.1), "cpu")
        return integrator

    def _potential(self, **kwargs):
        import ase.build

        return abtem.Potential(
            ase.build.bulk("Si", cubic=True),
            gpts=(64, 64),
            num_slices=6,
            **kwargs,
        )

    def test_pickles(self):
        import pickle

        assert isinstance(
            pickle.loads(pickle.dumps(self._warmed())),
            ScatteringFactorProjectionIntegrals,
        )

    def test_potential_cloudpickles(self):
        cloudpickle = pytest.importorskip("cloudpickle")
        assert isinstance(
            cloudpickle.loads(cloudpickle.dumps(self._potential())), abtem.Potential
        )

    @pytest.mark.slow  # ~10 s of process-pool start-up
    def test_builds_under_the_processes_scheduler(self):
        """The processes scheduler round-trips the graph through pickle."""
        import dask

        with dask.config.set(scheduler="processes"):
            built = self._potential().build(lazy=True).compute(progress_bar=False)
        assert built.array.shape == (6, 64, 64)

    def test_tokenizes_deterministically(self):
        """dask falls back to a random token when pickling fails."""
        import dask

        assert len({dask.base.tokenize(self._potential()) for _ in range(3)}) == 1

    def test_two_fresh_integrators_compare_equal(self):
        assert ScatteringFactorProjectionIntegrals() == (
            ScatteringFactorProjectionIntegrals()
        )
        assert self._potential() == self._potential()

    def test_deepcopy_is_independent(self):
        """A copy starts cold and cannot disturb the original.

        The clone's cache is empty rather than a copy of the original's:
        __getstate__ drops caches, and deepcopy goes through it. That is the
        point -- a cache is per-worker state, not part of the object's value --
        so what this test pins is independence in both directions, not that the
        contents were carried over.
        """
        import copy

        original = self._warmed()
        before = len(original.scattering_factors)
        assert before > 0

        clone = copy.deepcopy(original)
        assert clone.scattering_factors is not original.scattering_factors
        assert len(clone.scattering_factors) == 0

        clone.get_scattering_factor("Si", (32, 32), (0.1, 0.1), "cpu")
        assert len(clone.scattering_factors) == 1
        assert len(original.scattering_factors) == before

    def test_cached_arrays_are_freed_without_a_cyclic_collection(self):
        """The wrapper made instance -> cache -> bound method -> instance."""
        import gc
        import weakref

        gc.disable()
        try:
            integrator = self._warmed()
            reference = weakref.ref(integrator)
            del integrator
            assert reference() is None
        finally:
            gc.enable()

    @pytest.mark.parametrize(
        "device", ["cpu", np, pytest.param(np.zeros(3), id="array")]
    )
    def test_device_may_be_any_form_get_array_module_accepts(self, device):
        """``device`` is not part of the key, so it need not be hashable."""
        integrator = ScatteringFactorProjectionIntegrals()
        integrator.get_scattering_factor("Si", (64, 64), (0.1, 0.1), device)
        integrator.get_scattering_factor("Si", (64, 64), (0.1, 0.1), "cpu")
        # All spellings of the same physical device share one canonical entry.
        assert len(integrator.scattering_factors) == 1


def _assert_no_key_component_may_be_dropped(make, call, variations):
    """Warm a shared integrator with ``call``'s defaults, then change one key
    component at a time: the shared integrator must return exactly what a fresh
    one does. ``call`` returns a tuple of arrays.

    Each variation must also change the value, or a key that dropped that
    component would hand back the warmed value and pass unseen.
    """

    def same(x, y):
        return all(
            a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a, b)
            for a, b in zip(x, y)
        )

    for component, other in variations:
        shared = make()
        warmed = call(shared)
        got = call(shared, **{component: other})
        reference = call(make(), **{component: other})
        assert same(got, reference), f"{component}={other!r} served a stale value"
        assert not same(warmed, reference), (
            f"{component}={other!r} does not change the value, so dropping it "
            "from the key would go unseen"
        )


class TestAtomsArePlacedExactly:
    """The infinite projection shared each atom between four pixels, so the high
    frequencies of its potential depended on where it sat inside a pixel
    (abTEM#747): an annular signal was 19 % low for an atom between four 0.1 Å
    pixels."""

    @staticmethod
    def _atoms():
        cell = (6.0, 7.0, 2.0)
        positions = np.random.default_rng(1).uniform(0, 1, (6, 3)) * cell
        return ase.Atoms("SrTiOOSrTi", positions=positions, cell=cell, pbc=True)

    def _coefficients(self, integrator, gpts, device):
        sampling = (6.0 / gpts[0], 7.0 / gpts[1])
        array = integrator.integrate_on_grid(
            self._atoms(), 0.0, 2.0, gpts, sampling, device=device
        )
        assert_array_matches_device(array, device)
        return np.fft.fft2(asnumpy(array).astype(np.float64)) / (gpts[0] * gpts[1])

    # The complex transforms of the FFTW default and the real ones of NumPy take
    # different paths from the half spectrum of the atoms to the potential.
    @pytest.mark.parametrize("fft", ["fftw", "numpy"])
    @pytest.mark.parametrize("gpts", [(32, 36), (33, 37)], ids=["even", "odd"])
    @pytest.mark.parametrize(
        "integrator",
        [ScatteringFactorProjectionIntegrals, GaussianProjectionIntegrals],
    )
    @devices
    def test_a_coarse_grid_holds_the_frequencies_of_a_fine_one(
        self, device, integrator, gpts, fft
    ):
        with abtem.config.set({"fft": fft}):
            coarse = self._coefficients(integrator(), gpts, device)
            fine = self._coefficients(integrator(), (2 * gpts[0], 2 * gpts[1]), device)

        i = np.fft.fftfreq(gpts[0], 1 / gpts[0]).astype(int)
        j = np.fft.fftfreq(gpts[1], 1 / gpts[1]).astype(int)
        difference = np.abs(coarse - fine[np.ix_(i, j)])
        # Up to the antialiasing cutoff, 2/3 of the Nyquist frequency, beyond
        # which the potential of each grid is tapered to zero
        aperture = np.hypot(2 * i[:, None] / gpts[0], 2 * j[None] / gpts[1]) <= 2 / 3
        assert aperture.sum() > 0.25 * aperture.size

        assert difference[aperture].max() < 1e-6 * np.abs(coarse).max()

    @pytest.mark.parametrize("cutoff", [2 / 3, 1.0])
    @devices
    def test_the_potential_is_tapered_outside_the_aperture_only(self, device, cutoff):
        with abtem.config.set({"antialias.cutoff": cutoff}):
            tapered = self._coefficients(
                ScatteringFactorProjectionIntegrals(), (32, 36), device
            )
            fine = self._coefficients(
                ScatteringFactorProjectionIntegrals(), (64, 72), device
            )
        i = np.fft.fftfreq(32, 1 / 32).astype(int)
        j = np.fft.fftfreq(36, 1 / 36).astype(int)
        # as fractions of the coarse grid's Nyquist frequency
        k = np.hypot(2 * i[:, None] / 32, 2 * j[None] / 36)
        outer = (k > 0.8) & (np.abs(i[:, None]) < 16) & (np.abs(j[None]) < 18)
        ratio = np.abs(tapered)[outer] / np.abs(fine[np.ix_(i, j)])[outer]

        if cutoff == 1.0:
            np.testing.assert_allclose(ratio, 1.0, rtol=1e-4)
        else:
            assert ratio.max() < 0.9
            assert np.abs(tapered)[k >= 1.0].max() < 1e-6 * np.abs(tapered).max()

    @pytest.mark.parametrize("precision", ["float32", "float64"])
    @pytest.mark.parametrize("cutoff", [2 / 3, 1.0], ids=["kernel", "sum"])
    @pytest.mark.parametrize(
        "gpts", [(8, 10), (9, 7), (64, 81)], ids=["even", "odd", "large"]
    )
    @devices
    def test_delta_spectrum_is_the_sum_of_the_phases(
        self, device, gpts, cutoff, precision, monkeypatch
    ):
        import abtem.integrals as integrals

        # in several blocks
        monkeypatch.setattr(integrals, "_ATOMS_PER_PRODUCT", 3)
        monkeypatch.setattr(integrals, "_ATOMS_PER_SPREAD", 3)
        xp = get_array_module(device)
        if precision == "float64" and device == "mps":
            pytest.skip("no double precision on Metal")
        rng = np.random.default_rng(2)
        # in pixels, and some of them outside the grid
        positions = rng.uniform(-1, 2, (8, 2)) * gpts
        weights = rng.uniform(0.5, 1.5, 8)

        def spectrum(order):
            with abtem.config.set(
                {"precision": precision, "antialias.cutoff": cutoff}
            ):
                return integrals.delta_spectrum(
                    positions[order],
                    gpts,
                    weights=xp.asarray(weights[order], dtype=get_dtype()),
                    xp=xp,
                )

        got = spectrum(np.arange(8))
        assert_array_matches_device(got, device)

        def phases(x, n, j):
            out = np.exp(-2j * np.pi * np.outer(j, x) / n)
            if n % 2 == 0:
                out[n // 2] = np.cos(np.pi * x)
            return out

        n, m = gpts
        rows = phases(positions[:, 0], n, np.fft.fftfreq(n, 1 / n))
        columns = phases(positions[:, 1], m, np.arange(m // 2 + 1))
        expected = (rows * weights) @ columns.T

        if cutoff < 1.0:
            # the kernel is accurate inside the antialiasing aperture
            i = 2 * np.fft.fftfreq(n)[:, None]
            j = 2 * np.arange(m // 2 + 1)[None] / m
            inside = np.hypot(i, j) <= cutoff
        else:
            inside = np.ones(expected.shape, dtype=bool)

        # single-precision rounding reaches 2.4e-5 and depends on the machine; with a
        # kernel two pixels narrower the test still fails
        atol = 3e-5 if precision == "float32" else 2e-11
        np.testing.assert_allclose(
            asnumpy(got)[inside], expected[inside], rtol=0, atol=atol
        )

        # neither the order of the atoms nor the run changes a bit of it
        np.testing.assert_array_equal(
            asnumpy(spectrum(rng.permutation(8))), asnumpy(got)
        )


def _aperture_coefficients(array, sampling, cutoff=0.66):
    """Fourier coefficients inside `cutoff` of the Nyquist frequency, and their
    frequencies."""
    k = np.fft.fftfreq(array.shape[-1], sampling)
    k = np.hypot(k[:, None], k[None])
    inside = k <= cutoff * 0.5 / sampling
    return np.fft.fft2(array)[..., inside] * sampling**2, k[inside]


class TestSmoothingWidths:
    """The `sigmas` of a parametrization smooth by a Gaussian exactly, in every
    projection. The finite one filtered with a Gaussian sampled at the pixels, 17 % of
    a coefficient off for a width of a third of a pixel, and the Gaussian one ignored
    the widths."""

    @pytest.mark.parametrize(
        "integrator, atol",
        [
            (ScatteringFactorProjectionIntegrals, 1e-10),
            (QuadratureProjectionIntegrals, 1e-3),
            (GaussianProjectionIntegrals, 1e-10),
        ],
    )
    @pytest.mark.parametrize("sigma", [0.03, 0.08])
    @devices
    def test_only_the_elements_given_a_width_are_smoothed(
        self, device, sigma, integrator, atol
    ):
        if device == "mps":
            pytest.skip("no double precision on Metal")

        def coefficients(symbols, sigmas):
            atoms = ase.Atoms("MgO", [(5.03, 5.0, 2.6), (6.0, 6.37, 2.6)])
            atoms = atoms[[atom.symbol in symbols for atom in atoms]]
            parametrization = LobatoParametrization(sigmas=sigmas)
            array = integrator(parametrization=parametrization).integrate_on_grid(
                atoms, 0.0, 5.2, gpts=(120, 120), sampling=(0.1, 0.1), device=device
            )
            return _aperture_coefficients(asnumpy(array), 0.1)

        with abtem.config.set({"precision": "float64"}):
            smoothed, k = coefficients(("Mg", "O"), {"Mg": sigma})
            magnesium, _ = coefficients(("Mg",), {})
            oxygen, _ = coefficients(("O",), {})

        magnesium *= np.exp(-2 * np.pi**2 * sigma**2 * k**2)
        scattering_factor = LobatoParametrization().projected_scattering_factor("Mg")
        np.testing.assert_allclose(
            (smoothed - magnesium - oxygen) / scattering_factor(k**2),
            0,
            atol=atol,
        )

    def test_widths_of_the_gaussian_parametrization_alone_are_refused(self):
        gaussians = PengParametrization(sigmas=0.05)
        with pytest.raises(ValueError, match="sigmas"):
            GaussianProjectionIntegrals(gaussian_parametrization=gaussians)
        GaussianProjectionIntegrals(
            parametrization=LobatoParametrization(sigmas=0.05),
            gaussian_parametrization=gaussians,
        )


class TestFiniteProjectionIsBandLimited:
    """The radial tables hold the potential band-limited to the grid, so its pixel
    samples have the same Fourier coefficients wherever an atom sits in a pixel.
    Samples of the potential itself aliased its core: the coefficients differed by
    some 20 % between positions on 0.1 A pixels."""

    @staticmethod
    def _coefficients(projection, gpts, offset, device, z=3.1):
        """Each slice's Fourier coefficients, referred to the atom, inside the
        antialiasing aperture."""
        cell = (6.4, 6.4, 6.0)
        sampling = np.array(cell[:2]) / gpts
        position = (np.array(gpts) // 2 + offset) * sampling
        with abtem.config.set({"precision": "float64"}):
            array = asnumpy(
                abtem.Potential(
                    ase.Atoms("Au", positions=[(*position, z)], cell=cell, pbc=True),
                    gpts=gpts,
                    slice_thickness=1.0 if projection == "finite" else 6.0,
                    projection=projection,
                    device=device,
                )
                .build(lazy=False)
                .array
            )
        # the frequencies of the cell, the same whatever the pixels
        k = np.arange(-12, 13) / 6.4
        spectrum = np.fft.fft2(array)[
            :, np.arange(-12, 13)[:, None], np.arange(-12, 13)[None]
        ]
        spectrum *= np.prod(sampling)
        spectrum *= np.exp(2j * np.pi * (k[:, None] * position[0] + k * position[1]))
        # the aperture of the coarsest pixels tested, 0.1 A
        return spectrum[:, np.hypot(k[:, None], k[None]) <= 10 / 3]

    @pytest.mark.parametrize("gpts", [(64, 64), (64, 96)], ids=["square", "uneven"])
    @devices
    def test_it_does_not_depend_on_where_the_atom_sits_in_a_pixel(self, device, gpts):
        if device == "mps":
            pytest.skip("no double precision on Metal")
        on_pixel = self._coefficients("finite", gpts, (0, 0), device)
        for offset in ((0.5, 0.5), (0.27, 0.71)):
            moved = self._coefficients("finite", gpts, offset, device)
            np.testing.assert_allclose(
                moved, on_pixel, rtol=0, atol=2e-4 * np.abs(on_pixel).max()
            )

    @devices
    def test_the_slices_add_up_to_the_infinite_projection(self, device):
        if device == "mps":
            pytest.skip("no double precision on Metal")
        slices = self._coefficients("finite", (64, 64), (0.27, 0.71), device)
        full = self._coefficients("infinite", (64, 64), (0.27, 0.71), device)
        # what is left is the potential cut off at `cutoff_tolerance`
        np.testing.assert_allclose(
            slices.sum(0), full[0], rtol=0, atol=2e-3 * np.abs(full).max()
        )

    @devices
    def test_the_fast_interpolations_of_the_table_are_integrate(
        self, device, monkeypatch
    ):
        monkeypatch.setattr("abtem.integrals._ROWS_PER_INTERPOLATION", 7)
        integrator = QuadratureProjectionIntegrals()
        table = integrator.get_integral_table("Si", (0.2, 0.2))
        rng = np.random.default_rng(0)
        # also beyond the ends of the table, where it extrapolates
        a = rng.uniform(-12, 12, 20)
        b = a + rng.uniform(0, 2, 20)
        expected = table.integrate(a, b)
        atol = 1e-12 * np.abs(table.values).max()
        np.testing.assert_allclose(
            table._integrate_compiled(a, b, np.float64), expected, rtol=0, atol=atol
        )
        if device == "mps":
            return  # no double precision on Metal
        xp = get_array_module(device)
        got = table._integrate_on_device(a, b, xp.asarray(table.values), np.float64)
        np.testing.assert_allclose(asnumpy(got), expected, rtol=0, atol=atol)

    def test_the_tables_follow_the_antialiasing_cutoff(self):
        integrator = QuadratureProjectionIntegrals()
        first = integrator.get_integral_table("Si", (0.1, 0.1))
        with abtem.config.set({"antialias.cutoff": 0.5}):
            second = integrator.get_integral_table("Si", (0.1, 0.1))
        assert integrator.get_integral_table("Si", (0.1, 0.1)) is first
        assert not np.array_equal(first.values, second.values)


class TestSlicesOfSeveralElements:
    """`generate_slices` allocated a slice of zeros and added the integral to it
    whenever the atoms had more than one element."""

    @devices
    def test_a_slice_is_the_integral_of_its_atoms(self, device):
        integrator = ScatteringFactorProjectionIntegrals()
        potential = abtem.Potential(
            ase.Atoms(
                "ZrOZrO",
                positions=[(3, 3.1, 0.5), (9, 8.7, 2.5), (6.2, 1.3, 1.5), (4, 7.7, 0.4)],
                cell=(12.8, 12.1, 4.0),
            ),
            gpts=(64, 64),
            slice_thickness=1.0,
            integrator=integrator,
            device=device,
        )
        sliced = potential.get_sliced_atoms()
        slices = list(potential.generate_slices())
        assert len(slices) == len(potential) == 4
        for index, slice_ in enumerate(slices):
            expected = integrator.integrate_on_grid(
                sliced.get_atoms_in_slices(index),
                a=sliced.slice_limits[index][0],
                b=sliced.slice_limits[index][1],
                gpts=potential.gpts,
                sampling=potential.sampling,
                device=device,
            )
            assert slice_.array.shape == (1, 64, 64)
            assert np.array_equal(asnumpy(slice_.array[0]), asnumpy(expected))


class TestInfiniteProjectionUsesRealFFTs:
    """The deltas are real and the factor real and even, so the spectrum is Hermitian
    and its half, the layout of `rfft2`, holds all of it."""

    @staticmethod
    def _potential(device, gpts, integrator=None):
        return abtem.Potential(
            ase.Atoms(
                "ZrOZrO",
                positions=[
                    (3.0, 3.1, 0.5),
                    (9.0, 8.7, 2.5),
                    (6.2, 1.3, 1.5),
                    (4.0, 7.7, 0.4),
                ],
                cell=(12.8, 12.1, 4.0),
            ),
            gpts=gpts,
            slice_thickness=1.0,
            integrator=integrator or ScatteringFactorProjectionIntegrals(),
            device=device,
        )

    @devices
    @pytest.mark.usefixtures("normal_transmission_grid")
    @pytest.mark.parametrize("precision", ["float32", "float64"])
    @pytest.mark.parametrize("gpts", [(64, 64), (64, 48), (63, 64), (64, 63), (45, 45)])
    def test_matches_the_complex_transforms(self, device, precision, gpts, monkeypatch):
        import abtem.core.fft as fft

        if precision == "float64" and device == gpu.values[0] == "mps":
            pytest.skip("on Metal, float64 is the emulation, with its own transforms")
        inverse_calls = []
        irfft2 = fft.irfft2
        monkeypatch.setattr(
            fft, "irfft2", lambda *a, **k: inverse_calls.append(1) or irfft2(*a, **k)
        )
        with abtem.config.set({"fft": "numpy", "precision": precision}):
            real = asnumpy(self._potential(device, gpts).build(lazy=False).array)
            # one inverse transform per slice that has atoms, whatever its elements,
            # and no forward transform of the atoms at all
            assert len(inverse_calls) == 3

            monkeypatch.setattr(fft, "real_fft2_available", lambda x: False)
            complex_ = asnumpy(self._potential(device, gpts).build(lazy=False).array)
            assert len(inverse_calls) == 3

        assert real.dtype == complex_.dtype == np.dtype(precision)
        # rounding only: the transforms differ in how they round, and dividing by the
        # transform of the spreading kernel raises that near the Nyquist frequency
        epsilon = np.finfo(precision).eps
        assert np.abs(real - complex_).max() <= 100 * epsilon * np.abs(complex_).max()

    @devices
    @pytest.mark.parametrize("shape", [(8, 8), (9, 8), (8, 9), (5, 1)])
    def test_the_full_spectrum_of_real_data_from_its_half(self, device, shape):
        from abtem.core.fft import full_spectrum

        data = np.random.default_rng(0).random(shape)
        expected = np.fft.fft2(data).astype(np.complex64)
        half = get_array_module(device).asarray(expected[:, : shape[1] // 2 + 1])
        got = full_spectrum(half, shape[1])
        assert_array_matches_device(got, device)
        np.testing.assert_allclose(asnumpy(got), expected, rtol=0, atol=1e-5)

    @devices
    @pytest.mark.parametrize("shape", [(32, 32), (31, 32), (32, 31), (3, 17, 18)])
    def test_the_transforms_work_on_every_device_without_a_warning(self, device, shape):
        """Metal warned that it resized its output of the transforms of real data."""
        import warnings

        from abtem.core.fft import irfft2, rfft2

        xp = get_array_module(device)
        array = np.random.default_rng(0).random(shape).astype(np.float32)
        with abtem.config.set({"fft": "numpy"}), warnings.catch_warnings():
            warnings.simplefilter("error")
            half = rfft2(xp.asarray(array))
            assert half.dtype == np.complex64
            assert tuple(half.shape) == shape[:-1] + (shape[-1] // 2 + 1,)
            back = irfft2(half, s=shape[-2:])
            assert back.dtype == np.float32
            assert tuple(back.shape) == shape
        np.testing.assert_allclose(asnumpy(back), array, atol=1e-5)
        reference = np.fft.rfft2(array.astype(np.float64))
        np.testing.assert_allclose(asnumpy(half), reference, rtol=1e-4, atol=1e-3)

    def test_other_libraries_keep_the_complex_transforms(self):
        from abtem.core.fft import real_fft2_available

        for library in ("fftw", "mkl"):
            with abtem.config.set({"fft": library}):
                assert not real_fft2_available(np.zeros((4, 4)))
        with abtem.config.set({"fft": "numpy"}):
            assert real_fft2_available(np.zeros((4, 4)))
            assert not real_fft2_available(__import__("dask.array").array.zeros((4, 4)))

    @pytest.mark.parametrize("shape", [(8, 8), (8, 7), (7, 8), (5, 6)])
    def test_the_transforms_invert_each_other(self, shape):
        from abtem.core.fft import irfft2, rfft2

        array = np.random.default_rng(0).random(shape)
        with abtem.config.set({"fft": "numpy"}):
            half = rfft2(array)
            assert half.shape == (shape[0], shape[1] // 2 + 1)
            np.testing.assert_allclose(irfft2(half, s=shape), array, atol=1e-12)
            np.testing.assert_allclose(half, np.fft.fft2(array)[:, : half.shape[1]])


class TestIntegratorCaches:
    """Caches in integrals.py, keyed on less than their value depends on.

    ``QuadratureProjectionIntegrals._tables`` was keyed on the element alone
    while the table is built from ``sampling``; every key omitted the precision
    config, through which every cached value is built. Two further caches in
    ``GaussianProjectionIntegrals`` computed a key, missed, recomputed and never
    stored, and are removed rather than repaired.
    """

    @staticmethod
    def _atoms(a=5.65):
        import ase.build

        # Two elements on purpose. Note this is necessary but not sufficient:
        # a potential-level shared-vs-fresh comparison cannot detect a
        # symbol-blind key either way, because both sides serve the first
        # element's array to the second and therefore agree. Only the
        # method-level probes below catch that one.
        return ase.build.bulk("GaAs", crystalstructure="zincblende", a=a, cubic=True)

    def _build(self, integrator, gpts=None, sampling=None, a=5.65, **kwargs):
        """Build a potential.

        `sampling` is honoured. An earlier version of this helper accepted it
        and dropped it on the floor, so every case that meant to vary sampling
        independently of the grid silently varied neither -- and the lattice
        constant knob is what makes "independently" possible at all, since with
        a fixed cell sampling is just extent/gpts.
        """
        grid = {}
        if gpts is not None:
            grid["gpts"] = gpts
        if sampling is not None:
            grid["sampling"] = sampling
        if not grid:
            grid["gpts"] = (64, 64)
        return abtem.Potential(
            self._atoms(a=a), slice_thickness=1.0,
            integrator=integrator, **grid, **kwargs,
        ).build(lazy=False)

    def test_integral_tables_are_keyed_on_sampling(self):
        """Keyed on the element alone, a sampling sweep was ~54 % wrong."""
        shared = QuadratureProjectionIntegrals()
        self._build(shared, gpts=(32, 32))
        got = self._build(shared, gpts=(128, 128))
        reference = self._build(QuadratureProjectionIntegrals(), gpts=(128, 128))
        assert np.array_equal(got.array, reference.array)
        assert len(shared._tables) == 4  # two elements x two samplings

    # ------------------------------------------------------------------
    # Key-completeness, probed one component at a time at the *method* level.
    #
    # The potential-level tests above cannot do this job. A shared-vs-fresh
    # comparison of two full builds is blind to a key that drops the chemical
    # symbol, because both sides serve the first element's array to the second
    # and therefore agree with each other. Calling the cached method directly,
    # with exactly one component changed from the warmed call, is what makes
    # each component observable.

    @staticmethod
    def _scattering_factor(
        integrator, symbol="Ga", gpts=(64, 64), sampling=(0.10, 0.10),
        precision="float32",
    ):
        with abtem.config.set({"precision": precision}):
            return (
                np.asarray(
                    integrator.get_scattering_factor(symbol, gpts, sampling, "cpu")
                ),
            )

    @staticmethod
    def _table(integrator, symbol="Ga", sampling=(0.10, 0.10), precision="float32"):
        with abtem.config.set({"precision": precision}):
            table = integrator.get_integral_table(symbol, sampling)
        return np.asarray(table.values), np.asarray(table.radial_gpts)

    @staticmethod
    def _gaussian_on_grid(
        integrator, gpts=(64, 64), sampling=(0.10, 0.10), precision="float32"
    ):
        import ase.build

        atoms = ase.build.bulk("Si", cubic=True)
        with abtem.config.set({"precision": precision, "fft": "numpy"}):
            return (
                np.asarray(
                    integrator.integrate_on_grid(
                        atoms, a=0.0, b=1.0, gpts=gpts, sampling=sampling, device="cpu"
                    )
                ),
            )

    @pytest.mark.parametrize("cache", ["scattering_factor", "integral_table", "sinc"])
    def test_no_key_component_may_be_dropped(self, cache):
        """One case per cache (each builds its key separately); the components
        of one key are looped over inside.

        The sinc case goes through integrate_on_grid, which also reads the
        gaussian and correction caches; those two are probed on their own in
        TestGaussianProjectionIntegralsUsable.
        """
        grid = [("gpts", (96, 96)), ("sampling", (0.13, 0.13))]
        precision = [("precision", "float64")]
        make, call, variations = {
            "scattering_factor": (
                ScatteringFactorProjectionIntegrals,
                self._scattering_factor,
                [("symbol", "As"), *grid, *precision],
            ),
            "integral_table": (
                QuadratureProjectionIntegrals,
                self._table,
                [("symbol", "As"), ("sampling", (0.13, 0.13)), *precision],
            ),
            "sinc": (GaussianProjectionIntegrals, self._gaussian_on_grid,
                     [*grid, *precision]),
        }[cache]
        _assert_no_key_component_may_be_dropped(make, call, variations)

    def test_the_sorted_disk_is_not_served_across_precisions(self):
        """The disk is sized int(ceil(cutoff / min(sampling))), and `cutoff` is
        precision-dependent, so the key needs precision even though the disk
        itself is integer offsets.

        The sampling below is not arbitrary: cases where the two precisions
        want different radii have to be solved for (cutoff32/m <= s <
        cutoff64/m), not scanned for. Si wants radius 18 at float32 and 19 at
        float64 here, and serving the float32 disk to the float64 build is
        wrong by 4.6e-05 on a peak of 312.
        """
        import ase

        sampling = 0.281458955844481
        atoms = ase.Atoms(
            "Si", positions=[(2.0, 2.0, 0.5)], cell=(sampling * 80, sampling * 80, 1.0)
        )

        def build(integrator, precision):
            with abtem.config.set({"precision": precision, "fft": "numpy"}):
                return np.asarray(
                    abtem.Potential(
                        atoms, sampling=(sampling, sampling), slice_thickness=1.0,
                        integrator=integrator,
                    ).build(lazy=False).array
                )

        shared = QuadratureProjectionIntegrals()
        build(shared, "float32")
        got = build(shared, "float64")
        reference = build(QuadratureProjectionIntegrals(), "float64")
        assert np.array_equal(got, reference)

    def test_the_public_caches_still_behave_like_the_dicts_they_replaced(self):
        """`tables` and `scattering_factors` are public and were plain dicts.

        Keeping them dict-like is the entire reason the container is a Mapping,
        so the two-argument `get(key, default)` has to work: a one-argument
        override shadows Mapping.get and turns ordinary dict usage into a
        TypeError.
        """
        integrator = ScatteringFactorProjectionIntegrals()
        self._build(integrator)
        cache = integrator.scattering_factors
        key = next(iter(cache))

        assert cache.get(key) is not None
        assert cache.get(("absent",)) is None
        assert cache.get(("absent",), "fallback") == "fallback"
        assert key in cache
        assert len(list(cache.keys())) == len(cache)
        assert len(dict(cache.items())) == len(cache)
        assert cache[key] is cache.get(key)

    def test_the_sorted_disk_is_not_served_across_elements(self):
        """The disk is sized from the element's own cutoff.

        A potential-level shared-vs-fresh comparison cannot see this: both
        sides would serve the first element's disk to the second and agree.
        What makes it observable is a cell whose *lower* atomic number has the
        *smaller* cutoff -- H (3.3499 A, radius 34 at this sampling) is
        processed before Au (5.0342 A, radius 51), so a symbol-blind key hands
        Au a disk too small by 17 pixels and truncates it.
        """
        import ase

        atoms = ase.Atoms(
            "HAu", positions=[(3.0, 3.0, 0.5), (9.0, 9.0, 0.5)], cell=(12.8, 12.8, 1.0)
        )
        with abtem.config.set({"fft": "numpy"}):
            got = np.asarray(
                abtem.Potential(
                    atoms, sampling=(0.1, 0.1), slice_thickness=1.0,
                    integrator=QuadratureProjectionIntegrals(),
                ).build(lazy=False).array
            )
            # The oracle is the same cell built one element at a time, where
            # no sharing can occur: their sum is what the mixed build must be.
            separate = sum(
                np.asarray(
                    abtem.Potential(
                        ase.Atoms(
                            symbol, positions=[position], cell=(12.8, 12.8, 1.0)
                        ),
                        sampling=(0.1, 0.1), slice_thickness=1.0,
                        integrator=QuadratureProjectionIntegrals(),
                    ).build(lazy=False).array
                )
                for symbol, position in (("H", (3.0, 3.0, 0.5)), ("Au", (9.0, 9.0, 0.5)))
            )
        assert np.abs(got - separate).max() < 1e-6 * np.abs(separate).max()

    def test_sorted_disks_are_bounded(self):
        integrator = QuadratureProjectionIntegrals()
        caches = (integrator._sorted_disks, integrator._tables)
        assert all(cache._maxsize == _MAX_CACHE_ENTRIES for cache in caches)

        # A bound of 4 rather than 32: filling it takes a potential build per
        # entry, which for 32 + 8 grids took seconds.
        for cache in caches:
            cache._maxsize = 4
        for n in range(4 + 8):
            self._build(integrator, gpts=(32 + 2 * n,) * 2)
        # full, not just bounded: every grid added entries, and some were evicted
        assert [len(cache) for cache in caches] == [4, 4]

    def test_results_do_not_depend_on_cache_state(self):
        """Vary the grid and the sampling independently, not together."""
        shared = ScatteringFactorProjectionIntegrals()
        cases = [
            dict(gpts=(64, 64)),
            dict(gpts=(96, 96)),
            dict(gpts=(64, 64)),
            # Same gpts as case 1, different sampling (via the lattice
            # constant); then same sampling as case 1, different gpts.
            dict(gpts=(64, 64), a=7.20),
            dict(sampling=(5.65 / 64, 5.65 / 64), a=8.475),
        ]
        for case in cases:
            got = self._build(shared, **case)
            reference = self._build(
                ScatteringFactorProjectionIntegrals(), **case
            )
            assert np.array_equal(got.array, reference.array)

    def test_caches_restored_from_an_older_pickle_still_work(self):
        """A pickle may predate a cache, and a restored plain dict has no put."""
        import pickle

        missing = GaussianProjectionIntegrals()
        missing.__dict__.pop("_corrections", None)
        restored = pickle.loads(pickle.dumps(missing))
        assert isinstance(restored._corrections, _DeviceArrayCache)

        # A state dict as an *older* abTEM would have written it: the cache is
        # a plain dict, with .get but no .put, so the miss path -- not the hit
        # path -- raised AttributeError. It has to be built by hand rather than
        # round-tripped, because __getstate__ now drops caches, so no pickle
        # this version writes carries one.
        legacy_state = QuadratureProjectionIntegrals().__dict__.copy()
        legacy_state["_tables"] = {("Ga", (0.1, 0.1), "float32"): "entry"}
        restored = QuadratureProjectionIntegrals.__new__(QuadratureProjectionIntegrals)
        restored.__setstate__(legacy_state)
        assert isinstance(restored._tables, _DeviceArrayCache)
        # Empty, not carried over: those entries are keyed in the old shape,
        # and serving a value found under an incomplete key is the defect this
        # commit fixes. Recomputing them costs a miss.
        assert len(restored._tables) == 0
        # The miss path is the one that used to raise AttributeError.
        self._build(restored)

    def test_the_gaussian_caches_are_keyed_and_transient(self):
        """The parent commit deleted these as unusable -- never storing, no
        precision in the key, and shipped into every task graph. They are back
        with the key they needed, and excluded from pickling."""
        import pickle

        integrator = GaussianProjectionIntegrals()
        integrator.get_gaussians("Si", (64, 64), (0.1, 0.1))
        assert len(integrator._gaussians) == 1
        assert len(pickle.dumps(integrator)) == len(
            pickle.dumps(GaussianProjectionIntegrals())
        )

    def test_the_integrator_stays_picklable_comparable_and_copyable(self):
        """The three things a per-instance lru_cache broke in #388."""
        import copy
        import pickle

        used, fresh = QuadratureProjectionIntegrals(), QuadratureProjectionIntegrals()
        self._build(used)
        assert isinstance(
            pickle.loads(pickle.dumps(used)), QuadratureProjectionIntegrals
        )
        assert used == fresh
        # deepcopy goes through __getstate__, which drops the caches, so the
        # copy starts empty -- and must be its own object, not a shared one.
        clone = copy.deepcopy(used)
        assert clone._tables is not used._tables
        assert len(clone._tables) == 0

    def test_concurrent_access_serves_correct_values(self):
        """Not just "nothing raised": check what the cache hands back.

        Small grids and a 4-entry cache for 16 grids, as in
        test_concurrent_access_does_not_race: the race is in the dict
        operations, and with every grid cheap, every value can be checked."""
        import sys
        import threading

        integrator = ScatteringFactorProjectionIntegrals()
        integrator._scattering_factors._maxsize = 4
        combinations = [("Ga", (16 + n,) * 2, (0.1, 0.1)) for n in range(16)]
        truth = {
            c: ScatteringFactorProjectionIntegrals().get_scattering_factor(*c, "cpu")
            for c in combinations
        }
        errors = []

        def hammer(seed):
            try:
                for n in range(300):
                    combination = combinations[(seed * 7919 + n * 13) % len(combinations)]
                    got = integrator.get_scattering_factor(*combination, "cpu")
                    if not np.array_equal(got, truth[combination]):
                        errors.append(f"wrong value for {combination}")
            except Exception as exc:  # noqa: BLE001 -- report, don't mask
                errors.append(exc)

        previous = sys.getswitchinterval()
        sys.setswitchinterval(1e-9)
        try:
            threads = [threading.Thread(target=hammer, args=(i,)) for i in range(8)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
        finally:
            sys.setswitchinterval(previous)
        assert not errors, f"{len(errors)} failures, first: {errors[0]!r}"
        assert len(integrator._scattering_factors) <= 4


class TestGaussianProjectionIntegralsUsable:
    """The class was reachable but unfinished.

    It is the only integrator that is both finite (z-resolved within a slice)
    and periodic -- ``ScatteringFactorProjectionIntegrals`` is periodic but
    z-unresolved, ``QuadratureProjectionIntegrals`` is z-resolved but needs
    padding. Two of its constructor parameters -- `parametrization` and
    `gaussian_parametrization` -- were validated, stored and never used
    (`cutoff_tolerance` was live), `integrate_on_grid` accepted a
    `fourier_space` flag it never read, and it could not run on GPU at all.
    """

    def _build(self, integrator, device="cpu", gpts=(128, 128)):
        return np.asarray(
            abtem.core.backend.asnumpy(
                abtem.Potential(
                    si_cubic_atoms(), gpts=gpts, slice_thickness=1.0,
                    integrator=integrator, device=device,
                ).build(lazy=False).array
            )
        )

    # GPU only: the CPU build is the reference. Its own correctness is checked
    # against Lobato's closed form in test_potential_physics.py
    # (test_gaussian_projection_single_slice_matches_analytic).
    @pytest.mark.parametrize("device", [gpu])
    def test_builds_on_both_devices_and_they_agree(self, device):
        """It failed on GPU with TypeError: Unsupported type numpy.ndarray."""
        got = self._build(GaussianProjectionIntegrals(), device=device)
        reference = self._build(GaussianProjectionIntegrals(), device="cpu")
        assert got.shape == reference.shape
        assert got.dtype == reference.dtype
        # 1.1e-07 on this cell and grid. The bound is 2e-6 rather than
        # something tighter because the deviation is a property of the cell,
        # not of the code: across 100 combinations of element, grid and slice
        # thickness the worst float32 case reached 5.7e-07, every one of them
        # on a non-power-of-two grid, so 5e-7 sat 14 % from failing.
        #
        # No tolerance here can guard the device transfer cast, contrary to
        # what an earlier version of this comment claimed: dropping the cast
        # changes GPU bytes but leaves this difference identical to seven
        # significant figures, because it moves CPU and GPU apart in the same
        # direction. The cast's effect is bytes moved -- see the commit message.
        scale = np.abs(reference).max()
        assert np.abs(got - reference).max() < 2e-6 * scale

    @pytest.mark.parametrize("z", [0.0, 10.0, -1e-12, 7.0, 7.0 - 1e-12])
    @devices
    def test_an_atom_on_a_slice_boundary_is_corrected_once(self, device, z):
        """The last limit of these slices is 4e-12 Å above the cell, so the image of an
        atom at z = 0 fell in the last slice, and the core of the atom counted twice.
        """
        if device == "mps":
            pytest.skip("no double precision on Metal")

        with abtem.config.set({"precision": "float64"}):
            potential = abtem.Potential(
                ase.Atoms("C", [(3.0, 3.0, z)], cell=(6.0, 6.0, 10.0), pbc=True),
                gpts=120,
                slice_thickness=0.7,
                integrator=GaussianProjectionIntegrals(),
                device=device,
            )
            assert potential.slice_limits[-1][1] > 10.0
            array = asnumpy(potential.build(lazy=False).array).sum(0)
            expected = LobatoParametrization().projected_scattering_factor("C")

        got, k = _aperture_coefficients(array, 0.05)
        # the Gaussians are cut off along z at `cutoff_tolerance`
        np.testing.assert_allclose(np.abs(got) / expected(k**2), 1, atol=1e-3)

    def test_the_correction_parametrization_is_used(self):
        """It was stored and ignored; the module default was used instead."""
        lobato = self._build(GaussianProjectionIntegrals(parametrization="lobato"))
        kirkland = self._build(GaussianProjectionIntegrals(parametrization="kirkland"))
        assert not np.array_equal(lobato, kirkland)

    def test_the_gaussian_parametrization_is_used(self):
        """Two Gaussian-form parametrizations must give different potentials.

        The first version of this test fell back to varying the *correction*
        parametrization, making it a duplicate of the test above and leaving
        half the wiring untested. peng_low/peng_high are real alternatives,
        13.8 % apart.
        """
        low = self._build(
            GaussianProjectionIntegrals(gaussian_parametrization=self._peng("low"))
        )
        high = self._build(
            GaussianProjectionIntegrals(gaussian_parametrization=self._peng("high"))
        )
        assert not np.array_equal(low, high)

    @staticmethod
    def _peng(variant):
        from abtem.parametrizations import PengParametrization

        return PengParametrization(parameters=f"peng_{variant}.json")

    def test_get_gaussians_uses_the_configured_parametrization(self):
        """Isolates one of the two wirings.

        The end-to-end test above cannot: gaussian_projection_weights is also
        wired, so its difference alone makes the potentials differ even when
        get_gaussians still ignores self's parametrization.
        """
        low = GaussianProjectionIntegrals(gaussian_parametrization=self._peng("low"))
        high = GaussianProjectionIntegrals(gaussian_parametrization=self._peng("high"))
        assert not np.array_equal(
            low.get_gaussians("Si", (64, 64), (0.1, 0.1)),
            high.get_gaussians("Si", (64, 64), (0.1, 0.1)),
        )

    @pytest.mark.usefixtures("normal_transmission_grid")
    def test_projection_weights_use_the_configured_parametrization(self):
        """Isolates the _integrate_gaussians wiring.

        Calling the module-level gaussian_projection_weights with an explicit
        parametrization tests nothing -- that keyword already existed. Drive it
        through the integrator with get_gaussians pinned, so only the weights
        wiring can produce a difference.
        """
        from unittest.mock import patch

        low = GaussianProjectionIntegrals(gaussian_parametrization=self._peng("low"))
        high = GaussianProjectionIntegrals(gaussian_parametrization=self._peng("high"))
        # Three things vary with gaussian_parametrization: the gaussians, the
        # weights, and get_corrections' long_range. Pin the other two, or this
        # passes for the wrong reason.
        pinned_g = low.get_gaussians("Si", (64, 64), (0.1, 0.1))
        pinned_c = low.get_corrections("Si", (64, 64), (0.1, 0.1))

        def build(integrator):
            with patch.object(
                type(integrator), "get_gaussians", lambda *a, **k: pinned_g
            ), patch.object(
                type(integrator), "get_corrections", lambda *a, **k: pinned_c
            ):
                return self._build(integrator, gpts=(64, 64))

        assert not np.array_equal(build(low), build(high))

    def test_the_correction_long_range_follows_the_gaussian_parametrization(self):
        """The correction must subtract exactly the Gaussian field that was
        added, so get_corrections' long_range has to be the *gaussian*
        parametrization. Reverting that alone changes the potential by 27.6 %
        and nothing else in this class detects it."""
        from abtem.integrals import correction_projected_scattering_factors

        integrator = GaussianProjectionIntegrals(
            gaussian_parametrization=self._peng("low")
        )
        got = integrator.get_corrections("Si", (64, 64), (0.1, 0.1))
        wired = correction_projected_scattering_factors(
            "Si", (64, 64), (0.1, 0.1),
            short_range=integrator.correction_parametrization,
            long_range=integrator.gaussian_parametrization,
        )
        default_long_range = correction_projected_scattering_factors(
            "Si", (64, 64), (0.1, 0.1),
            short_range=integrator.correction_parametrization,
        )
        assert np.array_equal(got, wired)
        assert not np.array_equal(got, default_long_range)

    @pytest.mark.parametrize("name", ["lobato", "kirkland"])
    def test_a_non_gaussian_parametrization_is_refused(self, name):
        """It was accepted and gave a potential 4.8x too large, finite
        everywhere -- a dead parameter turned into a silent physics error."""
        with pytest.raises(ValueError, match="superposition of Gaussians"):
            GaussianProjectionIntegrals(gaussian_parametrization=name)

    @pytest.mark.parametrize("method", ["get_gaussians", "get_corrections"])
    @pytest.mark.parametrize(
        "centre, width",
        [(20.0, 0.5), (0.0744, 1e-4)],
        ids=["far_bump", "narrow_bump"],
    )
    def test_a_peng_subclass_that_is_not_gaussian_form_is_refused(
        self, method, centre, width
    ):
        """The class check admits any Peng subclass, so one whose projected
        scattering factor carries a bump is not a Gaussian sum and must be
        refused where it is used, on the grid the build uses."""
        from abtem.parametrizations import PengParametrization

        class Bumped(PengParametrization):
            def projected_scattering_factor(self, symbol, *args, **kwargs):
                base = super().projected_scattering_factor(symbol, *args, **kwargs)

                def factor(k2):
                    k2 = np.asarray(k2)
                    return base(k2) * (
                        1.0 + 3.0 * np.exp(-((k2 - centre) ** 2) / width)
                    )

                return factor

        integrator = GaussianProjectionIntegrals(gaussian_parametrization=Bumped())
        with pytest.raises(ValueError, match="not a superposition of Gaussians"):
            getattr(integrator, method)("Si", (128, 128), (0.1, 0.1))

    def test_a_bad_table_entry_is_caught_at_the_element_that_uses_it(self):
        """A table with a sixth term, which Peng's own five-term function
        ignores, was added to the field while get_corrections and cutoff still
        saw five: refused at the element that has it, the others unaffected."""
        import copy

        from abtem.parametrizations import PengParametrization

        parameters = copy.deepcopy(PengParametrization().parameters)
        parameters["Si"] = [list(row) + [1.0] for row in parameters["Si"]]
        integrator = GaussianProjectionIntegrals(
            gaussian_parametrization=PengParametrization(parameters=parameters)
        )
        assert integrator.get_gaussians("Ga", (32, 32), (0.1, 0.1)).shape[0] == 5
        with pytest.raises(ValueError, match="superposition of Gaussians for 'Si'"):
            integrator.get_gaussians("Si", (32, 32), (0.1, 0.1))

    def test_the_gaussian_count_follows_the_parametrization(self):
        """The loop bound was hardcoded to 5 while the source became
        configurable, so a sixth Gaussian was silently dropped.

        Behavioural rather than an `inspect.getsource` check, which would fail
        a correct `zip(gaussians, weights)` refactor and pass a broken loop
        body. The fixture is Peng's silicon entry with its last Gaussian split
        into three identical thirds: the same function, seven terms. With the
        bound following the parametrization the split is invisible; hardcoded
        to five it drops two thirds of the last Gaussian.
        """
        import copy

        from abtem.parametrizations import PengParametrization

        class NTermPeng(PengParametrization):
            """Peng, but its own scattering factor honours every term.

            Needed because the shipped PengParametrization hardcodes five in
            `scattering_factor_k2`, so a seven-term table would be
            self-inconsistent. That is exactly
            why the loop bound cannot be reached with any shipped
            parametrization: real n-term support has to fix Peng first.
            """

            def projected_scattering_factor(self, symbol, *args, **kwargs):
                parameters = np.asarray(
                    self.scaled_parameters(symbol, "projected_scattering_factor")
                )

                def factor(k2):
                    k2 = np.asarray(k2)
                    return (
                        parameters[0][:, None]
                        * np.exp(-parameters[1][:, None] * k2.ravel()[None])
                    ).sum(0).reshape(k2.shape)

                return factor

        parameters = copy.deepcopy(PengParametrization().parameters)
        a, b = parameters["Si"][0], parameters["Si"][1]
        parameters["Si"] = [
            list(a[:-1]) + [a[-1] / 3.0] * 3,
            list(b[:-1]) + [b[-1]] * 3,
        ]
        split = GaussianProjectionIntegrals(
            gaussian_parametrization=NTermPeng(parameters=parameters)
        )
        assert split.get_gaussians("Si", (64, 64), (0.1, 0.1)).shape[0] == 7

        # The five-term reference goes through the same class, so the only
        # difference between the two builds is the term count.
        reference_integrator = GaussianProjectionIntegrals(
            gaussian_parametrization=NTermPeng()
        )
        with abtem.config.set({"fft": "numpy"}):
            got = self._build(split)
            reference = self._build(reference_integrator)
        assert np.abs(got - reference).max() < 1e-5 * np.abs(reference).max()

    def test_the_defaults_are_unchanged_by_the_wiring(self):
        """The defaults equal the module defaults the code used before.

        Pinned to the numpy FFT: fftw's FFTW_MEASURE picks plans by wall-clock
        benchmark, so abTEM is run-to-run nondeterministic on some grids and a
        bit-identity assertion would flake.
        """
        with abtem.config.set({"fft": "numpy"}):
            default = self._build(GaussianProjectionIntegrals())
            explicit = self._build(
                GaussianProjectionIntegrals(
                    parametrization="lobato", gaussian_parametrization="peng"
                )
            )
        assert np.array_equal(default, explicit)

    def test_integrate_on_grid_accepts_no_parameter_it_ignores(self):
        """`fourier_space` was accepted and never read.

        It is a leftover of the commented-out test_finite_gaussian_projection_
        integrals in this file. No caller passes it -- iam.py:968 is the only
        one, and the abstract FieldIntegrator.integrate_on_grid does not
        declare it -- so asking for a reciprocal-space result silently returned
        a real-space one. Removed; the request is now a loud TypeError.

        The oracle is the two sibling integrators, not the abstract base: all
        three concrete ones renamed the first argument to `atoms` and the base
        still calls it `positions`.
        """
        import inspect

        def params(cls):
            return list(inspect.signature(cls.integrate_on_grid).parameters)

        assert params(GaussianProjectionIntegrals) == params(
            ScatteringFactorProjectionIntegrals
        ) == params(QuadratureProjectionIntegrals)

        integrator = GaussianProjectionIntegrals()

        with pytest.raises(TypeError):
            integrator.integrate_on_grid(
                si_cubic_atoms(),
                a=0.0,
                b=1.0,
                gpts=(32, 32),
                sampling=(0.1, 0.1),
                fourier_space=True,
            )

    def test_the_host_path_does_not_cast_the_parametrization_arrays(
        self, monkeypatch
    ):
        """`if xp is not np` around the device cast is load-bearing.

        The parametrization arrays are float64 whatever the run's precision.
        Casting them to float32 is right on the way to a device -- it halves
        the transfer -- and wrong on the host, where it changes the CPU result
        and so breaks the bit-identity with dev that this commit rests on.

        Both arrays have to be cast to see it, and the cell matters: casting
        the gaussians alone is invisible on every cell tried, and casting both
        is invisible on GaAs at any grid and on Si and Au except at 97x131.
        Diamond shows it at every grid tried, which is why it is the fixture --
        picked by searching for a cell that discriminates rather than by
        assuming one does.
        """
        import ase.build

        import abtem.integrals

        atoms = ase.build.bulk("C", cubic=True)

        def build(cast):
            integrator = GaussianProjectionIntegrals()
            if cast:
                original_gaussians = integrator.get_gaussians
                original_weights = abtem.integrals.gaussian_projection_weights
                integrator.get_gaussians = lambda *a, **k: np.asarray(
                    original_gaussians(*a, **k), dtype=np.float32
                )
                monkeypatch.setattr(
                    abtem.integrals,
                    "gaussian_projection_weights",
                    lambda *a, **k: np.asarray(
                        original_weights(*a, **k), dtype=np.float32
                    ),
                )
            with abtem.config.set({"precision": "float32", "fft": "numpy"}):
                return np.asarray(
                    abtem.Potential(
                        atoms, gpts=(64, 64), num_slices=4,
                        integrator=integrator,
                    ).build(lazy=False).array
                )

        plain = build(cast=False)
        cast = build(cast=True)
        assert not np.array_equal(plain, cast), (
            "casting the parametrization arrays to float32 changed nothing on "
            "this cell, so this test cannot tell whether the host path casts"
        )

    @pytest.mark.parametrize("method", ["get_gaussians", "get_corrections"])
    def test_no_parametrization_cache_key_component_may_be_dropped(self, method):
        """Both caches, every component including precision.

        The corrections cache had no key coverage at all, and neither cache's
        sampling component was exercised by any test. For precision the values
        differ, not the dtype: both are float64 at either precision.
        """

        def call(
            integrator, symbol="Ga", gpts=(64, 64), sampling=(0.10, 0.10),
            precision="float32",
        ):
            with abtem.config.set({"precision": precision}):
                value = getattr(integrator, method)(symbol, gpts, sampling)
            return (np.asarray(value),)

        _assert_no_key_component_may_be_dropped(
            GaussianProjectionIntegrals,
            call,
            [
                ("symbol", "As"),
                ("gpts", (96, 96)),
                ("sampling", (0.13, 0.13)),
                ("precision", "float64"),
            ],
        )

    @pytest.mark.usefixtures("normal_transmission_grid")
    def test_the_parametrization_arrays_are_cached(self):
        """integrate_on_grid runs once per slice per species and recomputed
        both arrays each time -- 46x redundant on a 46-slice cell, and most of
        the build time."""
        import ase.build

        atoms = ase.build.bulk(
            "GaAs", crystalstructure="zincblende", a=5.65, cubic=True
        ) * (1, 1, 4)
        integrator = GaussianProjectionIntegrals()
        abtem.Potential(
            atoms, gpts=(64, 64), slice_thickness=1.0, integrator=integrator
        ).build(lazy=False)
        # One entry per (element, grid, sampling, precision) -- two elements.
        assert len(integrator._gaussians) == 2
        assert len(integrator._corrections) == 2

    def test_caches_are_not_shipped_into_the_task_graph(self):
        """abTEM pickles integrators into every task, so a populated cache
        would ride along to every worker -- 12.6x graph inflation when these
        caches were first made to store."""
        import pickle

        used = GaussianProjectionIntegrals()
        self._build(used)
        assert len(used._gaussians) > 0

        payload = pickle.dumps(used)
        assert len(payload) == len(pickle.dumps(GaussianProjectionIntegrals()))

        restored = pickle.loads(payload)
        assert len(restored._gaussians) == 0
        # and it must still work after the round trip
        self._build(restored)


def test_an_attribute_error_inside_the_scatter_add_reaches_the_caller():
    """``superpose_deltas`` passes on an error from its scatter-add unchanged. The
    stand-in is a NumPy subclass whose ufuncs raise, so the device does not
    matter."""
    from abtem.integrals import superpose_deltas

    class FailingScatterAdd(np.ndarray):
        def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
            raise AttributeError(f"{ufunc.__name__}.{method} failed in the stand-in")

    array = np.zeros((6, 5), dtype=np.float32).view(FailingScatterAdd)

    with pytest.raises(AttributeError, match="add.at failed in the stand-in"):
        superpose_deltas(np.array([[1.2, 2.7], [3.5, 0.4]]), array)


@pytest.mark.parametrize("projection", ["infinite", "finite"])
@pytest.mark.parametrize("value", [np.nan, np.inf])
@pytest.mark.parametrize("axis", [0, 1, 2])
def test_an_atom_without_a_finite_position_is_refused(axis, value, projection):
    """The kernel of the infinite projection put such an atom on an arbitrary pixel,
    and the finite projection left it out."""
    atoms = ase.Atoms("SiC", positions=[(1, 1, 1), (2, 2, 2)], cell=[5, 5, 5], pbc=True)
    atoms.positions[1, axis] = value

    with pytest.raises(ValueError, match=r"atom 1 \(C\) is not finite"):
        abtem.Potential(
            atoms, gpts=50, slice_thickness=(2.5, 2.5), projection=projection
        )


def test_a_configuration_without_a_finite_position_is_refused():
    atoms = ase.Atoms("Si", positions=[(1, 1, 1)], cell=[5, 5, 5], pbc=True)
    broken = atoms.copy()
    broken.positions[0, 0] = np.nan

    with pytest.raises(ValueError, match=r"atom 0 \(Si\) is not finite"):
        abtem.Potential(abtem.AtomsEnsemble([atoms, broken]), gpts=50)
