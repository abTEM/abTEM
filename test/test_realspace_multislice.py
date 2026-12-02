import os
from pathlib import Path

import ase
import numpy as np
import pytest
from utils import gpu

import abtem
from abtem.core.backend import get_array_module
from abtem.core.energy import energy2wavelength
from abtem.finite_difference import (
    _series_prefactor,
    full_series,
    propagator_taylor_series,
)
from abtem.multislice import FourierMultislice, RealSpaceMultislice

# Suppress Numba performance warnings during tests
pytestmark = pytest.mark.filterwarnings(
    "ignore::numba.core.errors.NumbaPerformanceWarning"
)


def to_numpy(array):
    """Convert array to numpy, handling both CPU and GPU arrays."""
    if hasattr(array, "get"):  # CuPy array
        return np.asarray(array.get())
    return np.asarray(array)


def create_sto_atoms():
    """Create a SrTiO3 unit cell and supercell."""
    unit_cell = ase.Atoms(
        symbols="SrTiO3",
        scaled_positions=[
            [0.0, 0.0, 0.0],
            [0.5, 0.5, 0.5],
            [0.5, 0.0, 0.5],
            [0.5, 0.5, 0.0],
            [0.0, 0.5, 0.5],
        ],
        cell=[3.9127, 3.9127, 3.9127],
        pbc=True,
    )
    atoms = unit_cell * (2, 2, 4)
    return atoms, unit_cell


@pytest.fixture
def test_system(request):
    """Create complete test system with atoms, potential, probe, and scans."""
    # Get device from parametrization if available, otherwise default to "cpu"
    device = getattr(request, "param", "cpu")

    atoms, unit_cell = create_sto_atoms()

    # Standard potential
    potential = abtem.Potential(
        atoms,
        gpts=(80, 80),
        slice_thickness=0.75,
        projection="finite",
        device=device,
    )

    # Potential with exit planes
    potential_exit_planes = abtem.Potential(
        atoms,
        gpts=(80, 80),
        slice_thickness=0.75,
        exit_planes=1,
        projection="finite",
        device=device,
    )

    # Probe
    probe = abtem.Probe(
        semiangle_cutoff=20,
        energy=30e3,
        device=device,
    ).match_grid(potential)

    # Scans
    single_point_scan = [[0, 0]]
    grid_scan = abtem.GridScan(
        start=(0, 0),
        end=(unit_cell.cell[0, 0], unit_cell.cell[1, 1]),
        gpts=2,
    )

    return {
        "atoms": atoms,
        "unit_cell": unit_cell,
        "potential": potential,
        "potential_exit_planes": potential_exit_planes,
        "probe": probe,
        "single_point_scan": single_point_scan,
        "grid_scan": grid_scan,
        "device": device,
    }


class TestLazyVsEager:
    """Test that lazy and eager computations produce similar results."""

    @pytest.mark.parametrize("test_system", ["cpu", gpu], indirect=True)
    @pytest.mark.parametrize(
        "algorithm",
        [
            FourierMultislice(),
            FourierMultislice(order=2),
            RealSpaceMultislice(),
            RealSpaceMultislice(order=3),
        ],
    )
    def test_lazy_vs_eager_single_point(self, test_system, algorithm):
        """Test that lazy and eager give similar results for single point."""
        probe = test_system["probe"]
        potential = test_system["potential"]
        scan = test_system["single_point_scan"]

        # Lazy computation
        lazy_result = probe.multislice(
            potential=potential,
            scan=scan,
            algorithm=algorithm,
        ).compute()

        # Eager computation
        eager_result = probe.multislice(
            potential=potential,
            scan=scan,
            lazy=False,
            algorithm=algorithm,
        )

        # Check shapes match
        assert lazy_result.array.shape == eager_result.array.shape

        # Check values are close (allowing for numerical differences)
        np.testing.assert_allclose(
            to_numpy(lazy_result.array),
            to_numpy(eager_result.array),
            rtol=1e-5,
            atol=1e-8,
        )


class TestFourierMultislice:
    """Test FourierMultislice algorithm with various configurations."""

    @pytest.mark.parametrize("order", [1, 2])
    def test_fourier_orders(self, test_system, order):
        """Test that FourierMultislice accepts valid orders."""
        probe = test_system["probe"]
        potential = test_system["potential"]
        scan = test_system["single_point_scan"]

        result = probe.multislice(
            potential=potential,
            scan=scan,
            lazy=False,
            algorithm=FourierMultislice(order=order),
        )
        assert result is not None
        assert hasattr(result, "array")

    def test_fourier_invalid_order(self, test_system):
        """Test that FourierMultislice rejects invalid orders."""
        probe = test_system["probe"]
        potential = test_system["potential"]
        scan = test_system["single_point_scan"]

        with pytest.raises(ValueError, match="Only orders 1 and 2 are supported"):
            probe.multislice(
                potential=potential,
                scan=scan,
                lazy=False,
                algorithm=FourierMultislice(order=3),  # type: ignore
            )

    @pytest.mark.parametrize("conjugate", [True, False])
    @pytest.mark.parametrize("transpose", [True, False])
    def test_fourier_conjugate_transpose(self, test_system, conjugate, transpose):
        """Test conjugate and transpose parameters."""
        probe = test_system["probe"]
        potential = test_system["potential"]
        scan = test_system["single_point_scan"]

        result = probe.multislice(
            potential=potential,
            scan=scan,
            lazy=False,
            algorithm=FourierMultislice(conjugate=conjugate, transpose=transpose),
        )
        assert result is not None


class TestRealSpaceMultislice:
    """Test RealSpaceMultislice algorithm with various configurations."""

    @pytest.mark.parametrize("test_system", ["cpu", gpu], indirect=True)
    @pytest.mark.parametrize("expansion_scope", ["propagator", "full"])
    def test_realspace_expansion_scope(self, test_system, expansion_scope):
        """Test different expansion scopes."""
        probe = test_system["probe"]
        potential = test_system["potential"]
        scan = test_system["single_point_scan"]

        result = probe.multislice(
            potential=potential,
            scan=scan,
            lazy=False,
            algorithm=RealSpaceMultislice(order=3, expansion_scope=expansion_scope),
        )
        assert result is not None

    @pytest.mark.parametrize("derivative_accuracy", [4, 6, 8])
    def test_realspace_derivative_accuracy(self, test_system, derivative_accuracy):
        """Test different derivative accuracies."""
        probe = test_system["probe"]
        potential = test_system["potential"]
        scan = test_system["single_point_scan"]

        result = probe.multislice(
            potential=potential,
            scan=scan,
            lazy=False,
            algorithm=RealSpaceMultislice(derivative_accuracy=derivative_accuracy),
        )
        assert result is not None

    def test_realspace_max_terms(self, test_system):
        """Test max_terms parameter."""
        probe = test_system["probe"]
        potential = test_system["potential"]
        scan = test_system["single_point_scan"]

        result = probe.multislice(
            potential=potential,
            scan=scan,
            lazy=False,
            algorithm=RealSpaceMultislice(max_terms=100),
        )
        assert result is not None


class TestOperatorSeries:
    """The per-slice operator series on a plane-wave eigenstate.

    The Laplacian of a plane wave is a number, so the series can be compared with
    the exact forward wavenumber offset without a finite-difference stencil. The
    functions are plain arithmetic on the arrays they are given, so the tests are
    not parametrised over devices.
    """

    wavelength = energy2wavelength(30e3)
    K = 2 * np.pi / wavelength
    thickness = 0.2

    def series_offset(self, function, order, laplacian, potential):
        # per-slice phase rate (rad / Angstrom), the series divided by i * thickness
        wave = np.ones(1, dtype=complex)
        args = (wave, lambda w: laplacian * w, np.full(1, potential))
        if function is full_series:
            result = function(*args, order, self.wavelength, self.thickness)
        else:
            result = function(wave, order, *args[1:], self.wavelength, self.thickness)
        return (result / (1j * self.thickness))[0].real

    @pytest.mark.parametrize(
        "function, sine_angle, potential",
        [
            (full_series, 0.3, 0.0),
            (full_series, 0.3, 1.5),
            (full_series, 0.0, 1.5),
            (propagator_taylor_series, 0.3, 0.0),
        ],
    )
    def test_error_falls_with_every_order_up_to_six(
        self, function, sine_angle, potential
    ):
        # K (sqrt(1 + 2C / K) - 1) with C = Laplacian / (2K) + potential. The
        # propagator scope expands only the Laplacian part. Measured relative
        # errors for the 300 mrad vacuum case, orders 1 to 6: 2.2e-2, 9.9e-4,
        # 5.4e-5, 3.3e-6, 2.2e-7, 1.5e-8; each order gains at least 14x, against
        # the asserted 5x. Coefficients that are not the binomial ones stall the
        # error, for example a geometric series at 1.2e-5 from order 4 on.
        laplacian = -((self.K * np.sin(sine_angle)) ** 2)
        c_laplacian = laplacian / (2 * self.K)
        c_total = c_laplacian + potential
        if function is full_series:
            exact = self.K * (np.sqrt(1 + 2 * c_total / self.K) - 1)
        else:
            exact = self.K * (np.sqrt(1 + 2 * c_laplacian / self.K) - 1) + potential
        errors = [
            abs(self.series_offset(function, n, laplacian, potential) - exact)
            for n in range(1, 7)
        ]
        for lower, higher in zip(errors[:-1], errors[1:]):
            assert higher < lower / 5, errors
        assert errors[-1] < 1e-7 * abs(exact), errors

    @pytest.mark.parametrize("energy", [30e3, 200e3])
    def test_coefficients_are_the_binomial_ones(self, energy):
        # coefficient of C^i in K (sqrt(1 + 2C / K) - 1), times K^(i - 1)
        wavelength = energy2wavelength(energy)
        k = 2 * np.pi / wavelength
        binomial = {2: -1 / 2, 3: 1 / 2, 4: -5 / 8, 5: 7 / 8, 6: -21 / 16}
        for i, coefficient in binomial.items():
            np.testing.assert_allclose(
                _series_prefactor(i, wavelength) * k ** (i - 1),
                coefficient,
                rtol=1e-12,
            )

    @pytest.mark.parametrize(
        "potential, offsets",
        [
            (0.0, (-3.931207462702469, -4.017037704469395, -4.020785576069488)),
            (1.5, (-2.431207462702469, -2.464034557479313, -2.4649210455047244)),
        ],
    )
    def test_orders_one_to_three_of_full_series_are_unchanged(self, potential, offsets):
        # 300 mrad plane wave at 30 keV. The coefficients of orders 1 to 3 are
        # 1, -1/(2K), 1/(2K^2), so these hard-coded values do not depend on the
        # coefficients of the higher orders.
        laplacian = -((self.K * np.sin(0.3)) ** 2)
        for order, offset in enumerate(offsets, start=1):
            result = self.series_offset(full_series, order, laplacian, potential)
            np.testing.assert_allclose(result, offset, rtol=1e-13)

    def test_orders_one_to_three_of_propagator_series_are_unchanged(self):
        laplacian = -((self.K * np.sin(0.3)) ** 2)
        offsets = (-2.431207462702469, -2.5170377044693955, -2.520785576069488)
        for order, offset in enumerate(offsets, start=1):
            result = self.series_offset(propagator_taylor_series, order, laplacian, 1.5)
            np.testing.assert_allclose(result, offset, rtol=1e-13)


class TestOutputShapes:
    """Test that output shapes match expected dimensions."""

    def test_single_point_shape(self, test_system):
        """Test that single point scan returns array with potential.gpts shape."""
        probe = test_system["probe"]
        potential = test_system["potential"]
        scan = test_system["single_point_scan"]

        result = probe.multislice(
            potential=potential,
            scan=scan,
            lazy=False,
        )

        # Shape should be potential.gpts for single scan point
        expected_shape = potential.gpts
        assert result.array.shape == expected_shape

    def test_grid_scan_shape(self, test_system):
        """Test that grid scan returns array with grid_scan.shape + potential.gpts."""
        probe = test_system["probe"]
        potential = test_system["potential"]
        grid_scan = test_system["grid_scan"]

        result = probe.multislice(
            potential=potential,
            scan=grid_scan,
            lazy=False,
        )

        # Shape should be grid_scan.shape + potential.gpts
        expected_shape = grid_scan.shape + potential.gpts
        assert result.array.shape == expected_shape

    def test_exit_planes_single_point_shape(self, test_system):
        """Test that exit planes potential returns correct shape."""
        probe = test_system["probe"]
        potential_exit_planes = test_system["potential_exit_planes"]
        scan = test_system["single_point_scan"]

        result = probe.multislice(
            potential=potential_exit_planes,
            scan=scan,
            lazy=False,
        )

        # Shape should be (num_exit_planes,) + potential.gpts
        expected_shape = (
            potential_exit_planes.num_exit_planes,
        ) + potential_exit_planes.gpts
        assert result.array.shape == expected_shape

    def test_exit_planes_grid_scan_shape(self, test_system):
        """Test exit planes with grid scan."""
        probe = test_system["probe"]
        potential_exit_planes = test_system["potential_exit_planes"]
        grid_scan = test_system["grid_scan"]

        result = probe.multislice(
            potential=potential_exit_planes,
            scan=grid_scan,
            lazy=False,
        )

        # Shape should be grid_scan.shape + (num_exit_planes,) + potential.gpts
        expected_shape = (
            (potential_exit_planes.num_exit_planes,)
            + grid_scan.shape
            + potential_exit_planes.gpts
        )
        assert result.array.shape == expected_shape


class TestDetectors:
    """Test multislice with various detector configurations."""

    def test_single_detector(self, test_system):
        """Test with a single detector."""
        probe = test_system["probe"]
        potential = test_system["potential"]
        scan = test_system["single_point_scan"]

        detector = abtem.PixelatedDetector()
        result = probe.multislice(
            potential=potential,
            scan=scan,
            detectors=detector,
            lazy=False,
        )
        assert result is not None

    def test_multiple_detectors(self, test_system):
        """Test with multiple detectors."""
        probe = test_system["probe"]
        potential = test_system["potential"]
        scan = test_system["single_point_scan"]

        detectors = [
            abtem.PixelatedDetector(),
            abtem.AnnularDetector(inner=30, outer=100),
        ]
        results = probe.multislice(
            potential=potential,
            scan=scan,
            detectors=detectors,
            lazy=False,
        )

        # Should return a list of measurements
        assert isinstance(results, list)
        assert len(results) == 2

    def test_no_detector_returns_waves(self, test_system):
        """Test that no detector returns Waves object."""
        probe = test_system["probe"]
        potential = test_system["potential"]
        scan = test_system["single_point_scan"]

        result = probe.multislice(
            potential=potential,
            scan=scan,
            lazy=False,
        )

        # Should return Waves object
        assert hasattr(result, "array")


class TestBackscattering:
    """Test backscattering calculations."""

    def test_backscattering_requires_full_expansion(self, test_system):
        """Test that backscattering requires expansion_scope='full'."""
        probe = test_system["probe"]
        potential_exit_planes = test_system["potential_exit_planes"]
        scan = test_system["single_point_scan"]

        with pytest.raises(
            ValueError,
            match="Backscattering contributions require expansion_scope='full'",
        ):
            probe.multislice(
                potential=potential_exit_planes,
                scan=scan,
                lazy=False,
                algorithm=RealSpaceMultislice(order=3, expansion_scope="propagator"),
                return_backscattered=True,
            )

    def test_backscattering_requires_exit_planes(self, test_system):
        """Test that backscattering requires exit_planes."""
        probe = test_system["probe"]
        potential = test_system["potential"]
        scan = test_system["single_point_scan"]

        with pytest.raises(
            ValueError,
            match="Backscattering contributions require potential.exit_planes",
        ):
            probe.multislice(
                potential=potential,
                scan=scan,
                lazy=False,
                algorithm=RealSpaceMultislice(order=3, expansion_scope="full"),
                return_backscattered=True,
            )

    @pytest.mark.parametrize("lazy", [False, True])
    @pytest.mark.parametrize("exit_planes", [(2, 5), (0, 2, 5)])
    def test_backscattering_requires_the_entrance_plane(self, exit_planes, lazy):
        # the back-propagation sums the backscattered waves into the entrance plane
        atoms = ase.build.bulk("Si", cubic=True) * (1, 1, 2)
        potential = abtem.Potential(
            atoms,
            gpts=(24, 20),
            slice_thickness=atoms.cell[2, 2] / 6,
            exit_planes=exit_planes,
        )
        with pytest.raises(ValueError, match="starting with the entrance plane -1"):
            _multislice_arrays(potential, lazy)

    @pytest.mark.parametrize("lazy", [False, True])
    @pytest.mark.parametrize(
        "exit_planes",
        [
            2,
            3,
            (-1, 1, 3, 5),
            (-1, 0, 1, 2, 3, 4),
            [-1, 1, 3, 5],
            np.array([-1, 1, 3, 5]),
        ],
    )
    def test_backscattering_requires_an_exit_plane_after_every_slice(
        self, exit_planes, lazy
    ):
        atoms = ase.build.bulk("Si", cubic=True) * (1, 1, 2)
        potential = abtem.Potential(
            atoms,
            gpts=(24, 20),
            slice_thickness=atoms.cell[2, 2] / 6,
            exit_planes=exit_planes,
        )
        with pytest.raises(ValueError, match="after every slice"):
            _multislice_arrays(potential, lazy)

    @pytest.mark.parametrize("lazy", [False, True])
    @pytest.mark.parametrize(
        "exit_planes",
        [tuple(range(-1, 6)), list(range(-1, 6)), np.arange(-1, 6)],
        ids=["tuple", "list", "array"],
    )
    def test_backscattering_accepts_every_exit_plane_as_a_sequence(
        self, exit_planes, lazy
    ):
        atoms = ase.build.bulk("Si", cubic=True) * (1, 1, 2)

        def backscattered(exit_planes):
            potential = abtem.Potential(
                atoms,
                gpts=(24, 20),
                slice_thickness=atoms.cell[2, 2] / 6,
                exit_planes=exit_planes,
            )
            return _multislice_arrays(potential, lazy)[1]

        reference = backscattered(1)
        np.testing.assert_array_equal(backscattered(exit_planes), reference)

    @pytest.mark.parametrize("device", ["cpu", gpu])
    @pytest.mark.parametrize("lazy", [False, True])
    def test_backscattered_wave_crosses_vacuum_unchanged(self, lazy, device):
        # Vacuum over a laterally uniform slab: the only source is the interface
        # at plane 4 (after slice 3). A laterally uniform backward wave crosses
        # vacuum unchanged, so it reaches every plane above the interface as the
        # source itself; crossing a slab slice would rotate its phase.
        array = np.zeros((7, 24, 20), dtype=np.float32)
        array[4:] = 1.0
        with abtem.config.set({"device": device}):
            potential = abtem.PotentialArray(
                array, slice_thickness=1.0, extent=(6.0, 5.0), exit_planes=1
            )
            _, backscattered = _multislice_arrays(potential, lazy)

        source = to_numpy(backscattered[4])
        assert np.abs(source).min() > 0
        np.testing.assert_allclose(
            to_numpy(backscattered[:4]),
            np.broadcast_to(source, backscattered[:4].shape),
            rtol=0,
            atol=1e-5 * np.abs(source).max(),
        )
        assert not np.any(to_numpy(backscattered[5:]))

    @pytest.mark.parametrize("device", ["cpu", gpu])
    @pytest.mark.parametrize("lazy", [False, True])
    def test_backscattered_wave_crosses_each_slab_slice_once(self, lazy, device):
        # Slab over vacuum: the only source is the slab/vacuum interface at plane 3
        # (after slice 2). A laterally uniform backward wave crossing a uniform
        # slice of projected potential V (in V Å) turns its phase by sigma * V and
        # keeps its modulus, so each plane above the interface differs from the one
        # below by exactly sigma, whichever sign the backward step is given.
        array = np.zeros((7, 24, 20), dtype=np.float32)
        array[:3] = 1.0
        with abtem.config.set({"device": device}):
            potential = abtem.PotentialArray(
                array, slice_thickness=1.0, extent=(6.0, 5.0), exit_planes=1
            )
            _, backscattered = _multislice_arrays(potential, lazy)

        backscattered = to_numpy(backscattered)
        source = backscattered[3]
        assert np.abs(source).min() > 0
        for plane in range(3):
            np.testing.assert_allclose(
                np.abs(backscattered[plane]), np.abs(source), rtol=1e-4
            )
            step = np.angle(backscattered[plane] * np.conj(backscattered[plane + 1]))
            np.testing.assert_allclose(
                np.abs(step), abtem.core.energy.energy2sigma(100e3), rtol=1e-2
            )
        assert not np.any(backscattered[4:])

    @pytest.mark.parametrize("test_system", ["cpu", gpu], indirect=True)
    def test_backscattering_returns_extra_waves(self, test_system):
        """Test that backscattering adds an extra detector (WavesDetector)."""
        probe = test_system["probe"]
        potential_exit_planes = test_system["potential_exit_planes"]
        scan = test_system["single_point_scan"]

        result = probe.multislice(
            potential=potential_exit_planes,
            scan=scan,
            lazy=False,
            algorithm=RealSpaceMultislice(order=3, expansion_scope="full"),
            return_backscattered=True,
        )

        # Should return a tuple: (forward_waves, backward_waves)
        assert isinstance(result, (list, tuple))
        assert len(result) == 2

    @pytest.mark.parametrize("test_system", ["cpu", gpu], indirect=True)
    def test_backscattering_with_detectors(self, test_system):
        """Test backscattering with additional detectors."""
        probe = test_system["probe"]
        potential_exit_planes = test_system["potential_exit_planes"]
        scan = test_system["single_point_scan"]

        detectors = [
            abtem.PixelatedDetector(),
            abtem.AnnularDetector(inner=30, outer=100),
        ]
        results = probe.multislice(
            potential=potential_exit_planes,
            scan=scan,
            detectors=detectors,
            lazy=False,
            algorithm=RealSpaceMultislice(order=3, expansion_scope="full"),
            return_backscattered=True,
        )

        # Should return N+1 results (N detectors + 1 backscattered waves)
        assert isinstance(results, (list, tuple))
        assert len(results) == len(detectors) + 1

    @pytest.mark.parametrize("test_system", ["cpu", gpu], indirect=True)
    def test_backscattering_shape_consistency(self, test_system):
        """Test that forward and backward waves have consistent shapes."""
        probe = test_system["probe"]
        potential_exit_planes = test_system["potential_exit_planes"]
        scan = test_system["single_point_scan"]

        forward, backward = probe.multislice(
            potential=potential_exit_planes,
            scan=scan,
            lazy=False,
            algorithm=RealSpaceMultislice(order=3, expansion_scope="full"),
            return_backscattered=True,
        )

        # Forward and backward should have same spatial dimensions
        assert forward.array.shape[-2:] == backward.array.shape[-2:]


def _multislice_arrays(potential, lazy, scan=None, backscattered=True):
    """The arrays of a full-expansion real-space multislice: the transmitted
    waves, and with `backscattered` also the backscattered waves."""
    algorithm = RealSpaceMultislice(expansion_scope="full")
    kwargs = dict(lazy=lazy, return_backscattered=backscattered, algorithm=algorithm)
    if scan is None:
        result = abtem.PlaneWave(energy=100e3).multislice(potential, **kwargs)
    else:
        result = abtem.Probe(energy=100e3, semiangle_cutoff=20).multislice(
            potential, scan=scan, **kwargs
        )
    result = result if backscattered else [result]
    if lazy:
        result = [
            r.compute(scheduler="synchronous", progress_bar=False) for r in result
        ]
    return [r.array for r in result]


class TestBackscatteringEnsemble:
    """The backscattered waves of an ensemble potential are those of each
    configuration run on its own."""

    @pytest.mark.parametrize(
        "num_configs, slices_per_cell, scan, lazy",
        [
            (*case, lazy)
            for case in [
                (2, 2, None),  # 3 exit planes
                (3, 2, None),  # as many configurations as exit planes
                (2, 3, None),  # 4 exit planes
                (3, 2, [(1.0, 1.0), (2.0, 3.0)]),  # two probe positions
            ]
            for lazy in (False, True)
        ],
    )
    def test_frozen_phonons(self, num_configs, slices_per_cell, scan, lazy):
        atoms = ase.build.bulk("Si", cubic=True)
        frozen_phonons = abtem.FrozenPhonons(atoms, num_configs, sigmas=0.1, seed=1)
        kwargs = dict(
            gpts=(24, 20),
            slice_thickness=atoms.cell[2, 2] / slices_per_cell,
            exit_planes=1,
        )

        members = [
            _multislice_arrays(abtem.Potential(config, **kwargs), False, scan)
            for config in frozen_phonons
        ]
        result = _multislice_arrays(
            abtem.Potential(frozen_phonons, **kwargs), lazy, scan
        )

        for i, output in enumerate(result):
            expected = np.stack([member[i] for member in members])
            assert output.shape == expected.shape
            np.testing.assert_allclose(
                output, expected, rtol=0, atol=1e-5 * np.abs(expected).max()
            )

    @pytest.mark.parametrize(
        "num_frozen_phonons, lazy",
        [
            (num_frozen_phonons, lazy)  # 5 exit planes for 5 frozen phonons
            for num_frozen_phonons in (2, 5)
            for lazy in (False, True)
        ],
    )
    def test_crystal_potential(self, num_frozen_phonons, lazy):
        atoms = ase.build.bulk("Si", cubic=True)

        def crystal():
            unit = abtem.Potential(
                abtem.FrozenPhonons(atoms, 4, sigmas=0.1, seed=1),
                gpts=(24, 20),
                slice_thickness=atoms.cell[2, 2] / 2,
            )
            return abtem.CrystalPotential(
                unit,
                (2, 1, 2),
                num_frozen_phonons=num_frozen_phonons,
                seeds=tuple(range(1, num_frozen_phonons + 1)),
                exit_planes=1,
            )

        members = []
        for _, _, member in crystal().generate_blocks():
            member = member.item()
            slices = list(member.generate_slices())
            slices = abtem.PotentialArray(
                np.concatenate([slic.array for slic in slices]),
                slice_thickness=[t for slic in slices for t in slic.slice_thickness],
                sampling=member.sampling,
                exit_planes=1,
            )
            members.append(_multislice_arrays(slices, False))

        result = _multislice_arrays(crystal(), lazy)

        for i, output in enumerate(result):
            expected = np.stack([member[i] for member in members])
            assert output.shape == expected.shape
            np.testing.assert_allclose(
                output, expected, rtol=0, atol=1e-5 * np.abs(expected).max()
            )

    @pytest.mark.parametrize("lazy", [False, True])
    def test_backscattering_between_identical_slices_is_zero(self, lazy):
        # One slice per unit cell: every slice equals the next, so the correction
        # term (the difference between consecutive slices) vanishes exactly.
        atoms = ase.build.bulk("Si", cubic=True)
        displaced = list(abtem.FrozenPhonons(atoms, 1, sigmas=0.1, seed=1))[0]
        potential = abtem.Potential(
            displaced * (1, 1, 3),
            gpts=(24, 20),
            slice_thickness=atoms.cell[2, 2],
            exit_planes=1,
        )
        transmitted, backscattered = _multislice_arrays(potential, lazy)
        (alone,) = _multislice_arrays(potential, lazy, backscattered=False)

        np.testing.assert_array_equal(transmitted, alone)
        assert not np.any(backscattered)

    def test_backscattering_of_a_slab_followed_by_vacuum(self):
        atoms = ase.build.bulk("Si", cubic=True)
        slab = list(abtem.FrozenPhonons(atoms, 1, sigmas=0.1, seed=1))[0]
        slab.positions[:, 2] += 2.0
        slab.cell[2, 2] = 3 * atoms.cell[2, 2]
        potential = abtem.Potential(
            slab, gpts=(24, 20), slice_thickness=atoms.cell[2, 2] / 3, exit_planes=1
        )
        transmitted, backscattered = _multislice_arrays(potential, False)
        (alone,) = _multislice_arrays(potential, False, backscattered=False)

        np.testing.assert_array_equal(transmitted, alone)
        per_plane = np.abs(backscattered).max(axis=(-2, -1))
        # nothing comes back from the vacuum behind the slab
        assert per_plane[:5].all() and not per_plane[5:].any()


class TestAlgorithmComparison:
    """Test that different algorithms produce reasonable results."""

    def test_fourier_vs_realspace_shapes_match(self, test_system):
        """Test that Fourier and RealSpace produce same output shapes."""
        probe = test_system["probe"]
        potential = test_system["potential"]
        scan = test_system["single_point_scan"]

        fourier_result = probe.multislice(
            potential=potential,
            scan=scan,
            lazy=False,
            algorithm=FourierMultislice(order=1),
        )

        realspace_result = probe.multislice(
            potential=potential,
            scan=scan,
            lazy=False,
            algorithm=RealSpaceMultislice(order=1),
        )

        # Shapes should match
        assert fourier_result.array.shape == realspace_result.array.shape

        # Both should produce non-zero results (sanity check)
        assert np.abs(to_numpy(fourier_result.array)).sum() > 0
        assert np.abs(to_numpy(realspace_result.array)).sum() > 0

    def test_higher_orders_differ(self, test_system):
        """Test that higher orders produce different results."""
        probe = test_system["probe"]
        potential = test_system["potential"]
        scan = test_system["single_point_scan"]

        order1_result = probe.multislice(
            potential=potential,
            scan=scan,
            lazy=False,
            algorithm=RealSpaceMultislice(order=1),
        )

        order3_result = probe.multislice(
            potential=potential,
            scan=scan,
            lazy=False,
            algorithm=RealSpaceMultislice(order=3),
        )

        # Shapes should match
        assert order1_result.array.shape == order3_result.array.shape

        # Results should be different (if identical, something's wrong)
        assert not np.allclose(
            to_numpy(order1_result.array), to_numpy(order3_result.array), rtol=1e-10
        )

    def test_fourier_order2_differs_from_order1(self, test_system):
        """Test that Fourier order 2 differs from order 1."""
        probe = test_system["probe"]
        potential = test_system["potential"]
        scan = test_system["single_point_scan"]

        order1_result = probe.multislice(
            potential=potential,
            scan=scan,
            lazy=False,
            algorithm=FourierMultislice(order=1),
        )

        order2_result = probe.multislice(
            potential=potential,
            scan=scan,
            lazy=False,
            algorithm=FourierMultislice(order=2),
        )

        # Shapes should match
        assert order1_result.array.shape == order2_result.array.shape

        # Results should be different
        assert not np.allclose(
            to_numpy(order1_result.array), to_numpy(order2_result.array), rtol=1e-10
        )


class TestComplexWorkflows:
    """Test complex multislice workflows."""

    def test_realspace_with_scan_and_detectors(self, test_system):
        """Test RealSpace multislice with scan and detectors."""
        probe = test_system["probe"]
        potential = test_system["potential"]
        grid_scan = test_system["grid_scan"]

        detectors = [
            abtem.PixelatedDetector(),
            abtem.AnnularDetector(inner=30, outer=100),
        ]

        results = probe.multislice(
            potential=potential,
            scan=grid_scan,
            detectors=detectors,
            lazy=False,
            algorithm=RealSpaceMultislice(order=3),
        )

        assert isinstance(results, list)
        assert len(results) == len(detectors)

    def test_works_with_plane_waves(self, test_system):
        """Test that multislice works with plane waves."""
        potential = test_system["potential"]
        plane_wave = abtem.PlaneWave(energy=30e3).match_grid(potential)

        result = plane_wave.multislice(
            potential=potential,
            lazy=False,
        )

        assert result is not None


class TestStencilNumericalAccuracy:
    """Verify the fast stencils match the scipy reference implementation."""

    @pytest.mark.parametrize("device", ["cpu", gpu])
    @pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
    @pytest.mark.parametrize("accuracy", [2, 4, 6, 8])
    @pytest.mark.parametrize("batch", [(), (2,), (2, 3)])
    def test_laplace_stencil_matches_scipy_reference(
        self, accuracy, dtype, device, batch
    ):
        """Compare the fast Laplacian stencils against scipy.ndimage.convolve."""
        from abtem.finite_difference import (
            _laplace_operator_func_slow,
            _laplace_operator_stencil,
        )

        xp = get_array_module(device)
        prefactor = dtype(1.0 + 0.5j)
        rng = np.random.default_rng(42)
        shape = batch + (24, 20)
        a = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(dtype)

        ref = np.stack(
            [
                _laplace_operator_func_slow(accuracy, prefactor)(m)
                for m in a.reshape((-1,) + shape[-2:])
            ]
        ).reshape(shape)
        result = _laplace_operator_stencil(
            accuracy, prefactor, mode="wrap", dtype=dtype, device=device
        )(xp.asarray(a))

        np.testing.assert_allclose(
            to_numpy(result),
            ref,
            rtol=1e-5,
            atol=1e-5,
            err_msg=f"Stencil mismatch at accuracy={accuracy} on {device}",
        )

    @pytest.mark.parametrize("device", ["cpu", gpu])
    @pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
    def test_stencil_of_an_empty_batch_is_empty(self, device, dtype):
        """Lazy waves sliced to no positions reach the stencil with a batch of 0,
        for which a GPU launch would have a grid of depth 0."""
        from abtem.finite_difference import _laplace_operator_stencil

        xp = get_array_module(device)
        stencil = _laplace_operator_stencil(
            4, 1.0, mode="wrap", dtype=dtype, device=device
        )

        result = stencil(xp.zeros((0, 2, 36, 28), dtype=dtype))

        assert result.shape == (0, 2, 36, 28)
        assert result.dtype == dtype

    @pytest.mark.parametrize("device", [gpu])
    def test_gpu_stencil_rejects_non_complex_dtype(self, device):
        """The raw GPU kernel only ships complex specializations; a real array
        must raise instead of silently reinterpreting the buffer."""
        import cupy as cp

        from abtem.finite_difference import _laplace_operator_stencil

        stencil = _laplace_operator_stencil(
            4, 1.0, mode="wrap", dtype=np.complex64, device="gpu"
        )
        with pytest.raises(TypeError, match="complex64 or complex128"):
            stencil(cp.ones((8, 8), dtype=cp.float32))

    def test_cpu_stencil_survives_concurrent_launches_from_threads(self):
        """dask's threaded scheduler calls the stencil from several threads at once.
        Numba's workqueue threading layer, the only one on many macOS installations,
        aborts the process on concurrent launches of a parallel kernel, so the
        launches take turns."""
        import subprocess
        import sys

        code = (
            "import threading\n"
            "import numpy as np\n"
            "from abtem.finite_difference import _laplace_operator_stencil\n"
            "stencil = _laplace_operator_stencil(\n"
            "    4, 1.0 + 0.5j, mode='wrap', dtype=np.complex64\n"
            ")\n"
            "a = np.ones((4, 128, 128), np.complex64)\n"
            "stencil(a)\n"
            "barrier = threading.Barrier(8)\n"
            "def work():\n"
            "    barrier.wait()\n"
            "    for _ in range(40):\n"
            "        stencil(a)\n"
            "threads = [threading.Thread(target=work) for _ in range(8)]\n"
            "[t.start() for t in threads]\n"
            "[t.join() for t in threads]\n"
        )
        env = {**os.environ, "NUMBA_THREADING_LAYER": "workqueue"}
        env["PYTHONPATH"] = os.pathsep.join(
            [str(Path(abtem.__file__).parents[1])]
            + [p for p in [env.get("PYTHONPATH")] if p]
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            timeout=300,
        )
        assert result.returncode == 0, result.stderr[-1000:]

    @pytest.mark.parametrize(
        "layer, needs_lock", [("workqueue", True), ("omp", False), ("tbb", False)]
    )
    def test_cpu_stencil_takes_turns_only_under_the_workqueue_layer(
        self, layer, needs_lock, monkeypatch
    ):
        """The threadsafe layers keep their concurrent launches."""
        import numba

        import abtem.finite_difference as finite_difference

        monkeypatch.setattr(finite_difference, "_cpu_stencil_needs_lock", None)
        monkeypatch.setattr(numba, "threading_layer", lambda: layer)
        stencil = finite_difference._laplace_operator_stencil(
            4, 1.0, mode="wrap", dtype=np.complex64
        )
        stencil(np.ones((2, 16, 16), np.complex64))
        assert finite_difference._cpu_stencil_needs_lock is needs_lock

    def test_laplace_operator_follows_float64_precision(self):
        """LaplaceOperator must build its stencil in the configured precision,
        not round the coefficients to complex64."""
        from abtem.finite_difference import (
            LaplaceOperator,
            finite_difference_coefficients,
        )

        accuracy = 4
        waves = abtem.PlaneWave(energy=100e3, gpts=24, sampling=0.1)
        rng = np.random.default_rng(42)
        a = rng.standard_normal((24, 24)) + 1j * rng.standard_normal((24, 24))

        c = finite_difference_coefficients(2, accuracy) / np.prod(waves.sampling)
        n = len(c) // 2
        ref = sum(
            c[k + n] * (np.roll(a, -k, axis=0) + np.roll(a, -k, axis=1))
            for k in range(-n, n + 1)
        )

        with abtem.config.set({"precision": "float64"}):
            result = LaplaceOperator(accuracy).get_stencil(waves)(a)

        assert result.dtype == np.complex128
        np.testing.assert_allclose(result, ref, rtol=1e-10, atol=1e-8)
