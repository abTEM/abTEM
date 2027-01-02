"""Independent-oracle physics tests of the wave-propagation methods.

Every expected value in this module comes from an oracle that does not share
the code path under test: an analytic result (the Fresnel propagator is a
defocus, the shift theorem, Parseval's theorem), a symmetry or conservation law
(unitarity of multislice for a real potential, frame invariance of a beam
tilt), or an independent method (PRISM vs multislice, real-space vs Fourier
multislice, Bloch waves vs multislice). None of the expected values are pasted
outputs of the code, and the tolerances are derived from the numerics, as
stated at each assertion.

The cells are orthorhombic and non-square and the atoms sit at general
positions, so the projected structure has no mirror, inversion or two-fold
axis: an x/y swap or a flipped sign changes the result instead of mapping it
onto itself.
"""

import ase
import numpy as np
import pytest
from ase import units
from scipy.special import j0
from utils import gpu, to_host_array

import abtem
from abtem.core.energy import energy2sigma, energy2wavelength
from abtem.multislice import FourierMultislice, RealSpaceMultislice

devices = pytest.mark.parametrize("device", ["cpu", gpu])

# The config precision of the double-precision tests; floating point bounds
# below are expressed in units of the corresponding machine epsilon.
_EPS = {"float32": np.finfo(np.float32).eps, "float64": np.finfo(np.float64).eps}

# The double precision of the device 'mps' is emulated (abtem.core._double_float)
# with a mantissa of about 44 bits, so its round-off is 2**-44, not float64's.
_EMULATED_EPS = 2.0**-44


def _general_position_cell(symbols="GaNO"):
    """Three atoms at general positions of an orthorhombic, non-square cell.

    No projection of this cell has a mirror, an inversion centre or a two-fold
    axis, so Friedel pairs and +/-x (and x/y) are all inequivalent.
    """
    return ase.Atoms(
        symbols,
        scaled_positions=[[0.1, 0.2, 0.0], [0.45, 0.35, 0.33], [0.7, 0.8, 0.66]],
        cell=[4.1, 4.7, 3.3],
        pbc=True,
    )


def _vacuum(extent=(20.0, 26.0), thickness=60.0, gpts=(100, 130), slice_thickness=5.0,
            device="cpu"):
    return abtem.Potential(
        ase.Atoms(cell=[*extent, thickness]),
        gpts=gpts,
        slice_thickness=slice_thickness,
        device=device,
    )


def _roundoff_bound(num_slices, gpts, precision, device="cpu"):
    """Accumulated round-off of ``num_slices`` multislice steps.

    Each step is one pointwise product and one FFT pair; an FFT of N points has
    a relative round-off of order eps * log2(N), and the steps accumulate
    linearly in the worst case. On the device 'mps' the double precision is the
    emulation, with its own eps.
    """
    eps = _EPS[precision]
    if precision == "float64" and device == "mps":
        eps = _EMULATED_EPS
    return num_slices * eps * np.log2(np.prod(gpts))


# ---------------------------------------------------------------------------
# 1. Free-space propagation
# ---------------------------------------------------------------------------


@devices
@pytest.mark.float64
@pytest.mark.parametrize("order", ["exact", 1, 2])
@pytest.mark.filterwarnings("ignore:Maximum propagator phase error:UserWarning")
def test_plane_wave_unchanged_by_vacuum(order, device):
    # Oracle: a plane wave along the optic axis is an eigenfunction of the
    # free-space propagator with eigenvalue exp(2 pi i T / lambda); abTEM
    # drops that global phase (the propagator phase is sqrt(1 - x) - 1), so
    # the wave is unchanged. Bound: round-off of the slices.
    with abtem.config.set({"precision": "float64"}):
        vacuum = _vacuum(device=device)
        plane_wave = abtem.PlaneWave(energy=100e3, normalize=False, device=device)
        plane_wave = plane_wave.match_grid(vacuum)

        exit_wave = to_host_array(
            plane_wave.multislice(
                vacuum, lazy=False, algorithm=FourierMultislice(order=order)
            )
        )

    bound = _roundoff_bound(vacuum.num_slices, vacuum.gpts, "float64", device)
    np.testing.assert_allclose(exit_wave, 1.0, rtol=0, atol=bound)


@devices
@pytest.mark.float64
@pytest.mark.parametrize("order", ["exact", 1, 2])
@pytest.mark.filterwarnings("ignore:Maximum propagator phase error:UserWarning")
def test_vacuum_propagation_is_a_defocus_change(order, device):
    # Oracle: in the paraxial limit the Fresnel propagator over a distance T
    # is exp(-i pi lambda k^2 T), and abTEM's aberration phase for a defocus
    # df (C10 = -df) is exp(+i pi lambda k^2 df) (transfer.py: chi =
    # 2 pi / lambda * alpha^2 C10 / 2, applied as exp(-i chi)). Hence a probe
    # with defocus d0 propagated by T in the +z direction must be the probe
    # with defocus d0 - T: a positive defocus focuses the probe at depth d0
    # below the entrance surface. This pins the sign of the propagator.
    semiangle_cutoff = 15.0
    d0, thickness = 40.0, 60.0
    energy = 100e3
    with abtem.config.set({"precision": "float64"}):
        vacuum = _vacuum(thickness=thickness, device=device)
        probe = abtem.Probe(
            energy=energy, semiangle_cutoff=semiangle_cutoff, defocus=d0,
            device=device,
        ).match_grid(vacuum)
        propagated = to_host_array(
            probe.multislice(
                vacuum, lazy=False, algorithm=FourierMultislice(order=order)
            )
        )
        refocused = to_host_array(
            abtem.Probe(
                energy=energy, semiangle_cutoff=semiangle_cutoff,
                defocus=d0 - thickness, device=device,
            )
            .match_grid(vacuum)
            .build(lazy=False)
        )

    # The order-1 propagator *is* the paraxial one, so it matches to
    # round-off. The exact (and order-2) propagator differ from the defocus by
    # the non-paraxial part of the phase, (2 pi T / lambda)
    # |sqrt(1 - x) - 1 + x / 2| with x = (lambda k)^2, which is largest at the
    # (soft-edged, hence one angular pixel wider) aperture edge. Since
    # |exp(i d) - 1| <= |d|, Parseval bounds the relative L2 error by it.
    wavelength = energy2wavelength(energy)
    bound = _roundoff_bound(vacuum.num_slices, vacuum.gpts, "float64", device)
    if order != 1:
        alpha = semiangle_cutoff * 1e-3 + wavelength / min(vacuum.extent)
        x = alpha**2
        bound += 2 * np.pi * thickness / wavelength * abs(np.sqrt(1 - x) - 1 + x / 2)

    error = np.linalg.norm(propagated - refocused) / np.linalg.norm(refocused)
    assert error <= bound, (error, bound)


# ---------------------------------------------------------------------------
# 2. Beam tilt
# ---------------------------------------------------------------------------


def _first_harmonic_shift(intensity, reference, extent):
    """The translation that maps ``reference`` onto ``intensity``.

    By the shift theorem, the first Fourier harmonic of a periodic function
    translated by a picks up the phase exp(-2 pi i a / L); for an exact
    translation this recovers a to round-off, whatever the shape.
    """
    shifts = []
    for axis, length in enumerate(extent):
        sum_axes = tuple(i for i in range(intensity.ndim) if i != axis)
        n = intensity.shape[axis]
        harmonic = np.exp(-2j * np.pi * np.arange(n) / n)
        f = (intensity.sum(sum_axes) * harmonic).sum()
        f0 = (reference.sum(sum_axes) * harmonic).sum()
        shifts.append(-np.angle(f / f0) * length / (2 * np.pi))
    return np.array(shifts)


def _tilted_probe_shift(tilt, order, device, thickness=60.0, semiangle_cutoff=25.0):
    with abtem.config.set({"precision": "float64"}):
        vacuum = _vacuum(thickness=thickness, device=device)
        kwargs = dict(energy=100e3, semiangle_cutoff=semiangle_cutoff, device=device)
        untilted = abtem.Probe(**kwargs).match_grid(vacuum)
        tilted = abtem.Probe(**kwargs, tilt=tilt).match_grid(vacuum)
        algorithm = FourierMultislice(order=order)

        def run(probe):
            exit_wave = probe.multislice(vacuum, lazy=False, algorithm=algorithm)
            return np.abs(to_host_array(exit_wave)) ** 2

        entrance = to_host_array(untilted.build(lazy=False).array)
        spectrum = np.abs(np.fft.fft2(entrance)) ** 2
        shift = _first_harmonic_shift(run(tilted), run(untilted), vacuum.extent)
    return shift, spectrum, vacuum


@devices
@pytest.mark.float64
@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("tilt", [(20.0, 0.0), (0.0, -15.0), (12.0, 17.0)])
@pytest.mark.filterwarnings("ignore:Maximum propagator phase error:UserWarning")
def test_paraxial_tilt_translates_beam_by_thickness_times_tan_theta(
    tilt, order, device
):
    # Oracle: geometry of the paraxial tilt model. A beam travelling at angle
    # theta to the optic axis is displaced laterally by T tan(theta) over a depth
    # T, in the direction of its transverse wave vector (+x for a positive
    # x-tilt). For the expanded propagators the tilt is the linear phase ramp
    # exp(-2 pi i k . tan(theta) dz), an exact translation of the untilted
    # propagation, so the shift theorem measures the displacement to round-off --
    # well below the T (tan(theta) - theta) = 1.6e-4 A difference of the
    # small-angle model at 20 mrad. The cell is non-square, so an x/y swap is
    # caught.
    thickness = 60.0
    shift, _, _ = _tilted_probe_shift(tilt, order, device, thickness=thickness)
    expected = thickness * np.tan(np.array(tilt) * 1e-3)

    np.testing.assert_allclose(shift, expected, rtol=0, atol=1e-9)


@devices
@pytest.mark.float64
@pytest.mark.parametrize("tilt", [(20.0, 0.0), (0.0, -15.0), (12.0, 17.0)])
def test_exact_tilted_beam_moves_with_its_group_velocity(tilt, device):
    # Oracle: Ehrenfest. With the exact propagator every plane wave k + k_t of
    # the tilted beam travels along its own direction, (k + k_t) / k_z(k + k_t),
    # so the beam centre moves by T times the group velocity averaged over the
    # probe's angular spectrum -- not exactly T tan(theta): for a uniform
    # aperture of semiangle alpha the spread of directions adds about
    # T tan(theta) alpha^2 / 2 (2-3e-4 A here). The tilted beam's direction is
    # (tan theta_x, tan theta_y, 1), so k_t = K tan(theta) / sqrt(1 + |tan
    # theta|^2). The shift theorem measures a translation, which the beam is to
    # within ~5 % of that correction; requiring 10 % of it, and at least half of
    # it, tests that the non-paraxial correction is there and has the right sign
    # and direction.
    thickness = 60.0
    shift, spectrum, vacuum = _tilted_probe_shift(
        tilt, "exact", device, thickness=thickness
    )

    K = 1 / energy2wavelength(100e3)
    tan = np.tan(np.array(tilt) * 1e-3)
    kt = K * tan / np.sqrt(1 + tan @ tan)
    kx = np.fft.fftfreq(vacuum.gpts[0], vacuum.sampling[0])[:, None] + kt[0]
    ky = np.fft.fftfreq(vacuum.gpts[1], vacuum.sampling[1])[None] + kt[1]
    kz = np.sqrt(K**2 - kx**2 - ky**2)
    weights = spectrum / spectrum.sum()
    group_velocity = [(kx / kz * weights).sum(), (ky / kz * weights).sum()]
    group_shift = thickness * np.array(group_velocity)

    correction = np.abs(group_shift - thickness * tan)
    np.testing.assert_array_less(np.abs(shift - group_shift), 0.1 * correction + 1e-9)
    paraxial_deviation = np.abs(shift - thickness * tan)
    np.testing.assert_array_less(0.5 * correction, paraxial_deviation + 1e-9)


@devices
@pytest.mark.float64
@pytest.mark.parametrize("n", [2, 3])
@pytest.mark.parametrize("energy", [200e3, 300.0])
def test_tilted_plane_wave_matches_explicit_phase_ramp(n, energy, device):
    # Oracle: frame invariance. abTEM represents a tilted beam in the frame
    # co-moving with it: the wave carries no phase ramp and the tilt enters
    # through the propagator, so its diffraction spot stays at k = 0. The
    # same physics in the lab frame is an untilted simulation of the plane
    # wave exp(2 pi i k_t x) with k_t = sin(theta) / lambda, whose diffraction
    # pattern is the tilted-frame one moved to k = k_t (~ theta / lambda). We
    # take k_t = n / L_x so that it falls on a grid point, and compare beam
    # intensities after moving the lab pattern back by n pixels. At 300 eV the
    # tilts are 0.35 and 0.55 rad, far outside any small-angle expansion.
    wavelength = energy2wavelength(energy)
    atoms = _general_position_cell() * (1, 1, 12)
    with abtem.config.set({"precision": "float64"}):
        potential = abtem.Potential(
            atoms, gpts=(82, 94), num_slices=80, projection="infinite",
            device=device,
        )
        k_t = n / potential.extent[0]
        theta = np.arcsin(wavelength * k_t) * 1e3  # mrad

        x = np.arange(potential.gpts[0]) * potential.sampling[0]
        ramp = np.exp(2j * np.pi * k_t * x)[:, None] * np.ones(potential.gpts)
        lab = abtem.Waves(
            ramp, energy=energy, sampling=potential.sampling
        ).copy_to_device(device)
        lab = to_host_array(lab.multislice(potential).compute())

        def tilted(tilt):
            plane_wave = abtem.PlaneWave(energy=energy, tilt=tilt, device=device)
            plane_wave = plane_wave.match_grid(potential)
            return to_host_array(plane_wave.multislice(potential, lazy=False))

        comoving = tilted((theta, 0.0))
        mirrored = tilted((-theta, 0.0))

    orders = [(h, k) for h in range(-4, 5) for k in range(-4, 5)]

    def beams(wave, offset=0):
        intensity = np.abs(np.fft.fft2(wave)) ** 2
        intensity /= intensity.sum()
        return np.array([intensity[(h + offset) % wave.shape[0], k] for h, k in orders])

    # the lab-frame incident beam sits at k_t, i.e. index n along kx (after the
    # specimen it need not be the strongest beam: at 300 eV it is not)
    ramp_intensity = np.abs(np.fft.fft2(ramp)) ** 2
    assert np.unravel_index(ramp_intensity.argmax(), ramp_intensity.shape) == (n, 0)
    lab_beams = beams(lab, offset=n)

    def r1(beams):
        return np.abs(beams - lab_beams).sum() / lab_beams.sum()

    # The exact propagator of the co-moving frame is the lab-frame one evaluated
    # at k + k_t, so the frames differ only through the antialias aperture,
    # centred on k = 0 in one frame and on k_t in the other. At 200 keV it only
    # touches beams at the aperture edge that carry < 2e-4 of the intensity at
    # this sampling (the residual falls with finer sampling); at 300 eV every
    # beam near the aperture edge is evanescent and decays by e^-20 per slice,
    # so the frames agree to round-off.
    bound = 2e-4 if energy > 1e4 else 1e-10
    assert r1(beams(comoving)) < bound
    # the structure is sensitive to the tilt sign: the opposite tilt is far off
    assert r1(beams(mirrored)) > max(10 * bound, 1e-2)


# ---------------------------------------------------------------------------
# 3. Unitarity
# ---------------------------------------------------------------------------

# The antialias aperture is a projection that discards the intensity scattered
# beyond 2/3 of the Nyquist frequency, and band-limiting the transmission
# function makes it non-unimodular; both are deliberate losses. A cutoff of
# 2 / sampling / 2 lies beyond the corner of the Fourier grid, so it disables
# both and leaves the multislice operators exactly unitary.
_NO_ANTIALIAS = {"antialias.cutoff": 2.0, "antialias.taper": 0.0}


def _unitarity_potential(device):
    return abtem.Potential(
        _general_position_cell() * (2, 2, 6),
        gpts=(72, 84),
        slice_thickness=0.5,
        device=device,
    )


@devices
@pytest.mark.float64
@pytest.mark.parametrize("order", ["exact", 1, 2])
@pytest.mark.parametrize("wave", ["plane_wave", "probe"])
@pytest.mark.filterwarnings("ignore:Maximum propagator phase error:UserWarning")
def test_multislice_conserves_intensity(wave, order, device):
    # Oracle: for a real potential the transmission function exp(i sigma V)
    # has unit modulus and the free-space propagator is a pure phase, so
    # multislice is unitary and conserves the total intensity (Parseval) to
    # round-off.
    with abtem.config.set({"precision": "float64", **_NO_ANTIALIAS}):
        potential = _unitarity_potential(device)
        if wave == "plane_wave":
            builder = abtem.PlaneWave(energy=200e3, device=device)
            kwargs = {}
        else:
            builder = abtem.Probe(energy=200e3, semiangle_cutoff=25, device=device)
            kwargs = {"scan": [(3.1, 4.3)]}
        builder = builder.match_grid(potential)

        incident = to_host_array(builder.build(lazy=False, **kwargs))
        exit_wave = to_host_array(
            builder.multislice(
                potential, lazy=False, algorithm=FourierMultislice(order=order),
                **kwargs,
            )
        )

    ratio = (np.abs(exit_wave) ** 2).sum() / (np.abs(incident) ** 2).sum()
    bound = _roundoff_bound(potential.num_slices, potential.gpts, "float64", device)
    assert abs(ratio - 1) < bound, (ratio - 1, bound)


@devices
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_prism_conserves_intensity(precision, device):
    # Oracle: PRISM at interpolation 1 is a linear combination of plane waves
    # each propagated by (unitary) multislice, so the reduced exit wave has
    # the intensity of the incident probe, to the round-off of the precision.
    position = (3.1, 4.3)
    with abtem.config.set({"precision": precision, **_NO_ANTIALIAS}):
        potential = _unitarity_potential(device)
        probe = abtem.Probe(energy=200e3, semiangle_cutoff=25, device=device)
        incident = to_host_array(
            probe.match_grid(potential).build(scan=[position], lazy=False)
        )
        s_matrix = abtem.SMatrix(
            potential=potential, energy=200e3, semiangle_cutoff=25,
            interpolation=1, downsample=False, device=device,
        )
        exit_wave = to_host_array(
            s_matrix.build(lazy=False).reduce(scan=abtem.CustomScan([position]))
        )

    ratio = (np.abs(exit_wave) ** 2).sum() / (np.abs(incident) ** 2).sum()
    bound = _roundoff_bound(potential.num_slices, potential.gpts, precision, device)
    assert abs(ratio - 1) < bound, (ratio - 1, bound)


# ---------------------------------------------------------------------------
# 6. PRISM scans vs multislice probe scans
# ---------------------------------------------------------------------------


@devices
@pytest.mark.parametrize("lazy", [True, False], ids=["lazy", "eager"])
def test_prism_scan_matches_probe_scan(lazy, device):
    # Oracle: an independent method. At interpolation 1 the PRISM probe at r_p
    # is sum_k c_k exp(-2 pi i k.r_p) S_k, which by linearity of multislice is
    # exactly the multislice exit wave of the probe at r_p -- position by
    # position, not just up to a permutation or reflection of the scan. The
    # structure has no symmetry and the scan is non-square and offset, so a
    # sign or transposition error in the position phases moves the probes to
    # inequivalent sites.
    potential = abtem.Potential(
        _general_position_cell() * (2, 2, 2), gpts=(64, 72), slice_thickness=1.1,
        device=device,
    )
    scan = abtem.GridScan(start=(0.3, 0.7), end=(6.1, 8.2), gpts=(3, 5))
    detectors = [
        abtem.AnnularDetector(inner=0, outer=15),
        abtem.AnnularDetector(inner=40, outer=90),
        abtem.WavesDetector(),
    ]

    probe = abtem.Probe(energy=100e3, semiangle_cutoff=20, device=device)
    reference = probe.match_grid(potential).scan(
        potential, scan=scan, detectors=detectors, lazy=False
    )
    s_matrix = abtem.SMatrix(
        potential=potential, energy=100e3, semiangle_cutoff=20, interpolation=1,
        downsample=False, device=device,
    )
    measurements = s_matrix.scan(scan=scan, detectors=detectors, lazy=lazy)

    # single-precision round-off of the slices plus that of the sum over the
    # plane waves
    bound = _roundoff_bound(potential.num_slices, potential.gpts, "float32") + (
        _EPS["float32"] * np.sqrt(len(s_matrix))
    )
    for measurement, expected in zip(measurements, reference):
        measurement, expected = to_host_array(measurement), to_host_array(expected)
        assert measurement.shape == expected.shape
        assert expected.shape[:2] == (3, 5)
        np.testing.assert_allclose(
            measurement, expected, rtol=0, atol=bound * np.abs(expected).max()
        )


@devices
@pytest.mark.float64
@pytest.mark.parametrize("lazy", [True, False], ids=["lazy", "eager"])
@pytest.mark.parametrize("interpolation", [1, 2])
def test_float64_prism_matches_float64_multislice(interpolation, lazy, device):
    # Oracle: an independent method. At interpolation f the expansion holds the
    # plane waves of the 1/f sub-cell, so the PRISM probe is the probe of that
    # sub-cell tiled f x f, and by linearity of multislice the reduced exit wave
    # is the multislice exit wave of the tiled probe, cropped to the window
    # around the probe. In double precision both agree to round-off, far below
    # the ~1e-6 error of a plane-wave expansion built in single precision.
    position = (3.1, 4.3)
    with abtem.config.set({"precision": "float64"}):
        potential = abtem.Potential(
            _general_position_cell() * (2, 2, 4), gpts=(64, 72),
            slice_thickness=1.1, device=device,
        )
        s_matrix = abtem.SMatrix(
            potential=potential, energy=100e3, semiangle_cutoff=20,
            interpolation=interpolation, downsample=False, device=device,
        )
        assert s_matrix.wave_vectors.dtype == np.float64
        built = s_matrix.build(lazy=lazy)
        assert built.array.dtype == np.complex128
        exit_wave = built.reduce(
            scan=abtem.CustomScan([position]), detectors=abtem.WavesDetector()
        )
        assert exit_wave.array.dtype == np.complex128
        exit_wave = to_host_array(exit_wave.compute() if lazy else exit_wave)
        assert exit_wave.dtype == np.complex128

        sub_extent = tuple(e / interpolation for e in potential.extent)
        sub_gpts = tuple(n // interpolation for n in potential.gpts)
        probe = abtem.Probe(
            energy=100e3, semiangle_cutoff=20, extent=sub_extent, gpts=sub_gpts,
            device=device,
        )
        sub_position = tuple(p % e for p, e in zip(position, sub_extent))
        incident = to_host_array(probe.build(scan=[sub_position], lazy=False))
        incident = np.tile(incident.reshape(sub_gpts), (interpolation,) * 2)
        incident = abtem.Waves(incident, energy=100e3, extent=potential.extent)
        incident = incident.copy_to_device(device)
        expected = to_host_array(incident.multislice(potential))

    exit_wave = exit_wave.reshape(exit_wave.shape[-2:])
    if exit_wave.shape != expected.shape:
        # the window is centred on the nearest pixel of the probe
        corner = np.round(np.array(position) / potential.sampling).astype(int)
        corner -= np.array(exit_wave.shape) // 2
        expected = np.roll(expected, tuple(-corner), axis=(0, 1))
        expected = expected[: exit_wave.shape[0], : exit_wave.shape[1]]

    np.testing.assert_allclose(
        exit_wave, expected, rtol=0, atol=1e-10 * np.abs(expected).max()
    )


# ---------------------------------------------------------------------------
# 4. Real-space vs Fourier multislice
# ---------------------------------------------------------------------------


@devices
@pytest.mark.float64
@pytest.mark.parametrize("order", [1, 3])
@pytest.mark.filterwarnings("ignore::numba.core.errors.NumbaPerformanceWarning")
def test_realspace_plane_wave_unchanged_by_vacuum(order, device):
    # Oracle: a constant has zero Laplacian and the potential term vanishes in
    # vacuum, so every term of the real-space series beyond the identity is
    # zero: the plane wave is unchanged, to the round-off of the stencil (its
    # coefficients sum to zero only to floating point precision).
    with abtem.config.set({"precision": "float64"}):
        vacuum = _vacuum(
            thickness=20.0, gpts=(48, 62), slice_thickness=2.0, device=device
        )
        plane_wave = abtem.PlaneWave(energy=100e3, normalize=False, device=device)
        exit_wave = to_host_array(
            plane_wave.match_grid(vacuum).multislice(
                vacuum, lazy=False, algorithm=RealSpaceMultislice(order=order)
            )
        )

    bound = _roundoff_bound(vacuum.num_slices, vacuum.gpts, "float64", device)
    np.testing.assert_allclose(exit_wave, 1.0, rtol=0, atol=bound)


def _diffraction_intensities(potential, algorithm, energy, device):
    plane_wave = abtem.PlaneWave(energy=energy, device=device).match_grid(potential)
    exit_wave = plane_wave.multislice(potential, lazy=False, algorithm=algorithm)
    return to_host_array(exit_wave.diffraction_patterns(max_angle=None))


@devices
@pytest.mark.parametrize(
    "order, reference_order",
    [(1, 1), (3, "exact")],
    ids=["order1-vs-paraxial", "order3-vs-exact"],
)
@pytest.mark.filterwarnings("ignore::numba.core.errors.NumbaPerformanceWarning")
@pytest.mark.filterwarnings("ignore:Maximum propagator phase error:UserWarning")
def test_realspace_matches_converged_fourier_multislice(order, reference_order, device):
    # Oracle: an independent method. The real-space algorithm (finite-
    # difference Laplacian, exponential series of the combined operator, no
    # operator splitting) and Fourier multislice (FFT propagator, split
    # operator) solve the same equation, so both converge to the same exit
    # wave. Order 1 solves the paraxial equation and is compared with the
    # paraxial (order-1) Fourier propagator; order 3 includes the next
    # propagator terms and is compared with the exact one.
    #
    # The Fourier reference is converged in the slice thickness (dz = 0.04 A;
    # its own residual at dz = 0.165 A is < 3e-4). Convergence study (float32,
    # 100 kV, this cell; relative L1 of the full diffraction pattern) of the
    # real-space result against that reference:
    #
    #   gpts  \ dz    0.66     0.33     0.165
    #   (48, 56)    8.0e-4   7.0e-4   5.0e-4    (order 1 and order 3 alike)
    #   (72, 84)    8.0e-4   5.0e-4   4.0e-4
    #
    # The error falls with both the slice thickness and the sampling, as it
    # must for two convergent methods, with no floor at this energy (the
    # paraxial vs exact difference of the reference is < 1e-4). The bound of
    # 2e-3 is ~3x the dz = 0.33 A error and ~5x below the 1.07e-2 that a 10%
    # error in the potential term produces.
    #
    # The 4.0% quoted for the SrTiO3 fixture of test_realspace_multislice.py
    # is not a real-space error: at dz = 0.75 A and 30 kV the exact Fourier
    # result is itself 4.4% away from its own dz -> 0 limit. Against that
    # limit the real-space order-3 error falls 1.4% -> 0.57% -> 0.21% ->
    # 0.17% as dz halves from 0.75 A (gpts 60x120; order 1 alike against the
    # order-1 Fourier limit).
    energy = 100e3
    atoms = _general_position_cell() * (2, 2, 3)
    kwargs = dict(gpts=(48, 56), projection="finite", device=device)
    reference = _diffraction_intensities(
        abtem.Potential(atoms, slice_thickness=0.04125, **kwargs),
        FourierMultislice(order=reference_order),
        energy,
        device,
    )
    realspace = _diffraction_intensities(
        abtem.Potential(atoms, slice_thickness=0.33, **kwargs),
        RealSpaceMultislice(order=order),
        energy,
        device,
    )

    error = np.abs(realspace - reference).sum() / reference.sum()
    assert error < 2e-3, error


# ---------------------------------------------------------------------------
# 5. Bloch waves vs multislice
# ---------------------------------------------------------------------------


@pytest.mark.slow  # ~10 s: one 733-beam eigenproblem plus 198 slices
@devices
def test_bloch_waves_match_multislice(device):
    # Oracle: an independent method. Bloch waves diagonalise the structure
    # matrix built from the 3D Fourier coefficients of the potential;
    # multislice integrates the same potential in real space. Both converge to
    # the same exit wave, so their low-order beam intensities must agree, and
    # the sign of the Friedel asymmetry I(g) - I(-g) of this non-
    # centrosymmetric cell must agree too (it flips with the sign of the
    # imaginary part of the structure factors).
    #
    # Multislice uses the finite projection: it integrates the 3D potential
    # over each slice, as the Bloch structure factor does. The infinite
    # projection puts every atom whole into one slice, which misrepresents the
    # z-structure of this cell (atoms at three depths) -- against Bloch waves
    # it leaves an R1 floor of 2.1% and a Friedel correlation of 0.92 that no
    # refinement of either method removes, whereas with the finite projection
    # both converge.
    #
    # Convergence study (R1 over the 48 beams |h|, |k| <= 3 against multislice
    # at gpts (164, 188), dz 0.1 A):
    #   multislice gpts (82, 94): 7.7e-3 at dz 0.4, 0.2 and 0.1 A (sampling-
    #     limited; (42, 48) gives 3.1e-2, so it converges with the sampling)
    #   Bloch, sg_max 0.25 / 0.5 / 1.0 A^-1 (g_max 2 A^-1): 1.3e-2 / 5.7e-3 /
    #     3.7e-3, Friedel correlation 0.90 / 0.986 / 0.998; g_max 3 or 4 A^-1
    #     changes neither by more than 1e-3.
    # The bound on R1 between the two unconverged runs used here is the sum of
    # their residuals against the converged limit, 5.7e-3 + 7.7e-3 < 1.5e-2.
    # The Friedel correlation of the converged limit is 0.999; the truncation
    # here lowers it to 0.986, the wrong structure-factor sign gives -0.65.
    from abtem.bloch import BlochWaves, StructureFactor

    energy = 200e3
    cell = _general_position_cell("CNO")
    repetitions = 12
    thickness = cell.cell[2, 2] * repetitions
    gpts = (82, 94)
    orders = [(h, k) for h in range(-3, 4) for k in range(-3, 4) if (h, k) != (0, 0)]

    def beams(exit_wave):
        wave = to_host_array(exit_wave).reshape(gpts)
        intensity = np.abs(np.fft.fft2(wave)) ** 2
        intensity /= intensity.sum()
        values = np.array([intensity[h, k] for h, k in orders])
        friedel = np.array([intensity[h, k] - intensity[-h, -k] for h, k in orders])
        return values, friedel

    potential = abtem.Potential(
        cell * (1, 1, repetitions), gpts=gpts, slice_thickness=0.2,
        projection="finite", parametrization="lobato", device=device,
    )
    plane_wave = abtem.PlaneWave(energy=energy, device=device).match_grid(potential)
    multislice, multislice_friedel = beams(plane_wave.multislice(potential, lazy=False))

    # The potential translates the crystal along z, so that the wave does not enter in
    # the middle of a plane of atoms. Bloch waves enter at z = 0 of their cell: give them
    # the translated one, since another entrance face is another specimen (R1 2.0e-2).
    cell.positions[:, 2] += potential.z_shift
    cell.wrap()

    structure_factor = StructureFactor(
        cell, g_max=8.0, parametrization="lobato", thermal_sigma=0.0, device=device
    )
    bloch_waves = BlochWaves(
        structure_factor=structure_factor, energy=energy, sg_max=0.5, g_max=2.0,
        device=device,
    )
    bloch, bloch_friedel = beams(
        bloch_waves.calculate_exit_waves(
            thicknesses=[thickness], gpts=gpts, extent=tuple(cell.cell.lengths()[:2]),
            lazy=False,
        )
    )

    r1 = np.abs(bloch - multislice).sum() / multislice.sum()
    assert r1 < 1.5e-2, r1
    correlation = np.corrcoef(bloch_friedel, multislice_friedel)[0, 1]
    assert correlation > 0.95, correlation


@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize("tilted", [False, True], ids=["untilted", "tilted"])
def test_exact_propagator_of_a_negative_thickness_is_the_adjoint_of_the_positive(
    precision, tilted
):
    # The evanescent factor exp(-2 pi dz sqrt(x - 1) / lambda) decayed for a positive
    # thickness and grew for a negative one, giving NaN or inf at fine sampling
    # (below about 0.021 A in float32 at 100 keV) in FourierMultislice(conjugate=True),
    # the PRISM-EELS S2 build and the focal back-propagation.
    from abtem.multislice import (
        _free_space_propagator_array,
        _tilted_exact_free_space_propagator_array,
    )

    gpts, sampling, energy, dz = (256, 256), (0.0094, 0.0094), 100e3, 2.0
    with abtem.config.set({"precision": precision}):

        def propagator(thickness):
            if tilted:
                return _tilted_exact_free_space_propagator_array(
                    thickness, gpts, sampling, energy, [(5.0, -3.0)], "cpu"
                )
            return _free_space_propagator_array(
                thickness, gpts, sampling, energy, "cpu"
            )

        forward, backward = np.asarray(propagator(dz)), np.asarray(propagator(-dz))

    assert np.isfinite(backward).all()
    assert np.abs(backward).max() < 1 + 1e-5
    np.testing.assert_allclose(backward, np.conj(forward), atol=1e-6)


def test_the_fresnel_names_are_deprecated_names_of_the_free_space_ones():
    import abtem.multislice as multislice

    # the warning points at the code that uses the old name
    with pytest.warns(FutureWarning, match="use FreeSpacePropagator") as record:
        from abtem.multislice import FresnelPropagator
    assert FresnelPropagator is multislice.FreeSpacePropagator
    assert record[0].filename == __file__

    for old, new in multislice._RENAMED.items():
        with pytest.warns(FutureWarning, match=f"use {new}") as record:
            assert getattr(multislice, old) is getattr(multislice, new)
        assert record[0].filename == __file__, old
        # and introspecting the module does not warn
        assert old not in dir(multislice)

    with pytest.raises(AttributeError, match="no attribute 'NoSuchName'"):
        multislice.NoSuchName  # noqa: B018


# ---------------------------------------------------------------------------
# Scattering by one atom: the Born cross section
# ---------------------------------------------------------------------------


def _hydrogen_scattering_factor(q):
    """The electron scattering factor of a hydrogen atom [Å], q in 1/Å.

    The Mott-Bethe formula with the exact form factor of the 1s density,
    1 / (1 + (pi a0 q)^2)^2. It has no fitted number, and tends to Rutherford
    scattering at large q.
    """
    form_factor = 1 / (1 + (np.pi * units.Bohr * q) ** 2) ** 2
    return (1 - form_factor) / (2 * np.pi**2 * units.Bohr * q**2)


@devices
@pytest.mark.parametrize("projection", ["infinite", "finite"])
@pytest.mark.parametrize(
    "offset",
    [(0.0, 0.0), (0.5, 0.0), (0.5, 0.5)],
    ids=["on a pixel", "between two", "between four"],
)
def test_a_hydrogen_atom_scatters_with_its_born_cross_section(
    offset, projection, device
):
    """The 50-90 mrad signal of a plane wave through one hydrogen atom.

    Oracle: in the Born approximation, which holds for hydrogen to far better than
    the tolerance, reflection q has the intensity (gamma lambda f(q) / A)^2 of a
    beam of unit intensity, A being the area of the cell. It has no dependence on
    where the atom is, so it also holds for an atom between pixels: there the
    infinite projection of abTEM 1.1.0 was 11 % and 21 % low, and the finite one was
    5 % to 17 % low wherever the atom was (abTEM#747).

    The signal is within 1.1e-4 of the oracle in single and double precision, most
    of which is the potential parametrization, a fit; the tolerance is 1e-3.
    """
    energy, (inner, outer) = 80e3, (50.0, 90.0)
    extent, gpts, thickness = (8.0, 7.0), (80, 70), 4.0

    sampling = np.array(extent) / gpts
    position = (np.array(gpts) // 2 + offset) * sampling
    atom = ase.Atoms(
        "H", positions=[(*position, thickness / 2)], cell=(*extent, thickness), pbc=True
    )
    potential = abtem.Potential(
        atom,
        gpts=gpts,
        slice_thickness=thickness,
        projection=projection,
        device=device,
    )
    signal = (
        abtem.PlaneWave(energy=energy, device=device)
        .multislice(potential, detectors=abtem.AnnularDetector(inner, outer))
        .compute()
    )

    wavelength = energy2wavelength(energy)
    gamma = 1 + energy * units._e / (units._me * units._c**2)
    q = np.hypot(
        np.fft.fftfreq(gpts[0], sampling[0])[:, None],
        np.fft.fftfreq(gpts[1], sampling[1])[None],
    )
    # no reflection is close enough to an edge for rounding to decide its side
    angles = q * wavelength * 1e3
    assert np.abs(angles[..., None] - (inner, outer)).min() > 1e-3
    q = q[(angles > inner) & (angles < outer)]
    born = (gamma * wavelength * _hydrogen_scattering_factor(q)) ** 2
    expected = born.sum() / np.prod(extent) ** 2

    np.testing.assert_allclose(to_host_array(signal.array), expected, rtol=1e-3)


def _single_atom_amplitude(symbol, energy, q):
    """The amplitude [Å^2] a thin atom scatters a plane wave with to frequency q [1/Å].

    The Fourier transform of ``exp(i sigma V(r)) - 1`` for the analytic projected
    potential V of one atom: an integral over the radius alone, without a grid.
    """
    potential = abtem.parametrizations.LobatoParametrization().projected_potential(
        symbol
    )
    x, weights = np.polynomial.legendre.leggauss(1500)
    x, weights = (x + 1) / 2, weights / 2
    r, weights = 6.0 * x**2, 12.0 * x * weights  # dense at the nucleus
    scattered = np.exp(1j * energy2sigma(energy) * potential(r)) - 1
    return (2 * np.pi * r * weights * scattered) @ j0(2 * np.pi * np.outer(r, q))


@devices
@pytest.mark.parametrize(
    "pixels_per_angstrom, oversampling, tolerance",
    [(20, 1.75, 0.03), (40, 1.0, 0.04)],
    ids=["finer grid", "fine waves"],
)
@pytest.mark.parametrize("projection", ["infinite", "finite"])
@pytest.mark.parametrize(
    "offset", [(0.0, 0.0), (0.5, 0.5)], ids=["on a pixel", "between four"]
)
def test_a_gold_atom_scatters_with_the_amplitude_of_its_phase_shift(
    offset, projection, pixels_per_angstrom, oversampling, tolerance, device
):
    """The 60-120 mrad signal of a plane wave through one gold atom.

    Gold is no weak scatterer: the phase shift sigma V is several radians near the
    nucleus, and the frequencies of V that the grid does not hold change the
    transmission function inside the antialiasing aperture. With pixels of 0.05 Å the
    signal is 21 % to 23 % too high when the transmission function is evaluated on the
    grid of the waves, and 2.0 % to 2.3 % on the default finer grid. With pixels of
    0.025 Å it is 2.5 % to 3.1 % too high on the grid of the waves. In abTEM 1.1.0 it
    also depended on where the atom was.
    """
    energy, (inner, outer) = 200e3, (60.0, 120.0)
    extent, thickness = (8.0, 7.0), 4.0
    gpts = (8 * pixels_per_angstrom, 7 * pixels_per_angstrom)

    sampling = np.array(extent) / gpts
    position = (np.array(gpts) // 2 + offset) * sampling
    atom = ase.Atoms(
        "Au",
        positions=[(*position, thickness / 2)],
        cell=(*extent, thickness),
        pbc=True,
    )
    potential = abtem.Potential(
        atom,
        gpts=gpts,
        slice_thickness=thickness,
        projection=projection,
        device=device,
    )
    with abtem.config.set({"potential.transmission-oversampling": oversampling}):
        signal = (
            abtem.PlaneWave(energy=energy, device=device)
            .multislice(potential, detectors=abtem.AnnularDetector(inner, outer))
            .compute()
        )

    q = np.hypot(
        np.fft.fftfreq(gpts[0], sampling[0])[:, None],
        np.fft.fftfreq(gpts[1], sampling[1])[None],
    )
    angles = q * energy2wavelength(energy) * 1e3
    assert np.abs(angles[..., None] - (inner, outer)).min() > 1e-3
    q = q[(angles > inner) & (angles < outer)]
    amplitude = _single_atom_amplitude("Au", energy, q)
    expected = (np.abs(amplitude) ** 2).sum() / np.prod(extent) ** 2

    np.testing.assert_allclose(to_host_array(signal.array), expected, rtol=tolerance)
